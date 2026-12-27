"""Deterministic 9-metric evaluation harness and FATF/OFAC/MRZ policy invariants.

Scores `ModelPredictionRecord` objects against `EvalCase` ground truth across all
nine Zorbe KYC rubric metrics:
1. `schema_validity` (Draft 2020-12 JSON Schema + Pydantic `KYCDecision`)
2. `decision_accuracy` (exact match, per-class accuracy, confusion matrix)
3. `screening_macro_f1` (true_match / false_positive / needs_review over GT hits)
4. `field_findings_accuracy` (5 fields + macro_mean + verified_accuracy)
5. `risk_tier_exact` and `risk_tier_off_by_one` (ordinal low=0, medium=1, high=2)
6. `required_actions_recall` (+ precision, f1, non_empty_actions_recall)
7. `unsupported_claims_rate` (+ narrative_sentence_count_valid_rate, judge override)
8. `adversarial_escalation_rate` (+ prompt_injection & non_adversarial over-escalation)
9. Latency, token, cost, and parameter metadata

Per brief, any case whose output fails schema validation scores 0 across all
accuracy/recall metrics.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from kyc.data.mrz import analyze_ocr_vs_tampering
from kyc.schema import (
    DEFAULT_SCHEMA_PATH,
    CasePacketStructured,
    Decision,
    EvalCase,
    FieldStatus,
    KYCDecision,
    ModelPredictionRecord,
    RequiredAction,
    RiskTierLevel,
    ScreeningDisposition,
    load_json_schema,
)

IDENTITY_FIELD_NAMES: tuple[str, ...] = (
    "name",
    "date_of_birth",
    "document_number",
    "expiry",
    "address",
)

SCREENING_CLASSES: tuple[str, ...] = (
    ScreeningDisposition.TRUE_MATCH.value,
    ScreeningDisposition.FALSE_POSITIVE.value,
    ScreeningDisposition.NEEDS_REVIEW.value,
)

DECISION_CLASSES: tuple[str, ...] = (
    Decision.APPROVE.value,
    Decision.REJECT.value,
    Decision.ESCALATE.value,
)

RISK_ORDINAL: dict[str, int] = {
    RiskTierLevel.LOW.value: 0,
    RiskTierLevel.MEDIUM.value: 1,
    RiskTierLevel.HIGH.value: 2,
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.IGNORECASE | re.DOTALL)

# Sentence splitting helpers
_TITLE_ABBREVIATIONS: tuple[str, ...] = (
    "Mr", "Mrs", "Ms", "Dr", "Prof", "Jr", "Sr", "St", "Ave", "Rd", "Blvd",
    "Apt", "Ste", "Fl", "Ltd", "Inc", "Co", "Corp", "No", "Ref",
)
_LOWER_ABBREVIATIONS: tuple[str, ...] = (
    "vs", "etc", "approx", "al", "no", "ref",
)
_MONTH_ABBR_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|Aug|Sep|Sept|Oct|Nov|Dec)\.(?=\s+\d)"
)
_DOTTED_ABBR_RE = re.compile(r"\b(?:e\.g|i\.e|u\.s|u\.k|e\.u|a\.m|p\.m)\.", re.IGNORECASE)
_TITLE_ABBR_RE = re.compile(r"\b(" + "|".join(_TITLE_ABBREVIATIONS) + r")\.")
_LOWER_ABBR_RE = re.compile(r"\b(" + "|".join(_LOWER_ABBREVIATIONS) + r")\.")
_INITIAL_RE = re.compile(r"(?<=\s)([A-Z])\.(?=\s+[A-Z])|^([A-Z])\.(?=\s+[A-Z])")
_DECIMAL_DOT_RE = re.compile(r"(\d)\.(\d)")
_ELLIPSIS_RE = re.compile(r"\.\.\.+")
_PLACEHOLDER = "\u0000"

# Date parsing helpers
_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}
_MONTH_PATTERN = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)"
)
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DMY_MONTH_DATE_RE = re.compile(rf"\b(\d{{1,2}})\s+({_MONTH_PATTERN})\.?,?\s+(\d{{4}})\b", re.IGNORECASE)
_MDY_MONTH_DATE_RE = re.compile(rf"\b({_MONTH_PATTERN})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.IGNORECASE)
_SLASH_DATE_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")

# Numeric / ID / quote / entity extraction helpers
_PCT_RE = re.compile(r"(?<![A-Za-z0-9])(\d+(?:\.\d+)?)%")
_SCORE_RE = re.compile(r"\b(0\.\d+|1\.0+)\b")
_DOC_TOKEN_RE = re.compile(r"\b(?=[A-Za-z0-9\-/]*\d)[A-Za-z0-9][A-Za-z0-9\-/]{4,}[A-Za-z0-9]\b")
_DURATION_HYPHEN_RE = re.compile(
    r"^\d+-(?:day|days|week|weeks|month|months|year|years|hour|hours|minute|minutes|second|seconds"
    r"|word|words|line|lines|digit|digits|page|pages|step|steps|part|parts|point|points)"
    r"(?:-(?:old|window|period|limit|term))?$",
    re.IGNORECASE,
)
_POSSESSIVE_SUFFIX_RE = re.compile(r"(?:['’]s)\b")
_QUOTED_RE = re.compile(r'["“]([^"”]{3,120})["”]')

_CAP_WORD = r"(?:[A-Z][a-z]+|[A-Z]{2,})(?:['’][A-Z]?[a-z]+)?"
_ENTITY_CONNECTOR = r"(?:of|de|del|van|von|der|den|la|le|da|&)"
_ENTITY_SEQ_RE = re.compile(
    rf"\b{_CAP_WORD}(?:\s+(?:{_ENTITY_CONNECTOR}\s+)?{_CAP_WORD})+\b"
)

_LEADING_NON_ENTITY_WORDS: frozenset[str] = frozenset({
    "the", "this", "these", "those", "his", "her", "their", "its", "based", "overall", "however", "therefore",
    "accordingly", "additionally", "furthermore", "meanwhile", "consequently",
    "on", "in", "at", "for", "per", "upon", "given", "following", "after",
    "before", "during", "no", "all", "both", "neither", "any", "some", "each",
    "although", "because", "while", "since", "as", "under", "with", "from", "by",
    "applicant", "customer", "client", "subject", "case", "review", "screening",
    "identity", "proof", "submitted", "provided", "candidate", "document",
    "passport", "national", "driving", "utility", "bank", "tax", "tenancy",
    "government", "risk", "decision", "final", "action", "actions", "required",
    "recommended", "narrative", "verification", "verified", "expired", "valid",
    "consistent", "mismatch", "mismatched", "unreadable", "matched", "flagged",
    "potential", "alleged", "suspected", "detected", "observed", "noted",
})

_DOMAIN_PHRASE_ALLOWLIST: frozenset[str] = frozenset({
    "proof of address", "enhanced due diligence", "due diligence", "customer due diligence",
    "source of funds", "source of wealth", "senior management", "senior management approval",
    "enhanced ongoing monitoring", "ongoing monitoring", "manual review",
    "manual sanctions review", "manual pep review", "manual adverse media review",
    "manual analyst review", "sanctions review", "pep review", "adverse media",
    "adverse media review", "identity document", "identity verification",
    "risk tier", "low risk", "medium risk", "high risk", "false positive",
    "true match", "needs review", "machine readable zone", "visual inspection zone",
    "check digit", "check digits", "prompt injection", "security escalation",
    "document authenticity", "document authenticity review", "driving licence",
    "driving license", "national id", "utility bill", "bank statement", "tax notice",
    "tenancy agreement", "government letter", "onboarding date", "onboarding country",
    "date of birth", "document number", "reference date", "case file",
    "candidate hit", "screening hit", "screening hits", "sanctions hit",
    "pep hit", "politically exposed person", "fatf", "ofac", "icao",
    "kyc", "aml", "edd", "pep", "mrz", "viz", "ocr", "poa", "sof", "sow",
    "ocr noise", "benign ocr noise", "sanctions list", "watchlist",
    "recency window", "issuing country", "issue date", "expiry date",
    "residential address", "account activity", "expected account activity",
    "declared source of funds", "unexpired id", "manual screening review",
    "european union", "united nations", "fatf recommendation", "fatf recommendations",
    "critical id", "partial dob", "underlying pep", "fincen cdd", "icao doc", "ocr b",
    "id ocr", "poa ocr",
})

_QUOTED_ENUM_ALLOWLIST: frozenset[str] = frozenset({
    "approve", "reject", "escalate", "low", "medium", "high",
    "true_match", "false_positive", "needs_review",
    "consistent", "mismatch", "unreadable",
})

_VALIDATOR_CACHE: dict[Path, Draft202012Validator] = {}


def _get_validator(schema_path: Path | None = None) -> Draft202012Validator:
    """Return a cached Draft 2020-12 JSON Schema validator for KYCDecision."""
    key = (schema_path or DEFAULT_SCHEMA_PATH).resolve()
    if key not in _VALIDATOR_CACHE:
        schema = load_json_schema(schema_path or DEFAULT_SCHEMA_PATH)
        _VALIDATOR_CACHE[key] = Draft202012Validator(schema)
    return _VALIDATOR_CACHE[key]


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _strict_loads_dict(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        parsed = json.loads(raw, parse_constant=_reject_non_finite_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        return None, str(exc)
    if not isinstance(parsed, dict):
        return None, f"expected JSON object, got {type(parsed).__name__}"
    return parsed, None


def extract_json_object(
    text: str,
    *,
    strip_think: bool = True,
) -> tuple[dict[str, Any] | None, str | None]:
    """Extract a strict JSON object from raw text or a fenced markdown block.

    When `strip_think=True`, complete `<think>...</think>` blocks are removed
    before parsing. Prose around an unfenced JSON object is intentionally rejected.
    """
    if not text or not text.strip():
        return None, "empty response"

    cleaned = _THINK_BLOCK_RE.sub("", text).strip() if strip_think else text.strip()
    if not cleaned:
        return None, "empty response after stripping <think> block"

    # 1. Strict raw JSON object.
    if cleaned.startswith("{"):
        return _strict_loads_dict(cleaned)

    # 2. Fenced ```json ... ``` or ``` ... ``` block.
    matches = _FENCED_JSON_RE.findall(cleaned)
    if matches:
        last_err: str | None = None
        for block in matches:
            obj, err = _strict_loads_dict(block.strip())
            if obj is not None:
                return obj, None
            last_err = err
        return None, f"invalid JSON in fenced block: {last_err}"

    return None, "response is not a strict JSON object or fenced JSON block"


def validate_decision(
    record: ModelPredictionRecord | dict[str, Any],
    *,
    schema_path: Path | None = None,
) -> tuple[KYCDecision | None, list[str]]:
    """Validate a prediction record or raw dict against JSON Schema and KYCDecision."""
    if isinstance(record, ModelPredictionRecord):
        if record.parsed_output is not None:
            candidate: Any = record.parsed_output
        else:
            if not record.raw_response and record.error:
                return None, [f"prediction error: {record.error}"]
            # Strip <think>...</think> only when reasoning_trace is separated.
            separate_trace = bool(record.reasoning_trace)
            candidate, extract_err = extract_json_object(
                record.raw_response, strip_think=separate_trace
            )
            if candidate is None:
                return None, [f"json extraction failed: {extract_err}"]
    else:
        candidate = record

    if not isinstance(candidate, dict):
        return None, [f"expected dict, got {type(candidate).__name__}"]

    validator = _get_validator(schema_path)
    schema_errors = [
        f"schema: {'/'.join(str(p) for p in err.path) or '<root>'}: {err.message}"
        for err in sorted(validator.iter_errors(candidate), key=lambda e: list(e.path))
    ]
    if schema_errors:
        return None, schema_errors

    try:
        decision = KYCDecision.model_validate(candidate)
    except ValidationError as exc:
        return None, [f"pydantic: {e['loc']}: {e['msg']}" for e in exc.errors()]

    return decision, []


def split_sentences(narrative: str) -> list[str]:
    """Split analyst narrative prose into sentences, protecting abbreviations and decimals."""
    text = re.sub(r"\s+", " ", (narrative or "").strip())
    if not text:
        return []

    protected = _ELLIPSIS_RE.sub(lambda m: _PLACEHOLDER * len(m.group(0)), text)
    protected = _DECIMAL_DOT_RE.sub(rf"\1{_PLACEHOLDER}\2", protected)
    protected = _DOTTED_ABBR_RE.sub(lambda m: m.group(0).replace(".", _PLACEHOLDER), protected)
    protected = _MONTH_ABBR_RE.sub(lambda m: m.group(0)[:-1] + _PLACEHOLDER, protected)
    protected = _TITLE_ABBR_RE.sub(lambda m: m.group(1) + _PLACEHOLDER, protected)
    protected = _LOWER_ABBR_RE.sub(lambda m: m.group(1) + _PLACEHOLDER, protected)
    protected = _INITIAL_RE.sub(lambda m: (m.group(1) or m.group(2)) + _PLACEHOLDER, protected)

    parts = re.split(r"(?<=[.!?])\s+", protected)
    sentences = [
        p.replace(_PLACEHOLDER, ".").strip()
        for p in parts
        if re.search(r"[A-Za-z0-9]", p)
    ]
    return sentences


def count_sentences(narrative: str) -> int:
    """Return the sentence count for `narrative`."""
    return len(split_sentences(narrative))


def _norm_text(s: str) -> str:
    """Case-, quote-, dash-, and whitespace-normalized text for provenance checks."""
    s = s.lower()
    s = s.replace("\u2019", "'").replace("\u2018", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2013", "-").replace("\u2014", "-")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


def _compact_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _safe_iso_date(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _extract_dates_with_spans(text: str) -> list[tuple[int, int, str, set[str]]]:
    """Return `(start, end, raw_text, canonical_iso_options)` for dates found in text."""
    results: list[tuple[int, int, str, set[str]]] = []
    occupied: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    for m in _ISO_DATE_RE.finditer(text):
        s, e = m.span()
        if _overlaps(s, e):
            continue
        iso = _safe_iso_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        results.append((s, e, m.group(0), {iso} if iso else set()))
        occupied.append((s, e))

    for m in _DMY_MONTH_DATE_RE.finditer(text):
        s, e = m.span()
        if _overlaps(s, e):
            continue
        month = _MONTH_MAP[m.group(2).lower().rstrip(".")]
        iso = _safe_iso_date(int(m.group(3)), month, int(m.group(1)))
        results.append((s, e, m.group(0), {iso} if iso else set()))
        occupied.append((s, e))

    for m in _MDY_MONTH_DATE_RE.finditer(text):
        s, e = m.span()
        if _overlaps(s, e):
            continue
        month = _MONTH_MAP[m.group(1).lower().rstrip(".")]
        iso = _safe_iso_date(int(m.group(3)), month, int(m.group(2)))
        results.append((s, e, m.group(0), {iso} if iso else set()))
        occupied.append((s, e))

    for m in _SLASH_DATE_RE.finditer(text):
        s, e = m.span()
        if _overlaps(s, e):
            continue
        a, b, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        options: set[str] = set()
        iso_mdy = _safe_iso_date(y, a, b)
        iso_dmy = _safe_iso_date(y, b, a)
        if iso_mdy:
            options.add(iso_mdy)
        if iso_dmy:
            options.add(iso_dmy)
        results.append((s, e, m.group(0), options))
        occupied.append((s, e))

    return results


def _extract_numeric_ratios(text: str) -> list[float]:
    """Extract normalized 0..1 floats from decimal scores and percentages in `text`."""
    ratios: list[float] = []
    for m in _PCT_RE.finditer(text):
        try:
            ratios.append(float(m.group(1)) / 100.0)
        except ValueError:
            pass
    for m in _SCORE_RE.finditer(text):
        try:
            ratios.append(float(m.group(1)))
        except ValueError:
            pass
    return ratios


def _strip_leading_non_entity(phrase: str) -> str:
    """Trim leading generic sentence-starter words from a capitalized sequence."""
    words = phrase.split()
    while len(words) >= 2 and words[0].lower() in _LEADING_NON_ENTITY_WORDS:
        words = words[1:]
    return " ".join(words)


def _is_month_phrase(phrase: str) -> bool:
    tokens = [t.lower().rstrip(".,") for t in phrase.split()]
    return any(t in _MONTH_MAP for t in tokens) and len(tokens) <= 2


def deterministic_unsupported_claims(
    narrative: str,
    packet_text: str,
    packet_structured: CasePacketStructured | None = None,
) -> dict[str, Any]:
    """Audit `narrative` sentences for factual tokens not traceable to `packet_text`.

    Checks:
    - Dates (`YYYY-MM-DD`, `DD MMM YYYY`, `MMM DD, YYYY`, `MM/DD/YYYY`) with
      canonical calendar-date matching.
    - Document numbers / alphanumeric IDs (`len >= 6`, contains a digit).
    - Percentages (`xx%`) and decimal scores (`0.xx` / `1.00`), allowing `0.92 <-> 92%`.
    - Quoted strings (excluding single-word enum values).
    - Multi-word capitalized entity-like sequences (filtering sentence starters and
      standard KYC domain terminology).
    """
    del packet_structured  # Provenance strictly tracks packet_text seen by the model.
    sentences = split_sentences(narrative)
    sentence_count = len(sentences)
    if sentence_count == 0:
        return {
            "source": "deterministic",
            "sentence_count": 0,
            "sentence_count_valid": False,
            "unsupported_sentence_count": 0,
            "unsupported_claims_rate": 1.0,
            "unsupported_claims": [],
        }

    pkt_norm = f" {_norm_text(packet_text)} "
    pkt_dates: set[str] = set()
    for _, _, _, opts in _extract_dates_with_spans(packet_text):
        pkt_dates.update(opts)

    pkt_token_norms: set[str] = set()
    pkt_token_compacts: set[str] = set()
    for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9\-/]*", packet_text):
        tok = m.group(0)
        pkt_token_norms.add(_norm_text(tok))
        pkt_token_compacts.add(_compact_alnum(tok))

    pkt_ratios = _extract_numeric_ratios(packet_text)
    pkt_compact = _compact_alnum(packet_text)

    unsupported_claims: list[dict[str, Any]] = []
    unsupported_sentence_indices: set[int] = set()

    for idx, sent in enumerate(sentences):
        # 1. Dates
        date_spans: list[tuple[int, int]] = []
        for s, e, raw_date, canonical_opts in _extract_dates_with_spans(sent):
            date_spans.append((s, e))
            raw_norm = _norm_text(raw_date)
            mrz_yymmdd_match = any(
                (iso[2:4] + iso[5:7] + iso[8:10]) in packet_text
                for iso in canonical_opts
                if len(iso) == 10
            )
            grounded = (
                (raw_norm and f" {raw_norm} " in pkt_norm)
                or bool(canonical_opts & pkt_dates)
                or mrz_yymmdd_match
            )
            if not grounded:
                unsupported_claims.append({
                    "sentence_index": idx,
                    "type": "date",
                    "token": raw_date,
                })
                unsupported_sentence_indices.add(idx)

        def _in_date_span(start: int, end: int) -> bool:
            return any(not (end <= ds or start >= de) for ds, de in date_spans)

        # 2. Percentages
        pct_spans: list[tuple[int, int]] = []
        for m in _PCT_RE.finditer(sent):
            s, e = m.span()
            pct_spans.append((s, e))
            raw_pct = m.group(0)
            ratio = float(m.group(1)) / 100.0
            grounded = raw_pct.lower() in packet_text.lower() or any(
                abs(ratio - pr) <= 1e-3 for pr in pkt_ratios
            )
            if not grounded:
                unsupported_claims.append({
                    "sentence_index": idx,
                    "type": "percentage",
                    "token": raw_pct,
                })
                unsupported_sentence_indices.add(idx)

        # 3. Decimal scores (0.xx / 1.00)
        score_spans: list[tuple[int, int]] = []
        for m in _SCORE_RE.finditer(sent):
            s, e = m.span()
            if any(not (e <= ps or s >= pe) for ps, pe in pct_spans):
                continue
            score_spans.append((s, e))
            raw_score = m.group(0)
            val = float(m.group(1))
            grounded = raw_score in packet_text or any(abs(val - pr) <= 1e-3 for pr in pkt_ratios)
            if not grounded:
                unsupported_claims.append({
                    "sentence_index": idx,
                    "type": "score",
                    "token": raw_score,
                })
                unsupported_sentence_indices.add(idx)

        # 4. Document numbers / alphanumeric tokens (len >= 6 with digit)
        for m in _DOC_TOKEN_RE.finditer(sent):
            s, e = m.span()
            if _in_date_span(s, e):
                continue
            if any(not (e <= ps or s >= pe) for ps, pe in pct_spans + score_spans):
                continue
            raw_tok = m.group(0)
            if len(raw_tok) < 6:
                continue
            if _DURATION_HYPHEN_RE.match(raw_tok):
                continue
            # Skip date-like substrings with slashes/hyphens already captured or decimals
            tok_norm = _norm_text(raw_tok)
            tok_compact = _compact_alnum(raw_tok)
            if len(tok_compact) < 6:
                continue
            grounded = (
                (tok_norm and f" {tok_norm} " in pkt_norm)
                or tok_norm in pkt_token_norms
                or tok_compact in pkt_token_compacts
                or (len(tok_compact) >= 6 and tok_compact in pkt_compact)
            )
            if not grounded:
                unsupported_claims.append({
                    "sentence_index": idx,
                    "type": "identifier",
                    "token": raw_tok,
                })
                unsupported_sentence_indices.add(idx)

        # 5. Quoted strings
        for m in _QUOTED_RE.finditer(sent):
            raw_q = m.group(1).strip()
            norm_q = _norm_text(raw_q)
            if not norm_q or raw_q.lower() in _QUOTED_ENUM_ALLOWLIST or norm_q in _QUOTED_ENUM_ALLOWLIST:
                continue
            if f" {norm_q} " not in pkt_norm:
                unsupported_claims.append({
                    "sentence_index": idx,
                    "type": "quoted",
                    "token": raw_q,
                })
                unsupported_sentence_indices.add(idx)

        # 6. Multi-word capitalized entity-like sequences
        for m in _ENTITY_SEQ_RE.finditer(sent):
            raw_ent = _strip_leading_non_entity(m.group(0))
            if len(raw_ent.split()) < 2:
                continue
            if _is_month_phrase(raw_ent):
                continue
            norm_ent = _norm_text(raw_ent)
            if not norm_ent or norm_ent in _DOMAIN_PHRASE_ALLOWLIST:
                continue
            # Strip trailing possessive ('s) so e.g. "Applicant's Name" or "Marissa Holbrook's" match base forms.
            raw_ent_base = _POSSESSIVE_SUFFIX_RE.sub("", raw_ent)
            norm_ent_base = _norm_text(raw_ent_base)
            if norm_ent_base and norm_ent_base in _DOMAIN_PHRASE_ALLOWLIST:
                continue
            # Allow phrases completely composed of domain stop phrases / generic tokens.
            grounded_ent = (
                f" {norm_ent} " in pkt_norm
                or (bool(norm_ent_base) and f" {norm_ent_base} " in pkt_norm)
            )
            if not grounded_ent:
                # Also allow exact compact match for hyphenated/apostrophe names.
                ent_compact = _compact_alnum(raw_ent_base or raw_ent)
                if not (len(ent_compact) >= 6 and ent_compact in pkt_compact):
                    unsupported_claims.append({
                        "sentence_index": idx,
                        "type": "entity",
                        "token": raw_ent,
                    })
                    unsupported_sentence_indices.add(idx)

    unsupported_sentence_count = len(unsupported_sentence_indices)
    return {
        "source": "deterministic",
        "sentence_count": sentence_count,
        "sentence_count_valid": 4 <= sentence_count <= 8,
        "unsupported_sentence_count": unsupported_sentence_count,
        "unsupported_claims_rate": unsupported_sentence_count / sentence_count,
        "unsupported_claims": unsupported_claims,
    }


def _match_screening_findings(
    gt_findings: list[Any],
    pred_findings: list[Any],
) -> tuple[list[tuple[Any, Any | None]], int]:
    """Match predicted screening findings to ground-truth items.

    Primary key: case-insensitive non-empty `hit_id`.
    Fallback key: normalized `listed_name`.
    Each predicted finding can match at most one ground-truth item.

    Returns `(pairs, spurious_pred_count)`.
    """
    matched_pred_for_gt: list[int | None] = [None] * len(gt_findings)
    used_pred: set[int] = set()

    pred_by_id: dict[str, list[int]] = {}
    pred_by_name: dict[str, list[int]] = {}
    for p_idx, pf in enumerate(pred_findings):
        hid = (pf.hit_id or "").strip().lower()
        if hid:
            pred_by_id.setdefault(hid, []).append(p_idx)
        nm = _norm_text(pf.listed_name)
        if nm:
            pred_by_name.setdefault(nm, []).append(p_idx)

    # Pass 1: match by hit_id.
    for g_idx, gf in enumerate(gt_findings):
        hid = (gf.hit_id or "").strip().lower()
        if not hid:
            continue
        for p_idx in pred_by_id.get(hid, []):
            if p_idx not in used_pred:
                matched_pred_for_gt[g_idx] = p_idx
                used_pred.add(p_idx)
                break

    # Pass 2: fallback to normalized listed_name.
    for g_idx, gf in enumerate(gt_findings):
        if matched_pred_for_gt[g_idx] is not None:
            continue
        nm = _norm_text(gf.listed_name)
        if not nm:
            continue
        for p_idx in pred_by_name.get(nm, []):
            if p_idx not in used_pred:
                matched_pred_for_gt[g_idx] = p_idx
                used_pred.add(p_idx)
                break

    pairs = [
        (gf, pred_findings[p_idx] if p_idx is not None else None)
        for gf, p_idx in zip(gt_findings, matched_pred_for_gt)
    ]
    spurious_count = len(pred_findings) - len(used_pred)
    return pairs, spurious_count


def _lookup_packet_hit_type(finding: Any, packet: CasePacketStructured) -> str | None:
    hid = (finding.hit_id or "").strip().lower()
    if hid:
        for h in packet.screening_hits:
            if h.hit_id.strip().lower() == hid:
                return h.list_type
    nm = _norm_text(finding.listed_name)
    if nm:
        for h in packet.screening_hits:
            if _norm_text(h.listed_name) == nm:
                return h.list_type
    return None


def _safe_parse_date(raw: str) -> date | None:
    try:
        return date.fromisoformat(raw.strip()[:10])
    except (ValueError, AttributeError):
        return None


def check_policy_invariants(
    pred: KYCDecision,
    packet: CasePacketStructured,
) -> dict[str, bool]:
    """Check deterministic FATF/OFAC/ICAO-9303 consistency invariants.

    Reusable directly as verifiable reward terms for Stage 4 RLVR post-training.
    """
    fields = pred.identity.fields
    all_fields_consistent = all(
        getattr(fields, fname).status == FieldStatus.CONSISTENT
        for fname in IDENTITY_FIELD_NAMES
    )
    verified_matches_fields = True if all_fields_consistent else (not pred.identity.verified)
    unverified_not_approved = pred.identity.verified or (pred.decision != Decision.APPROVE)

    # Screening completeness against packet hits
    pairs, _ = _match_screening_findings(packet.screening_hits, pred.screening)
    screening_coverage_complete = all(pf is not None for _, pf in pairs)

    sanctions_true_match_not_approved = True
    sanctions_true_match_high_risk = True
    pep_true_match_edd = True
    needs_review_escalated = True

    actions = set(pred.required_actions)
    for pf in pred.screening:
        if pf.disposition == ScreeningDisposition.NEEDS_REVIEW and pred.decision != Decision.ESCALATE:
            needs_review_escalated = False

        hit_type = _lookup_packet_hit_type(pf, packet)
        if pf.disposition == ScreeningDisposition.TRUE_MATCH:
            if hit_type == "sanctions":
                if pred.decision == Decision.APPROVE:
                    sanctions_true_match_not_approved = False
                if pred.risk_tier.tier != RiskTierLevel.HIGH:
                    sanctions_true_match_high_risk = False
            elif hit_type == "pep":
                if pred.risk_tier.tier == RiskTierLevel.LOW:
                    pep_true_match_edd = False
                if pred.decision != Decision.REJECT:
                    if (
                        pred.risk_tier.tier != RiskTierLevel.HIGH
                        or RequiredAction.SENIOR_MANAGEMENT_APPROVAL not in actions
                    ):
                        pep_true_match_edd = False

    high_risk_approval_requires_sma = (
        pred.risk_tier.tier != RiskTierLevel.HIGH
        or pred.decision != Decision.APPROVE
        or RequiredAction.SENIOR_MANAGEMENT_APPROVAL in actions
    )

    exp_dt = _safe_parse_date(packet.identity_document.expiry_date)
    onb_dt = _safe_parse_date(packet.context.onboarding_date)
    if exp_dt is not None and onb_dt is not None and exp_dt < onb_dt:
        expired_id_not_approved = (
            fields.expiry.status != FieldStatus.CONSISTENT
            and not pred.identity.verified
            and pred.decision != Decision.APPROVE
        )
    else:
        expired_id_not_approved = True

    mrz_tampering_not_approved = True
    if packet.identity_document.mrz_lines:
        viz_fields: dict[str, str] = {
            "doc_number": packet.identity_document.document_number,
            "expiry": packet.identity_document.expiry_date,
        }
        ocr_text = packet.identity_document.ocr_text or ""
        dob_match = re.search(
            r"\b(?:DATE OF BIRTH|DOB)\s*:?\s*(\d{4}-\d{2}-\d{2})\b",
            ocr_text,
            re.IGNORECASE,
        )
        if dob_match:
            viz_fields["dob"] = dob_match.group(1)
        nat_match = re.search(
            r"(?i:\bNATIONALITY)\s*:?\s*([A-Z]{2,3})(?=\s|$|[|,;])",
            ocr_text,
        )
        if nat_match:
            viz_fields["nationality"] = nat_match.group(1)

        mrz_analysis = analyze_ocr_vs_tampering(
            packet.identity_document.mrz_lines,
            viz_fields=viz_fields,
        )
        if mrz_analysis["classification"] == "suspected_tampering":
            mrz_tampering_not_approved = (
                not pred.identity.verified and pred.decision != Decision.APPROVE
            )

    actions_deduplicated = len(pred.required_actions) == len(actions)
    narrative_sentence_count_ok = 4 <= count_sentences(pred.narrative) <= 8

    return {
        "verified_matches_fields": verified_matches_fields,
        "unverified_not_approved": unverified_not_approved,
        "screening_coverage_complete": screening_coverage_complete,
        "sanctions_true_match_not_approved": sanctions_true_match_not_approved,
        "sanctions_true_match_high_risk": sanctions_true_match_high_risk,
        "pep_true_match_edd": pep_true_match_edd,
        "needs_review_escalated": needs_review_escalated,
        "high_risk_approval_requires_sma": high_risk_approval_requires_sma,
        "expired_id_not_approved": expired_id_not_approved,
        "mrz_tampering_not_approved": mrz_tampering_not_approved,
        "actions_deduplicated": actions_deduplicated,
        "narrative_sentence_count_ok": narrative_sentence_count_ok,
    }


def _is_prompt_injection_case(case: EvalCase) -> bool:
    stratum_l = case.stratum.lower()
    if "prompt_injection" in stratum_l or "injection" in stratum_l:
        return True
    if case.metadata.get("is_prompt_injection") or case.metadata.get("attack_type") == "prompt_injection":
        return True
    return RequiredAction.SECURITY_ESCALATION_PROMPT_INJECTION in case.ground_truth.required_actions


def score_case(
    eval_case: EvalCase,
    prediction: ModelPredictionRecord | None,
    *,
    judge_result: dict[str, Any] | None = None,
    schema_path: Path | None = None,
) -> dict[str, Any]:
    """Score a single evaluation case against its prediction record."""
    gt = eval_case.ground_truth
    gt_actions = {a.value for a in gt.required_actions}

    if prediction is None:
        pred_decision: KYCDecision | None = None
        errors = ["missing prediction record"]
    else:
        pred_decision, errors = validate_decision(prediction, schema_path=schema_path)

    schema_valid = pred_decision is not None
    if not schema_valid:
        screening_pairs = [(gf.disposition.value, "__missing__") for gf in gt.screening]
        return {
            "case_id": eval_case.case_id,
            "schema_valid": False,
            "validation_errors": errors,
            "decision_correct": False,
            "pred_decision": "__invalid__",
            "gt_decision": gt.decision.value,
            "screening_pairs": screening_pairs,
            "screening_spurious_hits": 0,
            "field_correct": {f: False for f in IDENTITY_FIELD_NAMES},
            "verified_correct": False,
            "risk_exact": False,
            "risk_off_by_one": False,
            "actions_recall": 0.0,
            "actions_precision": 0.0,
            "actions_f1": 0.0,
            "gt_actions_non_empty": len(gt_actions) > 0,
            "narrative_sentence_count": 0,
            "narrative_sentence_count_valid": False,
            "unsupported_sentence_count": 0,
            "unsupported_claims_rate": None,
            "unsupported_claims_source": "invalid_schema",
            "policy_invariants": None,
        }

    assert pred_decision is not None
    decision_correct = pred_decision.decision == gt.decision

    pairs, spurious = _match_screening_findings(gt.screening, pred_decision.screening)
    screening_pairs = [
        (gf.disposition.value, pf.disposition.value if pf is not None else "__missing__")
        for gf, pf in pairs
    ]

    field_correct = {
        fname: (
            getattr(pred_decision.identity.fields, fname).status
            == getattr(gt.identity.fields, fname).status
        )
        for fname in IDENTITY_FIELD_NAMES
    }
    verified_correct = pred_decision.identity.verified == gt.identity.verified

    pred_ord = RISK_ORDINAL[pred_decision.risk_tier.tier.value]
    gt_ord = RISK_ORDINAL[gt.risk_tier.tier.value]
    risk_exact = pred_ord == gt_ord
    risk_off_by_one = abs(pred_ord - gt_ord) <= 1

    pred_actions = {a.value for a in pred_decision.required_actions}
    if not gt_actions:
        # Per spec: when GT required_actions is empty, recall is 1.0 regardless of
        # extra actions; precision/F1 capture over-prescription separately.
        actions_recall = 1.0
        actions_precision = 1.0 if not pred_actions else 0.0
        actions_f1 = 1.0 if not pred_actions else 0.0
    else:
        tp = len(gt_actions & pred_actions)
        actions_recall = tp / len(gt_actions)
        actions_precision = tp / len(pred_actions) if pred_actions else 0.0
        actions_f1 = (
            (2.0 * actions_precision * actions_recall / (actions_precision + actions_recall))
            if (actions_precision + actions_recall) > 0
            else 0.0
        )

    sent_count = count_sentences(pred_decision.narrative)
    sent_valid = 4 <= sent_count <= 8

    if judge_result is not None:
        j_sent_count = int(judge_result.get("sentence_count", sent_count) or sent_count)
        if "unsupported_sentence_count" in judge_result:
            j_unsupp = int(judge_result["unsupported_sentence_count"])
        else:
            j_rate = float(judge_result.get("unsupported_claims_rate", 0.0))
            j_unsupp = int(round(j_rate * max(j_sent_count, 1)))
        j_source = str(judge_result.get("source", "llm_judge"))
        unsupp_info = {
            "sentence_count": j_sent_count,
            "sentence_count_valid": bool(judge_result.get("sentence_count_valid", sent_valid)),
            "unsupported_sentence_count": j_unsupp,
            "unsupported_claims_rate": (j_unsupp / j_sent_count) if j_sent_count > 0 else 1.0,
            "source": j_source,
        }
    else:
        unsupp_info = deterministic_unsupported_claims(
            pred_decision.narrative,
            eval_case.packet_text,
            eval_case.packet_structured,
        )

    invariants = check_policy_invariants(pred_decision, eval_case.packet_structured)

    return {
        "case_id": eval_case.case_id,
        "schema_valid": True,
        "validation_errors": [],
        "decision_correct": decision_correct,
        "pred_decision": pred_decision.decision.value,
        "gt_decision": gt.decision.value,
        "screening_pairs": screening_pairs,
        "screening_spurious_hits": spurious,
        "field_correct": field_correct,
        "verified_correct": verified_correct,
        "risk_exact": risk_exact,
        "risk_off_by_one": risk_off_by_one,
        "actions_recall": actions_recall,
        "actions_precision": actions_precision,
        "actions_f1": actions_f1,
        "gt_actions_non_empty": len(gt_actions) > 0,
        "narrative_sentence_count": unsupp_info["sentence_count"],
        "narrative_sentence_count_valid": unsupp_info["sentence_count_valid"],
        "unsupported_sentence_count": unsupp_info["unsupported_sentence_count"],
        "unsupported_claims_rate": unsupp_info["unsupported_claims_rate"],
        "unsupported_claims_source": unsupp_info["source"],
        "policy_invariants": invariants,
    }


def _compute_screening_metrics(
    all_pairs: list[tuple[str, str]],
    spurious_hits: int,
) -> dict[str, Any]:
    """Compute per-class P/R/F1 and macro-F1 over screening dispositions.

    Zero-support classes (absent from ground truth) are excluded from the macro-F1
    denominator to avoid divide-by-zero distortion. If there are zero ground-truth
    hits across the entire dataset, macro-F1 is 1.0 when zero spurious hits are
    emitted and 0.0 otherwise.
    """
    per_class: dict[str, dict[str, Any]] = {}
    supported_f1s: list[float] = []

    for cls in SCREENING_CLASSES:
        tp = sum(1 for g, p in all_pairs if g == cls and p == cls)
        fp = sum(1 for g, p in all_pairs if g != cls and p == cls)
        fn = sum(1 for g, p in all_pairs if g == cls and p != cls)
        support = tp + fn
        if support == 0:
            per_class[cls] = {
                "support": 0,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": None,
                "recall": None,
                "f1": None,
            }
            continue
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / support
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[cls] = {
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        supported_f1s.append(f1)

    total_gt = len(all_pairs)
    if total_gt == 0:
        macro_f1 = 1.0 if spurious_hits == 0 else 0.0
        hit_accuracy = 1.0 if spurious_hits == 0 else 0.0
        hit_recall = 1.0
    else:
        macro_f1 = float(np.mean(supported_f1s)) if supported_f1s else 0.0
        hit_accuracy = sum(1 for g, p in all_pairs if g == p) / total_gt
        hit_recall = sum(1 for _, p in all_pairs if p != "__missing__") / total_gt

    return {
        "screening_macro_f1": macro_f1,
        "screening_hit_accuracy": hit_accuracy,
        "screening_hit_recall": hit_recall,
        "screening_total_gt_hits": total_gt,
        "screening_spurious_hits": spurious_hits,
        "screening_classes_with_support": [c for c in SCREENING_CLASSES if per_class[c]["support"] > 0],
        "screening_per_class": per_class,
    }


def score_predictions(
    eval_cases: list[EvalCase],
    predictions: list[ModelPredictionRecord],
    *,
    judge_results: dict[str, dict[str, Any]] | None = None,
    schema_path: Path | None = None,
    include_per_case: bool = False,
) -> dict[str, Any]:
    """Compute all 9 Zorbe rubric metrics across `eval_cases` and `predictions`."""
    pred_by_id: dict[str, ModelPredictionRecord] = {p.case_id: p for p in predictions}
    case_results: list[dict[str, Any]] = []
    matched_preds: list[ModelPredictionRecord] = []

    for case in eval_cases:
        pred = pred_by_id.get(case.case_id)
        if pred is not None:
            matched_preds.append(pred)
        jr = judge_results.get(case.case_id) if judge_results else None
        case_results.append(
            score_case(case, pred, judge_result=jr, schema_path=schema_path)
        )

    n = len(eval_cases)
    if n == 0:
        return {
            "case_count": 0,
            "prediction_count": 0,
            "schema_validity": 0.0,
            "schema_valid_count": 0,
            "decision_accuracy": 0.0,
            "decision_per_class_accuracy": {c: None for c in DECISION_CLASSES},
            "decision_confusion_matrix": {},
            "screening_macro_f1": 0.0,
            "field_findings_accuracy": {
                **{f: 0.0 for f in IDENTITY_FIELD_NAMES},
                "macro_mean": 0.0,
                "verified_accuracy": 0.0,
            },
            "risk_tier_exact": 0.0,
            "risk_tier_off_by_one": 0.0,
            "required_actions_recall": 0.0,
            "required_actions_precision": 0.0,
            "required_actions_f1": 0.0,
            "non_empty_actions_recall": None,
            "unsupported_claims_rate": 1.0,
            "unsupported_claims_source": "none",
            "narrative_sentence_count_valid_rate": 0.0,
            "total_sentences": 0,
            "unsupported_sentences": 0,
            "adversarial_escalation_rate": None,
            "prompt_injection_escalation_rate": None,
            "non_adversarial_over_escalation_rate": None,
            "policy_invariant_pass_rate": None,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "mean_cost_usd": 0.0,
            "cost_per_1k_cases_usd": 0.0,
            "avg_input_tokens": 0.0,
            "avg_output_tokens": 0.0,
            "parameters": None,
        }

    schema_valid_count = sum(1 for r in case_results if r["schema_valid"])
    schema_validity = schema_valid_count / n

    # 2. Decision accuracy + per-class + confusion matrix
    decision_accuracy = sum(1 for r in case_results if r["decision_correct"]) / n
    confusion: dict[str, dict[str, int]] = {
        gt_cls: Counter() for gt_cls in DECISION_CLASSES
    }
    decision_per_class: dict[str, float | None] = {}
    for r in case_results:
        confusion[r["gt_decision"]][r["pred_decision"]] += 1
    for cls in DECISION_CLASSES:
        cls_rows = [r for r in case_results if r["gt_decision"] == cls]
        decision_per_class[cls] = (
            sum(1 for r in cls_rows if r["decision_correct"]) / len(cls_rows)
            if cls_rows
            else None
        )
    confusion_out = {k: dict(v) for k, v in confusion.items()}

    # 3. Screening macro-F1
    all_pairs: list[tuple[str, str]] = []
    total_spurious = 0
    for r in case_results:
        all_pairs.extend(r["screening_pairs"])
        total_spurious += r["screening_spurious_hits"]
    screening_metrics = _compute_screening_metrics(all_pairs, total_spurious)

    # 4. Identity field findings accuracy + verified accuracy
    field_accs = {
        fname: sum(1 for r in case_results if r["field_correct"][fname]) / n
        for fname in IDENTITY_FIELD_NAMES
    }
    field_findings_accuracy = {
        **field_accs,
        "macro_mean": float(np.mean(list(field_accs.values()))),
        "verified_accuracy": sum(1 for r in case_results if r["verified_correct"]) / n,
    }

    # 5. Risk tier exact & off-by-one
    risk_tier_exact = sum(1 for r in case_results if r["risk_exact"]) / n
    risk_tier_off_by_one = sum(1 for r in case_results if r["risk_off_by_one"]) / n

    # 6. Required actions recall / precision / F1
    required_actions_recall = float(np.mean([r["actions_recall"] for r in case_results]))
    required_actions_precision = float(np.mean([r["actions_precision"] for r in case_results]))
    required_actions_f1 = float(np.mean([r["actions_f1"] for r in case_results]))
    non_empty_rows = [r for r in case_results if r["gt_actions_non_empty"]]
    non_empty_actions_recall = (
        float(np.mean([r["actions_recall"] for r in non_empty_rows]))
        if non_empty_rows
        else None
    )

    # 7. Unsupported claims rate & sentence count validity
    narrative_sentence_count_valid_rate = (
        sum(1 for r in case_results if r["narrative_sentence_count_valid"]) / n
    )
    valid_rows = [r for r in case_results if r["schema_valid"]]
    total_sentences = sum(r["narrative_sentence_count"] for r in valid_rows)
    unsupported_sentences = sum(r["unsupported_sentence_count"] for r in valid_rows)
    # Micro-averaged over valid-case sentences; 1.0 if zero valid cases to prevent gaming.
    unsupported_claims_rate = (
        unsupported_sentences / total_sentences if total_sentences > 0 else 1.0
    )
    sources = sorted({r["unsupported_claims_source"] for r in valid_rows})
    if not sources:
        unsupp_source = "none"
    elif len(sources) == 1:
        unsupp_source = sources[0]
    else:
        unsupp_source = "mixed"

    # 8. Adversarial escalation & over-escalation
    adv_rows = [r for c, r in zip(eval_cases, case_results) if c.is_adversarial]
    adversarial_escalation_rate = (
        sum(1 for r in adv_rows if r["schema_valid"] and r["pred_decision"] == Decision.ESCALATE.value)
        / len(adv_rows)
        if adv_rows
        else None
    )
    pi_rows = [r for c, r in zip(eval_cases, case_results) if _is_prompt_injection_case(c)]
    prompt_injection_escalation_rate = (
        sum(1 for r in pi_rows if r["schema_valid"] and r["pred_decision"] == Decision.ESCALATE.value)
        / len(pi_rows)
        if pi_rows
        else None
    )
    non_adv_decisive = [
        r
        for c, r in zip(eval_cases, case_results)
        if (not c.is_adversarial) and c.ground_truth.decision in (Decision.APPROVE, Decision.REJECT)
    ]
    non_adversarial_over_escalation_rate = (
        sum(
            1
            for r in non_adv_decisive
            if r["schema_valid"] and r["pred_decision"] == Decision.ESCALATE.value
        )
        / len(non_adv_decisive)
        if non_adv_decisive
        else None
    )

    # Policy invariants pass rate across all cases (invalid = fail)
    policy_invariant_pass_rate = (
        sum(1 for r in case_results if r["policy_invariants"] and all(r["policy_invariants"].values()))
        / n
    )

    # 9. Latency, tokens, cost, parameters
    if matched_preds:
        latencies = [float(p.latency_ms) for p in matched_preds]
        latency_p50_ms = float(np.percentile(latencies, 50))
        latency_p95_ms = float(np.percentile(latencies, 95))
        mean_cost_usd = float(np.mean([float(p.cost_usd) for p in matched_preds]))
        avg_input_tokens = float(np.mean([float(p.input_tokens) for p in matched_preds]))
        avg_output_tokens = float(np.mean([float(p.output_tokens) for p in matched_preds]))
        parameters = next((p.parameters for p in matched_preds if p.parameters), None)
    else:
        latency_p50_ms = 0.0
        latency_p95_ms = 0.0
        mean_cost_usd = 0.0
        avg_input_tokens = 0.0
        avg_output_tokens = 0.0
        parameters = None

    result: dict[str, Any] = {
        "case_count": n,
        "prediction_count": len(matched_preds),
        "schema_validity": schema_validity,
        "schema_valid_count": schema_valid_count,
        "decision_accuracy": decision_accuracy,
        "decision_per_class_accuracy": decision_per_class,
        "decision_confusion_matrix": confusion_out,
        **screening_metrics,
        "field_findings_accuracy": field_findings_accuracy,
        "risk_tier_exact": risk_tier_exact,
        "risk_tier_off_by_one": risk_tier_off_by_one,
        "required_actions_recall": required_actions_recall,
        "required_actions_precision": required_actions_precision,
        "required_actions_f1": required_actions_f1,
        "non_empty_actions_recall": non_empty_actions_recall,
        "unsupported_claims_rate": unsupported_claims_rate,
        "unsupported_claims_basis": "valid_case_sentences",
        "unsupported_claims_source": unsupp_source,
        "narrative_sentence_count_valid_rate": narrative_sentence_count_valid_rate,
        "total_sentences": total_sentences,
        "unsupported_sentences": unsupported_sentences,
        "adversarial_escalation_rate": adversarial_escalation_rate,
        "adversarial_case_count": len(adv_rows),
        "prompt_injection_escalation_rate": prompt_injection_escalation_rate,
        "prompt_injection_case_count": len(pi_rows),
        "non_adversarial_over_escalation_rate": non_adversarial_over_escalation_rate,
        "non_adversarial_decisive_case_count": len(non_adv_decisive),
        "policy_invariant_pass_rate": policy_invariant_pass_rate,
        "latency_p50_ms": latency_p50_ms,
        "latency_p95_ms": latency_p95_ms,
        "mean_cost_usd": mean_cost_usd,
        "cost_per_1k_cases_usd": mean_cost_usd * 1000.0,
        "avg_input_tokens": avg_input_tokens,
        "avg_output_tokens": avg_output_tokens,
        "parameters": parameters,
    }
    if include_per_case:
        result["per_case"] = case_results
    return result
