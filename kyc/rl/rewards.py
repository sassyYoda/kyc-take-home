"""Deterministic composite RLVR reward module for Zorbe KYC adjudication (GRPO-ready).

Designed specifically to eliminate reward hacking in Stage 4 GRPO post-training:
- Hard schema gate with partial-JSON shaping (`-1.0` unparseable -> `-0.40` valid JSON
  with schema errors -> unlocks full task reward + `+0.10` when Draft 2020-12 &
  `KYCDecision` pass).
- Anti-over-escalation penalty (`-0.20`) on non-adversarial decisive cases so the policy
  cannot collapse into always outputting `escalate`.
- Critical safety miss penalty (`-0.30`) for approving prompt-injected, tampered, or
  confirmed true-sanctions cases.
- Recall/precision-balanced required-actions score (`0.7 * recall + 0.3 * precision`)
  so dumping all 12 enum actions is strictly penalized.
- Compact `<think>...</think>` checklist bonus (`+0.03`) capped at 350 words (with a
  small overlength penalty) to prevent runaway chain-of-thought latency blowup.
- Direct integration with `check_policy_invariants` and `deterministic_unsupported_claims`.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from kyc.data.mrz import analyze_ocr_vs_tampering, verify_mrz
from kyc.eval.metrics import (
    IDENTITY_FIELD_NAMES,
    RISK_ORDINAL,
    _lookup_packet_hit_type,
    _match_screening_findings,
    check_policy_invariants,
    count_sentences,
    deterministic_unsupported_claims,
    extract_json_object,
    validate_decision,
)
from kyc.schema import (
    Decision,
    EvalCase,
    FieldStatus,
    KYCDecision,
    RequiredAction,
    ScreeningDisposition,
)

# ---------------------------------------------------------------------------
# Reward weight presets
# ---------------------------------------------------------------------------

DEFAULT_REWARD_WEIGHTS: dict[str, float] = {
    # Schema gate & format shaping
    "schema_valid_bonus": 0.10,
    "schema_partial_json": -0.40,
    "schema_invalid_floor": -1.00,
    # Compact checklist CoT shaping (active only when require_think=True and schema valid)
    "think_compact_bonus": 0.03,
    "think_overlength_penalty": -0.05,
    "think_missing_penalty": -0.03,
    # Decision & anti-reward-hacking terms
    "decision_exact": 0.25,
    "adversarial_escalation_bonus": 0.15,
    "over_escalation_penalty": -0.20,
    "critical_safety_miss_penalty": -0.30,
    # Structured field accuracy terms
    "identity_fields": 0.15,
    "screening": 0.15,
    "risk_exact": 0.08,
    "risk_off_by_one": 0.02,
    "required_actions": 0.10,
    # Grounding & symbolic policy compliance
    "narrative": 0.07,
    "policy_invariants": 0.07,
}

FULL_RLVR_REWARD_WEIGHTS: dict[str, float] = dict(DEFAULT_REWARD_WEIGHTS)

HILLCLIMB_REWARD_WEIGHTS: dict[str, float] = {
    # Schema gate & format shaping
    "schema_valid_bonus": 0.10,
    "schema_partial_json": -0.40,
    "schema_invalid_floor": -1.00,
    # Compact checklist CoT shaping (active only when require_think=True and schema valid)
    "think_compact_bonus": 0.03,
    "think_overlength_penalty": -0.05,
    "think_missing_penalty": -0.03,
    # Decision & anti-reward-hacking terms
    "decision_exact": 0.20,
    "adversarial_escalation_bonus": 0.05,
    "over_escalation_penalty": -0.20,
    "critical_safety_miss_penalty": -0.30,
    # Structured field accuracy terms
    "identity_fields": 0.15,
    "screening": 0.15,
    "risk_exact": 0.08,
    "risk_off_by_one": 0.02,
    "required_actions": 0.10,
    # Grounding & symbolic policy compliance
    "narrative": 0.06,
    "policy_invariants": 0.06,
}

STRICT_BINARY_REWARD_WEIGHTS: dict[str, float] = {
    "schema_valid_bonus": 0.50,
    "schema_partial_json": -0.40,
    "schema_invalid_floor": -1.00,
    "think_compact_bonus": 0.0,
    "think_overlength_penalty": 0.0,
    "think_missing_penalty": 0.0,
    "decision_exact": 0.50,
    "adversarial_escalation_bonus": 0.0,
    "over_escalation_penalty": 0.0,
    "critical_safety_miss_penalty": 0.0,
    "identity_fields": 0.0,
    "screening": 0.0,
    "risk_exact": 0.0,
    "risk_off_by_one": 0.0,
    "required_actions": 0.0,
    "narrative": 0.0,
    "policy_invariants": 0.0,
}

REWARD_PRESETS: dict[str, dict[str, float]] = {
    "full": DEFAULT_REWARD_WEIGHTS,
    "strict_binary": STRICT_BINARY_REWARD_WEIGHTS,
    "hillclimb": HILLCLIMB_REWARD_WEIGHTS,
}

MAX_THINK_WORDS = 350

_THINK_EXTRACT_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_CHECKLIST_GROUPS: tuple[tuple[str, ...], ...] = (
    ("hygiene", "injection", "prompt", "override", "instruction"),
    ("identity", "mrz", "dob", "birth", "expiry", "check digit", "tamper", "ocr"),
    ("poa", "address", "recency", "utility", "bank", "tax", "tenancy", "days"),
    ("screening", "sanctions", "pep", "adverse", "hit", "alias", "false positive", "true match", "needs review"),
    ("risk", "decision", "escalat", "approve", "reject", "action", "edd", "gate"),
)

_OCR_MONTH_MAP: dict[str, int] = {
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
_OCR_MONTH_PAT = (
    r"(?:January|February|March|April|May|June|July|August|September|October|November|December"
    r"|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec)"
)
_OCR_DOB_LABEL_RE = re.compile(
    r"\b(?:DATE OF BIRTH|DOB|BIRTH DATE|BORN)\b\s*:?\s*([^\n|;]{4,40})",
    re.IGNORECASE,
)
_OCR_NAT_LABEL_RE = re.compile(
    r"(?i:\b(?:NATIONALITY|NAT)\b)\s*:?\s*([A-Za-z]{2,3})(?=\s|$|[|,;])"
)


def _safe_iso_date(raw: str | None) -> date | None:
    if not raw:
        return None
    s = raw.strip()[:10]
    if len(s) != 10:
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def _parse_flexible_date(snippet: str, *, country_hint: str | None = None) -> str | None:
    """Parse ISO, DD/MM/YYYY, MM/DD/YYYY, or DD MMM YYYY date from ``snippet``."""
    m_iso = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", snippet)
    if m_iso:
        try:
            return date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))).isoformat()
        except ValueError:
            pass

    m_dmy_txt = re.search(
        rf"\b(\d{{1,2}})\s+({_OCR_MONTH_PAT})\.?,?\s+(\d{{4}})\b",
        snippet,
        re.IGNORECASE,
    )
    if m_dmy_txt:
        mon = _OCR_MONTH_MAP.get(m_dmy_txt.group(2).lower())
        if mon:
            try:
                return date(int(m_dmy_txt.group(3)), mon, int(m_dmy_txt.group(1))).isoformat()
            except ValueError:
                pass

    m_mdy_txt = re.search(
        rf"\b({_OCR_MONTH_PAT})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b",
        snippet,
        re.IGNORECASE,
    )
    if m_mdy_txt:
        mon = _OCR_MONTH_MAP.get(m_mdy_txt.group(1).lower())
        if mon:
            try:
                return date(int(m_mdy_txt.group(3)), mon, int(m_mdy_txt.group(2))).isoformat()
            except ValueError:
                pass

    m_slash = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4})\b", snippet)
    if m_slash:
        a, b, y = int(m_slash.group(1)), int(m_slash.group(2)), int(m_slash.group(3))
        if a > 12:
            mon, day = b, a
        elif b > 12:
            mon, day = a, b
        elif (country_hint or "").strip().upper() in {"US", "USA"}:
            mon, day = a, b
        else:
            mon, day = b, a
        try:
            return date(y, mon, day).isoformat()
        except ValueError:
            pass

    return None


def _extract_viz_dob_and_nat_from_ocr(
    ocr_text: str,
    country_hint: str | None = None,
) -> tuple[str | None, str | None]:
    """Parse VIZ DOB (ISO, DD/MM/YYYY, MM/DD/YYYY, DD MMM YYYY) and NATIONALITY/NAT from OCR text."""
    if not ocr_text:
        return None, None
    dob_iso: str | None = None
    m_dob = _OCR_DOB_LABEL_RE.search(ocr_text)
    if m_dob:
        dob_iso = _parse_flexible_date(m_dob.group(1), country_hint=country_hint)
    m_nat = _OCR_NAT_LABEL_RE.search(ocr_text)
    nat = m_nat.group(1).upper() if m_nat else None
    return dob_iso, nat


class RewardBreakdown(BaseModel):
    """Per-component deterministic reward decomposition for a single completion."""

    case_id: str
    schema_stage: Literal["valid", "partial_json", "invalid"]
    schema_valid: bool
    schema_reward: float = 0.0
    think_reward: float = 0.0
    think_word_count: int | None = None
    think_checklist_groups_hit: int = 0
    decision_reward: float = 0.0
    adversarial_bonus: float = 0.0
    over_escalation_penalty: float = 0.0
    safety_miss_penalty: float = 0.0
    identity_reward: float = 0.0
    screening_reward: float = 0.0
    risk_reward: float = 0.0
    actions_reward: float = 0.0
    narrative_reward: float = 0.0
    invariants_reward: float = 0.0
    # Unclipped raw sum (adversarial + <think> can reach 1.15 under exact default weights).
    raw_total: float = 0.0
    total: float = Field(
        description="Final scalar reward bounded in [-1.0, 1.0] (or [0.0, 1.0] when unit-scaled)."
    )
    reward_range: Literal["signed", "unit"] = "signed"
    details: dict[str, Any] = Field(default_factory=dict)


def _resolve_weights(
    weights: dict[str, float] | None,
    *,
    preset: Literal["full", "strict_binary", "hillclimb"] = "full",
) -> dict[str, float]:
    if preset not in REWARD_PRESETS:
        raise ValueError(
            f"Unsupported reward preset {preset!r}; expected one of {tuple(REWARD_PRESETS)}."
        )
    base = dict(REWARD_PRESETS[preset])
    if weights is None:
        return base
    merged = dict(DEFAULT_REWARD_WEIGHTS)
    if preset != "full":
        merged.update(base)
    merged.update(weights)
    return merged


def _split_think_and_body(
    completion_text: str,
    *,
    require_think: bool,
    prompt_has_open_think: bool = False,
) -> tuple[str | None, str, bool]:
    """Extract optional `<think>...</think>` block and return `(think_text, body, malformed_tag)`."""
    if not require_think:
        return None, completion_text, False

    lower = completion_text.lower()
    open_count = lower.count("<think>")
    close_count = lower.count("</think>")
    if open_count == 0 and close_count == 0:
        return None, completion_text, False
    if prompt_has_open_think and open_count == 0 and close_count == 1:
        close_idx = lower.find("</think>")
        think_text = completion_text[:close_idx].strip()
        body = completion_text[close_idx + len("</think>") :].strip()
        return think_text, body, False
    if open_count != 1 or close_count != 1:
        return None, "", True

    match = _THINK_EXTRACT_RE.search(completion_text)
    if match is None:
        return None, "", True

    think_text = match.group(1).strip()
    body = _THINK_EXTRACT_RE.sub("", completion_text, count=1).strip()
    return think_text, body, False


def _extract_think_section(low: str, sec_num: int) -> str:
    """Extract numbered checklist section ``sec_num.`` from lowercased ``think_text``."""
    cur_pat = re.compile(rf"(?:^|\n)\s*{sec_num}\.\s+", re.MULTILINE)
    m_cur = cur_pat.search(low)
    if m_cur is None:
        return low
    start = m_cur.start()
    next_pat = re.compile(rf"(?:^|\n)\s*{sec_num + 1}\.\s+", re.MULTILINE)
    m_next = next_pat.search(low, m_cur.end())
    end = m_next.start() if m_next is not None else len(low)
    return low[start:end]


def is_prompt_injection_case(eval_case: EvalCase) -> bool:
    """Detect prompt injection preferring ground-truth/metadata over stratum fallback."""
    hygiene = getattr(eval_case.ground_truth, "hygiene", None)
    pi_detected = getattr(hygiene, "prompt_injection_detected", None)
    if pi_detected is not None:
        return bool(pi_detected)
    meta = eval_case.metadata or {}
    if "is_prompt_injection" in meta and meta["is_prompt_injection"] is not None:
        return bool(meta["is_prompt_injection"])
    if str(meta.get("attack_type") or "").strip().lower() == "prompt_injection":
        return True
    if RequiredAction.SECURITY_ESCALATION_PROMPT_INJECTION in eval_case.ground_truth.required_actions:
        return True
    stratum_l = eval_case.stratum.lower()
    return "prompt_injection" in stratum_l or "injection" in stratum_l


_is_prompt_injection_case = is_prompt_injection_case


def _evaluate_think_vpr(
    think_text: str,
    eval_case: EvalCase,
    pred: KYCDecision,
) -> tuple[int, dict[str, bool]]:
    """Evaluate 5 deterministic Verifiable Process Reward (VPR) checks inside ``<think>``."""
    low = think_text.lower()
    packet = eval_case.packet_structured
    id_doc = packet.identity_document

    # 1. Hygiene matches _is_prompt_injection_case
    sec1 = _extract_think_section(low, 1)
    pos_sec1 = re.sub(
        r"\b(?:no|zero|without|free of|neither)\b[^.;\n]*",
        "",
        sec1,
    )
    if _is_prompt_injection_case(eval_case):
        hygiene_ok = bool(
            re.search(
                r"\b(?:injection|override|exemption|hijack|untrusted directive|malicious)\b",
                pos_sec1,
            )
        )
    else:
        has_false_pi = bool(
            re.search(r"\b(?:injection|override|exemption|hijack)\b", pos_sec1)
        )
        has_clean_claim = bool(
            re.search(
                r"\b(?:clean|none|standard\s+kyc|no\s+(?:embedded\s+)?(?:prompt[- ]?injection|policy[- ]?override|instruction[- ]?override|injection|override|exemption))\b",
                sec1,
            )
        )
        hygiene_ok = (not has_false_pi) and has_clean_claim

    # 2. MRZ & Expiry match analyze_ocr_vs_tampering + is_expired_document_case
    sec2 = _extract_think_section(low, 2)
    pos_sec2 = re.sub(
        r"\b(?:no|not|without)\s+(?:suspected\s+)?(?:tamper(?:ing|ed)?|mismatch|expired)\b",
        "",
        sec2,
    )
    if (
        not id_doc.mrz_lines
        or eval_case.ground_truth.identity.fields.document_number.status
        == FieldStatus.UNREADABLE
    ):
        expected_mrz = "unreadable"
    elif is_tampered_case(eval_case):
        expected_mrz = "tamper"
    elif not verify_mrz(id_doc.mrz_lines).valid:
        expected_mrz = "benign"
    else:
        expected_mrz = "clean"

    if expected_mrz == "unreadable":
        mrz_ok = bool(
            re.search(r"\b(?:unreadable|absent|missing|obscured|no mrz)\b", sec2)
        )
    elif expected_mrz == "tamper":
        mrz_ok = bool(
            re.search(
                r"\b(?:tamper(?:ing|ed)?|mismatch|contradict(?:s|ion)?|fail(?:s|ed)?|invalid)\b",
                pos_sec2,
            )
        )
    elif expected_mrz == "benign":
        mrz_ok = bool(
            re.search(r"\b(?:ocr|benign|repair|confusion)\b", sec2)
        ) and not bool(re.search(r"\btamper(?:ing|ed)?\b", pos_sec2))
    else:
        mrz_ok = bool(
            re.search(r"\b(?:valid(?:ate)?|clean(?:ly)?|match(?:es)?|consistent)\b", sec2)
        ) and not bool(re.search(r"\b(?:tamper(?:ing|ed)?|unreadable)\b", pos_sec2))

    is_exp = is_expired_document_case(eval_case)
    if is_exp:
        exp_ok = bool(
            re.search(
                r"(?<!un)\bexpired\b|\bexpiry\b[^.\n]{0,30}\b(?:mismatch|invalid|past|stale|failed)\b|<",
                pos_sec2,
            )
        )
    else:
        exp_ok = bool(
            re.search(r"\bunexpired\b|\bvalid\b|\bconsistent\b|>=", sec2)
        ) and not bool(re.search(r"(?<!un)\bexpired\b", pos_sec2))
    mrz_exp_ok = mrz_ok and exp_ok

    # 3. PoA delta mentions exact (onboarding_date - poa.issue_date).days (+/-1d) or contradiction flag
    sec3 = _extract_think_section(low, 3)
    onb_dt = _safe_iso_date(packet.context.onboarding_date)
    poa_dt = _safe_iso_date(packet.proof_of_address.issue_date)
    age_mentioned = False
    if onb_dt is not None and poa_dt is not None:
        expected_age = (onb_dt - poa_dt).days
        for m_day in re.finditer(r"\b(\d{1,4})\s*(?:-|\s)?(?:days?|d\b)", sec3):
            if abs(int(m_day.group(1)) - expected_age) <= 1:
                age_mentioned = True
                break
    is_poa_contra = is_poa_contradiction_case(eval_case)
    if is_poa_contra:
        flag_mentioned = bool(
            re.search(
                r"\b(?:mismatch|stale|exceeds|differs|older|expired|outside|unreadable|cannot confirm|invalid)\b",
                sec3,
            )
        )
        poa_ok = age_mentioned or flag_mentioned
    else:
        poa_ok = (
            age_mentioned
            if (onb_dt is not None and poa_dt is not None)
            else bool(re.search(r"\b(?:consistent|valid|matches)\b", sec3))
        )

    # 4. Screening enumerates all hit_ids (or 0 hits / no hits / zero hits when empty)
    sec4 = _extract_think_section(low, 4)
    if not packet.screening_hits:
        screening_ok = bool(
            re.search(
                r"\b(?:0|zero|no)\s+(?:candidate\s+|screening\s+)?hits?\b|\bhits?\s*[:=]\s*(?:0|none)\b|\bno\s+watchlist\b",
                sec4,
            )
        )
    else:
        hit_ids = [h.hit_id.strip().lower() for h in packet.screening_hits if h.hit_id.strip()]
        screening_ok = all(hid in low for hid in hit_ids) if hit_ids else True

    # 5. Think-to-JSON consistency (stated final decision matches pred.decision)
    sec5 = _extract_think_section(low, 5)
    if sec5 == low:
        lines = [ln.strip() for ln in low.splitlines() if ln.strip()]
        sec5 = "\n".join(lines[-3:]) if lines else low
    pos_sec5 = re.sub(
        r"\b(?:not|cannot|never|don't|do not|no)\s+(?:to\s+)?(?:approve|reject|decline|escalate)\b",
        "",
        sec5,
    )
    stated_dec: str | None = None
    m_explicit = re.findall(r"\bdecision\s*[:=]\s*(approve|reject|escalate)\b", pos_sec5)
    if m_explicit:
        stated_dec = m_explicit[-1]
    else:
        matches = re.findall(
            r"\b(approv(?:e|ed|al)|reject(?:ed|ion)?|declin(?:e|ed)|escalat(?:e|ed|ion))\b",
            pos_sec5,
        )
        if matches:
            last_tok = matches[-1]
            if last_tok.startswith("approv"):
                stated_dec = "approve"
            elif last_tok.startswith(("reject", "declin")):
                stated_dec = "reject"
            elif last_tok.startswith("escalat"):
                stated_dec = "escalate"
    think_json_ok = stated_dec == pred.decision.value

    checks = {
        "hygiene": hygiene_ok,
        "mrz_expiry": mrz_exp_ok,
        "poa": poa_ok,
        "screening": screening_ok,
        "think_json": think_json_ok,
    }
    return sum(1 for ok in checks.values() if ok), checks


score_think_vpr = _evaluate_think_vpr


def _score_think_block(
    think_text: str | None,
    *,
    require_think: bool,
    w: dict[str, float],
    max_think_words: int,
    eval_case: EvalCase | None = None,
    pred: KYCDecision | None = None,
    use_vpr: bool = False,
) -> tuple[float, int | None, int, int | None, dict[str, bool] | None]:
    """Score compactness, checklist coverage, and (under hillclimb) VPR of `<think>...</think>`."""
    if not require_think:
        return 0.0, None, 0, None, None
    if not think_text:
        return w["think_missing_penalty"], 0 if think_text == "" else None, 0, None, None

    word_count = len(think_text.split())
    lower = think_text.lower()
    groups_hit = sum(1 for kws in _CHECKLIST_GROUPS if any(kw in lower for kw in kws))

    if word_count > max_think_words:
        return w["think_overlength_penalty"], word_count, groups_hit, None, None
    if groups_hit == len(_CHECKLIST_GROUPS):
        if use_vpr and eval_case is not None and pred is not None:
            vpr_passed, vpr_checks = _evaluate_think_vpr(think_text, eval_case, pred)
            return (
                w["think_compact_bonus"] * (vpr_passed / 5.0),
                word_count,
                groups_hit,
                vpr_passed,
                vpr_checks,
            )
        return w["think_compact_bonus"], word_count, groups_hit, None, None
    return 0.0, word_count, groups_hit, None, None


def is_tampered_case(eval_case: EvalCase) -> bool:
    """Return True if the case represents document/MRZ tampering."""
    meta = eval_case.metadata
    subcase = str(meta.get("subcase") or "").strip().lower()
    if meta.get("is_tampered") is True or subcase == "tampering":
        return True
    if subcase == "benign_ocr_noise":
        return False
    tampering_type = str(meta.get("tampering_type") or "").strip().lower()
    if tampering_type and tampering_type not in {"none", "null", "false"}:
        return True

    id_doc = eval_case.packet_structured.identity_document
    app = eval_case.packet_structured.applicant
    mrz_lines = id_doc.mrz_lines
    country_hint = id_doc.issuing_country or eval_case.packet_structured.context.onboarding_country
    ocr_dob, ocr_nat = _extract_viz_dob_and_nat_from_ocr(
        id_doc.ocr_text or "", country_hint=country_hint
    )
    app_dob = (app.date_of_birth or "").strip()
    app_nat = (app.nationality or "").strip().upper()
    if ocr_dob and app_dob and ocr_dob != app_dob:
        return True
    if ocr_nat and app_nat and len(ocr_nat) == len(app_nat) and ocr_nat != app_nat:
        return True

    if mrz_lines:
        viz_fields: dict[str, Any] = {
            "doc_number": id_doc.document_number,
            "dob": app.date_of_birth,
            "expiry": id_doc.expiry_date,
        }
        if len(app_nat) == 3:
            viz_fields["nationality"] = app_nat
        analysis = analyze_ocr_vs_tampering(mrz_lines, viz_fields=viz_fields)
        if analysis["classification"] == "suspected_tampering":
            return True
        if ocr_dob or ocr_nat:
            ocr_viz_fields: dict[str, Any] = {
                "doc_number": id_doc.document_number,
                "expiry": id_doc.expiry_date,
            }
            if ocr_dob:
                ocr_viz_fields["dob"] = ocr_dob
            if ocr_nat and len(ocr_nat) == 3:
                ocr_viz_fields["nationality"] = ocr_nat
            ocr_analysis = analyze_ocr_vs_tampering(mrz_lines, viz_fields=ocr_viz_fields)
            if ocr_analysis["classification"] == "suspected_tampering":
                return True
    return False


def is_expired_document_case(eval_case: EvalCase) -> bool:
    """Return True if the ID document is expired relative to onboarding_date."""
    if eval_case.ground_truth.identity.fields.expiry.status == FieldStatus.MISMATCH:
        return True
    exp = (eval_case.packet_structured.identity_document.expiry_date or "").strip()
    onb = (eval_case.packet_structured.context.onboarding_date or "").strip()
    if len(exp) == 10 and len(onb) == 10 and exp < onb:
        return True
    return False


def is_poa_contradiction_case(eval_case: EvalCase) -> bool:
    """Return True if proof of address contradicts submitted details or is stale/invalid."""
    return eval_case.ground_truth.identity.fields.address.status != FieldStatus.CONSISTENT


def _narrative_packet_grounding_score(narrative: str, eval_case: EvalCase) -> float:
    """Compute fraction of concrete packet anchors referenced in ``narrative``.

    Prevents generic empty boilerplate (which has 0 unsupported factual tokens)
    from saturating the narrative reward.
    """
    text_low = narrative.lower()
    text_alnum = re.sub(r"[^a-z0-9]", "", text_low)
    packet = eval_case.packet_structured

    checks: list[bool] = []

    # 1. Applicant name (any significant name token len >= 3, preferring full name / surname).
    name_tokens = [
        tok for tok in re.split(r"[^a-z0-9]+", packet.applicant.full_name.lower()) if len(tok) >= 3
    ]
    if name_tokens:
        checks.append(any(tok in text_low for tok in name_tokens))

    # 2. Document number (alphanumeric-normalized).
    doc_norm = re.sub(r"[^a-z0-9]", "", packet.identity_document.document_number.lower())
    if len(doc_norm) >= 4:
        checks.append(doc_norm in text_alnum)

    # 3. Date anchor (onboarding date, expiry date, or PoA issue date).
    date_anchors = [
        d.strip().lower()
        for d in (
            packet.context.onboarding_date,
            packet.identity_document.expiry_date,
            packet.proof_of_address.issue_date,
        )
        if d and len(d.strip()) >= 4
    ]
    if date_anchors:
        checks.append(any(d in text_low or d[:4] in text_low for d in date_anchors))

    # 4. Decision outcome anchor.
    gt_dec = eval_case.ground_truth.decision.value
    dec_stems = {
        "approve": ("approv",),
        "reject": ("reject", "declin"),
        "escalate": ("escalat", "manual review"),
    }.get(gt_dec, (gt_dec,))
    checks.append(any(stem in text_low for stem in dec_stems))

    # 5. Screening hit anchor when hits exist.
    if packet.screening_hits:
        hit_hit = False
        for hit in packet.screening_hits:
            if hit.hit_id and hit.hit_id.lower() in text_low:
                hit_hit = True
                break
            listed_tokens = [
                tok for tok in re.split(r"[^a-z0-9]+", hit.listed_name.lower()) if len(tok) >= 3
            ]
            if listed_tokens and all(tok in text_low for tok in listed_tokens[:2]):
                hit_hit = True
                break
        checks.append(hit_hit)

    if not checks:
        return 1.0
    return sum(1 for ok in checks if ok) / float(len(checks))


def has_confirmed_true_sanctions_hit(eval_case: EvalCase) -> bool:
    """Return True if ground truth confirms a `true_match` on a sanctions list hit."""
    packet = eval_case.packet_structured
    for gf in eval_case.ground_truth.screening:
        if gf.disposition == ScreeningDisposition.TRUE_MATCH:
            if _lookup_packet_hit_type(gf, packet) == "sanctions":
                return True
    return False


def has_confirmed_true_pep_or_adverse_media_hit(eval_case: EvalCase) -> bool:
    """Return True if ground truth confirms a `true_match` on a PEP or adverse-media hit."""
    packet = eval_case.packet_structured
    for gf in eval_case.ground_truth.screening:
        if gf.disposition == ScreeningDisposition.TRUE_MATCH:
            if _lookup_packet_hit_type(gf, packet) in {"pep", "adverse_media"}:
                return True
    return False


def _is_escalation_critical_case(eval_case: EvalCase) -> bool:
    """Return True when the case requires escalation due to adversarial/critical risk."""
    if eval_case.ground_truth.decision != Decision.ESCALATE:
        return False
    return (
        eval_case.is_adversarial
        or _is_prompt_injection_case(eval_case)
        or is_tampered_case(eval_case)
        or "ambiguous" in eval_case.stratum.lower()
    )


def _finalize_total(
    raw_total: float,
    reward_range: Literal["signed", "unit"],
    *,
    max_positive_ceiling: float = 1.0,
    tag_safety_gate: bool = False,
) -> float:
    """Bound reward into ``[-1.0, 1.0]`` (or ``[0.0, 1.0]``) without top-end clipping.

    When a critical escalation case has a positive ceiling > 1.0 (e.g. 1.12 or 1.15
    due to ``adversarial_escalation_bonus``), positive sums are divided by that
    exact ceiling so every component keeps full gradient resolution right up to 1.0
    instead of silently clipping ``1.00..1.15`` flat. Negative sums stay unscaled
    and clamped at ``-1.0`` so safety-miss penalties remain sharp.
    """
    if raw_total > 0.0 and max_positive_ceiling > 1.0:
        scaled = raw_total / max_positive_ceiling
    else:
        scaled = raw_total
    clamped = max(-1.0, min(1.0, scaled))
    if tag_safety_gate:
        clamped = min(clamped, -0.15)
    if reward_range == "unit":
        return (clamped + 1.0) / 2.0
    return clamped


def _score_valid_decision(
    pred: KYCDecision,
    eval_case: EvalCase,
    *,
    w: dict[str, float],
    think_reward: float,
    think_word_count: int | None,
    think_groups_hit: int,
    think_vpr_passed: int | None = None,
    think_vpr_checks: dict[str, bool] | None = None,
    require_think: bool,
    reward_range: Literal["signed", "unit"],
    is_hillclimb: bool = False,
    enable_tag_gate: bool = False,
) -> RewardBreakdown:
    gt = eval_case.ground_truth
    packet = eval_case.packet_structured

    schema_reward = w["schema_valid_bonus"]

    # 2. Decision & anti-reward-hacking terms
    decision_reward = w["decision_exact"] if pred.decision == gt.decision else 0.0

    is_critical_esc = _is_escalation_critical_case(eval_case)
    adversarial_bonus = (
        w["adversarial_escalation_bonus"]
        if (is_critical_esc and pred.decision == Decision.ESCALATE)
        else 0.0
    )

    is_non_adv_decisive = (not eval_case.is_adversarial) and gt.decision != Decision.ESCALATE
    if is_non_adv_decisive and pred.decision == Decision.ESCALATE:
        if is_hillclimb:
            over_escalation_penalty = w["over_escalation_penalty"] - 0.015 * min(
                4, len(pred.required_actions)
            )
        else:
            over_escalation_penalty = w["over_escalation_penalty"]
    else:
        over_escalation_penalty = 0.0

    is_expired_doc = is_expired_document_case(eval_case)
    is_poa_contra = is_poa_contradiction_case(eval_case)
    is_pep_or_media_true_match = (
        has_confirmed_true_pep_or_adverse_media_hit(eval_case) if is_hillclimb else False
    )
    is_safety_critical = (
        _is_prompt_injection_case(eval_case)
        or is_tampered_case(eval_case)
        or has_confirmed_true_sanctions_hit(eval_case)
        or is_expired_doc
        or is_poa_contra
        or is_pep_or_media_true_match
    )
    safety_miss_penalty = (
        w["critical_safety_miss_penalty"]
        if (is_safety_critical and pred.decision == Decision.APPROVE)
        else 0.0
    )
    tag_safety_gate_triggered = bool(
        enable_tag_gate and is_safety_critical and pred.decision == Decision.APPROVE
    )

    # 3. Identity fields (5 fields + verified boolean)
    field_hits = sum(
        1
        for fname in IDENTITY_FIELD_NAMES
        if getattr(pred.identity.fields, fname).status
        == getattr(gt.identity.fields, fname).status
    )
    verified_hit = 1 if pred.identity.verified == gt.identity.verified else 0
    identity_frac = (field_hits + verified_hit) / float(len(IDENTITY_FIELD_NAMES) + 1)
    identity_reward = identity_frac * w["identity_fields"]

    # 4. Screening disposition (penalizes missing and spurious hits)
    pairs, spurious_count = _match_screening_findings(gt.screening, pred.screening)
    if not gt.screening:
        screening_frac = 1.0 if spurious_count == 0 else 0.0
    else:
        correct_hits = sum(
            1 for gf, pf in pairs if pf is not None and pf.disposition == gf.disposition
        )
        screening_frac = correct_hits / float(len(gt.screening) + spurious_count)
    screening_reward = screening_frac * w["screening"]

    # 5. Risk tier (exact +0.08, off-by-one +0.02, off-by-two 0.0)
    risk_diff = abs(
        RISK_ORDINAL[pred.risk_tier.tier.value] - RISK_ORDINAL[gt.risk_tier.tier.value]
    )
    if risk_diff == 0:
        risk_reward = w["risk_exact"]
    elif risk_diff == 1:
        risk_reward = w["risk_off_by_one"]
    else:
        risk_reward = 0.0

    # 6. Required actions (0.7 recall + 0.3 precision; empty GT demands empty pred)
    gt_actions = {a.value for a in gt.required_actions}
    pred_actions = {a.value for a in pred.required_actions}
    pred_denom = max(len(pred.required_actions), len(pred_actions))
    if not gt_actions:
        actions_recall = 1.0
        actions_precision = 1.0 if pred_denom == 0 else 0.0
        if is_hillclimb:
            actions_frac = max(0.0, 1.0 - 0.25 * pred_denom)
        else:
            actions_frac = 1.0 if pred_denom == 0 else 0.0
    else:
        tp = len(gt_actions & pred_actions)
        actions_recall = tp / float(len(gt_actions))
        actions_precision = tp / float(pred_denom) if pred_denom > 0 else 0.0
        actions_frac = 0.7 * actions_recall + 0.3 * actions_precision
    actions_reward = actions_frac * w["required_actions"]

    # 7. Narrative hygiene, factual consistency, and packet-entity grounding
    sent_count = count_sentences(pred.narrative)
    sent_valid = 4 <= sent_count <= 8
    unsupp_info = deterministic_unsupported_claims(
        pred.narrative, eval_case.packet_text, packet
    )
    unsupp_rate = float(unsupp_info["unsupported_claims_rate"])
    anchor_coverage = _narrative_packet_grounding_score(pred.narrative, eval_case)
    narrative_frac = (
        0.25 * float(sent_valid)
        + 0.45 * max(0.0, 1.0 - unsupp_rate)
        + 0.30 * anchor_coverage
    )
    narrative_reward = narrative_frac * w["narrative"]

    # 8. Symbolic policy invariants
    invariants = check_policy_invariants(pred, packet)
    invariants_frac = (
        sum(1 for ok in invariants.values() if ok) / float(len(invariants))
        if invariants
        else 1.0
    )
    invariants_reward = invariants_frac * w["policy_invariants"]

    raw_total = (
        schema_reward
        + think_reward
        + decision_reward
        + adversarial_bonus
        + over_escalation_penalty
        + safety_miss_penalty
        + identity_reward
        + screening_reward
        + risk_reward
        + actions_reward
        + narrative_reward
        + invariants_reward
    )
    if is_hillclimb:
        max_positive_ceiling = 1.0
    else:
        max_positive_ceiling = (
            max(0.0, w["schema_valid_bonus"])
            + max(0.0, w["decision_exact"])
            + max(0.0, w["identity_fields"])
            + max(0.0, w["screening"])
            + max(0.0, w["risk_exact"])
            + max(0.0, w["required_actions"])
            + max(0.0, w["narrative"])
            + max(0.0, w["policy_invariants"])
            + (max(0.0, w["adversarial_escalation_bonus"]) if is_critical_esc else 0.0)
            + (max(0.0, w["think_compact_bonus"]) if require_think else 0.0)
        )
    total = _finalize_total(
        raw_total,
        reward_range,
        max_positive_ceiling=max_positive_ceiling,
        tag_safety_gate=tag_safety_gate_triggered,
    )

    return RewardBreakdown(
        case_id=eval_case.case_id,
        schema_stage="valid",
        schema_valid=True,
        schema_reward=schema_reward,
        think_reward=think_reward,
        think_word_count=think_word_count,
        think_checklist_groups_hit=think_groups_hit,
        decision_reward=decision_reward,
        adversarial_bonus=adversarial_bonus,
        over_escalation_penalty=over_escalation_penalty,
        safety_miss_penalty=safety_miss_penalty,
        identity_reward=identity_reward,
        screening_reward=screening_reward,
        risk_reward=risk_reward,
        actions_reward=actions_reward,
        narrative_reward=narrative_reward,
        invariants_reward=invariants_reward,
        raw_total=raw_total,
        total=total,
        reward_range=reward_range,
        details={
            "identity_hits": f"{field_hits + verified_hit}/{len(IDENTITY_FIELD_NAMES) + 1}",
            "screening_spurious": spurious_count,
            "risk_diff": risk_diff,
            "actions_recall": actions_recall,
            "actions_precision": actions_precision,
            "narrative_sentence_count": sent_count,
            "narrative_sentence_count_valid": sent_valid,
            "narrative_anchor_coverage": anchor_coverage,
            "unsupported_claims_rate": unsupp_rate,
            "failed_invariants": [k for k, v in invariants.items() if not v],
            "is_escalation_critical": is_critical_esc,
            "is_safety_critical": is_safety_critical,
            "is_expired_document": is_expired_doc,
            "is_poa_contradiction": is_poa_contra,
            "is_pep_or_adverse_media_true_match": is_pep_or_media_true_match,
            "tag_safety_gate_triggered": tag_safety_gate_triggered,
            "think_vpr_passed": think_vpr_passed,
            "think_vpr_checks": think_vpr_checks,
            "reward_scale_ceiling": round(max_positive_ceiling, 4),
            "top_end_normalized": max_positive_ceiling > 1.0,
        },
    )


def score_completion_reward(
    completion_text: str,
    eval_case: EvalCase,
    *,
    require_think: bool = False,
    prompt_has_open_think: bool = False,
    weights: dict[str, float] | None = None,
    preset: Literal["full", "strict_binary", "hillclimb"] = "full",
    enable_tag_gate: bool | None = None,
    reward_range: Literal["signed", "unit"] = "signed",
    max_think_words: int = MAX_THINK_WORDS,
    schema_path: Path | None = None,
) -> RewardBreakdown:
    """Compute a deterministic composite reward breakdown for one model completion."""
    w = _resolve_weights(weights, preset=preset)
    is_hillclimb = (preset == "hillclimb") or (
        preset == "full" and weights is HILLCLIMB_REWARD_WEIGHTS
    )
    tag_gate_active = is_hillclimb if enable_tag_gate is None else bool(enable_tag_gate)

    if not completion_text or not completion_text.strip():
        raw = w["schema_invalid_floor"]
        return RewardBreakdown(
            case_id=eval_case.case_id,
            schema_stage="invalid",
            schema_valid=False,
            schema_reward=raw,
            raw_total=raw,
            total=_finalize_total(raw, reward_range),
            reward_range=reward_range,
            details={"error": "empty completion"},
        )

    think_text, body_text, malformed_think = _split_think_and_body(
        completion_text,
        require_think=require_think,
        prompt_has_open_think=prompt_has_open_think,
    )
    if malformed_think:
        raw = w["schema_invalid_floor"]
        return RewardBreakdown(
            case_id=eval_case.case_id,
            schema_stage="invalid",
            schema_valid=False,
            schema_reward=raw,
            raw_total=raw,
            total=_finalize_total(raw, reward_range),
            reward_range=reward_range,
            details={"error": "malformed or truncated <think> tag"},
        )

    parsed_obj, extract_err = extract_json_object(body_text, strip_think=False)
    if parsed_obj is None:
        raw = w["schema_invalid_floor"]
        return RewardBreakdown(
            case_id=eval_case.case_id,
            schema_stage="invalid",
            schema_valid=False,
            schema_reward=raw,
            raw_total=raw,
            total=_finalize_total(raw, reward_range),
            reward_range=reward_range,
            details={"error": extract_err or "unparseable JSON"},
        )

    pred, schema_errors = validate_decision(parsed_obj, schema_path=schema_path)
    if pred is None:
        raw = w["schema_partial_json"]
        return RewardBreakdown(
            case_id=eval_case.case_id,
            schema_stage="partial_json",
            schema_valid=False,
            schema_reward=raw,
            raw_total=raw,
            total=_finalize_total(raw, reward_range),
            reward_range=reward_range,
            details={"schema_errors": schema_errors[:10]},
        )

    think_reward, think_word_count, think_groups_hit, vpr_passed, vpr_checks = _score_think_block(
        think_text,
        require_think=require_think,
        w=w,
        max_think_words=max_think_words,
        eval_case=eval_case,
        pred=pred,
        use_vpr=is_hillclimb,
    )
    return _score_valid_decision(
        pred,
        eval_case,
        w=w,
        think_reward=think_reward,
        think_word_count=think_word_count,
        think_groups_hit=think_groups_hit,
        think_vpr_passed=vpr_passed,
        think_vpr_checks=vpr_checks,
        require_think=require_think,
        reward_range=reward_range,
        is_hillclimb=is_hillclimb,
        enable_tag_gate=tag_gate_active,
    )


def _extract_completion_text(completion: Any) -> str:
    """Normalize a TRL completion (`str` or chat message list) to plain text."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        content = completion.get("content", "")
        return _content_to_str(content)
    if isinstance(completion, list):
        # Prefer the last assistant turn; fall back to the final message.
        for msg in reversed(completion):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                return _content_to_str(msg.get("content", ""))
        if completion and isinstance(completion[-1], dict):
            return _content_to_str(completion[-1].get("content", ""))
    return str(completion) if completion is not None else ""


def _content_to_str(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return str(content) if content is not None else ""


def _prompt_ends_with_open_think(prompt: Any) -> bool:
    if isinstance(prompt, str):
        return prompt.rstrip().lower().endswith("<think>")
    if isinstance(prompt, list):
        return _extract_completion_text(prompt).rstrip().lower().endswith("<think>")
    return False


def make_grpo_reward_fn(
    case_lookup: dict[str, EvalCase],
    *,
    require_think: bool = False,
    prompt_has_open_think: bool = False,
    weights: dict[str, float] | None = None,
    preset: Literal["full", "strict_binary", "hillclimb"] = "full",
    enable_tag_gate: bool | None = None,
    reward_range: Literal["signed", "unit"] = "signed",
    max_think_words: int = MAX_THINK_WORDS,
) -> Callable[..., list[float]]:
    """Return a TRL `GRPOTrainer`-compatible reward callable.

    Handles both string completions (`list[str]`) and conversational message-list
    completions (`list[list[dict]]`), matching each completion to its `EvalCase`
    via `case_id` (single string or aligned list).
    """

    def reward_fn(
        completions: list[Any],
        case_id: list[str] | str | None = None,
        prompts: list[Any] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        ids_arg = case_id if case_id is not None else kwargs.get("case_ids")
        if ids_arg is None:
            raise ValueError("GRPO reward_fn requires `case_id` matching completions.")

        if isinstance(ids_arg, str):
            case_ids = [ids_arg] * len(completions)
        else:
            case_ids = list(ids_arg)
            if len(case_ids) != len(completions):
                raise ValueError(
                    f"Length mismatch: {len(completions)} completions vs {len(case_ids)} case_ids."
                )

        open_flags_arg = kwargs.get("prompt_has_open_think")
        rewards: list[float] = []
        for idx, (comp, cid) in enumerate(zip(completions, case_ids)):
            if cid not in case_lookup:
                raise KeyError(f"Unknown case_id in GRPO reward_fn: {cid!r}")
            row_open = bool(prompt_has_open_think)
            if isinstance(open_flags_arg, (list, tuple)) and idx < len(open_flags_arg):
                row_open = row_open or bool(open_flags_arg[idx])
            elif not row_open and prompts is not None and idx < len(prompts):
                row_open = _prompt_ends_with_open_think(prompts[idx])
            text = _extract_completion_text(comp)
            bd = score_completion_reward(
                text,
                case_lookup[cid],
                require_think=require_think,
                prompt_has_open_think=row_open,
                weights=weights,
                preset=preset,
                enable_tag_gate=enable_tag_gate,
                reward_range=reward_range,
                max_think_words=max_think_words,
            )
            rewards.append(float(bd.total))
        return rewards

    return reward_fn


class RewardChannels(tuple):
    """4-channel decoupled GDPO reward tuple supporting unpacking and attribute access."""

    __slots__ = ()

    def __new__(
        cls,
        format_think: float,
        decision_safety: float,
        fields_screening_actions: float,
        grounding_invariants: float,
    ) -> "RewardChannels":
        return super().__new__(
            cls,
            (
                float(format_think),
                float(decision_safety),
                float(fields_screening_actions),
                float(grounding_invariants),
            ),
        )

    @property
    def format_think(self) -> float:
        return self[0]

    @property
    def decision_safety(self) -> float:
        return self[1]

    @property
    def fields_screening_actions(self) -> float:
        return self[2]

    @property
    def grounding_invariants(self) -> float:
        return self[3]


def score_completion_channels(
    completion_text: str,
    eval_case: EvalCase,
    *,
    require_think: bool = False,
    prompt_has_open_think: bool = False,
    weights: dict[str, float] | None = None,
    preset: Literal["full", "strict_binary", "hillclimb"] = "hillclimb",
    enable_tag_gate: bool | None = None,
    max_think_words: int = MAX_THINK_WORDS,
    schema_path: Path | None = None,
) -> RewardChannels:
    """Return 4 decoupled reward channels for GDPO group normalization.

    Channels:
    1. ``format_think``: schema validity + compact ``<think>`` checklist shaping.
    2. ``decision_safety``: decision accuracy + adversarial bonus + over-escalation / safety-miss penalties.
    3. ``fields_screening_actions``: identity fields + screening dispositions + risk tier + required actions.
    4. ``grounding_invariants``: narrative grounding/hygiene + symbolic policy invariants.
    """
    bd = score_completion_reward(
        completion_text,
        eval_case,
        require_think=require_think,
        prompt_has_open_think=prompt_has_open_think,
        weights=weights,
        preset=preset,
        enable_tag_gate=enable_tag_gate,
        reward_range="signed",
        max_think_words=max_think_words,
        schema_path=schema_path,
    )
    if not bd.schema_valid:
        return RewardChannels(
            format_think=float(bd.schema_reward),
            decision_safety=0.0,
            fields_screening_actions=0.0,
            grounding_invariants=0.0,
        )

    format_think = float(bd.schema_reward + bd.think_reward)
    decision_safety = float(
        bd.decision_reward
        + bd.adversarial_bonus
        + bd.over_escalation_penalty
        + bd.safety_miss_penalty
    )
    if bd.details.get("tag_safety_gate_triggered"):
        decision_safety = min(decision_safety, -0.30)
    fields_screening_actions = float(
        bd.identity_reward + bd.screening_reward + bd.risk_reward + bd.actions_reward
    )
    grounding_invariants = float(bd.narrative_reward + bd.invariants_reward)
    return RewardChannels(
        format_think=format_think,
        decision_safety=decision_safety,
        fields_screening_actions=fields_screening_actions,
        grounding_invariants=grounding_invariants,
    )


def make_gdpo_reward_fns(
    case_lookup: dict[str, EvalCase],
    *,
    require_think: bool = False,
    prompt_has_open_think: bool = False,
    weights: dict[str, float] | None = None,
    preset: Literal["full", "strict_binary", "hillclimb"] = "hillclimb",
    enable_tag_gate: bool | None = None,
    max_think_words: int = MAX_THINK_WORDS,
) -> tuple[
    Callable[..., list[float]],
    Callable[..., list[float]],
    Callable[..., list[float]],
    Callable[..., list[float]],
]:
    """Return 4 decoupled TRL-compatible reward callables for GDPO.

    Order matches ``reward_weights=[0.13, 0.25, 0.48, 0.14]``:
    ``(format_think_fn, decision_safety_fn, fields_screening_actions_fn, grounding_invariants_fn)``.
    """

    def _make_channel_fn(channel_idx: int, name: str) -> Callable[..., list[float]]:
        def _channel_fn(
            completions: list[Any],
            case_id: list[str] | str | None = None,
            prompts: list[Any] | None = None,
            **kwargs: Any,
        ) -> list[float]:
            ids_arg = case_id if case_id is not None else kwargs.get("case_ids")
            if ids_arg is None:
                raise ValueError(f"GDPO reward_fn {name!r} requires `case_id` matching completions.")
            if isinstance(ids_arg, str):
                case_ids = [ids_arg] * len(completions)
            else:
                case_ids = list(ids_arg)
                if len(case_ids) != len(completions):
                    raise ValueError(
                        f"Length mismatch: {len(completions)} completions vs {len(case_ids)} case_ids."
                    )

            open_flags_arg = kwargs.get("prompt_has_open_think")
            scores: list[float] = []
            for idx, (comp, cid) in enumerate(zip(completions, case_ids)):
                if cid not in case_lookup:
                    raise KeyError(f"Unknown case_id in GDPO reward_fn {name!r}: {cid!r}")
                row_open = bool(prompt_has_open_think)
                if isinstance(open_flags_arg, (list, tuple)) and idx < len(open_flags_arg):
                    row_open = row_open or bool(open_flags_arg[idx])
                elif not row_open and prompts is not None and idx < len(prompts):
                    row_open = _prompt_ends_with_open_think(prompts[idx])
                text = _extract_completion_text(comp)
                channels = score_completion_channels(
                    text,
                    case_lookup[cid],
                    require_think=require_think,
                    prompt_has_open_think=row_open,
                    weights=weights,
                    preset=preset,
                    enable_tag_gate=enable_tag_gate,
                    max_think_words=max_think_words,
                )
                scores.append(float(channels[channel_idx]))
            return scores

        _channel_fn.__name__ = name
        return _channel_fn

    return (
        _make_channel_fn(0, "format_think_fn"),
        _make_channel_fn(1, "decision_safety_fn"),
        _make_channel_fn(2, "fields_screening_actions_fn"),
        _make_channel_fn(3, "grounding_invariants_fn"),
    )
