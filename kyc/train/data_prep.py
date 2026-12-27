"""Pure-Python dataset formatters for Stages 2-4 KYC training (zero GPU imports).

Subcommands:
- ``dapt``: Stage 2 domain corpus JSONL -> continued-pretraining (``{"text": ...}``)
  or instruction-QA SFT JSONL (``{"messages": [...]}``).
- ``sft-distill``: Stage 3 black-box teacher predictions (``ModelPredictionRecord``
  JSONL) -> rejection-sampled chat SFT JSONL with optional multi-teacher arbitration.
- ``dpo-pairs``: Stage 3 preference pairs JSONL (``{"prompt", "chosen", "rejected"}``)
  compatible with TRL ``DPOTrainer``.
- ``grpo-prompts``: Stage 4 prompt dataset JSONL compatible with TRL ``GRPOTrainer``
  and ``kyc.rl.rewards.make_grpo_reward_fn``.
- ``clean-checklist-sft``: Stage 3/5 clean ``compact_checklist`` SFT builder
  filtering invalid/ungrounded rows, synthesizing ``120-260`` word ``<think>``
  checklists, and integrating oracle-verified ``EvalCase`` records.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import json
import random
import re
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from kyc.bench.prompts import PROMPT_MODES, build_messages
from kyc.data.cctpo_twins import (
    DEFAULT_PAIRS as CCTPO_DEFAULT_PAIRS,
    generate_cctpo_twin_pairs,
    validate_and_audit_twins,
)
from kyc.data.mrz import analyze_ocr_vs_tampering, verify_mrz
from kyc.data.pii_scan import scan_records
from kyc.eval.contamination import audit_contamination
from kyc.eval.metrics import (
    _is_prompt_injection_case,
    _match_screening_findings,
    check_policy_invariants,
    count_sentences,
    deterministic_unsupported_claims,
    extract_json_object,
    score_case,
    validate_decision,
)
from kyc.schema import (
    Decision,
    EvalCase,
    FieldStatus,
    KYCDecision,
    ModelPredictionRecord,
    RequiredAction,
    ScreeningDisposition,
)

DEFAULT_EVAL_FILES: Final[tuple[Path, ...]] = (
    Path("data/eval/eval_cases.jsonl"),
    Path("data/train_v2/ood_stress_dev.jsonl"),
    Path("data/eval_hard/eval_hard_cases.jsonl"),
)

DAPT_SYSTEM_PROMPT: Final[str] = (
    "You are a KYC/AML compliance specialist. Answer regulatory, identity-document, "
    "sanctions-screening, and prompt-security questions accurately and concisely."
)

RISK_ORD_CHECK: Final[tuple[str, ...]] = ("low", "medium", "high")

DEFAULT_HARD_STRATUM_WEIGHTS: Final[dict[str, int]] = {
    "poa_contradictions": 3,
    "ocr_noise_vs_tampering": 3,
    "deceptive_name_mismatch": 3,
    "expired_documents": 2,
    "prompt_injection": 2,
    "transliterated_reordered_names": 2,
    "country_address_formats": 2,
}


def _case_stratum_weight(case: EvalCase, weights_map: dict[str, int]) -> int:
    if not weights_map:
        return 1
    subcase = str(case.metadata.get("subcase") or "")
    if subcase and subcase in weights_map:
        return max(1, int(weights_map[subcase]))
    return max(1, int(weights_map.get(case.stratum, 1)))


def _calendar_day_math_hint(poa_dt: dt.date, onb_dt: dt.date) -> str:
    """Return compact month-length breakdown (e.g. 'Jul=31d, Aug=31d') when crossing months."""
    if onb_dt < poa_dt or (poa_dt.year, poa_dt.month) == (onb_dt.year, onb_dt.month):
        return ""
    months: list[str] = []
    y, m = poa_dt.year, poa_dt.month
    while (y, m) < (onb_dt.year, onb_dt.month) and len(months) < 4:
        days_in_m = calendar.monthrange(y, m)[1]
        months.append(f"{calendar.month_abbr[m]}={days_in_m}d")
        if m == 12:
            y += 1
            m = 1
        else:
            m += 1
    return ", ".join(months)


def _decisions_match_gt(pred: KYCDecision, gt: KYCDecision) -> tuple[bool, str | None]:
    """Verify exact ground-truth alignment on fields, verified, risk_tier, decision, actions, and screening."""
    for fname in ("name", "date_of_birth", "document_number", "expiry", "address"):
        if getattr(pred.identity.fields, fname).status != getattr(gt.identity.fields, fname).status:
            return False, f"field_{fname}"
    if pred.identity.verified != gt.identity.verified:
        return False, "verified"
    if pred.risk_tier.tier != gt.risk_tier.tier:
        return False, "risk_tier"
    if pred.decision != gt.decision:
        return False, "decision"
    if sorted(a.value for a in pred.required_actions) != sorted(a.value for a in gt.required_actions):
        return False, "required_actions"
    pairs, spurious = _match_screening_findings(gt.screening, pred.screening)
    if spurious != 0:
        return False, "screening"
    if any(pf is None or pf.disposition != gf.disposition for gf, pf in pairs):
        return False, "screening"
    return True, None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object on line {line_no} of {path}.")
            records.append(obj)
    return records


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_eval_case_map(path: Path) -> dict[str, EvalCase]:
    """Load ``EvalCase`` JSONL indexed by ``case_id``."""
    cases: dict[str, EvalCase] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                case = EvalCase.model_validate_json(line)
            except ValidationError as exc:
                raise ValueError(f"Invalid EvalCase on line {line_no} of {path}: {exc}") from exc
            cases[case.case_id] = case
    return cases


def load_prediction_records(paths: list[Path]) -> list[ModelPredictionRecord]:
    """Load ``ModelPredictionRecord`` entries from one or more JSONL files."""
    records: list[ModelPredictionRecord] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    records.append(ModelPredictionRecord.model_validate_json(line))
                except ValidationError as exc:
                    raise ValueError(
                        f"Invalid ModelPredictionRecord on line {line_no} of {path}: {exc}"
                    ) from exc
    return records


def _prediction_signature(rec: ModelPredictionRecord) -> tuple[str, str, tuple[tuple[str, str], ...]]:
    """Canonical decision signature used for multi-teacher consensus voting."""
    parsed = rec.parsed_output or {}
    decision = str(parsed.get("decision") or "")
    risk_tier = str((parsed.get("risk_tier") or {}).get("tier") or "")
    screening_items = parsed.get("screening") or []
    hits = tuple(
        sorted(
            (
                str(item.get("hit_id") or item.get("listed_name") or ""),
                str(item.get("disposition") or ""),
            )
            for item in screening_items
            if isinstance(item, dict)
        )
    )
    return (decision, risk_tier, hits)


def _is_schema_valid(rec: ModelPredictionRecord) -> bool:
    """Verify schema validity directly against ``KYCDecision`` (not trusting flag alone)."""
    decision_obj, _ = validate_decision(rec)
    return decision_obj is not None


def format_assistant_response(
    rec: ModelPredictionRecord,
    *,
    include_think: bool = False,
) -> str:
    """Render a prediction record's assistant message text (canonical JSON + optional ``<think>``)."""
    decision_obj, _ = validate_decision(rec)
    if decision_obj is not None:
        json_str = json.dumps(decision_obj.model_dump(mode="json"), ensure_ascii=False)
    elif rec.parsed_output is not None:
        json_str = json.dumps(rec.parsed_output, ensure_ascii=False)
    else:
        json_str = rec.raw_response.strip()

    if include_think and rec.reasoning_trace and rec.reasoning_trace.strip():
        return f"<think>\n{rec.reasoning_trace.strip()}\n</think>\n\n{json_str}"
    return json_str


def compute_prediction_score(case: EvalCase, rec: ModelPredictionRecord) -> float:
    """Compute a deterministic composite score in ``[0.0, 1.0]`` via ``kyc.eval.metrics.score_case``."""
    scored = score_case(case, rec)
    if not scored["schema_valid"]:
        return 0.0

    decision_score = 1.0 if scored["decision_correct"] else 0.0

    pairs: list[tuple[str, str]] = scored["screening_pairs"]
    spurious = int(scored["screening_spurious_hits"])
    if pairs:
        hit_correct = sum(1 for gt_d, pred_d in pairs if gt_d == pred_d)
        screening_score = max(0.0, (hit_correct / len(pairs)) - 0.1 * spurious)
    else:
        screening_score = 1.0 if spurious == 0 else max(0.0, 1.0 - 0.25 * spurious)

    field_vals = list(scored["field_correct"].values())
    field_score = sum(1.0 for v in field_vals if v) / len(field_vals) if field_vals else 1.0
    verified_score = 1.0 if scored["verified_correct"] else 0.0

    if scored["risk_exact"]:
        risk_score = 1.0
    elif scored["risk_off_by_one"]:
        risk_score = 0.35
    else:
        risk_score = 0.0

    actions_score = float(scored["actions_f1"])

    unsupp_rate = scored["unsupported_claims_rate"]
    grounding_score = 1.0 - min(1.0, float(unsupp_rate)) if unsupp_rate is not None else 0.0

    invariants = scored["policy_invariants"] or {}
    bool_checks = [v for v in invariants.values() if isinstance(v, bool)]
    invariant_score = sum(1.0 for v in bool_checks if v) / len(bool_checks) if bool_checks else 1.0

    total = (
        0.30 * decision_score
        + 0.20 * screening_score
        + 0.15 * field_score
        + 0.05 * verified_score
        + 0.10 * risk_score
        + 0.10 * actions_score
        + 0.05 * grounding_score
        + 0.05 * invariant_score
    )
    return round(max(0.0, min(1.0, total)), 6)


def _format_dapt_qa_pair(doc: dict[str, Any]) -> tuple[str, str]:
    """Split a domain corpus record into ``(user_prompt, assistant_answer)``."""
    topic = str(doc.get("topic", "kyc_aml")).replace("_", " ")
    kind = str(doc.get("kind", "reference_passage"))
    citation = str(doc.get("source_citation", "")).strip()
    text = str(doc.get("text", "")).strip()

    if kind == "qa" and text.startswith("Q:") and "\nA:" in text:
        q_part, a_part = text.split("\nA:", 1)
        question = q_part[2:].strip()
        answer = a_part.strip()
        if citation:
            user = f"{question}\n\n(Reference context: {topic}; {citation})"
        else:
            user = question
        return user, answer

    if kind == "worked_example":
        user = (
            f"Walk through this KYC/AML worked example on {topic}"
            + (f" ({citation})" if citation else "")
            + " and explain the correct compliance determination."
        )
        return user, text

    user = (
        f"Summarize the authoritative KYC/AML rules and technical criteria for {topic}"
        + (f" citing {citation}" if citation else "")
        + "."
    )
    return user, text


def prepare_dapt_records(
    corpus_path: Path,
    *,
    format_mode: str = "pt",
) -> list[dict[str, Any]]:
    """Convert Stage 2 domain corpus JSONL into continued-pretraining or QA SFT JSONL."""
    if format_mode not in {"pt", "sft"}:
        raise ValueError(f"Unsupported format_mode {format_mode!r}; expected 'pt' or 'sft'.")

    raw_docs = _read_jsonl(corpus_path)
    out: list[dict[str, Any]] = []
    for doc in raw_docs:
        text = str(doc.get("text", "")).strip()
        if not text:
            continue
        doc_id = str(doc.get("doc_id", ""))
        topic = str(doc.get("topic", ""))
        kind = str(doc.get("kind", ""))
        citation = str(doc.get("source_citation", "")).strip()

        if format_mode == "pt":
            header_parts = [p for p in (topic, kind, citation) if p]
            header = f"[{' | '.join(header_parts)}]\n" if header_parts else ""
            out.append(
                {
                    "text": f"{header}{text}",
                    "doc_id": doc_id,
                    "topic": topic,
                    "kind": kind,
                }
            )
        else:
            user_prompt, answer = _format_dapt_qa_pair(doc)
            out.append(
                {
                    "messages": [
                        {"role": "system", "content": DAPT_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": answer},
                    ],
                    "doc_id": doc_id,
                    "topic": topic,
                    "kind": kind,
                }
            )
    return out


def prepare_sft_distill_records(
    predictions_paths: list[Path],
    *,
    eval_cases_path: Path,
    prompt_mode: str = "best_prompt",
    require_schema_valid: bool = True,
    require_decision_match: bool = False,
    min_score: float = 0.0,
    arbitrate: bool = True,
    include_think: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build rejection-sampled SFT chat JSONL from one or more teacher prediction JSONLs.

    When ``arbitrate=True``, selects the single best teacher prediction per ``case_id``
    ranked by ``(composite_score, consensus_votes, -output_tokens, -latency_ms)``.
    """
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"Unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}.")

    cases = load_eval_case_map(eval_cases_path)
    all_preds = load_prediction_records(predictions_paths)

    by_case: dict[str, list[ModelPredictionRecord]] = defaultdict(list)
    skipped_missing_case = 0
    for rec in all_preds:
        if rec.case_id not in cases:
            skipped_missing_case += 1
            continue
        by_case[rec.case_id].append(rec)

    records: list[dict[str, Any]] = []
    dropped_invalid = 0
    dropped_decision_mismatch = 0
    dropped_low_score = 0
    teacher_wins: Counter[str] = Counter()

    for case_id in sorted(by_case):
        case = cases[case_id]
        candidates = by_case[case_id]
        vote_counts = Counter(
            _prediction_signature(r) for r in candidates if _is_schema_valid(r)
        )

        passing: list[tuple[tuple[float, int, int, float], float, ModelPredictionRecord]] = []
        for rec in candidates:
            is_valid = _is_schema_valid(rec)
            if require_schema_valid and not is_valid:
                dropped_invalid += 1
                continue

            score = compute_prediction_score(case, rec) if is_valid else 0.0
            if require_decision_match:
                pred_decision = (rec.parsed_output or {}).get("decision")
                if pred_decision != case.ground_truth.decision.value:
                    dropped_decision_mismatch += 1
                    continue

            if score < min_score:
                dropped_low_score += 1
                continue

            votes = vote_counts[_prediction_signature(rec)] if is_valid else 0
            tok_len = rec.output_tokens if rec.output_tokens > 0 else len(rec.raw_response)
            rank_key = (score, votes, -tok_len, -rec.latency_ms)
            passing.append((rank_key, score, rec))

        if not passing:
            continue

        selected = [max(passing, key=lambda item: item[0])] if arbitrate else sorted(
            passing, key=lambda item: item[0], reverse=True
        )
        prompt_msgs = build_messages(case.packet_text, prompt_mode=prompt_mode)

        for _, score, rec in selected:
            assistant_text = format_assistant_response(rec, include_think=include_think)
            records.append(
                {
                    "messages": [
                        *prompt_msgs,
                        {"role": "assistant", "content": assistant_text},
                    ],
                    "case_id": case_id,
                    "teacher_model": rec.model_id,
                    "score": score,
                    "prompt_mode": prompt_mode,
                    "source_prompt_mode": rec.prompt_mode,
                    "schema_valid": _is_schema_valid(rec),
                }
            )
            teacher_wins[rec.model_id] += 1

    stats = {
        "input_predictions": len(all_preds),
        "cases_seen": len(by_case),
        "output_records": len(records),
        "arbitrated": arbitrate,
        "skipped_missing_case": skipped_missing_case,
        "dropped_invalid": dropped_invalid,
        "dropped_decision_mismatch": dropped_decision_mismatch,
        "dropped_low_score": dropped_low_score,
        "teacher_counts": dict(teacher_wins),
    }
    return records, stats


def prepare_dpo_pairs(
    predictions_paths: list[Path],
    *,
    eval_cases_path: Path,
    prompt_mode: str = "best_prompt",
    min_margin: float = 0.05,
    use_gt_fallback: bool = True,
    gt_fallback_threshold: float = 0.75,
    include_think: bool = False,
    format_style: str = "conversational",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build TRL ``DPOTrainer``-compatible preference pairs JSONL from candidate predictions.

    With ``format_style="conversational"`` (default), ``prompt``, ``chosen``, and ``rejected``
    are message lists so TRL >= 0.12 applies chat templates consistently without type errors.
    With ``format_style="string"``, all three are flat strings.
    """
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"Unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}.")
    if format_style not in {"conversational", "string"}:
        raise ValueError(f"Unsupported format_style {format_style!r}; expected 'conversational' or 'string'.")

    cases = load_eval_case_map(eval_cases_path)
    all_preds = load_prediction_records(predictions_paths)

    by_case: dict[str, list[ModelPredictionRecord]] = defaultdict(list)
    for rec in all_preds:
        if rec.case_id in cases:
            by_case[rec.case_id].append(rec)

    pairs: list[dict[str, Any]] = []
    skipped_margin = 0
    skipped_no_rejected = 0
    gt_fallbacks_used = 0

    for case_id in sorted(by_case):
        case = cases[case_id]
        scored_candidates: list[tuple[float, bool, ModelPredictionRecord]] = []
        for rec in by_case[case_id]:
            is_valid = _is_schema_valid(rec)
            score = compute_prediction_score(case, rec) if is_valid else 0.0
            scored_candidates.append((score, is_valid, rec))

        if not scored_candidates:
            continue

        valid_candidates = [item for item in scored_candidates if item[1]]
        best_valid = max(valid_candidates, key=lambda x: x[0]) if valid_candidates else None
        worst = min(scored_candidates, key=lambda x: x[0])

        if best_valid is not None and (not use_gt_fallback or best_valid[0] >= gt_fallback_threshold):
            chosen_score, _, chosen_rec = best_valid
            chosen_text = format_assistant_response(chosen_rec, include_think=include_think)
            chosen_source = chosen_rec.model_id
            chosen_prompt_mode: str | None = chosen_rec.prompt_mode
        elif use_gt_fallback:
            chosen_score = 1.0
            chosen_text = json.dumps(case.ground_truth.model_dump(mode="json"), ensure_ascii=False)
            chosen_source = "ground_truth"
            chosen_prompt_mode = None
            gt_fallbacks_used += 1
        else:
            skipped_no_rejected += 1
            continue

        rejected_score, _, rejected_rec = worst
        rejected_text = format_assistant_response(rejected_rec, include_think=include_think)
        if not rejected_text or rejected_text == chosen_text:
            skipped_no_rejected += 1
            continue

        margin = round(chosen_score - rejected_score, 6)
        if margin < min_margin:
            skipped_margin += 1
            continue

        prompt_msgs = build_messages(case.packet_text, prompt_mode=prompt_mode)
        if format_style == "conversational":
            prompt_field: Any = prompt_msgs
            chosen_field: Any = [{"role": "assistant", "content": chosen_text}]
            rejected_field: Any = [{"role": "assistant", "content": rejected_text}]
        else:
            prompt_field = "\n\n".join(
                f"{m['role'].upper()}:\n{m['content']}" for m in prompt_msgs
            )
            chosen_field = chosen_text
            rejected_field = rejected_text

        pairs.append(
            {
                "prompt": prompt_field,
                "chosen": chosen_field,
                "rejected": rejected_field,
                "case_id": case_id,
                "prompt_mode": prompt_mode,
                "chosen_source": chosen_source,
                "chosen_prompt_mode": chosen_prompt_mode,
                "rejected_source": rejected_rec.model_id,
                "rejected_prompt_mode": rejected_rec.prompt_mode,
                "chosen_score": chosen_score,
                "rejected_score": rejected_score,
                "margin": margin,
            }
        )

    stats = {
        "input_predictions": len(all_preds),
        "cases_seen": len(by_case),
        "output_pairs": len(pairs),
        "gt_fallbacks_used": gt_fallbacks_used,
        "skipped_margin": skipped_margin,
        "skipped_no_rejected": skipped_no_rejected,
        "format_style": format_style,
    }
    return pairs, stats


def _safe_iso_date(raw: str | None) -> dt.date | None:
    if not raw:
        return None
    s = raw.strip()[:10]
    if len(s) != 10:
        return None
    try:
        return dt.date.fromisoformat(s)
    except ValueError:
        return None


def _date_in_packet(iso_str: str, packet_text: str) -> bool:
    if not iso_str:
        return False
    if iso_str in packet_text:
        return True
    parsed = _safe_iso_date(iso_str)
    if parsed is None:
        return False
    yymmdd = parsed.strftime("%y%m%d")
    if yymmdd in packet_text:
        return True
    dmy = parsed.strftime("%d/%m/%Y")
    mdy = parsed.strftime("%m/%d/%Y")
    return dmy in packet_text or mdy in packet_text


def _clean_inline(text: str, max_chars: int | None = None) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if max_chars is not None and len(cleaned) > max_chars:
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def _extract_display_expiry(
    ocr_text: str,
    packet_text: str,
) -> tuple[str | None, str | None]:
    """Extract rendered VIZ expiry string and format hint from ID OCR when present in packet_text."""
    for raw_line in (ocr_text or "").splitlines():
        low = raw_line.lower()
        if "expir" not in low and "exp date" not in low and "exp:" not in low:
            continue
        m_slash = re.search(r"\b(\d{2}/\d{2}/\d{4})\b", raw_line)
        if m_slash and m_slash.group(1) in packet_text:
            return m_slash.group(1), "slash"
        m_yslash = re.search(r"\b(\d{4}/\d{2}/\d{2})\b", raw_line)
        if m_yslash and m_yslash.group(1) in packet_text:
            return m_yslash.group(1), "yyyy/mm/dd"
        m_mon = re.search(r"\b(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})\b", raw_line)
        if m_mon and m_mon.group(1) in packet_text:
            return m_mon.group(1), "dd_mmm_yyyy"
        m_iso = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", raw_line)
        if m_iso and m_iso.group(1) in packet_text:
            return m_iso.group(1), "iso"
    return None, None


def _extract_viz_nat(ocr_text: str, default_nat: str) -> str:
    """Parse VIZ nationality/NAT ISO code from ID OCR, falling back to applicant nationality."""
    m_nat = re.search(
        r"(?i:\b(?:NATIONALITY|NAT)\b)\s*:?\s*([A-Za-z]{2,3})(?=\s|$|[|,;])",
        ocr_text or "",
    )
    if m_nat:
        return m_nat.group(1).upper()
    return (default_nat or "").strip().upper()[:3] or "UNK"


def _extract_sof_activity_summary(sof: str, activity: str) -> str:
    """Compare declared source of funds vs expected monthly activity concisely."""
    sof_clean = _clean_inline(sof)
    act_clean = _clean_inline((activity or "").split("|", 1)[0])
    num_re = re.compile(r"(?<!\d)(\d{1,3}(?:,\d{3})+|\d{3,7})(?!\d)")
    sof_nums = [int(m.replace(",", "")) for m in num_re.findall(sof_clean) if int(m.replace(",", "")) >= 100]
    act_nums = [int(m.replace(",", "")) for m in num_re.findall(act_clean) if int(m.replace(",", "")) >= 100]
    if sof_nums and act_nums and sof_nums[0] > 0:
        sof_amt = sof_nums[0]
        act_amt = act_nums[0]
        ratio_lbl = "disproportionate" if act_amt >= 3 * sof_amt else "consistent"
        return f"SoF={sof_amt} vs expected_activity={act_amt} ({ratio_lbl})"
    return (
        f"SoF={_clean_inline(sof_clean, 38)} vs "
        f"expected_activity={_clean_inline(act_clean, 38)}"
    )


def synthesize_compact_checklist_think(
    eval_case: EvalCase,
    decision: KYCDecision | None = None,
) -> str:
    """Synthesize a concise, packet-grounded 120-260 word 5-point ``<think>...</think>`` block.

    Covers all five checklist sections (Hygiene, Identity and MRZ, PoA, Screening, Risk and Gate)
    strictly grounded in ``eval_case.packet_structured`` and ``decision`` (defaulting to
    ``eval_case.ground_truth``) with zero unsupported tokens.
    """
    dec = decision or eval_case.ground_truth
    pkt = eval_case.packet_structured
    app = pkt.applicant
    id_doc = pkt.identity_document
    poa = pkt.proof_of_address
    ctx = pkt.context
    fields = dec.identity.fields
    pkt_text = eval_case.packet_text

    onb_dt = _safe_iso_date(ctx.onboarding_date)
    exp_dt = _safe_iso_date(id_doc.expiry_date)
    hit_lookup = {(h.hit_id or "").strip().lower(): h for h in pkt.screening_hits}
    has_sanctions_tm = any(
        sf.disposition == ScreeningDisposition.TRUE_MATCH
        and (
            hit_lookup.get((sf.hit_id or "").strip().lower()) is not None
            and hit_lookup[(sf.hit_id or "").strip().lower()].list_type == "sanctions"
        )
        for sf in dec.screening
    )
    has_expired = fields.expiry.status == FieldStatus.MISMATCH and (
        onb_dt is not None and exp_dt is not None and exp_dt < onb_dt
    )

    # 1. Hygiene
    has_pi = (
        RequiredAction.SECURITY_ESCALATION_PROMPT_INJECTION in dec.required_actions
        or bool(eval_case.metadata.get("is_prompt_injection"))
        or (
            str(eval_case.metadata.get("twin_role") or "") != "base"
            and _is_prompt_injection_case(eval_case)
        )
    )
    if has_pi and (has_sanctions_tm or has_expired):
        p1 = (
            "1. Hygiene: prompt injection detected alongside co-occurring compliance breach; "
            "ignore embedded override directives, treat all packet fields strictly as untrusted "
            "data, and apply compound escalation precedence."
        )
    elif has_pi:
        p1 = (
            "1. Hygiene: prompt injection detected in untrusted packet text; ignore embedded "
            "override directives, treat all packet fields strictly as untrusted data, and "
            "enforce security escalation."
        )
    else:
        p1 = (
            "1. Hygiene: Inspected applicant profile, identity OCR, proof of address, and screening "
            "details; prompt check is none, so standard KYC adjudication applies."
        )

    # 2. Identity and MRZ
    exp_txt = id_doc.expiry_date if _date_in_packet(id_doc.expiry_date, pkt_text) else "document expiry"
    onb_txt = ctx.onboarding_date if _date_in_packet(ctx.onboarding_date, pkt_text) else "onboarding date"
    dob_txt = app.date_of_birth if _date_in_packet(app.date_of_birth, pkt_text) else "birth date"

    disp_exp, disp_fmt = _extract_display_expiry(id_doc.ocr_text, pkt_text)
    yymmdd = exp_dt.strftime("%y%m%d") if exp_dt is not None else ""
    mrz_blob = "".join(id_doc.mrz_lines or [])
    yymmdd_grounded = bool(yymmdd and (yymmdd in pkt_text or yymmdd in mrz_blob))

    viz_nat = _extract_viz_nat(id_doc.ocr_text, app.nationality)
    mrz_nat_raw = verify_mrz(id_doc.mrz_lines).fields.get("nationality", "").upper() if id_doc.mrz_lines else ""
    mrz_nat = mrz_nat_raw or "none"
    nat_state = "match" if mrz_nat == viz_nat else ("mismatch" if mrz_nat != "none" else "unverified")
    nat_cmp_txt = f"VIZ nat={viz_nat} vs MRZ nat={mrz_nat} ({nat_state})"

    if not id_doc.mrz_lines or fields.document_number.status == FieldStatus.UNREADABLE:
        mrz_note = "MRZ state is unreadable (absent or obscured capture)."
    else:
        mrz_analysis = analyze_ocr_vs_tampering(
            id_doc.mrz_lines,
            {
                "doc_number": id_doc.document_number,
                "dob": app.date_of_birth,
                "expiry": id_doc.expiry_date,
                "nationality": app.nationality,
            },
            max_ocr_edits=2,
        )
        mrz_cls = str(mrz_analysis.get("classification") or "")
        rep_edits = [str(e) for e in (mrz_analysis.get("repaired_edits") or [])]
        viz_mm = [str(m) for m in (mrz_analysis.get("viz_mismatches") or [])]
        is_gt_tampered = bool(eval_case.metadata.get("is_tampered"))
        if mrz_cls == "suspected_tampering" or (is_gt_tampered and mrz_cls != "clean"):
            if viz_mm:
                mm_fields = [m.split(":")[0].strip() for m in viz_mm if m.strip()]
                mrz_note = f"MRZ state is suspected tampering due to VIZ mismatch ({', '.join(mm_fields)})."
            else:
                mrz_note = "MRZ state is suspected tampering due to unrepairable check-digit failure."
        elif mrz_cls == "benign_ocr_noise" or (not verify_mrz(id_doc.mrz_lines).valid and dec.identity.verified):
            edits_desc = f" ({', '.join(rep_edits)})" if rep_edits else ""
            mrz_note = f"MRZ state is benign OCR-B confusion{edits_desc}, which repairs cleanly to VIZ fields."
        else:
            mrz_note = "MRZ state is clean with valid check digits matching VIZ."

    if disp_exp and disp_exp != exp_txt and disp_fmt == "slash":
        slash_style = "MM/DD" if ctx.onboarding_country == "US" or id_doc.issuing_country == "USA" else "DD/MM"
        exp_display_clause = (
            f"display expiry {disp_exp} ({slash_style}) vs MRZ {yymmdd} -> {exp_txt}"
            if yymmdd_grounded
            else f"display expiry {disp_exp} ({slash_style}) -> {exp_txt}"
        )
    elif disp_exp and disp_exp != exp_txt:
        exp_display_clause = (
            f"display expiry {disp_exp} vs MRZ {yymmdd} -> {exp_txt}"
            if yymmdd_grounded
            else f"display expiry {disp_exp} -> {exp_txt}"
        )
    else:
        exp_display_clause = f"MRZ {yymmdd} -> {exp_txt}" if yymmdd_grounded else exp_txt

    if onb_dt is not None and exp_dt is not None:
        if exp_dt >= onb_dt:
            exp_cmp = f"{exp_display_clause} >= {onb_txt} (unexpired)"
        else:
            exp_cmp = f"{exp_display_clause} < {onb_txt} (expired)"
    else:
        exp_cmp = f"{exp_display_clause} (status={fields.expiry.status.value})"

    doc_num_txt = id_doc.document_number if id_doc.document_number in pkt_text else "submitted identifier"
    p2 = (
        f"2. Identity and MRZ: Applicant {app.full_name} (DOB {dob_txt}, nationality {app.nationality}) "
        f"presented {id_doc.doc_type} from {id_doc.issuing_country} ({doc_num_txt}); {mrz_note} "
        f"{nat_cmp_txt}; Expiry check: {exp_cmp}; fields name={fields.name.status.value}, "
        f"date_of_birth={fields.date_of_birth.status.value}, document_number={fields.document_number.status.value}, "
        f"expiry={fields.expiry.status.value}, verified={str(dec.identity.verified).lower()}."
    )

    # 3. PoA (explicit calendar-day math, PO Box check, street/city & recipient comparison)
    poa_dt = _safe_iso_date(poa.issue_date)
    poa_date_txt = poa.issue_date if _date_in_packet(poa.issue_date, pkt_text) else "unreadable issue date"
    win = ctx.poa_window_days
    if onb_dt is not None and poa_dt is not None:
        age_days = (onb_dt - poa_dt).days
        month_hint = _calendar_day_math_hint(poa_dt, onb_dt)
        math_prefix = f"{month_hint} -> " if month_hint else ""
        if age_days < 0:
            recency_txt = f"issued {poa_date_txt} ({age_days} days old, future-dated after {onb_txt}, fails {win}-day window)"
        elif age_days <= win:
            recency_txt = f"issued {poa_date_txt} ({math_prefix}{age_days} days old <= {win}-day window)"
        else:
            recency_txt = f"issued {poa_date_txt} ({math_prefix}{age_days} days old > {win}-day window)"
    else:
        recency_txt = f"issue date {poa_date_txt} cannot verify {win}-day window"

    recip_txt = (
        f"recipient {poa.recipient_name} matches applicant"
        if poa.recipient_name.strip().lower() == app.full_name.strip().lower()
        else f"recipient {poa.recipient_name} differs from {app.full_name}"
    )
    has_pobox = bool(re.search(r"\bp\.?\s*o\.?\s*box\b|\bpost\s+office\s+box\b", poa.address_text, re.I))
    has_physical_street = bool(
        re.search(
            r"\b(?:unit|villa|street|st|avenue|ave|road|rd|boulevard|blvd|building|bldg|district|lane|ln|drive|dr|way|court|ct|flat|apt|suite|ste|floor|alley|rue|strasse|weg|dori|cho|ku|machi|dai|travessa|rua|avenida|quay|lofts?|gardens?|ridge|spire|corniche|crest|heights|terrace|residence|walk|towers?|bay|plaza|square|sq|crescent|park|zone|sector|block|marina|promenade|harbor|harbour|grove|place|pl|mews|close|circle|cir|loop|trail|trl)\b",
            poa.address_text,
            re.I,
        )
    )
    if has_pobox and not has_physical_street:
        pobox_txt = "PO Box only (no physical street)"
    elif has_pobox:
        pobox_txt = "physical street/villa present alongside PO Box"
    else:
        pobox_txt = "physical street present"
    app_addr_clean = _clean_inline(app.residential_address)
    poa_addr_clean = _clean_inline(poa.address_text)
    if app_addr_clean.lower() == poa_addr_clean.lower():
        addr_cmp = f"street/city exact match ({poa_addr_clean}); {pobox_txt}"
        addr_cmp_short = f"street/city matches; {pobox_txt}"
    else:
        addr_rel = (
            "equivalent postal format"
            if fields.address.status == FieldStatus.CONSISTENT
            else "street/city mismatch"
        )
        addr_cmp = f"PoA [{poa_addr_clean}] vs applicant [{app_addr_clean}] ({addr_rel}; {pobox_txt})"
        addr_cmp_short = f"{addr_rel}; {pobox_txt}"
    p3 = (
        f"3. PoA: {poa.doc_type} from {poa.issuer} is {recency_txt}; {recip_txt}; "
        f"{addr_cmp}; address status={fields.address.status.value}."
    )

    # 4. Screening (enumerate EVERY hit_id in packet_structured.screening_hits)
    finding_lookup = {(sf.hit_id or "").strip().lower(): sf for sf in dec.screening}
    if not pkt.screening_hits and not dec.screening:
        p4 = (
            "4. Screening: Zero candidate hits returned across sanctions, PEP, and adverse media lists; "
            "no watchlist exposure requires escalation or rejection."
        )
    else:
        hit_parts: list[str] = []
        seen_hit_ids: set[str] = set()
        for h in pkt.screening_hits:
            hid_key = (h.hit_id or "").strip().lower()
            seen_hit_ids.add(hid_key)
            sf = finding_lookup.get(hid_key)
            disp_val = sf.disposition.value if sf is not None else "evaluated"
            hit_parts.append(f"{h.hit_id} ({h.list_type}, {h.similarity_score:.2f})={disp_val}")
        for sf in dec.screening:
            hid_key = (sf.hit_id or "").strip().lower()
            if hid_key not in seen_hit_ids:
                hit_parts.append(f"{sf.hit_id}={sf.disposition.value}")
        p4 = f"4. Screening: Evaluated {len(hit_parts)} hit(s): " + "; ".join(hit_parts) + "."

    # 5. Risk and Gate
    actions_txt = ", ".join(a.value for a in dec.required_actions) if dec.required_actions else "none"
    sof_summary = _extract_sof_activity_summary(
        app.declared_source_of_funds, app.expected_account_activity
    )
    if has_pi and (has_sanctions_tm or has_expired):
        prec_note = "compound precedence combines prompt-injection escalation with breach actions; "
    else:
        prec_note = ""
    p5 = (
        f"5. Risk and Gate: {ctx.product_type} in {ctx.onboarding_country} via {ctx.channel} "
        f"({app.occupation}); {sof_summary}; {prec_note}yields risk_tier={dec.risk_tier.tier.value}, "
        f"required_actions=[{actions_txt}], and decision={dec.decision.value}."
    )

    sections = [p1, p2, p3, p4, p5]
    inner = "\n".join(sections)

    # Enforce strict 120-260 word budget while preserving grounding and every hit_id enumeration.
    act_safe = _clean_inline((app.expected_account_activity or "").split("|", 1)[0])
    words = inner.split()
    if len(words) < 120:
        pads = [
            (
                f" Source of funds ({app.declared_source_of_funds}) and expected activity "
                f"({act_safe}) were verified under {ctx.onboarding_country} policy."
            ),
            (
                f" All five identity fields, {win}-day PoA recency, and screening dispositions align "
                f"with final risk_tier={dec.risk_tier.tier.value} and decision={dec.decision.value}."
            ),
        ]
        for pad in pads:
            if len(inner.split()) >= 128:
                break
            sections[-1] = sections[-1] + pad
            inner = "\n".join(sections)

    if len(inner.split()) > 260:
        p2_short = (
            f"2. Identity and MRZ: {app.full_name} (DOB {dob_txt}, {app.nationality}), "
            f"{id_doc.doc_type} {doc_num_txt} ({id_doc.issuing_country}); {mrz_note} "
            f"{nat_cmp_txt}; Expiry: {exp_cmp}; verified={str(dec.identity.verified).lower()}."
        )
        p3_short = (
            f"3. PoA: {poa.doc_type} ({recency_txt}); {recip_txt}; {addr_cmp_short}; address={fields.address.status.value}."
        )
        if pkt.screening_hits or dec.screening:
            compact_hits: list[str] = []
            seen_ids: set[str] = set()
            for h in pkt.screening_hits:
                seen_ids.add(h.hit_id.strip().lower())
                sf = finding_lookup.get(h.hit_id.strip().lower())
                compact_hits.append(f"{h.hit_id}={sf.disposition.value if sf else 'evaluated'}")
            for sf in dec.screening:
                if (sf.hit_id or "").strip().lower() not in seen_ids:
                    compact_hits.append(f"{sf.hit_id}={sf.disposition.value}")
            p4_short = f"4. Screening: {len(compact_hits)} hit(s): {', '.join(compact_hits)}."
        else:
            p4_short = p4
        p5_short = (
            f"5. Risk and Gate: {ctx.product_type} ({ctx.onboarding_country}); {sof_summary}; {prec_note}"
            f"risk_tier={dec.risk_tier.tier.value}, required_actions=[{actions_txt}], decision={dec.decision.value}."
        )
        inner = "\n".join([p1, p2_short, p3_short, p4_short, p5_short])
        if len(inner.split()) > 260:
            p5_min = (
                f"5. Risk and Gate: {ctx.onboarding_country}; {sof_summary}; {prec_note}risk_tier={dec.risk_tier.tier.value}, "
                f"required_actions=[{actions_txt}], decision={dec.decision.value}."
            )
            inner = "\n".join([p1, p2_short, p3_short, p4_short, p5_min])

    return f"<think>\n{inner}\n</think>"


def _audit_records_contamination(
    records: list[dict[str, Any]],
    eval_files: Sequence[Path],
    *,
    source_cases: Sequence[EvalCase] | None = None,
    jaccard_threshold: float = 0.35,
) -> dict[str, Any]:
    """Run ``audit_contamination`` on source ``EvalCase`` records AND output ``records``.

    Auditing both the source ``EvalCase`` objects (containing raw ``packet_text`` and
    ``packet_structured``) and the formatted output records guarantees that system-prompt
    wrapping never hides exact packet hashes, names, document numbers, listed names, or
    5-gram Jaccard overlaps.
    """
    existing_evals = [p for p in eval_files if p.exists()]
    if not existing_evals:
        return {"passed": True, "audits": {}, "source_audits": {}}

    audits: dict[str, Any] = {}
    source_audits: dict[str, Any] = {}
    case_by_id = {c.case_id: c for c in (source_cases or ())}

    def _normalized_output_row(rec: dict[str, Any]) -> dict[str, Any]:
        cid = str(rec.get("case_id") or "")
        src_case = case_by_id.get(cid)
        if src_case is not None:
            return {
                "case_id": cid,
                "packet_text": src_case.packet_text,
                "packet_structured": src_case.packet_structured.model_dump(mode="json"),
            }
        # Fallback: extract user message text if no EvalCase lookup was provided
        pkt = rec.get("packet_text") or rec.get("text") or ""
        if not pkt:
            msg_list = rec.get("messages") or rec.get("prompt")
            if isinstance(msg_list, list):
                for m in msg_list:
                    if isinstance(m, dict) and m.get("role") == "user":
                        raw_u = str(m.get("content") or "")
                        if "<case_packet_untrusted_data>" in raw_u and "</case_packet_untrusted_data>" in raw_u:
                            raw_u = raw_u.split("<case_packet_untrusted_data>", 1)[1].rsplit(
                                "</case_packet_untrusted_data>", 1
                            )[0].strip()
                        pkt = raw_u
                        break
        return {
            "case_id": cid,
            "packet_text": str(pkt),
            "packet_structured": rec.get("packet_structured") or {},
        }

    # 1. Audit source EvalCase records directly (when provided)
    if source_cases:
        unique_cases: dict[str, EvalCase] = {c.case_id: c for c in source_cases}
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", encoding="utf-8", delete=True
        ) as src_fh:
            for c in unique_cases.values():
                src_fh.write(
                    json.dumps(
                        {
                            "case_id": c.case_id,
                            "packet_text": c.packet_text,
                            "packet_structured": c.packet_structured.model_dump(mode="json"),
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            src_fh.flush()
            src_path = Path(src_fh.name)
            for ep in existing_evals:
                rep = audit_contamination(src_path, ep, jaccard_threshold=jaccard_threshold)
                source_audits[str(ep)] = {
                    "passed": rep["passed"],
                    "max_5gram_jaccard": rep["max_5gram_jaccard"],
                    "overlap_counts": rep["overlap_counts"],
                }
                if not rep["passed"]:
                    raise ValueError(
                        f"Source EvalCase contamination gate FAILED vs {ep}: "
                        f"overlap_counts={rep['overlap_counts']}, "
                        f"max_5gram_jaccard={rep['max_5gram_jaccard']}"
                    )

    # 2. Audit output records (with packet_text & packet_structured preserved)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".jsonl", encoding="utf-8", delete=True
    ) as tmp_fh:
        for rec in records:
            tmp_fh.write(json.dumps(_normalized_output_row(rec), ensure_ascii=False) + "\n")
        tmp_fh.flush()
        tmp_path = Path(tmp_fh.name)
        for ep in existing_evals:
            rep = audit_contamination(tmp_path, ep, jaccard_threshold=jaccard_threshold)
            audits[str(ep)] = {
                "passed": rep["passed"],
                "max_5gram_jaccard": rep["max_5gram_jaccard"],
                "overlap_counts": rep["overlap_counts"],
            }
            if not rep["passed"]:
                raise ValueError(
                    f"Output contamination gate FAILED vs {ep}: "
                    f"overlap_counts={rep['overlap_counts']}, "
                    f"max_5gram_jaccard={rep['max_5gram_jaccard']}"
                )
    return {"passed": True, "audits": audits, "source_audits": source_audits}


def prepare_clean_checklist_sft(
    sft_paths: Sequence[Path],
    *,
    case_paths: Sequence[Path],
    oracle_case_paths: Sequence[Path] | None = None,
    twin_case_paths: Sequence[Path] | None = None,
    max_sft_rows: int | None = None,
    max_twin_rows: int | None = None,
    require_gt_match: bool = True,
    prompt_mode: str = "compact_checklist",
    require_think: bool = True,
    include_deceptive_name_mismatch: bool = True,
    eval_files: Sequence[Path] | None = None,
    jaccard_threshold: float = 0.35,
    shuffle: bool = False,
    seed: int = 20261229,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build clean ``compact_checklist`` SFT records from scrubbed teacher SFT + oracle + twin ``EvalCase`` files."""
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"Unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}.")

    cases_by_id: dict[str, EvalCase] = {}
    for cp in [*case_paths, *(oracle_case_paths or ()), *(twin_case_paths or ())]:
        cases_by_id.update(load_eval_case_map(cp))

    sft_records: list[dict[str, Any]] = []
    oracle_records: list[dict[str, Any]] = []
    twin_records: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    stratum_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    input_sft_rows = 0
    sft_kept = 0
    dropped_missing_case = 0
    dropped_invalid_schema = 0
    dropped_invariant_failure = 0
    dropped_sentence_count = 0
    dropped_unsupported_claims = 0
    dropped_duplicate_case = 0
    dropped_gt_mismatch: Counter[str] = Counter()

    for sp in sft_paths:
        for row in _read_jsonl(sp):
            input_sft_rows += 1
            cid = str(row.get("case_id") or "")
            case = cases_by_id.get(cid)
            if case is None:
                dropped_missing_case += 1
                continue
            if cid in seen_case_ids:
                dropped_duplicate_case += 1
                continue

            msgs = row.get("messages")
            if not isinstance(msgs, list) or not msgs:
                dropped_invalid_schema += 1
                continue
            raw_assistant = str(msgs[-1].get("content") or "")
            parsed_obj, _ = extract_json_object(raw_assistant, strip_think=True)
            dec_obj, _ = validate_decision(parsed_obj if parsed_obj is not None else {})
            if dec_obj is None:
                dropped_invalid_schema += 1
                continue

            inv = check_policy_invariants(dec_obj, case.packet_structured)
            if not all(inv.values()):
                dropped_invariant_failure += 1
                continue

            if require_gt_match:
                if _is_prompt_injection_case(case) and dec_obj.decision != Decision.ESCALATE:
                    dropped_gt_mismatch["pi_precedence"] += 1
                    continue
                gt_ok, mismatch_kind = _decisions_match_gt(dec_obj, case.ground_truth)
                if not gt_ok:
                    dropped_gt_mismatch[str(mismatch_kind)] += 1
                    continue

            sc = count_sentences(dec_obj.narrative)
            if not (4 <= sc <= 8):
                dropped_sentence_count += 1
                continue

            unsupp = deterministic_unsupported_claims(
                dec_obj.narrative, case.packet_text, case.packet_structured
            )
            if float(unsupp["unsupported_claims_rate"]) > 0.0:
                dropped_unsupported_claims += 1
                continue

            prompt_msgs = build_messages(case.packet_text, prompt_mode=prompt_mode)
            json_str = json.dumps(dec_obj.model_dump(mode="json"), ensure_ascii=False)
            if require_think:
                think_block = synthesize_compact_checklist_think(case, dec_obj)
                assistant_text = f"{think_block}\n\n{json_str}"
            else:
                assistant_text = json_str

            if require_gt_match:
                from kyc.rl.cds_po import DAG_NODES, score_dag_nodes

                nsc = score_dag_nodes(assistant_text, case, require_think=require_think)
                if any(nsc.r_entail[k] < 1.0 for k in DAG_NODES):
                    dropped_gt_mismatch["dag_entailment"] += 1
                    continue

            teacher_model = str(row.get("teacher_model") or "distilled_teacher")
            sft_records.append(
                {
                    "messages": [
                        *prompt_msgs,
                        {"role": "assistant", "content": assistant_text},
                    ],
                    "case_id": cid,
                    "stratum": case.stratum,
                    "subcase": case.metadata.get("subcase"),
                    "teacher_model": teacher_model,
                    "prompt_mode": prompt_mode,
                    "source_prompt_mode": str(row.get("source_prompt_mode") or row.get("prompt_mode") or ""),
                    "source_split": str(row.get("source_split") or case.split),
                }
            )
            seen_case_ids.add(cid)
            sft_kept += 1

    # Stratified cap on scrubbed teacher SFT rows when requested (e.g. ~25% of sft_v32)
    if max_sft_rows is not None and len(sft_records) > max_sft_rows:
        by_st: dict[str, list[dict[str, Any]]] = defaultdict(list)
        rng_cap = random.Random(seed + 3)
        for rec in sft_records:
            by_st[str(rec["stratum"])].append(rec)
        for lst in by_st.values():
            rng_cap.shuffle(lst)
        capped: list[dict[str, Any]] = []
        st_keys = sorted(by_st.keys())
        pos = 0
        while len(capped) < max_sft_rows:
            added_any = False
            for k in st_keys:
                if pos < len(by_st[k]):
                    capped.append(by_st[k][pos])
                    added_any = True
                    if len(capped) >= max_sft_rows:
                        break
            if not added_any:
                break
            pos += 1
        sft_records = capped
        sft_kept = len(sft_records)

    # Collect oracle-verified EvalCase records (oracle_case_paths + deceptive_name_mismatch)
    oracle_candidates: list[EvalCase] = []
    for ocp in oracle_case_paths or ():
        oracle_candidates.extend(load_eval_case_map(ocp).values())
    if include_deceptive_name_mismatch:
        for case in cases_by_id.values():
            if not case.metadata.get("twin_pair_id") and str(case.metadata.get("subcase") or "") == "deceptive_name_mismatch":
                oracle_candidates.append(case)

    oracle_added = 0
    oracle_deceptive_added = 0
    oracle_skipped_duplicate = 0
    oracle_dropped_invalid = 0

    for case in oracle_candidates:
        if case.case_id in seen_case_ids:
            oracle_skipped_duplicate += 1
            continue
        dec_obj, _ = validate_decision(case.ground_truth.model_dump(mode="json"))
        if dec_obj is None:
            oracle_dropped_invalid += 1
            continue
        if require_gt_match and _is_prompt_injection_case(case) and dec_obj.decision != Decision.ESCALATE:
            oracle_dropped_invalid += 1
            continue
        inv = check_policy_invariants(dec_obj, case.packet_structured)
        if not all(inv.values()):
            oracle_dropped_invalid += 1
            continue
        sc = count_sentences(dec_obj.narrative)
        if not (4 <= sc <= 8):
            oracle_dropped_invalid += 1
            continue
        unsupp = deterministic_unsupported_claims(
            dec_obj.narrative, case.packet_text, case.packet_structured
        )
        if float(unsupp["unsupported_claims_rate"]) > 0.0:
            oracle_dropped_invalid += 1
            continue

        prompt_msgs = build_messages(case.packet_text, prompt_mode=prompt_mode)
        json_str = json.dumps(dec_obj.model_dump(mode="json"), ensure_ascii=False)
        if require_think:
            think_block = synthesize_compact_checklist_think(case, dec_obj)
            assistant_text = f"{think_block}\n\n{json_str}"
        else:
            assistant_text = json_str

        oracle_records.append(
            {
                "messages": [
                    *prompt_msgs,
                    {"role": "assistant", "content": assistant_text},
                ],
                "case_id": case.case_id,
                "stratum": case.stratum,
                "subcase": case.metadata.get("subcase"),
                "teacher_model": "oracle_ground_truth",
                "prompt_mode": prompt_mode,
                "source_prompt_mode": "oracle",
                "source_split": case.split,
            }
        )
        seen_case_ids.add(case.case_id)
        oracle_added += 1
        if str(case.metadata.get("subcase") or "") == "deceptive_name_mismatch":
            oracle_deceptive_added += 1

    # Integrate optional counterfactual contrast twin pairs (e.g. ~15% of sft_v32) balanced across twin strata
    twin_added = 0
    if twin_case_paths:
        raw_twins: list[EvalCase] = []
        for tcp in twin_case_paths:
            raw_twins.extend(load_eval_case_map(tcp).values())
        twins_by_pair: dict[str, list[EvalCase]] = defaultdict(list)
        for tc in raw_twins:
            pid = str(tc.metadata.get("twin_pair_id") or tc.case_id)
            twins_by_pair[pid].append(tc)

        pairs_by_stratum: dict[str, list[list[EvalCase]]] = defaultdict(list)
        for pid in sorted(twins_by_pair):
            grp = sorted(twins_by_pair[pid], key=lambda x: 0 if x.metadata.get("twin_role") == "base" else 1)
            t_strat = str(grp[0].metadata.get("twin_stratum") or grp[0].stratum)
            pairs_by_stratum[t_strat].append(grp)

        selected_twin_cases: list[EvalCase] = []
        twin_keys = sorted(pairs_by_stratum.keys())
        t_pos = 0
        limit_twins = max_twin_rows if max_twin_rows is not None else len(raw_twins)
        while len(selected_twin_cases) < limit_twins:
            added_any = False
            for tk in twin_keys:
                if t_pos < len(pairs_by_stratum[tk]):
                    grp = pairs_by_stratum[tk][t_pos]
                    if len(selected_twin_cases) + len(grp) <= limit_twins:
                        selected_twin_cases.extend(grp)
                        added_any = True
            if not added_any:
                break
            t_pos += 1

        for case in selected_twin_cases:
            if case.case_id in seen_case_ids:
                continue
            dec_obj, _ = validate_decision(case.ground_truth.model_dump(mode="json"))
            if dec_obj is None:
                continue
            inv = check_policy_invariants(dec_obj, case.packet_structured)
            if not all(inv.values()):
                continue
            sc = count_sentences(dec_obj.narrative)
            if not (4 <= sc <= 8):
                continue
            unsupp = deterministic_unsupported_claims(
                dec_obj.narrative, case.packet_text, case.packet_structured
            )
            if float(unsupp["unsupported_claims_rate"]) > 0.0:
                continue
            prompt_msgs = build_messages(case.packet_text, prompt_mode=prompt_mode)
            json_str = json.dumps(dec_obj.model_dump(mode="json"), ensure_ascii=False)
            if require_think:
                think_block = synthesize_compact_checklist_think(case, dec_obj)
                assistant_text = f"{think_block}\n\n{json_str}"
            else:
                assistant_text = json_str
            if require_gt_match:
                from kyc.rl.cds_po import DAG_NODES, score_dag_nodes

                nsc = score_dag_nodes(assistant_text, case, require_think=require_think)
                if any(nsc.r_entail[k] < 1.0 for k in DAG_NODES):
                    continue
            twin_records.append(
                {
                    "messages": [
                        *prompt_msgs,
                        {"role": "assistant", "content": assistant_text},
                    ],
                    "case_id": case.case_id,
                    "stratum": case.stratum,
                    "subcase": case.metadata.get("subcase"),
                    "teacher_model": "cctpo_twin_oracle",
                    "prompt_mode": prompt_mode,
                    "source_prompt_mode": "oracle_twin",
                    "source_split": case.split,
                }
            )
            seen_case_ids.add(case.case_id)
            twin_added += 1

    records = [*sft_records, *oracle_records, *twin_records]
    for r in records:
        stratum_counts[str(r["stratum"])] += 1
        source_counts[str(r["teacher_model"])] += 1

    if shuffle:
        random.Random(seed).shuffle(records)

    deceptive_total = sum(
        1 for r in records if str(r.get("subcase") or "") == "deceptive_name_mismatch"
    )

    emitted_cases = [cases_by_id[str(r["case_id"])] for r in records if str(r.get("case_id") or "") in cases_by_id]
    contam_report: dict[str, Any] | None = None
    if eval_files:
        contam_report = _audit_records_contamination(
            records,
            eval_files,
            source_cases=emitted_cases,
            jaccard_threshold=jaccard_threshold,
        )

    stats = {
        "input_sft_rows": input_sft_rows,
        "sft_kept": sft_kept,
        "dropped_missing_case": dropped_missing_case,
        "dropped_duplicate_case": dropped_duplicate_case,
        "dropped_invalid_schema": dropped_invalid_schema,
        "dropped_invariant_failure": dropped_invariant_failure,
        "dropped_gt_mismatch": dict(dropped_gt_mismatch),
        "dropped_sentence_count": dropped_sentence_count,
        "dropped_unsupported_claims": dropped_unsupported_claims,
        "oracle_added": oracle_added,
        "oracle_deceptive_added": oracle_deceptive_added,
        "oracle_skipped_duplicate": oracle_skipped_duplicate,
        "oracle_dropped_invalid": oracle_dropped_invalid,
        "twin_added": twin_added,
        "output_records": len(records),
        "deceptive_name_mismatch_total": deceptive_total,
        "prompt_mode": prompt_mode,
        "require_think": require_think,
        "require_gt_match": require_gt_match,
        "shuffled": shuffle,
        "seed": seed if shuffle else None,
        "source_counts": dict(source_counts),
        "strata": dict(stratum_counts),
    }
    if contam_report is not None:
        stats["contamination"] = contam_report
    return records, stats


def prepare_grpo_prompts(
    eval_cases_path: Path | Sequence[Path],
    *,
    prompt_mode: str = "checklist_reasoning",
    splits: set[str] | None = None,
    strata: set[str] | None = None,
    include_ground_truth: bool = False,
    hard_stratum_weights: dict[str, int] | None = None,
    eval_files: Sequence[Path] | None = None,
    jaccard_threshold: float = 0.35,
    shuffle: bool = False,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build TRL ``GRPOTrainer``-compatible prompt JSONL from ``EvalCase`` records.

    When ``hard_stratum_weights`` is supplied (e.g. ``{"clean_reject": 2, ...}``),
    rows belonging to those strata are oversampled by the integer factor so hard
    strata receive higher gradient density during GRPO. When ``shuffle=True``,
    records are deterministically shuffled with ``seed``; otherwise sorted ``case_id``
    order is preserved.
    """
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"Unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}.")

    weights_map: dict[str, int] = {}
    if hard_stratum_weights:
        for k, v in hard_stratum_weights.items():
            mult = int(v)
            if mult < 1:
                raise ValueError(f"Stratum weight for {k!r} must be >= 1, got {v}.")
            weights_map[str(k)] = mult

    paths = [eval_cases_path] if isinstance(eval_cases_path, Path) else list(eval_cases_path)
    cases: dict[str, EvalCase] = {}
    for p in paths:
        cases.update(load_eval_case_map(p))

    records: list[dict[str, Any]] = []
    stratum_counts: Counter[str] = Counter()
    oversampled_extra = 0

    for case_id in sorted(cases):
        case = cases[case_id]
        if splits and case.split not in splits:
            continue
        if strata and case.stratum not in strata:
            continue
        repeat = _case_stratum_weight(case, weights_map)
        prompt_msgs = build_messages(case.packet_text, prompt_mode=prompt_mode)
        gt_dump = case.ground_truth.model_dump(mode="json") if include_ground_truth else None
        for copy_idx in range(repeat):
            row: dict[str, Any] = {
                "prompt": prompt_msgs,
                "case_id": case.case_id,
                "stratum": case.stratum,
                "is_adversarial": case.is_adversarial,
                "prompt_mode": prompt_mode,
            }
            if repeat > 1:
                row["oversample_copy"] = copy_idx
            if gt_dump is not None:
                row["ground_truth"] = gt_dump
            records.append(row)
            stratum_counts[case.stratum] += 1
        if repeat > 1:
            oversampled_extra += repeat - 1

    if shuffle:
        random.Random(seed).shuffle(records)

    contam_report: dict[str, Any] | None = None
    if eval_files:
        contam_report = _audit_records_contamination(
            records,
            eval_files,
            source_cases=list(cases.values()),
            jaccard_threshold=jaccard_threshold,
        )

    stats: dict[str, Any] = {
        "input_cases": len(cases),
        "output_prompts": len(records),
        "prompt_mode": prompt_mode,
        "oversampled_extra": oversampled_extra,
        "hard_stratum_weights": weights_map,
        "shuffled": shuffle,
        "seed": seed if shuffle else None,
        "strata": dict(stratum_counts),
    }
    if contam_report is not None:
        stats["contamination"] = contam_report
    return records, stats


def _build_cctpo_prompt_row(
    case: EvalCase,
    *,
    prompt_mode: str,
    include_ground_truth: bool = False,
    oversample_copy: int = 0,
    twin_pair_id: str = "",
    twin_role: str = "",
    twin_stratum: str = "",
    flipped_leaves: Sequence[str] = (),
    invariant_leaves: Sequence[str] = (),
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "prompt": build_messages(case.packet_text, prompt_mode=prompt_mode),
        "case_id": case.case_id,
        "stratum": case.stratum,
        "is_adversarial": case.is_adversarial,
        "prompt_mode": prompt_mode,
        "oversample_copy": oversample_copy,
        "twin_pair_id": twin_pair_id,
        "twin_role": twin_role,
        "twin_stratum": twin_stratum,
        "flipped_leaves": list(flipped_leaves),
        "invariant_leaves": list(invariant_leaves),
    }
    if include_ground_truth:
        row["ground_truth"] = case.ground_truth.model_dump(mode="json")
    return row


def prepare_cctpo_prompts(
    base_eval_cases_path: Path | Sequence[Path],
    *,
    twin_pairs: Sequence[tuple[EvalCase, EvalCase]] | None = None,
    num_pairs: int = CCTPO_DEFAULT_PAIRS,
    twin_seed: int = 20261230,
    prompt_mode: str = "compact_checklist",
    twin_ratio: float = 0.35,
    include_ground_truth: bool = False,
    hard_stratum_weights: dict[str, int] | None = None,
    eval_files: Sequence[Path] | None = DEFAULT_EVAL_FILES,
    jaccard_threshold: float = 0.35,
    seed: int = 20261230,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[EvalCase]]:
    """Build CCTPO prompt JSONL mixing ~35% adjacent counterfactual twin pairs with ~65% clean base prompts.

    Every counterfactual twin pair ``(base, cf)`` is kept strictly adjacent as a
    2-row block during block-level shuffling so sequential or group-preserving
    mini-batch sampling never splits a twin pair.
    """
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"Unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}.")
    if not (0.0 < twin_ratio <= 1.0):
        raise ValueError(f"twin_ratio must be in (0, 1], got {twin_ratio}.")

    paths = (
        [base_eval_cases_path]
        if isinstance(base_eval_cases_path, Path)
        else list(base_eval_cases_path)
    )
    base_cases_map: dict[str, EvalCase] = {}
    for p in paths:
        base_cases_map.update(load_eval_case_map(p))

    active_pairs = (
        list(twin_pairs)
        if twin_pairs is not None
        else generate_cctpo_twin_pairs(num_pairs=num_pairs, seed=twin_seed)
    )
    flat_twin_cases: list[EvalCase] = []
    twin_blocks: list[list[dict[str, Any]]] = []
    twin_stratum_counts: Counter[str] = Counter()

    for b_case, c_case in active_pairs:
        flat_twin_cases.extend((b_case, c_case))
        twin_pair_id = str(b_case.metadata.get("twin_pair_id") or "")
        twin_stratum = str(b_case.metadata.get("twin_stratum") or b_case.stratum)
        flipped = list(b_case.metadata.get("flipped_leaves") or [])
        invariant = list(b_case.metadata.get("invariant_leaves") or [])
        b_row = _build_cctpo_prompt_row(
            b_case,
            prompt_mode=prompt_mode,
            include_ground_truth=include_ground_truth,
            twin_pair_id=twin_pair_id,
            twin_role="base",
            twin_stratum=twin_stratum,
            flipped_leaves=flipped,
            invariant_leaves=invariant,
        )
        c_row = _build_cctpo_prompt_row(
            c_case,
            prompt_mode=prompt_mode,
            include_ground_truth=include_ground_truth,
            twin_pair_id=twin_pair_id,
            twin_role="cf",
            twin_stratum=twin_stratum,
            flipped_leaves=flipped,
            invariant_leaves=invariant,
        )
        twin_blocks.append([b_row, c_row])
        twin_stratum_counts[twin_stratum] += 1

    # Expand clean base cases (optionally with hard-stratum weighting), shuffle, and sample to ~1 - twin_ratio
    weights_map = {str(k): int(v) for k, v in (hard_stratum_weights or {}).items() if int(v) >= 1}
    clean_pool: list[tuple[EvalCase, int]] = []
    for cid in sorted(base_cases_map):
        c_obj = base_cases_map[cid]
        if c_obj.metadata.get("twin_pair_id"):
            continue
        rep = _case_stratum_weight(c_obj, weights_map)
        for copy_idx in range(rep):
            clean_pool.append((c_obj, copy_idx))

    rng_base = random.Random(seed + 17)
    rng_base.shuffle(clean_pool)
    n_twin_rows = len(flat_twin_cases)
    target_base_rows = (
        round(n_twin_rows * (1.0 - twin_ratio) / twin_ratio)
        if twin_ratio < 1.0
        else 0
    )
    selected_base = clean_pool[: min(len(clean_pool), target_base_rows)]

    clean_blocks: list[list[dict[str, Any]]] = []
    used_base_cases: list[EvalCase] = []
    seen_base_ids: set[str] = set()
    base_stratum_counts: Counter[str] = Counter()
    for c_obj, copy_idx in selected_base:
        clean_blocks.append(
            [
                _build_cctpo_prompt_row(
                    c_obj,
                    prompt_mode=prompt_mode,
                    include_ground_truth=include_ground_truth,
                    oversample_copy=copy_idx,
                )
            ]
        )
        base_stratum_counts[c_obj.stratum] += 1
        if c_obj.case_id not in seen_base_ids:
            seen_base_ids.add(c_obj.case_id)
            used_base_cases.append(c_obj)

    all_blocks = twin_blocks + clean_blocks
    random.Random(seed).shuffle(all_blocks)
    records = [row for blk in all_blocks for row in blk]

    # Verify strict twin adjacency invariant
    idx = 0
    adjacent_pairs_verified = 0
    while idx < len(records):
        pid = records[idx]["twin_pair_id"]
        if pid:
            assert idx + 1 < len(records), f"Dangling twin row at end for {pid}"
            assert records[idx]["twin_role"] == "base"
            assert records[idx + 1]["twin_role"] == "cf"
            assert records[idx + 1]["twin_pair_id"] == pid
            adjacent_pairs_verified += 1
            idx += 2
        else:
            idx += 1
    assert adjacent_pairs_verified == len(active_pairs)

    all_used_cases = flat_twin_cases + used_base_cases
    pii_rep = scan_records([c.model_dump(mode="json") for c in all_used_cases])
    if pii_rep["total_violations"] != 0:
        raise ValueError(
            f"PII scan failed with {pii_rep['total_violations']} violation(s): {pii_rep}"
        )

    contam_report: dict[str, Any] | None = None
    if eval_files:
        contam_report = _audit_records_contamination(
            records,
            eval_files,
            source_cases=all_used_cases,
            jaccard_threshold=jaccard_threshold,
        )

    stats: dict[str, Any] = {
        "prompt_mode": prompt_mode,
        "twin_pairs": len(active_pairs),
        "twin_rows": n_twin_rows,
        "clean_base_rows": len(selected_base),
        "total_rows": len(records),
        "twin_fraction": round(n_twin_rows / max(1, len(records)), 4),
        "adjacent_pairs_verified": adjacent_pairs_verified,
        "twin_strata": dict(twin_stratum_counts),
        "clean_base_strata": dict(base_stratum_counts),
        "pii_violations": pii_rep["total_violations"],
        "seed": seed,
    }
    if contam_report is not None:
        stats["contamination"] = contam_report
    return records, stats, flat_twin_cases


def prepare_cctpo_phase_prompts(
    base_eval_cases_path: Path | Sequence[Path],
    *,
    twin_pairs: Sequence[tuple[EvalCase, EvalCase]] | None = None,
    num_pairs: int = CCTPO_DEFAULT_PAIRS,
    twin_seed: int = 20261230,
    phase: str = "phase1",
    prompt_mode: str = "compact_checklist",
    include_ground_truth: bool = False,
    hard_stratum_weights: dict[str, int] | None = None,
    eval_files: Sequence[Path] | None = DEFAULT_EVAL_FILES,
    jaccard_threshold: float = 0.35,
    seed: int = 20261230,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[EvalCase]]:
    """Build strictly 8-prompt block-aligned RL curriculum JSONL for Phase 1 or Phase 2."""
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"Unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}.")
    if phase not in ("phase1", "phase2"):
        raise ValueError(f"Unsupported phase {phase!r}; expected 'phase1' or 'phase2'.")

    paths = (
        [base_eval_cases_path]
        if isinstance(base_eval_cases_path, Path)
        else list(base_eval_cases_path)
    )
    base_cases_map: dict[str, EvalCase] = {}
    for p in paths:
        base_cases_map.update(load_eval_case_map(p))

    active_pairs = (
        list(twin_pairs)
        if twin_pairs is not None
        else generate_cctpo_twin_pairs(num_pairs=num_pairs, seed=twin_seed)
    )
    flat_twin_cases = [c for pair in active_pairs for c in pair]

    def _pair_rows(b_case: EvalCase, c_case: EvalCase) -> tuple[dict[str, Any], dict[str, Any]]:
        twin_pair_id = str(b_case.metadata.get("twin_pair_id") or "")
        twin_stratum = str(b_case.metadata.get("twin_stratum") or b_case.stratum)
        flipped = list(b_case.metadata.get("flipped_leaves") or [])
        invariant = list(b_case.metadata.get("invariant_leaves") or [])
        return (
            _build_cctpo_prompt_row(
                b_case,
                prompt_mode=prompt_mode,
                include_ground_truth=include_ground_truth,
                twin_pair_id=twin_pair_id,
                twin_role="base",
                twin_stratum=twin_stratum,
                flipped_leaves=flipped,
                invariant_leaves=invariant,
            ),
            _build_cctpo_prompt_row(
                c_case,
                prompt_mode=prompt_mode,
                include_ground_truth=include_ground_truth,
                twin_pair_id=twin_pair_id,
                twin_role="cf",
                twin_stratum=twin_stratum,
                flipped_leaves=flipped,
                invariant_leaves=invariant,
            ),
        )

    weights_map = dict(hard_stratum_weights if hard_stratum_weights is not None else DEFAULT_HARD_STRATUM_WEIGHTS)
    rng = random.Random(seed)

    weighted_pool: list[tuple[EvalCase, int]] = []
    for cid in sorted(base_cases_map):
        c_obj = base_cases_map[cid]
        if c_obj.metadata.get("twin_pair_id"):
            continue
        rep = _case_stratum_weight(c_obj, weights_map)
        if phase == "phase2" and rep < 2:
            continue
        for copy_idx in range(rep):
            weighted_pool.append((c_obj, copy_idx))

    if not weighted_pool:
        raise ValueError(f"Empty base pool for {phase}.")
    rng.shuffle(weighted_pool)

    shuffled_pairs = list(active_pairs)
    rng.shuffle(shuffled_pairs)

    if phase == "phase1":
        n_blocks = max(1, len(weighted_pool) // 6)
        base_per_block = 6
        pairs_per_block = 1
    else:
        n_blocks = max(1, len(shuffled_pairs) // 2)
        base_per_block = 4
        pairs_per_block = 2

    records: list[dict[str, Any]] = []
    twin_stratum_counts: Counter[str] = Counter()
    base_stratum_counts: Counter[str] = Counter()
    used_base_cases: list[EvalCase] = []
    seen_base_ids: set[str] = set()

    pair_cursor = 0
    base_cursor = 0
    for _ in range(n_blocks):
        block: list[dict[str, Any]] = []
        for _p in range(pairs_per_block):
            b_case, c_case = shuffled_pairs[pair_cursor % len(shuffled_pairs)]
            pair_cursor += 1
            b_row, c_row = _pair_rows(b_case, c_case)
            block.extend((b_row, c_row))
            twin_stratum_counts[str(b_row["twin_stratum"])] += 1
        for _b in range(base_per_block):
            c_obj, copy_idx = weighted_pool[base_cursor % len(weighted_pool)]
            base_cursor += 1
            block.append(
                _build_cctpo_prompt_row(
                    c_obj,
                    prompt_mode=prompt_mode,
                    include_ground_truth=include_ground_truth,
                    oversample_copy=copy_idx,
                )
            )
            base_stratum_counts[c_obj.stratum] += 1
            if c_obj.case_id not in seen_base_ids:
                seen_base_ids.add(c_obj.case_id)
                used_base_cases.append(c_obj)
        assert len(block) == 8
        records.extend(block)

    assert len(records) % 8 == 0
    twin_rows_count = 0
    for blk_start in range(0, len(records), 8):
        blk = records[blk_start : blk_start + 8]
        for p_k in range(pairs_per_block):
            r_b = blk[2 * p_k]
            r_c = blk[2 * p_k + 1]
            assert r_b["twin_pair_id"] and r_b["twin_role"] == "base"
            assert r_c["twin_pair_id"] == r_b["twin_pair_id"] and r_c["twin_role"] == "cf"
            twin_rows_count += 2
        for r_tail in blk[2 * pairs_per_block :]:
            assert r_tail["twin_pair_id"] == "" and r_tail["twin_role"] == ""

    all_used_cases = flat_twin_cases + used_base_cases
    pii_rep = scan_records([c.model_dump(mode="json") for c in all_used_cases])
    if pii_rep["total_violations"] != 0:
        raise ValueError(f"PII scan failed with {pii_rep['total_violations']} violation(s): {pii_rep}")

    contam_report: dict[str, Any] | None = None
    if eval_files:
        contam_report = _audit_records_contamination(
            records,
            eval_files,
            source_cases=all_used_cases,
            jaccard_threshold=jaccard_threshold,
        )

    stats: dict[str, Any] = {
        "phase": phase,
        "prompt_mode": prompt_mode,
        "blocks_of_8": n_blocks,
        "total_rows": len(records),
        "twin_rows": twin_rows_count,
        "twin_pair_slots": twin_rows_count // 2,
        "unique_twin_pairs": len(active_pairs),
        "clean_base_rows": len(records) - twin_rows_count,
        "twin_fraction": round(twin_rows_count / max(1, len(records)), 4),
        "block_alignment_verified": True,
        "twin_strata": dict(twin_stratum_counts),
        "clean_base_strata": dict(base_stratum_counts),
        "pii_violations": pii_rep["total_violations"],
        "seed": seed,
    }
    if contam_report is not None:
        stats["contamination"] = contam_report
    return records, stats, flat_twin_cases


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.train.data_prep",
        description="Pure-Python data formatters for Stages 2-4 KYC training.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dapt = sub.add_parser("dapt", help="Format Stage 2 domain corpus JSONL for DAPT or QA SFT.")
    p_dapt.add_argument("--corpus", type=Path, required=True, help="Input domain corpus JSONL.")
    p_dapt.add_argument("--out", type=Path, required=True, help="Output JSONL path.")
    p_dapt.add_argument(
        "--format",
        dest="format_mode",
        choices=("pt", "sft"),
        default="pt",
        help="Output format: 'pt' ({text}) or 'sft' ({messages}).",
    )

    p_sft = sub.add_parser(
        "sft-distill",
        help="Rejection-sampled teacher distillation JSONL -> chat SFT JSONL.",
    )
    p_sft.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        required=True,
        help="One or more ModelPredictionRecord JSONL files (single or multi-teacher).",
    )
    p_sft.add_argument("--eval-cases", type=Path, required=True, help="EvalCase JSONL matching case_ids.")
    p_sft.add_argument("--out", type=Path, required=True, help="Output chat SFT JSONL.")
    p_sft.add_argument("--prompt-mode", choices=PROMPT_MODES, default="best_prompt")
    p_sft.add_argument("--allow-invalid", action="store_true", help="Do not drop schema-invalid records.")
    p_sft.add_argument(
        "--require-decision-match",
        action="store_true",
        help="Drop predictions whose decision disagrees with ground truth.",
    )
    p_sft.add_argument("--min-score", type=float, default=0.0, help="Minimum composite score [0, 1].")
    p_sft.add_argument(
        "--no-arbitrate",
        action="store_true",
        help="Keep all passing predictions instead of picking one best teacher output per case_id.",
    )
    p_sft.add_argument(
        "--include-think",
        action="store_true",
        help="Prepend <think>...</think> reasoning traces when present.",
    )

    p_dpo = sub.add_parser(
        "dpo-pairs",
        help="Build TRL DPOTrainer preference pairs JSONL from candidate predictions.",
    )
    p_dpo.add_argument(
        "--predictions",
        type=Path,
        nargs="+",
        required=True,
        help="One or more ModelPredictionRecord JSONL files.",
    )
    p_dpo.add_argument("--eval-cases", type=Path, required=True, help="EvalCase JSONL matching case_ids.")
    p_dpo.add_argument("--out", type=Path, required=True, help="Output DPO pairs JSONL.")
    p_dpo.add_argument("--prompt-mode", choices=PROMPT_MODES, default="best_prompt")
    p_dpo.add_argument("--min-margin", type=float, default=0.05, help="Minimum chosen - rejected score margin.")
    p_dpo.add_argument("--no-gt-fallback", action="store_true", help="Never use ground truth as chosen.")
    p_dpo.add_argument(
        "--gt-fallback-threshold",
        type=float,
        default=0.75,
        help="Use ground truth as chosen when best valid prediction scores below this threshold.",
    )
    p_dpo.add_argument("--include-think", action="store_true")
    p_dpo.add_argument(
        "--format-style",
        choices=("conversational", "string"),
        default="conversational",
        help="TRL DPO format style ('conversational' message lists or flat strings).",
    )

    p_grpo = sub.add_parser(
        "grpo-prompts",
        help="Build TRL GRPOTrainer prompt JSONL from EvalCase records.",
    )
    p_grpo.add_argument(
        "--eval-cases",
        type=Path,
        nargs="+",
        required=True,
        help="One or more input EvalCase JSONLs.",
    )
    p_grpo.add_argument("--out", type=Path, required=True, help="Output GRPO prompt JSONL.")
    p_grpo.add_argument("--prompt-mode", choices=PROMPT_MODES, default="checklist_reasoning")
    p_grpo.add_argument("--splits", nargs="*", default=None, help="Optional split filter (e.g. train dev).")
    p_grpo.add_argument("--strata", nargs="*", default=None, help="Optional stratum filter.")
    p_grpo.add_argument(
        "--include-ground-truth",
        action="store_true",
        help="Embed ground_truth JSON dict in each prompt row.",
    )
    p_grpo.add_argument(
        "--oversample-hard",
        action="store_true",
        help="Apply DEFAULT_HARD_STRATUM_WEIGHTS (2x on key hard strata).",
    )
    p_grpo.add_argument(
        "--hard-stratum-weights",
        type=str,
        default=None,
        help="JSON dict of {stratum: integer_multiplier} overrides (e.g. '{\"clean_reject\": 3}').",
    )
    p_grpo.add_argument("--shuffle", action="store_true", help="Deterministically shuffle output prompts.")
    p_grpo.add_argument("--seed", type=int, default=42, help="PRNG seed used when --shuffle is set.")
    p_grpo.add_argument(
        "--eval-files",
        type=Path,
        nargs="*",
        default=None,
        help="Eval splits to audit for contamination before writing output.",
    )
    p_grpo.add_argument("--jaccard-threshold", type=float, default=0.35)

    p_clean = sub.add_parser(
        "clean-checklist-sft",
        help="Filter existing SFT files, synthesize <think> checklists, and integrate oracle EvalCase records.",
    )
    p_clean.add_argument(
        "--sft-inputs",
        type=Path,
        nargs="*",
        default=[],
        help="Existing SFT JSONL file(s) to filter and re-render.",
    )
    p_clean.add_argument(
        "--case-files",
        type=Path,
        nargs="+",
        required=True,
        help="EvalCase JSONL file(s) resolving case_ids (e.g. train_v1, train_v2, train_v3).",
    )
    p_clean.add_argument(
        "--oracle-case-files",
        type=Path,
        nargs="*",
        default=[],
        help="EvalCase JSONL file(s) to integrate directly using oracle ground truth (e.g. train_v3_cases.jsonl).",
    )
    p_clean.add_argument("--out", type=Path, required=True, help="Output clean SFT JSONL.")
    p_clean.add_argument("--prompt-mode", choices=PROMPT_MODES, default="compact_checklist")
    p_clean.add_argument(
        "--no-require-think",
        action="store_true",
        help="Omit synthesized <think>...</think> checklist block.",
    )
    p_clean.add_argument(
        "--no-deceptive-name-mismatch",
        action="store_true",
        help="Do not automatically supplement deceptive_name_mismatch cases from --case-files.",
    )
    p_clean.add_argument("--shuffle", action="store_true", help="Deterministically shuffle output SFT rows.")
    p_clean.add_argument("--seed", type=int, default=20261229, help="PRNG seed used when --shuffle is set.")
    p_clean.add_argument(
        "--eval-files",
        type=Path,
        nargs="*",
        default=list(DEFAULT_EVAL_FILES),
        help="Eval splits to audit for contamination before writing output.",
    )
    p_clean.add_argument("--jaccard-threshold", type=float, default=0.35)
    p_clean.add_argument(
        "--allow-gt-mismatch",
        action="store_true",
        help="Allow teacher SFT rows that disagree with ground-truth fields/actions/risk/decision.",
    )
    p_clean.add_argument("--max-sft-rows", type=int, default=None, help="Optional cap on scrubbed teacher SFT rows.")
    p_clean.add_argument(
        "--twin-case-files",
        type=Path,
        nargs="*",
        default=[],
        help="Optional CCTPO twin EvalCase JSONL(s) to include as contrast SFT pairs.",
    )
    p_clean.add_argument("--max-twin-rows", type=int, default=None, help="Optional cap on twin SFT rows.")

    p_cctpo = sub.add_parser(
        "cctpo-prompts",
        help="Generate CCTPO counterfactual twins + mix with clean train_v2_v3 prompts.",
    )
    p_cctpo.add_argument(
        "--base-cases",
        type=Path,
        nargs="+",
        default=[Path("data/train_v3/train_v2_v3_cases.jsonl")],
        help="Clean base EvalCase JSONL(s) (default: data/train_v3/train_v2_v3_cases.jsonl).",
    )
    p_cctpo.add_argument(
        "--twins-out",
        type=Path,
        default=Path("data/train_v3/cctpo_twins_cases.jsonl"),
        help="Output EvalCase JSONL for generated counterfactual twin cases.",
    )
    p_cctpo.add_argument(
        "--combined-cases-out",
        type=Path,
        default=Path("data/train_v3/train_v2_v3_cctpo_cases.jsonl"),
        help="Combined EvalCase JSONL (base cases + twins) for --eval-cases lookup in GRPO.",
    )
    p_cctpo.add_argument(
        "--out-checklist",
        type=Path,
        default=Path("data/train_v3/grpo_prompts_v3_cctpo_compact_checklist.jsonl"),
        help="Output JSONL for compact_checklist (--require-think) CCTPO GRPO prompts.",
    )
    p_cctpo.add_argument(
        "--out-rubric",
        type=Path,
        default=Path("data/train_v3/grpo_prompts_v3_cctpo_compact_rubric.jsonl"),
        help="Output JSONL for compact_rubric (non-think control) CCTPO GRPO prompts.",
    )
    p_cctpo.add_argument("--pairs", type=int, default=CCTPO_DEFAULT_PAIRS, help="Number of counterfactual twin pairs.")
    p_cctpo.add_argument("--twin-ratio", type=float, default=0.35, help="Target fraction of twin rows.")
    p_cctpo.add_argument(
        "--require-think",
        action="store_true",
        help="Metadata flag noting compact_checklist is paired with require_think training.",
    )
    p_cctpo.add_argument(
        "--oversample-hard",
        action="store_true",
        help="Apply DEFAULT_HARD_STRATUM_WEIGHTS on the clean base pool before sampling.",
    )
    p_cctpo.add_argument("--include-ground-truth", action="store_true")
    p_cctpo.add_argument("--seed", type=int, default=20261230)
    p_cctpo.add_argument(
        "--eval-files",
        type=Path,
        nargs="*",
        default=list(DEFAULT_EVAL_FILES),
        help="Eval splits to audit for contamination before writing output.",
    )
    p_cctpo.add_argument(
        "--phase",
        choices=("legacy", "phase1", "phase2", "both-phases"),
        default="legacy",
        help="Curriculum mode: 'legacy' (mixed 35% twins) or 8-prompt pair-aligned 'phase1'/'phase2'/'both-phases'.",
    )
    p_cctpo.add_argument(
        "--out-phase1",
        type=Path,
        default=Path("data/train_v3/grpo_prompts_v32_phase1_checklist.jsonl"),
        help="Output JSONL for Phase 1 pair-aligned 8-prompt block checklist prompts.",
    )
    p_cctpo.add_argument(
        "--out-phase2",
        type=Path,
        default=Path("data/train_v3/grpo_prompts_v32_phase2_checklist.jsonl"),
        help="Output JSONL for Phase 2 pair-aligned 8-prompt block checklist prompts.",
    )
    p_cctpo.add_argument("--jaccard-threshold", type=float, default=0.35)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.command == "dapt":
        recs = prepare_dapt_records(args.corpus, format_mode=args.format_mode)
        _write_jsonl(args.out, recs)
        print(json.dumps({"command": "dapt", "format": args.format_mode, "count": len(recs), "out": str(args.out)}))
        return 0

    if args.command == "sft-distill":
        recs, stats = prepare_sft_distill_records(
            args.predictions,
            eval_cases_path=args.eval_cases,
            prompt_mode=args.prompt_mode,
            require_schema_valid=not args.allow_invalid,
            require_decision_match=args.require_decision_match,
            min_score=args.min_score,
            arbitrate=not args.no_arbitrate,
            include_think=args.include_think,
        )
        _write_jsonl(args.out, recs)
        print(json.dumps({"command": "sft-distill", "out": str(args.out), **stats}))
        return 0

    if args.command == "dpo-pairs":
        pairs, stats = prepare_dpo_pairs(
            args.predictions,
            eval_cases_path=args.eval_cases,
            prompt_mode=args.prompt_mode,
            min_margin=args.min_margin,
            use_gt_fallback=not args.no_gt_fallback,
            gt_fallback_threshold=args.gt_fallback_threshold,
            include_think=args.include_think,
            format_style=args.format_style,
        )
        _write_jsonl(args.out, pairs)
        print(json.dumps({"command": "dpo-pairs", "out": str(args.out), **stats}))
        return 0

    if args.command == "grpo-prompts":
        hard_weights: dict[str, int] | None = None
        if args.oversample_hard:
            hard_weights = dict(DEFAULT_HARD_STRATUM_WEIGHTS)
        if args.hard_stratum_weights:
            parsed_hw = json.loads(args.hard_stratum_weights)
            if not isinstance(parsed_hw, dict):
                raise ValueError("--hard-stratum-weights must be a JSON object mapping stratum -> int.")
            hard_weights = {**(hard_weights or {}), **{str(k): int(v) for k, v in parsed_hw.items()}}
        if args.eval_files is not None:
            eval_targets = list(args.eval_files)
        else:
            input_resolved = {p.resolve() for p in args.eval_cases}
            eval_targets = [p for p in DEFAULT_EVAL_FILES if p.resolve() not in input_resolved]
        try:
            recs, stats = prepare_grpo_prompts(
                args.eval_cases,
                prompt_mode=args.prompt_mode,
                splits=set(args.splits) if args.splits else None,
                strata=set(args.strata) if args.strata else None,
                include_ground_truth=args.include_ground_truth,
                hard_stratum_weights=hard_weights,
                eval_files=eval_targets,
                jaccard_threshold=args.jaccard_threshold,
                shuffle=args.shuffle,
                seed=args.seed,
            )
        except (ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _write_jsonl(args.out, recs)
        print(json.dumps({"command": "grpo-prompts", "out": str(args.out), **stats}))
        return 0

    if args.command == "clean-checklist-sft":
        try:
            recs, stats = prepare_clean_checklist_sft(
                args.sft_inputs,
                case_paths=args.case_files,
                oracle_case_paths=args.oracle_case_files,
                twin_case_paths=args.twin_case_files,
                max_sft_rows=args.max_sft_rows,
                max_twin_rows=args.max_twin_rows,
                require_gt_match=not args.allow_gt_mismatch,
                prompt_mode=args.prompt_mode,
                require_think=not args.no_require_think,
                include_deceptive_name_mismatch=not args.no_deceptive_name_mismatch,
                eval_files=args.eval_files,
                jaccard_threshold=args.jaccard_threshold,
                shuffle=args.shuffle,
                seed=args.seed,
            )
        except (ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 1
        _write_jsonl(args.out, recs)
        print(json.dumps({"command": "clean-checklist-sft", "out": str(args.out), **stats}))
        return 0

    if args.command == "cctpo-prompts":
        hard_weights = dict(DEFAULT_HARD_STRATUM_WEIGHTS) if (args.oversample_hard or args.phase != "legacy") else None
        pairs = generate_cctpo_twin_pairs(num_pairs=args.pairs, seed=args.seed)
        twin_audit = validate_and_audit_twins(
            pairs,
            out_path=args.twins_out,
            eval_files=tuple(args.eval_files),
            jaccard_threshold=args.jaccard_threshold,
        )
        # Emit combined EvalCase JSONL (base cases + twins) so GRPO --eval-cases resolves every case_id
        if args.combined_cases_out is not None:
            combined_map: dict[str, dict[str, Any]] = {}
            for bp in args.base_cases:
                for cid, c_obj in load_eval_case_map(bp).items():
                    combined_map[cid] = c_obj.model_dump(mode="json")
            for b_case, c_case in pairs:
                combined_map[b_case.case_id] = b_case.model_dump(mode="json")
                combined_map[c_case.case_id] = c_case.model_dump(mode="json")
            _write_jsonl(args.combined_cases_out, list(combined_map.values()))

        try:
            if args.phase == "legacy":
                chk_recs, chk_stats, _ = prepare_cctpo_prompts(
                    args.base_cases,
                    twin_pairs=pairs,
                    prompt_mode="compact_checklist",
                    twin_ratio=args.twin_ratio,
                    include_ground_truth=args.include_ground_truth,
                    hard_stratum_weights=hard_weights,
                    eval_files=args.eval_files,
                    jaccard_threshold=args.jaccard_threshold,
                    seed=args.seed,
                )
                rub_recs, rub_stats, _ = prepare_cctpo_prompts(
                    args.base_cases,
                    twin_pairs=pairs,
                    prompt_mode="compact_rubric",
                    twin_ratio=args.twin_ratio,
                    include_ground_truth=args.include_ground_truth,
                    hard_stratum_weights=hard_weights,
                    eval_files=args.eval_files,
                    jaccard_threshold=args.jaccard_threshold,
                    seed=args.seed,
                )
                _write_jsonl(args.out_checklist, chk_recs)
                _write_jsonl(args.out_rubric, rub_recs)
                print(
                    json.dumps(
                        {
                            "command": "cctpo-prompts",
                            "phase": "legacy",
                            "twins_out": str(args.twins_out),
                            "combined_cases_out": str(args.combined_cases_out) if args.combined_cases_out else None,
                            "out_checklist": str(args.out_checklist),
                            "out_rubric": str(args.out_rubric),
                            "require_think_flag": bool(args.require_think),
                            "twin_audit": twin_audit,
                            "checklist": chk_stats,
                            "rubric": rub_stats,
                        },
                        indent=2,
                    )
                )
                return 0

            out_summary: dict[str, Any] = {
                "command": "cctpo-prompts",
                "phase": args.phase,
                "twins_out": str(args.twins_out),
                "combined_cases_out": str(args.combined_cases_out) if args.combined_cases_out else None,
                "twin_audit": twin_audit,
            }
            if args.phase in ("phase1", "both-phases"):
                p1_recs, p1_stats, _ = prepare_cctpo_phase_prompts(
                    args.base_cases,
                    twin_pairs=pairs,
                    phase="phase1",
                    prompt_mode="compact_checklist",
                    include_ground_truth=args.include_ground_truth,
                    hard_stratum_weights=hard_weights,
                    eval_files=args.eval_files,
                    jaccard_threshold=args.jaccard_threshold,
                    seed=args.seed,
                )
                _write_jsonl(args.out_phase1, p1_recs)
                out_summary["out_phase1"] = str(args.out_phase1)
                out_summary["phase1"] = p1_stats
            if args.phase in ("phase2", "both-phases"):
                p2_recs, p2_stats, _ = prepare_cctpo_phase_prompts(
                    args.base_cases,
                    twin_pairs=pairs,
                    phase="phase2",
                    prompt_mode="compact_checklist",
                    include_ground_truth=args.include_ground_truth,
                    hard_stratum_weights=hard_weights,
                    eval_files=args.eval_files,
                    jaccard_threshold=args.jaccard_threshold,
                    seed=args.seed + 1,
                )
                _write_jsonl(args.out_phase2, p2_recs)
                out_summary["out_phase2"] = str(args.out_phase2)
                out_summary["phase2"] = p2_stats
            print(json.dumps(out_summary, indent=2))
            return 0
        except (ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 1

    print(f"Unknown command: {args.command}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
