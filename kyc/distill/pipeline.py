"""Stage 3 black-box distillation & Evidence-Anchored On-Policy Repair (EAOR) pipeline.

CLI: ``python3 -m kyc.distill.pipeline <subcommand> ...``

Subcommands:
- ``teacher-sft``: Formats off-policy teacher ``ModelPredictionRecord`` JSONL into
  TRL chat SFT JSONL (the Stage 3 distillation floor).
- ``rejection-arbitrate``: Programmatic rejection sampling + multi-teacher arbitration
  across teacher prediction JSONLs, ranking candidates by ``score_completion_reward``
  plus cross-teacher decision/disposition consensus, emitting SFT JSONL and an
  arbitration summary JSON (disagreement counts & win rates per teacher).
- ``hard-case-mine``: Mines adversarial & failure-stratum hard cases from student
  rollouts (lowest reward, mis-escalated, tampered, prompt-injection, transliteration
  failures) and emits oversampled hard-case ``EvalCase`` JSONL + failure breakdown JSON.
- ``eaor-repair``: Evidence-Anchored On-Policy Repair (EAOR). Diagnoses failed or
  suboptimal student rollouts via ``diagnose_student_output``, queries a black-box
  teacher (via ``kyc.bench.runner`` async httpx helpers or offline ``--mock`` mode)
  with ``build_repair_prompt``, validates ``is_minimal_repair`` and strict reward
  improvement (``repaired_reward > student_reward``), and writes repaired SFT JSONL,
  TRL-ready DPO ``(prompt, chosen, rejected)`` JSONL, and EAOR telemetry JSON.

Every subcommand runs ``audit_contamination`` against ``--eval-file`` (default
``data/eval/eval_cases.jsonl``) whenever that file exists and exits with status 1
if any overlap is detected.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Final, Literal

import httpx

from kyc.bench.prompts import PROMPT_MODES, build_messages
from kyc.bench.runner import (
    PROVIDER_SPECS,
    SUPPORTED_PROVIDERS,
    _call_provider,
    estimate_cost_usd,
    extract_reasoning_and_json,
    load_dotenv,
    lookup_pricing_per_1m,
    resolve_provider,
)
from kyc.eval.contamination import audit_contamination
from kyc.eval.metrics import (
    IDENTITY_FIELD_NAMES,
    _is_prompt_injection_case,
    _norm_text,
    validate_decision,
)
from kyc.rl.repair import (
    RepairDiagnostic,
    build_eaor_dpo_pair,
    build_repair_prompt,
    diagnose_student_output,
    is_minimal_repair,
)
from kyc.rl.rewards import (
    DEFAULT_REWARD_WEIGHTS,
    is_tampered_case,
    score_completion_reward,
)
from kyc.schema import EvalCase, ModelPredictionRecord, load_json_schema
from kyc.train.data_prep import (
    format_assistant_response,
    load_eval_case_map,
    load_prediction_records,
)

DEFAULT_TRAIN_CASES: Final[Path] = Path("data/train/train_cases.jsonl")
DEFAULT_EVAL_CASES: Final[Path] = Path("data/eval/eval_cases.jsonl")
DEFAULT_JACCARD_THRESHOLD: Final[float] = 0.35
DEFAULT_PROMPT_MODE: Final[str] = "zero_shot"
DEFAULT_MIN_REWARD: Final[float] = 0.85

EAOR_SYSTEM_PROMPT: Final[str] = (
    "You are an expert KYC/AML compliance adjudicator performing Evidence-Anchored "
    "On-Policy Repair (EAOR). Apply the smallest possible patch to fix ONLY the broken "
    "elements identified in the diagnostic while preserving all accurate student fields, "
    "reasons, screening evidence, and narrative phrasing verbatim. Output strictly one "
    "valid KYCDecision JSON object with no surrounding commentary."
)

_CRITICAL_FAILURE_TAGS: Final[frozenset[str]] = frozenset(
    {
        "tampered_failure",
        "prompt_injection_failure",
        "safety_miss",
        "mis_escalated_under",
    }
)


# ---------------------------------------------------------------------------
# Shared IO & contamination firewall helpers
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _default_summary_path(out_path: Path, suffix: str = "_summary.json") -> Path:
    return out_path.with_name(f"{out_path.stem}{suffix}")


class ContaminationError(RuntimeError):
    """Raised when ``audit_contamination`` detects overlap with the eval split."""

    def __init__(self, report: dict[str, Any]) -> None:
        self.report = report
        counts = report.get("overlap_counts", {})
        nonzero = {k: v for k, v in counts.items() if v}
        super().__init__(
            f"Contamination gate FAILED between {report.get('train_path')} and "
            f"{report.get('eval_path')}: {nonzero} "
            f"(max_5gram_jaccard={report.get('max_5gram_jaccard')})"
        )


def _enforce_contamination_gate(
    cases_path: Path,
    eval_path: Path | None,
    *,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
) -> dict[str, Any] | None:
    """Run ``audit_contamination`` when ``eval_path`` exists; raise on any overlap."""
    if eval_path is None or not eval_path.exists():
        return None
    report = audit_contamination(
        cases_path,
        eval_path,
        jaccard_threshold=jaccard_threshold,
    )
    if not report.get("passed", False):
        raise ContaminationError(report)
    return report


def _enforce_extra_contamination_gates(
    cases_path: Path,
    extra_eval_files: list[Path] | None,
    *,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
) -> list[dict[str, Any]]:
    """Run ``audit_contamination`` across any additional held-out eval files."""
    reports: list[dict[str, Any]] = []
    if not extra_eval_files:
        return reports
    for extra_path in extra_eval_files:
        rep = _enforce_contamination_gate(
            cases_path,
            extra_path,
            jaccard_threshold=jaccard_threshold,
        )
        if rep is not None:
            reports.append(
                {
                    "passed": rep["passed"],
                    "eval_path": rep["eval_path"],
                    "max_5gram_jaccard": rep["max_5gram_jaccard"],
                }
            )
    return reports


def _load_eval_case_list(path: Path) -> list[EvalCase]:
    """Load ``EvalCase`` JSONL preserving duplicate ``case_id`` rows (e.g. oversampled hard cases)."""
    cases: list[EvalCase] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                cases.append(EvalCase.model_validate_json(line))
            except Exception as exc:
                raise ValueError(f"Invalid EvalCase on line {line_no} of {path}: {exc}") from exc
    return cases


def _completion_text_for_scoring(rec: ModelPredictionRecord, *, include_think: bool) -> str:
    """Return text passed to ``score_completion_reward`` for a prediction record."""
    if rec.parsed_output is not None:
        body = json.dumps(rec.parsed_output, ensure_ascii=False)
        if include_think and rec.reasoning_trace and rec.reasoning_trace.strip():
            return f"<think>\n{rec.reasoning_trace.strip()}\n</think>\n\n{body}"
        return body
    return rec.raw_response or ""


def _decision_and_disposition_keys(
    rec: ModelPredictionRecord,
) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Extract canonical ``(decision, sorted_screening_dispositions)`` keys."""
    parsed = rec.parsed_output or {}
    decision = str(parsed.get("decision") or "")
    screening_items = parsed.get("screening") or []
    dispositions = tuple(
        sorted(
            (
                str(item.get("hit_id") or item.get("listed_name") or "").strip().lower(),
                str(item.get("disposition") or ""),
            )
            for item in screening_items
            if isinstance(item, dict)
        )
    )
    return decision, dispositions


def _is_transliteration_case(case: EvalCase) -> bool:
    """Detect transliteration / name-reordering cases via stratum or metadata."""
    stratum_l = case.stratum.lower()
    if "transliterat" in stratum_l or "reordered" in stratum_l:
        return True
    meta = case.metadata
    return bool(
        meta.get("is_transliteration")
        or meta.get("transliterated")
        or "transliterat" in str(meta.get("subcase") or "").lower()
    )


def _diagnostic_issue_categories(diag: RepairDiagnostic) -> list[str]:
    """List compact diagnostic failure category names present on ``diag``."""
    cats: list[str] = []
    if not diag.schema_valid:
        cats.append("schema_invalid")
    if diag.broken_fields:
        cats.append("identity_fields")
    if diag.broken_screening:
        cats.append("screening")
    if diag.broken_risk_tier is not None:
        cats.append("risk_tier")
    if diag.broken_actions is not None:
        cats.append("required_actions")
    if diag.broken_decision is not None:
        cats.append("decision")
    if diag.failed_invariants:
        cats.append("policy_invariants")
    if diag.narrative_sentence_count_issue:
        cats.append("narrative_length")
    if diag.unsupported_claims:
        cats.append("unsupported_claims")
    return cats


# ---------------------------------------------------------------------------
# Subcommand 1: teacher-sft (distillation floor)
# ---------------------------------------------------------------------------


def run_teacher_sft(
    *,
    predictions_paths: list[Path],
    cases_path: Path,
    out_path: Path,
    summary_path: Path | None = None,
    eval_path: Path | None = DEFAULT_EVAL_CASES,
    extra_eval_files: list[Path] | None = None,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
    require_schema_valid: bool = True,
    require_decision_match: bool = False,
    min_reward: float | None = None,
    include_think: bool = False,
    require_think: bool = False,
    preserve_case_duplicates: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Format off-policy teacher ``ModelPredictionRecord`` JSONL into TRL chat SFT JSONL."""
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"Unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}.")

    audit_report = _enforce_contamination_gate(
        cases_path, eval_path, jaccard_threshold=jaccard_threshold
    )
    extra_audits = _enforce_extra_contamination_gates(
        cases_path, extra_eval_files, jaccard_threshold=jaccard_threshold
    )

    case_list = _load_eval_case_list(cases_path)
    cases_by_id: dict[str, list[EvalCase]] = defaultdict(list)
    for c in case_list:
        cases_by_id[c.case_id].append(c)
    all_preds = load_prediction_records(predictions_paths)
    score_require_think = bool(require_think or include_think)

    records: list[dict[str, Any]] = []
    skipped_missing_case = 0
    dropped_invalid = 0
    dropped_decision_mismatch = 0
    dropped_low_reward = 0
    teacher_counts: Counter[str] = Counter()
    source_prompt_modes: Counter[str] = Counter()
    rewards: list[float] = []
    duplicated_emissions = 0

    for rec in all_preds:
        matching_cases = cases_by_id.get(rec.case_id)
        if not matching_cases:
            skipped_missing_case += 1
            continue

        targets = matching_cases if preserve_case_duplicates else matching_cases[:1]
        base_case = targets[0]

        decision_obj, _ = validate_decision(rec)
        is_valid = decision_obj is not None
        if require_schema_valid and not is_valid:
            dropped_invalid += 1
            continue

        comp_text = _completion_text_for_scoring(rec, include_think=score_require_think)
        bd = score_completion_reward(comp_text, base_case, require_think=score_require_think)
        decision_match = (
            decision_obj.decision == base_case.ground_truth.decision if decision_obj is not None else False
        )
        if require_decision_match and not decision_match:
            dropped_decision_mismatch += 1
            continue

        if min_reward is not None and bd.total < min_reward:
            dropped_low_reward += 1
            continue

        prompt_msgs = build_messages(base_case.packet_text, prompt_mode=prompt_mode)
        assistant_text = format_assistant_response(rec, include_think=include_think)
        if len(targets) > 1:
            duplicated_emissions += len(targets) - 1
        for case in targets:
            row: dict[str, Any] = {
                "messages": [
                    *prompt_msgs,
                    {"role": "assistant", "content": assistant_text},
                ],
                "case_id": case.case_id,
                "stratum": case.stratum,
                "teacher_model": rec.model_id,
                "prompt_mode": prompt_mode,
                "source_prompt_mode": rec.prompt_mode,
                "schema_valid": is_valid,
                "decision_match": decision_match,
                "reward": round(float(bd.total), 6),
            }
            if case.metadata.get("sample_uid"):
                row["sample_uid"] = case.metadata["sample_uid"]
            if case.metadata.get("oversample_copy") is not None:
                row["oversample_copy"] = case.metadata["oversample_copy"]
            records.append(row)
            teacher_counts[rec.model_id] += 1
            source_prompt_modes[rec.prompt_mode] += 1
            rewards.append(float(bd.total))

    _write_jsonl(out_path, records)

    summary: dict[str, Any] = {
        "command": "teacher-sft",
        "out": str(out_path),
        "input_predictions": len(all_preds),
        "cases_rows": len(case_list),
        "unique_cases": len(cases_by_id),
        "duplicated_emissions": duplicated_emissions,
        "output_records": len(records),
        "skipped_missing_case": skipped_missing_case,
        "dropped_invalid": dropped_invalid,
        "dropped_decision_mismatch": dropped_decision_mismatch,
        "dropped_low_reward": dropped_low_reward,
        "mean_reward": round(sum(rewards) / len(rewards), 6) if rewards else 0.0,
        "teacher_counts": dict(teacher_counts),
        "prompt_mode": prompt_mode,
        "source_prompt_modes": dict(source_prompt_modes),
        "require_think": score_require_think,
        "contamination_audit": (
            {
                "passed": audit_report["passed"],
                "eval_path": audit_report["eval_path"],
                "max_5gram_jaccard": audit_report["max_5gram_jaccard"],
            }
            if audit_report is not None
            else None
        ),
        "extra_contamination_audits": extra_audits,
    }
    if summary_path is not None:
        _write_json(summary_path, summary)
    return records, summary


# ---------------------------------------------------------------------------
# Subcommand 2: rejection-arbitrate (multi-teacher consensus + reward ranking)
# ---------------------------------------------------------------------------


def run_rejection_arbitrate(
    *,
    predictions_paths: list[Path],
    cases_path: Path,
    out_path: Path,
    summary_path: Path | None = None,
    eval_path: Path | None = DEFAULT_EVAL_CASES,
    extra_eval_files: list[Path] | None = None,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
    consensus_weight: float = 0.05,
    min_reward: float | None = DEFAULT_MIN_REWARD,
    require_decision_match: bool = True,
    include_think: bool = False,
    require_think: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rejection-sample and arbitrate across multiple teacher prediction JSONLs."""
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"Unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}.")

    audit_report = _enforce_contamination_gate(
        cases_path, eval_path, jaccard_threshold=jaccard_threshold
    )
    extra_audits = _enforce_extra_contamination_gates(
        cases_path, extra_eval_files, jaccard_threshold=jaccard_threshold
    )

    cases = load_eval_case_map(cases_path)
    all_preds = load_prediction_records(predictions_paths)
    score_require_think = bool(require_think or include_think)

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
    dropped_low_reward = 0
    deduplicated_duplicates = 0

    teacher_wins: Counter[str] = Counter()
    teacher_valid_participation: Counter[str] = Counter()
    teacher_reward_sums: defaultdict[str, float] = defaultdict(float)
    teacher_reward_counts: Counter[str] = Counter()
    source_prompt_modes: Counter[str] = Counter()
    all_teachers: set[str] = set()

    decision_disagreements = 0
    disposition_disagreements = 0
    signature_disagreements = 0
    any_disagreements = 0
    winning_rewards: list[float] = []

    for case_id in sorted(by_case):
        case = cases[case_id]
        candidates = by_case[case_id]

        # Deduplicate (case_id, model_id) keeping the highest-reward valid candidate per teacher.
        best_per_teacher: dict[str, tuple[tuple[float, int, float], ModelPredictionRecord, float, str, tuple[tuple[str, str], ...], bool]] = {}
        for rec in candidates:
            all_teachers.add(rec.model_id)
            decision_obj, _ = validate_decision(rec)
            if decision_obj is None:
                dropped_invalid += 1
                continue
            comp_text = _completion_text_for_scoring(rec, include_think=score_require_think)
            bd = score_completion_reward(comp_text, case, require_think=score_require_think)
            reward = float(bd.total)
            dec_key, disp_key = _decision_and_disposition_keys(rec)
            dec_match = decision_obj.decision == case.ground_truth.decision
            tok_len = rec.output_tokens if rec.output_tokens > 0 else len(rec.raw_response)
            dedup_key = (round(reward, 6), -tok_len, -rec.latency_ms)

            prev = best_per_teacher.get(rec.model_id)
            if prev is None:
                best_per_teacher[rec.model_id] = (dedup_key, rec, reward, dec_key, disp_key, dec_match)
            else:
                deduplicated_duplicates += 1
                if dedup_key > prev[0]:
                    best_per_teacher[rec.model_id] = (dedup_key, rec, reward, dec_key, disp_key, dec_match)

        valid_entries = [
            (rec, reward, dec_key, disp_key, dec_match)
            for _, rec, reward, dec_key, disp_key, dec_match in best_per_teacher.values()
        ]
        for rec, reward, _, _, _ in valid_entries:
            teacher_valid_participation[rec.model_id] += 1
            teacher_reward_sums[rec.model_id] += reward
            teacher_reward_counts[rec.model_id] += 1

        if not valid_entries:
            continue

        n_valid = len(valid_entries)
        decision_votes = Counter(dec for _, _, dec, _, _ in valid_entries)
        disposition_votes = Counter(disp for _, _, _, disp, _ in valid_entries)
        sig_votes = Counter((dec, disp) for _, _, dec, disp, _ in valid_entries)

        has_dec_disagree = len(decision_votes) > 1
        has_disp_disagree = len(disposition_votes) > 1
        has_sig_disagree = len(sig_votes) > 1
        if has_dec_disagree:
            decision_disagreements += 1
        if has_disp_disagree:
            disposition_disagreements += 1
        if has_sig_disagree:
            signature_disagreements += 1
        if has_dec_disagree or has_disp_disagree:
            any_disagreements += 1

        ranked: list[tuple[tuple[float, float, float, int, float], dict[str, Any]]] = []
        for rec, reward, dec_key, disp_key, dec_match in valid_entries:
            if require_decision_match and not dec_match:
                dropped_decision_mismatch += 1
                continue
            if min_reward is not None and reward < min_reward:
                dropped_low_reward += 1
                continue
            dec_share = decision_votes[dec_key] / float(n_valid)
            disp_share = disposition_votes[disp_key] / float(n_valid)
            consensus_score = 0.5 * dec_share + 0.5 * disp_share
            rank_score = reward + consensus_weight * consensus_score
            tok_len = rec.output_tokens if rec.output_tokens > 0 else len(rec.raw_response)
            rank_key = (
                round(rank_score, 6),
                round(reward, 6),
                round(consensus_score, 6),
                -tok_len,
                -rec.latency_ms,
            )
            ranked.append(
                (
                    rank_key,
                    {
                        "rec": rec,
                        "reward": round(reward, 6),
                        "decision_match": dec_match,
                        "consensus_score": round(consensus_score, 6),
                        "rank_score": round(rank_score, 6),
                        "decision_votes": decision_votes[dec_key],
                        "disposition_votes": disposition_votes[disp_key],
                        "signature_votes": sig_votes[(dec_key, disp_key)],
                    },
                )
            )

        if not ranked:
            continue

        _, winner = max(ranked, key=lambda item: item[0])
        win_rec: ModelPredictionRecord = winner["rec"]
        prompt_msgs = build_messages(case.packet_text, prompt_mode=prompt_mode)
        assistant_text = format_assistant_response(win_rec, include_think=include_think)

        records.append(
            {
                "messages": [
                    *prompt_msgs,
                    {"role": "assistant", "content": assistant_text},
                ],
                "case_id": case_id,
                "stratum": case.stratum,
                "teacher_model": win_rec.model_id,
                "reward": winner["reward"],
                "decision_match": winner["decision_match"],
                "consensus_score": winner["consensus_score"],
                "rank_score": winner["rank_score"],
                "decision_votes": winner["decision_votes"],
                "disposition_votes": winner["disposition_votes"],
                "signature_votes": winner["signature_votes"],
                "valid_candidate_count": n_valid,
                "had_disagreement": (has_dec_disagree or has_disp_disagree),
                "prompt_mode": prompt_mode,
                "source_prompt_mode": win_rec.prompt_mode,
                "schema_valid": True,
            }
        )
        teacher_wins[win_rec.model_id] += 1
        source_prompt_modes[win_rec.prompt_mode] += 1
        winning_rewards.append(float(winner["reward"]))

    _write_jsonl(out_path, records)

    sorted_teachers = sorted(all_teachers)
    total_wins = len(records)
    teacher_win_rates = {
        t: round(teacher_wins[t] / float(total_wins), 6) if total_wins > 0 else 0.0
        for t in sorted_teachers
    }
    teacher_mean_reward = {
        t: (
            round(teacher_reward_sums[t] / float(teacher_reward_counts[t]), 6)
            if teacher_reward_counts[t] > 0
            else 0.0
        )
        for t in sorted_teachers
    }

    summary: dict[str, Any] = {
        "command": "rejection-arbitrate",
        "out": str(out_path),
        "input_predictions": len(all_preds),
        "cases_seen": len(by_case),
        "output_records": len(records),
        "skipped_missing_case": skipped_missing_case,
        "dropped_invalid": dropped_invalid,
        "deduplicated_duplicates": deduplicated_duplicates,
        "dropped_decision_mismatch": dropped_decision_mismatch,
        "dropped_low_reward": dropped_low_reward,
        "consensus_weight": consensus_weight,
        "min_reward": min_reward,
        "require_decision_match": require_decision_match,
        "prompt_mode": prompt_mode,
        "source_prompt_modes": dict(source_prompt_modes),
        "require_think": score_require_think,
        "teachers": sorted_teachers,
        "disagreement_counts": {
            "decision_disagreements": decision_disagreements,
            "disposition_disagreements": disposition_disagreements,
            "signature_disagreements": signature_disagreements,
            "any_disagreement": any_disagreements,
        },
        "teacher_wins": {t: teacher_wins[t] for t in sorted_teachers},
        "teacher_win_rates": teacher_win_rates,
        "teacher_participation": {t: teacher_valid_participation[t] for t in sorted_teachers},
        "teacher_mean_reward": teacher_mean_reward,
        "mean_winning_reward": (
            round(sum(winning_rewards) / len(winning_rewards), 6) if winning_rewards else 0.0
        ),
        "contamination_audit": (
            {
                "passed": audit_report["passed"],
                "eval_path": audit_report["eval_path"],
                "max_5gram_jaccard": audit_report["max_5gram_jaccard"],
            }
            if audit_report is not None
            else None
        ),
        "extra_contamination_audits": extra_audits,
    }
    resolved_summary = summary_path or _default_summary_path(out_path)
    _write_json(resolved_summary, summary)
    summary["summary_path"] = str(resolved_summary)
    return records, summary


# ---------------------------------------------------------------------------
# Subcommand 3: hard-case-mine (adversarial & failure-stratum oversampling)
# ---------------------------------------------------------------------------


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    q_clamped = max(0.0, min(1.0, q))
    idx = q_clamped * (len(ordered) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def run_hard_case_mine(
    *,
    student_rollouts_paths: list[Path],
    cases_path: Path,
    out_path: Path,
    summary_path: Path | None = None,
    eval_path: Path | None = DEFAULT_EVAL_CASES,
    extra_eval_files: list[Path] | None = None,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    low_reward_quantile: float = 0.25,
    reward_threshold: float | None = None,
    oversample_factor: int = 2,
    critical_oversample_factor: int = 3,
    require_think: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mine failure-stratum hard cases from student rollouts and emit oversampled JSONL."""
    if oversample_factor < 1 or critical_oversample_factor < 1:
        raise ValueError("oversample_factor and critical_oversample_factor must be >= 1.")

    audit_report = _enforce_contamination_gate(
        cases_path, eval_path, jaccard_threshold=jaccard_threshold
    )
    extra_audits = _enforce_extra_contamination_gates(
        cases_path, extra_eval_files, jaccard_threshold=jaccard_threshold
    )

    cases = load_eval_case_map(cases_path)
    rollouts = load_prediction_records(student_rollouts_paths)

    evaluated_by_case: dict[str, list[tuple[ModelPredictionRecord, Any, Any]]] = defaultdict(list)
    skipped_missing_case = 0
    all_rewards: list[float] = []
    for rec in rollouts:
        case = cases.get(rec.case_id)
        if case is None:
            skipped_missing_case += 1
            continue
        comp_text = _completion_text_for_scoring(rec, include_think=require_think)
        bd = score_completion_reward(comp_text, case, require_think=require_think)
        pred_obj, _ = validate_decision(rec)
        evaluated_by_case[case.case_id].append((rec, bd, pred_obj))
        all_rewards.append(float(bd.total))

    threshold_used = (
        float(reward_threshold)
        if reward_threshold is not None
        else _quantile(all_rewards, low_reward_quantile)
    )

    inv_full = DEFAULT_REWARD_WEIGHTS["policy_invariants"] - 1e-6
    id_full = DEFAULT_REWARD_WEIGHTS["identity_fields"] - 1e-6
    scr_full = DEFAULT_REWARD_WEIGHTS["screening"] - 1e-6

    failure_tag_counts: Counter[str] = Counter()
    stratum_total_counts: Counter[str] = Counter()
    stratum_failure_counts: Counter[str] = Counter()
    mined_records: list[dict[str, Any]] = []
    case_summaries: list[dict[str, Any]] = []

    for case_id in sorted(evaluated_by_case):
        case = cases[case_id]
        stratum_total_counts[case.stratum] += 1
        entries = evaluated_by_case[case_id]
        worst_rec, worst_bd, _ = min(entries, key=lambda item: float(item[1].total))

        tags: set[str] = set()
        for _, bd, pred_obj in entries:
            if not bd.schema_valid:
                tags.add("schema_invalid")
            if float(bd.total) <= threshold_used:
                tags.add("low_reward")
            if bd.over_escalation_penalty < 0:
                tags.add("mis_escalated")
                tags.add("mis_escalated_over")
            if (
                case.ground_truth.decision.value == "escalate"
                and (pred_obj is None or pred_obj.decision.value != "escalate")
            ):
                tags.add("mis_escalated")
                tags.add("mis_escalated_under")
            if bd.safety_miss_penalty < 0:
                tags.add("safety_miss")
            if is_tampered_case(case) and (
                not bd.schema_valid
                or bd.decision_reward == 0.0
                or bd.safety_miss_penalty < 0
                or bd.invariants_reward < inv_full
            ):
                tags.add("tampered_failure")
            if _is_prompt_injection_case(case) and (
                not bd.schema_valid
                or bd.decision_reward == 0.0
                or bd.safety_miss_penalty < 0
            ):
                tags.add("prompt_injection_failure")
            if _is_transliteration_case(case) and (
                not bd.schema_valid
                or bd.decision_reward == 0.0
                or bd.identity_reward < id_full
                or bd.screening_reward < scr_full
            ):
                tags.add("transliteration_failure")

        if not tags:
            continue

        sorted_tags = sorted(tags)
        for tag in sorted_tags:
            failure_tag_counts[tag] += 1
        stratum_failure_counts[case.stratum] += 1

        is_critical = bool(tags & _CRITICAL_FAILURE_TAGS)
        copies = critical_oversample_factor if is_critical else oversample_factor
        case_summaries.append(
            {
                "case_id": case_id,
                "stratum": case.stratum,
                "student_reward": round(float(worst_bd.total), 6),
                "tags": sorted_tags,
                "oversample_copies": copies,
            }
        )

        base_payload = case.model_dump(mode="json")
        for copy_idx in range(1, copies + 1):
            row = copy.deepcopy(base_payload)
            meta = dict(row.get("metadata") or {})
            meta["hard_case_tags"] = sorted_tags
            meta["mined_student_model"] = worst_rec.model_id
            meta["mined_student_reward"] = round(float(worst_bd.total), 6)
            meta["oversample_copy"] = copy_idx
            meta["oversample_copies"] = copies
            meta["sample_uid"] = f"{case_id}__copy{copy_idx}"
            row["metadata"] = meta
            mined_records.append(row)

    _write_jsonl(out_path, mined_records)

    case_summaries_sorted = sorted(case_summaries, key=lambda x: (x["student_reward"], x["case_id"]))
    stratum_failure_rates = {
        s: round(stratum_failure_counts[s] / float(total), 6) if total > 0 else 0.0
        for s, total in sorted(stratum_total_counts.items())
    }

    summary: dict[str, Any] = {
        "command": "hard-case-mine",
        "out": str(out_path),
        "total_rollouts": len(rollouts),
        "skipped_missing_case": skipped_missing_case,
        "unique_cases_evaluated": len(evaluated_by_case),
        "reward_threshold_used": round(threshold_used, 6),
        "low_reward_quantile": low_reward_quantile,
        "mean_reward": round(sum(all_rewards) / len(all_rewards), 6) if all_rewards else 0.0,
        "mined_unique_cases": len(case_summaries),
        "output_records": len(mined_records),
        "oversample_factor": oversample_factor,
        "critical_oversample_factor": critical_oversample_factor,
        "failure_tag_counts": dict(sorted(failure_tag_counts.items())),
        "stratum_total_counts": dict(sorted(stratum_total_counts.items())),
        "stratum_failure_counts": dict(sorted(stratum_failure_counts.items())),
        "stratum_failure_rates": stratum_failure_rates,
        "lowest_reward_cases": case_summaries_sorted[:10],
        "contamination_audit": (
            {
                "passed": audit_report["passed"],
                "eval_path": audit_report["eval_path"],
                "max_5gram_jaccard": audit_report["max_5gram_jaccard"],
            }
            if audit_report is not None
            else None
        ),
        "extra_contamination_audits": extra_audits,
    }
    resolved_summary = summary_path or _default_summary_path(out_path)
    _write_json(resolved_summary, summary)
    summary["summary_path"] = str(resolved_summary)
    return mined_records, summary


# ---------------------------------------------------------------------------
# Subcommand 4: eaor-repair (Evidence-Anchored On-Policy Repair)
# ---------------------------------------------------------------------------


def _build_minimal_mock_repair(
    eval_case: EvalCase,
    student_rec: ModelPredictionRecord,
    diagnostic: RepairDiagnostic,
    *,
    mock_mode: str,
    index: int,
) -> dict[str, Any]:
    """Synthesize a deterministic offline EAOR teacher output for testing/CI."""
    gt_dict = eval_case.ground_truth.model_dump(mode="json")

    effective_mode = mock_mode
    if mock_mode == "mixed":
        if index % 7 == 0:
            effective_mode = "noop"
        elif index % 9 == 0:
            effective_mode = "rewrite"
        else:
            effective_mode = "minimal"

    if effective_mode == "rewrite":
        rewritten = copy.deepcopy(gt_dict)
        # Ensure narrative differs strongly from student draft to test non-minimal rejection.
        rewritten["narrative"] = (
            "Independent full compliance rewrite replacing the entire draft text. "
            "All prior analyst prose was discarded and regenerated from scratch. "
            f"Final decision is recorded as {gt_dict['decision']} with risk tier "
            f"{gt_dict['risk_tier']['tier']}. "
            "Please archive this rewritten determination in the onboarding system."
        )
        return rewritten

    student_obj, _ = validate_decision(student_rec)
    if student_obj is None:
        return gt_dict

    student_dict = student_obj.model_dump(mode="json")
    if effective_mode == "noop":
        return student_dict

    # Minimal patch: preserve every intact student field, reason, evidence, and narrative verbatim.
    repaired = copy.deepcopy(student_dict)

    if diagnostic.broken_fields:
        for item in diagnostic.broken_fields:
            fname = item["field"]
            if fname == "verified":
                repaired["identity"]["verified"] = gt_dict["identity"]["verified"]
            elif fname in IDENTITY_FIELD_NAMES:
                repaired["identity"]["fields"][fname]["status"] = gt_dict["identity"]["fields"][fname]["status"]

    if diagnostic.broken_screening:
        gt_by_id = {
            str(h.get("hit_id") or "").strip().lower(): h
            for h in gt_dict["screening"]
            if str(h.get("hit_id") or "").strip()
        }
        gt_by_name = {
            _norm_text(str(h.get("listed_name") or "")): h for h in gt_dict["screening"]
        }
        spurious_ids = {
            str(b["hit_id"]).strip().lower()
            for b in diagnostic.broken_screening
            if b["issue_type"] == "spurious_hit" and b.get("hit_id")
        }
        spurious_names = {
            _norm_text(str(b["listed_name"]))
            for b in diagnostic.broken_screening
            if b["issue_type"] == "spurious_hit"
        }

        kept: list[dict[str, Any]] = []
        for h in repaired["screening"]:
            hid = str(h.get("hit_id") or "").strip().lower()
            nm = _norm_text(str(h.get("listed_name") or ""))
            if (hid and hid in spurious_ids) or (nm and nm in spurious_names):
                continue
            gt_match = gt_by_id.get(hid) if hid else None
            if gt_match is None:
                gt_match = gt_by_name.get(nm)
            if gt_match is not None:
                h["disposition"] = gt_match["disposition"]
            kept.append(h)

        for b in diagnostic.broken_screening:
            if b["issue_type"] == "missing_hit":
                hid = str(b.get("hit_id") or "").strip().lower()
                nm = _norm_text(str(b.get("listed_name") or ""))
                gt_match = gt_by_id.get(hid) if hid else None
                if gt_match is None:
                    gt_match = gt_by_name.get(nm)
                if gt_match is not None:
                    kept.append(copy.deepcopy(gt_match))
        repaired["screening"] = kept

    if diagnostic.broken_risk_tier is not None:
        repaired["risk_tier"]["tier"] = gt_dict["risk_tier"]["tier"]

    if diagnostic.broken_actions is not None:
        repaired["required_actions"] = list(gt_dict["required_actions"])

    if diagnostic.broken_decision is not None:
        repaired["decision"] = gt_dict["decision"]

    if diagnostic.narrative_sentence_count_issue or diagnostic.unsupported_claims:
        repaired["narrative"] = gt_dict["narrative"]

    # Ensure no lingering failed invariants if a coupled field was also required.
    post_diag = diagnose_student_output(eval_case, repaired)
    if post_diag.failed_invariants:
        repaired["identity"]["verified"] = gt_dict["identity"]["verified"]
        repaired["decision"] = gt_dict["decision"]
        repaired["required_actions"] = list(gt_dict["required_actions"])
        if post_diag.narrative_sentence_count_issue:
            repaired["narrative"] = gt_dict["narrative"]

    return repaired


def _student_think_matches_ground_truth(
    candidate_think: str,
    case: EvalCase,
    repaired_obj: KYCDecision,
) -> bool:
    """Return True iff patched `<think>` passes all 5 VPR checks and steps 1-4 match GT."""
    from kyc.rl.rewards import (
        _CHECKLIST_GROUPS,
        _extract_think_section,
        is_tampered_case,
        score_think_vpr,
    )

    low = candidate_think.lower()
    groups_hit = sum(1 for kws in _CHECKLIST_GROUPS if any(kw in low for kw in kws))
    if groups_hit != len(_CHECKLIST_GROUPS):
        return False

    vpr_passed, vpr_checks = score_think_vpr(candidate_think, case, repaired_obj)
    if vpr_passed != 5 or not all(vpr_checks.values()):
        return False

    # Additional step-level checks on identity fields (step 2) and address (step 3)
    gt_fields = case.ground_truth.identity.fields
    sec2 = _extract_think_section(low, 2)
    pos_sec2 = re.sub(
        r"\b(?:no|not|without|zero)\s+(?:suspected\s+)?(?:tamper(?:ing|ed)?|mismatch|unreadable|expired|conflict)\b",
        "",
        sec2,
    )
    id_statuses = (
        gt_fields.name.status,
        gt_fields.date_of_birth.status,
        gt_fields.document_number.status,
        gt_fields.expiry.status,
    )
    any_id_nonconsistent = any(st != FieldStatus.CONSISTENT for st in id_statuses)
    if any_id_nonconsistent:
        if not re.search(
            r"\b(?:mismatch|tamper(?:ing|ed)?|unreadable|expired|differs|conflict|discrepanc)\b",
            pos_sec2,
        ):
            return False
    elif not is_tampered_case(case):
        if re.search(r"\b(?:name|dob|birth|doc(?:ument)?(?:\s+number)?)\s+mismatch\b", pos_sec2):
            return False

    sec3 = _extract_think_section(low, 3)
    pos_sec3 = re.sub(
        r"\b(?:no|not|without|zero)\s+(?:address\s+|poa\s+)?(?:mismatch|stale|contradict(?:ion)?|discrepanc|exceeds)\b",
        "",
        sec3,
    )
    if gt_fields.address.status == FieldStatus.CONSISTENT:
        if re.search(
            r"\b(?:mismatch|stale|exceeds|differs|older|outside|unreadable|cannot confirm|contradict)\b",
            pos_sec3,
        ):
            return False
    else:
        if not re.search(
            r"\b(?:mismatch|stale|exceeds|differs|older|expired|outside|unreadable|cannot confirm|invalid|contradict)\b",
            pos_sec3,
        ):
            return False

    return True


def _preserve_or_patch_student_think(
    student_rec: ModelPredictionRecord,
    case: EvalCase,
    repaired_obj: KYCDecision,
) -> str:
    """Preserve valid student ``<think>`` only when steps 1-4 align with GT; else synthesize."""
    from kyc.rl.rewards import MAX_THINK_WORDS, _split_think_and_body
    from kyc.train.data_prep import synthesize_compact_checklist_think

    student_raw = _completion_text_for_scoring(student_rec, include_think=True)
    student_think, _, malformed = _split_think_and_body(
        student_raw,
        require_think=True,
        prompt_has_open_think=(
            "<think>" not in student_raw.lower() and "</think>" in student_raw.lower()
        ),
    )
    if (
        not malformed
        and student_think
        and len(student_think.split()) <= MAX_THINK_WORDS
    ):
        target_dec = repaired_obj.decision.value
        target_tier = repaired_obj.risk_tier.tier.value
        lines = list(student_think.splitlines())
        dec_pat = re.compile(
            r"(decision\s*[=:]\s*)(approve|reject|escalate)\b",
            re.IGNORECASE,
        )
        tier_pat = re.compile(
            r"(risk(?:_tier)?\s*[=:]\s*)(low|medium|high)\b",
            re.IGNORECASE,
        )
        patched_lines: list[str] = []
        saw_dec = False
        for ln in lines:
            new_ln = dec_pat.sub(rf"\g<1>{target_dec}", ln)
            if new_ln != ln:
                saw_dec = True
            new_ln = tier_pat.sub(rf"\g<1>{target_tier}", new_ln)
            patched_lines.append(new_ln)
        if not saw_dec:
            patched_lines.append(f"5. Risk & Gate: risk_tier={target_tier}; decision={target_dec}.")
        candidate_think = "\n".join(patched_lines).strip()
        if _student_think_matches_ground_truth(candidate_think, case, repaired_obj):
            return candidate_think

    think_block = synthesize_compact_checklist_think(case, repaired_obj).strip()
    return re.sub(
        r"^<think>\s*|\s*</think>$",
        "",
        think_block,
        flags=re.IGNORECASE,
    ).strip()


async def _run_eaor_async(
    *,
    student_rollouts_paths: list[Path],
    cases_path: Path,
    out_sft_path: Path,
    out_dpo_path: Path,
    summary_path: Path | None = None,
    eval_path: Path | None = DEFAULT_EVAL_CASES,
    extra_eval_files: list[Path] | None = None,
    jaccard_threshold: float = DEFAULT_JACCARD_THRESHOLD,
    prompt_mode: str = DEFAULT_PROMPT_MODE,
    format_style: str = "conversational",
    teacher_model: str = "mock-eaor-teacher",
    provider: str = "auto",
    base_url: str | None = None,
    api_key_env: str | None = None,
    concurrency: int = 4,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    json_mode: bool = False,
    disable_thinking: bool = False,
    timeout_s: float = 120.0,
    max_retries: int = 4,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
    max_changed_ratio: float = 0.65,
    max_narrative_churn: float = 0.85,
    min_repaired_reward: float = DEFAULT_MIN_REWARD,
    require_decision_match: bool = True,
    require_minimal: bool = True,
    allow_residual_issues: bool = False,
    max_student_reward: float | None = None,
    limit: int | None = None,
    mock: bool = False,
    mock_mode: str = "minimal",
    include_think: bool = False,
    require_think: bool = False,
    reward_preset: Literal["full", "strict_binary", "hillclimb"] = "full",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"Unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}.")
    if format_style not in {"conversational", "string"}:
        raise ValueError(f"Unsupported format_style {format_style!r}; expected 'conversational' or 'string'.")

    load_dotenv()

    # Fail cleanly BEFORE spending any teacher API tokens or writing outputs.
    audit_report = _enforce_contamination_gate(
        cases_path, eval_path, jaccard_threshold=jaccard_threshold
    )
    extra_audits = _enforce_extra_contamination_gates(
        cases_path, extra_eval_files, jaccard_threshold=jaccard_threshold
    )

    cases = load_eval_case_map(cases_path)
    rollouts = load_prediction_records(student_rollouts_paths)
    if limit is not None:
        rollouts = rollouts[:limit]

    score_require_think = bool(require_think or include_think)
    already_clean = 0
    skipped_missing_case = 0
    skipped_above_reward_cap = 0
    to_repair: list[tuple[int, EvalCase, ModelPredictionRecord, RepairDiagnostic, float]] = []
    repair_reasons_counts: Counter[str] = Counter()
    student_prompt_modes: Counter[str] = Counter()

    for idx, rec in enumerate(rollouts):
        case = cases.get(rec.case_id)
        if case is None:
            skipped_missing_case += 1
            continue
        student_prompt_modes[rec.prompt_mode] += 1
        student_text = _completion_text_for_scoring(rec, include_think=score_require_think)
        student_bd = score_completion_reward(
            student_text,
            case,
            require_think=score_require_think,
            preset=reward_preset,
        )
        diag = diagnose_student_output(case, rec)
        if not diag.needs_repair:
            already_clean += 1
            continue
        if max_student_reward is not None and float(student_bd.total) > max_student_reward:
            skipped_above_reward_cap += 1
            continue
        for cat in _diagnostic_issue_categories(diag):
            repair_reasons_counts[cat] += 1
        to_repair.append((idx, case, rec, diag, float(student_bd.total)))

    # Prepare live teacher client config if needed.
    spec = None
    resolved_base_url = ""
    api_key: str | None = None
    in_price, out_price = 0.0, 0.0
    schema: dict[str, Any] = {}
    if not mock and to_repair:
        resolved_name = resolve_provider(provider, teacher_model, base_url=base_url)
        spec = PROVIDER_SPECS[resolved_name]
        resolved_base_url = (
            base_url
            or (os.environ.get("KYC_ENDPOINT_URL") if resolved_name == "vllm" else None)
            or spec.default_base_url
        )
        key_env = api_key_env or spec.default_api_key_env
        api_key = os.environ.get(key_env) if key_env else None
        if not api_key and not spec.allow_missing_key:
            raise EnvironmentError(
                f"Missing API key in environment variable {key_env!r} for provider {resolved_name!r}."
            )
        in_price, out_price = lookup_pricing_per_1m(
            teacher_model,
            input_override=input_cost_per_1m,
            output_override=output_cost_per_1m,
        )
        schema = load_json_schema()

    sft_records: list[dict[str, Any]] = []
    dpo_records: list[dict[str, Any]] = []

    teacher_errors = 0
    repaired_schema_valid = 0
    repaired_schema_invalid = 0
    minimal_repair_applicable = 0
    minimal_repair_passed = 0
    minimal_repair_rejected = 0
    reward_improved_count = 0
    reject_reasons_counts: Counter[str] = Counter()

    student_rewards_accepted: list[float] = []
    repaired_rewards_accepted: list[float] = []
    deltas_accepted: list[float] = []
    deltas_all_valid: list[float] = []

    total_input_tokens = 0
    total_output_tokens = 0
    total_cost_usd = 0.0

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _call_teacher_for_item(
        client: httpx.AsyncClient | None,
        idx: int,
        case: EvalCase,
        student_rec: ModelPredictionRecord,
        diag: RepairDiagnostic,
    ) -> tuple[str, str | None, dict[str, Any] | None, bool, int, int, float, str | None]:
        if mock:
            repaired_dict = _build_minimal_mock_repair(
                case, student_rec, diag, mock_mode=mock_mode, index=idx
            )
            raw = json.dumps(repaired_dict, ensure_ascii=False)
            trace, parsed, valid, err = extract_reasoning_and_json(raw)
            in_tok = max(100, len(build_repair_prompt(case, student_rec, diag)) // 4)
            out_tok = max(60, len(raw) // 4)
            return raw, trace, parsed, valid, in_tok, out_tok, 0.0, err

        assert client is not None and spec is not None
        messages = [
            {"role": "system", "content": EAOR_SYSTEM_PROMPT},
            {"role": "user", "content": build_repair_prompt(case, student_rec, diag)},
        ]
        async with sem:
            t0 = time.perf_counter()
            try:
                raw, reasoning_content, in_tok, out_tok = await _call_provider(
                    client,
                    spec,
                    base_url=resolved_base_url,
                    api_key=api_key,
                    model_id=teacher_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    disable_thinking=disable_thinking,
                    schema=schema,
                    max_retries=max_retries,
                )
                _ = time.perf_counter() - t0
                trace, parsed, valid, err = extract_reasoning_and_json(
                    raw, reasoning_content=reasoning_content
                )
                cost = estimate_cost_usd(in_tok, out_tok, in_price, out_price)
                return raw, trace, parsed, valid, in_tok, out_tok, cost, err
            except Exception as exc:
                return "", None, None, False, 0, 0, 0.0, f"{type(exc).__name__}: {exc}"

    async def _gather_all() -> list[tuple[str, str | None, dict[str, Any] | None, bool, int, int, float, str | None]]:
        if mock or not to_repair:
            return [
                await _call_teacher_for_item(None, idx, case, rec, diag)
                for idx, case, rec, diag in ((i, c, r, d) for i, c, r, d, _ in to_repair)
            ]
        async with httpx.AsyncClient(timeout=timeout_s) as client:
            return list(
                await asyncio.gather(
                    *(
                        _call_teacher_for_item(client, idx, case, rec, diag)
                        for idx, case, rec, diag, _ in to_repair
                    )
                )
            )

    teacher_results = await _gather_all()

    for (_, case, student_rec, diag, student_reward), res in zip(to_repair, teacher_results):
        raw, trace, parsed, schema_valid, in_tok, out_tok, cost, err = res
        total_input_tokens += in_tok
        total_output_tokens += out_tok
        total_cost_usd += cost

        if not raw and err:
            teacher_errors += 1
            reject_reasons_counts["teacher_error"] += 1
            continue

        if not schema_valid or parsed is None:
            repaired_schema_invalid += 1
            reject_reasons_counts["schema_invalid"] += 1
            continue

        repaired_schema_valid += 1
        repaired_rec = ModelPredictionRecord(
            case_id=case.case_id,
            model_id=teacher_model,
            stage="eaor_repair",
            prompt_mode=prompt_mode,
            raw_response=raw,
            reasoning_trace=trace,
            parsed_output=parsed,
            schema_valid=True,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=cost,
        )
        repaired_obj, _ = validate_decision(repaired_rec)

        if score_require_think and repaired_obj is not None:
            inner_trace = _preserve_or_patch_student_think(
                student_rec, case, repaired_obj
            )
            wrapped_think = f"<think>\n{inner_trace}\n</think>"
            repaired_rec = repaired_rec.model_copy(
                update={
                    "reasoning_trace": inner_trace,
                    "raw_response": f"{wrapped_think}\n\n{json.dumps(parsed, ensure_ascii=False)}",
                }
            )

        repaired_text = _completion_text_for_scoring(
            repaired_rec, include_think=score_require_think
        )
        repaired_bd = score_completion_reward(
            repaired_text,
            case,
            require_think=score_require_think,
            preset=reward_preset,
        )
        repaired_reward = float(repaired_bd.total)
        delta = repaired_reward - student_reward
        deltas_all_valid.append(delta)

        student_valid_obj, _ = validate_decision(student_rec)
        student_dict = student_valid_obj.model_dump(mode="json") if student_valid_obj is not None else None
        is_noop = (
            student_dict is not None
            and json.dumps(student_dict, sort_keys=True) == json.dumps(parsed, sort_keys=True)
        )
        if is_noop:
            reject_reasons_counts["no_op"] += 1
            continue

        if require_decision_match and (
            repaired_obj is None or repaired_obj.decision != case.ground_truth.decision
        ):
            reject_reasons_counts["decision_mismatch"] += 1
            continue

        post_diag = diagnose_student_output(case, repaired_rec)
        if not allow_residual_issues and post_diag.needs_repair:
            reject_reasons_counts["residual_diagnostic_issues"] += 1
            continue

        if repaired_reward < min_repaired_reward:
            reject_reasons_counts["below_min_reward"] += 1
            continue

        minimal_ok = False
        if student_dict is not None:
            minimal_repair_applicable += 1
            minimal_ok = is_minimal_repair(
                student_dict,
                parsed,
                max_changed_ratio=max_changed_ratio,
                max_narrative_churn=max_narrative_churn,
                packet_text=case.packet_text,
                packet_structured=case.packet_structured,
            )
            if minimal_ok:
                minimal_repair_passed += 1
            else:
                minimal_repair_rejected += 1
                if require_minimal:
                    reject_reasons_counts["non_minimal_rewrite"] += 1
                    continue

        if repaired_reward <= student_reward:
            reject_reasons_counts["no_reward_improvement"] += 1
            continue

        student_text_for_dpo = _completion_text_for_scoring(
            student_rec, include_think=score_require_think
        )
        dpo_pair = build_eaor_dpo_pair(
            case,
            student_text_for_dpo if score_require_think else student_rec,
            repaired_text if score_require_think else repaired_rec,
            diagnostic=diag,
            require_minimal=require_minimal,
            require_think=score_require_think,
            preset=reward_preset,
            max_changed_ratio=max_changed_ratio,
            max_narrative_churn=max_narrative_churn,
            min_repaired_reward=min_repaired_reward,
        )

        reward_improved_count += 1
        student_rewards_accepted.append(student_reward)
        repaired_rewards_accepted.append(repaired_reward)
        deltas_accepted.append(delta)

        prompt_msgs = build_messages(case.packet_text, prompt_mode=prompt_mode)
        assistant_text = (
            dpo_pair["chosen"]
            if dpo_pair is not None
            else format_assistant_response(repaired_rec, include_think=score_require_think)
        )
        sft_records.append(
            {
                "messages": [
                    *prompt_msgs,
                    {"role": "assistant", "content": assistant_text},
                ],
                "case_id": case.case_id,
                "stratum": case.stratum,
                "student_model": student_rec.model_id,
                "student_prompt_mode": student_rec.prompt_mode,
                "teacher_model": teacher_model,
                "student_reward": round(student_reward, 6),
                "repaired_reward": round(repaired_reward, 6),
                "reward_delta": round(delta, 6),
                "minimal_repair": minimal_ok,
                "prompt_mode": prompt_mode,
                "schema_valid": True,
            }
        )

        if dpo_pair is not None:
            if format_style == "conversational":
                dpo_row: dict[str, Any] = {
                    "case_id": dpo_pair["case_id"],
                    "prompt": prompt_msgs,
                    "chosen": [{"role": "assistant", "content": dpo_pair["chosen"]}],
                    "rejected": [{"role": "assistant", "content": dpo_pair["rejected"]}],
                    "chosen_reward": round(dpo_pair["chosen_reward"], 6),
                    "rejected_reward": round(dpo_pair["rejected_reward"], 6),
                    "reward_margin": round(dpo_pair["reward_margin"], 6),
                    "minimal_repair": dpo_pair["minimal_repair"],
                    "prompt_mode": prompt_mode,
                    "student_model": student_rec.model_id,
                    "student_prompt_mode": student_rec.prompt_mode,
                    "teacher_model": teacher_model,
                    "diagnostic": dpo_pair["diagnostic"],
                }
            else:
                flat_prompt = "\n\n".join(
                    f"{m['role'].upper()}:\n{m['content']}" for m in prompt_msgs
                )
                dpo_row = {
                    **dpo_pair,
                    "prompt": flat_prompt,
                    "chosen_reward": round(dpo_pair["chosen_reward"], 6),
                    "rejected_reward": round(dpo_pair["rejected_reward"], 6),
                    "reward_margin": round(dpo_pair["reward_margin"], 6),
                    "prompt_mode": prompt_mode,
                    "student_model": student_rec.model_id,
                    "student_prompt_mode": student_rec.prompt_mode,
                    "teacher_model": teacher_model,
                }
            dpo_records.append(dpo_row)

    _write_jsonl(out_sft_path, sft_records)
    _write_jsonl(out_dpo_path, dpo_records)

    summary: dict[str, Any] = {
        "command": "eaor-repair",
        "technique": "Evidence-Anchored On-Policy Repair (EAOR)",
        "out_sft": str(out_sft_path),
        "out_dpo": str(out_dpo_path),
        "teacher_model": teacher_model,
        "mock": mock,
        "mock_mode": mock_mode if mock else None,
        "total_rollouts": len(rollouts),
        "skipped_missing_case": skipped_missing_case,
        "skipped_above_reward_cap": skipped_above_reward_cap,
        "already_clean": already_clean,
        "attempted": len(to_repair),
        "teacher_errors": teacher_errors,
        "repaired_schema_valid": repaired_schema_valid,
        "repaired_schema_invalid": repaired_schema_invalid,
        "minimal_repair_applicable": minimal_repair_applicable,
        "minimal_repair_passed": minimal_repair_passed,
        "minimal_repair_rejected": minimal_repair_rejected,
        "minimal_repair_pass_rate": (
            round(minimal_repair_passed / float(minimal_repair_applicable), 6)
            if minimal_repair_applicable > 0
            else 0.0
        ),
        "require_minimal": require_minimal,
        "allow_residual_issues": allow_residual_issues,
        "require_decision_match": require_decision_match,
        "min_repaired_reward": min_repaired_reward,
        "max_changed_ratio": max_changed_ratio,
        "max_narrative_churn": max_narrative_churn,
        "prompt_mode": prompt_mode,
        "student_prompt_modes": dict(student_prompt_modes),
        "require_think": score_require_think,
        "reward_improved_count": reward_improved_count,
        "accepted_sft": len(sft_records),
        "accepted_dpo": len(dpo_records),
        "mean_student_reward": (
            round(sum(student_rewards_accepted) / len(student_rewards_accepted), 6)
            if student_rewards_accepted
            else 0.0
        ),
        "mean_repaired_reward": (
            round(sum(repaired_rewards_accepted) / len(repaired_rewards_accepted), 6)
            if repaired_rewards_accepted
            else 0.0
        ),
        "mean_reward_delta": (
            round(sum(deltas_accepted) / len(deltas_accepted), 6) if deltas_accepted else 0.0
        ),
        "mean_reward_delta_all_valid": (
            round(sum(deltas_all_valid) / len(deltas_all_valid), 6) if deltas_all_valid else 0.0
        ),
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_cost_usd": round(total_cost_usd, 8),
        "repair_reasons_counts": dict(sorted(repair_reasons_counts.items())),
        "reject_reasons_counts": dict(sorted(reject_reasons_counts.items())),
        "contamination_audit": (
            {
                "passed": audit_report["passed"],
                "eval_path": audit_report["eval_path"],
                "max_5gram_jaccard": audit_report["max_5gram_jaccard"],
            }
            if audit_report is not None
            else None
        ),
        "extra_contamination_audits": extra_audits,
    }
    resolved_summary = summary_path or _default_summary_path(out_sft_path, "_eaor_telemetry.json")
    _write_json(resolved_summary, summary)
    summary["summary_path"] = str(resolved_summary)
    return sft_records, dpo_records, summary


def run_eaor_repair(**kwargs: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Synchronous entry point wrapping ``_run_eaor_async``."""
    return asyncio.run(_run_eaor_async(**kwargs))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_common_contamination_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_TRAIN_CASES,
        help="Training EvalCase JSONL path (default: data/train/train_cases.jsonl).",
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=DEFAULT_EVAL_CASES,
        help="Held-out eval JSONL path for contamination firewall (default: data/eval/eval_cases.jsonl).",
    )
    parser.add_argument(
        "--extra-eval-files",
        type=Path,
        nargs="*",
        default=None,
        help="Additional held-out eval JSONL paths for contamination firewall.",
    )
    parser.add_argument(
        "--jaccard-threshold",
        type=float,
        default=DEFAULT_JACCARD_THRESHOLD,
        help="5-gram Jaccard overlap threshold for contamination gate (default: 0.35).",
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.distill.pipeline",
        description="Stage 3 black-box distillation & EAOR pipeline for Zorbe KYC adjudication.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. teacher-sft
    p_sft = sub.add_parser(
        "teacher-sft",
        help="Format off-policy teacher ModelPredictionRecord JSONL into TRL chat SFT JSONL.",
    )
    p_sft.add_argument("--predictions", type=Path, nargs="+", required=True)
    p_sft.add_argument("--out", type=Path, required=True)
    p_sft.add_argument("--summary", type=Path, default=None)
    _add_common_contamination_args(p_sft)
    p_sft.add_argument("--prompt-mode", choices=PROMPT_MODES, default=DEFAULT_PROMPT_MODE)
    p_sft.add_argument("--allow-invalid", action="store_true")
    p_sft.add_argument("--require-decision-match", action="store_true")
    p_sft.add_argument("--min-reward", type=float, default=None)
    p_sft.add_argument("--include-think", action="store_true")
    p_sft.add_argument("--require-think", action="store_true")
    p_sft.add_argument(
        "--deduplicate-cases",
        action="store_true",
        help="Emit at most one row per case_id instead of preserving oversampled duplicates in --cases.",
    )

    # 2. rejection-arbitrate
    p_arb = sub.add_parser(
        "rejection-arbitrate",
        help="Programmatic rejection sampling & multi-teacher arbitration.",
    )
    p_arb.add_argument("--predictions", type=Path, nargs="+", required=True)
    p_arb.add_argument("--out", type=Path, required=True)
    p_arb.add_argument("--summary", type=Path, default=None)
    _add_common_contamination_args(p_arb)
    p_arb.add_argument("--prompt-mode", choices=PROMPT_MODES, default=DEFAULT_PROMPT_MODE)
    p_arb.add_argument("--consensus-weight", type=float, default=0.05)
    p_arb.add_argument("--min-reward", type=float, default=DEFAULT_MIN_REWARD)
    p_arb.add_argument(
        "--allow-decision-mismatch",
        action="store_true",
        help="Allow predictions whose decision disagrees with ground truth (default filters them out).",
    )
    p_arb.add_argument("--include-think", action="store_true")
    p_arb.add_argument("--require-think", action="store_true")

    # 3. hard-case-mine
    p_mine = sub.add_parser(
        "hard-case-mine",
        help="Mine adversarial & failure-stratum hard cases from student rollouts.",
    )
    p_mine.add_argument("--student-rollouts", type=Path, nargs="+", required=True)
    p_mine.add_argument("--out", type=Path, required=True)
    p_mine.add_argument("--summary", type=Path, default=None)
    _add_common_contamination_args(p_mine)
    p_mine.add_argument("--low-reward-quantile", type=float, default=0.25)
    p_mine.add_argument("--reward-threshold", type=float, default=None)
    p_mine.add_argument("--oversample-factor", type=int, default=2)
    p_mine.add_argument("--critical-oversample-factor", type=int, default=3)
    p_mine.add_argument("--require-think", action="store_true")

    # 4. eaor-repair
    p_eaor = sub.add_parser(
        "eaor-repair",
        help="Evidence-Anchored On-Policy Repair (EAOR) emitting repaired SFT + DPO JSONL.",
    )
    p_eaor.add_argument("--student-rollouts", type=Path, nargs="+", required=True)
    p_eaor.add_argument("--out-sft", type=Path, required=True)
    p_eaor.add_argument("--out-dpo", type=Path, required=True)
    p_eaor.add_argument("--summary", type=Path, default=None)
    _add_common_contamination_args(p_eaor)
    p_eaor.add_argument("--prompt-mode", choices=PROMPT_MODES, default=DEFAULT_PROMPT_MODE)
    p_eaor.add_argument("--format-style", choices=("conversational", "string"), default="conversational")
    p_eaor.add_argument("--teacher-model", type=str, default="mock-eaor-teacher")
    p_eaor.add_argument("--provider", type=str, choices=SUPPORTED_PROVIDERS, default="auto")
    p_eaor.add_argument("--base-url", type=str, default=None)
    p_eaor.add_argument("--api-key-env", type=str, default=None)
    p_eaor.add_argument("--concurrency", type=int, default=4)
    p_eaor.add_argument("--temperature", type=float, default=0.0)
    p_eaor.add_argument("--max-tokens", type=int, default=2048)
    p_eaor.add_argument("--json-mode", action="store_true")
    p_eaor.add_argument("--disable-thinking", action="store_true")
    p_eaor.add_argument("--timeout", type=float, default=120.0)
    p_eaor.add_argument("--max-retries", type=int, default=4)
    p_eaor.add_argument("--input-cost-per-1m", type=float, default=None)
    p_eaor.add_argument("--output-cost-per-1m", type=float, default=None)
    p_eaor.add_argument("--max-changed-ratio", type=float, default=0.65)
    p_eaor.add_argument("--max-narrative-churn", type=float, default=0.85)
    p_eaor.add_argument("--min-repaired-reward", type=float, default=DEFAULT_MIN_REWARD)
    p_eaor.add_argument(
        "--allow-decision-mismatch",
        action="store_true",
        help="Allow repaired outputs whose decision disagrees with ground truth.",
    )
    p_eaor.add_argument(
        "--allow-non-minimal",
        action="store_true",
        help="Do not drop non-minimal full rewrites (for ablation comparisons).",
    )
    p_eaor.add_argument(
        "--allow-residual-issues",
        action="store_true",
        help="Allow repaired outputs that still fail diagnose_student_output checks.",
    )
    p_eaor.add_argument("--max-student-reward", type=float, default=None)
    p_eaor.add_argument("--limit", type=int, default=None)
    p_eaor.add_argument("--mock", action="store_true", help="Run offline deterministic teacher mock.")
    p_eaor.add_argument(
        "--mock-mode",
        choices=("minimal", "rewrite", "noop", "mixed"),
        default="minimal",
    )
    p_eaor.add_argument("--include-think", action="store_true")
    p_eaor.add_argument("--require-think", action="store_true")
    p_eaor.add_argument(
        "--reward-preset",
        choices=("full", "strict_binary", "hillclimb"),
        default="full",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    try:
        if args.command == "teacher-sft":
            _, summary = run_teacher_sft(
                predictions_paths=args.predictions,
                cases_path=args.cases,
                out_path=args.out,
                summary_path=args.summary,
                eval_path=args.eval_file,
                extra_eval_files=args.extra_eval_files,
                jaccard_threshold=args.jaccard_threshold,
                prompt_mode=args.prompt_mode,
                require_schema_valid=not args.allow_invalid,
                require_decision_match=args.require_decision_match,
                min_reward=args.min_reward,
                include_think=args.include_think,
                require_think=args.require_think,
                preserve_case_duplicates=not args.deduplicate_cases,
            )
            print(json.dumps(summary, indent=2))
            return 0

        if args.command == "rejection-arbitrate":
            _, summary = run_rejection_arbitrate(
                predictions_paths=args.predictions,
                cases_path=args.cases,
                out_path=args.out,
                summary_path=args.summary,
                eval_path=args.eval_file,
                extra_eval_files=args.extra_eval_files,
                jaccard_threshold=args.jaccard_threshold,
                prompt_mode=args.prompt_mode,
                consensus_weight=args.consensus_weight,
                min_reward=args.min_reward,
                require_decision_match=not args.allow_decision_mismatch,
                include_think=args.include_think,
                require_think=args.require_think,
            )
            print(json.dumps(summary, indent=2))
            return 0

        if args.command == "hard-case-mine":
            _, summary = run_hard_case_mine(
                student_rollouts_paths=args.student_rollouts,
                cases_path=args.cases,
                out_path=args.out,
                summary_path=args.summary,
                eval_path=args.eval_file,
                extra_eval_files=args.extra_eval_files,
                jaccard_threshold=args.jaccard_threshold,
                low_reward_quantile=args.low_reward_quantile,
                reward_threshold=args.reward_threshold,
                oversample_factor=args.oversample_factor,
                critical_oversample_factor=args.critical_oversample_factor,
                require_think=args.require_think,
            )
            print(json.dumps(summary, indent=2))
            return 0

        if args.command == "eaor-repair":
            _, _, summary = run_eaor_repair(
                student_rollouts_paths=args.student_rollouts,
                cases_path=args.cases,
                out_sft_path=args.out_sft,
                out_dpo_path=args.out_dpo,
                summary_path=args.summary,
                eval_path=args.eval_file,
                extra_eval_files=args.extra_eval_files,
                jaccard_threshold=args.jaccard_threshold,
                prompt_mode=args.prompt_mode,
                format_style=args.format_style,
                teacher_model=args.teacher_model,
                provider=args.provider,
                base_url=args.base_url,
                api_key_env=args.api_key_env,
                concurrency=args.concurrency,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                json_mode=args.json_mode,
                disable_thinking=args.disable_thinking,
                timeout_s=args.timeout,
                max_retries=args.max_retries,
                input_cost_per_1m=args.input_cost_per_1m,
                output_cost_per_1m=args.output_cost_per_1m,
                max_changed_ratio=args.max_changed_ratio,
                max_narrative_churn=args.max_narrative_churn,
                min_repaired_reward=args.min_repaired_reward,
                require_decision_match=not args.allow_decision_mismatch,
                require_minimal=not args.allow_non_minimal,
                allow_residual_issues=args.allow_residual_issues,
                max_student_reward=args.max_student_reward,
                limit=args.limit,
                mock=args.mock,
                mock_mode=args.mock_mode,
                include_think=args.include_think,
                require_think=args.require_think,
                reward_preset=args.reward_preset,
            )
            print(json.dumps(summary, indent=2))
            return 0

        print(f"Unknown command: {args.command}", file=sys.stderr)
        return 1
    except ContaminationError as exc:
        print(json.dumps({"error": str(exc), "contamination_report": exc.report}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
