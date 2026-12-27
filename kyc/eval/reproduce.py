"""1-command benchmark evaluator and report reproducer.

Loads `EvalCase` records and all `*.jsonl` prediction files from a directory,
groups predictions by `(model_id, stage, prompt_mode)`, scores each group with
the deterministic 9-metric harness in `kyc.eval.metrics`, and writes:
- `<out-dir>/benchmark_results.json`
- `<out-dir>/benchmark_table.md` (Table 1: Model Comparison, Table 2: Stage Deltas)

Usage:
    python3 -m kyc.eval.reproduce \
        --eval-file data/eval/eval_cases.jsonl \
        --predictions-dir results/predictions \
        --out-dir results/reports \
        --baseline-stage baseline
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from kyc.eval.metrics import IDENTITY_FIELD_NAMES, score_predictions
from kyc.schema import DEFAULT_SCHEMA_PATH, EvalCase, ModelPredictionRecord

_STAGE_ORDER: dict[str, int] = {
    "baseline": 0,
    "zero_shot": 0,
    "prompted": 1,
    "few_shot": 1,
    "rag": 2,
    "sft": 3,
    "distill": 4,
    "distilled": 4,
    "rlvr": 5,
    "grpo": 5,
    "rl": 5,
    "dpo": 5,
    "quantized": 6,
    "served": 7,
    "final": 8,
}

_DELTA_KEYS: tuple[str, ...] = (
    "schema_validity",
    "decision_accuracy",
    "screening_macro_f1",
    "field_macro_acc",
    "risk_tier_exact",
    "risk_tier_off_by_one",
    "required_actions_recall",
    "unsupported_claims_rate",
    "adversarial_escalation_rate",
    "latency_p50_ms",
    "cost_per_1k_cases_usd",
)


_DAPT_VERSION_RE = re.compile(r"_v(\d+)(?:_|$)")

_PARAM_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![0-9.])816b(?![0-9a-z])"), "816B-A42B"),
    (re.compile(r"(?<![0-9.])397b(?![0-9a-z])"), "397B"),
    (re.compile(r"(?<![0-9.])235b(?![0-9a-z])"), "235B"),
    (re.compile(r"(?<![0-9.])32b(?![0-9a-z])"), "32B"),
    (re.compile(r"(?<![0-9.])30b(?![0-9a-z])"), "30B"),
    (re.compile(r"(?<![0-9.])14b(?![0-9a-z])"), "14B"),
    (re.compile(r"(?<![0-9.])9b(?![0-9a-z])"), "9B"),
    (re.compile(r"(?<![0-9.])8b(?![0-9a-z])"), "8B"),
    (re.compile(r"(?<![0-9.])3[._]8b(?![0-9a-z])"), "3.8B"),
    (re.compile(r"(?<![0-9.])1[._]7b(?![0-9a-z])"), "1.7B"),
    (re.compile(r"(?<![0-9.])1[._]5b(?![0-9a-z])"), "1.5B"),
    (re.compile(r"(?<![0-9.])0[._]6b(?![0-9a-z])"), "0.6B"),
    (re.compile(r"(?<![0-9.])7b(?![0-9a-z])"), "7B"),
    (re.compile(r"(?<![0-9.])4b(?![0-9a-z])"), "4B"),
    (re.compile(r"(?<![0-9.])3b(?![0-9a-z])"), "3B"),
    (re.compile(r"(?<![0-9.])2b(?![0-9a-z])"), "2B"),
)

_PRESERVED_PARAM_LABELS: frozenset[str] = frozenset(
    {"Prop.", "MoE", "frontier", "235B-A22B-FP8", "816B-A42B"}
)


def _canonicalize_parameters(model_id: str, raw_params: Any) -> str | None:
    """Resolve accurate parameter-count labels for canonical and custom checkpoint IDs.

    Fixes legacy substring bugs (e.g. ``1_7b`` mislabeled as ``7B``) while preserving
    exact valid labels such as ``Prop.``, ``MoE``, ``235B-A22B-FP8``, ``1.5B``, ``3B``,
    and ``3.8B``.
    """
    raw_str = str(raw_params).strip() if raw_params is not None else ""
    if raw_str in _PRESERVED_PARAM_LABELS:
        return raw_str

    # Normalize hyphens/slashes to spaces so regex boundaries treat separators cleanly,
    # while keeping ``_`` and ``.`` intact for fractional sizes like ``1_7b`` / ``1.7b``.
    mid = re.sub(r"[-/\s]+", " ", str(model_id or "").lower())
    # Strip family version tokens like ``qwen3.5`` / ``qwen35`` so they never confuse size matching.
    mid_clean = re.sub(r"qwen3[._]?5\b", "qwen35family", mid)

    inferred: str | None = None
    for pat, label in _PARAM_PATTERNS:
        if pat.search(mid_clean):
            inferred = label
            break

    # Fix known mangled labels (e.g. ``7B`` emitted from ``1_7b`` / ``1.7b`` checkpoints).
    if inferred is not None:
        if not raw_str:
            return inferred
        if raw_str.upper() == "7B" and inferred == "1.7B":
            return "1.7B"
        if raw_str.upper() == "5B" and inferred in {"1.5B", "2B", "4B", "9B"}:
            return inferred
        if raw_str.upper() in {"35B", "5B"} and "qwen35family" in mid_clean:
            return inferred
        # Prefer inferred size when raw_params is generic or mismatches a clear size token
        # on custom checkpoints (while keeping exact MoE descriptors like 235B-A22B-FP8).
        if re.fullmatch(r"\d+(?:\.\d+)?[Bb]", raw_str):
            raw_norm = raw_str[:-1] + "B"
            if raw_norm != inferred and inferred in {"1.7B", "1.5B", "3.8B", "0.6B"}:
                return inferred
            return raw_norm
        return raw_str

    return raw_str or None


def _stage_sort_key(
    run: dict[str, Any],
    baseline_stage: str = "baseline",
) -> tuple[int, int, int, str, str, str]:
    stage_raw = str(run["stage"])
    stage = stage_raw.lower()
    baseline_lower = baseline_stage.lower()

    if stage == baseline_lower:
        rank, sub_rank, variant_rank = -1, 0, 0
    elif stage.startswith("baseline_"):
        rank = 1
        variant_rank = 0
        if stage == "baseline_xgrammar":
            sub_rank = 0
        elif stage == "baseline_compact_xgrammar":
            sub_rank = 1
        elif stage == "baseline_thinking":
            sub_rank = 2
        else:
            sub_rank = 3
    elif stage.startswith("stage2_dapt"):
        rank = 2
        m = _DAPT_VERSION_RE.search(stage)
        sub_rank = int(m.group(1)) if m else 1
        variant_rank = 1 if stage.endswith("_xgrammar") else 0
    elif stage.startswith(("stage3_sft", "stage3_master_sft")):
        rank = 3
        variant_rank = 1 if stage.endswith("_unguided") else 0
        core = stage[: -len("_unguided")] if variant_rank else stage
        if core == "stage3_sft_naive" or core.startswith("stage3_sft_naive_"):
            sub_rank = 0
        elif core == "stage3_sft_arb_base":
            sub_rank = 1
        elif core == "stage3_sft_arb_daptv2":
            sub_rank = 2
        elif core == "stage3_sft_arb_fullft":
            sub_rank = 3
        elif core.startswith("stage3_sft_arb"):
            sub_rank = 4
        elif core.startswith("stage3_sft_daptv3"):
            sub_rank = 5
        else:
            sub_rank = 6
    elif stage.startswith(("stage3_eaor", "stage3_opd")):
        rank, sub_rank, variant_rank = 4, 1 if "dpo" in stage else 0, 1 if stage.endswith("_unguided") else 0
    elif stage.startswith("distill"):
        rank, sub_rank, variant_rank = 4, 0, 0
    elif stage.startswith(("direct_rl", "warm_grpo", "rlvr", "grpo", "rl_", "dpo", "stage4_", "ext_rl")) or stage == "rl":
        rank = 5
        variant_rank = 1 if stage.endswith("_unguided") else 0
        if stage.startswith("direct_rl"):
            sub_rank = 0
        elif stage.startswith("warm_grpo"):
            sub_rank = 1
        elif stage.startswith("stage4_aligned_grpo"):
            sub_rank = 2
        elif stage.startswith("stage4_finale"):
            sub_rank = 3 if "sft" in stage else 4
        elif stage.startswith("stage4_opd"):
            sub_rank = 5
        else:
            sub_rank = 6
    elif stage.startswith(("b5_baseline", "wave1_sft", "wave2_sft", "o2_rl", "eaor_dpo_r2", "w2_o2", "w2_soup")):
        rank = 7
        variant_rank = 0
        if stage.startswith("b5_baseline"):
            sub_rank = 0
        elif stage.startswith("wave1_sft"):
            sub_rank = 1
        elif stage.startswith("wave2_sft"):
            sub_rank = 2
        elif stage.startswith("o2_rl_swa"):
            sub_rank = 4
        elif stage.startswith("o2_rl"):
            sub_rank = 3
        elif stage.startswith("eaor_dpo_r2"):
            sub_rank = 5
        elif stage.startswith("w2_o2_rl"):
            sub_rank = 6
        elif stage.startswith("w2_o2p2"):
            sub_rank = 7
        else:
            sub_rank = 8
    elif stage in _STAGE_ORDER:
        rank = _STAGE_ORDER[stage]
        sub_rank, variant_rank = 0, 0
    else:
        rank, sub_rank, variant_rank = 50, 0, 0

    return (rank, sub_rank, variant_rank, stage_raw, str(run["model_id"]), str(run["prompt_mode"]))


def _load_eval_cases(path: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            cases.append(EvalCase.model_validate_json(line))
    return cases


def _load_grouped_predictions(
    predictions_dir: Path,
) -> dict[tuple[str, str, str], list[ModelPredictionRecord]]:
    grouped: dict[tuple[str, str, str], list[ModelPredictionRecord]] = defaultdict(list)
    if not predictions_dir.exists():
        return grouped
    for jsonl_path in sorted(predictions_dir.glob("*.jsonl")):
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = ModelPredictionRecord.model_validate_json(line)
                key = (rec.model_id, rec.stage, rec.prompt_mode)
                grouped[key].append(rec)
    return grouped


def _fmt_float(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


def _fmt_ms(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val:.1f}"


def _fmt_usd(val: float | None) -> str:
    if val is None:
        return "—"
    return f"${val:.2f}"


def _fmt_delta(val: float | None, *, digits: int = 3, prefix: str = "") -> str:
    if val is None:
        return "—"
    if abs(val) < 0.5 * (10.0 ** (-digits)):
        val = 0.0
    formatted = f"{abs(val):.{digits}f}"
    if float(formatted) == 0.0:
        sign = "+"
    else:
        sign = "+" if val >= 0 else "-"
    return f"{sign}{prefix}{formatted}"


def _extract_flat_metric(metrics: dict[str, Any], key: str) -> float | None:
    if key == "field_macro_acc":
        val = metrics.get("field_findings_accuracy", {}).get("macro_mean")
        return float(val) if val is not None else None
    val = metrics.get(key)
    return float(val) if val is not None else None


def _compute_stage_deltas(
    runs: list[dict[str, Any]],
    baseline_stage: str,
) -> list[dict[str, Any]]:
    """Compute signed deltas within the same ``model_id`` lineage (no cross-model subtraction)."""
    baseline_by_model_mode: dict[tuple[str, str], dict[str, Any]] = {}
    baseline_by_model: dict[str, dict[str, Any]] = {}
    for run in runs:
        if run["stage"] == baseline_stage:
            baseline_by_model_mode.setdefault((run["model_id"], run["prompt_mode"]), run)
            baseline_by_model.setdefault(run["model_id"], run)

    prev_by_model_mode: dict[tuple[str, str], dict[str, Any]] = {}
    prev_by_model: dict[str, dict[str, Any]] = {}
    deltas: list[dict[str, Any]] = []

    for run in runs:
        model_id = run["model_id"]
        mm_key = (model_id, run["prompt_mode"])
        prev_run = prev_by_model_mode.get(mm_key)
        prev_model_run = prev_by_model.get(model_id)
        base_run = baseline_by_model_mode.get(mm_key) or baseline_by_model.get(model_id)

        if run is base_run or (
            run["stage"] == baseline_stage
            and (prev_run is None or prev_run["stage"] != baseline_stage)
        ):
            ref_run = None
            ref_label = "baseline (ref)"
        elif prev_run is not None:
            ref_run = prev_run
            ref_label = f"prev:{prev_run['stage']}"
        elif prev_model_run is not None and prev_model_run["stage"] != run["stage"]:
            ref_run = prev_model_run
            ref_label = f"prev:{prev_model_run['stage']} ({prev_model_run['prompt_mode']})"
        elif base_run is not None and base_run is not run:
            ref_run = base_run
            ref_label = f"baseline:{base_run['stage']}"
        else:
            ref_run = None
            ref_label = "baseline (ref)"

        delta_map: dict[str, float | None] = {}
        for k in _DELTA_KEYS:
            if ref_run is None:
                delta_map[k] = None
            else:
                cur_v = _extract_flat_metric(run["metrics"], k)
                ref_v = _extract_flat_metric(ref_run["metrics"], k)
                delta_map[k] = (cur_v - ref_v) if (cur_v is not None and ref_v is not None) else None

        deltas.append(
            {
                "model_id": model_id,
                "stage": run["stage"],
                "prompt_mode": run["prompt_mode"],
                "vs_ref": ref_label,
                "deltas": delta_map,
            }
        )
        prev_by_model_mode[mm_key] = run
        prev_by_model[model_id] = run

    return deltas


def _per_field_summary(field_acc: dict[str, Any]) -> str:
    short_labels = (
        ("name", "N"),
        ("date_of_birth", "D"),
        ("document_number", "Doc"),
        ("expiry", "E"),
        ("address", "A"),
    )
    parts = [
        f"{label}:{_fmt_float(field_acc.get(k), 2)}"
        for k, label in short_labels
        if k in IDENTITY_FIELD_NAMES
    ]
    return " ".join(parts)


def render_markdown_tables(
    runs: list[dict[str, Any]],
    stage_deltas: list[dict[str, Any]],
    *,
    eval_file: Path,
    eval_case_count: int,
    baseline_stage: str,
) -> str:
    """Render both required Markdown benchmark tables."""
    lines: list[str] = [
        "# Zorbe KYC Adjudication Benchmark Report",
        "",
        f"- **Eval file:** `{eval_file}` (N = {eval_case_count})",
        f"- **Baseline stage:** `{baseline_stage}`",
        "",
        "## Table 1 — Model Comparison",
        "",
        "| model | stage | prompt_mode | N | schema_valid | decision_acc | screening_macro_f1 | field_macro_acc | per-field acc (N/D/Doc/E/A) | risk_exact | risk_±1 | actions_recall | unsupported_claims | adv_esc | p50_ms | p95_ms | $/1k | params |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for run in runs:
        m = run["metrics"]
        fa = m["field_findings_accuracy"]
        params = m.get("parameters") or "—"
        lines.append(
            "| "
            + " | ".join(
                [
                    run["model_id"],
                    run["stage"],
                    run["prompt_mode"],
                    str(m["case_count"]),
                    _fmt_float(m["schema_validity"]),
                    _fmt_float(m["decision_accuracy"]),
                    _fmt_float(m["screening_macro_f1"]),
                    _fmt_float(fa["macro_mean"]),
                    _per_field_summary(fa),
                    _fmt_float(m["risk_tier_exact"]),
                    _fmt_float(m["risk_tier_off_by_one"]),
                    _fmt_float(m["required_actions_recall"]),
                    _fmt_float(m["unsupported_claims_rate"]),
                    _fmt_float(m.get("adversarial_escalation_rate")),
                    _fmt_ms(m["latency_p50_ms"]),
                    _fmt_ms(m["latency_p95_ms"]),
                    _fmt_usd(m["cost_per_1k_cases_usd"]),
                    str(params),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "*Per-field key: N=name, D=date_of_birth, Doc=document_number, E=expiry, A=address. "
            "Invalid-schema outputs score 0 across accuracy/recall metrics. "
            "Lower is better for `unsupported_claims`, `p50_ms`, `p95_ms`, and `$/1k`.*",
            "",
            "## Table 2 — Pipeline Stage Deltas",
            "",
            "| model | stage | prompt_mode | vs_ref | schema_valid | decision_acc | screening_macro_f1 | field_macro_acc | risk_exact | risk_±1 | actions_recall | unsupported_claims (↓) | adv_esc | p50_ms (↓) | $/1k (↓) |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    for row in stage_deltas:
        d = row["deltas"]
        lines.append(
            "| "
            + " | ".join(
                [
                    row["model_id"],
                    row["stage"],
                    row["prompt_mode"],
                    row["vs_ref"],
                    _fmt_delta(d["schema_validity"]),
                    _fmt_delta(d["decision_accuracy"]),
                    _fmt_delta(d["screening_macro_f1"]),
                    _fmt_delta(d["field_macro_acc"]),
                    _fmt_delta(d["risk_tier_exact"]),
                    _fmt_delta(d["risk_tier_off_by_one"]),
                    _fmt_delta(d["required_actions_recall"]),
                    _fmt_delta(d["unsupported_claims_rate"]),
                    _fmt_delta(d["adversarial_escalation_rate"]),
                    _fmt_delta(d["latency_p50_ms"], digits=1),
                    _fmt_delta(d["cost_per_1k_cases_usd"], digits=2, prefix="$"),
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "*`vs_ref`: compares each run against the prior stage for the same `model_id` lineage "
            f"(`(model_id, prompt_mode)` first, then prior stage of the same `model_id`, or `{baseline_stage}`). "
            "Single-stage models show `baseline (ref)` with `—` deltas instead of cross-model subtraction. "
            "Columns marked `(↓)` improve when deltas are negative.*",
            "",
        ]
    )
    return "\n".join(lines)


def _filter_runs(
    runs: list[dict[str, Any]],
    *,
    eval_case_count: int,
    models: list[str] | None = None,
    curated: bool = False,
) -> list[dict[str, Any]]:
    """Optionally filter runs by ``model_id`` substring and/or curated full-coverage selection."""
    filtered = runs
    if models:
        needles = [m.strip().lower() for item in models for m in item.split(",") if m.strip()]
        if needles:
            filtered = [
                r for r in filtered if any(n in str(r["model_id"]).lower() for n in needles)
            ]
    if curated:
        full_runs = [
            r for r in filtered if int(r["metrics"].get("prediction_count", 0)) >= eval_case_count
        ]
        best_by_model_stage: dict[tuple[str, str], dict[str, Any]] = {}
        for r in full_runs:
            key = (str(r["model_id"]), str(r["stage"]))
            m = r["metrics"]
            rank = (
                float(m.get("decision_accuracy") or 0.0),
                float(m.get("schema_validity") or 0.0),
                -float(m.get("latency_p50_ms") or 0.0),
            )
            existing = best_by_model_stage.get(key)
            if existing is None:
                best_by_model_stage[key] = r
            else:
                em = existing["metrics"]
                ex_rank = (
                    float(em.get("decision_accuracy") or 0.0),
                    float(em.get("schema_validity") or 0.0),
                    -float(em.get("latency_p50_ms") or 0.0),
                )
                if rank > ex_rank:
                    best_by_model_stage[key] = r
        filtered = list(best_by_model_stage.values())
    return filtered


def reproduce_benchmark(
    eval_file: Path,
    predictions_dir: Path,
    out_dir: Path,
    *,
    baseline_stage: str = "baseline",
    schema_path: Path | None = None,
    models: list[str] | None = None,
    curated: bool = False,
) -> dict[str, Any]:
    """Score all prediction JSONL files and write JSON + Markdown benchmark reports."""
    eval_cases = _load_eval_cases(Path(eval_file))
    grouped = _load_grouped_predictions(Path(predictions_dir))

    runs: list[dict[str, Any]] = []
    for (model_id, stage, prompt_mode), recs in grouped.items():
        metrics = score_predictions(
            eval_cases,
            recs,
            schema_path=schema_path or DEFAULT_SCHEMA_PATH,
        )
        metrics["parameters"] = _canonicalize_parameters(model_id, metrics.get("parameters"))
        runs.append(
            {
                "model_id": model_id,
                "stage": stage,
                "prompt_mode": prompt_mode,
                "metrics": metrics,
            }
        )

    runs = _filter_runs(
        runs,
        eval_case_count=len(eval_cases),
        models=models,
        curated=curated,
    )
    runs.sort(key=lambda r: _stage_sort_key(r, baseline_stage=baseline_stage))
    stage_deltas = _compute_stage_deltas(runs, baseline_stage)

    payload = {
        "eval_file": str(eval_file),
        "eval_case_count": len(eval_cases),
        "baseline_stage": baseline_stage,
        "runs": runs,
        "stage_deltas": stage_deltas,
    }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / "benchmark_results.json"
    md_path = out_path / "benchmark_table.md"

    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_text = render_markdown_tables(
        runs,
        stage_deltas,
        eval_file=Path(eval_file),
        eval_case_count=len(eval_cases),
        baseline_stage=baseline_stage,
    )
    md_path.write_text(md_text, encoding="utf-8")
    return {"payload": payload, "json_path": json_path, "md_path": md_path, "markdown": md_text}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproduce Zorbe KYC 9-metric benchmark JSON and Markdown tables."
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=Path("data/eval/eval_cases.jsonl"),
        help="Path to evaluation cases JSONL file.",
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=Path("results/predictions"),
        help="Directory containing *.jsonl ModelPredictionRecord files.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/reports"),
        help="Output directory for benchmark_results.json and benchmark_table.md.",
    )
    parser.add_argument(
        "--baseline-stage",
        type=str,
        default="baseline",
        help="Stage name used as baseline reference for Table 2 deltas.",
    )
    parser.add_argument(
        "--schema-path",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help="Path to exported KYCDecision JSON Schema.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional model_id substrings (space- or comma-separated) to include.",
    )
    parser.add_argument(
        "--curated",
        action="store_true",
        help="Keep only full-coverage runs and select the best prompt_mode per (model_id, stage).",
    )
    args = parser.parse_args(argv)

    result = reproduce_benchmark(
        args.eval_file,
        args.predictions_dir,
        args.out_dir,
        baseline_stage=args.baseline_stage,
        schema_path=args.schema_path,
        models=args.models,
        curated=args.curated,
    )
    print(result["markdown"])
    print(f"Wrote {result['json_path']} and {result['md_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
