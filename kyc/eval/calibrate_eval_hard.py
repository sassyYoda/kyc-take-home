"""Calibration runner and saturation-gate auditor for `data/eval_hard/`.

Orchestrates:
1. Concurrent closed frontier API + Together open-weight calibration sweeps via
   ``kyc.bench.runner.run_benchmark``:
   - ``claude-opus-5-6`` (Anthropic, ``best_prompt``, ``json_mode=False``, temp omitted)
   - ``gpt-6.3-astra`` (OpenAI, ``best_prompt``, ``json_mode=True``, ``max_completion_tokens``, temp omitted)
   - ``deepseek-ai/DeepSeek-V4.1-Flash-1214`` (Together, ``zero_shot``, ``json_mode=True``)
   - ``zai-org/GLM-5.3`` (Together, ``best_prompt``, ``json_mode=True``, ``disable_thinking=True``)
   - Optional opt-in (``--include-gemini``): ``gemini-4-neon`` (skipped by default due to 402 credits)
2. Parallel Modal vLLM calibration (default ``1x H200``, default Modal profile,
   XGrammar ``use_structured_outputs=True``) invoked separately per distinct
   ``stage`` with ``volume_out_dir="/vol/kyc/bench_outputs_eval_hard"`` and automatic
   ``temperature=0.1`` retry for any schema-invalid cases:
   - ``stage4_aligned_grpo_8b_lora_xgrammar`` (``Qwen/Qwen3-8B`` Aligned GRPO LoRA)
   - ``stage4_aligned_grpo_4b_xgrammar`` (``Qwen/Qwen3-4B`` Aligned GRPO)
   - ``stage4_aligned_grpo_1_7b_xgrammar`` (``Qwen/Qwen3-1.7B`` Aligned GRPO)
   - ``warm_grpo_v2_4b`` (``Qwen/Qwen3-4B`` stage-progression checkpoint)
   - ``baseline`` (``Qwen/Qwen3.5-9B``, ``best_prompt``, ``max_model_len=16384``)
3. Scoring all prediction JSONLs in ``results/eval_hard_calibration/predictions/``
   against ``data/eval_hard/eval_hard_cases.jsonl``:
   - Strict Draft 2020-12 / ``KYCDecision`` schema validation (0 errors required)
   - Standard 9-metric ``benchmark_results.json`` and ``benchmark_table.md`` via
     ``kyc.eval.reproduce.reproduce_benchmark``
   - Per-stratum accuracy matrix, ``eval_v1`` vs ``eval_hard`` rank-order
     correlation (Spearman rho & Kendall tau-b), and saturation gate checks in
     ``results/eval_hard_calibration/reports/calibration_audit.json``
   - Comparative analysis against frozen ``eval_cases.jsonl`` ceilings in
     ``results/eval_hard_calibration/reports/CALIBRATION_REPORT.md``

Usage:
    python3 -m kyc.eval.calibrate_eval_hard --dry-run
    python3 -m kyc.eval.calibrate_eval_hard --score-only
    python3 -m kyc.eval.calibrate_eval_hard --run-api --concurrency 8
    python3 -m kyc.eval.calibrate_eval_hard --run-modal
    python3 -m kyc.eval.calibrate_eval_hard --all --concurrency 8
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from kyc.bench.runner import load_eval_cases, run_benchmark
from kyc.eval.metrics import score_case, validate_decision
from kyc.eval.reproduce import reproduce_benchmark
from kyc.schema import DEFAULT_SCHEMA_PATH, EvalCase, ModelPredictionRecord
from kyc.serve.modal_bench import (
    VOLUME_MOUNT,
    build_bench_plan,
    parse_gpu_spec,
    resolve_model_specs,
    run_parallel_benchmark,
)

DEFAULT_EVAL_FILE: Final[Path] = Path("data/eval_hard/eval_hard_cases.jsonl")
DEFAULT_PREDICTIONS_DIR: Final[Path] = Path("results/eval_hard_calibration/predictions")
DEFAULT_REPORTS_DIR: Final[Path] = Path("results/eval_hard_calibration/reports")
DEFAULT_VOLUME_OUT_DIR: Final[str] = f"{VOLUME_MOUNT}/bench_outputs_eval_hard"
DEFAULT_MODAL_GPU: Final[str] = "H200"

# Saturation / anti-saturation calibration thresholds (from SPEC.md & ORIGINAL_REQUEST.md).
FRONTIER_MEAN_CEILING: Final[float] = 0.88
STUDENT_MAX_CEILING: Final[float] = 0.80
STRATUM_SATURATION_CEILING: Final[float] = 1.00

# Prior frozen baseline report files read read-only for ceiling & rank-order comparison.
PRIOR_REPORT_PATHS: Final[dict[str, Path]] = {
    "stage1_eval_v1": Path("results/stage1/reports/benchmark_results.json"),
    "stage3_sft_daptv3_compact_eval_v1": Path(
        "results/stage3/sft_daptv3_compact/benchmark_results.json"
    ),
    "stage4_warm_grpo_v2_4b_eval_v1": Path(
        "results/stage4/warm_grpo_v2_4b/benchmark_results.json"
    ),
    "stage4_aligned_grpo_8b_lora_eval_v1": Path(
        "results/stage4/aligned_grpo_8b_lora/benchmark_results.json"
    ),
    "stage4_aligned_grpo_4b_eval_v1": Path(
        "results/stage4/aligned_grpo_4b/benchmark_results.json"
    ),
    "stage4_aligned_grpo_1_7b_eval_v1": Path(
        "results/stage4/aligned_grpo_1_7b/benchmark_results.json"
    ),
}


@dataclass(frozen=True)
class ApiCalibrationSpec:
    """Configuration for one API calibration sweep via ``kyc.bench.runner``."""

    name: str
    model_id: str
    provider: str
    prompt_mode: str
    stage: str
    out_filename: str
    tier: str  # "frontier" | "open_weight_baseline"
    json_mode: bool
    max_tokens: int
    disable_thinking: bool = False
    parameters: str = "frontier"
    temperature: float = 0.0

    def to_dict(self, predictions_dir: Path) -> dict[str, Any]:
        data = asdict(self)
        data["out_path"] = str(predictions_dir / self.out_filename)
        return data


@dataclass(frozen=True)
class ModalCalibrationSpec:
    """Configuration for one Modal vLLM checkpoint calibration sweep."""

    stage: str
    model_override: str
    canonical_model_id: str
    prompt_mode: str
    parameters: str
    tier: str = "post_trained_student"
    use_structured_outputs: bool = True
    max_tokens: int = 4096
    max_model_len: int | None = None
    temperature: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_API_MODELS: Final[tuple[ApiCalibrationSpec, ...]] = (
    ApiCalibrationSpec(
        name="claude_opus_5_6",
        model_id="claude-opus-5-6",
        provider="anthropic",
        prompt_mode="best_prompt",
        stage="baseline",
        out_filename="claude_opus56_best.jsonl",
        tier="frontier",
        json_mode=False,
        max_tokens=4096,
        disable_thinking=False,
        parameters="frontier",
    ),
    ApiCalibrationSpec(
        name="gpt_6_3_astra",
        model_id="gpt-6.3-astra",
        provider="openai",
        prompt_mode="best_prompt",
        stage="baseline",
        out_filename="gpt63_astra_best.jsonl",
        tier="frontier",
        json_mode=True,
        max_tokens=4096,
        disable_thinking=False,
        parameters="frontier",
    ),
    ApiCalibrationSpec(
        name="deepseek_v4_1_flash",
        model_id="deepseek-ai/DeepSeek-V4.1-Flash-1214",
        provider="together",
        prompt_mode="zero_shot",
        stage="baseline",
        out_filename="deepseek_v41_flash_zero.jsonl",
        tier="frontier",
        json_mode=True,
        max_tokens=16384,
        disable_thinking=False,
        parameters="frontier",
    ),
    ApiCalibrationSpec(
        name="glm_5_3",
        model_id="zai-org/GLM-5.3",
        provider="together",
        prompt_mode="best_prompt",
        stage="baseline",
        out_filename="glm53_best.jsonl",
        tier="open_weight_baseline",
        json_mode=True,
        max_tokens=16384,
        disable_thinking=True,
        parameters="open_weight_baseline",
    ),
)

OPTIONAL_GEMINI_API_SPEC: Final[ApiCalibrationSpec] = ApiCalibrationSpec(
    name="gemini_4_neon",
    model_id="gemini-4-neon",
    provider="gemini",
    prompt_mode="best_prompt",
    stage="baseline",
    out_filename="gemini4_neon_best.jsonl",
    tier="frontier",
    json_mode=True,
    max_tokens=65536,
    disable_thinking=False,
    parameters="frontier",
)

DEFAULT_MODAL_STAGES: Final[tuple[ModalCalibrationSpec, ...]] = (
    ModalCalibrationSpec(
        stage="stage4_aligned_grpo_8b_lora_xgrammar",
        model_override=(
            "Qwen/Qwen3-8B=/vol/kyc/outputs/aligned_grpo_8b_lora/stage4_grpo_warm_start_rl/merged"
        ),
        canonical_model_id="Qwen/Qwen3-8B",
        prompt_mode="compact_rubric",
        parameters="8B",
        tier="post_trained_student",
        use_structured_outputs=True,
    ),
    ModalCalibrationSpec(
        stage="stage4_aligned_grpo_4b_xgrammar",
        model_override=(
            "Qwen/Qwen3-4B=/vol/kyc/outputs/aligned_grpo_4b/stage4_grpo_warm_start_rl/merged"
        ),
        canonical_model_id="Qwen/Qwen3-4B",
        prompt_mode="compact_rubric",
        parameters="4B",
        tier="post_trained_student",
        use_structured_outputs=True,
    ),
    ModalCalibrationSpec(
        stage="stage4_aligned_grpo_1_7b_xgrammar",
        model_override=(
            "Qwen/Qwen3-1.7B=/vol/kyc/outputs/aligned_grpo_1_7b/stage4_grpo_warm_start_rl/merged"
        ),
        canonical_model_id="Qwen/Qwen3-1.7B",
        prompt_mode="compact_rubric",
        parameters="1.7B",
        tier="post_trained_student",
        use_structured_outputs=True,
    ),
    ModalCalibrationSpec(
        stage="warm_grpo_v2_4b",
        model_override=(
            "Qwen/Qwen3-4B=/vol/kyc/outputs/stage4_warm_grpo_v2_4b/stage4_grpo_warm_start_rl/merged"
        ),
        canonical_model_id="Qwen/Qwen3-4B",
        prompt_mode="compact_rubric",
        parameters="4B",
        tier="post_trained_student",
        use_structured_outputs=True,
    ),
    ModalCalibrationSpec(
        stage="baseline",
        model_override="Qwen/Qwen3.5-9B",
        canonical_model_id="Qwen/Qwen3.5-9B",
        prompt_mode="best_prompt",
        parameters="9B",
        tier="open_weight_baseline",
        use_structured_outputs=True,
        max_tokens=8192,
        max_model_len=16384,
    ),
)

FRONTIER_MODEL_IDS: Final[frozenset[str]] = frozenset(
    {
        *(spec.model_id for spec in DEFAULT_API_MODELS if spec.tier == "frontier"),
        "gemini-4-neon",
        "gemini-3.1-pro",
        "gemini-2.5-pro",
    }
)
STUDENT_STAGE_NAMES: Final[frozenset[str]] = frozenset(
    spec.stage for spec in DEFAULT_MODAL_STAGES if spec.tier == "post_trained_student"
)


def classify_run_tier(model_id: str, stage: str) -> str:
    """Classify a prediction run into ``frontier``, ``post_trained_student``, or ``open_weight_baseline``."""
    stage_l = stage.lower()
    if model_id in FRONTIER_MODEL_IDS:
        return "frontier"
    if stage in STUDENT_STAGE_NAMES or stage_l.startswith(
        ("stage3_", "stage4_", "warm_grpo", "direct_rl", "distill")
    ):
        return "post_trained_student"
    return "open_weight_baseline"


def _select_api_specs(
    api_models_filter: list[str] | None,
    *,
    gemini_model: str = "gemini-4-neon",
    include_gemini: bool = False,
) -> list[ApiCalibrationSpec]:
    specs: list[ApiCalibrationSpec] = list(DEFAULT_API_MODELS)
    if include_gemini:
        g_spec = OPTIONAL_GEMINI_API_SPEC
        if gemini_model != g_spec.model_id:
            safe_slug = re.sub(r"[^a-zA-Z0-9]+", "_", gemini_model).strip("_").lower()
            g_spec = ApiCalibrationSpec(
                name=safe_slug,
                model_id=gemini_model,
                provider=g_spec.provider,
                prompt_mode=g_spec.prompt_mode,
                stage=g_spec.stage,
                out_filename=f"{safe_slug}_best.jsonl",
                tier=g_spec.tier,
                json_mode=g_spec.json_mode,
                max_tokens=g_spec.max_tokens,
                disable_thinking=g_spec.disable_thinking,
                parameters=g_spec.parameters,
                temperature=g_spec.temperature,
            )
        specs.append(g_spec)

    if not api_models_filter:
        return specs
    needles = [
        item.strip().lower()
        for raw in api_models_filter
        for item in raw.split(",")
        if item.strip()
    ]
    selected = [
        spec
        for spec in specs
        if any(
            n in spec.name.lower() or n in spec.model_id.lower()
            for n in needles
        )
    ]
    if not selected:
        raise ValueError(
            f"No API calibration specs matched --api-models={api_models_filter!r}."
        )
    return selected


def _select_modal_specs(modal_stages_filter: list[str] | None) -> list[ModalCalibrationSpec]:
    if not modal_stages_filter:
        return list(DEFAULT_MODAL_STAGES)
    needles = [
        item.strip().lower()
        for raw in modal_stages_filter
        for item in raw.split(",")
        if item.strip()
    ]
    selected = [
        spec
        for spec in DEFAULT_MODAL_STAGES
        if any(
            n in spec.stage.lower()
            or n in spec.canonical_model_id.lower()
            or n in spec.tier.lower()
            for n in needles
        )
    ]
    if not selected:
        raise ValueError(
            f"No Modal calibration stages matched --modal-stages={modal_stages_filter!r}."
        )
    return selected


def _prune_invalid_records(out_path: Path) -> int:
    """Keep only schema-valid records in ``out_path`` so ``run_benchmark`` retries failures."""
    if not out_path.is_file():
        return 0
    valid_lines: list[str] = []
    removed = 0
    for raw in out_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            rec = ModelPredictionRecord.model_validate_json(line)
        except Exception:
            removed += 1
            continue
        if rec.schema_valid and not validate_decision(rec)[1]:
            valid_lines.append(rec.model_dump_json())
        else:
            removed += 1
    out_path.write_text(
        ("\n".join(valid_lines) + "\n") if valid_lines else "",
        encoding="utf-8",
    )
    return removed


async def run_api_calibration(
    *,
    eval_file: Path,
    predictions_dir: Path,
    api_specs: list[ApiCalibrationSpec],
    concurrency: int = 8,
    limit: int | None = None,
    overwrite: bool = True,
    retry_invalid: bool = False,
    auto_retry_invalid: bool = True,
    timeout_s: float = 300.0,
    max_retries: int = 5,
) -> dict[str, Any]:
    """Run all selected API calibration models concurrently across providers."""
    predictions_dir.mkdir(parents=True, exist_ok=True)

    async def _run_one(spec: ApiCalibrationSpec) -> dict[str, Any]:
        out_path = predictions_dir / spec.out_filename
        pruned = 0
        effective_overwrite = overwrite and (not retry_invalid)
        if retry_invalid:
            pruned = _prune_invalid_records(out_path)
        new_records = await run_benchmark(
            eval_file=eval_file,
            model_id=spec.model_id,
            provider=spec.provider,
            prompt_mode=spec.prompt_mode,
            out_path=out_path,
            stage=spec.stage,
            concurrency=concurrency,
            temperature=spec.temperature,
            max_tokens=spec.max_tokens,
            json_mode=spec.json_mode,
            disable_thinking=spec.disable_thinking,
            parameters=spec.parameters,
            limit=limit,
            overwrite=effective_overwrite,
            timeout_s=timeout_s,
            max_retries=max_retries,
        )
        retried_records: list[ModelPredictionRecord] = []
        auto_pruned = 0
        if auto_retry_invalid and out_path.is_file():
            auto_pruned = _prune_invalid_records(out_path)
            if auto_pruned > 0:
                retried_records = await run_benchmark(
                    eval_file=eval_file,
                    model_id=spec.model_id,
                    provider=spec.provider,
                    prompt_mode=spec.prompt_mode,
                    out_path=out_path,
                    stage=spec.stage,
                    concurrency=max(1, min(concurrency, 4)),
                    temperature=spec.temperature,
                    max_tokens=spec.max_tokens,
                    json_mode=spec.json_mode,
                    disable_thinking=spec.disable_thinking,
                    parameters=spec.parameters,
                    limit=limit,
                    overwrite=False,
                    timeout_s=timeout_s,
                    max_retries=max_retries,
                )

        all_written = new_records + retried_records
        return {
            "name": spec.name,
            "model_id": spec.model_id,
            "provider": spec.provider,
            "prompt_mode": spec.prompt_mode,
            "stage": spec.stage,
            "out_path": str(out_path),
            "pruned_invalid": pruned,
            "auto_retried_invalid": auto_pruned,
            "new_records": len(new_records),
            "retried_records": len(retried_records),
            "new_schema_valid": sum(1 for r in all_written if r.schema_valid),
            "new_cost_usd": round(sum(float(r.cost_usd) for r in all_written), 6),
        }

    results = await asyncio.gather(
        *(_run_one(spec) for spec in api_specs),
        return_exceptions=True,
    )
    summaries: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for spec, res in zip(api_specs, results, strict=True):
        if isinstance(res, Exception):
            errors.append(
                {
                    "name": spec.name,
                    "model_id": spec.model_id,
                    "provider": spec.provider,
                    "error": f"{type(res).__name__}: {res}",
                }
            )
        else:
            summaries.append(res)
    return {"summaries": summaries, "errors": errors}


def _validate_single_gpu_override(gpu_override: str | None) -> str:
    """Resolve and validate that Modal GPU override is single-GPU (never H200:4)."""
    effective = gpu_override or DEFAULT_MODAL_GPU
    gpu_type, count = parse_gpu_spec(effective)
    if count > 1:
        raise ValueError(
            f"Multi-GPU Modal overrides ({effective!r}) are disallowed; use single-GPU {gpu_type!r} (1x {DEFAULT_MODAL_GPU})."
        )
    return gpu_type


def _is_record_schema_valid(
    rec: ModelPredictionRecord,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> bool:
    return bool(rec.schema_valid and not validate_decision(rec, schema_path=schema_path)[1])


def _load_jsonl_records(path: Path) -> list[ModelPredictionRecord]:
    records: list[ModelPredictionRecord] = []
    if not path.is_file():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            records.append(ModelPredictionRecord.model_validate_json(line))
    return records


def _write_jsonl_records(path: Path, records: list[ModelPredictionRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")


def run_modal_calibration(
    *,
    eval_file: Path,
    predictions_dir: Path,
    modal_specs: list[ModalCalibrationSpec],
    gpu_override: str | None = DEFAULT_MODAL_GPU,
    max_model_len: int | None = None,
    fanout: str = "spawn",
    limit: int | None = None,
    volume_out_dir: str = DEFAULT_VOLUME_OUT_DIR,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    retry_temperatures: tuple[float, ...] = (0.1, 0.2, 0.4, 0.6),
) -> list[dict[str, Any]]:
    """Run Modal vLLM calibration separately per distinct ``stage`` to avoid collisions.

    If any run produces ``schema_valid == False`` records (e.g. greedy ``temperature=0.0``
    repetition loop), automatically retries ONLY those invalid ``case_id``s with
    ``temperature=0.1`` (and fallbacks ``0.2, 0.4, 0.6`` if still invalid) and merges them cleanly
    back into the target JSONL so total schema errors = ``0``.
    """
    effective_gpu = _validate_single_gpu_override(gpu_override)
    cases = load_eval_cases(eval_file, limit=limit)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    all_summaries: list[dict[str, Any]] = []

    for mspec in modal_specs:
        effective_max_len = max_model_len if max_model_len is not None else mspec.max_model_len
        resolved_specs = resolve_model_specs(
            [mspec.model_override],
            gpu_override=effective_gpu,
            max_model_len_override=effective_max_len,
        )
        summaries = run_parallel_benchmark(
            resolved_specs,
            cases,
            out_dir=predictions_dir,
            prompt_mode=mspec.prompt_mode,
            stage=mspec.stage,
            temperature=mspec.temperature,
            max_tokens=mspec.max_tokens,
            use_structured_outputs=mspec.use_structured_outputs,
            fanout=fanout,
            volume_out_dir=volume_out_dir,
        )

        for summary in summaries:
            local_out_path = Path(summary["local_out_path"])
            current_records = _load_jsonl_records(local_out_path)
            by_case_id: dict[str, ModelPredictionRecord] = {
                r.case_id: r for r in current_records
            }
            invalid_case_ids = [
                c.case_id
                for c in cases
                if c.case_id not in by_case_id
                or not _is_record_schema_valid(by_case_id[c.case_id], schema_path)
            ]

            retried_total = 0
            temps_used: list[float] = []
            if invalid_case_ids:
                retry_tmp_dir = predictions_dir / "_modal_retry_tmp"
                retry_vol_dir = f"{volume_out_dir}/_retry_tmp"
                try:
                    for retry_temp in retry_temperatures:
                        if not invalid_case_ids:
                            break
                        invalid_set = set(invalid_case_ids)
                        retry_cases = [c for c in cases if c.case_id in invalid_set]
                        retried_total += len(retry_cases)
                        temps_used.append(retry_temp)
                        retry_summaries = run_parallel_benchmark(
                            resolved_specs,
                            retry_cases,
                            out_dir=retry_tmp_dir,
                            prompt_mode=mspec.prompt_mode,
                            stage=mspec.stage,
                            temperature=retry_temp,
                            max_tokens=mspec.max_tokens,
                            use_structured_outputs=mspec.use_structured_outputs,
                            fanout=fanout,
                            volume_out_dir=retry_vol_dir,
                        )
                        for r_sum in retry_summaries:
                            r_records = _load_jsonl_records(Path(r_sum["local_out_path"]))
                            for r_rec in r_records:
                                prev_rec = by_case_id.get(r_rec.case_id)
                                if (
                                    prev_rec is None
                                    or _is_record_schema_valid(r_rec, schema_path)
                                    or not _is_record_schema_valid(prev_rec, schema_path)
                                ):
                                    by_case_id[r_rec.case_id] = r_rec

                        invalid_case_ids = [
                            c.case_id
                            for c in cases
                            if c.case_id not in by_case_id
                            or not _is_record_schema_valid(by_case_id[c.case_id], schema_path)
                        ]
                finally:
                    shutil.rmtree(retry_tmp_dir, ignore_errors=True)

                merged_records = [
                    by_case_id[c.case_id] for c in cases if c.case_id in by_case_id
                ]
                _write_jsonl_records(local_out_path, merged_records)
                valid_after = sum(
                    1
                    for rec in merged_records
                    if _is_record_schema_valid(rec, schema_path)
                )
                summary["schema_valid_count"] = valid_after
                summary["schema_valid_rate"] = round(
                    valid_after / max(1, len(cases)), 4
                )

            summary["retried_invalid_cases"] = retried_total
            summary["retry_temperatures_used"] = temps_used
            summary["remaining_invalid_cases"] = len(invalid_case_ids)

        all_summaries.extend(summaries)

    return all_summaries


def _load_predictions_grouped(
    predictions_dir: Path,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Load all ``*.jsonl`` prediction records grouped by ``(model_id, stage, prompt_mode)``."""
    grouped: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not predictions_dir.exists():
        return grouped

    for jsonl_path in sorted(predictions_dir.glob("*.jsonl")):
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                rec = ModelPredictionRecord.model_validate_json(line)
                key = (rec.model_id, rec.stage, rec.prompt_mode)
                bucket = grouped.setdefault(
                    key,
                    {
                        "records": [],
                        "source_files": set(),
                    },
                )
                bucket["records"].append(rec)
                bucket["source_files"].add(str(jsonl_path))
                del line_no
    return grouped


def _run_key(model_id: str, stage: str, prompt_mode: str) -> str:
    return f"{model_id} | {stage} | {prompt_mode}"


def _audit_single_run(
    eval_cases: list[EvalCase],
    records: list[ModelPredictionRecord],
    *,
    model_id: str,
    stage: str,
    prompt_mode: str,
    source_files: list[str],
    schema_path: Path,
) -> dict[str, Any]:
    """Compute strict schema audit and per-stratum breakdown for one run."""
    pred_by_id: dict[str, ModelPredictionRecord] = {r.case_id: r for r in records}
    eval_ids = {c.case_id for c in eval_cases}

    invalid_records: list[dict[str, Any]] = []
    for rec in records:
        _, errs = validate_decision(rec, schema_path=schema_path)
        if errs:
            invalid_records.append(
                {
                    "case_id": rec.case_id,
                    "errors": errs[:5],
                }
            )

    missing_case_ids = [c.case_id for c in eval_cases if c.case_id not in pred_by_id]
    extra_case_ids = [cid for cid in pred_by_id if cid not in eval_ids]

    by_stratum_cases: dict[str, list[EvalCase]] = defaultdict(list)
    for case in eval_cases:
        by_stratum_cases[case.stratum].append(case)

    per_stratum: dict[str, dict[str, Any]] = {}
    all_case_results: list[dict[str, Any]] = []
    for stratum in sorted(by_stratum_cases):
        s_cases = by_stratum_cases[stratum]
        s_results = [
            score_case(c, pred_by_id.get(c.case_id), schema_path=schema_path)
            for c in s_cases
        ]
        all_case_results.extend(s_results)
        n_s = len(s_cases)
        valid_s = sum(1 for r in s_results if r["schema_valid"])
        correct_s = sum(1 for r in s_results if r["decision_correct"])
        verified_s = sum(1 for r in s_results if r["verified_correct"])
        risk_exact_s = sum(1 for r in s_results if r["risk_exact"])
        actions_rec_s = sum(float(r["actions_recall"]) for r in s_results) / max(1, n_s)
        per_stratum[stratum] = {
            "case_count": n_s,
            "schema_valid_count": valid_s,
            "schema_error_count": n_s - valid_s,
            "schema_validity": round(valid_s / max(1, n_s), 6),
            "decision_correct_count": correct_s,
            "decision_accuracy": round(correct_s / max(1, n_s), 6),
            "verified_accuracy": round(verified_s / max(1, n_s), 6),
            "risk_exact": round(risk_exact_s / max(1, n_s), 6),
            "actions_recall": round(actions_rec_s, 6),
        }

    n_total = len(eval_cases)
    schema_valid_eval = sum(1 for r in all_case_results if r["schema_valid"])
    decision_correct_eval = sum(1 for r in all_case_results if r["decision_correct"])

    return {
        "run_key": _run_key(model_id, stage, prompt_mode),
        "model_id": model_id,
        "stage": stage,
        "prompt_mode": prompt_mode,
        "tier": classify_run_tier(model_id, stage),
        "source_files": sorted(source_files),
        "eval_case_count": n_total,
        "prediction_record_count": len(records),
        "matched_eval_count": n_total - len(missing_case_ids),
        "missing_case_count": len(missing_case_ids),
        "missing_case_ids": missing_case_ids[:20],
        "extra_case_count": len(extra_case_ids),
        "schema_valid_count": schema_valid_eval,
        "schema_error_count": len(invalid_records),
        "eval_schema_error_count": n_total - schema_valid_eval,
        "schema_validity": round(schema_valid_eval / max(1, n_total), 6),
        "decision_accuracy": round(decision_correct_eval / max(1, n_total), 6),
        "invalid_record_samples": invalid_records[:10],
        "per_stratum": per_stratum,
    }


def _load_prior_ceilings() -> dict[str, dict[str, Any]]:
    """Read existing frozen ``eval_cases.jsonl`` reports read-only for comparison."""
    baselines: dict[str, dict[str, Any]] = {}
    for label, path in PRIOR_REPORT_PATHS.items():
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for run in payload.get("runs", []):
            key = _run_key(run["model_id"], run["stage"], run["prompt_mode"])
            baselines.setdefault(
                key,
                {
                    "source_report": label,
                    "eval_file": payload.get("eval_file"),
                    "eval_case_count": payload.get("eval_case_count"),
                    "model_id": run["model_id"],
                    "stage": run["stage"],
                    "prompt_mode": run["prompt_mode"],
                    "metrics": run["metrics"],
                },
            )
    return baselines


def _average_ranks_desc(values: list[float]) -> list[float]:
    """Return 1-based descending average ranks (1 = highest value) with tie handling."""
    n = len(values)
    if n == 0:
        return []
    indexed = sorted(enumerate(values), key=lambda item: -item[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(indexed[j][1] - indexed[i][1]) <= 1e-12:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def compute_rank_correlation(
    run_audits: list[dict[str, Any]],
    prior_baselines: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute Spearman's rho and Kendall's tau-b between ``eval_v1`` and ``eval_hard``."""
    paired: list[dict[str, Any]] = []
    for run_audit in run_audits:
        rk = run_audit["run_key"]
        prior = prior_baselines.get(rk)
        v1_acc_raw = (
            prior.get("metrics", {}).get("decision_accuracy") if prior else None
        )
        if v1_acc_raw is None:
            continue
        v1_acc = float(v1_acc_raw)
        hard_acc = float(run_audit["decision_accuracy"])
        paired.append(
            {
                "run_key": rk,
                "model_id": run_audit["model_id"],
                "stage": run_audit["stage"],
                "prompt_mode": run_audit["prompt_mode"],
                "tier": run_audit["tier"],
                "eval_v1_acc": round(v1_acc, 6),
                "eval_hard_acc": round(hard_acc, 6),
                "acc_delta": round(hard_acc - v1_acc, 6),
            }
        )

    n = len(paired)
    if n == 0:
        return {
            "paired_count": 0,
            "spearman_rho": None,
            "kendall_tau_b": None,
            "paired_rows": [],
        }

    v1_vals = [row["eval_v1_acc"] for row in paired]
    hard_vals = [row["eval_hard_acc"] for row in paired]
    v1_ranks = _average_ranks_desc(v1_vals)
    hard_ranks = _average_ranks_desc(hard_vals)

    for row, r1, r2 in zip(paired, v1_ranks, hard_ranks, strict=True):
        row["eval_v1_rank"] = r1
        row["eval_hard_rank"] = r2
        row["rank_shift"] = round(r1 - r2, 4)

    spearman_rho: float | None = None
    kendall_tau_b: float | None = None
    if n >= 2:
        mean_r1 = sum(v1_ranks) / n
        mean_r2 = sum(hard_ranks) / n
        num = sum((a - mean_r1) * (b - mean_r2) for a, b in zip(v1_ranks, hard_ranks, strict=True))
        den1 = sum((a - mean_r1) ** 2 for a in v1_ranks)
        den2 = sum((b - mean_r2) ** 2 for b in hard_ranks)
        if den1 > 0.0 and den2 > 0.0:
            spearman_rho = round(num / math.sqrt(den1 * den2), 6)

        concordant = 0
        discordant = 0
        x_ties_only = 0
        y_ties_only = 0
        for i in range(n):
            for j in range(i + 1, n):
                dx = v1_vals[i] - v1_vals[j]
                dy = hard_vals[i] - hard_vals[j]
                tie_x = abs(dx) <= 1e-12
                tie_y = abs(dy) <= 1e-12
                if tie_x and tie_y:
                    continue
                if tie_x:
                    x_ties_only += 1
                elif tie_y:
                    y_ties_only += 1
                elif dx * dy > 0.0:
                    concordant += 1
                else:
                    discordant += 1
        denom = math.sqrt((concordant + discordant + x_ties_only) * (concordant + discordant + y_ties_only))
        if denom > 0.0:
            kendall_tau_b = round((concordant - discordant) / denom, 6)

    paired.sort(key=lambda row: (row["eval_hard_rank"], row["eval_v1_rank"], row["run_key"]))
    return {
        "paired_count": n,
        "spearman_rho": spearman_rho,
        "kendall_tau_b": kendall_tau_b,
        "paired_rows": paired,
    }


def build_calibration_audit(
    eval_cases: list[EvalCase],
    reproduce_payload: dict[str, Any],
    grouped_predictions: dict[tuple[str, str, str], dict[str, Any]],
    *,
    eval_file: Path,
    schema_path: Path,
    prior_baselines: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the full per-stratum calibration audit and pass/fail saturation gates."""
    metrics_by_key: dict[tuple[str, str, str], dict[str, Any]] = {
        (r["model_id"], r["stage"], r["prompt_mode"]): r["metrics"]
        for r in reproduce_payload.get("runs", [])
    }

    run_audits: list[dict[str, Any]] = []
    for (model_id, stage, prompt_mode), bucket in sorted(grouped_predictions.items()):
        audit = _audit_single_run(
            eval_cases,
            bucket["records"],
            model_id=model_id,
            stage=stage,
            prompt_mode=prompt_mode,
            source_files=list(bucket["source_files"]),
            schema_path=schema_path,
        )
        m = metrics_by_key.get((model_id, stage, prompt_mode))
        if m is not None:
            audit["parameters"] = m.get("parameters")
            audit["summary_metrics"] = {
                "schema_validity": m.get("schema_validity"),
                "decision_accuracy": m.get("decision_accuracy"),
                "screening_macro_f1": m.get("screening_macro_f1"),
                "field_macro_acc": m.get("field_findings_accuracy", {}).get("macro_mean"),
                "verified_accuracy": m.get("field_findings_accuracy", {}).get("verified_accuracy"),
                "risk_tier_exact": m.get("risk_tier_exact"),
                "required_actions_recall": m.get("required_actions_recall"),
                "unsupported_claims_rate": m.get("unsupported_claims_rate"),
                "adversarial_escalation_rate": m.get("adversarial_escalation_rate"),
                "latency_p50_ms": m.get("latency_p50_ms"),
                "cost_per_1k_cases_usd": m.get("cost_per_1k_cases_usd"),
            }
        run_audits.append(audit)

    strata = sorted({c.stratum for c in eval_cases})
    frontier_runs = [r for r in run_audits if r["tier"] == "frontier"]
    student_runs = [r for r in run_audits if r["tier"] == "post_trained_student"]
    open_baseline_runs = [r for r in run_audits if r["tier"] == "open_weight_baseline"]

    per_stratum_matrix: dict[str, dict[str, Any]] = {}
    frontier_stratum_means: dict[str, float] = {}
    student_stratum_maxes: dict[str, float] = {}
    saturated_frontier_strata: list[str] = []
    saturated_student_strata: list[dict[str, Any]] = []

    for stratum in strata:
        scores_by_run = {
            r["run_key"]: r["per_stratum"][stratum]["decision_accuracy"]
            for r in run_audits
            if stratum in r["per_stratum"]
        }
        f_vals = [
            r["per_stratum"][stratum]["decision_accuracy"]
            for r in frontier_runs
            if stratum in r["per_stratum"]
        ]
        s_vals = [
            (r["run_key"], r["per_stratum"][stratum]["decision_accuracy"])
            for r in student_runs
            if stratum in r["per_stratum"]
        ]
        f_mean = round(sum(f_vals) / len(f_vals), 6) if f_vals else None
        s_max = round(max(v for _, v in s_vals), 6) if s_vals else None
        s_mean = round(sum(v for _, v in s_vals) / len(s_vals), 6) if s_vals else None

        if f_mean is not None:
            frontier_stratum_means[stratum] = f_mean
            if f_mean >= STRATUM_SATURATION_CEILING:
                saturated_frontier_strata.append(stratum)
        if s_max is not None:
            student_stratum_maxes[stratum] = s_max
            for rk, val in s_vals:
                if val >= STRATUM_SATURATION_CEILING:
                    saturated_student_strata.append(
                        {"stratum": stratum, "run_key": rk, "decision_accuracy": val}
                    )

        per_stratum_matrix[stratum] = {
            "runs": scores_by_run,
            "frontier_mean": f_mean,
            "student_max": s_max,
            "student_mean": s_mean,
        }

    frontier_mean: float | None = (
        round(sum(r["decision_accuracy"] for r in frontier_runs) / len(frontier_runs), 6)
        if frontier_runs
        else None
    )
    student_max: float | None = (
        round(max(r["decision_accuracy"] for r in student_runs), 6)
        if student_runs
        else None
    )
    max_frontier_stratum_mean: float | None = (
        round(max(frontier_stratum_means.values()), 6)
        if frontier_stratum_means
        else None
    )
    max_student_stratum_acc: float | None = (
        round(max(student_stratum_maxes.values()), 6)
        if student_stratum_maxes
        else None
    )

    total_schema_errors = sum(r["schema_error_count"] for r in run_audits)
    total_missing_cases = sum(r["missing_case_count"] for r in run_audits)

    gates = {
        "frontier_mean_lt_0_88": (
            frontier_mean is not None and frontier_mean < FRONTIER_MEAN_CEILING
        ),
        "student_max_lt_0_80": (
            student_max is not None and student_max < STUDENT_MAX_CEILING
        ),
        "no_100pct_frontier_stratum": (
            bool(frontier_runs)
            and max_frontier_stratum_mean is not None
            and max_frontier_stratum_mean < STRATUM_SATURATION_CEILING
        ),
        "no_100pct_student_stratum": (
            bool(student_runs)
            and max_student_stratum_acc is not None
            and max_student_stratum_acc < STRATUM_SATURATION_CEILING
        ),
        "zero_schema_errors": (
            bool(run_audits) and total_schema_errors == 0 and total_missing_cases == 0
        ),
    }
    gates["all_passed"] = all(gates.values())

    resolved_prior = _load_prior_ceilings() if prior_baselines is None else prior_baselines
    rank_order_correlation = compute_rank_correlation(run_audits, resolved_prior)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "eval_file": str(eval_file),
        "eval_case_count": len(eval_cases),
        "schema_path": str(schema_path),
        "thresholds": {
            "frontier_mean_lt": FRONTIER_MEAN_CEILING,
            "student_max_lt": STUDENT_MAX_CEILING,
            "stratum_lt": STRATUM_SATURATION_CEILING,
            "schema_errors_eq": 0,
        },
        "summary": {
            "total_runs": len(run_audits),
            "frontier_run_count": len(frontier_runs),
            "student_run_count": len(student_runs),
            "open_weight_baseline_count": len(open_baseline_runs),
            "frontier_panel_mean": frontier_mean,
            "max_student_1_7b_8b_decision_acc": student_max,
            "max_frontier_stratum_mean": max_frontier_stratum_mean,
            "max_student_stratum_acc": max_student_stratum_acc,
            "total_schema_errors": total_schema_errors,
            "total_missing_cases": total_missing_cases,
            "saturated_frontier_strata": saturated_frontier_strata,
            "saturated_student_strata": saturated_student_strata,
        },
        "gates": gates,
        "rank_order_correlation": rank_order_correlation,
        "per_stratum_matrix": per_stratum_matrix,
        "runs": run_audits,
    }


def _fmt(val: float | None, digits: int = 3) -> str:
    return "—" if val is None else f"{val:.{digits}f}"


def _fmt_rank(val: float | None) -> str:
    if val is None:
        return "—"
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.1f}"


def _fmt_rank_shift(val: float | None) -> str:
    if val is None:
        return "—"
    if abs(val) < 1e-9:
        return "0"
    if abs(val - round(val)) < 1e-9:
        return f"{int(round(val)):+d}"
    return f"{val:+.1f}"


def _build_dynamic_disclosures(audit: dict[str, Any]) -> list[str]:
    """Compute Section 5 disclosure bullets dynamically from ``audit``."""
    runs: list[dict[str, Any]] = audit.get("runs", [])
    summary = audit.get("summary", {})
    n_cases = int(audit.get("eval_case_count", 0))
    total_records = sum(int(r.get("prediction_record_count", 0)) for r in runs)
    total_valid = sum(int(r.get("schema_valid_count", 0)) for r in runs)
    total_schema_errors = int(summary.get("total_schema_errors", 0))
    total_missing = int(summary.get("total_missing_cases", 0))

    bullets: list[str] = []

    frontier_runs = [r for r in runs if r.get("tier") == "frontier"]
    gemini_present = any("gemini" in str(r.get("model_id", "")).lower() for r in runs)
    if not gemini_present:
        active_frontier_list = (
            ", ".join(f"`{r['model_id']}`" for r in frontier_runs)
            if frontier_runs
            else "none"
        )
        bullets.append(
            "- **`gemini-4-neon` (excluded by default, `HTTP 402 Payment Required`):** "
            "Skipped from the default Round 3 frontier panel because Google AI Studio prepayment credits "
            "are depleted (Round 2 error log archived under `results/eval_hard_calibration/round2_archive/failed_gemini4_neon_402.jsonl`). "
            f"`frontier_panel_mean` is computed across the {len(frontier_runs)} active frontier runs ({active_frontier_list})."
        )

    present_model_ids = {str(r.get("model_id", "")) for r in runs}
    together_missing = [
        spec
        for spec in DEFAULT_API_MODELS
        if spec.provider == "together" and spec.model_id not in present_model_ids
    ]
    if together_missing:
        failed_together_dir = Path("results/eval_hard_calibration/failed_together_402")
        t_parts: list[str] = []
        for spec in together_missing:
            err_file = failed_together_dir / spec.out_filename
            if err_file.is_file():
                recs = _load_jsonl_records(err_file)
                n_valid = sum(1 for rec in recs if rec.schema_valid)
                n_total = len(recs)
                t_parts.append(
                    f"`{spec.model_id}` (`{spec.prompt_mode}`, {n_valid}/{n_total} succeeded before `HTTP 402`)"
                )
            else:
                t_parts.append(f"`{spec.model_id}` (`{spec.prompt_mode}`)")
        bullets.append(
            "- **Together serverless models (excluded due to `HTTP 402 Payment Required`):** "
            + "; ".join(t_parts)
            + ". Partial `HTTP 402` logs are quarantined under `results/eval_hard_calibration/failed_together_402/` so billing failures are not scored as model predictions."
        )

    open_runs = [r for r in runs if r.get("tier") == "open_weight_baseline"]
    if open_runs:
        parts = []
        for r in open_runs:
            params = r.get("parameters") or r.get("tier")
            parts.append(
                f"`{r['model_id']}` (`{r['prompt_mode']}`, params=`{params}`, "
                f"{r['schema_valid_count']}/{n_cases} schema-valid, acc={_fmt(r.get('decision_accuracy'))})"
            )
        bullets.append(
            "- **Open-weight baselines (excluded from `frontier_panel_mean`):** "
            + "; ".join(parts)
            + ". Scored under `tier=\"open_weight_baseline\"` so closed frontier panel averages remain unskewed."
        )

    student_runs = [r for r in runs if r.get("tier") == "post_trained_student"]
    if student_runs:
        s_parts = [
            f"`{r['model_id']}` (`{r['stage']}`, {r['schema_valid_count']}/{n_cases} valid, acc={_fmt(r.get('decision_accuracy'))})"
            for r in student_runs
        ]
        bullets.append(
            f"- **Post-trained 1.7B–8B students ({len(student_runs)} runs, Modal `1x H200`, XGrammar ON):** "
            + "; ".join(s_parts)
            + "."
        )

    if not runs:
        bullets.append("- **No evaluated runs:** `predictions/` currently contains 0 JSONL prediction records.")
    elif total_schema_errors == 0 and total_missing == 0:
        bullets.append(
            f"- **Schema & coverage integrity (`0` schema errors across `{total_valid:,} / {total_records:,}` records):** "
            f"All {len(runs)} evaluated runs achieved `1.000` Draft 2020-12 `KYCDecision` schema validity with `0` missing cases."
        )
    else:
        problem_parts: list[str] = []
        for r in runs:
            err_n = int(r.get("schema_error_count", 0))
            miss_n = int(r.get("missing_case_count", 0))
            if err_n > 0 or miss_n > 0:
                sample_ids = [
                    str(item.get("case_id"))
                    for item in r.get("invalid_record_samples", [])[:5]
                    if item.get("case_id")
                ]
                id_note = f"; invalid sample IDs: {', '.join(sample_ids)}" if sample_ids else ""
                problem_parts.append(
                    f"`{r['model_id']}` (`{r['stage']}`): {r['schema_valid_count']}/{n_cases} valid "
                    f"({err_n} schema errors, {miss_n} missing{id_note})"
                )
        bullets.append(
            f"- **Residual schema / coverage errors ({total_schema_errors} schema errors, {total_missing} missing across {total_records:,} records):** "
            + "; ".join(problem_parts)
            + "."
        )

    return bullets


def render_calibration_report_md(
    audit: dict[str, Any],
    reproduce_payload: dict[str, Any],
    prior_baselines: dict[str, dict[str, Any]],
) -> str:
    """Render ``CALIBRATION_REPORT.md`` comparing ``eval_hard`` against ``eval_cases.jsonl``."""
    summary = audit["summary"]
    gates = audit["gates"]
    lines: list[str] = [
        "# `eval_hard` Anti-Saturation Calibration Report",
        "",
        f"- **Eval file:** `{audit['eval_file']}` (N = {audit['eval_case_count']})",
        f"- **Schema:** `{audit['schema_path']}` (`KYCDecision`, Draft 2020-12, `extra=\"forbid\"`)",
        f"- **Evaluated runs:** {summary['total_runs']} "
        f"(frontier={summary['frontier_run_count']}, "
        f"post-trained 1.7B–8B={summary['student_run_count']}, "
        f"open-weight baseline={summary['open_weight_baseline_count']})",
        f"- **Overall Calibration Status:** **{'PASS' if gates['all_passed'] else 'FAIL'}**",
        "",
        "## 1. Acceptance Gates",
        "",
        "| Gate | Target | Observed | Status |",
        "|---|---|---|---|",
        f"| Closed frontier panel mean (`frontier_mean`) | `< {FRONTIER_MEAN_CEILING:.2f}` | `{_fmt(summary['frontier_panel_mean'])}` | {'PASS' if gates['frontier_mean_lt_0_88'] else 'FAIL'} |",
        f"| Max post-trained 1.7B–8B (`student_max`) | `< {STUDENT_MAX_CEILING:.2f}` | `{_fmt(summary['max_student_1_7b_8b_decision_acc'])}` | {'PASS' if gates['student_max_lt_0_80'] else 'FAIL'} |",
        f"| No 100% frontier stratum (`max_frontier_stratum_mean`) | `< {STRATUM_SATURATION_CEILING:.2f}` | `{_fmt(summary['max_frontier_stratum_mean'])}` | {'PASS' if gates['no_100pct_frontier_stratum'] else 'FAIL'} |",
        f"| No 100% student stratum (`max_student_stratum_acc`) | `< {STRATUM_SATURATION_CEILING:.2f}` | `{_fmt(summary['max_student_stratum_acc'])}` | {'PASS' if gates['no_100pct_student_stratum'] else 'FAIL'} |",
        f"| Zero schema / coverage errors | `0` schema, `0` missing | `{summary['total_schema_errors']}` schema, `{summary['total_missing_cases']}` missing | {'PASS' if gates['zero_schema_errors'] else 'FAIL'} |",
        "",
        "## 2. `eval_hard` vs `eval_cases.jsonl` (`eval_v1`) Ceiling Comparison",
        "",
        "| Model | Stage | Prompt | Tier | `eval_v1` Acc | `eval_hard` Acc | Delta | `eval_hard` Schema | `eval_hard` Macro-F1 | `eval_hard` Field | `eval_hard` Risk | `eval_hard` Actions |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    metrics_by_key = {
        (r["model_id"], r["stage"], r["prompt_mode"]): r["metrics"]
        for r in reproduce_payload.get("runs", [])
    }

    for run_audit in audit["runs"]:
        key = (run_audit["model_id"], run_audit["stage"], run_audit["prompt_mode"])
        m = metrics_by_key.get(key, {})
        rk = run_audit["run_key"]
        prior = prior_baselines.get(rk)
        v1_acc = (
            float(prior["metrics"]["decision_accuracy"])
            if prior and prior.get("metrics", {}).get("decision_accuracy") is not None
            else None
        )
        hard_acc = float(run_audit["decision_accuracy"])
        delta_str = f"{hard_acc - v1_acc:+.3f}" if v1_acc is not None else "—"
        lines.append(
            "| "
            + " | ".join(
                [
                    run_audit["model_id"],
                    run_audit["stage"],
                    run_audit["prompt_mode"],
                    run_audit["tier"],
                    _fmt(v1_acc),
                    _fmt(hard_acc),
                    delta_str,
                    _fmt(m.get("schema_validity")),
                    _fmt(m.get("screening_macro_f1")),
                    _fmt(m.get("field_findings_accuracy", {}).get("macro_mean")),
                    _fmt(m.get("risk_tier_exact")),
                    _fmt(m.get("required_actions_recall")),
                ]
            )
            + " |"
        )

    rank_corr = audit.get("rank_order_correlation", {})
    paired_rows = rank_corr.get("paired_rows", [])
    lines.extend(
        [
            "",
            "### 2.1 `eval_v1` vs `eval_hard` v2 Rank-Order Correlation",
            "",
            f"- **Paired runs (`eval_v1` & `eval_hard`):** {rank_corr.get('paired_count', 0)}",
            f"- **Spearman's rank correlation (`spearman_rho`):** `{_fmt(rank_corr.get('spearman_rho'))}`",
            f"- **Kendall's rank correlation (`kendall_tau_b`):** `{_fmt(rank_corr.get('kendall_tau_b'))}`",
            "",
        ]
    )
    if paired_rows:
        lines.extend(
            [
                "| Model | Stage | Prompt | `eval_v1` Acc | `eval_v1` Rank | `eval_hard` v2 Acc | `eval_hard` v2 Rank | Delta | Rank Shift |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in paired_rows:
            lines.append(
                "| "
                + " | ".join(
                    [
                        row["model_id"],
                        row["stage"],
                        row["prompt_mode"],
                        _fmt(row.get("eval_v1_acc")),
                        _fmt_rank(row.get("eval_v1_rank")),
                        _fmt(row.get("eval_hard_acc")),
                        _fmt_rank(row.get("eval_hard_rank")),
                        f"{float(row['acc_delta']):+.3f}",
                        _fmt_rank_shift(row.get("rank_shift")),
                    ]
                )
                + " |"
            )
        lines.extend(
            [
                "",
                "*Rank 1 = highest decision accuracy (`eval_v1_rank - eval_hard_rank` > 0 indicates higher relative rank on `eval_hard` v2).*",
            ]
        )
    else:
        lines.append("_No paired runs with both `eval_v1` and `eval_hard` scores available._")

    lines.extend(["", "## 3. Per-Stratum Decision Accuracy Matrix", ""])
    run_cols = audit["runs"]
    if run_cols:
        header_labels = [f"{r['model_id'].split('/')[-1]} ({r['stage']})" for r in run_cols]
        lines.append(
            "| Stratum | Frontier Mean | Student Max | "
            + " | ".join(header_labels)
            + " |"
        )
        lines.append(
            "|---|---:|---:|" + "|".join(["---:"] * len(run_cols)) + "|"
        )
        for stratum, row in audit["per_stratum_matrix"].items():
            vals = [_fmt(row["runs"].get(r["run_key"])) for r in run_cols]
            lines.append(
                f"| `{stratum}` | {_fmt(row['frontier_mean'])} | {_fmt(row['student_max'])} | "
                + " | ".join(vals)
                + " |"
            )
    else:
        lines.append("_No prediction JSONL files found in predictions directory._")

    if summary["saturated_frontier_strata"] or summary["saturated_student_strata"]:
        lines.extend(["", "## 4. Saturated Strata Diagnostic", ""])
        if summary["saturated_frontier_strata"]:
            lines.append(
                "- **Frontier mean == 1.000:** "
                + ", ".join(f"`{s}`" for s in summary["saturated_frontier_strata"])
            )
        if summary["saturated_student_strata"]:
            items = [
                f"`{x['stratum']}` ({x['run_key']}={x['decision_accuracy']:.3f})"
                for x in summary["saturated_student_strata"]
            ]
            lines.append("- **Student accuracy == 1.000:** " + ", ".join(items))

    lines.extend(["", "## 5. Run Exclusions & Operational Disclosures", ""])
    lines.extend(_build_dynamic_disclosures(audit))
    lines.append("")
    return "\n".join(lines)


def score_and_report(
    *,
    eval_file: Path,
    predictions_dir: Path,
    reports_dir: Path,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
) -> dict[str, Any]:
    """Validate predictions, invoke ``reproduce_benchmark``, and write calibration reports."""
    eval_cases = load_eval_cases(eval_file)
    grouped = _load_predictions_grouped(predictions_dir)

    reproduce_res = reproduce_benchmark(
        eval_file,
        predictions_dir,
        reports_dir,
        baseline_stage="baseline",
        schema_path=schema_path,
    )
    reproduce_payload = reproduce_res["payload"]

    prior_baselines = _load_prior_ceilings()
    audit = build_calibration_audit(
        eval_cases,
        reproduce_payload,
        grouped,
        eval_file=eval_file,
        schema_path=schema_path,
        prior_baselines=prior_baselines,
    )
    report_md = render_calibration_report_md(audit, reproduce_payload, prior_baselines)

    reports_dir.mkdir(parents=True, exist_ok=True)
    audit_path = reports_dir / "calibration_audit.json"
    report_md_path = reports_dir / "CALIBRATION_REPORT.md"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    report_md_path.write_text(report_md, encoding="utf-8")

    return {
        "benchmark_results_json": str(reproduce_res["json_path"]),
        "benchmark_table_md": str(reproduce_res["md_path"]),
        "calibration_audit_json": str(audit_path),
        "calibration_report_md": str(report_md_path),
        "audit": audit,
    }


def build_calibration_plan(
    *,
    eval_file: Path,
    predictions_dir: Path,
    reports_dir: Path,
    api_specs: list[ApiCalibrationSpec],
    modal_specs: list[ModalCalibrationSpec],
    gpu_override: str | None = DEFAULT_MODAL_GPU,
    max_model_len: int | None = None,
    fanout: str = "spawn",
    limit: int | None = None,
    volume_out_dir: str = DEFAULT_VOLUME_OUT_DIR,
) -> dict[str, Any]:
    """Build a JSON-serializable dry-run execution plan without invoking network or Modal."""
    effective_gpu = _validate_single_gpu_override(gpu_override)
    modal_plans: list[dict[str, Any]] = []
    for mspec in modal_specs:
        effective_max_len = max_model_len if max_model_len is not None else mspec.max_model_len
        resolved = resolve_model_specs(
            [mspec.model_override],
            gpu_override=effective_gpu,
            max_model_len_override=effective_max_len,
        )
        modal_plans.append(
            build_bench_plan(
                resolved,
                eval_cases_path=eval_file,
                out_dir=predictions_dir,
                prompt_mode=mspec.prompt_mode,
                stage=mspec.stage,
                temperature=mspec.temperature,
                max_tokens=mspec.max_tokens,
                use_structured_outputs=mspec.use_structured_outputs,
                fanout=fanout,
                limit=limit,
                volume_out_dir=volume_out_dir,
            )
        )

    return {
        "eval_file": str(eval_file),
        "predictions_dir": str(predictions_dir),
        "reports_dir": str(reports_dir),
        "volume_out_dir": volume_out_dir,
        "gpu_override": effective_gpu,
        "limit": limit,
        "api_runs": [s.to_dict(predictions_dir) for s in api_specs],
        "excluded_api_models": (
            []
            if any(s.provider == "gemini" for s in api_specs)
            else [
                {
                    "model_id": OPTIONAL_GEMINI_API_SPEC.model_id,
                    "reason": "HTTP 402 Payment Required (depleted credits); opt-in via --include-gemini",
                }
            ]
        ),
        "modal_stage_runs": modal_plans,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.eval.calibrate_eval_hard",
        description=(
            "Run and score closed-frontier API + post-trained 1.7B-8B Modal vLLM "
            "calibration evaluations on data/eval_hard/."
        ),
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=DEFAULT_EVAL_FILE,
        help="Path to eval_hard EvalCase JSONL file.",
    )
    parser.add_argument(
        "--predictions-dir",
        type=Path,
        default=DEFAULT_PREDICTIONS_DIR,
        help="Directory for ModelPredictionRecord JSONL files.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Output directory for benchmark and calibration reports.",
    )
    parser.add_argument(
        "--schema-path",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help="Path to published Draft 2020-12 KYCDecision JSON Schema.",
    )
    parser.add_argument(
        "--volume-out-dir",
        type=str,
        default=DEFAULT_VOLUME_OUT_DIR,
        help="Modal volume output directory for vLLM benchmark JSONLs.",
    )

    mode_group = parser.add_argument_group("execution modes")
    mode_group.add_argument(
        "--run-api",
        action="store_true",
        help="Run frontier + Together open-weight API calibration sweeps concurrently.",
    )
    mode_group.add_argument(
        "--run-modal",
        action="store_true",
        help="Run post-trained 1.7B-8B Modal vLLM calibration sweeps separately per stage.",
    )
    mode_group.add_argument(
        "--all",
        action="store_true",
        help="Run both --run-api and --run-modal (concurrently) then score.",
    )
    mode_group.add_argument(
        "--score-only",
        action="store_true",
        help="Only score existing prediction JSONLs and generate reports.",
    )
    mode_group.add_argument(
        "--check-config",
        "--dry-run",
        dest="dry_run",
        action="store_true",
        help="Print resolved API + Modal calibration plan and exit without calling APIs/Modal.",
    )

    parser.add_argument(
        "--concurrency",
        type=int,
        default=8,
        help="Max concurrent requests per API provider.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="HTTP request timeout in seconds for API runs.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="Max retries for transient HTTP 429/5xx API errors.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=True,
        help="Overwrite existing target API prediction files (default: enabled for clean sweeps).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume existing API prediction files instead of overwriting.",
    )
    parser.add_argument(
        "--retry-invalid",
        action="store_true",
        help="Drop schema-invalid records from existing API prediction files so they are retried.",
    )
    parser.add_argument(
        "--no-auto-retry-invalid",
        action="store_true",
        help="Disable automatic single retry pass for schema-invalid API responses.",
    )
    parser.add_argument(
        "--include-gemini",
        action="store_true",
        help="Include Gemini frontier model (disabled by default due to HTTP 402 depleted credits).",
    )
    parser.add_argument(
        "--gemini-model",
        type=str,
        default="gemini-4-neon",
        choices=("gemini-4-neon", "gemini-3.1-pro", "gemini-2.5-pro"),
        help="Gemini frontier model ID when --include-gemini is enabled.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of eval cases to run.",
    )
    parser.add_argument(
        "--gpu-override",
        type=str,
        default=DEFAULT_MODAL_GPU,
        help="Single-GPU Modal override for Modal runs (default: H200; never H200:4).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Optional vLLM max_model_len override for Modal runs.",
    )
    parser.add_argument(
        "--fanout",
        choices=("spawn", "map"),
        default="spawn",
        help="Modal parallel fanout strategy.",
    )
    parser.add_argument(
        "--api-models",
        nargs="+",
        default=None,
        help="Optional filter of API model names/IDs to run.",
    )
    parser.add_argument(
        "--modal-stages",
        nargs="+",
        default=None,
        help="Optional filter of Modal checkpoint stages/model IDs to run.",
    )
    return parser


async def _run_selected_jobs(
    *,
    do_api: bool,
    do_modal: bool,
    eval_file: Path,
    predictions_dir: Path,
    api_specs: list[ApiCalibrationSpec],
    modal_specs: list[ModalCalibrationSpec],
    concurrency: int,
    limit: int | None,
    overwrite: bool,
    retry_invalid: bool,
    auto_retry_invalid: bool,
    timeout_s: float,
    max_retries: int,
    gpu_override: str | None,
    max_model_len: int | None,
    fanout: str,
    volume_out_dir: str,
) -> dict[str, Any]:
    tasks: dict[str, Any] = {}
    if do_api:
        tasks["api"] = asyncio.create_task(
            run_api_calibration(
                eval_file=eval_file,
                predictions_dir=predictions_dir,
                api_specs=api_specs,
                concurrency=concurrency,
                limit=limit,
                overwrite=overwrite,
                retry_invalid=retry_invalid,
                auto_retry_invalid=auto_retry_invalid,
                timeout_s=timeout_s,
                max_retries=max_retries,
            )
        )
    if do_modal:
        tasks["modal"] = asyncio.create_task(
            asyncio.to_thread(
                run_modal_calibration,
                eval_file=eval_file,
                predictions_dir=predictions_dir,
                modal_specs=modal_specs,
                gpu_override=gpu_override,
                max_model_len=max_model_len,
                fanout=fanout,
                limit=limit,
                volume_out_dir=volume_out_dir,
            )
        )

    out: dict[str, Any] = {}
    if tasks:
        results = await asyncio.gather(*tasks.values())
        for key, res in zip(tasks.keys(), results, strict=True):
            out[key] = res
    return out


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    api_specs = _select_api_specs(
        args.api_models,
        gemini_model=args.gemini_model,
        include_gemini=args.include_gemini,
    )
    modal_specs = _select_modal_specs(args.modal_stages)

    if args.dry_run:
        plan = build_calibration_plan(
            eval_file=args.eval_file,
            predictions_dir=args.predictions_dir,
            reports_dir=args.reports_dir,
            api_specs=api_specs,
            modal_specs=modal_specs,
            gpu_override=args.gpu_override,
            max_model_len=args.max_model_len,
            fanout=args.fanout,
            limit=args.limit,
            volume_out_dir=args.volume_out_dir,
        )
        print(json.dumps(plan, indent=2))
        return 0

    do_api = bool(args.all or args.run_api)
    do_modal = bool(args.all or args.run_modal)
    if args.score_only and (do_api or do_modal):
        parser.error("--score-only cannot be combined with --run-api, --run-modal, or --all.")
    if not args.score_only and not do_api and not do_modal:
        # Default to scoring if no execution flag was supplied.
        args.score_only = True

    effective_overwrite = (not args.resume) and (not args.retry_invalid)
    exec_summary: dict[str, Any] = {}
    if do_api or do_modal:
        exec_summary = asyncio.run(
            _run_selected_jobs(
                do_api=do_api,
                do_modal=do_modal,
                eval_file=args.eval_file,
                predictions_dir=args.predictions_dir,
                api_specs=api_specs,
                modal_specs=modal_specs,
                concurrency=args.concurrency,
                limit=args.limit,
                overwrite=effective_overwrite,
                retry_invalid=args.retry_invalid,
                auto_retry_invalid=not args.no_auto_retry_invalid,
                timeout_s=args.timeout,
                max_retries=args.max_retries,
                gpu_override=args.gpu_override,
                max_model_len=args.max_model_len,
                fanout=args.fanout,
                volume_out_dir=args.volume_out_dir,
            )
        )
        api_errors = exec_summary.get("api", {}).get("errors", [])
        if api_errors:
            print(json.dumps({"api_errors": api_errors}, indent=2), file=sys.stderr)

    scored = score_and_report(
        eval_file=args.eval_file,
        predictions_dir=args.predictions_dir,
        reports_dir=args.reports_dir,
        schema_path=args.schema_path,
    )
    output_summary = {
        "execution": exec_summary,
        "reports": {
            "benchmark_results_json": scored["benchmark_results_json"],
            "benchmark_table_md": scored["benchmark_table_md"],
            "calibration_audit_json": scored["calibration_audit_json"],
            "calibration_report_md": scored["calibration_report_md"],
        },
        "summary": scored["audit"]["summary"],
        "gates": scored["audit"]["gates"],
    }
    print(json.dumps(output_summary, indent=2))
    if exec_summary.get("api", {}).get("errors"):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
