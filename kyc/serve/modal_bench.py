"""GPU-accelerated parallel Modal vLLM offline batch benchmark runner.

Runs HuggingFace open-weight models not hosted serverless on Together across
parallel Modal GPU containers using vLLM offline batch inference
(``enable_prefix_caching=True``, ``gpu_memory_utilization=0.92``, modern
``StructuredOutputsParams`` / XGrammar for non-thinking JSON schema runs —
no deprecated ``--guided-decoding-backend`` or ``guided_json``).

Deployment & authentication note:
    Running on Modal (``modal run kyc/serve/modal_bench.py`` or launching via
    this module's Python API) requires a Modal **API Token** (``ak-`` / ``as-``),
    NOT a Proxy Token (``wk-`` / ``ws-``).

All pure-Python config, GPU sizing, cost estimation, and record-formatting
helpers are importable locally without ``modal`` or ``vllm`` installed.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from kyc.bench.prompts import PROMPT_MODES, build_messages
from kyc.bench.runner import extract_reasoning_and_json, load_eval_cases
from kyc.schema import EvalCase, ModelPredictionRecord, load_json_schema

APP_NAME: Final[str] = "kyc-parallel-bench"
VOLUME_NAME: Final[str] = "kyc-take-home-vol"
VOLUME_MOUNT: Final[str] = "/vol/kyc"
MIN_VLLM_VERSION: Final[str] = "0.12.0"

ALLOWED_LICENSES: Final[frozenset[str]] = frozenset({"Apache-2.0", "MIT"})

# Approximate published Modal on-demand GPU hourly rates (USD/hour, single GPU).
# Used strictly for benchmark cost estimation alongside token/latency telemetry.
MODAL_GPU_HOURLY_USD: Final[dict[str, float]] = {
    "T4": 0.59,
    "L4": 0.80,
    "A10G": 1.10,
    "L40S": 1.95,
    "A100": 2.50,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "H100": 3.95,
    "H200": 4.54,
}

PUBLISHED_SCHEMA: Final[dict[str, Any]] = load_json_schema()


@dataclass(frozen=True)
class ModalModelSpec:
    """Configuration for a single HuggingFace model benchmarked on Modal vLLM."""

    model_id: str
    gpu: str
    parameters: str
    license: str
    max_model_len: int = 8192
    tensor_parallel_size: int = 1
    supports_thinking: bool = False
    notes: str = ""
    model_path: str | None = None

    @property
    def load_target(self) -> str:
        """Filesystem/volume checkpoint path override, or canonical ``model_id``."""
        return self.model_path or self.model_id

    @property
    def slug(self) -> str:
        """Filesystem-safe slug derived from ``model_id``."""
        return re.sub(r"[^a-zA-Z0-9._-]+", "__", self.model_id).strip("_")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "model_path": self.model_path,
            "load_target": self.load_target,
            "slug": self.slug,
            "gpu": self.gpu,
            "gpu_hourly_usd": round(gpu_hourly_rate_usd(self.gpu), 4),
            "parameters": self.parameters,
            "license": self.license,
            "max_model_len": self.max_model_len,
            "tensor_parallel_size": self.tensor_parallel_size,
            "supports_thinking": self.supports_thinking,
            "notes": self.notes,
        }


# Default 11-model open-weight ladder (100% Apache-2.0 / MIT).
DEFAULT_MODAL_MODELS: Final[tuple[ModalModelSpec, ...]] = (
    ModalModelSpec(
        model_id="Qwen/Qwen3-1.7B",
        gpu="L4",
        parameters="1.7B",
        license="Apache-2.0",
        max_model_len=8192,
        tensor_parallel_size=1,
        supports_thinking=True,
        notes="Small dense Qwen3 rung on L4 (24GB).",
    ),
    ModalModelSpec(
        model_id="Qwen/Qwen3-4B",
        gpu="L4",
        parameters="4B",
        license="Apache-2.0",
        max_model_len=8192,
        tensor_parallel_size=1,
        supports_thinking=True,
        notes="Primary Stage 2-4 training target baseline on L4 (24GB).",
    ),
    ModalModelSpec(
        model_id="Qwen/Qwen3-8B",
        gpu="A10G",
        parameters="8B",
        license="Apache-2.0",
        max_model_len=8192,
        tensor_parallel_size=1,
        supports_thinking=True,
        notes="Mid-size dense Qwen3 rung; fits A10G/L4 (24GB) or A100.",
    ),
    ModalModelSpec(
        model_id="Qwen/Qwen3-32B",
        gpu="A100-80GB",
        parameters="32B",
        license="Apache-2.0",
        max_model_len=8192,
        tensor_parallel_size=1,
        supports_thinking=True,
        notes="Large dense Qwen3 ceiling rung on A100-80GB or H100.",
    ),
    ModalModelSpec(
        model_id="Qwen/Qwen3.5-2B",
        gpu="L4",
        parameters="2B",
        license="Apache-2.0",
        max_model_len=8192,
        tensor_parallel_size=1,
        supports_thinking=True,
        notes="Compact Qwen3.5 rung on L4 (24GB).",
    ),
    ModalModelSpec(
        model_id="Qwen/Qwen3.5-4B",
        gpu="L4",
        parameters="4B",
        license="Apache-2.0",
        max_model_len=8192,
        tensor_parallel_size=1,
        supports_thinking=True,
        notes="4B Qwen3.5 rung on L4 (24GB).",
    ),
    ModalModelSpec(
        model_id="microsoft/Phi-4-mini-instruct",
        gpu="L4",
        parameters="3.8B",
        license="MIT",
        max_model_len=8192,
        tensor_parallel_size=1,
        supports_thinking=False,
        notes="MIT-licensed compact Phi-4-mini instruct rung on L4.",
    ),
    ModalModelSpec(
        model_id="mistralai/Ministral-3-3B-Instruct-2512",
        gpu="L4",
        parameters="~3.8B",
        license="Apache-2.0",
        max_model_len=8192,
        tensor_parallel_size=1,
        supports_thinking=False,
        notes="Apache-2.0 Ministral-3 3B instruct rung on L4.",
    ),
    ModalModelSpec(
        model_id="google/gemma-4-E2B-it",
        gpu="L4",
        parameters="~2.3B eff",
        license="Apache-2.0",
        max_model_len=8192,
        tensor_parallel_size=1,
        supports_thinking=True,
        notes="Gemma 4 E2B effective-parameter instruct rung on L4.",
    ),
    ModalModelSpec(
        model_id="google/gemma-4-E4B-it",
        gpu="A10G",
        parameters="~4.5B eff",
        license="Apache-2.0",
        max_model_len=8192,
        tensor_parallel_size=1,
        supports_thinking=True,
        notes="Gemma 4 E4B effective-parameter instruct rung on A10G/L40S.",
    ),
    ModalModelSpec(
        model_id="Qwen/Qwen4-35B-A3B",
        gpu="A100-80GB",
        parameters="35B-A3B",
        license="Apache-2.0",
        max_model_len=8192,
        tensor_parallel_size=1,
        supports_thinking=True,
        notes="Sparse MoE Qwen4 35B-A3B rung on A100-80GB or H100.",
    ),
)

_DEFAULT_MODELS_BY_ID: Final[dict[str, ModalModelSpec]] = {
    spec.model_id: spec for spec in DEFAULT_MODAL_MODELS
}


def parse_gpu_spec(gpu_spec: str) -> tuple[str, int]:
    """Parse Modal GPU spec like ``'H100'`` or ``'A100-80GB:2'`` into ``(gpu_type, count)``."""
    raw = gpu_spec.strip()
    if not raw:
        raise ValueError("GPU spec cannot be empty.")
    if ":" in raw:
        gpu_type, count_str = raw.rsplit(":", 1)
        gpu_type = gpu_type.strip().upper()
        try:
            count = int(count_str.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid GPU count in spec {gpu_spec!r}.") from exc
        if count < 1:
            raise ValueError(f"GPU count must be >= 1 in spec {gpu_spec!r}.")
    else:
        gpu_type = raw.upper()
        count = 1
    # Preserve canonical casing for lookup (e.g. A100-80GB, L40S, A10G).
    canonical = _canonicalize_gpu_name(gpu_type)
    return canonical, count


def _canonicalize_gpu_name(name: str) -> str:
    upper = name.strip().upper()
    for key in MODAL_GPU_HOURLY_USD:
        if key.upper() == upper:
            return key
    return upper


def gpu_hourly_rate_usd(gpu_spec: str) -> float:
    """Return estimated total hourly USD cost for a Modal GPU spec (including count)."""
    gpu_type, count = parse_gpu_spec(gpu_spec)
    if gpu_type not in MODAL_GPU_HOURLY_USD:
        raise ValueError(
            f"Unknown Modal GPU type {gpu_type!r}; expected one of {sorted(MODAL_GPU_HOURLY_USD)}."
        )
    return MODAL_GPU_HOURLY_USD[gpu_type] * count


def estimate_gpu_cost_usd(
    gpu_spec: str,
    runtime_seconds: float,
    *,
    gpu_count: int | None = None,
) -> float:
    """Estimate Modal GPU USD cost for ``runtime_seconds`` on ``gpu_spec``."""
    gpu_type, parsed_count = parse_gpu_spec(gpu_spec)
    if gpu_type not in MODAL_GPU_HOURLY_USD:
        raise ValueError(
            f"Unknown Modal GPU type {gpu_type!r}; expected one of {sorted(MODAL_GPU_HOURLY_USD)}."
        )
    effective_count = parsed_count if gpu_count is None else gpu_count
    if effective_count < 1:
        raise ValueError(f"gpu_count must be >= 1, got {effective_count}.")
    billable_seconds = max(0.0, runtime_seconds)
    cost = (billable_seconds / 3600.0) * MODAL_GPU_HOURLY_USD[gpu_type] * effective_count
    return round(cost, 8)


def _extract_param_count_b(model_id: str) -> float | None:
    """Heuristic extraction of total parameter count (in billions) from a model ID."""
    match = re.search(r"(?:^|[-_/])E?(\d+(?:\.\d+)?)B(?:$|[-_/])", model_id, re.IGNORECASE)
    if match:
        return float(match.group(1))
    return None


def recommend_gpu_for_model(
    model_id: str,
    params_hint_b: float | None = None,
) -> tuple[str, int]:
    """Recommend ``(gpu_spec, tensor_parallel_size)`` for bfloat16 vLLM inference."""
    if model_id in _DEFAULT_MODELS_BY_ID and params_hint_b is None:
        spec = _DEFAULT_MODELS_BY_ID[model_id]
        return spec.gpu, spec.tensor_parallel_size

    size_b = params_hint_b if params_hint_b is not None else _extract_param_count_b(model_id)
    if size_b is None:
        return "A10G", 1
    if size_b <= 4.5:
        return "L4", 1
    if size_b <= 10.0:
        return "A10G", 1
    if size_b <= 20.0:
        return "L40S", 1
    if size_b <= 40.0:
        return "A100-80GB", 1
    if size_b <= 80.0:
        return "H100:2", 2
    return "H100:4", 4


def _output_filename(slug: str, prompt_mode: str, stage: str = "baseline") -> str:
    """Build prediction JSONL filename, keeping ``baseline`` backward-compatible."""
    safe_stage = re.sub(r"[^a-zA-Z0-9._-]+", "_", stage).strip("_") or "baseline"
    if safe_stage == "baseline":
        return f"{slug}__{prompt_mode}.jsonl"
    return f"{slug}__{safe_stage}__{prompt_mode}.jsonl"


def resolve_model_specs(
    selected_ids: Sequence[str] | None = None,
    *,
    gpu_override: str | None = None,
    max_model_len_override: int | None = None,
) -> list[ModalModelSpec]:
    """Resolve model specs from defaults or custom HuggingFace model IDs.

    Entries in ``selected_ids`` may use ``canonical_model_id=/vol/kyc/.../merged``
    syntax to load weights from a local/volume checkpoint while preserving canonical
    ``model_id`` metadata, lineage, and output slug.
    """
    if selected_ids:
        specs: list[ModalModelSpec] = []
        for raw_id in selected_ids:
            entry = raw_id.strip()
            if not entry:
                continue
            model_path: str | None = None
            if "=" in entry:
                left, right = entry.split("=", 1)
                model_id = left.strip()
                model_path = right.strip()
                if not model_id or not model_path:
                    raise ValueError(
                        f"Invalid model=path override {entry!r}; expected 'canonical_model_id=/path/to/model'."
                    )
            else:
                model_id = entry
            if model_id in _DEFAULT_MODELS_BY_ID:
                base = _DEFAULT_MODELS_BY_ID[model_id]
                gpu = gpu_override or base.gpu
                _, tp = parse_gpu_spec(gpu)
                specs.append(
                    ModalModelSpec(
                        model_id=base.model_id,
                        gpu=gpu,
                        parameters=base.parameters,
                        license=base.license,
                        max_model_len=max_model_len_override or base.max_model_len,
                        tensor_parallel_size=tp if gpu_override else base.tensor_parallel_size,
                        supports_thinking=base.supports_thinking,
                        notes=base.notes,
                        model_path=model_path,
                    )
                )
            else:
                rec_gpu, rec_tp = recommend_gpu_for_model(model_id)
                gpu = gpu_override or rec_gpu
                _, tp = parse_gpu_spec(gpu)
                size_b = _extract_param_count_b(model_id)
                specs.append(
                    ModalModelSpec(
                        model_id=model_id,
                        gpu=gpu,
                        parameters=f"{size_b:g}B" if size_b is not None else "unknown",
                        license="custom",
                        max_model_len=max_model_len_override or 8192,
                        tensor_parallel_size=tp if gpu_override else rec_tp,
                        supports_thinking="qwen3" in model_id.lower() or "qwen4" in model_id.lower(),
                        notes="Custom HF model ID resolved heuristically.",
                        model_path=model_path,
                    )
                )
        if not specs:
            raise ValueError("No valid model IDs provided.")
        return specs

    resolved: list[ModalModelSpec] = []
    for base in DEFAULT_MODAL_MODELS:
        gpu = gpu_override or base.gpu
        _, tp = parse_gpu_spec(gpu)
        resolved.append(
            ModalModelSpec(
                model_id=base.model_id,
                gpu=gpu,
                parameters=base.parameters,
                license=base.license,
                max_model_len=max_model_len_override or base.max_model_len,
                tensor_parallel_size=tp if gpu_override else base.tensor_parallel_size,
                supports_thinking=base.supports_thinking,
                notes=base.notes,
            )
        )
    return resolved


def build_vllm_engine_kwargs(
    spec: ModalModelSpec,
    *,
    max_model_len: int | None = None,
    gpu_memory_utilization: float = 0.92,
    enable_prefix_caching: bool = True,
    dtype: str = "bfloat16",
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Build kwargs for vLLM offline batch ``LLM(...)`` without deprecated options."""
    if not (0.1 <= gpu_memory_utilization <= 0.98):
        raise ValueError(
            f"gpu_memory_utilization must be in [0.1, 0.98], got {gpu_memory_utilization}."
        )
    resolved_len = max_model_len if max_model_len is not None else spec.max_model_len
    if resolved_len < 512:
        raise ValueError(f"max_model_len must be >= 512, got {resolved_len}.")
    if spec.tensor_parallel_size < 1:
        raise ValueError(
            f"tensor_parallel_size must be >= 1, got {spec.tensor_parallel_size}."
        )

    return {
        "model": spec.load_target,
        "dtype": dtype,
        "enable_prefix_caching": bool(enable_prefix_caching),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "tensor_parallel_size": int(spec.tensor_parallel_size),
        "max_model_len": int(resolved_len),
        "trust_remote_code": bool(trust_remote_code),
    }


def build_sampling_params_kwargs(
    *,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    use_structured_outputs: bool = True,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build pure-Python kwargs describing vLLM ``SamplingParams`` configuration.

    When ``use_structured_outputs=True`` (intended for non-thinking runs), attaches
    ``structured_outputs`` payload compatible with vLLM's ``StructuredOutputsParams``
    (XGrammar backend) — never deprecated ``guided_json``.
    """
    if max_tokens < 1:
        raise ValueError(f"max_tokens must be >= 1, got {max_tokens}.")
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0.0, got {temperature}.")

    kwargs: dict[str, Any] = {
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    if temperature > 0.0:
        kwargs["top_p"] = 0.95
    if use_structured_outputs:
        target_schema = PUBLISHED_SCHEMA if schema is None else schema
        kwargs["structured_outputs"] = {"json": target_schema}
    return kwargs


def format_prediction_record(
    *,
    case_id: str,
    model_id: str,
    raw_response: str,
    prompt_mode: str,
    stage: str = "baseline",
    parameters: str | None = None,
    latency_ms: float = 0.0,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: float = 0.0,
    reasoning_content: str | None = None,
    error_override: str | None = None,
) -> ModelPredictionRecord:
    """Format a vLLM completion into a validated ``ModelPredictionRecord``."""
    trace, parsed, schema_valid, val_err = extract_reasoning_and_json(
        raw_response,
        reasoning_content=reasoning_content,
    )
    return ModelPredictionRecord(
        case_id=case_id,
        model_id=model_id,
        stage=stage,
        prompt_mode=prompt_mode,
        raw_response=raw_response,
        reasoning_trace=trace,
        parsed_output=parsed,
        schema_valid=schema_valid,
        latency_ms=round(max(0.0, latency_ms), 3),
        input_tokens=max(0, int(input_tokens)),
        output_tokens=max(0, int(output_tokens)),
        cost_usd=round(max(0.0, cost_usd), 8),
        error=error_override if error_override is not None else val_err,
        parameters=parameters,
    )


def build_bench_plan(
    specs: Sequence[ModalModelSpec],
    *,
    eval_cases_path: Path,
    out_dir: Path,
    prompt_mode: str = "best_prompt",
    stage: str = "baseline",
    temperature: float = 0.0,
    max_tokens: int = 2048,
    use_structured_outputs: bool | None = None,
    fanout: str = "spawn",
    limit: int | None = None,
    volume_out_dir: str = f"{VOLUME_MOUNT}/bench_outputs",
) -> dict[str, Any]:
    """Build a JSON-serializable execution plan for parallel Modal vLLM benchmarking."""
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(
            f"Unsupported prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}."
        )
    if fanout not in {"spawn", "map"}:
        raise ValueError(f"Unsupported fanout strategy {fanout!r}; expected 'spawn' or 'map'.")

    structured = (
        (prompt_mode != "checklist_reasoning")
        if use_structured_outputs is None
        else bool(use_structured_outputs)
    )
    models_plan: list[dict[str, Any]] = []
    total_hourly_usd = 0.0
    for spec in specs:
        entry = spec.to_dict()
        filename = _output_filename(spec.slug, prompt_mode, stage)
        entry["engine_kwargs"] = build_vllm_engine_kwargs(spec)
        entry["out_path"] = str(out_dir / filename)
        entry["volume_out_path"] = f"{volume_out_dir}/{filename}"
        total_hourly_usd += entry["gpu_hourly_usd"]
        models_plan.append(entry)

    # Estimate typical wall-clock runtime (~3 min per container in parallel vs serial sum).
    est_parallel_minutes = 3.5 if specs else 0.0
    est_total_cost_usd = round((est_parallel_minutes / 60.0) * total_hourly_usd, 4)

    return {
        "app_name": APP_NAME,
        "volume_name": VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
        "min_vllm_version": MIN_VLLM_VERSION,
        "eval_cases": str(eval_cases_path),
        "limit": limit,
        "out_dir": str(out_dir),
        "volume_out_dir": volume_out_dir,
        "stage": stage,
        "prompt_mode": prompt_mode,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "use_structured_outputs": structured,
        "structured_outputs_backend": "xgrammar (StructuredOutputsParams)" if structured else None,
        "fanout_strategy": fanout,
        "num_models": len(specs),
        "all_default_licenses_permissive": all(
            spec.license in ALLOWED_LICENSES for spec in specs if spec.license != "custom"
        ),
        "combined_hourly_gpu_usd": round(total_hourly_usd, 4),
        "estimated_parallel_wall_minutes": est_parallel_minutes,
        "estimated_batch_cost_usd": est_total_cost_usd,
        "models": models_plan,
        "modal_installed": modal is not None,
        "auth_note": (
            "Modal execution requires an API Token (ak-/as-), NOT a Proxy Token (wk-/ws-)."
        ),
    }


def _write_records_jsonl(path: Path, records: Sequence[ModelPredictionRecord | dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            payload = rec.model_dump(mode="json") if isinstance(rec, ModelPredictionRecord) else rec
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _render_chat_prompt(tokenizer: Any, messages: list[dict[str, str]], enable_thinking: bool) -> str:
    """Apply tokenizer chat template, passing ``enable_thinking`` only if supported."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _execute_vllm_batch(
    spec_dict: dict[str, Any],
    cases_payload: list[dict[str, Any]],
    *,
    prompt_mode: str,
    stage: str,
    temperature: float,
    max_tokens: int,
    use_structured_outputs: bool,
    volume_out_path: str | None = None,
) -> dict[str, Any]:
    """Run offline batch vLLM inference for one model (GPU container entrypoint)."""
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams

    spec = ModalModelSpec(
        model_id=spec_dict["model_id"],
        gpu=spec_dict["gpu"],
        parameters=spec_dict["parameters"],
        license=spec_dict["license"],
        max_model_len=int(spec_dict["max_model_len"]),
        tensor_parallel_size=int(spec_dict["tensor_parallel_size"]),
        supports_thinking=bool(spec_dict.get("supports_thinking", False)),
        notes=str(spec_dict.get("notes", "")),
        model_path=spec_dict.get("model_path"),
    )

    engine_kwargs = build_vllm_engine_kwargs(spec)
    sp_kwargs = build_sampling_params_kwargs(
        temperature=temperature,
        max_tokens=max_tokens,
        use_structured_outputs=use_structured_outputs,
        schema=PUBLISHED_SCHEMA,
    )
    if "structured_outputs" in sp_kwargs:
        sp_kwargs["structured_outputs"] = StructuredOutputsParams(
            json=sp_kwargs["structured_outputs"]["json"]
        )
    sampling_params = SamplingParams(**sp_kwargs)

    tokenizer = AutoTokenizer.from_pretrained(spec.load_target, use_fast=True)
    enable_thinking = prompt_mode == "checklist_reasoning"

    cases = [EvalCase.model_validate(item) for item in cases_payload]
    prompts = [
        _render_chat_prompt(
            tokenizer,
            build_messages(case.packet_text, prompt_mode=prompt_mode),
            enable_thinking=enable_thinking,
        )
        for case in cases
    ]

    load_t0 = time.perf_counter()
    llm = LLM(**engine_kwargs)
    load_seconds = time.perf_counter() - load_t0

    gen_t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params)
    gen_seconds = time.perf_counter() - gen_t0

    n_cases = max(1, len(cases))
    total_runtime_s = load_seconds + gen_seconds
    total_cost_usd = estimate_gpu_cost_usd(spec.gpu, total_runtime_s)
    per_case_latency_ms = (gen_seconds * 1000.0) / n_cases
    per_case_cost_usd = total_cost_usd / n_cases

    records: list[dict[str, Any]] = []
    valid_count = 0
    for case, req_out in zip(cases, outputs, strict=True):
        completion = req_out.outputs[0]
        raw_text = completion.text or ""
        in_tok = len(req_out.prompt_token_ids or ())
        out_tok = len(completion.token_ids or ())
        rec = format_prediction_record(
            case_id=case.case_id,
            model_id=spec.model_id,
            raw_response=raw_text,
            prompt_mode=prompt_mode,
            stage=stage,
            parameters=spec.parameters,
            latency_ms=per_case_latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost_usd=per_case_cost_usd,
        )
        if rec.schema_valid:
            valid_count += 1
        records.append(rec.model_dump(mode="json"))

    if volume_out_path:
        _write_records_jsonl(Path(volume_out_path), records)

    return {
        "model_id": spec.model_id,
        "load_target": spec.load_target,
        "slug": spec.slug,
        "gpu": spec.gpu,
        "num_cases": len(cases),
        "schema_valid_count": valid_count,
        "schema_valid_rate": round(valid_count / n_cases, 4),
        "load_seconds": round(load_seconds, 2),
        "gen_seconds": round(gen_seconds, 2),
        "total_runtime_seconds": round(total_runtime_s, 2),
        "estimated_cost_usd": total_cost_usd,
        "volume_out_path": volume_out_path,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Modal app definition (guarded so CPU-only environments import cleanly)
# ---------------------------------------------------------------------------

try:
    import modal  # type: ignore[import-not-found]
except ImportError:
    modal = None


if modal is not None:
    bench_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    bench_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            f"vllm>={MIN_VLLM_VERSION}",
            "xgrammar>=0.1.18",
            "transformers>=4.48",
            "pydantic>=2.7",
            "jsonschema>=4.20",
            "httpx>=0.27",
        )
        .add_local_python_source("kyc")
    )
    app = modal.App(name=APP_NAME, image=bench_image)

    @app.function(
        gpu="L4",
        volumes={VOLUME_MOUNT: bench_volume},
        timeout=3600,
    )
    def run_single_model_bench(
        spec_dict: dict[str, Any],
        cases_payload: list[dict[str, Any]],
        prompt_mode: str,
        stage: str,
        temperature: float,
        max_tokens: int,
        use_structured_outputs: bool,
        volume_out_path: str | None = None,
    ) -> dict[str, Any]:
        """Modal GPU worker executing offline batch vLLM inference for one model."""
        load_target = spec_dict.get("model_path") or spec_dict["model_id"]
        if isinstance(load_target, str) and load_target.startswith(VOLUME_MOUNT):
            bench_volume.reload()
        result = _execute_vllm_batch(
            spec_dict,
            cases_payload,
            prompt_mode=prompt_mode,
            stage=stage,
            temperature=temperature,
            max_tokens=max_tokens,
            use_structured_outputs=use_structured_outputs,
            volume_out_path=volume_out_path,
        )
        if volume_out_path:
            bench_volume.commit()
        return result


def run_parallel_benchmark(
    specs: Sequence[ModalModelSpec],
    cases: Sequence[EvalCase],
    *,
    out_dir: Path,
    prompt_mode: str = "best_prompt",
    stage: str = "baseline",
    temperature: float = 0.0,
    max_tokens: int = 2048,
    use_structured_outputs: bool | None = None,
    fanout: str = "spawn",
    volume_out_dir: str = f"{VOLUME_MOUNT}/bench_outputs",
) -> list[dict[str, Any]]:
    """Fan out offline vLLM batch jobs across parallel Modal GPU containers.

    Uses ``.spawn()`` by default so heterogeneous GPUs (L4 / A10G / A100-80GB / H100)
    run simultaneously. Supports ``fanout="map"`` for homogeneous GPU batches.
    """
    if modal is None:
        raise RuntimeError(
            "Modal is not installed in this environment. Install `modal` and configure "
            "an API Token (ak-/as-) — NOT a Proxy Token (wk-/ws-)."
        )

    structured = (
        (prompt_mode != "checklist_reasoning")
        if use_structured_outputs is None
        else bool(use_structured_outputs)
    )
    cases_payload = [case.model_dump(mode="json") for case in cases]
    out_dir.mkdir(parents=True, exist_ok=True)

    with app.run():
        if fanout == "map":
            gpu_groups: dict[str, list[ModalModelSpec]] = {}
            for spec in specs:
                gpu_groups.setdefault(spec.gpu, []).append(spec)
            results: list[dict[str, Any]] = []
            for gpu, group in gpu_groups.items():
                worker = run_single_model_bench.with_options(gpu=gpu)
                vol_paths = [
                    f"{volume_out_dir}/{_output_filename(s.slug, prompt_mode, stage)}"
                    for s in group
                ]
                mapped = worker.map(
                    [s.to_dict() for s in group],
                    [cases_payload] * len(group),
                    [prompt_mode] * len(group),
                    [stage] * len(group),
                    [temperature] * len(group),
                    [max_tokens] * len(group),
                    [structured] * len(group),
                    vol_paths,
                )
                results.extend(mapped)
        else:
            handles = []
            for spec in specs:
                worker = run_single_model_bench.with_options(gpu=spec.gpu)
                vol_path = f"{volume_out_dir}/{_output_filename(spec.slug, prompt_mode, stage)}"
                handle = worker.spawn(
                    spec.to_dict(),
                    cases_payload,
                    prompt_mode,
                    stage,
                    temperature,
                    max_tokens,
                    structured,
                    vol_path,
                )
                handles.append((spec, handle))
            results = [handle.get() for _, handle in handles]

    summaries: list[dict[str, Any]] = []
    for res in results:
        records = res.pop("records", [])
        local_path = out_dir / _output_filename(res["slug"], prompt_mode, stage)
        _write_records_jsonl(local_path, records)
        res["local_out_path"] = str(local_path)
        summaries.append(res)
    return summaries


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.serve.modal_bench",
        description=(
            "Parallel Modal GPU vLLM offline batch benchmark runner for open-weight KYC models."
        ),
    )
    parser.add_argument(
        "--models",
        type=str,
        default=None,
        help="Comma-separated HF model IDs (defaults to 11-model Apache-2.0/MIT ladder).",
    )
    parser.add_argument(
        "--eval-cases",
        type=Path,
        default=Path("data/eval/eval_cases.jsonl"),
        help="Path to EvalCase JSONL dataset.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/modal_bench"),
        help="Local directory to write ModelPredictionRecord JSONLs.",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=PROMPT_MODES,
        default="best_prompt",
        help="Prompt rubric mode.",
    )
    parser.add_argument("--stage", type=str, default="baseline", help="Record stage label.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max output tokens.")
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Optional override for vLLM max_model_len.",
    )
    parser.add_argument(
        "--gpu-override",
        type=str,
        default=None,
        help="Optional GPU override for all selected models (e.g. H100 or A100-80GB).",
    )
    struct_group = parser.add_mutually_exclusive_group()
    struct_group.add_argument(
        "--structured-outputs",
        action="store_true",
        help="Force vLLM StructuredOutputsParams (XGrammar) JSON schema mode.",
    )
    struct_group.add_argument(
        "--no-structured-outputs",
        action="store_true",
        help="Disable StructuredOutputsParams JSON schema enforcement.",
    )
    parser.add_argument(
        "--fanout",
        choices=("spawn", "map"),
        default="spawn",
        help="Modal parallel fan-out strategy.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of eval cases to run.",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Print resolved parallel benchmark plan JSON and exit without calling Modal.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Alias for --check-config.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    selected_ids = (
        [item.strip() for item in args.models.split(",") if item.strip()]
        if args.models
        else None
    )
    specs = resolve_model_specs(
        selected_ids,
        gpu_override=args.gpu_override,
        max_model_len_override=args.max_model_len,
    )
    structured_override: bool | None = None
    if args.structured_outputs:
        structured_override = True
    elif args.no_structured_outputs:
        structured_override = False

    if args.check_config or args.dry_run:
        plan = build_bench_plan(
            specs,
            eval_cases_path=args.eval_cases,
            out_dir=args.out_dir,
            prompt_mode=args.prompt_mode,
            stage=args.stage,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            use_structured_outputs=structured_override,
            fanout=args.fanout,
            limit=args.limit,
        )
        print(json.dumps(plan, indent=2))
        return 0

    cases = load_eval_cases(args.eval_cases, limit=args.limit)
    summaries = run_parallel_benchmark(
        specs,
        cases,
        out_dir=args.out_dir,
        prompt_mode=args.prompt_mode,
        stage=args.stage,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        use_structured_outputs=structured_override,
        fanout=args.fanout,
    )
    print(json.dumps({"summaries": summaries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
