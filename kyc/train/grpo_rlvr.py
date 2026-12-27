"""Stage 4 GRPO RLVR training script supporting Direct RL and Warm-Started RL.

Ablation branches (mirroring the Base Labs / Baseten recipe):
- **Direct RL**: omit ``--init-model-path`` to run GRPO directly from ``--base-model``
  (e.g. raw base model or Stage 2 DAPT model).
- **Warm-started RL**: pass ``--init-model-path`` pointing to a Stage 3 SFT/DPO
  merged checkpoint or LoRA adapter directory (auto-detected via ``adapter_config.json``).

Wires directly to ``kyc.rl.rewards.make_grpo_reward_fn``. All heavy GPU imports
stay lazy inside ``_run_grpo`` so ``--help`` and ``--dry-run`` work cleanly on CPU.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from kyc.train.dapt_lora import build_modal_commit_callback

_CKPT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")


def resolve_resume_checkpoint(out_dir: Path, spec: str | None) -> str | None:
    """Resolve ``--resume-from-checkpoint`` (``None`` / ``'auto'`` / explicit path)."""
    if spec is None:
        return None
    stripped = spec.strip()
    if not stripped or stripped.lower() == "none":
        return None
    if stripped.lower() == "auto":
        if not out_dir.is_dir():
            return None
        candidates: list[tuple[int, Path]] = []
        for entry in out_dir.iterdir():
            if not entry.is_dir():
                continue
            match = _CKPT_DIR_RE.match(entry.name)
            if match:
                candidates.append((int(match.group(1)), entry))
        if not candidates:
            return None
        _, best_dir = max(candidates, key=lambda item: item[0])
        return str(best_dir)
    return stripped

LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

QWEN35_TEXT_LORA_TARGET_MODULES: tuple[str, ...] = (
    *LORA_TARGET_MODULES,
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
)


def inspect_grpo_prompts(path: Path) -> int:
    """Validate GRPO prompt JSONL rows contain ``prompt`` and ``case_id``."""
    if not path.is_file():
        raise FileNotFoundError(f"GRPO prompt dataset not found: {path}")
    count = 0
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
            if "prompt" not in obj or "case_id" not in obj:
                raise ValueError(
                    f"GRPO row {line_no} in {path} must contain 'prompt' and 'case_id'."
                )
            count += 1
    if count == 0:
        raise ValueError(f"GRPO prompt dataset {path} contains zero records.")
    return count


def _count_params(model: Any) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return int(trainable), int(total)


def _estimate_gpu_cost(runtime_seconds: float, hourly_rate_usd: float) -> float:
    return round((max(0.0, runtime_seconds) / 3600.0) * max(0.0, hourly_rate_usd), 6)


def _classify_init_model(init_model_path: Path | None) -> tuple[str, str]:
    """Return ``(ablation_branch, init_model_kind)``."""
    if init_model_path is None:
        return "direct_rl", "base_model"
    if not init_model_path.exists():
        raise FileNotFoundError(f"--init-model-path does not exist: {init_model_path}")
    if (init_model_path / "adapter_config.json").is_file():
        return "warm_start_rl", "lora_adapter"
    return "warm_start_rl", "merged_model"


def build_grpo_config(args: argparse.Namespace) -> dict[str, Any]:
    """Validate CLI args/data and return a reproducible Stage 4 GRPO config dict."""
    num_prompts = inspect_grpo_prompts(args.data)
    ablation_branch, init_kind = _classify_init_model(args.init_model_path)
    if args.eval_cases is not None and not args.eval_cases.is_file():
        raise FileNotFoundError(f"--eval-cases file not found: {args.eval_cases}")
    if args.lr <= 0 or args.epochs <= 0:
        raise ValueError("--lr and --epochs must be positive.")
    if args.beta < 0:
        raise ValueError(f"--beta must be non-negative, got {args.beta}.")
    if args.mode == "lora" and args.lora_r <= 0:
        raise ValueError(f"--lora-r must be positive in lora mode, got {args.lora_r}.")
    if args.batch_size <= 0 or args.grad_accum <= 0:
        raise ValueError("--batch-size and --grad-accum must be positive.")
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    effective_batch = args.batch_size * args.grad_accum * world_size
    if effective_batch % args.num_generations != 0:
        raise ValueError(
            f"(world_size * batch_size * grad_accum) must be divisible by num_generations: "
            f"({world_size} * {args.batch_size} * {args.grad_accum}) % {args.num_generations} != 0."
        )
    if getattr(args, "logprob_chunk_size", 256) < 0:
        raise ValueError(f"--logprob-chunk-size must be >= 0, got {args.logprob_chunk_size}.")
    if args.vllm_gpu_memory_utilization <= 0.0 or args.vllm_gpu_memory_utilization > 1.0:
        raise ValueError(
            f"--vllm-gpu-memory-utilization must be in (0, 1], got {args.vllm_gpu_memory_utilization}."
        )
    if args.vllm_server_port < 1 or args.vllm_server_port > 65535:
        raise ValueError(f"--vllm-server-port must be in [1, 65535], got {args.vllm_server_port}.")
    if args.save_steps < 0:
        raise ValueError(f"--save-steps must be >= 0, got {args.save_steps}.")
    if args.save_total_limit < 1:
        raise ValueError(f"--save-total-limit must be >= 1, got {args.save_total_limit}.")
    if args.epsilon_high is not None and args.epsilon_high <= 0:
        raise ValueError(f"--epsilon-high must be positive, got {args.epsilon_high}.")
    if args.max_grad_norm <= 0:
        raise ValueError(f"--max-grad-norm must be positive, got {args.max_grad_norm}.")
    if args.tis_cap <= 0:
        raise ValueError(f"--tis-cap must be positive, got {args.tis_cap}.")
    if args.cds_po_eta < 0.0 or args.cds_po_eta > 0.35:
        raise ValueError(f"--cds-po-eta must be in [0.0, 0.35], got {args.cds_po_eta}.")
    if args.cds_po_gamma < 0.0 or args.cds_po_gamma > 1.0:
        raise ValueError(f"--cds-po-gamma must be in [0.0, 1.0], got {args.cds_po_gamma}.")
    if args.cctpo_margin_weight < 0.0 or args.cctpo_inv_weight < 0.0:
        raise ValueError("--cctpo-margin-weight and --cctpo-inv-weight must be non-negative.")
    if args.warmup_ratio < 0 or args.warmup_ratio >= 1.0:
        raise ValueError(f"--warmup-ratio must be in [0, 1), got {args.warmup_ratio}.")

    prompts_per_step = max(1, effective_batch // args.num_generations)
    steps_per_epoch = max(1, (num_prompts + prompts_per_step - 1) // prompts_per_step)
    return {
        "stage": "stage4_grpo_rlvr",
        "ablation_branch": ablation_branch,
        "init_model_kind": init_kind,
        "base_model": args.base_model,
        "init_model_path": str(args.init_model_path) if args.init_model_path else None,
        "data": str(args.data),
        "num_prompts": num_prompts,
        "eval_cases": str(args.eval_cases) if args.eval_cases else None,
        "out_dir": str(args.out_dir),
        "mode": args.mode,
        "reward_preset": args.reward_preset,
        "require_think": bool(args.require_think),
        "num_generations": args.num_generations,
        "use_vllm_colocate": bool(args.use_vllm_colocate),
        "vllm_mode": args.vllm_mode,
        "vllm_server_host": args.vllm_server_host,
        "vllm_server_port": int(args.vllm_server_port),
        "vllm_gpu_memory_utilization": float(args.vllm_gpu_memory_utilization),
        "vllm_enable_prefix_caching": bool(getattr(args, "vllm_enable_prefix_caching", True)),
        "vllm_kv_cache_dtype": str(getattr(args, "vllm_kv_cache_dtype", "auto")),
        "gradient_checkpointing": bool(getattr(args, "gradient_checkpointing", True)),
        "logprob_chunk_size": int(getattr(args, "logprob_chunk_size", 256)),
        "use_liger_loss": bool(getattr(args, "use_liger_loss", False)),
        "debug_samples": bool(getattr(args, "debug_samples", False) or os.environ.get("KYC_GRPO_DEBUG_SAMPLES") == "1"),
        "world_size": world_size,
        "use_gdpo": bool(args.use_gdpo),
        "filter_zero_std_groups": bool(args.filter_zero_std_groups),
        "loss_type": args.loss_type,
        "scale_rewards": bool(args.scale_rewards),
        "epsilon_high": args.epsilon_high,
        "max_grad_norm": float(args.max_grad_norm),
        "use_tis": bool(args.use_tis),
        "tis_cap": float(args.tis_cap),
        "use_cds_po": bool(args.use_cds_po),
        "cds_po_eta": float(args.cds_po_eta),
        "cds_po_gamma": float(args.cds_po_gamma),
        "use_cctpo": bool(args.use_cctpo),
        "cctpo_margin_weight": float(args.cctpo_margin_weight),
        "cctpo_inv_weight": float(args.cctpo_inv_weight),
        "mask_truncated_completions": bool(args.mask_truncated_completions),
        "warmup_ratio": float(args.warmup_ratio),
        "lr_scheduler_type": args.lr_scheduler_type,
        "lora_r": args.lora_r if args.mode == "lora" else None,
        "lora_alpha": args.lora_alpha if args.mode == "lora" else None,
        "lr": args.lr,
        "beta": args.beta,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "prompts_per_step": prompts_per_step,
        "max_prompt_len": args.max_prompt_len,
        "max_completion_len": args.max_completion_len,
        "temperature": args.temperature,
        "bf16": bool(args.bf16),
        "merge": bool(args.merge),
        "save_steps": int(args.save_steps),
        "save_total_limit": int(args.save_total_limit),
        "resume_from_checkpoint": args.resume_from_checkpoint,
        "seed": args.seed,
        "gpu_hourly_usd": args.gpu_hourly_usd,
        "estimated_total_steps": (
            args.max_steps
            if args.max_steps > 0
            else max(1, int(round(steps_per_epoch * args.epochs)))
        ),
    }


def _build_reward_fn(cfg: dict[str, Any]) -> Any:
    """Instantiate ``kyc.rl.rewards.make_grpo_reward_fn`` with the selected preset."""
    from kyc.rl.rewards import make_grpo_reward_fn
    from kyc.train.data_prep import load_eval_case_map

    if not cfg.get("eval_cases"):
        raise ValueError(
            "--eval-cases is required when running GRPO training so make_grpo_reward_fn can build case_lookup."
        )
    case_lookup = load_eval_case_map(Path(cfg["eval_cases"]))
    preset = cfg.get("reward_preset", "full")
    return make_grpo_reward_fn(
        case_lookup,
        require_think=bool(cfg["require_think"]),
        preset=preset,
    )


def _build_gdpo_reward_fns(cfg: dict[str, Any]) -> list[Any]:
    """Instantiate the 4 decoupled GDPO reward callables."""
    from kyc.rl.rewards import make_gdpo_reward_fns
    from kyc.train.data_prep import load_eval_case_map

    if not cfg.get("eval_cases"):
        raise ValueError(
            "--eval-cases is required when running GRPO training so make_gdpo_reward_fns can build case_lookup."
        )
    case_lookup = load_eval_case_map(Path(cfg["eval_cases"]))
    preset = cfg.get("reward_preset", "hillclimb")
    return list(
        make_gdpo_reward_fns(
            case_lookup,
            require_think=bool(cfg["require_think"]),
            preset=preset,
        )
    )


def _filter_kwargs(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter kwargs against ``cls.__init__`` signature for TRL cross-version safety."""
    sig = inspect.signature(cls.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _check_vllm_colocate_available(grpo_config_cls: type) -> tuple[bool, str | None]:
    """Return ``(available, reason_if_unavailable)`` for TRL colocated vLLM."""
    sig = inspect.signature(grpo_config_cls.__init__)
    if "use_vllm" not in sig.parameters:
        return False, "installed TRL GRPOConfig does not expose use_vllm"
    try:
        import importlib.util

        if importlib.util.find_spec("vllm") is None:
            return False, "vllm package is not installed"
    except Exception as exc:  # pragma: no cover - defensive
        return False, f"vllm availability check failed: {exc}"
    return True, None


def load_grpo_rows(path: str | Path) -> list[dict[str, Any]]:
    """Load GRPO prompt JSONL with a uniform schema to prevent HF Arrow CastError."""
    raw_objs: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            raw_objs.append(json.loads(line))

    has_twin_cols = any(
        ("twin_pair_id" in obj or "twin_role" in obj) for obj in raw_objs
    )
    rows: list[dict[str, Any]] = []
    for obj in raw_objs:
        row: dict[str, Any] = {
            "prompt": obj["prompt"],
            "case_id": str(obj["case_id"]),
            "stratum": str(obj.get("stratum", "")),
            "is_adversarial": bool(obj.get("is_adversarial", False)),
            "prompt_mode": str(obj.get("prompt_mode", "")),
            "oversample_copy": int(obj.get("oversample_copy", 0)),
        }
        if has_twin_cols:
            row["twin_pair_id"] = str(obj.get("twin_pair_id") or "")
            row["twin_role"] = str(obj.get("twin_role") or "")
            row["twin_stratum"] = str(obj.get("twin_stratum") or "")
            row["flipped_leaves"] = [str(x) for x in (obj.get("flipped_leaves") or [])]
            row["invariant_leaves"] = [str(x) for x in (obj.get("invariant_leaves") or [])]
        rows.append(row)
    return rows


def shuffle_preserving_twin_units(
    rows: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Shuffle rows while keeping adjacent ``(base, cf)`` twin pairs atomic."""
    units: list[list[dict[str, Any]]] = []
    idx = 0
    n = len(rows)
    while idx < n:
        cur = rows[idx]
        pid = str(cur.get("twin_pair_id") or "")
        if (
            pid
            and idx + 1 < n
            and str(rows[idx + 1].get("twin_pair_id") or "") == pid
        ):
            units.append([cur, rows[idx + 1]])
            idx += 2
        else:
            units.append([cur])
            idx += 1
    random.Random(seed).shuffle(units)
    return [row for unit in units for row in unit]


def _extract_dag_leaf_values(
    completion_text: str,
) -> dict[str, Any]:
    """Extract canonical leaf values for CCTPO flipped-leaf comparison."""
    from kyc.eval.metrics import extract_json_object

    obj, _ = extract_json_object(completion_text, strip_think=True)
    if not isinstance(obj, dict):
        return {}
    vals: dict[str, Any] = {}
    if "decision" in obj:
        vals["decision"] = str(obj.get("decision") or "").strip().lower()
    rt = obj.get("risk_tier")
    if isinstance(rt, dict) and "tier" in rt:
        vals["risk_tier"] = str(rt.get("tier") or "").strip().lower()
    acts = obj.get("required_actions")
    if isinstance(acts, list):
        vals["required_actions"] = tuple(sorted(str(a).strip().lower() for a in acts))
    ident = obj.get("identity")
    if isinstance(ident, dict):
        if "verified" in ident and isinstance(ident.get("verified"), bool):
            vals["verified"] = ident["verified"]
        fields = ident.get("fields")
        if isinstance(fields, dict):
            for fname, dnode in (
                ("name", "field_name"),
                ("date_of_birth", "field_dob"),
                ("document_number", "field_doc"),
                ("expiry", "field_expiry"),
                ("address", "field_address"),
            ):
                fobj = fields.get(fname)
                if isinstance(fobj, dict):
                    vals[dnode] = str(fobj.get("status") or "").strip().lower()
    scr = obj.get("screening")
    if isinstance(scr, list):
        vals["screening"] = tuple(
            sorted(
                (
                    str(s.get("hit_id") or s.get("listed_name") or "").strip().lower(),
                    str(s.get("disposition") or "").strip().lower(),
                )
                for s in scr
                if isinstance(s, dict)
            )
        )
    return vals


def _gt_dag_leaf_values(eval_case: Any) -> dict[str, Any]:
    gt = eval_case.ground_truth
    return {
        "decision": gt.decision.value,
        "risk_tier": gt.risk_tier.tier.value,
        "required_actions": tuple(sorted(a.value for a in gt.required_actions)),
        "verified": gt.identity.verified,
        "field_name": gt.identity.fields.name.status.value,
        "field_dob": gt.identity.fields.date_of_birth.status.value,
        "field_doc": gt.identity.fields.document_number.status.value,
        "field_expiry": gt.identity.fields.expiry.status.value,
        "field_address": gt.identity.fields.address.status.value,
        "screening": tuple(
            sorted(
                (
                    (sf.hit_id or sf.listed_name).strip().lower(),
                    sf.disposition.value,
                )
                for sf in gt.screening
            )
        ),
    }


def compute_cctpo_twin_bonus(
    completions: Sequence[str],
    eval_cases: Sequence[Any],
    twin_pair_ids: Sequence[str],
    twin_roles: Sequence[str],
    flipped_leaves_list: Sequence[Sequence[str]],
    *,
    margin_weight: float = 0.15,
) -> tuple[list[float], dict[str, float]]:
    """Compute CCTPO flipped-leaf separation hinge + per-twin bonus across paired batch rows."""
    n = len(completions)
    bonuses = [0.0] * n
    if margin_weight <= 0.0 or n == 0:
        return bonuses, {"cctpo/twin_flip_rate": 0.0, "cctpo/twin_collapse_rate": 0.0}

    pred_leaves = [_extract_dag_leaf_values(c) for c in completions]
    gt_leaves = [_gt_dag_leaf_values(ec) for ec in eval_cases]

    by_pair: dict[str, dict[str, list[int]]] = {}
    for i, (pid, role) in enumerate(zip(twin_pair_ids, twin_roles)):
        if not pid or role not in {"base", "cf"}:
            continue
        by_pair.setdefault(pid, {"base": [], "cf": []})[role].append(i)

    flip_events: list[float] = []
    collapse_events: list[float] = []

    for pid, roles_map in by_pair.items():
        base_idxs = roles_map["base"]
        cf_idxs = roles_map["cf"]
        if not base_idxs or not cf_idxs:
            continue

        b0, c0 = base_idxs[0], cf_idxs[0]
        leaves = list(flipped_leaves_list[b0] or flipped_leaves_list[c0] or ["decision"])
        gt_b = gt_leaves[b0]
        gt_c = gt_leaves[c0]
        gt_flips = [lf for lf in leaves if gt_b.get(lf) != gt_c.get(lf)]
        if not gt_flips:
            gt_flips = ["decision"] if gt_b.get("decision") != gt_c.get("decision") else leaves

        # Modal decision on opposite twin for collapse detection
        def _modal_decision(idxs: list[int]) -> str | None:
            counts: dict[str, int] = {}
            for idx in idxs:
                d = pred_leaves[idx].get("decision")
                if isinstance(d, str) and d:
                    counts[d] = counts.get(d, 0) + 1
            return max(counts, key=lambda k: counts[k]) if counts else None

        cf_modal_dec = _modal_decision(cf_idxs)
        base_modal_dec = _modal_decision(base_idxs)
        gt_dec_differs = gt_b.get("decision") != gt_c.get("decision")

        for own_idxs, partner_idxs, partner_modal_dec in (
            (base_idxs, cf_idxs, cf_modal_dec),
            (cf_idxs, base_idxs, base_modal_dec),
        ):
            for idx in own_idxs:
                p_own = pred_leaves[idx]
                g_own = gt_leaves[idx]
                if not p_own:
                    continue
                leaf_hits = sum(1 for lf in gt_flips if p_own.get(lf) == g_own.get(lf))
                f_i = leaf_hits / float(max(1, len(gt_flips)))

                # Fraction of partner rollouts that differ from idx on flipped leaves
                sep_scores: list[float] = []
                for p_idx in partner_idxs:
                    p_part = pred_leaves[p_idx]
                    if not p_part:
                        continue
                    diff_cnt = sum(1 for lf in gt_flips if p_own.get(lf) != p_part.get(lf))
                    sep_scores.append(diff_cnt / float(max(1, len(gt_flips))))
                flip_sep = sum(sep_scores) / float(len(sep_scores)) if sep_scores else 0.0

                bonus = margin_weight * (f_i * flip_sep)
                collapsed = bool(
                    gt_dec_differs
                    and partner_modal_dec is not None
                    and p_own.get("decision") == partner_modal_dec
                )
                if collapsed:
                    bonus -= margin_weight
                bonuses[idx] = bonus
                flip_events.append(flip_sep)
                collapse_events.append(1.0 if collapsed else 0.0)

    metrics = {
        "cctpo/twin_flip_rate": round(
            sum(flip_events) / float(len(flip_events)) if flip_events else 0.0, 6
        ),
        "cctpo/twin_collapse_rate": round(
            sum(collapse_events) / float(len(collapse_events)) if collapse_events else 0.0, 6
        ),
    }
    return bonuses, metrics


def _render_grpo_prompt(tokenizer: Any, prompt: Any, *, enable_thinking: bool) -> str:
    """Render conversational prompt messages into text aligned with ``require_think``."""
    if isinstance(prompt, str):
        return prompt
    try:
        return tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
        )


def is_qwen35_config(config: Any) -> bool:
    """Return True when an HF AutoConfig describes a Qwen3.5 conditional-generation model."""
    if config is None:
        return False
    model_type = str(getattr(config, "model_type", "") or "").lower()
    if model_type in {"qwen3_5", "qwen3_5_moe"}:
        return True
    archs = [str(a) for a in (getattr(config, "architectures", None) or [])]
    return any("Qwen3_5" in a for a in archs)


def freeze_visual_tower(model: Any) -> int:
    """Freeze vision-tower parameters when running Qwen3.5 in text-only mode."""
    frozen = 0
    for name, param in model.named_parameters():
        if "visual" in name or "vision_tower" in name:
            if param.requires_grad:
                param.requires_grad_(False)
                frozen += 1
    return frozen


def _chunked_selective_log_softmax(
    logits: Any,
    index: Any,
    chunk_size: int = 256,
    temperature: float = 1.0,
) -> Any:
    """Compute gather(log_softmax(logits / temperature, -1), index) chunked along sequence dim."""
    import torch
    import torch.nn.functional as F

    seq_len = logits.size(1)
    inv_temp = 1.0 / max(1e-5, float(temperature))
    if chunk_size <= 0 or seq_len <= chunk_size:
        scaled = logits.float() if inv_temp == 1.0 else logits.float() * inv_temp
        log_probs = F.log_softmax(scaled, dim=-1)
        return torch.gather(log_probs, dim=-1, index=index.unsqueeze(-1)).squeeze(-1).to(logits.dtype)
    chunks: list[Any] = []
    for start in range(0, seq_len, chunk_size):
        end = min(seq_len, start + chunk_size)
        chunk_f = logits[:, start:end, :].float()
        if inv_temp != 1.0:
            chunk_f = chunk_f * inv_temp
        lp_chunk = F.log_softmax(chunk_f, dim=-1)
        gathered = torch.gather(lp_chunk, dim=-1, index=index[:, start:end].unsqueeze(-1)).squeeze(-1)
        chunks.append(gathered)
    return torch.cat(chunks, dim=1).to(logits.dtype)


from contextlib import contextmanager


@contextmanager
def _patch_vllm_llm_kwargs(*, enable_prefix_caching: bool = True, kv_cache_dtype: str = "auto") -> Any:
    """Inject prefix caching & optional FP8 KV cache dtype when TRL instantiates vllm.LLM."""
    try:
        import vllm  # type: ignore[import-not-found]
    except ImportError:
        yield
        return
    orig_init = vllm.LLM.__init__

    def _wrapped_init(self: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("enable_prefix_caching", bool(enable_prefix_caching))
        if kv_cache_dtype and kv_cache_dtype != "auto":
            kwargs.setdefault("kv_cache_dtype", str(kv_cache_dtype))
        return orig_init(self, *args, **kwargs)

    vllm.LLM.__init__ = _wrapped_init  # type: ignore[method-assign]
    try:
        yield
    finally:
        vllm.LLM.__init__ = orig_init  # type: ignore[method-assign]


def _run_grpo(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute Stage 4 GRPO RLVR training on GPU (lazy imports)."""
    import torch
    import transformers
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    t0 = time.perf_counter()
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    torch_dtype = torch.bfloat16 if cfg["bf16"] else torch.float16

    init_path = cfg["init_model_path"]
    init_kind = cfg["init_model_kind"]
    model_load_id = init_path if init_kind == "merged_model" and init_path else cfg["base_model"]

    auto_config_cls = getattr(transformers, "AutoConfig", None)
    model_config = (
        auto_config_cls.from_pretrained(model_load_id)
        if auto_config_cls is not None
        else None
    )
    model_hint = f"{model_load_id} {cfg.get('base_model', '')}".lower()
    is_qwen35 = is_qwen35_config(model_config) or (
        "qwen3.5" in model_hint or "qwen3_5" in model_hint
    )

    tokenizer = AutoTokenizer.from_pretrained(model_load_id, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    processor = None
    if is_qwen35:
        try:
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(model_load_id)
        except Exception:
            processor = None

    model_cls: Any = AutoModelForCausalLM
    if is_qwen35:
        try:
            from transformers import AutoModelForImageTextToText

            model_cls = AutoModelForImageTextToText
        except ImportError:
            try:
                from transformers import AutoModelForVision2Seq

                model_cls = AutoModelForVision2Seq
            except ImportError:
                model_cls = AutoModelForCausalLM

    model = model_cls.from_pretrained(
        model_load_id,
        torch_dtype=torch_dtype,
        attn_implementation="sdpa",
    )
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    rank = int(os.environ.get("RANK", "0"))
    is_main = rank == 0
    logprob_chunk_size = int(cfg.get("logprob_chunk_size", 256))
    use_grad_ckpt = bool(cfg.get("gradient_checkpointing", True))

    if hasattr(model, "config"):
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        if hasattr(model.config, "get_text_config"):
            text_cfg = model.config.get_text_config()
            if hasattr(text_cfg, "use_cache"):
                text_cfg.use_cache = False

    frozen_visual_tensors = freeze_visual_tower(model) if is_qwen35 else 0

    if init_kind == "lora_adapter" and init_path:
        from peft import PeftModel

        if cfg["mode"] == "full":
            model = PeftModel.from_pretrained(model, init_path).merge_and_unload()
        else:
            model = PeftModel.from_pretrained(model, init_path, is_trainable=True)
            if is_qwen35:
                frozen_visual_tensors += freeze_visual_tower(model)
            if not use_grad_ckpt and hasattr(model, "gradient_checkpointing_disable"):
                try:
                    model.gradient_checkpointing_disable()
                except Exception:
                    pass
            elif use_grad_ckpt and hasattr(model, "enable_input_require_grads"):
                try:
                    model.enable_input_require_grads()
                except Exception:
                    pass
    elif cfg["mode"] == "lora":
        from peft import LoraConfig, get_peft_model

        lora_kwargs: dict[str, Any] = {
            "r": cfg["lora_r"],
            "lora_alpha": cfg["lora_alpha"],
            "target_modules": list(
                QWEN35_TEXT_LORA_TARGET_MODULES if is_qwen35 else LORA_TARGET_MODULES
            ),
            "bias": "none",
            "task_type": "CAUSAL_LM",
        }
        if is_qwen35:
            lora_kwargs["exclude_modules"] = [
                "visual",
                r".*visual.*",
                "vision_tower",
                r".*vision_tower.*",
            ]
        peft_cfg = LoraConfig(**_filter_kwargs(LoraConfig, lora_kwargs))
        model = get_peft_model(model, peft_cfg)
        if is_qwen35:
            frozen_visual_tensors += freeze_visual_tower(model)
        if hasattr(model, "enable_input_require_grads"):
            try:
                model.enable_input_require_grads()
            except Exception:
                pass

    if is_qwen35:
        print(
            f"[grpo_rlvr] Qwen3.5 text-only mode active: model_cls={model_cls.__name__} "
            f"frozen_visual_tensors={frozen_visual_tensors}",
            flush=True,
        )

    trainable_params, total_params = _count_params(model)
    use_cds_po = bool(cfg.get("use_cds_po", False))
    cds_po_eta = float(cfg.get("cds_po_eta", 0.30))
    cds_po_gamma = float(cfg.get("cds_po_gamma", 0.50))
    use_cctpo = bool(cfg.get("use_cctpo", False))
    cctpo_margin_weight = float(cfg.get("cctpo_margin_weight", 0.15))
    cctpo_inv_weight = float(cfg.get("cctpo_inv_weight", 0.05))

    raw_rows = load_grpo_rows(cfg["data"])
    effective_grad_accum = int(cfg["grad_accum"])
    if use_cctpo:
        raw_rows = shuffle_preserving_twin_units(raw_rows, seed=cfg["seed"])
        prompts_per_rank_step = max(
            1, (int(cfg["batch_size"]) * effective_grad_accum) // int(cfg["num_generations"])
        )
        # Ensure each rank processes >= 2 (and even) prompts per generation step so (base, cf)
        # twin pairs stay together on the same rank and batch without straddling boundaries.
        while prompts_per_rank_step < 2 or prompts_per_rank_step % 2 != 0:
            effective_grad_accum *= 2
            prompts_per_rank_step = max(
                1, (int(cfg["batch_size"]) * effective_grad_accum) // int(cfg["num_generations"])
            )
            if effective_grad_accum >= 64:
                break
        prompts_per_global_step = prompts_per_rank_step * world_size
        aligned_n = (len(raw_rows) // prompts_per_global_step) * prompts_per_global_step
        if aligned_n >= prompts_per_global_step and aligned_n < len(raw_rows):
            raw_rows = raw_rows[:aligned_n]
        ds = Dataset.from_list(raw_rows)
    else:
        ds = Dataset.from_list(raw_rows).shuffle(seed=cfg["seed"])
    enable_thinking = bool(cfg["require_think"])
    ds = ds.map(
        lambda row: {
            "prompt": _render_grpo_prompt(
                tokenizer, row["prompt"], enable_thinking=enable_thinking
            )
        }
    )

    from kyc.train.data_prep import load_eval_case_map

    cds_po_case_lookup = (
        load_eval_case_map(Path(cfg["eval_cases"]))
        if (use_cds_po or use_cctpo) and cfg.get("eval_cases")
        else {}
    )
    use_gdpo = bool(cfg.get("use_gdpo", False))
    filter_zero_std = bool(cfg.get("filter_zero_std_groups", True))
    requested_loss_type = str(cfg.get("loss_type", "dr_grpo"))
    custom_loss_type = (
        requested_loss_type if requested_loss_type in {"dapo", "cispo", "sapo"} else None
    )
    trl_loss_type = "dr_grpo" if custom_loss_type is not None else requested_loss_type
    reward_funcs = _build_gdpo_reward_fns(cfg) if use_gdpo else [_build_reward_fn(cfg)]
    gdpo_weights: list[float] = [0.13, 0.25, 0.48, 0.14]

    class KYCGRPOTrainer(GRPOTrainer):
        """GRPOTrainer subclass with GDPO, DAPO filter_groups, CISPO/SAPO, CDS-PO, and CCTPO."""

        def __init__(self, *trainer_args: Any, **trainer_kwargs: Any) -> None:
            self._kyc_use_gdpo = use_gdpo
            self._kyc_filter_zero_std = filter_zero_std
            self.kyc_loss_type = requested_loss_type
            self._kyc_custom_loss_type = custom_loss_type
            self._kyc_use_cds_po = use_cds_po
            self._kyc_cds_po_eta = cds_po_eta
            self._kyc_cds_po_gamma = cds_po_gamma
            self._kyc_use_cctpo = use_cctpo
            self._kyc_cctpo_margin_weight = cctpo_margin_weight
            self._kyc_cctpo_inv_weight = cctpo_inv_weight
            self._kyc_step_channel_rewards: dict[int, list[float]] = {}
            self._kyc_last_gen_meta: list[dict[str, Any]] = []
            self._kyc_cctpo_leaf_cache: dict[tuple[str, str], dict[str, tuple[float, float]]] = {}
            raw_funcs = list(trainer_kwargs.get("reward_funcs") or [])
            trainer_kwargs["reward_funcs"] = [
                self._wrap_reward_func(i, fn) for i, fn in enumerate(raw_funcs)
            ]
            super().__init__(*trainer_args, **trainer_kwargs)
            if self._kyc_use_cctpo and hasattr(self, "shuffle_dataset"):
                self.shuffle_dataset = False

        def _get_train_sampler(self, *s_args: Any, **s_kwargs: Any) -> Any:
            if self._kyc_use_cctpo:
                if hasattr(self, "shuffle_dataset"):
                    self.shuffle_dataset = False
                dataset = s_kwargs.get("dataset") or (s_args[0] if s_args else None) or self.train_dataset
                try:
                    from trl.trainer.grpo_trainer import RepeatSampler  # type: ignore[import-not-found]

                    gen_bs = int(getattr(self.args, "generation_batch_size", 0) or 0)
                    batch_prompts = max(1, gen_bs // max(1, int(self.num_generations)))
                    steps_per_gen = int(getattr(self.args, "steps_per_generation", 1) or 1)
                    num_iters = int(getattr(self, "num_iterations", 1) or 1)
                    return RepeatSampler(
                        data_source=dataset,
                        mini_repeat_count=int(self.num_generations),
                        batch_size=batch_prompts,
                        repeat_count=max(1, num_iters * steps_per_gen),
                        shuffle=False,
                        seed=int(getattr(self.args, "seed", 42)),
                    )
                except Exception:
                    pass
            return super()._get_train_sampler(*s_args, **s_kwargs)

        def _get_per_token_logps(
            self,
            model: Any,
            input_ids: Any,
            attention_mask: Any,
            logits_to_keep: int,
            batch_size: int | None = None,
        ) -> Any:
            max_sub_bs = 2 if input_ids.size(1) > 3072 else 4
            sub_bs = min(max_sub_bs, int(batch_size) if batch_size is not None else int(input_ids.size(0)), int(input_ids.size(0)))
            sub_bs = max(1, sub_bs)
            all_logps: list[Any] = []
            temp = max(1e-5, float(getattr(self, "temperature", 1.0) or 1.0))
            eff_chunk = logprob_chunk_size if logprob_chunk_size > 0 else 256
            for i in range(0, input_ids.size(0), sub_bs):
                ids_b = input_ids[i : i + sub_bs]
                mask_b = attention_mask[i : i + sub_bs]
                logits = model(
                    input_ids=ids_b,
                    attention_mask=mask_b,
                    logits_to_keep=logits_to_keep + 1,
                ).logits
                logits_slice = logits[:, :-1, :]
                target_ids = ids_b[:, -logits_to_keep:]
                all_logps.append(
                    _chunked_selective_log_softmax(
                        logits_slice,
                        target_ids,
                        chunk_size=eff_chunk,
                        temperature=temp,
                    )
                )
                del logits, logits_slice
            return torch.cat(all_logps, dim=0)

        def _get_per_token_logps_and_entropies(
            self,
            model: Any,
            input_ids: Any,
            attention_mask: Any,
            logits_to_keep: int,
            batch_size: int | None = None,
            **kwargs: Any,
        ) -> Any:
            max_sub_bs = 2 if input_ids.size(1) > 3072 else 4
            sub_bs = min(max_sub_bs, int(batch_size) if batch_size is not None else int(input_ids.size(0)), int(input_ids.size(0)))
            sub_bs = max(1, sub_bs)
            return super()._get_per_token_logps_and_entropies(
                model,
                input_ids,
                attention_mask,
                logits_to_keep,
                batch_size=sub_bs,
                **kwargs,
            )

        def _wrap_reward_func(self, idx: int, fn: Any) -> Any:
            def _wrapped(*f_args: Any, **f_kwargs: Any) -> list[float]:
                vals = fn(*f_args, **f_kwargs)
                self._kyc_step_channel_rewards[idx] = [float(v) for v in vals]
                return vals

            _wrapped.__name__ = getattr(fn, "__name__", f"reward_{idx}")
            return _wrapped

        def _decode_completions_with_offsets(
            self,
            completion_ids: Any,
            completion_mask: Any,
        ) -> tuple[list[str], list[list[tuple[int, int]]]]:
            texts: list[str] = []
            all_offsets: list[list[tuple[int, int]]] = []
            bsz = completion_ids.shape[0]
            pad_id = getattr(self.processing_class, "pad_token_id", None)
            eos_id = getattr(self.processing_class, "eos_token_id", None)
            special_strip = {
                tok
                for tok in (
                    getattr(self.processing_class, "pad_token", None),
                    getattr(self.processing_class, "eos_token", None),
                    "<|im_end|>",
                    "<|endoftext|>",
                )
                if tok
            }
            for i in range(bsz):
                raw_ids = completion_ids[i].tolist()
                # When mask_truncated_completions=True, completion_mask is all 0s on truncated
                # rows; derive true generated length by stopping at eos_id / trailing pad_id.
                mask_len = int(completion_mask[i].sum().item())
                if mask_len > 0:
                    valid_len = mask_len
                else:
                    valid_len = len(raw_ids)
                    while valid_len > 0 and pad_id is not None and raw_ids[valid_len - 1] == pad_id:
                        valid_len -= 1
                    if eos_id is not None:
                        for j in range(valid_len):
                            if raw_ids[j] == eos_id:
                                valid_len = j + 1
                                break
                ids_row = raw_ids[:valid_len]
                full_raw = self.processing_class.decode(
                    ids_row,
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                for st in special_strip:
                    full_raw = full_raw.replace(st, "")
                texts.append(full_raw)
                offsets: list[tuple[int, int]] = []
                try:
                    enc = self.processing_class(
                        full_raw,
                        add_special_tokens=False,
                        return_offsets_mapping=True,
                    )
                    om = enc.get("offset_mapping") if isinstance(enc, dict) else None
                    if om and len(om) == valid_len:
                        offsets = [(int(s), int(e)) for s, e in om]
                except Exception:
                    offsets = []
                if not offsets:
                    cursor = 0
                    for tid in ids_row:
                        piece = self.processing_class.decode(
                            [tid],
                            skip_special_tokens=False,
                            clean_up_tokenization_spaces=False,
                        )
                        for st in special_strip:
                            piece = piece.replace(st, "")
                        start = cursor
                        cursor += len(piece)
                        offsets.append((start, cursor))
                all_offsets.append(offsets)
            return texts, all_offsets

        def _generate_and_score_completions(self, inputs: Any) -> dict[str, Any]:
            self._kyc_step_channel_rewards = {}
            self._kyc_cctpo_leaf_cache.clear()
            if self._kyc_use_cctpo:
                step_seed = int(getattr(self.args, "seed", 42)) + int(
                    getattr(getattr(self, "state", None), "global_step", 0)
                )
                torch.manual_seed(step_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(step_seed)
            output = super()._generate_and_score_completions(inputs)
            if not self._kyc_step_channel_rewards:
                return output

            advantages = output.get("advantages")
            if advantages is None:
                return output

            num_channels = len(self._kyc_step_channel_rewards)
            cols = [
                torch.tensor(
                    self._kyc_step_channel_rewards[i],
                    device=advantages.device,
                    dtype=torch.float32,
                )
                for i in sorted(self._kyc_step_channel_rewards)
            ]
            rewards_matrix = torch.stack(cols, dim=-1)
            g = max(1, int(self.num_generations))
            total_rows = rewards_matrix.shape[0]
            if total_rows % g != 0:
                return output
            total_groups = total_rows // g

            # Optional CCTPO twin-separation bonus added on decision_safety / total reward
            comp_texts_local: list[str] | None = None
            offsets_local: list[list[tuple[int, int]]] | None = None
            input_rows = inputs if isinstance(inputs, list) else []

            if (self._kyc_use_cds_po or self._kyc_use_cctpo or bool(cfg.get("debug_samples", False))) and "completion_ids" in output:
                comp_texts_local, offsets_local = self._decode_completions_with_offsets(
                    output["completion_ids"], output["completion_mask"]
                )
            if bool(cfg.get("debug_samples", False)) and int(getattr(getattr(self, "state", None), "global_step", 0)) == 0:
                dbg_texts = comp_texts_local or [
                    self.processing_class.decode(
                        output["completion_ids"][i].tolist(),
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                    for i in range(min(4, output["completion_ids"].shape[0]))
                ]
                prompt_shape = tuple(output["prompt_ids"].shape) if "prompt_ids" in output else None
                comp_shape = tuple(output["completion_ids"].shape) if "completion_ids" in output else None
                sample0 = dbg_texts[0] if dbg_texts else ""
                sample0_len = len(sample0)
                first_ch0 = [round(v, 4) for v in self._kyc_step_channel_rewards[0][:6]] if 0 in self._kyc_step_channel_rewards else []
                mask_sums = [int(output["completion_mask"][k].sum().item()) for k in range(min(6, output["completion_ids"].shape[0]))] if "completion_mask" in output else []
                first_p = input_rows[0].get("prompt", "") if input_rows else ""
                diag_payload = {
                    "rank": rank,
                    "prompt_ids_shape": list(prompt_shape) if prompt_shape else None,
                    "comp_ids_shape": list(comp_shape) if comp_shape else None,
                    "prompt_head": str(first_p)[:300],
                    "prompt_tail": str(first_p)[-200:],
                    "mask_sums_first6": mask_sums,
                    "char_lens_first4": [len(t) for t in dbg_texts[:4]],
                    "ch0_first6": first_ch0,
                    "comp_ids0_head": output["completion_ids"][0, :24].tolist() if "completion_ids" in output else [],
                    "sample0_head": sample0[:600],
                    "sample0_tail": sample0[-600:],
                    "sample1_head": dbg_texts[1][:400] if len(dbg_texts) > 1 else "",
                    "sample1_tail": dbg_texts[1][-400:] if len(dbg_texts) > 1 else "",
                }
                try:
                    (out_dir / f"grpo_diag_rank{rank}.json").write_text(
                        json.dumps(diag_payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8",
                    )
                except Exception:
                    pass
                print(
                    f"[grpo_diag rank={rank}] prompt_ids={prompt_shape} comp_ids={comp_shape} "
                    f"prompt_tail={repr(str(first_p)[-120:])} tok_len0={sample0_len} char_len0={len(sample0)} "
                    f"ch0_first6={first_ch0} head={repr(sample0[:250])} tail={repr(sample0[-200:])}",
                    flush=True,
                )

            cctpo_bonus_t: Any = None
            cctpo_bonus_for_matrix: Any = None
            cctpo_node_bonuses: list[dict[str, float]] | None = None
            if (
                self._kyc_use_cctpo
                and comp_texts_local is not None
                and len(input_rows) == len(comp_texts_local)
                and cds_po_case_lookup
            ):
                row_cases = [
                    cds_po_case_lookup.get(str(r.get("case_id") or ""))
                    for r in input_rows
                ]
                if all(c is not None for c in row_cases):
                    pair_ids = [str(r.get("twin_pair_id") or "") for r in input_rows]
                    roles = [str(r.get("twin_role") or "") for r in input_rows]
                    flips = [list(r.get("flipped_leaves") or []) for r in input_rows]
                    invs = [list(r.get("invariant_leaves") or []) for r in input_rows]
                    bonuses, cctpo_metrics = compute_cctpo_twin_bonus(
                        comp_texts_local,
                        row_cases,
                        pair_ids,
                        roles,
                        flips,
                        margin_weight=self._kyc_cctpo_margin_weight,
                    )
                    if hasattr(self, "_metrics") and isinstance(self._metrics, dict):
                        tm = self._metrics.setdefault("train", {})
                        if isinstance(tm, dict):
                            for mk, mv in cctpo_metrics.items():
                                tm.setdefault(mk, []).append(mv)
                    cctpo_bonus_t = torch.tensor(
                        bonuses, device=advantages.device, dtype=torch.float32
                    )
                    cctpo_node_bonuses = []
                    for idx_r, b_val in enumerate(bonuses):
                        b_f = float(b_val)
                        nb: dict[str, float] = {"decision": b_f}
                        for lf in flips[idx_r]:
                            nb[lf] = 0.5 * b_f
                        cctpo_node_bonuses.append(nb)
                    # Gather across DDP ranks before adding to gathered rewards_matrix
                    cctpo_bonus_for_matrix = cctpo_bonus_t
                    if (
                        hasattr(self, "accelerator")
                        and self.accelerator is not None
                        and int(getattr(self.accelerator, "num_processes", 1)) > 1
                    ):
                        cctpo_bonus_for_matrix = self.accelerator.gather(cctpo_bonus_t)
                    # Add twin bonus to decision_safety channel (idx 1 if GDPO, else idx 0)
                    target_col = 1 if (self._kyc_use_gdpo and num_channels >= 2) else 0
                    if cctpo_bonus_for_matrix.shape[0] == rewards_matrix.shape[0]:
                        rewards_matrix[:, target_col] = (
                            rewards_matrix[:, target_col] + cctpo_bonus_for_matrix
                        )

                    # Cache invariant leaf spans per local completion row for compute_loss
                    from kyc.rl.cds_po import map_completion_to_dag_spans

                    gen_meta: list[dict[str, Any]] = []
                    assert offsets_local is not None
                    for idx_r in range(len(comp_texts_local)):
                        p_raw = input_rows[idx_r].get("prompt", "")
                        p_open = isinstance(p_raw, str) and p_raw.rstrip().lower().endswith("<think>")
                        smap = map_completion_to_dag_spans(
                            comp_texts_local[idx_r],
                            offset_mapping=offsets_local[idx_r],
                            prompt_has_open_think=p_open,
                        )
                        gen_meta.append(
                            {
                                "twin_pair_id": pair_ids[idx_r],
                                "twin_role": roles[idx_r],
                                "invariant_leaves": invs[idx_r],
                                "value_token_spans": smap.value_token_spans,
                            }
                        )
                    self._kyc_last_gen_meta = gen_meta
                    output["cctpo_row_idx"] = torch.arange(
                        len(gen_meta), device=advantages.device, dtype=torch.long
                    )

            gdpo_adv_full = None
            if self._kyc_use_gdpo and num_channels == len(gdpo_weights):
                weights_t = torch.tensor(
                    gdpo_weights,
                    device=advantages.device,
                    dtype=torch.float32,
                )
                grouped = rewards_matrix.view(total_groups, g, num_channels)
                mean_c = grouped.mean(dim=1, keepdim=True)
                std_c = grouped.std(dim=1, keepdim=True)
                min_std = 0.05 if bool(getattr(self.args, "scale_rewards", False)) else 0.10
                norm_c = (grouped - mean_c) / std_c.clamp(min=min_std)
                gdpo_adv_full = (
                    (norm_c * weights_t.view(1, 1, num_channels)).sum(dim=-1).reshape(-1)
                )
                gdpo_adv = gdpo_adv_full
                if gdpo_adv.shape[0] != advantages.shape[0] and hasattr(self, "accelerator"):
                    proc_idx = int(getattr(self.accelerator, "process_index", 0))
                    local_n = advantages.shape[0]
                    start = proc_idx * local_n
                    gdpo_adv = gdpo_adv[start : start + local_n]
                advantages = gdpo_adv.to(dtype=advantages.dtype)
            elif (
                cctpo_bonus_for_matrix is not None
                and cctpo_bonus_for_matrix.shape[0] == rewards_matrix.shape[0]
            ):
                # Group-normalize updated single-channel reward with twin bonus
                grouped_r = rewards_matrix[:, 0].view(total_groups, g)
                mean_r = grouped_r.mean(dim=1, keepdim=True)
                if bool(getattr(self.args, "scale_rewards", False)):
                    adv_r = (grouped_r - mean_r) / grouped_r.std(dim=1, keepdim=True).clamp(min=0.05)
                else:
                    adv_r = grouped_r - mean_r
                full_adv_r = adv_r.reshape(-1)
                if full_adv_r.shape[0] != advantages.shape[0] and hasattr(self, "accelerator"):
                    proc_idx = int(getattr(self.accelerator, "process_index", 0))
                    local_n = advantages.shape[0]
                    start = proc_idx * local_n
                    full_adv_r = full_adv_r[start : start + local_n]
                advantages = full_adv_r.to(dtype=advantages.dtype)

            unscaled_seq_advantages = advantages

            # CDS-PO token-level DAG advantages (computed before zero-std rescaling so seq_advantages match)
            adv_tok = None
            if (
                self._kyc_use_cds_po
                and comp_texts_local is not None
                and offsets_local is not None
                and len(input_rows) == len(comp_texts_local)
                and cds_po_case_lookup
            ):
                row_cases = [
                    cds_po_case_lookup.get(str(r.get("case_id") or ""))
                    for r in input_rows
                ]
                if all(c is not None for c in row_cases):
                    from kyc.rl.cds_po import compute_cds_po_token_advantages

                    seq_adv_list = [float(x) for x in unscaled_seq_advantages.detach().cpu().tolist()]
                    prompt_open_flags = [
                        isinstance(r.get("prompt"), str)
                        and r["prompt"].rstrip().lower().endswith("<think>")
                        for r in input_rows
                    ]
                    cds_res = compute_cds_po_token_advantages(
                        comp_texts_local,
                        row_cases,
                        offset_mappings=offsets_local,
                        seq_advantages=seq_adv_list,
                        require_think=enable_thinking,
                        prompt_has_open_think=prompt_open_flags,
                        node_bonus_overrides=cctpo_node_bonuses,
                        eta=self._kyc_cds_po_eta,
                        gamma=self._kyc_cds_po_gamma,
                        group_size=g,
                    )
                    if hasattr(self, "_metrics") and isinstance(self._metrics, dict):
                        tm = self._metrics.setdefault("train", {})
                        if isinstance(tm, dict):
                            for mk, mv in cds_res.metrics.items():
                                tm.setdefault(mk, []).append(mv)

                    t_comp = output["completion_ids"].shape[1]
                    adv_tok = torch.zeros(
                        (len(comp_texts_local), t_comp),
                        device=advantages.device,
                        dtype=advantages.dtype,
                    )
                    for i_row, row_toks in enumerate(cds_res.token_advantages):
                        if not row_toks:
                            adv_tok[i_row, :] = unscaled_seq_advantages[i_row]
                        else:
                            copy_len = min(t_comp, len(row_toks))
                            adv_tok[i_row, :copy_len] = torch.tensor(
                                row_toks[:copy_len],
                                device=advantages.device,
                                dtype=advantages.dtype,
                            )
                            if copy_len < t_comp:
                                adv_tok[i_row, copy_len:] = unscaled_seq_advantages[i_row]

            if self._kyc_filter_zero_std:
                if gdpo_adv_full is not None:
                    group_stds = gdpo_adv_full.view(total_groups, g).std(dim=1)
                else:
                    total_r = rewards_matrix.sum(dim=-1).view(total_groups, g)
                    group_stds = total_r.std(dim=1)
                zero_std_mask = group_stds < 1e-6
                zero_std_frac = float(zero_std_mask.float().mean().item())
                if hasattr(self, "_metrics") and isinstance(self._metrics, dict):
                    train_metrics = self._metrics.setdefault("train", {})
                    if isinstance(train_metrics, dict):
                        train_metrics.setdefault("zero_std_group_frac", []).append(zero_std_frac)

                active_groups = int((~zero_std_mask).sum().item())
                active_row_mask = (
                    (~zero_std_mask).unsqueeze(1).expand(total_groups, g).reshape(-1)
                )
                if active_row_mask.shape[0] != advantages.shape[0] and hasattr(
                    self, "accelerator"
                ):
                    proc_idx = int(getattr(self.accelerator, "process_index", 0))
                    local_n = advantages.shape[0]
                    start = proc_idx * local_n
                    active_row_mask = active_row_mask[start : start + local_n]
                scale = float(total_groups) / float(max(1, active_groups))
                advantages = torch.where(
                    active_row_mask,
                    advantages * scale,
                    torch.zeros_like(advantages),
                )
                if adv_tok is not None and active_row_mask.shape[0] == adv_tok.shape[0]:
                    adv_tok = torch.where(
                        active_row_mask.unsqueeze(1),
                        adv_tok * scale,
                        torch.zeros_like(adv_tok),
                    )

            output["advantages"] = advantages
            if adv_tok is not None:
                output["cds_po_advantages_tok"] = adv_tok

            return output

        def _compute_cctpo_inv_loss(
            self,
            per_token_logps: Any,
            completion_mask: Any,
            row_indices: Any,
        ) -> Any:
            device = per_token_logps.device
            zero_loss = per_token_logps.sum() * 0.0
            if not self._kyc_last_gen_meta or row_indices is None:
                return zero_loss

            by_pair_role: dict[tuple[str, str], dict[str, list[Any]]] = {}
            for local_i, g_idx_t in enumerate(row_indices.tolist()):
                g_idx = int(g_idx_t)
                if g_idx < 0 or g_idx >= len(self._kyc_last_gen_meta):
                    continue
                meta = self._kyc_last_gen_meta[g_idx]
                pid = meta["twin_pair_id"]
                role = meta["twin_role"]
                invs = meta["invariant_leaves"]
                if not pid or role not in {"base", "cf"} or not invs:
                    continue
                spans = meta["value_token_spans"]
                valid_len = int(completion_mask[local_i].sum().item())
                bucket = by_pair_role.setdefault((pid, role), {})
                for lf in invs:
                    toks = [t for t in spans.get(lf, ()) if 0 <= t < valid_len]
                    if toks:
                        idx_t = torch.tensor(toks, device=device, dtype=torch.long)
                        bucket.setdefault(lf, []).append(per_token_logps[local_i, idx_t].mean())

            if not by_pair_role:
                return zero_loss

            # Group mean logprob per (pair_id, role, leaf)
            group_means: dict[tuple[str, str], dict[str, Any]] = {}
            for pr_key, lf_map in by_pair_role.items():
                group_means[pr_key] = {
                    lf: torch.stack(vals).mean() for lf, vals in lf_map.items() if vals
                }

            pair_ids = sorted({pid for pid, _ in group_means})
            terms: list[Any] = []
            for pid in pair_ids:
                base_leaves = group_means.get((pid, "base"))
                cf_leaves = group_means.get((pid, "cf"))
                if base_leaves is not None and cf_leaves is not None:
                    for lf in set(base_leaves) & set(cf_leaves):
                        lb = base_leaves[lf].clamp(min=-15.0, max=0.0)
                        lc = cf_leaves[lf].clamp(min=-15.0, max=0.0)
                        pb = torch.exp(lb)
                        pc = torch.exp(lc)
                        terms.append(0.5 * (pb - pc) * (lb - lc))
                else:
                    cur_role = "base" if base_leaves is not None else "cf"
                    partner_role = "cf" if cur_role == "base" else "base"
                    cur_leaves = base_leaves if base_leaves is not None else cf_leaves
                    assert cur_leaves is not None
                    partner_cache = self._kyc_cctpo_leaf_cache.get((pid, partner_role), {})
                    for lf, l_cur in cur_leaves.items():
                        lc_clamped = l_cur.clamp(min=-15.0, max=0.0)
                        p_cur = torch.exp(lc_clamped)
                        if lf in partner_cache:
                            l_part_val, p_part_val = partner_cache[lf]
                            terms.append(0.5 * (p_cur - p_part_val) * (lc_clamped - l_part_val))
                    self._kyc_cctpo_leaf_cache[(pid, cur_role)] = {
                        lf: (float(val.detach().clamp(min=-15.0, max=0.0).item()), float(torch.exp(val.detach().clamp(min=-15.0, max=0.0)).item()))
                        for lf, val in cur_leaves.items()
                    }

            if not terms:
                return zero_loss
            return torch.stack(terms).mean()

        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            needs_custom = (
                self._kyc_custom_loss_type in {"dapo", "cispo", "sapo"}
                or (self._kyc_use_cds_po and "cds_po_advantages_tok" in inputs)
                or (
                    self._kyc_use_cctpo
                    and self._kyc_cctpo_inv_weight > 0.0
                    and "cctpo_row_idx" in inputs
                )
            )
            if not needs_custom:
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )

            prompt_ids = inputs["prompt_ids"]
            prompt_mask = inputs["prompt_mask"]
            completion_ids = inputs["completion_ids"]
            completion_mask = inputs["completion_mask"]
            input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
            logits_to_keep = completion_ids.size(1)

            if hasattr(super(KYCGRPOTrainer, self), "_get_per_token_logps_and_entropies"):
                logps_out = self._get_per_token_logps_and_entropies(
                    model, input_ids, attention_mask, logits_to_keep
                )
                per_token_logps = logps_out[0] if isinstance(logps_out, tuple) else logps_out
            elif hasattr(self, "_get_per_token_logps"):
                per_token_logps = self._get_per_token_logps(
                    model, input_ids, attention_mask, logits_to_keep
                )
            else:
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                logits = logits[:, :-1, :]
                logits = logits[:, -logits_to_keep:, :]
                temp = max(1e-5, float(getattr(self, "temperature", 1.0) or 1.0))
                per_token_logps = _chunked_selective_log_softmax(
                    logits,
                    completion_ids,
                    chunk_size=logprob_chunk_size,
                    temperature=temp,
                )

            old_logps = inputs.get("old_per_token_logps")
            if old_logps is None:
                old_logps = per_token_logps.detach()

            if "cds_po_advantages_tok" in inputs:
                advantages = inputs["cds_po_advantages_tok"]
                if advantages.dim() == 2 and advantages.size(1) != logits_to_keep:
                    advantages = advantages[:, :logits_to_keep]
            else:
                advantages = inputs["advantages"].unsqueeze(1)

            log_ratio = per_token_logps - old_logps
            ratio = torch.exp(log_ratio)
            eps_low = float(getattr(self.args, "epsilon", 0.2) or 0.2)
            eps_high = float(getattr(self.args, "epsilon_high", 0.28) or 0.28)

            if self._kyc_custom_loss_type == "cispo":
                is_weight = ratio.detach().clamp(max=1.0 + eps_high)
                per_token_loss = -(is_weight * per_token_logps * advantages)
            elif self._kyc_custom_loss_type == "sapo":
                tau = torch.where(advantages > 0, 1.0, 1.05)
                per_token_loss = -((4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0)) * advantages)
            else:
                # Standard PPO/GRPO/DAPO clipped surrogate supporting per-token advantages
                coef_1 = ratio
                coef_2 = torch.clamp(coef_1, 1.0 - eps_low, 1.0 + eps_high)
                if bool(cfg.get("use_tis", False)):
                    tis_cap = float(cfg.get("tis_cap", 2.5))
                    coef_1 = coef_1.clamp(max=tis_cap)
                    coef_2 = coef_2.clamp(max=tis_cap)
                per_token_loss = -torch.minimum(coef_1 * advantages, coef_2 * advantages)

            mask = completion_mask.to(dtype=per_token_loss.dtype)
            if (
                getattr(self, "use_vllm", False)
                and getattr(self, "vllm_importance_sampling_correction", False)
                and "sampling_per_token_logps" in inputs
            ):
                sampling_logps = inputs["sampling_per_token_logps"]
                if sampling_logps.size(1) != logits_to_keep:
                    sampling_logps = sampling_logps[:, :logits_to_keep]
                is_diff = torch.nan_to_num((old_logps - sampling_logps) * mask, nan=0.0)
                clip_max = float(
                    getattr(
                        self,
                        "vllm_importance_sampling_clip_max",
                        getattr(self, "vllm_importance_sampling_cap", cfg.get("tis_cap", 2.5)),
                    )
                    or cfg.get("tis_cap", 2.5)
                )
                is_ratio = torch.clamp(torch.exp(is_diff), max=clip_max)
                per_token_loss = per_token_loss * is_ratio

            beta = float(getattr(self.args, "beta", 0.0) or 0.0)
            ref_logps = inputs.get("ref_per_token_logps")
            if beta > 0.0 and ref_logps is not None:
                kl_diff = ref_logps - per_token_logps
                per_token_kl = torch.exp(kl_diff) - kl_diff - 1.0
                per_token_loss = per_token_loss + beta * per_token_kl

            if self.kyc_loss_type == "dr_grpo":
                max_comp = int(getattr(self, "max_completion_length", logits_to_keep) or logits_to_keep)
                denom = float(max(1, per_token_loss.size(0) * max_comp))
                loss = (per_token_loss * mask).sum() / denom
            elif self.kyc_loss_type in {"grpo", "sapo"}:
                loss = ((per_token_loss * mask).sum(-1) / mask.sum(-1).clamp(min=1.0)).mean()
            else:
                loss = (per_token_loss * mask).sum() / mask.sum().clamp(min=1.0)

            if (
                self._kyc_use_cctpo
                and self._kyc_cctpo_inv_weight > 0.0
                and "cctpo_row_idx" in inputs
            ):
                inv_loss = self._compute_cctpo_inv_loss(
                    per_token_logps, completion_mask, inputs["cctpo_row_idx"]
                )
                loss = loss + self._kyc_cctpo_inv_weight * inv_loss

            return (loss, None) if return_outputs else loss

    save_steps = int(cfg.get("save_steps", 0))
    save_total_limit = int(cfg.get("save_total_limit", 2))
    save_kwargs: dict[str, Any] = (
        {
            "save_strategy": "steps",
            "save_steps": save_steps,
            "save_total_limit": save_total_limit,
        }
        if save_steps > 0
        else {"save_strategy": "no"}
    )
    callbacks = [build_modal_commit_callback(out_dir)] if (save_steps > 0 and is_main) else []

    grpo_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "learning_rate": cfg["lr"],
        "beta": cfg["beta"],
        "warmup_ratio": cfg["warmup_ratio"],
        "lr_scheduler_type": cfg["lr_scheduler_type"],
        "loss_type": trl_loss_type,
        "scale_rewards": cfg["scale_rewards"],
        "epsilon_high": cfg["epsilon_high"],
        "max_grad_norm": cfg["max_grad_norm"],
        "mask_truncated_completions": cfg["mask_truncated_completions"],
        "num_train_epochs": cfg["epochs"],
        "per_device_train_batch_size": cfg["batch_size"],
        "gradient_accumulation_steps": effective_grad_accum,
        "dataloader_drop_last": True,
        "num_generations": cfg["num_generations"],
        "max_prompt_length": cfg["max_prompt_len"],
        "max_completion_length": cfg["max_completion_len"],
        "temperature": cfg["temperature"],
        "bf16": cfg["bf16"],
        "fp16": not cfg["bf16"],
        "gradient_checkpointing": use_grad_ckpt,
        "logging_steps": 1,
        "report_to": "none",
        "seed": cfg["seed"],
        **save_kwargs,
    }
    if use_grad_ckpt:
        grpo_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if world_size > 1:
        grpo_kwargs["ddp_find_unused_parameters"] = False
    if bool(cfg.get("vllm_enable_prefix_caching", True)):
        grpo_kwargs["vllm_enable_prefix_caching"] = True
    if bool(cfg.get("use_liger_loss", False)):
        import importlib.util

        liger_available = importlib.util.find_spec("liger_kernel") is not None
        if (
            liger_available
            and custom_loss_type is None
            and not use_cds_po
            and not use_cctpo
        ):
            grpo_kwargs["use_liger_loss"] = True
        else:
            print(
                f"[grpo_rlvr] NOTE: --use-liger-loss skipped (liger_available={liger_available}, "
                f"custom_loss_type={custom_loss_type}, use_cds_po={use_cds_po}, use_cctpo={use_cctpo}); "
                f"using chunked log-softmax (chunk_size={logprob_chunk_size}).",
                flush=True,
            )
    if cfg.get("use_tis"):
        grpo_kwargs["vllm_importance_sampling_correction"] = True
        grpo_kwargs["vllm_importance_sampling_cap"] = float(cfg.get("tis_cap", 2.5))
        grpo_kwargs["vllm_importance_sampling_clip_max"] = float(cfg.get("tis_cap", 2.5))
    if use_gdpo:
        grpo_kwargs["reward_weights"] = gdpo_weights
    if cfg.get("max_steps", -1) > 0:
        grpo_kwargs["max_steps"] = int(cfg["max_steps"])
    vllm_colocate_active = False
    vllm_server_active = False
    vllm_mode = str(cfg.get("vllm_mode", "colocate"))
    if vllm_mode == "server":
        grpo_kwargs["use_vllm"] = True
        grpo_kwargs["vllm_mode"] = "server"
        grpo_kwargs["vllm_server_host"] = str(cfg.get("vllm_server_host", "127.0.0.1"))
        grpo_kwargs["vllm_server_port"] = int(cfg.get("vllm_server_port", 8000))
        vllm_server_active = True
    elif cfg["use_vllm_colocate"]:
        ok, reason = _check_vllm_colocate_available(GRPOConfig)
        if ok:
            # vLLM colocate uses external_launcher (uniproc_executor), which reads
            # PyTorch distributed env vars even in single-GPU non-torchrun containers.
            os.environ.setdefault("RANK", "0")
            os.environ.setdefault("LOCAL_RANK", "0")
            os.environ.setdefault("WORLD_SIZE", "1")
            os.environ.setdefault("LOCAL_WORLD_SIZE", "1")
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", "29500")
            grpo_kwargs["use_vllm"] = True
            grpo_kwargs["vllm_mode"] = "colocate"
            grpo_kwargs["vllm_gpu_memory_utilization"] = float(
                cfg.get("vllm_gpu_memory_utilization", 0.35)
            )
            vllm_colocate_active = True
        else:
            print(
                f"[grpo_rlvr] WARNING: --use-vllm-colocate requested but unavailable ({reason}); "
                "falling back to HF generate.",
                flush=True,
            )

    filtered_grpo_kwargs = _filter_kwargs(GRPOConfig, grpo_kwargs)
    vllm_prefix_cache = bool(cfg.get("vllm_enable_prefix_caching", True))
    vllm_kv_dtype = str(cfg.get("vllm_kv_cache_dtype", "auto"))
    if vllm_colocate_active:
        trainer = None
        last_exc: Exception | None = None
        kv_attempts = [vllm_kv_dtype, "auto"] if vllm_kv_dtype != "auto" else ["auto"]
        for kv_try in kv_attempts:
            try:
                grpo_args = GRPOConfig(**filtered_grpo_kwargs)
                with _patch_vllm_llm_kwargs(
                    enable_prefix_caching=vllm_prefix_cache,
                    kv_cache_dtype=kv_try,
                ):
                    trainer = KYCGRPOTrainer(
                        model=model,
                        processing_class=tokenizer,
                        reward_funcs=reward_funcs,
                        args=grpo_args,
                        train_dataset=ds,
                        callbacks=callbacks,
                    )
                vllm_kv_dtype = kv_try
                break
            except Exception as exc:
                last_exc = exc
                print(
                    f"[grpo_rlvr] WARNING: vLLM colocate init failed with kv_cache_dtype={kv_try} "
                    f"({type(exc).__name__}: {exc})",
                    flush=True,
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if trainer is None:
            print(
                f"[grpo_rlvr] WARNING: vLLM colocate init failed ({type(last_exc).__name__}: {last_exc}); "
                "retrying with HF generate.",
                flush=True,
            )
            filtered_grpo_kwargs.pop("use_vllm", None)
            filtered_grpo_kwargs.pop("vllm_mode", None)
            filtered_grpo_kwargs.pop("vllm_gpu_memory_utilization", None)
            vllm_colocate_active = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            grpo_args = GRPOConfig(**filtered_grpo_kwargs)
            trainer = KYCGRPOTrainer(
                model=model,
                processing_class=tokenizer,
                reward_funcs=reward_funcs,
                args=grpo_args,
                train_dataset=ds,
                callbacks=callbacks,
            )
    else:
        grpo_args = GRPOConfig(**filtered_grpo_kwargs)
        trainer = KYCGRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=reward_funcs,
            args=grpo_args,
            train_dataset=ds,
            callbacks=callbacks,
        )
    print(
        f"[grpo_rlvr] Starting trainer.train(): world_size={world_size} rank={rank} "
        f"vllm_colocate_active={vllm_colocate_active} "
        f"vllm_server_active={vllm_server_active} vllm_kv_cache_dtype={vllm_kv_dtype} "
        f"vllm_prefix_cache={vllm_prefix_cache} gradient_checkpointing={use_grad_ckpt} "
        f"logprob_chunk_size={logprob_chunk_size} use_gdpo={use_gdpo} "
        f"filter_zero_std_groups={filter_zero_std} "
        f"loss_type={cfg['loss_type']} beta={cfg['beta']} lr={cfg['lr']} "
        f"save_steps={save_steps}",
        flush=True,
    )
    resolved_resume = resolve_resume_checkpoint(out_dir, cfg.get("resume_from_checkpoint"))
    if resolved_resume:
        print(f"[grpo_rlvr] Resuming from checkpoint: {resolved_resume}", flush=True)
        train_output = trainer.train(resume_from_checkpoint=resolved_resume)
    else:
        train_output = trainer.train()

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()

    # Save adapter / checkpoint to out_dir FIRST so adapter_config.json is always preserved.
    trainer.save_model(str(out_dir))
    if is_main:
        tokenizer.save_pretrained(str(out_dir))
        if processor is not None:
            try:
                processor.save_pretrained(str(out_dir))
            except Exception:
                pass

    merged_dir: str | None = None
    trained_model = getattr(trainer, "model", model)
    if cfg["mode"] == "lora" and cfg["merge"] and is_main:
        if hasattr(trainer, "accelerator"):
            try:
                trained_model = trainer.accelerator.unwrap_model(trained_model)
            except Exception:
                pass
        merged_model = trained_model.merge_and_unload()
        if hasattr(merged_model, "config"):
            if hasattr(merged_model.config, "use_cache"):
                merged_model.config.use_cache = True
            if hasattr(merged_model.config, "get_text_config"):
                text_cfg = merged_model.config.get_text_config()
                if hasattr(text_cfg, "use_cache"):
                    text_cfg.use_cache = True
        merged_path = out_dir / "merged"
        merged_path.mkdir(parents=True, exist_ok=True)
        merged_model.save_pretrained(str(merged_path))
        tokenizer.save_pretrained(str(merged_path))
        if processor is not None:
            try:
                processor.save_pretrained(str(merged_path))
            except Exception:
                pass
        merged_dir = str(merged_path)
    elif cfg["mode"] == "lora" and cfg["merge"]:
        merged_dir = str(out_dir / "merged")

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()

    log_history = list(getattr(trainer.state, "log_history", []) or [])
    reward_vals = [
        float(entry["reward"])
        for entry in log_history
        if isinstance(entry, dict) and isinstance(entry.get("reward"), (int, float))
    ]
    runtime_s = round(time.perf_counter() - t0, 2)
    meta = {
        **cfg,
        "vllm_colocate_active": vllm_colocate_active,
        "vllm_server_active": vllm_server_active,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
        "global_step": int(getattr(train_output, "global_step", 0)),
        "train_loss": float(getattr(train_output, "training_loss", 0.0)),
        "reward_first": reward_vals[0] if reward_vals else None,
        "reward_last": reward_vals[-1] if reward_vals else None,
        "reward_mean": round(sum(reward_vals) / len(reward_vals), 6) if reward_vals else None,
        "num_logged_steps": len(reward_vals),
        "runtime_seconds": runtime_s,
        "estimated_gpu_cost_usd": _estimate_gpu_cost(runtime_s, cfg["gpu_hourly_usd"]),
        "resumed_from_checkpoint": resolved_resume,
        "merged_dir": merged_dir,
        "dry_run": False,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8") if is_main else None
    return meta


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.train.grpo_rlvr",
        description="Stage 4 GRPO RLVR training (Direct RL & Warm-Started RL ablation branches).",
    )
    parser.add_argument("--base-model", type=str, required=True, help="Base or Stage 2 HF model ID / path.")
    parser.add_argument(
        "--init-model-path",
        type=Path,
        default=None,
        help="Optional Stage 3 SFT/DPO merged model or LoRA adapter dir (warm-started RL branch).",
    )
    parser.add_argument("--data", type=Path, required=True, help="GRPO prompt JSONL from data_prep grpo-prompts.")
    parser.add_argument("--eval-cases", type=Path, default=None, help="EvalCase JSONL backing reward computation.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--mode", choices=("lora", "full"), default="lora", help="Parameter mode.")
    parser.add_argument(
        "--reward-preset",
        choices=("full", "strict_binary", "hillclimb"),
        default="full",
        help="Reward shaping preset passed to kyc.rl.rewards.",
    )
    parser.add_argument("--require-think", action="store_true", help="Require <think>...</think> block in reward.")
    parser.add_argument("--num-generations", type=int, choices=(4, 6, 8), default=8, help="Rollouts per prompt.")
    parser.add_argument("--use-vllm-colocate", action="store_true", help="Enable colocated vLLM rollout generation.")
    parser.add_argument(
        "--vllm-enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Explicitly enable vLLM prefix caching during GRPO rollouts (default: True).",
    )
    parser.add_argument(
        "--vllm-kv-cache-dtype",
        choices=("auto", "fp8"),
        default="auto",
        help="vLLM KV cache dtype ('auto' or 'fp8').",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable gradient checkpointing (pass --no-gradient-checkpointing on H200 for ~30%% faster backward).",
    )
    parser.add_argument(
        "--logprob-chunk-size",
        type=int,
        default=256,
        help="Sequence chunk size for memory-efficient chunked log-softmax (0 disables chunking).",
    )
    parser.add_argument(
        "--use-liger-loss",
        action="store_true",
        help="Opt-in Liger fused GRPO loss when liger_kernel is installed and standard TRL loss is active.",
    )
    parser.add_argument(
        "--debug-samples",
        action="store_true",
        help="Print diagnostic step-0 rollout sample heads/tails and prompt tail per rank.",
    )
    parser.add_argument(
        "--vllm-mode",
        choices=("colocate", "server"),
        default="colocate",
        help="vLLM rollout engine mode: 'colocate' or 'server'.",
    )
    parser.add_argument(
        "--vllm-server-host",
        type=str,
        default="127.0.0.1",
        help="vLLM server host when --vllm-mode server is used.",
    )
    parser.add_argument(
        "--vllm-server-port",
        type=int,
        default=8000,
        help="vLLM server port when --vllm-mode server is used.",
    )
    parser.add_argument(
        "--vllm-gpu-memory-utilization",
        type=float,
        default=0.35,
        help="GPU memory utilization fraction for colocated vLLM engine.",
    )
    parser.add_argument(
        "--use-gdpo",
        action="store_true",
        help="Use 4-channel GDPO per-channel group normalization instead of scalar GRPO.",
    )
    parser.add_argument(
        "--filter-zero-std-groups",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask zero-std prompt groups and rescale active advantages (DAPO filter_groups, default: True).",
    )
    parser.add_argument(
        "--loss-type",
        choices=("grpo", "dr_grpo", "dapo", "bnpo", "cispo", "sapo"),
        default="dr_grpo",
        help="RLVR policy loss variant (default: dr_grpo).",
    )
    parser.add_argument(
        "--scale-rewards",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Divide advantage by group std (default: False for Dr. GRPO).",
    )
    parser.add_argument(
        "--epsilon-high",
        type=float,
        default=0.28,
        help="Upper PPO/DAPO clip bound (Clip-Higher, default: 0.28).",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="Gradient clipping max norm (default: 1.0).",
    )
    parser.add_argument(
        "--use-tis",
        action="store_true",
        help="Enable truncated importance sampling correction for vLLM/HF logprob mismatch.",
    )
    parser.add_argument(
        "--tis-cap",
        type=float,
        default=2.5,
        help="Truncated importance sampling cap when --use-tis is enabled (default: 2.5).",
    )
    parser.add_argument(
        "--use-cds-po",
        action="store_true",
        help="Enable CDS-PO Causal-DAG token-level span credit assignment and self-entailment.",
    )
    parser.add_argument(
        "--cds-po-eta",
        type=float,
        default=0.30,
        help="Self-entailment reward weight eta in CDS-PO (<= 0.35, default: 0.30).",
    )
    parser.add_argument(
        "--cds-po-gamma",
        type=float,
        default=0.50,
        help="Blame-gated downstream propagation factor gamma in CDS-PO (default: 0.50).",
    )
    parser.add_argument(
        "--use-cctpo",
        action="store_true",
        help="Enable CCTPO paired counterfactual twin separation & invariant-leaf locality.",
    )
    parser.add_argument(
        "--cctpo-margin-weight",
        type=float,
        default=0.15,
        help="CCTPO flipped-leaf separation hinge/bonus weight (default: 0.15).",
    )
    parser.add_argument(
        "--cctpo-inv-weight",
        type=float,
        default=0.05,
        help="CCTPO enum-only invariant-leaf symmetric KL penalty weight (default: 0.05).",
    )
    parser.add_argument(
        "--mask-truncated-completions",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask length-truncated rollouts out of policy loss (default: True).",
    )
    parser.add_argument("--warmup-ratio", type=float, default=0.05, help="LR warmup ratio.")
    parser.add_argument(
        "--lr-scheduler-type",
        type=str,
        default="cosine",
        help="LR scheduler type (default: cosine).",
    )
    parser.add_argument("--lora-r", type=int, default=32, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha.")
    parser.add_argument("--lr", type=float, default=5e-6, help="Learning rate.")
    parser.add_argument("--beta", type=float, default=0.0, help="GRPO KL penalty coefficient (default: 0.0 for v2).")
    parser.add_argument("--epochs", type=float, default=1.0, help="Number of epochs.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Optional optimizer step cap (-1 runs full --epochs).",
    )
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size.")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--max-prompt-len", type=int, default=3584, help="Max prompt length (default: 3584).")
    parser.add_argument("--max-completion-len", type=int, default=1536, help="Max completion length.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Rollout sampling temperature.")
    parser.add_argument("--bf16", action="store_true", help="Train in bfloat16.")
    parser.add_argument("--gpu-hourly-usd", type=float, default=2.49, help="GPU hourly rate for cost estimate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--save-steps",
        type=int,
        default=25,
        help="Save periodic checkpoints every N optimizer steps (0 disables mid-run checkpoints).",
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=2,
        help="Maximum number of periodic checkpoints to keep on disk.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Resume training from 'auto' (latest checkpoint-* in --out-dir) or an explicit path.",
    )
    parser.add_argument("--merge", action="store_true", help="Merge LoRA adapter after RL training.")
    parser.add_argument("--dry-run", action="store_true", help="Validate args/data and print config JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = build_grpo_config(args)
    if args.dry_run:
        print(json.dumps({**cfg, "dry_run": True}, indent=2))
        return 0
    meta = _run_grpo(cfg)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
