"""Stage 3 SFT & DPO post-training script (LoRA or Full FT, PEFT/TRL or Unsloth).

Supports clean ablations via ``--adapter-path``:
- Omit ``--adapter-path`` to train fresh from ``--base-model``.
- Pass a Stage 2 domain adapter path to stack/resume SFT or DPO training.

Heavy GPU packages are imported lazily inside training functions so ``--help``
and ``--dry-run`` execute cleanly on CPU-only machines.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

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

from kyc.schema import RequiredAction
from kyc.train.dapt_lora import (
    CompletionOnlyPadCollator,
    _filter_kwargs,
    _normalize_think_separator,
    _render_sft_prompt_and_completion,
    build_modal_commit_callback,
    mask_prompt_labels,
)

_DISCRETE_ADJUDICATION_VALUES: tuple[str, ...] = (
    "approve",
    "reject",
    "escalate",
    "low",
    "medium",
    "high",
    "consistent",
    "mismatch",
    "unreadable",
    "true_match",
    "false_positive",
    "needs_review",
    *(a.value for a in RequiredAction),
)
_QUOTED_VALUE_RE = re.compile(
    r'"(' + "|".join(re.escape(v) for v in _DISCRETE_ADJUDICATION_VALUES) + r')"'
)
_BOOL_VALUE_RE = re.compile(r":\s*(true|false)\b")


def compute_completion_loss_weights(
    tokenizer: Any,
    completion_text: str,
    prompt_len: int,
    completion_ids: list[int],
    max_seq_len: int,
    weight: float,
) -> list[float]:
    """Build per-token loss weights matching ``mask_prompt_labels`` alignment."""
    kept_comp_len = min(len(completion_ids), max_seq_len)
    prompt_budget = max_seq_len - kept_comp_len
    kept_prompt_len = min(prompt_len, prompt_budget) if prompt_budget > 0 else 0

    comp_weights = [1.0] * kept_comp_len
    if weight <= 1.0 or kept_comp_len == 0:
        return ([0.0] * kept_prompt_len) + comp_weights

    # Restrict span search to post-</think> JSON if </think> is present.
    close_idx = completion_text.lower().rfind("</think>")
    search_start = close_idx + len("</think>") if close_idx != -1 else 0

    spans: list[tuple[int, int]] = []
    for m in _QUOTED_VALUE_RE.finditer(completion_text, pos=search_start):
        spans.append(m.span(1))
    for m in _BOOL_VALUE_RE.finditer(completion_text, pos=search_start):
        spans.append(m.span(1))

    if spans:
        matched_via_offsets = False
        try:
            enc = tokenizer(
                completion_text,
                add_special_tokens=False,
                return_offsets_mapping=True,
            )
            offsets = enc.get("offset_mapping") if isinstance(enc, dict) else None
            if offsets and len(offsets) >= kept_comp_len:
                matched_via_offsets = True
                for tok_idx in range(kept_comp_len):
                    ts, te = offsets[tok_idx]
                    if te <= ts:
                        continue
                    if any(te > s and ts < e for s, e in spans):
                        comp_weights[tok_idx] = float(weight)
        except (TypeError, NotImplementedError):
            matched_via_offsets = False

        if not matched_via_offsets:
            # Fallback sub-sequence match when tokenizer lacks offset_mapping.
            kept_ids = completion_ids[:kept_comp_len]
            tok_search_start = 0
            if search_start > 0:
                try:
                    end_pat = tokenizer("</think>", add_special_tokens=False)["input_ids"]
                except TypeError:
                    end_pat = []
                if end_pat:
                    elen = len(end_pat)
                    for idx in range(kept_comp_len - elen, -1, -1):
                        if kept_ids[idx : idx + elen] == end_pat:
                            tok_search_start = idx + elen
                            break
                if tok_search_start == 0:
                    try:
                        prefix_ids = tokenizer(
                            completion_text[:search_start],
                            add_special_tokens=False,
                        )["input_ids"]
                        tok_search_start = min(kept_comp_len, len(prefix_ids))
                    except TypeError:
                        tok_search_start = 0
            for val in (*_DISCRETE_ADJUDICATION_VALUES, "true", "false"):
                for variant in (val, f'"{val}"', f" {val}"):
                    try:
                        pat = tokenizer(variant, add_special_tokens=False)["input_ids"]
                    except TypeError:
                        pat = []
                    if not pat:
                        continue
                    plen = len(pat)
                    for i in range(tok_search_start, kept_comp_len - plen + 1):
                        if kept_ids[i : i + plen] == pat:
                            for j in range(i, i + plen):
                                comp_weights[j] = float(weight)

    return ([0.0] * kept_prompt_len) + comp_weights


def compute_dpo_edit_mask(
    chosen_ids: list[int],
    rejected_ids: list[int],
    *,
    tokenizer: Any = None,
    unchanged_weight: float = 0.1,
) -> tuple[list[float], list[float]]:
    """Compute token-level edit masks over ``(chosen_ids, rejected_ids)``.

    Changed tokens (``replace``/``delete``/``insert`` via ``difflib.SequenceMatcher``)
    and discrete JSON adjudication value tokens receive weight ``1.0``; identical
    unchanged tokens receive ``unchanged_weight`` (default ``0.1``).
    """
    c_len = len(chosen_ids)
    r_len = len(rejected_ids)
    c_mask = [float(unchanged_weight)] * c_len
    r_mask = [float(unchanged_weight)] * r_len

    matcher = difflib.SequenceMatcher(None, chosen_ids, rejected_ids, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            for i in range(i1, i2):
                c_mask[i] = 1.0
            for j in range(j1, j2):
                r_mask[j] = 1.0

    if tokenizer is not None:
        for ids, mask in ((chosen_ids, c_mask), (rejected_ids, r_mask)):
            if not ids:
                continue
            try:
                decoded = tokenizer.decode(ids, skip_special_tokens=False)
            except Exception:
                decoded = ""
            if decoded:
                val_weights = compute_completion_loss_weights(
                    tokenizer,
                    decoded,
                    0,
                    ids,
                    len(ids),
                    2.0,
                )
                for idx, w in enumerate(val_weights[: len(mask)]):
                    if w > 1.0:
                        mask[idx] = 1.0

    if c_len > 0 and all(w <= 0.0 for w in c_mask):
        c_mask = [1.0] * c_len
    if r_len > 0 and all(w <= 0.0 for w in r_mask):
        r_mask = [1.0] * r_len
    return c_mask, r_mask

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
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
)


def is_qwen35_config(config_obj: Any = None, model_id: str | None = None) -> bool:
    """Return True when ``config_obj`` or ``model_id`` identifies a Qwen3.5 conditional-gen model."""
    if config_obj is not None:
        model_type = str(getattr(config_obj, "model_type", "") or "").lower()
        if "qwen3_5" in model_type:
            return True
        archs = getattr(config_obj, "architectures", None) or []
        if any("qwen3_5" in str(a).lower() for a in archs):
            return True
        return False
    low = (model_id or "").lower()
    return "qwen3.5" in low or "qwen3_5" in low


def _freeze_vision_parameters(model: Any) -> int:
    """Freeze all visual/vision_tower parameters for text-only Qwen3.5 training."""
    frozen = 0
    if not hasattr(model, "named_parameters"):
        return frozen
    for name, param in model.named_parameters():
        low = name.lower()
        if "visual" in low or "vision" in low:
            param.requires_grad_(False)
            frozen += 1
    return frozen


def _select_lora_target_modules(model: Any, *, is_qwen35: bool) -> list[str]:
    """Select LoRA target modules; for Qwen3.5, strictly target text attention/MLP/DeltaNet layers."""
    if not is_qwen35:
        return list(LORA_TARGET_MODULES)
    if not hasattr(model, "named_modules"):
        return list(QWEN35_TEXT_LORA_TARGET_MODULES)
    text_hits: set[str] = set()
    vision_collision = False
    for name, _ in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in QWEN35_TEXT_LORA_TARGET_MODULES:
            continue
        low = name.lower()
        if "visual" in low or "vision" in low:
            vision_collision = True
        else:
            text_hits.add(leaf)
    if vision_collision:
        # Scope explicitly to full text-module paths if any leaf name collided with vision.
        return [
            name
            for name, _ in model.named_modules()
            if name.rsplit(".", 1)[-1] in QWEN35_TEXT_LORA_TARGET_MODULES
            and "visual" not in name.lower()
            and "vision" not in name.lower()
        ]
    if text_hits:
        return [m for m in QWEN35_TEXT_LORA_TARGET_MODULES if m in text_hits]
    return list(QWEN35_TEXT_LORA_TARGET_MODULES)


def _set_use_cache(model: Any, enabled: bool) -> None:
    """Set ``use_cache`` on ``model.config`` and nested ``text_config`` (for Qwen3.5)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = enabled
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "use_cache"):
        text_cfg.use_cache = enabled


def inspect_task_dataset(path: Path, task: str) -> int:
    """Validate JSONL rows for ``task='sft'`` (``messages``) or ``task='dpo'`` (``prompt/chosen/rejected``)."""
    if not path.is_file():
        raise FileNotFoundError(f"Training dataset not found: {path}")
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
            if task == "sft":
                msgs = obj.get("messages")
                has_pc = "prompt" in obj and "completion" in obj
                if not has_pc and (not isinstance(msgs, list) or len(msgs) < 2):
                    raise ValueError(
                        f"SFT row {line_no} in {path} must contain 'messages' (>=2 turns) or 'prompt'+'completion'."
                    )
            elif task == "dpo":
                missing = [k for k in ("prompt", "chosen", "rejected") if k not in obj]
                if missing:
                    raise ValueError(
                        f"DPO row {line_no} in {path} missing required keys: {missing}."
                    )
            else:
                raise ValueError(f"Unsupported task {task!r}.")
            count += 1
    if count == 0:
        raise ValueError(f"Dataset file {path} contains zero records.")
    return count


def _count_params(model: Any) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return int(trainable), int(total)


def _estimate_gpu_cost(runtime_seconds: float, hourly_rate_usd: float) -> float:
    return round((max(0.0, runtime_seconds) / 3600.0) * max(0.0, hourly_rate_usd), 6)


def _default_lr(task: str, mode: str) -> float:
    if task == "dpo":
        return 5e-6
    return 1e-4 if mode == "lora" else 2e-5


_CHAT_TEMPLATE_MARKERS: tuple[str, ...] = (
    "<|im_start|>",
    "<|start_header_id|>",
    "<|begin_of_text|>",
    "<start_of_turn>",
    "<|user|>",
    "<|assistant|>",
    "<|system|>",
    "[INST]",
)


def _is_already_chat_templated(prompt: str) -> bool:
    """Return True if a string prompt already contains chat-template role markers."""
    return any(marker in prompt for marker in _CHAT_TEMPLATE_MARKERS)


def _normalize_dpo_row(
    row: dict[str, Any],
    tokenizer: Any,
    *,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    """Render DPO prompts (message list or raw non-templated string) with explicit enable_thinking."""
    out = dict(row)
    prompt = row.get("prompt")
    if isinstance(prompt, list):
        out["prompt"] = _render_chat_prompt_safe(
            tokenizer,
            prompt,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    elif isinstance(prompt, str) and not _is_already_chat_templated(prompt):
        out["prompt"] = _render_chat_prompt_safe(
            tokenizer,
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )

    for key in ("chosen", "rejected"):
        val = row.get(key)
        if isinstance(val, list):
            parts = [
                str(m.get("content", ""))
                for m in val
                if isinstance(m, dict) and m.get("role") == "assistant"
            ]
            text = parts[-1] if parts else str(val[-1].get("content", "") if val else "")
        elif isinstance(val, str):
            text = val
        else:
            continue
        if enable_thinking:
            text = _normalize_think_separator(text)
        eos = getattr(tokenizer, "eos_token", None) or ""
        out[key] = text if (not eos or text.endswith(eos)) else text + eos
    return out


def _render_chat_prompt_safe(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool = False,
) -> str:
    """Apply chat template, passing ``enable_thinking`` only when tokenizer supports it."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def build_sft_dpo_config(args: argparse.Namespace) -> dict[str, Any]:
    """Validate CLI args/data and return a reproducible Stage 3 config dict."""
    num_records = inspect_task_dataset(args.data, args.task)
    if args.adapter_path is not None and not args.adapter_path.exists():
        raise FileNotFoundError(f"--adapter-path does not exist: {args.adapter_path}")
    if args.beta <= 0:
        raise ValueError(f"--beta must be positive, got {args.beta}.")
    if args.max_seq_len < 128:
        raise ValueError(f"--max-seq-len must be >= 128, got {args.max_seq_len}.")
    if args.max_prompt_len < 64:
        raise ValueError(f"--max-prompt-len must be >= 64, got {args.max_prompt_len}.")
    if args.rpo_alpha < 0:
        raise ValueError(f"--rpo-alpha must be non-negative, got {args.rpo_alpha}.")
    if args.warmup_ratio < 0 or args.warmup_ratio >= 1.0:
        raise ValueError(f"--warmup-ratio must be in [0, 1), got {args.warmup_ratio}.")
    if args.weight_decay < 0:
        raise ValueError(f"--weight-decay must be non-negative, got {args.weight_decay}.")
    if args.mode == "lora" and args.lora_r <= 0:
        raise ValueError(f"--lora-r must be positive in lora mode, got {args.lora_r}.")
    if args.batch_size <= 0 or args.grad_accum <= 0:
        raise ValueError("--batch-size and --grad-accum must be positive.")
    if args.save_steps < 0:
        raise ValueError(f"--save-steps must be >= 0, got {args.save_steps}.")
    if args.save_total_limit < 1:
        raise ValueError(f"--save-total-limit must be >= 1, got {args.save_total_limit}.")
    if args.max_grad_norm < 0:
        raise ValueError(f"--max-grad-norm must be >= 0, got {args.max_grad_norm}.")
    if args.decision_token_weight <= 0:
        raise ValueError(f"--decision-token-weight must be positive, got {args.decision_token_weight}.")
    if not (0.0 <= args.dpo_edit_mask_weight <= 1.0):
        raise ValueError(
            f"--dpo-edit-mask-weight must be in [0.0, 1.0], got {args.dpo_edit_mask_weight}."
        )
    if args.max_steps == 0 or args.max_steps < -1:
        raise ValueError(f"--max-steps must be -1 or >= 1, got {args.max_steps}.")

    lr = args.lr if args.lr is not None else _default_lr(args.task, args.mode)
    if lr <= 0:
        raise ValueError(f"--lr must be positive, got {lr}.")
    epochs = args.epochs if args.epochs is not None else (1.0 if args.task == "dpo" else 2.0)
    if epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {epochs}.")

    if args.mode == "lora" and args.adapter_path is None:
        ref_policy_mode = "peft_base_equals_loaded_model"
    elif args.adapter_path is not None:
        ref_policy_mode = "stacked_adapter"
    else:
        ref_policy_mode = "implicit_full_model"

    steps_per_epoch = max(
        1, (num_records + args.batch_size * args.grad_accum - 1) // (args.batch_size * args.grad_accum)
    )
    return {
        "stage": f"stage3_{args.task}",
        "task": args.task,
        "mode": args.mode,
        "base_model": args.base_model,
        "adapter_path": str(args.adapter_path) if args.adapter_path else None,
        "ablation_origin": "stacked_adapter" if args.adapter_path else "from_base",
        "ref_policy_mode": ref_policy_mode if args.task == "dpo" else None,
        "data": str(args.data),
        "num_records": num_records,
        "out_dir": str(args.out_dir),
        "lr": lr,
        "lr_scheduler_type": args.lr_scheduler_type,
        "max_grad_norm": float(args.max_grad_norm),
        "epochs": epochs,
        "max_steps": int(args.max_steps),
        "beta": args.beta if args.task == "dpo" else None,
        "dpo_loss_type": args.dpo_loss_type if args.task == "dpo" else None,
        "dpo_edit_mask": bool(args.dpo_edit_mask and args.task == "dpo"),
        "dpo_edit_mask_weight": float(args.dpo_edit_mask_weight) if args.task == "dpo" else None,
        "rpo_alpha": args.rpo_alpha if args.task == "dpo" else None,
        "decision_token_weight": float(args.decision_token_weight),
        "require_think": bool(args.require_think),
        "warmup_ratio": float(args.warmup_ratio),
        "weight_decay": float(args.weight_decay),
        "gradient_checkpointing": bool(args.gradient_checkpointing),
        "lora_r": args.lora_r if args.mode == "lora" else None,
        "lora_alpha": args.lora_alpha if args.mode == "lora" else None,
        "lora_dropout": args.lora_dropout if args.mode == "lora" else None,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "max_seq_len": args.max_seq_len,
        "max_prompt_len": args.max_prompt_len if args.task == "dpo" else None,
        "bf16": bool(args.bf16),
        "use_unsloth": bool(args.use_unsloth),
        "merge": bool(args.merge),
        "completion_only": bool(args.completion_only and args.task == "sft"),
        "save_steps": int(args.save_steps),
        "save_total_limit": int(args.save_total_limit),
        "resume_from_checkpoint": args.resume_from_checkpoint,
        "seed": args.seed,
        "gpu_hourly_usd": args.gpu_hourly_usd,
        "estimated_total_steps": (
            int(args.max_steps)
            if int(args.max_steps) > 0
            else max(1, int(round(steps_per_epoch * epochs)))
        ),
    }


def _load_tokenizer_safe(model_path: str) -> Any:
    """Load AutoTokenizer, handling transformers 5.x ``extra_special_tokens`` list -> dict compat."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_path, use_fast=True)
    except AttributeError as exc:
        src_dir = Path(model_path)
        tok_cfg_path = src_dir / "tokenizer_config.json"
        if not tok_cfg_path.is_file() or "keys" not in str(exc):
            raise
        compat_dir = Path(tempfile.mkdtemp(prefix="kyc_tok_compat_"))
        tok_files = (
            "tokenizer.json",
            "tokenizer.model",
            "vocab.json",
            "merges.txt",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "chat_template.jinja",
        )
        for fname in tok_files:
            src_file = src_dir / fname
            if src_file.is_file():
                shutil.copy2(src_file, compat_dir / fname)

        compat_cfg_path = compat_dir / "tokenizer_config.json"
        tok_cfg = json.loads(compat_cfg_path.read_text(encoding="utf-8"))
        extra = tok_cfg.get("extra_special_tokens")
        if isinstance(extra, list):
            tok_cfg["extra_special_tokens"] = {str(t): str(t) for t in extra}
            compat_cfg_path.write_text(
                json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            try:
                return AutoTokenizer.from_pretrained(str(compat_dir), use_fast=True)
            except Exception:
                tok_cfg.pop("extra_special_tokens", None)
                compat_cfg_path.write_text(
                    json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                return AutoTokenizer.from_pretrained(str(compat_dir), use_fast=True)
        raise


def _load_model_and_tokenizer(cfg: dict[str, Any]) -> tuple[Any, Any]:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    torch_dtype = torch.bfloat16 if cfg["bf16"] else torch.float16
    adapter_path = cfg["adapter_path"]

    model_cfg = None
    auto_cfg_cls = getattr(transformers, "AutoConfig", None)
    if auto_cfg_cls is not None:
        try:
            model_cfg = auto_cfg_cls.from_pretrained(cfg["base_model"])
        except Exception:
            model_cfg = None
    qwen35_detected = is_qwen35_config(model_cfg, cfg["base_model"])

    if cfg["use_unsloth"] and cfg["mode"] == "lora" and not qwen35_detected:
        from unsloth import FastLanguageModel

        load_source = adapter_path or cfg["base_model"]
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=load_source,
            max_seq_length=cfg["max_seq_len"],
            dtype=torch_dtype,
            load_in_4bit=False,
        )
        if not adapter_path:
            model = FastLanguageModel.get_peft_model(
                model,
                r=cfg["lora_r"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=cfg["lora_dropout"],
                target_modules=list(LORA_TARGET_MODULES),
                random_state=cfg["seed"],
            )
    else:
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        tokenizer = _load_tokenizer_safe(cfg["base_model"])
        loader_cls = AutoModelForCausalLM
        if qwen35_detected:
            try:
                from transformers import AutoModelForImageTextToText

                loader_cls = AutoModelForImageTextToText
            except ImportError:
                loader_cls = AutoModelForCausalLM

        load_kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "attn_implementation": "sdpa",
        }
        if world_size == 1:
            load_kwargs["device_map"] = "auto"

        try:
            model = loader_cls.from_pretrained(cfg["base_model"], **load_kwargs)
        except Exception:
            if loader_cls is AutoModelForCausalLM:
                raise
            model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], **load_kwargs)

        _set_use_cache(model, False)
        if qwen35_detected:
            frozen_vis = _freeze_vision_parameters(model)
            print(
                f"[sft_dpo] Loaded Qwen3.5 ({type(model).__name__}); "
                f"froze {frozen_vis} visual parameter tensors for text-only training.",
                flush=True,
            )

        if adapter_path:
            from peft import PeftModel

            if cfg["mode"] == "full":
                model = PeftModel.from_pretrained(model, adapter_path).merge_and_unload()
            else:
                model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
        elif cfg["mode"] == "lora":
            from peft import LoraConfig, get_peft_model

            if qwen35_detected and hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            target_modules = _select_lora_target_modules(model, is_qwen35=qwen35_detected)
            peft_cfg = LoraConfig(
                r=cfg["lora_r"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=cfg["lora_dropout"],
                target_modules=target_modules,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, peft_cfg)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def _run_training(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute Stage 3 SFT or DPO training on GPU (lazy imports)."""
    from datasets import load_dataset

    t0 = time.perf_counter()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = int(os.environ.get("RANK", "0")) == 0
    ddp_kwargs: dict[str, Any] = {"ddp_find_unused_parameters": False} if world_size > 1 else {}
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = _load_model_and_tokenizer(cfg)
    trainable_params, total_params = _count_params(model)
    ds = load_dataset("json", data_files=cfg["data"], split="train")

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
    callbacks = [build_modal_commit_callback(out_dir)] if save_steps > 0 else []
    trunc_counter = {"count": 0}

    if cfg["task"] == "sft" and cfg.get("completion_only", True):
        from transformers import Trainer, TrainingArguments

        enable_thinking = bool(cfg.get("require_think", False))
        decision_weight = float(cfg.get("decision_token_weight", 1.0))

        def _tokenize_completion_only(row: dict[str, Any]) -> dict[str, Any]:
            prompt_text, completion_text = _render_sft_prompt_and_completion(
                tokenizer,
                row,
                enable_thinking=enable_thinking,
            )
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            comp_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
            if len(prompt_ids) + len(comp_ids) > cfg["max_seq_len"]:
                trunc_counter["count"] += 1
            packed = mask_prompt_labels(prompt_ids, comp_ids, cfg["max_seq_len"])
            if decision_weight > 1.0:
                packed["loss_weights"] = compute_completion_loss_weights(
                    tokenizer,
                    completion_text,
                    len(prompt_ids),
                    comp_ids,
                    cfg["max_seq_len"],
                    decision_weight,
                )
            return packed

        tok_ds = ds.map(_tokenize_completion_only, remove_columns=ds.column_names)
        train_kwargs: dict[str, Any] = {
            "output_dir": str(out_dir),
            "num_train_epochs": cfg["epochs"],
            "max_steps": int(cfg.get("max_steps", -1)),
            "per_device_train_batch_size": cfg["batch_size"],
            "gradient_accumulation_steps": cfg["grad_accum"],
            "learning_rate": cfg["lr"],
            "lr_scheduler_type": cfg["lr_scheduler_type"],
            "max_grad_norm": cfg["max_grad_norm"],
            "warmup_ratio": cfg["warmup_ratio"],
            "weight_decay": cfg["weight_decay"],
            "group_by_length": True,
            "bf16": cfg["bf16"],
            "fp16": not cfg["bf16"],
            "gradient_checkpointing": bool(cfg["gradient_checkpointing"]),
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "remove_unused_columns": False,
            "optim": "adamw_torch_fused",
            "dataloader_num_workers": 4,
            "dataloader_pin_memory": True,
            "logging_steps": 5,
            "report_to": "none",
            "seed": cfg["seed"],
            **ddp_kwargs,
            **save_kwargs,
        }
        trainer_args = TrainingArguments(**_filter_kwargs(TrainingArguments, train_kwargs))
        trainer_cls: type = Trainer
        if decision_weight > 1.0:
            class _DecisionWeightedSFTTrainer(Trainer):  # type: ignore[valid-type, misc]
                def compute_loss(
                    self,
                    model: Any,
                    inputs: dict[str, Any],
                    return_outputs: bool = False,
                    num_items_in_batch: Any = None,
                ) -> Any:
                    import torch.nn.functional as F

                    loss_weights = inputs.pop("loss_weights", None)
                    labels = inputs.get("labels")
                    outputs = model(**inputs)
                    if loss_weights is None or labels is None:
                        loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
                        return (loss, outputs) if return_outputs else loss
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                    shift_logits = logits[..., :-1, :].contiguous()
                    shift_labels = labels[..., 1:].contiguous()
                    per_tok = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        reduction="none",
                        ignore_index=-100,
                    ).view(shift_labels.shape)
                    shift_w = loss_weights[..., 1:].contiguous().to(per_tok.dtype)
                    valid_mask = (shift_labels != -100).to(per_tok.dtype)
                    eff_w = shift_w * valid_mask
                    loss = (per_tok * eff_w).sum() / eff_w.sum().clamp_min(1.0)
                    return (loss, outputs) if return_outputs else loss

            trainer_cls = _DecisionWeightedSFTTrainer

        trainer = trainer_cls(
            model=model,
            args=trainer_args,
            train_dataset=tok_ds,
            data_collator=CompletionOnlyPadCollator(pad_token_id=tokenizer.pad_token_id),
            callbacks=callbacks,
        )
    elif cfg["task"] == "sft":
        from trl import SFTConfig, SFTTrainer

        enable_thinking = bool(cfg.get("require_think", False))

        def _render_sft(row: dict[str, Any]) -> dict[str, str]:
            if "messages" in row:
                return {
                    "text": _render_chat_prompt_safe(
                        tokenizer,
                        row["messages"],
                        add_generation_prompt=False,
                        enable_thinking=enable_thinking,
                    )
                }
            p_txt, c_txt = _render_sft_prompt_and_completion(
                tokenizer,
                row,
                enable_thinking=enable_thinking,
            )
            return {"text": p_txt + c_txt}

        ds = ds.map(_render_sft)
        sft_kwargs: dict[str, Any] = {
            "output_dir": str(out_dir),
            "num_train_epochs": cfg["epochs"],
            "max_steps": int(cfg.get("max_steps", -1)),
            "per_device_train_batch_size": cfg["batch_size"],
            "gradient_accumulation_steps": cfg["grad_accum"],
            "learning_rate": cfg["lr"],
            "lr_scheduler_type": cfg["lr_scheduler_type"],
            "max_grad_norm": cfg["max_grad_norm"],
            "warmup_ratio": cfg["warmup_ratio"],
            "weight_decay": cfg["weight_decay"],
            "group_by_length": True,
            "gradient_checkpointing": bool(cfg["gradient_checkpointing"]),
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "bf16": cfg["bf16"],
            "fp16": not cfg["bf16"],
            "max_length": cfg["max_seq_len"],
            "max_seq_length": cfg["max_seq_len"],
            "optim": "adamw_torch_fused",
            "dataloader_num_workers": 4,
            "dataloader_pin_memory": True,
            "logging_steps": 5,
            "report_to": "none",
            "seed": cfg["seed"],
            **ddp_kwargs,
            **save_kwargs,
        }
        sft_cfg = SFTConfig(**_filter_kwargs(SFTConfig, sft_kwargs))
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=ds,
            args=sft_cfg,
            callbacks=callbacks,
        )
    else:
        from trl import DPOConfig, DPOTrainer

        enable_thinking = bool(cfg.get("require_think", False))

        if len(ds) > 0:
            ds = ds.map(
                lambda row: _normalize_dpo_row(
                    row,
                    tokenizer,
                    enable_thinking=enable_thinking,
                )
            )

        dpo_kwargs: dict[str, Any] = {
            "output_dir": str(out_dir),
            "beta": cfg["beta"],
            "loss_type": cfg.get("dpo_loss_type", "sigmoid"),
            "num_train_epochs": cfg["epochs"],
            "max_steps": int(cfg.get("max_steps", -1)),
            "per_device_train_batch_size": cfg["batch_size"],
            "gradient_accumulation_steps": cfg["grad_accum"],
            "learning_rate": cfg["lr"],
            "lr_scheduler_type": cfg["lr_scheduler_type"],
            "max_grad_norm": cfg["max_grad_norm"],
            "warmup_ratio": cfg["warmup_ratio"],
            "weight_decay": cfg["weight_decay"],
            "group_by_length": False,
            "gradient_checkpointing": bool(cfg["gradient_checkpointing"]),
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "bf16": cfg["bf16"],
            "fp16": not cfg["bf16"],
            "max_length": cfg["max_seq_len"],
            "max_prompt_length": cfg["max_prompt_len"],
            "optim": "adamw_torch_fused",
            "dataloader_num_workers": 4,
            "dataloader_pin_memory": True,
            "logging_steps": 5,
            "report_to": "none",
            "seed": cfg["seed"],
            **ddp_kwargs,
            **save_kwargs,
        }
        if cfg.get("rpo_alpha") is not None and float(cfg["rpo_alpha"]) > 0.0:
            dpo_kwargs["rpo_alpha"] = float(cfg["rpo_alpha"])
        dpo_cfg = DPOConfig(**_filter_kwargs(DPOConfig, dpo_kwargs))
        dpo_trainer_cls: type = DPOTrainer
        if cfg.get("dpo_edit_mask"):
            unchanged_w = float(cfg.get("dpo_edit_mask_weight", 0.1))

            class _EditMaskedDPOTrainer(DPOTrainer):  # type: ignore[valid-type, misc]
                def concatenated_forward(
                    self,
                    model: Any,
                    batch: dict[str, Any],
                    is_ref_model: bool = False,
                    **kwargs: Any,
                ) -> dict[str, Any]:
                    import torch
                    import torch.nn.functional as F

                    num_examples = batch["prompt_input_ids"].shape[0]
                    pad_val = getattr(self, "padding_value", getattr(self, "pad_token_id", 0))
                    concatenated_batch = self.concatenated_inputs(
                        batch, padding_value=pad_val
                    )
                    prompt_ids = concatenated_batch["prompt_input_ids"]
                    prompt_mask = concatenated_batch["prompt_attention_mask"]
                    comp_ids = concatenated_batch["completion_input_ids"]
                    comp_mask = concatenated_batch["completion_attention_mask"]

                    input_ids = torch.cat([prompt_ids, comp_ids], dim=1)
                    attention_mask = torch.cat([prompt_mask, comp_mask], dim=1)

                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]

                    prompt_len = prompt_ids.shape[1]
                    comp_len = comp_ids.shape[1]
                    start_pos = max(0, prompt_len - 1)
                    shift_logits = logits[:, start_pos : start_pos + comp_len, :].contiguous()
                    log_probs = F.log_softmax(shift_logits, dim=-1)
                    per_token_logps = torch.gather(
                        log_probs, dim=-1, index=comp_ids.unsqueeze(-1)
                    ).squeeze(-1)

                    # Build edit weights per (chosen, rejected) pair.
                    chosen_ids_b = batch["chosen_input_ids"]
                    chosen_mask_b = batch["chosen_attention_mask"]
                    rejected_ids_b = batch["rejected_input_ids"]
                    rejected_mask_b = batch["rejected_attention_mask"]

                    chosen_w_rows: list[list[float]] = []
                    rejected_w_rows: list[list[float]] = []
                    for i in range(num_examples):
                        c_valid_n = int(chosen_mask_b[i].sum().item())
                        r_valid_n = int(rejected_mask_b[i].sum().item())
                        c_toks = chosen_ids_b[i, :c_valid_n].tolist()
                        r_toks = rejected_ids_b[i, :r_valid_n].tolist()
                        cm, rm = compute_dpo_edit_mask(
                            c_toks,
                            r_toks,
                            tokenizer=self.processing_class,
                            unchanged_weight=unchanged_w,
                        )
                        cm = cm[:comp_len]
                        rm = rm[:comp_len]
                        chosen_w_rows.append(cm + [0.0] * max(0, comp_len - len(cm)))
                        rejected_w_rows.append(rm + [0.0] * max(0, comp_len - len(rm)))

                    edit_weights = torch.tensor(
                        chosen_w_rows + rejected_w_rows,
                        device=per_token_logps.device,
                        dtype=per_token_logps.dtype,
                    )
                    loss_mask = comp_mask.to(per_token_logps.dtype) * edit_weights

                    loss_type_val = getattr(self, "loss_type", "sigmoid")
                    is_ipo = (
                        ("ipo" in loss_type_val)
                        if isinstance(loss_type_val, (list, tuple))
                        else (loss_type_val == "ipo")
                    )
                    if is_ipo:
                        all_logps = (per_token_logps * loss_mask).sum(-1) / loss_mask.sum(-1).clamp_min(1.0)
                    else:
                        all_logps = (per_token_logps * loss_mask).sum(-1)

                    chosen_logps = all_logps[:num_examples]
                    rejected_logps = all_logps[num_examples:]

                    chosen_loss_mask = loss_mask[:num_examples]
                    chosen_per_tok = per_token_logps[:num_examples]
                    nll_loss = -(chosen_per_tok * chosen_loss_mask).sum() / chosen_loss_mask.sum().clamp_min(1.0)

                    c_bin = comp_mask[:num_examples].bool()
                    r_bin = comp_mask[num_examples:].bool()
                    chosen_logits = shift_logits[:num_examples][c_bin].mean() if c_bin.any() else shift_logits[:num_examples].mean()
                    rejected_logits = shift_logits[num_examples:][r_bin].mean() if r_bin.any() else shift_logits[num_examples:].mean()

                    return {
                        "chosen_logps": chosen_logps,
                        "rejected_logps": rejected_logps,
                        "mean_chosen_logits": chosen_logits,
                        "mean_rejected_logits": rejected_logits,
                        "nll_loss": nll_loss,
                    }

            dpo_trainer_cls = _EditMaskedDPOTrainer

        # ref_model=None ensures PEFT DPO uses the loaded --base-model as pi_ref
        # (so passing a merged SFT checkpoint as --base-model yields pi_ref == pi_SFT).
        trainer = dpo_trainer_cls(
            model=model,
            ref_model=None,
            args=dpo_cfg,
            train_dataset=ds,
            processing_class=tokenizer,
            callbacks=callbacks,
        )

    resolved_resume = resolve_resume_checkpoint(out_dir, cfg.get("resume_from_checkpoint"))
    if resolved_resume:
        print(f"[sft_dpo] Resuming from checkpoint: {resolved_resume}", flush=True)
        trainer.train(resume_from_checkpoint=resolved_resume)
    else:
        trainer.train()

    # Restore use_cache=True before full-FT save or merged LoRA export.
    if cfg["mode"] == "full":
        _set_use_cache(model, True)
        trained_model = getattr(trainer, "model", None)
        if trained_model is not None:
            _set_use_cache(trained_model, True)

    # Always save adapter / checkpoint to out_dir FIRST so downstream jobs expecting
    # adapter_config.json never crash even when --merge is also requested.
    trainer.save_model(str(out_dir))

    merged_dir: str | None = None
    if is_main:
        tokenizer.save_pretrained(str(out_dir))
        if is_qwen35_config(getattr(model, "config", None), cfg["base_model"]):
            try:
                from transformers import AutoProcessor

                AutoProcessor.from_pretrained(cfg["base_model"]).save_pretrained(
                    str(out_dir)
                )
            except Exception:
                pass
        if cfg["mode"] == "lora" and cfg["merge"]:
            unwrapped = (
                trainer.accelerator.unwrap_model(model)
                if hasattr(trainer, "accelerator") and world_size > 1
                else model
            )
            merged_model = unwrapped.merge_and_unload()
            _set_use_cache(merged_model, True)
            merged_path = out_dir / "merged"
            merged_path.mkdir(parents=True, exist_ok=True)
            merged_model.save_pretrained(str(merged_path))
            if is_qwen35_config(getattr(merged_model, "config", None), cfg["base_model"]):
                try:
                    from transformers import AutoProcessor

                    AutoProcessor.from_pretrained(cfg["base_model"]).save_pretrained(
                        str(merged_path)
                    )
                except Exception:
                    pass
            tokenizer.save_pretrained(str(merged_path))
            merged_dir = str(merged_path)

    runtime_s = round(time.perf_counter() - t0, 2)
    meta = {
        **cfg,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
        "num_truncated_rows": trunc_counter["count"] if cfg["task"] == "sft" else None,
        "runtime_seconds": runtime_s,
        "estimated_gpu_cost_usd": _estimate_gpu_cost(runtime_s, cfg["gpu_hourly_usd"]),
        "resumed_from_checkpoint": resolved_resume,
        "merged_dir": merged_dir,
        "dry_run": False,
    }
    if is_main:
        (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.train.sft_dpo",
        description="Stage 3 SFT & DPO training script (LoRA/Full FT, optional Stage 2 adapter stacking).",
    )
    parser.add_argument("--task", choices=("sft", "dpo"), required=True, help="Training task.")
    parser.add_argument("--mode", choices=("lora", "full"), default="lora", help="Parameter mode.")
    parser.add_argument("--base-model", type=str, required=True, help="Base HF model ID or local path.")
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=None,
        help="Optional Stage 2 LoRA adapter path to stack/resume (omit for clean from-base ablation).",
    )
    parser.add_argument("--data", type=Path, required=True, help="Prepared SFT or DPO JSONL dataset.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (task/mode-aware default if omitted).")
    parser.add_argument(
        "--lr-scheduler-type",
        type=str,
        default="cosine",
        help="LR scheduler type for SFT/DPO (default: cosine).",
    )
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=1.0,
        help="Maximum gradient norm clipping threshold (default: 1.0).",
    )
    parser.add_argument("--epochs", type=float, default=None, help="Epochs (default: 2.0 SFT, 1.0 DPO).")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Optional hard cap on optimizer steps (-1 uses --epochs; e.g. 5 for smoke tests).",
    )
    parser.add_argument("--beta", type=float, default=0.1, help="DPO KL beta penalty.")
    parser.add_argument(
        "--dpo-loss-type",
        choices=("sigmoid", "apo_zero", "ipo"),
        default="sigmoid",
        help="DPO preference loss type (default: sigmoid).",
    )
    parser.add_argument(
        "--dpo-edit-mask",
        action="store_true",
        help="Focus DPO gradients on changed/decision tokens and downweight identical shared tokens.",
    )
    parser.add_argument(
        "--dpo-edit-mask-weight",
        type=float,
        default=0.1,
        help="Weight in [0.0, 1.0] for unchanged identical tokens when --dpo-edit-mask is set (default: 0.1).",
    )
    parser.add_argument(
        "--rpo-alpha",
        type=float,
        default=0.3,
        help="DPO+NLL (IRPO/Smaug) loss weight for DPO runs (0.0 disables NLL term).",
    )
    parser.add_argument(
        "--decision-token-weight",
        type=float,
        default=1.0,
        help="Loss weight multiplier (>1.0) on discrete JSON adjudication value tokens in completion-only SFT.",
    )
    parser.add_argument(
        "--require-think",
        action="store_true",
        help="Enable <think> chat template formatting (default: False matching Qwen3 SFT/eval).",
    )
    parser.add_argument("--warmup-ratio", type=float, default=0.10, help="LR warmup ratio.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable gradient checkpointing (default: True).",
    )
    parser.add_argument("--lora-r", type=int, default=32, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device batch size.")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--max-seq-len", type=int, default=5120, help="Max sequence length.")
    parser.add_argument(
        "--max-prompt-len",
        type=int,
        default=3584,
        help="Max DPO prompt length (avoids TRL's 512-token truncation cliff).",
    )
    parser.add_argument("--bf16", action="store_true", help="Train in bfloat16.")
    parser.add_argument("--use-unsloth", action="store_true", help="Use Unsloth fast path for LoRA.")
    parser.add_argument("--gpu-hourly-usd", type=float, default=1.29, help="GPU hourly rate for cost estimate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--completion-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask system/user prompt tokens to -100 during SFT (default: True).",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=50,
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
    parser.add_argument("--merge", action="store_true", help="Merge LoRA weights into base model after training.")
    parser.add_argument("--dry-run", action="store_true", help="Validate args/data and print config JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = build_sft_dpo_config(args)
    if args.dry_run:
        print(json.dumps({**cfg, "dry_run": True}, indent=2))
        return 0
    meta = _run_training(cfg)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
