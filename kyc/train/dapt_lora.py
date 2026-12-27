"""Stage 2 Domain Adaptation (DAPT) script — LoRA or Full FT.

Supports continued pretraining JSONL (``{"text": ...}``) and instruction-QA SFT
JSONL (``{"messages": [...]}``) produced by ``kyc.train.data_prep dapt``.
Heavy GPU packages (``torch``, ``transformers``, ``peft``, ``trl``, ``datasets``,
``unsloth``) are imported lazily inside ``_run_training`` so ``--help`` and
``--dry-run`` run cleanly on CPU-only macOS environments.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import time
from pathlib import Path
from typing import Any

_THINK_CLOSE_SINGLE_NL_RE = re.compile(r"</think>\r?\n(?!\r?\n)", re.IGNORECASE)


def _normalize_think_separator(text: str) -> str:
    """Normalize ``</think>\\n`` to ``</think>\\n\\n`` matching Qwen3's chat_template."""
    if "</think>" not in text.lower():
        return text
    return _THINK_CLOSE_SINGLE_NL_RE.sub("</think>\n\n", text)

LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

MODAL_VOLUME_NAME = "kyc-take-home-vol"
MODAL_VOLUME_PREFIX = "/vol/kyc"


def should_commit_modal_volume(out_dir: str | Path) -> bool:
    """Return True only when ``out_dir`` points inside the persistent Modal volume."""
    norm = Path(out_dir).as_posix().rstrip("/")
    return norm == MODAL_VOLUME_PREFIX or norm.startswith(f"{MODAL_VOLUME_PREFIX}/")


def commit_modal_volume_if_needed(
    out_dir: str | Path,
    *,
    volume_name: str = MODAL_VOLUME_NAME,
    modal_module: Any | None = None,
) -> bool:
    """Commit the Modal volume after checkpoint saves; silently no-ops locally or in tests."""
    if not should_commit_modal_volume(out_dir):
        return False
    mod = modal_module
    if mod is None:
        try:
            import modal as mod  # type: ignore[import-not-found]
        except ImportError:
            return False
    try:
        mod.Volume.from_name(volume_name).commit()
        return True
    except Exception as exc:  # pragma: no cover - defensive against transient RPC issues
        print(f"[warn] Modal volume commit skipped after save in {out_dir}: {exc}", flush=True)
        return False


def build_modal_commit_callback(
    out_dir: str | Path,
    *,
    volume_name: str = MODAL_VOLUME_NAME,
) -> Any:
    """Construct a lightweight ``TrainerCallback`` that commits the Modal volume on ``on_save``."""
    from transformers import TrainerCallback

    target_dir = Path(out_dir)

    class _ModalVolumeCommitCallback(TrainerCallback):
        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if int(os.environ.get("RANK", "0")) == 0:
                commit_modal_volume_if_needed(target_dir, volume_name=volume_name)
            return control

    return _ModalVolumeCommitCallback()


def mask_prompt_labels(
    prompt_ids: list[int],
    completion_ids: list[int],
    max_seq_len: int,
) -> dict[str, list[int]]:
    """Combine prompt and completion token IDs while masking 100% of prompt labels to ``-100``."""
    if max_seq_len < 1:
        raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}.")
    if not completion_ids:
        raise ValueError("completion_ids must be non-empty for completion-only SFT.")

    kept_completion = list(completion_ids[:max_seq_len])
    prompt_budget = max_seq_len - len(kept_completion)
    kept_prompt = list(prompt_ids[-prompt_budget:]) if prompt_budget > 0 else []

    input_ids = kept_prompt + kept_completion
    attention_mask = [1] * len(input_ids)
    labels = ([-100] * len(kept_prompt)) + kept_completion
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def _render_sft_prompt_and_completion(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    enable_thinking: bool = False,
) -> tuple[str, str]:
    """Split a chat ``messages`` or ``prompt``/``completion`` row into ``(prompt_text, completion_text)``."""
    eos = getattr(tokenizer, "eos_token", None) or ""
    if "prompt" in row and "completion" in row:
        prompt_val = row["prompt"]
        comp_val = row["completion"]
        if isinstance(prompt_val, list):
            try:
                prompt_text = tokenizer.apply_chat_template(
                    prompt_val,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=enable_thinking,
                )
            except TypeError:
                prompt_text = tokenizer.apply_chat_template(
                    prompt_val,
                    tokenize=False,
                    add_generation_prompt=True,
                )
        else:
            prompt_text = str(prompt_val)
        if isinstance(comp_val, list):
            comp_str = "".join(str(m.get("content", "")) for m in comp_val if isinstance(m, dict))
        else:
            comp_str = str(comp_val)
        comp_str = _normalize_think_separator(comp_str)
        completion_text = comp_str if (eos and comp_str.endswith(eos)) else f"{comp_str}{eos}"
        return prompt_text, completion_text

    messages = row["messages"]
    if not isinstance(messages, list) or len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError("SFT messages row must contain >=2 turns ending with an 'assistant' turn.")
    prompt_msgs = messages[:-1]
    assistant_content = _normalize_think_separator(str(messages[-1].get("content", "")))
    try:
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
    completion_text = (
        assistant_content
        if (eos and assistant_content.endswith(eos))
        else f"{assistant_content}{eos}"
    )
    return prompt_text, completion_text


class CompletionOnlyPadCollator:
    """Dynamic-padding collator preserving ``-100`` ignore labels for completion-only SFT."""

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        labels: list[list[int]] = []
        has_weights = any("loss_weights" in f for f in features)
        loss_weights: list[list[float]] = []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(list(f["input_ids"]) + [self.pad_token_id] * pad_n)
            attention_mask.append(list(f["attention_mask"]) + [0] * pad_n)
            labels.append(list(f["labels"]) + [-100] * pad_n)
            if has_weights:
                raw_w = f.get("loss_weights")
                if raw_w is None:
                    row_w = [1.0 if lbl != -100 else 0.0 for lbl in f["labels"]]
                else:
                    row_w = list(raw_w)
                loss_weights.append(row_w + [0.0] * pad_n)
        batch: dict[str, Any] = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        if has_weights:
            batch["loss_weights"] = torch.tensor(loss_weights, dtype=torch.float32)
        return batch


def inspect_jsonl_dataset(path: Path) -> tuple[int, str]:
    """Validate JSONL file existence and detect ``'pt'`` (``text``) vs ``'sft'`` (``messages`` or ``prompt``/``completion``)."""
    if not path.is_file():
        raise FileNotFoundError(f"Training dataset not found: {path}")
    count = 0
    detected: str | None = None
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
            if "messages" in obj or ("prompt" in obj and "completion" in obj):
                fmt = "sft"
            elif "text" in obj:
                fmt = "pt"
            else:
                raise ValueError(
                    f"Row {line_no} in {path} must contain 'text' (pt), 'messages' (sft), or 'prompt'+'completion' (sft)."
                )
            if detected is None:
                detected = fmt
            elif detected != fmt:
                raise ValueError(f"Mixed dataset formats in {path}: saw both {detected!r} and {fmt!r}.")
            count += 1
    if count == 0 or detected is None:
        raise ValueError(f"Dataset file {path} contains zero records.")
    return count, detected


def _estimate_gpu_cost(runtime_seconds: float, hourly_rate_usd: float) -> float:
    return round((max(0.0, runtime_seconds) / 3600.0) * max(0.0, hourly_rate_usd), 6)


def _count_params(model: Any) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return int(trainable), int(total)


def build_dapt_config(args: argparse.Namespace) -> dict[str, Any]:
    """Validate CLI args & dataset and return a reproducible config dictionary."""
    if args.lr <= 0:
        raise ValueError(f"--lr must be positive, got {args.lr}.")
    if args.epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {args.epochs}.")
    if args.max_seq_len < 128:
        raise ValueError(f"--max-seq-len must be >= 128, got {args.max_seq_len}.")
    if args.mode == "lora" and args.lora_r <= 0:
        raise ValueError(f"--lora-r must be positive in lora mode, got {args.lora_r}.")
    if args.batch_size <= 0 or args.grad_accum <= 0:
        raise ValueError("--batch-size and --grad-accum must be positive.")
    if args.save_steps < 0:
        raise ValueError(f"--save-steps must be >= 0, got {args.save_steps}.")
    if args.save_total_limit < 1:
        raise ValueError(f"--save-total-limit must be >= 1, got {args.save_total_limit}.")

    num_records, data_format = inspect_jsonl_dataset(args.data)
    steps_per_epoch = max(1, (num_records + args.batch_size * args.grad_accum - 1) // (args.batch_size * args.grad_accum))
    est_total_steps = max(1, int(round(steps_per_epoch * args.epochs)))

    return {
        "stage": "stage2_dapt",
        "base_model": args.base_model,
        "data": str(args.data),
        "data_format": data_format,
        "num_records": num_records,
        "out_dir": str(args.out_dir),
        "mode": args.mode,
        "lora_r": args.lora_r if args.mode == "lora" else None,
        "lora_alpha": args.lora_alpha if args.mode == "lora" else None,
        "lora_dropout": args.lora_dropout if args.mode == "lora" else None,
        "lr": args.lr,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "max_seq_len": args.max_seq_len,
        "warmup_ratio": args.warmup_ratio,
        "weight_decay": args.weight_decay,
        "bf16": bool(args.bf16),
        "use_unsloth": bool(args.use_unsloth),
        "merge": bool(args.merge),
        "completion_only": bool(args.completion_only and data_format == "sft"),
        "save_steps": int(args.save_steps),
        "save_total_limit": int(args.save_total_limit),
        "seed": args.seed,
        "gpu_hourly_usd": args.gpu_hourly_usd,
        "estimated_total_steps": est_total_steps,
    }


def _filter_kwargs(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    """Filter kwargs against ``cls.__init__`` signature for cross-version TRL/Transformers safety."""
    sig = inspect.signature(cls.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _render_sft_messages(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Apply chat template with ``enable_thinking=False`` when supported (e.g. Qwen3)."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
        )


def _run_training(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute Stage 2 DAPT on GPU (lazy imports)."""
    import torch
    from datasets import load_dataset
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    t0 = time.perf_counter()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = int(os.environ.get("RANK", "0")) == 0
    ddp_kwargs: dict[str, Any] = {"ddp_find_unused_parameters": False} if world_size > 1 else {}
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    torch_dtype = torch.bfloat16 if cfg["bf16"] else torch.float16

    if cfg["use_unsloth"] and cfg["mode"] == "lora":
        from unsloth import FastLanguageModel

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg["base_model"],
            max_seq_length=cfg["max_seq_len"],
            dtype=torch_dtype,
            load_in_4bit=False,
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg["lora_r"],
            lora_alpha=cfg["lora_alpha"],
            lora_dropout=cfg["lora_dropout"],
            target_modules=list(LORA_TARGET_MODULES),
            random_state=cfg["seed"],
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(
            cfg["base_model"],
            torch_dtype=torch_dtype,
            attn_implementation="sdpa",
        )
        model.config.use_cache = False
        if cfg["mode"] == "lora":
            from peft import LoraConfig, get_peft_model

            peft_cfg = LoraConfig(
                r=cfg["lora_r"],
                lora_alpha=cfg["lora_alpha"],
                lora_dropout=cfg["lora_dropout"],
                target_modules=list(LORA_TARGET_MODULES),
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, peft_cfg)
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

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
    completion_tokens_ratio: float | None = None
    trunc_counter = {"count": 0}

    if cfg["data_format"] == "sft" and cfg.get("completion_only", True):
        def _tokenize_completion_only(row: dict[str, Any]) -> dict[str, list[int]]:
            prompt_text, completion_text = _render_sft_prompt_and_completion(tokenizer, row)
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            comp_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
            if len(prompt_ids) + len(comp_ids) > cfg["max_seq_len"]:
                trunc_counter["count"] += 1
            return mask_prompt_labels(prompt_ids, comp_ids, cfg["max_seq_len"])

        tok_ds = ds.map(_tokenize_completion_only, remove_columns=ds.column_names)
        total_tok = sum(len(x) for x in tok_ds["labels"])
        unmasked_tok = sum(sum(1 for lbl in x if lbl != -100) for x in tok_ds["labels"])
        completion_tokens_ratio = round(unmasked_tok / max(1, total_tok), 4)

        train_kwargs: dict[str, Any] = {
            "output_dir": str(out_dir),
            "num_train_epochs": cfg["epochs"],
            "per_device_train_batch_size": cfg["batch_size"],
            "gradient_accumulation_steps": cfg["grad_accum"],
            "learning_rate": cfg["lr"],
            "warmup_ratio": cfg["warmup_ratio"],
            "weight_decay": cfg["weight_decay"],
            "bf16": cfg["bf16"],
            "fp16": not cfg["bf16"],
            "gradient_checkpointing": True,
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
        trainer = Trainer(
            model=model,
            args=trainer_args,
            train_dataset=tok_ds,
            data_collator=CompletionOnlyPadCollator(pad_token_id=tokenizer.pad_token_id),
            callbacks=callbacks,
        )
    elif cfg["data_format"] == "sft":
        from trl import SFTConfig, SFTTrainer

        def _render(row: dict[str, Any]) -> dict[str, str]:
            if "messages" in row:
                return {"text": _render_sft_messages(tokenizer, row["messages"])}
            p_txt, c_txt = _render_sft_prompt_and_completion(tokenizer, row)
            return {"text": p_txt + c_txt}

        ds = ds.map(_render, remove_columns=ds.column_names)
        sft_kwargs: dict[str, Any] = {
            "output_dir": str(out_dir),
            "num_train_epochs": cfg["epochs"],
            "per_device_train_batch_size": cfg["batch_size"],
            "gradient_accumulation_steps": cfg["grad_accum"],
            "learning_rate": cfg["lr"],
            "warmup_ratio": cfg["warmup_ratio"],
            "weight_decay": cfg["weight_decay"],
            "bf16": cfg["bf16"],
            "fp16": not cfg["bf16"],
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "dataset_text_field": "text",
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
        trainer_args = SFTConfig(**_filter_kwargs(SFTConfig, sft_kwargs))
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=ds,
            args=trainer_args,
            callbacks=callbacks,
        )
    else:
        def _tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
            return tokenizer(
                batch["text"],
                truncation=True,
                max_length=cfg["max_seq_len"],
                padding=False,
            )

        tok_ds = ds.map(_tokenize, batched=True, remove_columns=ds.column_names)
        train_kwargs = {
            "output_dir": str(out_dir),
            "num_train_epochs": cfg["epochs"],
            "per_device_train_batch_size": cfg["batch_size"],
            "gradient_accumulation_steps": cfg["grad_accum"],
            "learning_rate": cfg["lr"],
            "warmup_ratio": cfg["warmup_ratio"],
            "weight_decay": cfg["weight_decay"],
            "bf16": cfg["bf16"],
            "fp16": not cfg["bf16"],
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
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
        trainer = Trainer(
            model=model,
            args=trainer_args,
            train_dataset=tok_ds,
            data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
            callbacks=callbacks,
        )

    train_output = trainer.train()

    merged_dir: str | None = None
    trained_model = getattr(trainer, "model", model)
    if cfg["mode"] == "lora" and cfg["merge"]:
        # Always save adapter to out_dir before merge_and_unload().
        trainer.save_model(str(out_dir))
        if is_main:
            tokenizer.save_pretrained(str(out_dir))
            unwrapped = (
                trainer.accelerator.unwrap_model(trained_model)
                if hasattr(trainer, "accelerator")
                else trained_model
            )
            merged_model = unwrapped.merge_and_unload()
            if hasattr(merged_model, "config") and hasattr(merged_model.config, "use_cache"):
                merged_model.config.use_cache = True
            merged_path = out_dir / "merged"
            merged_path.mkdir(parents=True, exist_ok=True)
            merged_model.save_pretrained(str(merged_path))
            tokenizer.save_pretrained(str(merged_path))
            merged_dir = str(merged_path)
    else:
        if hasattr(trained_model, "config") and hasattr(trained_model.config, "use_cache"):
            trained_model.config.use_cache = True
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = True
        trainer.save_model(str(out_dir))
        if is_main:
            tokenizer.save_pretrained(str(out_dir))

    runtime_s = round(time.perf_counter() - t0, 2)
    meta = {
        **cfg,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
        "global_step": int(getattr(train_output, "global_step", 0)),
        "train_loss": float(getattr(train_output, "training_loss", 0.0)),
        "completion_tokens_ratio": completion_tokens_ratio,
        "num_truncated_rows": trunc_counter["count"],
        "runtime_seconds": runtime_s,
        "estimated_gpu_cost_usd": _estimate_gpu_cost(runtime_s, cfg["gpu_hourly_usd"]),
        "merged_dir": merged_dir,
        "dry_run": False,
    }
    if is_main:
        (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.train.dapt_lora",
        description="Stage 2 Domain Adaptation (LoRA or Full FT) for KYC/AML.",
    )
    parser.add_argument("--base-model", type=str, required=True, help="HF model ID or local path.")
    parser.add_argument("--data", type=Path, required=True, help="DAPT JSONL ({text} or {messages}).")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for weights/adapter + train_meta.json.")
    parser.add_argument("--mode", choices=("lora", "full"), default="lora", help="Training mode.")
    parser.add_argument("--lora-r", type=int, default=32, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate.")
    parser.add_argument("--epochs", type=float, default=2.0, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device batch size.")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps.")
    parser.add_argument("--max-seq-len", type=int, default=2048, help="Maximum sequence length.")
    parser.add_argument("--warmup-ratio", type=float, default=0.05, help="Warmup ratio.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument("--bf16", action="store_true", help="Train in bfloat16.")
    parser.add_argument("--use-unsloth", action="store_true", help="Use Unsloth fast LoRA path.")
    parser.add_argument("--gpu-hourly-usd", type=float, default=1.29, help="GPU hourly rate for cost estimate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--completion-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mask system/user prompt tokens to -100 so loss is computed only on assistant completion tokens (default: True for SFT).",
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
    parser.add_argument("--merge", action="store_true", help="Merge LoRA adapter into base weights after training.")
    parser.add_argument("--dry-run", action="store_true", help="Validate args/data and print config JSON without GPU imports.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = build_dapt_config(args)
    if args.dry_run:
        print(json.dumps({**cfg, "dry_run": True}, indent=2))
        return 0
    meta = _run_training(cfg)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
