"""Task-vector, linear, SLERP, and TIES model soup merger (CPU & Modal Volume).

Supports merging two fine-tuned checkpoints (e.g. an aligned GRPO parent and an
EAOR-DPO/SFT checkpoint) on CPU locally or via a Modal container mounted to
``modal.Volume("kyc-take-home-vol")`` at ``/vol/kyc``:

- ``task_vector``:
    ``theta_soup = theta_base + alpha * (theta_a - theta_base) + (1 - alpha) * (theta_b - theta_base)``
- ``linear``:
    ``theta_soup = alpha * theta_a + (1 - alpha) * theta_b``
- ``slerp``:
    Spherical linear interpolation between ``theta_a`` and ``theta_b`` (or task vectors
    when ``--base-model`` is provided), with ``alpha`` weight on ``model_a``.
- ``ties``:
    Trim-Elect Sign-Disjoint Merge (TIES) on ``(theta_a - theta_base)`` and
    ``(theta_b - theta_base)`` weighted by ``alpha`` and ``(1 - alpha)``.

Heavy ``torch`` / ``transformers`` imports remain lazy so ``--help`` and
``--dry-run`` execute cleanly without GPU dependencies.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Final, Literal

APP_NAME: Final[str] = "kyc-model-soup"
VOLUME_NAME: Final[str] = "kyc-take-home-vol"
VOLUME_MOUNT: Final[str] = "/vol/kyc"

SOUP_METHODS: Final[tuple[str, ...]] = ("task_vector", "linear", "slerp", "ties")
SOUP_DTYPES: Final[tuple[str, ...]] = ("bfloat16", "float16", "float32")


def build_soup_config(args: argparse.Namespace) -> dict[str, Any]:
    """Validate CLI args and return a reproducible soup configuration dict."""
    if args.method not in SOUP_METHODS:
        raise ValueError(f"Unsupported method {args.method!r}; expected {SOUP_METHODS}.")
    if args.alpha < 0.0 or args.alpha > 1.0:
        raise ValueError(f"--alpha must be in [0.0, 1.0], got {args.alpha}.")
    if args.ties_density <= 0.0 or args.ties_density > 1.0:
        raise ValueError(f"--ties-density must be in (0.0, 1.0], got {args.ties_density}.")
    if args.method in {"task_vector", "ties"} and not args.base_model:
        raise ValueError(f"--base-model is required for method={args.method!r}.")

    return {
        "stage": "model_soup",
        "method": args.method,
        "base_model": args.base_model,
        "peft_parent": args.peft_parent,
        "model_a": args.model_a,
        "model_b": args.model_b,
        "alpha": float(args.alpha),
        "ties_density": float(args.ties_density),
        "dtype": args.dtype,
        "out_dir": str(args.out_dir),
        "modal": bool(args.modal),
    }


def _slerp_pair(t_a: Any, t_b: Any, alpha: float) -> Any:
    """Spherical linear interpolation with weight ``alpha`` on ``t_a`` and ``(1 - alpha)`` on ``t_b``."""
    import torch

    a_f = t_a.to(torch.float32)
    b_f = t_b.to(torch.float32)
    a_flat = a_f.reshape(-1)
    b_flat = b_f.reshape(-1)

    na = torch.linalg.vector_norm(a_flat)
    nb = torch.linalg.vector_norm(b_flat)
    if float(na.item()) < 1e-8 or float(nb.item()) < 1e-8:
        return alpha * a_f + (1.0 - alpha) * b_f

    dot = torch.clamp(torch.dot(a_flat / na, b_flat / nb), -1.0, 1.0)
    if abs(float(dot.item())) > 0.9995:
        return alpha * a_f + (1.0 - alpha) * b_f

    omega = math.acos(float(dot.item()))
    sin_omega = math.sin(omega)
    if abs(sin_omega) < 1e-8:
        return alpha * a_f + (1.0 - alpha) * b_f

    coeff_a = math.sin(alpha * omega) / sin_omega
    coeff_b = math.sin((1.0 - alpha) * omega) / sin_omega
    return coeff_a * a_f + coeff_b * b_f


def _trim_tensor_topk(delta: Any, density: float) -> Any:
    """Keep top-``density`` fraction of entries by magnitude in ``delta``."""
    import torch

    if density >= 1.0 or delta.numel() <= 1:
        return delta
    flat = delta.reshape(-1).abs()
    k = max(1, int(round(density * flat.numel())))
    if k >= flat.numel():
        return delta
    thresh = flat.topk(k, sorted=False).values.min()
    return torch.where(delta.abs() >= thresh, delta, torch.zeros_like(delta))


def _ties_pair(delta_a: Any, delta_b: Any, alpha: float, density: float) -> Any:
    """Trim-Elect Sign-Disjoint Merge on two task-vector deltas."""
    import torch

    da = _trim_tensor_topk(delta_a.to(torch.float32), density)
    db = _trim_tensor_topk(delta_b.to(torch.float32), density)
    elected_sign = torch.sign(alpha * da + (1.0 - alpha) * db)
    mask_a = (torch.sign(da) == elected_sign) & (elected_sign != 0)
    mask_b = (torch.sign(db) == elected_sign) & (elected_sign != 0)
    agree_a = torch.where(mask_a, da, torch.zeros_like(da))
    agree_b = torch.where(mask_b, db, torch.zeros_like(db))
    w_a = float(alpha)
    w_b = float(1.0 - alpha)
    weight_sum = mask_a.to(da.dtype) * w_a + mask_b.to(db.dtype) * w_b
    numer = w_a * agree_a + w_b * agree_b
    return torch.where(
        weight_sum > 0, numer / weight_sum.clamp(min=1e-12), torch.zeros_like(numer)
    )


def merge_state_dicts(
    *,
    state_a: dict[str, Any],
    state_b: dict[str, Any],
    state_base: dict[str, Any] | None = None,
    alpha: float = 0.5,
    method: Literal["task_vector", "linear", "slerp", "ties"] = "task_vector",
    ties_density: float = 0.5,
    target_dtype: Any = None,
) -> dict[str, Any]:
    """Merge two PyTorch state dicts via ``task_vector``, ``linear``, ``slerp``, or ``ties``."""
    import torch

    if method in {"task_vector", "ties"} and state_base is None:
        raise ValueError(f"state_base is required for method={method!r}.")

    merged: dict[str, Any] = {}
    keys_a = set(state_a.keys())
    keys_b = set(state_b.keys())
    if keys_a != keys_b:
        missing_in_b = sorted(keys_a - keys_b)[:5]
        missing_in_a = sorted(keys_b - keys_a)[:5]
        raise ValueError(
            f"State dict key mismatch: missing_in_b={missing_in_b}, missing_in_a={missing_in_a}"
        )

    for key in state_a:
        ta = state_a[key]
        tb = state_b[key]
        if not torch.is_floating_point(ta):
            merged[key] = ta.clone()
            continue

        out_dtype = target_dtype if target_dtype is not None else ta.dtype
        ta_f = ta.to(torch.float32)
        tb_f = tb.to(torch.float32)

        if method == "linear":
            val = alpha * ta_f + (1.0 - alpha) * tb_f
        elif method == "slerp":
            if state_base is not None and key in state_base:
                tbase = state_base[key].to(torch.float32)
                val = tbase + _slerp_pair(ta_f - tbase, tb_f - tbase, alpha)
            else:
                val = _slerp_pair(ta_f, tb_f, alpha)
        elif method == "task_vector":
            assert state_base is not None
            tbase = state_base[key].to(torch.float32)
            val = tbase + alpha * (ta_f - tbase) + (1.0 - alpha) * (tb_f - tbase)
        elif method == "ties":
            assert state_base is not None
            tbase = state_base[key].to(torch.float32)
            val = tbase + _ties_pair(ta_f - tbase, tb_f - tbase, alpha, ties_density)
        else:
            raise ValueError(f"Unsupported soup method: {method!r}")

        merged[key] = val.to(out_dtype)

    return merged


def _is_qwen35_config(config: Any) -> bool:
    if config is None:
        return False
    model_type = str(getattr(config, "model_type", "") or "").lower()
    if model_type in {"qwen3_5", "qwen3_5_moe"}:
        return True
    archs = [str(a) for a in (getattr(config, "architectures", None) or [])]
    return any("Qwen3_5" in a for a in archs)


def _is_peft_adapter_dir(model_ref: str) -> bool:
    """Return True when ``model_ref`` is a local PEFT adapter dir without full weights."""
    p = Path(model_ref)
    if not p.is_dir():
        return False
    if not (p / "adapter_config.json").is_file():
        return False
    full_weight_markers = (
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
    )
    return not any((p / marker).is_file() for marker in full_weight_markers)


def _resolve_peft_parent(
    adapter_dir: str,
    peft_parent: str | None,
    base_model: str | None,
) -> str:
    """Resolve base/parent checkpoint path for a PEFT LoRA adapter checkpoint."""
    if peft_parent:
        return peft_parent
    cfg_path = Path(adapter_dir) / "adapter_config.json"
    if cfg_path.is_file():
        try:
            adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            parent_from_cfg = adapter_cfg.get("base_model_name_or_path")
            if isinstance(parent_from_cfg, str) and parent_from_cfg.strip():
                return parent_from_cfg.strip()
        except Exception:
            pass
    if base_model:
        return base_model
    raise ValueError(
        f"PEFT adapter {adapter_dir!r} has no base_model_name_or_path in adapter_config.json; "
        "pass --peft-parent or --base-model."
    )


def _load_model_for_soup(
    model_ref: str,
    *,
    model_cls: Any,
    torch_dtype: Any,
    peft_parent: str | None,
    base_model: str | None,
) -> tuple[Any, str]:
    """Load a full HF model or merge a PEFT adapter dir onto its resolved parent on CPU."""
    if _is_peft_adapter_dir(model_ref):
        from peft import PeftModel

        parent = _resolve_peft_parent(model_ref, peft_parent, base_model)
        print(
            f"[model_soup] Loading PEFT adapter {model_ref} onto parent "
            f"({getattr(model_cls, '__name__', type(model_cls).__name__)}): {parent}",
            flush=True,
        )
        base_m = model_cls.from_pretrained(
            parent, torch_dtype=torch_dtype, device_map="cpu", low_cpu_mem_usage=True
        )
        merged = PeftModel.from_pretrained(base_m, model_ref).merge_and_unload()
        return merged, parent

    print(
        f"[model_soup] Loading {getattr(model_cls, '__name__', type(model_cls).__name__)}: {model_ref}",
        flush=True,
    )
    model = model_cls.from_pretrained(
        model_ref, torch_dtype=torch_dtype, device_map="cpu", low_cpu_mem_usage=True
    )
    return model, model_ref


def merge_checkpoints(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load HF/PEFT checkpoints, execute tensor merge on CPU, and save merged model + tokenizer."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[cfg["dtype"]]
    peft_parent = cfg.get("peft_parent")
    base_model = cfg.get("base_model")

    config_probe_ref = (
        _resolve_peft_parent(cfg["model_a"], peft_parent, base_model)
        if _is_peft_adapter_dir(cfg["model_a"])
        else cfg["model_a"]
    )
    auto_cfg_cls = getattr(transformers, "AutoConfig", None)
    model_cfg = (
        auto_cfg_cls.from_pretrained(config_probe_ref)
        if auto_cfg_cls is not None
        else None
    )
    hint = (
        f"{cfg['model_a']} {cfg['model_b']} {base_model or ''} "
        f"{peft_parent or ''} {config_probe_ref}"
    ).lower()
    is_qwen35 = _is_qwen35_config(model_cfg) or ("qwen3.5" in hint or "qwen3_5" in hint)

    model_cls: Any = AutoModelForCausalLM
    if is_qwen35:
        model_cls = getattr(
            transformers,
            "AutoModelForImageTextToText",
            getattr(transformers, "AutoModelForVision2Seq", AutoModelForCausalLM),
        )

    model_a, tok_source_a = _load_model_for_soup(
        cfg["model_a"],
        model_cls=model_cls,
        torch_dtype=torch_dtype,
        peft_parent=peft_parent,
        base_model=base_model,
    )

    same_ref_shortcut = (
        cfg["model_a"] == cfg["model_b"] and cfg["method"] != "ties"
    ) or (float(cfg["alpha"]) == 1.0 and cfg["method"] in {"linear", "slerp"})
    tok_source_b: str | None = None
    if same_ref_shortcut:
        num_tensors = sum(1 for _ in model_a.state_dict())
    else:
        state_a = {k: v.cpu() for k, v in model_a.state_dict().items()}
        model_b, tok_source_b = _load_model_for_soup(
            cfg["model_b"],
            model_cls=model_cls,
            torch_dtype=torch_dtype,
            peft_parent=peft_parent,
            base_model=base_model,
        )
        state_b = {k: v.cpu() for k, v in model_b.state_dict().items()}
        del model_b

        state_base: dict[str, Any] | None = None
        if base_model:
            base_m, _ = _load_model_for_soup(
                base_model,
                model_cls=model_cls,
                torch_dtype=torch_dtype,
                peft_parent=peft_parent,
                base_model=None,
            )
            state_base = {k: v.cpu() for k, v in base_m.state_dict().items()}
            del base_m

        merged_sd = merge_state_dicts(
            state_a=state_a,
            state_b=state_b,
            state_base=state_base,
            alpha=float(cfg["alpha"]),
            method=cfg["method"],
            ties_density=float(cfg["ties_density"]),
            target_dtype=torch_dtype,
        )
        num_tensors = len(merged_sd)
        del state_a, state_b, state_base
        model_a.load_state_dict(merged_sd, strict=True)
        del merged_sd

    if hasattr(model_a, "config"):
        if hasattr(model_a.config, "use_cache"):
            model_a.config.use_cache = True
        if hasattr(model_a.config, "get_text_config"):
            tc = model_a.config.get_text_config()
            if hasattr(tc, "use_cache"):
                tc.use_cache = True
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    model_a.save_pretrained(str(out_dir))
    tok_candidates: list[str] = []
    for cand in (
        tok_source_a,
        peft_parent,
        base_model,
        cfg["model_a"],
        cfg["model_b"],
    ):
        if cand and cand not in tok_candidates:
            tok_candidates.append(cand)

    tokenizer = None
    last_tok_err: Exception | None = None
    for cand in tok_candidates:
        try:
            tokenizer = AutoTokenizer.from_pretrained(cand, use_fast=True)
            break
        except Exception as exc:
            last_tok_err = exc
    if tokenizer is None:
        assert last_tok_err is not None
        raise last_tok_err
    tokenizer.save_pretrained(str(out_dir))
    if is_qwen35:
        auto_proc_cls = getattr(transformers, "AutoProcessor", None)
        if auto_proc_cls is not None:
            for cand in tok_candidates:
                try:
                    auto_proc_cls.from_pretrained(cand).save_pretrained(str(out_dir))
                    break
                except Exception:
                    continue

    cfg_src = (
        cfg["model_b"]
        if (
            not _is_peft_adapter_dir(cfg["model_b"])
            and (Path(cfg["model_b"]) / "config.json").is_file()
        )
        else (peft_parent or tok_source_a)
    )
    src_cfg_path = Path(cfg_src) / "config.json" if cfg_src else None
    out_cfg_path = out_dir / "config.json"
    if src_cfg_path is not None and src_cfg_path.is_file() and out_cfg_path.is_file():
        src_cfg = json.loads(src_cfg_path.read_text(encoding="utf-8"))
        out_cfg = json.loads(out_cfg_path.read_text(encoding="utf-8"))
        for key in ("eos_token_id", "pad_token_id"):
            if key in src_cfg:
                out_cfg[key] = src_cfg[key]
        if "use_cache" in out_cfg or not isinstance(out_cfg.get("text_config"), dict):
            out_cfg["use_cache"] = True
        if isinstance(out_cfg.get("text_config"), dict):
            src_tc = src_cfg.get("text_config")
            if isinstance(src_tc, dict):
                for key in ("eos_token_id", "pad_token_id"):
                    if key in src_tc:
                        out_cfg["text_config"][key] = src_tc[key]
            out_cfg["text_config"]["use_cache"] = True
        out_cfg_path.write_text(
            json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8"
        )
    if cfg_src:
        src_gen_cfg = Path(cfg_src) / "generation_config.json"
        out_gen_cfg = out_dir / "generation_config.json"
        if src_gen_cfg.is_file():
            src_bytes = src_gen_cfg.read_bytes()
            if not out_gen_cfg.is_file() or out_gen_cfg.read_bytes() != src_bytes:
                out_gen_cfg.write_bytes(src_bytes)

    sidecar_candidates: list[str] = []
    for cand in (
        cfg_src,
        tok_source_a,
        tok_source_b,
        peft_parent,
        cfg.get("base_model"),
        cfg["model_a"],
        cfg["model_b"],
    ):
        if cand and cand not in sidecar_candidates:
            sidecar_candidates.append(cand)
    for fname in (
        "preprocessor_config.json",
        "processor_config.json",
        "video_preprocessor_config.json",
        "chat_template.jinja",
    ):
        for cand in sidecar_candidates:
            src_sidecar = Path(cand) / fname
            if src_sidecar.is_file():
                out_sidecar = out_dir / fname
                src_bytes = src_sidecar.read_bytes()
                if not out_sidecar.is_file() or out_sidecar.read_bytes() != src_bytes:
                    out_sidecar.write_bytes(src_bytes)
                break

    meta = {
        **cfg,
        "peft_a": _is_peft_adapter_dir(cfg["model_a"]),
        "peft_b": _is_peft_adapter_dir(cfg["model_b"]),
        "num_tensors_merged": num_tensors,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "dry_run": False,
    }
    (out_dir / "soup_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


# ---------------------------------------------------------------------------
# Modal runner (guarded for CPU-only imports)
# ---------------------------------------------------------------------------

try:
    import modal  # type: ignore[import-not-found]
except ImportError:
    modal = None


if modal is not None:
    soup_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    soup_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.5",
            "transformers>=5.0.0",
            "peft>=0.14",
            "accelerate>=1.2",
            "safetensors>=0.4",
            "sentencepiece>=0.2",
            "protobuf>=4.25",
            "hf_transfer>=0.1.8",
        )
        .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false"})
        .add_local_python_source("kyc")
    )
    app = modal.App(name=APP_NAME, image=soup_image)

    @app.function(
        volumes={VOLUME_MOUNT: soup_volume},
        memory=131072,
        cpu=8,
        timeout=3600,
    )
    def run_model_soup_job(cfg: dict[str, Any]) -> dict[str, Any]:
        """Merge checkpoints directly on the persistent Modal Volume."""
        soup_volume.reload()
        meta = merge_checkpoints(cfg)
        soup_volume.commit()
        return meta


def launch_modal_soup(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute ``run_model_soup_job`` on Modal."""
    if modal is None:
        raise RuntimeError(
            "Modal is not installed. Run locally without --modal or install `modal`."
        )
    with app.run(detach=True):
        return run_model_soup_job.remote(cfg)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.train.model_soup",
        description="Merge two KYC checkpoints via task-vector, linear, SLERP, or TIES souping.",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Optional parent/base checkpoint (required for task_vector and ties).",
    )
    parser.add_argument(
        "--peft-parent",
        type=str,
        default=None,
        help="Optional base/parent model path for PEFT LoRA adapter checkpoints (defaults to adapter_config.json base_model_name_or_path or --base-model).",
    )
    parser.add_argument("--model-a", type=str, required=True, help="First fine-tuned checkpoint (weight alpha).")
    parser.add_argument("--model-b", type=str, required=True, help="Second fine-tuned checkpoint (weight 1 - alpha).")
    parser.add_argument("--alpha", type=float, default=0.5, help="Interpolation weight on model-a in [0, 1].")
    parser.add_argument(
        "--method",
        choices=SOUP_METHODS,
        default="task_vector",
        help="Weight merging method (default: task_vector).",
    )
    parser.add_argument(
        "--ties-density",
        type=float,
        default=0.5,
        help="Top-k magnitude density fraction kept per task vector in TIES (default: 0.5).",
    )
    parser.add_argument(
        "--dtype",
        choices=SOUP_DTYPES,
        default="bfloat16",
        help="Output model dtype (default: bfloat16).",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for merged checkpoint.")
    parser.add_argument("--modal", action="store_true", help="Run merge inside a Modal Volume container.")
    parser.add_argument("--check-config", action="store_true", help="Validate args and print JSON plan.")
    parser.add_argument("--dry-run", action="store_true", help="Alias for --check-config.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = build_soup_config(args)
    if args.check_config or args.dry_run:
        print(json.dumps({**cfg, "dry_run": True}, indent=2))
        return 0
    meta = launch_modal_soup(cfg) if cfg["modal"] else merge_checkpoints(cfg)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
