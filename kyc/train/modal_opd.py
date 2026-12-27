"""Modal GPU orchestrator for White-Box Top-K Logit On-Policy Distillation (OPD).

Executes the three-stage cached OPD pipeline on persistent
``modal.Volume("kyc-take-home-vol")`` mounted at ``/vol/kyc``:

- **Stage A (`A10G`, ~3 min)** — Student on-policy rollouts via offline vLLM from
  ``/vol/kyc/outputs/stage2_dapt_lora/merged`` on a stratified 1,000-case slice of
  ``/vol/kyc/data/train_cases.jsonl``, scored with ``kyc.rl.rewards.score_completion_reward``.
- **Stage B (`H100:4` / `H200:2` / `A100-80GB:4`, ~6-10 min)** — White-box teacher
  ``Qwen/Qwen3-235B-A22B-Instruct-2507-FP8`` top-K token logprobs via offline vLLM
  ``prompt_logprobs=K`` with ``enable_prefix_caching=True`` and strict 1-to-1
  ``151,936``-vocab token alignment verification, cached to
  ``/vol/kyc/data/opd_235b_teacher_logprobs.jsonl.gz``.
- **Stage C (`A100-80GB`, ~12-15 min)** — On-Policy Reverse-KL BF16 LoRA training
  via ``kyc.train.logit_opd``, merging into
  ``/vol/kyc/outputs/stage3_opd_235b_lora/merged`` and writing
  ``/vol/kyc/outputs/stage3_opd_235b_lora/train_meta.json``.

All config/plan builders are importable and testable on CPU without Modal or GPU.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

from kyc.bench.prompts import PROMPT_MODES, build_messages
from kyc.rl.rewards import score_completion_reward
from kyc.serve.modal_bench import estimate_gpu_cost_usd, gpu_hourly_rate_usd, parse_gpu_spec
from kyc.train.data_prep import load_eval_case_map
from kyc.train.logit_opd import (
    DEFAULT_STUDENT_MODEL,
    DEFAULT_TEACHER_MODEL,
    build_opd_config,
    extract_completion_teacher_logprobs,
    load_opd_records,
    save_opd_records,
    select_stratified_cases,
)

APP_NAME: Final[str] = "kyc-logit-opd"
VOLUME_NAME: Final[str] = "kyc-take-home-vol"
VOLUME_MOUNT: Final[str] = "/vol/kyc"
MIN_VLLM_VERSION: Final[str] = "0.12.0"

SUPPORTED_STAGES: Final[tuple[str, ...]] = ("a", "b", "c")


@dataclass(frozen=True)
class OPDPipelineConfig:
    """Declarative configuration for the 3-stage White-Box Logit OPD pipeline."""

    student_model_path: str = f"{VOLUME_MOUNT}/outputs/stage2_dapt_v2_lora/merged"
    student_base_model: str = DEFAULT_STUDENT_MODEL
    teacher_model: str = DEFAULT_TEACHER_MODEL
    train_cases_path: str = f"{VOLUME_MOUNT}/data/train_cases.jsonl"
    rollouts_path: str = f"{VOLUME_MOUNT}/data/opd_235b_r1_student_rollouts.jsonl.gz"
    teacher_logprobs_path: str = f"{VOLUME_MOUNT}/data/opd_235b_r1_teacher_logprobs.jsonl.gz"
    out_dir: str = f"{VOLUME_MOUNT}/outputs/stage3_opd_235b_r1"

    num_cases: int = 1000
    student_prompt_mode: str = "zero_shot"
    teacher_prompt_mode: str = "best_prompt"
    topk: int = 20

    # Stage A rollout settings
    gpu_stage_a: str = "A10G"
    student_max_model_len: int = 4096
    max_completion_tokens: int = 1536
    rollout_temperature: float = 0.7
    rollout_top_p: float = 0.95

    # Stage B teacher logprob settings
    gpu_stage_b: str = "H100:4"
    teacher_max_model_len: int = 12288
    teacher_chunk_size: int = 250
    teacher_max_num_seqs: int = 32

    # Stage C Reverse-KL LoRA training settings
    gpu_stage_c: str = "A100-80GB"
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    lr: float = 2e-5
    epochs: float = 1.0
    max_steps: int = -1
    grad_accum: int = 16
    max_seq_len: int = 4096
    kl_clip: float | None = None
    save_every_steps: int = 25
    alpha_ce: float = 0.05
    reward_gate: float = 0.75
    alpha_pg: float = 0.0
    include_tail_bucket: bool = True
    bf16: bool = True
    merge: bool = True
    seed: int = 42

    def validate(self) -> None:
        if self.student_prompt_mode not in PROMPT_MODES:
            raise ValueError(
                f"Unsupported student_prompt_mode {self.student_prompt_mode!r}; expected {PROMPT_MODES}."
            )
        if self.teacher_prompt_mode not in PROMPT_MODES:
            raise ValueError(
                f"Unsupported teacher_prompt_mode {self.teacher_prompt_mode!r}; expected {PROMPT_MODES}."
            )
        if self.num_cases < 1:
            raise ValueError(f"num_cases must be >= 1, got {self.num_cases}.")
        if not (1 <= self.topk <= 20):
            raise ValueError(f"topk must be in [1, 20], got {self.topk}.")
        if self.student_max_model_len < 1024 or self.teacher_max_model_len < 1024:
            raise ValueError("student_max_model_len and teacher_max_model_len must be >= 1024.")
        if self.lr <= 0 or self.epochs <= 0:
            raise ValueError("lr and epochs must be positive.")
        if self.kl_clip is not None and self.kl_clip <= 0:
            raise ValueError("kl_clip must be positive when provided.")
        # Validate GPU specs immediately so invalid tiers fail fast locally.
        gpu_hourly_rate_usd(self.gpu_stage_a)
        gpu_hourly_rate_usd(self.gpu_stage_b)
        gpu_hourly_rate_usd(self.gpu_stage_c)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_opd_plan(
    cfg: OPDPipelineConfig,
    *,
    stages: tuple[str, ...] = SUPPORTED_STAGES,
) -> dict[str, Any]:
    """Return a JSON-serializable execution plan with GPU sizing and cost estimates."""
    cfg.validate()
    clean_stages = tuple(s.strip().lower() for s in stages if s.strip())
    unknown = set(clean_stages) - set(SUPPORTED_STAGES)
    if unknown:
        raise ValueError(
            f"Unsupported stages {sorted(unknown)}; expected subset of {SUPPORTED_STAGES}."
        )

    _, tp_b = parse_gpu_spec(cfg.gpu_stage_b)

    est_minutes = {"a": 3.5, "b": 8.0, "c": 14.0}
    stage_specs: list[dict[str, Any]] = []
    total_cost = 0.0
    total_min = 0.0

    if "a" in clean_stages:
        cost_a = estimate_gpu_cost_usd(cfg.gpu_stage_a, est_minutes["a"] * 60.0)
        total_cost += cost_a
        total_min += est_minutes["a"]
        stage_specs.append(
            {
                "stage": "a",
                "name": "student_on_policy_rollouts",
                "gpu": cfg.gpu_stage_a,
                "gpu_hourly_usd": round(gpu_hourly_rate_usd(cfg.gpu_stage_a), 4),
                "model": cfg.student_model_path,
                "num_cases": cfg.num_cases,
                "prompt_mode": cfg.student_prompt_mode,
                "out_path": cfg.rollouts_path,
                "estimated_minutes": est_minutes["a"],
                "estimated_cost_usd": round(cost_a, 4),
            }
        )
    if "b" in clean_stages:
        cost_b = estimate_gpu_cost_usd(cfg.gpu_stage_b, est_minutes["b"] * 60.0)
        total_cost += cost_b
        total_min += est_minutes["b"]
        stage_specs.append(
            {
                "stage": "b",
                "name": "teacher_235b_topk_logprobs",
                "gpu": cfg.gpu_stage_b,
                "tensor_parallel_size": tp_b,
                "gpu_hourly_usd": round(gpu_hourly_rate_usd(cfg.gpu_stage_b), 4),
                "teacher_model": cfg.teacher_model,
                "teacher_prompt_mode": cfg.teacher_prompt_mode,
                "topk": cfg.topk,
                "in_path": cfg.rollouts_path,
                "out_path": cfg.teacher_logprobs_path,
                "estimated_minutes": est_minutes["b"],
                "estimated_cost_usd": round(cost_b, 4),
            }
        )
    if "c" in clean_stages:
        cost_c = estimate_gpu_cost_usd(cfg.gpu_stage_c, est_minutes["c"] * 60.0)
        total_cost += cost_c
        total_min += est_minutes["c"]
        stage_specs.append(
            {
                "stage": "c",
                "name": "reverse_kl_opd_lora_train",
                "gpu": cfg.gpu_stage_c,
                "gpu_hourly_usd": round(gpu_hourly_rate_usd(cfg.gpu_stage_c), 4),
                "init_model_path": cfg.student_model_path,
                "in_path": cfg.teacher_logprobs_path,
                "out_dir": cfg.out_dir,
                "merged_dir": f"{cfg.out_dir.rstrip('/')}/merged",
                "meta_path": f"{cfg.out_dir.rstrip('/')}/train_meta.json",
                "lora_r": cfg.lora_r,
                "lora_alpha": cfg.lora_alpha,
                "lr": cfg.lr,
                "epochs": cfg.epochs,
                "grad_accum": cfg.grad_accum,
                "kl_clip": cfg.kl_clip,
                "alpha_ce": cfg.alpha_ce,
                "reward_gate": cfg.reward_gate,
                "estimated_minutes": est_minutes["c"],
                "estimated_cost_usd": round(cost_c, 4),
            }
        )

    return {
        "app_name": APP_NAME,
        "volume_name": VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
        "stages": list(clean_stages),
        "estimated_total_minutes": round(total_min, 1),
        "estimated_total_gpu_cost_usd": round(total_cost, 4),
        "stage_plans": stage_specs,
        "config": cfg.to_dict(),
        "modal_installed": modal is not None,
    }


def _render_chat_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    enable_thinking: bool = False,
) -> str:
    """Apply tokenizer chat template, passing ``enable_thinking`` when supported."""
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


def _execute_stage_a_local(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    """Execute Stage A student on-policy rollouts via offline vLLM (GPU container)."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    student_model = cfg_dict["student_model_path"]
    train_cases_path = Path(cfg_dict["train_cases_path"])
    rollouts_path = Path(cfg_dict["rollouts_path"])
    prompt_mode = cfg_dict["student_prompt_mode"]
    num_cases = int(cfg_dict["num_cases"])
    seed = int(cfg_dict["seed"])
    max_model_len = int(cfg_dict["student_max_model_len"])
    max_comp_tokens = int(cfg_dict["max_completion_tokens"])

    print(f"[Stage A] Loading train cases from {train_cases_path}...", flush=True)
    case_map = load_eval_case_map(train_cases_path)
    all_cases = list(case_map.values())
    selected_cases = select_stratified_cases(all_cases, num_cases=num_cases, seed=seed)
    stratum_counts = dict(sorted(Counter(c.stratum for c in selected_cases).items()))
    print(
        f"[Stage A] Selected {len(selected_cases)} stratified cases across "
        f"{len(stratum_counts)} strata (from {len(all_cases)} total).",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(student_model, use_fast=True)
    prompt_token_lists: list[list[int]] = []
    prompt_lens: list[int] = []
    for case in selected_cases:
        msgs = build_messages(case.packet_text, prompt_mode=prompt_mode)
        rendered = _render_chat_prompt(tokenizer, msgs, enable_thinking=False)
        p_ids = tokenizer.encode(rendered, add_special_tokens=False)
        prompt_token_lists.append(p_ids)
        prompt_lens.append(len(p_ids))

    max_p_len = max(prompt_lens)
    print(
        f"[Stage A] Student prompt ({prompt_mode}) token lengths: "
        f"min={min(prompt_lens)}, mean={sum(prompt_lens)/len(prompt_lens):.1f}, max={max_p_len}",
        flush=True,
    )
    if max_p_len + 128 > max_model_len:
        raise ValueError(
            f"Student prompt max length {max_p_len} exceeds student_max_model_len={max_model_len}."
        )

    load_t0 = time.perf_counter()
    llm = LLM(
        model=student_model,
        dtype="bfloat16",
        enable_prefix_caching=True,
        gpu_memory_utilization=0.90,
        max_model_len=max_model_len,
        tensor_parallel_size=1,
    )
    load_s = time.perf_counter() - load_t0
    print(f"[Stage A] Loaded student vLLM engine in {load_s:.1f}s.", flush=True)

    sampling_params = SamplingParams(
        temperature=float(cfg_dict["rollout_temperature"]),
        top_p=float(cfg_dict["rollout_top_p"]),
        max_tokens=max_comp_tokens,
        seed=seed,
        logprobs=1,
    )
    vllm_inputs = [{"prompt_token_ids": p_ids} for p_ids in prompt_token_lists]

    gen_t0 = time.perf_counter()
    outputs = llm.generate(vllm_inputs, sampling_params)
    gen_s = time.perf_counter() - gen_t0
    print(f"[Stage A] Generated {len(outputs)} on-policy rollouts in {gen_s:.1f}s.", flush=True)

    records: list[dict[str, Any]] = []
    rewards: list[float] = []
    valid_count = 0
    skipped_empty = 0
    comp_lens: list[int] = []

    for case, p_ids, req_out in zip(selected_cases, prompt_token_lists, outputs, strict=True):
        comp = req_out.outputs[0]
        c_ids = [int(t) for t in (comp.token_ids or [])]
        c_text = comp.text or ""
        if not c_ids:
            skipped_empty += 1
            continue

        # Extract student rollout token logprobs when provided by vLLM.
        student_lps: list[float] = []
        if comp.logprobs and len(comp.logprobs) == len(c_ids):
            for tid, lp_dict in zip(c_ids, comp.logprobs):
                if lp_dict and tid in lp_dict:
                    entry = lp_dict[tid]
                    lp_v = float(entry.logprob) if hasattr(entry, "logprob") else float(entry)
                    student_lps.append(round(lp_v, 5))
                else:
                    student_lps.append(-10.0)

        bd = score_completion_reward(c_text, case, require_think=False)
        rewards.append(float(bd.total))
        if bd.schema_valid:
            valid_count += 1
        comp_lens.append(len(c_ids))

        records.append(
            {
                "case_id": case.case_id,
                "stratum": case.stratum,
                "is_adversarial": bool(case.is_adversarial),
                "student_model": student_model,
                "student_prompt_mode": prompt_mode,
                "student_prompt_token_ids": p_ids,
                "completion_token_ids": c_ids,
                "completion_text": c_text,
                "student_token_logprobs": student_lps,
                "student_reward": round(float(bd.total), 5),
                "student_schema_valid": bool(bd.schema_valid),
                "student_schema_stage": bd.schema_stage,
                "student_decision_reward": round(float(bd.decision_reward), 4),
            }
        )

    save_opd_records(rollouts_path, records)
    runtime_s = round(time.perf_counter() - t0, 2)
    cost_usd = estimate_gpu_cost_usd(cfg_dict["gpu_stage_a"], runtime_s)
    summary = {
        "stage": "stage_a_student_rollouts",
        "student_model": student_model,
        "student_prompt_mode": prompt_mode,
        "gpu": cfg_dict["gpu_stage_a"],
        "num_selected": len(selected_cases),
        "num_saved": len(records),
        "skipped_empty": skipped_empty,
        "stratum_counts": stratum_counts,
        "mean_prompt_tokens": round(sum(prompt_lens) / max(1, len(prompt_lens)), 1),
        "mean_completion_tokens": round(sum(comp_lens) / max(1, len(comp_lens)), 1),
        "max_completion_tokens": max(comp_lens) if comp_lens else 0,
        "student_reward_mean": round(sum(rewards) / max(1, len(rewards)), 4),
        "student_schema_valid_rate": round(valid_count / max(1, len(records)), 4),
        "load_seconds": round(load_s, 2),
        "gen_seconds": round(gen_s, 2),
        "runtime_seconds": runtime_s,
        "estimated_cost_usd": cost_usd,
        "rollouts_path": str(rollouts_path),
    }
    summary_path = rollouts_path.parent / "opd_235b_stage_a_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage A] Done: {json.dumps(summary)}", flush=True)
    return summary


def _execute_stage_b_local(
    cfg_dict: dict[str, Any],
    *,
    on_chunk_save: Any = None,
) -> dict[str, Any]:
    """Execute Stage B white-box 235B teacher top-K logprob extraction via vLLM."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    teacher_model = cfg_dict["teacher_model"]
    student_model = cfg_dict["student_model_path"]
    train_cases_path = Path(cfg_dict["train_cases_path"])
    rollouts_path = Path(cfg_dict["rollouts_path"])
    out_path = Path(cfg_dict["teacher_logprobs_path"])
    teacher_prompt_mode = cfg_dict["teacher_prompt_mode"]
    topk = int(cfg_dict["topk"])
    teacher_max_model_len = int(cfg_dict["teacher_max_model_len"])
    chunk_size = int(cfg_dict["teacher_chunk_size"])
    max_num_seqs = int(cfg_dict["teacher_max_num_seqs"])
    _, tp_size = parse_gpu_spec(cfg_dict["gpu_stage_b"])

    print(f"[Stage B] Verifying exact tokenizer match: {teacher_model} vs {student_model}...", flush=True)
    student_tok = AutoTokenizer.from_pretrained(student_model, use_fast=True)
    teacher_tok = AutoTokenizer.from_pretrained(teacher_model, use_fast=True)
    student_vocab = student_tok.get_vocab()
    teacher_vocab = teacher_tok.get_vocab()
    if student_vocab != teacher_vocab:
        raise ValueError(
            f"Tokenizer vocab mismatch between student ({len(student_vocab)}) "
            f"and teacher ({len(teacher_vocab)})!"
        )
    print(
        f"[Stage B] Verified 100% exact tokenizer vocab match ({len(teacher_vocab)} tokens).",
        flush=True,
    )

    rollouts = load_opd_records(rollouts_path)
    case_map = load_eval_case_map(train_cases_path)

    # Build aligned teacher prompt_token_ids + completion_token_ids for every rollout.
    prepared: list[tuple[dict[str, Any], list[int], list[int]]] = []
    truncated_for_teacher = 0
    teacher_prompt_lens: list[int] = []
    for rec in rollouts:
        cid = str(rec["case_id"])
        case = case_map[cid]
        t_msgs = build_messages(case.packet_text, prompt_mode=teacher_prompt_mode)
        t_rendered = _render_chat_prompt(teacher_tok, t_msgs, enable_thinking=False)
        t_prompt_ids = teacher_tok.encode(t_rendered, add_special_tokens=False)
        comp_ids = list(rec["completion_token_ids"])

        max_comp_allowed = teacher_max_model_len - len(t_prompt_ids) - 2
        if max_comp_allowed < 4:
            raise ValueError(
                f"Teacher prompt ({len(t_prompt_ids)} tokens) leaves no room in "
                f"teacher_max_model_len={teacher_max_model_len} for case {cid}."
            )
        if len(comp_ids) > max_comp_allowed:
            truncated_for_teacher += 1
            comp_ids = comp_ids[:max_comp_allowed]
            rec = {
                **rec,
                "completion_token_ids": comp_ids,
                "student_token_logprobs": (rec.get("student_token_logprobs") or [])[:max_comp_allowed],
            }

        teacher_prompt_lens.append(len(t_prompt_ids))
        prepared.append((rec, t_prompt_ids, comp_ids))

    print(
        f"[Stage B] Prepared {len(prepared)} sequences "
        f"(teacher prompt {teacher_prompt_mode}: mean={sum(teacher_prompt_lens)/len(teacher_prompt_lens):.1f}, "
        f"max={max(teacher_prompt_lens)}, truncated={truncated_for_teacher}).",
        flush=True,
    )

    gpu_mem_util = 0.94 if tp_size <= 2 else 0.90
    use_enforce_eager = tp_size <= 2
    eff_max_num_seqs = min(max_num_seqs, 16) if tp_size <= 2 else max_num_seqs

    load_t0 = time.perf_counter()
    print(
        f"[Stage B] Loading {teacher_model} on {cfg_dict['gpu_stage_b']} "
        f"(tp={tp_size}, max_model_len={teacher_max_model_len}, prompt_logprobs={topk}, "
        f"gpu_mem_util={gpu_mem_util}, enforce_eager={use_enforce_eager}, max_num_seqs={eff_max_num_seqs})...",
        flush=True,
    )
    llm = LLM(
        model=teacher_model,
        tensor_parallel_size=tp_size,
        dtype="auto",
        enable_prefix_caching=True,
        gpu_memory_utilization=gpu_mem_util,
        enforce_eager=use_enforce_eager,
        max_model_len=teacher_max_model_len,
        max_num_seqs=eff_max_num_seqs,
        max_logprobs=max(24, topk + 4),
        disable_custom_all_reduce=(tp_size > 1),
    )
    load_s = time.perf_counter() - load_t0
    print(f"[Stage B] Loaded 235B FP8 teacher in {load_s:.1f}s.", flush=True)

    sp = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        prompt_logprobs=topk,
    )

    enriched: list[dict[str, Any]] = []
    seen_case_ids: set[str] = set()
    if out_path.exists():
        try:
            existing = load_opd_records(out_path)
            for ex in existing:
                if (
                    ex.get("teacher_model") == teacher_model
                    and ex.get("teacher_prompt_mode") == teacher_prompt_mode
                    and ex.get("teacher_topk_ids")
                ):
                    enriched.append(ex)
                    seen_case_ids.add(str(ex["case_id"]))
            if seen_case_ids:
                print(
                    f"[Stage B] Resuming from {len(seen_case_ids)} already-scored records in {out_path}.",
                    flush=True,
                )
        except Exception as exc:
            print(f"[Stage B] Could not resume from {out_path} ({exc}); scoring fresh.", flush=True)
            enriched = []
            seen_case_ids = set()

    remaining = [(rec, t_p_ids, comp_ids) for rec, t_p_ids, comp_ids in prepared if str(rec["case_id"]) not in seen_case_ids]

    adv_diffs: list[float] = []
    teacher_chosen_means: list[float] = []
    for ex in enriched:
        c_lps = ex.get("teacher_chosen_logprobs") or []
        if c_lps:
            teacher_chosen_means.append(sum(c_lps) / len(c_lps))
        s_lps = ex.get("student_token_logprobs") or []
        if len(s_lps) == len(c_lps) and c_lps:
            adv_diffs.append(sum(tl - sl for tl, sl in zip(c_lps, s_lps)) / len(c_lps))

    score_t0 = time.perf_counter()

    for start in range(0, len(remaining), chunk_size):
        chunk = remaining[start : start + chunk_size]
        vllm_inputs = [
            {"prompt_token_ids": t_p_ids + comp_ids}
            for _, t_p_ids, comp_ids in chunk
        ]
        chunk_t0 = time.perf_counter()
        outputs = llm.generate(vllm_inputs, sp)
        chunk_s = time.perf_counter() - chunk_t0

        for (rec, t_p_ids, comp_ids), req_out in zip(chunk, outputs, strict=True):
            chosen_lps, topk_ids, topk_lps = extract_completion_teacher_logprobs(
                req_out.prompt_logprobs or [],
                teacher_prompt_len=len(t_p_ids),
                completion_token_ids=comp_ids,
                topk=topk,
            )
            teacher_chosen_means.append(sum(chosen_lps) / max(1, len(chosen_lps)))

            s_lps = rec.get("student_token_logprobs") or []
            if len(s_lps) == len(chosen_lps) and chosen_lps:
                mean_adv = sum(tl - sl for tl, sl in zip(chosen_lps, s_lps)) / len(chosen_lps)
                adv_diffs.append(mean_adv)

            enriched.append(
                {
                    **rec,
                    "teacher_model": teacher_model,
                    "teacher_prompt_mode": teacher_prompt_mode,
                    "teacher_prompt_len": len(t_p_ids),
                    "teacher_chosen_logprobs": chosen_lps,
                    "teacher_topk_ids": topk_ids,
                    "teacher_topk_logprobs": topk_lps,
                }
            )

        done = len(enriched)
        save_opd_records(out_path, enriched)
        if on_chunk_save is not None:
            on_chunk_save(done, out_path)
        print(
            f"[Stage B] Scored & checkpointed {done}/{len(prepared)} sequences "
            f"(chunk {chunk_s:.1f}s, elapsed {time.perf_counter() - score_t0:.1f}s).",
            flush=True,
        )

    score_s = time.perf_counter() - score_t0
    if not out_path.exists() or len(remaining) == 0:
        save_opd_records(out_path, enriched)
    file_size_mb = round(out_path.stat().st_size / (1024 * 1024), 2)

    runtime_s = round(time.perf_counter() - t0, 2)
    cost_usd = estimate_gpu_cost_usd(cfg_dict["gpu_stage_b"], runtime_s)
    summary = {
        "stage": "stage_b_teacher_logprobs",
        "teacher_model": teacher_model,
        "teacher_prompt_mode": teacher_prompt_mode,
        "gpu": cfg_dict["gpu_stage_b"],
        "tensor_parallel_size": tp_size,
        "topk": topk,
        "exact_vocab_match": True,
        "vocab_size": len(teacher_vocab),
        "num_scored": len(enriched),
        "truncated_for_teacher": truncated_for_teacher,
        "teacher_chosen_logprob_mean": round(
            sum(teacher_chosen_means) / max(1, len(teacher_chosen_means)), 5
        ),
        "initial_opd_advantage_mean": (
            round(sum(adv_diffs) / len(adv_diffs), 5) if adv_diffs else None
        ),
        "output_file_mb": file_size_mb,
        "load_seconds": round(load_s, 2),
        "score_seconds": round(score_s, 2),
        "runtime_seconds": runtime_s,
        "estimated_cost_usd": cost_usd,
        "teacher_logprobs_path": str(out_path),
    }
    summary_path = out_path.parent / "opd_235b_stage_b_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage B] Done: {json.dumps(summary)}", flush=True)
    return summary


def _execute_teacher_eval_local(
    *,
    teacher_model: str,
    cases_payload: list[dict[str, Any]],
    prompt_modes: tuple[str, ...],
    gpu_spec: str,
    max_model_len: int = 12288,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    max_num_seqs: int = 32,
    stage: str = "baseline",
    parameters: str = "235B-A22B-FP8",
    volume_out_dir: str | None = f"{VOLUME_MOUNT}/bench_outputs/whitebox_235b",
) -> dict[str, Any]:
    """Load the 235B FP8 teacher ONCE on multi-GPU vLLM and benchmark across prompt modes."""
    import re
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams

    from kyc.schema import EvalCase, load_json_schema
    from kyc.serve.modal_bench import format_prediction_record

    t0 = time.perf_counter()
    _, tp_size = parse_gpu_spec(gpu_spec)
    schema = load_json_schema()
    cases = [EvalCase.model_validate(item) for item in cases_payload]
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "__", teacher_model).strip("_")

    print(
        f"[Teacher Eval] Loading {teacher_model} on {gpu_spec} "
        f"(tp={tp_size}, max_model_len={max_model_len}, modes={list(prompt_modes)})...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(teacher_model, use_fast=True)
    load_t0 = time.perf_counter()
    llm = LLM(
        model=teacher_model,
        tensor_parallel_size=tp_size,
        dtype="auto",
        enable_prefix_caching=True,
        gpu_memory_utilization=0.90,
        max_model_len=max_model_len,
        max_num_seqs=max_num_seqs,
        disable_custom_all_reduce=(tp_size > 1),
    )
    load_s = time.perf_counter() - load_t0
    print(f"[Teacher Eval] Loaded {teacher_model} in {load_s:.1f}s.", flush=True)

    sp = SamplingParams(
        temperature=float(temperature),
        max_tokens=int(max_tokens),
        structured_outputs=StructuredOutputsParams(json=schema),
    )

    mode_results: dict[str, Any] = {}
    num_modes = max(1, len(prompt_modes))
    for mode in prompt_modes:
        prompts = [
            _render_chat_prompt(
                tokenizer,
                build_messages(case.packet_text, prompt_mode=mode),
                enable_thinking=False,
            )
            for case in cases
        ]
        gen_t0 = time.perf_counter()
        outputs = llm.generate(prompts, sp)
        gen_s = time.perf_counter() - gen_t0

        # Amortize one-time model load evenly across modes in this container session.
        mode_billable_s = (load_s / num_modes) + gen_s
        mode_cost_usd = estimate_gpu_cost_usd(gpu_spec, mode_billable_s)
        n_cases = max(1, len(cases))
        per_case_latency_ms = (gen_s * 1000.0) / n_cases
        per_case_cost_usd = mode_cost_usd / n_cases

        records: list[dict[str, Any]] = []
        valid_count = 0
        for case, req_out in zip(cases, outputs, strict=True):
            comp = req_out.outputs[0]
            raw_text = comp.text or ""
            in_tok = len(req_out.prompt_token_ids or ())
            out_tok = len(comp.token_ids or ())
            rec = format_prediction_record(
                case_id=case.case_id,
                model_id=teacher_model,
                raw_response=raw_text,
                prompt_mode=mode,
                stage=stage,
                parameters=parameters,
                latency_ms=per_case_latency_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=per_case_cost_usd,
            )
            if rec.schema_valid:
                valid_count += 1
            records.append(rec.model_dump(mode="json"))

        filename = f"{slug}__{mode}.jsonl"
        vol_file: str | None = None
        if volume_out_dir:
            vpath = Path(volume_out_dir) / filename
            vpath.parent.mkdir(parents=True, exist_ok=True)
            with vpath.open("w", encoding="utf-8") as fh:
                for rec_dict in records:
                    fh.write(json.dumps(rec_dict, ensure_ascii=False) + "\n")
            vol_file = str(vpath)

        print(
            f"[Teacher Eval] mode={mode}: {valid_count}/{len(cases)} schema-valid "
            f"in {gen_s:.1f}s (est ${mode_cost_usd:.4f}).",
            flush=True,
        )
        mode_results[mode] = {
            "prompt_mode": mode,
            "filename": filename,
            "volume_out_path": vol_file,
            "num_cases": len(cases),
            "schema_valid_count": valid_count,
            "schema_valid_rate": round(valid_count / n_cases, 4),
            "gen_seconds": round(gen_s, 2),
            "estimated_cost_usd": round(mode_cost_usd, 4),
            "records": records,
        }

    total_runtime_s = round(time.perf_counter() - t0, 2)
    total_cost_usd = estimate_gpu_cost_usd(gpu_spec, total_runtime_s)
    return {
        "teacher_model": teacher_model,
        "slug": slug,
        "gpu": gpu_spec,
        "tensor_parallel_size": tp_size,
        "load_seconds": round(load_s, 2),
        "total_runtime_seconds": total_runtime_s,
        "total_estimated_gpu_cost_usd": round(total_cost_usd, 4),
        "modes": mode_results,
    }


def _execute_student_eval_local(
    *,
    model_path: str,
    model_id: str,
    stage: str,
    cases_payload: list[dict[str, Any]],
    prompt_mode: str = "zero_shot",
    gpu_spec: str = "A10G",
    max_model_len: int = 8192,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    include_unguided: bool = True,
    parameters: str = "4B",
    volume_out_dir: str | None = f"{VOLUME_MOUNT}/bench_outputs/stage3_opd_235b",
) -> dict[str, Any]:
    """Benchmark one Stage 3 OPD student checkpoint on A10G (XGrammar + optional unguided)."""
    import re
    from transformers import AutoTokenizer
    from vllm import LLM
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams

    from kyc.schema import EvalCase, load_json_schema
    from kyc.serve.modal_bench import format_prediction_record

    t0 = time.perf_counter()
    schema = load_json_schema()
    cases = [EvalCase.model_validate(item) for item in cases_payload]
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "__", model_id).strip("_")

    print(
        f"[Student Eval] Loading {model_path} (id={model_id}, stage={stage}) on {gpu_spec}...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    prompts = [
        _render_chat_prompt(
            tokenizer,
            build_messages(case.packet_text, prompt_mode=prompt_mode),
            enable_thinking=False,
        )
        for case in cases
    ]

    load_t0 = time.perf_counter()
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        enable_prefix_caching=True,
        gpu_memory_utilization=0.90,
        max_model_len=max_model_len,
        tensor_parallel_size=1,
    )
    load_s = time.perf_counter() - load_t0

    variants: list[tuple[str, str, bool]] = [(stage, f"{slug}__{stage}__{prompt_mode}.jsonl", True)]
    if include_unguided:
        ug_stage = f"{stage}_unguided"
        variants.append((ug_stage, f"{slug}__{ug_stage}__{prompt_mode}.jsonl", False))

    variant_results: dict[str, Any] = {}
    for var_stage, filename, use_xgrammar in variants:
        sp_kwargs: dict[str, Any] = {
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if use_xgrammar:
            sp_kwargs["structured_outputs"] = StructuredOutputsParams(json=schema)
        sp = SamplingParams(**sp_kwargs)

        gen_t0 = time.perf_counter()
        outputs = llm.generate(prompts, sp)
        gen_s = time.perf_counter() - gen_t0

        n_cases = max(1, len(cases))
        billable_s = (load_s / len(variants)) + gen_s
        var_cost_usd = estimate_gpu_cost_usd(gpu_spec, billable_s)
        per_case_ms = (gen_s * 1000.0) / n_cases
        per_case_cost = var_cost_usd / n_cases

        records: list[dict[str, Any]] = []
        valid_count = 0
        for case, req_out in zip(cases, outputs, strict=True):
            comp = req_out.outputs[0]
            raw_text = comp.text or ""
            in_tok = len(req_out.prompt_token_ids or ())
            out_tok = len(comp.token_ids or ())
            rec = format_prediction_record(
                case_id=case.case_id,
                model_id=model_id,
                raw_response=raw_text,
                prompt_mode=prompt_mode,
                stage=var_stage,
                parameters=parameters,
                latency_ms=per_case_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                cost_usd=per_case_cost,
            )
            if rec.schema_valid:
                valid_count += 1
            records.append(rec.model_dump(mode="json"))

        vol_file: str | None = None
        if volume_out_dir:
            vpath = Path(volume_out_dir) / filename
            vpath.parent.mkdir(parents=True, exist_ok=True)
            with vpath.open("w", encoding="utf-8") as fh:
                for rec_dict in records:
                    fh.write(json.dumps(rec_dict, ensure_ascii=False) + "\n")
            vol_file = str(vpath)

        print(
            f"[Student Eval] stage={var_stage} (xgrammar={use_xgrammar}): "
            f"{valid_count}/{len(cases)} schema-valid in {gen_s:.1f}s.",
            flush=True,
        )
        variant_results[var_stage] = {
            "stage": var_stage,
            "use_xgrammar": use_xgrammar,
            "filename": filename,
            "volume_out_path": vol_file,
            "num_cases": len(cases),
            "schema_valid_count": valid_count,
            "schema_valid_rate": round(valid_count / n_cases, 4),
            "gen_seconds": round(gen_s, 2),
            "estimated_cost_usd": round(var_cost_usd, 4),
            "records": records,
        }

    total_s = round(time.perf_counter() - t0, 2)
    return {
        "model_id": model_id,
        "model_path": model_path,
        "stage": stage,
        "gpu": gpu_spec,
        "load_seconds": round(load_s, 2),
        "total_runtime_seconds": total_s,
        "total_estimated_gpu_cost_usd": round(estimate_gpu_cost_usd(gpu_spec, total_s), 4),
        "variants": variant_results,
    }


def _execute_stage_c_local(
    cfg_dict: dict[str, Any],
    *,
    on_checkpoint_save: Any = None,
) -> dict[str, Any]:
    """Execute Stage C Reverse-KL OPD LoRA trainer via ``kyc.train.logit_opd``."""
    from kyc.train.logit_opd import _run_opd_training

    hourly_usd = round(gpu_hourly_rate_usd(cfg_dict["gpu_stage_c"]), 4)
    kl_clip_raw = cfg_dict.get("kl_clip")
    ns = argparse.Namespace(
        init_model_path=cfg_dict["student_model_path"],
        teacher_model=cfg_dict["teacher_model"],
        data=Path(cfg_dict["teacher_logprobs_path"]),
        eval_cases=None,
        out_dir=Path(cfg_dict["out_dir"]),
        lora_r=int(cfg_dict["lora_r"]),
        lora_alpha=int(cfg_dict["lora_alpha"]),
        lora_dropout=float(cfg_dict["lora_dropout"]),
        lr=float(cfg_dict["lr"]),
        weight_decay=0.01,
        warmup_ratio=0.05,
        max_grad_norm=1.0,
        epochs=float(cfg_dict["epochs"]),
        max_steps=int(cfg_dict["max_steps"]),
        grad_accum=int(cfg_dict["grad_accum"]),
        max_seq_len=int(cfg_dict["max_seq_len"]),
        kl_clip=float(kl_clip_raw) if kl_clip_raw is not None else None,
        save_every_steps=int(cfg_dict.get("save_every_steps", 25)),
        alpha_ce=float(cfg_dict["alpha_ce"]),
        reward_gate=float(cfg_dict["reward_gate"]),
        alpha_pg=float(cfg_dict["alpha_pg"]),
        no_tail_bucket=not bool(cfg_dict["include_tail_bucket"]),
        bf16=bool(cfg_dict["bf16"]),
        merge=bool(cfg_dict["merge"]),
        seed=int(cfg_dict["seed"]),
        gpu_hourly_usd=hourly_usd,
    )
    train_cfg = build_opd_config(ns)
    return _run_opd_training(train_cfg, on_checkpoint_save=on_checkpoint_save)


# ---------------------------------------------------------------------------
# Modal app & GPU worker definitions (guarded for CPU-only imports)
# ---------------------------------------------------------------------------

try:
    import modal  # type: ignore[import-not-found]
except ImportError:
    modal = None


if modal is not None:
    opd_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    hf_cache_volume = modal.Volume.from_name("kyc-hf-cache", create_if_missing=True)

    vllm_image = (
        modal.Image.from_registry(
            "nvidia/cuda:12.8.0-devel-ubuntu22.04",
            add_python="3.11",
        )
        .apt_install("ninja-build")
        .pip_install(
            f"vllm>={MIN_VLLM_VERSION}",
            "xgrammar>=0.1.18",
            "transformers>=4.51",
            "hf_transfer>=0.1.8",
            "pydantic>=2.7",
            "jsonschema>=4.20",
            "numpy>=1.26",
            "scikit-learn>=1.4",
            "pyyaml>=6.0",
        )
        .env(
            {
                "CUDA_HOME": "/usr/local/cuda",
                "HF_HOME": "/root/.cache/huggingface",
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            }
        )
        .add_local_python_source("kyc")
    )

    train_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.5",
            "transformers>=4.51,<5.0",
            "peft>=0.15",
            "accelerate>=1.2",
            "sentencepiece>=0.2",
            "protobuf>=4.25",
            "hf_transfer>=0.1.8",
            "httpx>=0.27",
            "openai>=1.0",
            "numpy>=1.26",
            "scikit-learn>=1.4",
            "pydantic>=2.7",
            "jsonschema>=4.20",
            "pyyaml>=6.0",
        )
        .env(
            {
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        .add_local_python_source("kyc")
    )

    app = modal.App(name=APP_NAME)

    @app.function(
        image=vllm_image,
        gpu="A10G",
        volumes={VOLUME_MOUNT: opd_volume},
        timeout=3600,
    )
    def run_stage_a_rollouts(cfg_dict: dict[str, Any]) -> dict[str, Any]:
        """Modal Stage A worker: student on-policy rollouts on A10G."""
        opd_volume.reload()
        res = _execute_stage_a_local(cfg_dict)
        opd_volume.commit()
        return res

    @app.function(
        image=vllm_image,
        gpu="H100:4",
        volumes={VOLUME_MOUNT: opd_volume, "/root/.cache/huggingface": hf_cache_volume},
        timeout=7200,
    )
    def run_stage_b_teacher_logprobs(cfg_dict: dict[str, Any]) -> dict[str, Any]:
        """Modal Stage B worker: 235B FP8 white-box top-K teacher logprobs."""
        opd_volume.reload()
        hf_cache_volume.reload()

        def _commit_chunk(done: int, path: Path) -> None:
            print(f"[Stage B] Committing Modal volume after {done} sequences ({path})...", flush=True)
            opd_volume.commit()

        res = _execute_stage_b_local(cfg_dict, on_chunk_save=_commit_chunk)
        opd_volume.commit()
        hf_cache_volume.commit()
        return res

    @app.function(
        image=vllm_image,
        gpu="H100:4",
        volumes={VOLUME_MOUNT: opd_volume, "/root/.cache/huggingface": hf_cache_volume},
        timeout=7200,
    )
    def run_teacher_eval_modal(
        teacher_model: str,
        cases_payload: list[dict[str, Any]],
        prompt_modes: tuple[str, ...],
        gpu_spec: str,
        max_model_len: int = 12288,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        max_num_seqs: int = 32,
        stage: str = "baseline",
    ) -> dict[str, Any]:
        """Modal multi-GPU worker benchmarking the 235B FP8 teacher on eval cases."""
        opd_volume.reload()
        hf_cache_volume.reload()
        res = _execute_teacher_eval_local(
            teacher_model=teacher_model,
            cases_payload=cases_payload,
            prompt_modes=prompt_modes,
            gpu_spec=gpu_spec,
            max_model_len=max_model_len,
            max_tokens=max_tokens,
            temperature=temperature,
            max_num_seqs=max_num_seqs,
            stage=stage,
        )
        opd_volume.commit()
        hf_cache_volume.commit()
        return res

    @app.function(
        image=vllm_image,
        gpu="A10G",
        volumes={VOLUME_MOUNT: opd_volume},
        timeout=3600,
    )
    def run_student_eval_modal(
        model_path: str,
        model_id: str,
        stage: str,
        cases_payload: list[dict[str, Any]],
        prompt_mode: str = "zero_shot",
        gpu_spec: str = "A10G",
        include_unguided: bool = True,
    ) -> dict[str, Any]:
        """Modal A10G worker benchmarking one OPD student checkpoint."""
        opd_volume.reload()
        res = _execute_student_eval_local(
            model_path=model_path,
            model_id=model_id,
            stage=stage,
            cases_payload=cases_payload,
            prompt_mode=prompt_mode,
            gpu_spec=gpu_spec,
            include_unguided=include_unguided,
        )
        opd_volume.commit()
        return res

    @app.function(
        image=train_image,
        gpu="A100-80GB",
        volumes={VOLUME_MOUNT: opd_volume},
        timeout=7200,
    )
    def run_stage_c_train_opd(cfg_dict: dict[str, Any]) -> dict[str, Any]:
        """Modal Stage C worker: On-Policy Reverse-KL LoRA training on A100-80GB."""
        opd_volume.reload()

        def _commit_ckpt(step: int, ckpt_dir: Path) -> None:
            print(f"[Stage C] Mid-run checkpoint saved at step {step} ({ckpt_dir}); committing volume...", flush=True)
            opd_volume.commit()

        res = _execute_stage_c_local(cfg_dict, on_checkpoint_save=_commit_ckpt)
        opd_volume.commit()
        return res


def run_teacher_eval_pipeline(
    *,
    teacher_model: str = DEFAULT_TEACHER_MODEL,
    eval_cases_path: Path = Path("data/eval/eval_cases.jsonl"),
    out_dir: Path = Path("results/stage1/whitebox_235b"),
    prompt_modes: tuple[str, ...] = ("best_prompt", "zero_shot"),
    gpu_spec: str = "H100:4",
    max_model_len: int = 12288,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    stage: str = "baseline",
) -> dict[str, Any]:
    """Run 250-case evaluation benchmark of the 235B FP8 teacher on Modal."""
    if modal is None:
        raise RuntimeError(
            "Modal is not installed in this environment. Install `modal` and configure "
            "an API Token (ak-/as-) — NOT a Proxy Token (wk-/ws-)."
        )
    from kyc.bench.runner import load_eval_cases

    cases = load_eval_cases(eval_cases_path)
    cases_payload = [c.model_dump(mode="json") for c in cases]
    out_dir.mkdir(parents=True, exist_ok=True)

    with modal.enable_output():
        with app.run(detach=True):
            res = run_teacher_eval_modal.with_options(gpu=gpu_spec).remote(
                teacher_model=teacher_model,
                cases_payload=cases_payload,
                prompt_modes=prompt_modes,
                gpu_spec=gpu_spec,
                max_model_len=max_model_len,
                max_tokens=max_tokens,
                temperature=temperature,
                stage=stage,
            )

    written_files: dict[str, str] = {}
    compact_modes: dict[str, Any] = {}
    for mode, info in res["modes"].items():
        local_path = out_dir / info["filename"]
        with local_path.open("w", encoding="utf-8") as fh:
            for rec in info["records"]:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        written_files[mode] = str(local_path)
        compact_modes[mode] = {k: v for k, v in info.items() if k != "records"}
        compact_modes[mode]["local_out_path"] = str(local_path)

    summary = {
        "teacher_model": res["teacher_model"],
        "gpu": res["gpu"],
        "tensor_parallel_size": res["tensor_parallel_size"],
        "num_cases": len(cases),
        "load_seconds": res["load_seconds"],
        "total_runtime_seconds": res["total_runtime_seconds"],
        "total_estimated_gpu_cost_usd": res["total_estimated_gpu_cost_usd"],
        "written_files": written_files,
        "modes": compact_modes,
    }
    (out_dir / "eval_run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def run_student_eval_pipeline(
    checkpoints: list[tuple[str, str]],
    *,
    model_id: str = DEFAULT_STUDENT_MODEL,
    eval_cases_path: Path = Path("data/eval/eval_cases.jsonl"),
    out_dir: Path = Path("results/stage3/opd_235b"),
    prompt_mode: str = "zero_shot",
    gpu_spec: str = "A10G",
    include_unguided: bool = True,
) -> dict[str, Any]:
    """Fan out parallel A10G eval jobs for multiple OPD checkpoints via ``.spawn()``."""
    if modal is None:
        raise RuntimeError(
            "Modal is not installed in this environment. Install `modal` and configure "
            "an API Token (ak-/as-) — NOT a Proxy Token (wk-/ws-)."
        )
    from kyc.bench.runner import load_eval_cases

    cases = load_eval_cases(eval_cases_path)
    cases_payload = [c.model_dump(mode="json") for c in cases]
    out_dir.mkdir(parents=True, exist_ok=True)

    with modal.enable_output():
        with app.run(detach=True):
            handles = [
                (
                    stage_name,
                    run_student_eval_modal.with_options(gpu=gpu_spec).spawn(
                        model_path=ckpt_path,
                        model_id=model_id,
                        stage=stage_name,
                        cases_payload=cases_payload,
                        prompt_mode=prompt_mode,
                        gpu_spec=gpu_spec,
                        include_unguided=include_unguided,
                    ),
                )
                for stage_name, ckpt_path in checkpoints
            ]
            raw_results = [(stage_name, h.get()) for stage_name, h in handles]

    written_files: dict[str, str] = {}
    compact_runs: dict[str, Any] = {}
    total_cost = 0.0
    for stage_name, res in raw_results:
        total_cost += float(res.get("total_estimated_gpu_cost_usd", 0.0))
        compact_vars: dict[str, Any] = {}
        for var_stage, info in res["variants"].items():
            local_path = out_dir / info["filename"]
            with local_path.open("w", encoding="utf-8") as fh:
                for rec in info["records"]:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written_files[var_stage] = str(local_path)
            compact_vars[var_stage] = {k: v for k, v in info.items() if k != "records"}
            compact_vars[var_stage]["local_out_path"] = str(local_path)
        compact_runs[stage_name] = {
            "model_path": res["model_path"],
            "gpu": res["gpu"],
            "load_seconds": res["load_seconds"],
            "total_runtime_seconds": res["total_runtime_seconds"],
            "total_estimated_gpu_cost_usd": res["total_estimated_gpu_cost_usd"],
            "variants": compact_vars,
        }

    summary = {
        "model_id": model_id,
        "num_cases": len(cases),
        "prompt_mode": prompt_mode,
        "total_estimated_gpu_cost_usd": round(total_cost, 4),
        "written_files": written_files,
        "runs": compact_runs,
    }
    (out_dir / "student_eval_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def _wait_for_spawned_call(
    handle: Any,
    *,
    stage_label: str,
    poll_timeout: float = 300.0,
) -> dict[str, Any]:
    """Wait for a spawned Modal FunctionCall, reconnecting cleanly on transient drops."""
    call_id = getattr(handle, "object_id", None)
    fc = handle
    while True:
        try:
            return fc.get(timeout=poll_timeout)
        except TimeoutError:
            print(f"[OPD Pipeline] {stage_label} ({call_id}) still running on Modal...", flush=True)
            continue
        except Exception as exc:
            name = type(exc).__name__.lower()
            msg = str(exc).lower()
            transient = any(
                k in name or k in msg
                for k in (
                    "connection",
                    "timeout",
                    "ssl",
                    "eof",
                    "unavailable",
                    "reset",
                    "brokenpipe",
                    "stream",
                    "deadline",
                )
            )
            if not transient or not call_id:
                raise
            print(
                f"[OPD Pipeline] Transient disconnect waiting on {stage_label} ({call_id}): "
                f"{type(exc).__name__}: {exc}. Reconnecting in 10s...",
                flush=True,
            )
            time.sleep(10)
            fc = modal.FunctionCall.from_id(call_id)


def run_opd_pipeline(
    cfg: OPDPipelineConfig,
    *,
    stages: tuple[str, ...] = SUPPORTED_STAGES,
) -> dict[str, Any]:
    """Execute selected stages (A -> B -> C) sequentially on Modal GPUs."""
    cfg.validate()
    if modal is None:
        raise RuntimeError(
            "Modal is not installed in this environment. Install `modal` and configure "
            "an API Token (ak-/as-) — NOT a Proxy Token (wk-/ws-)."
        )

    clean_stages = tuple(s.strip().lower() for s in stages if s.strip())
    cfg_dict = cfg.to_dict()
    results: dict[str, Any] = {}
    total_cost_usd = 0.0
    t0 = time.perf_counter()

    with modal.enable_output():
        with app.run(detach=True):
            if "a" in clean_stages:
                print(f"[OPD Pipeline] Spawning Stage A on {cfg.gpu_stage_a}...", flush=True)
                h_a = run_stage_a_rollouts.with_options(gpu=cfg.gpu_stage_a).spawn(cfg_dict)
                print(f"[OPD Pipeline] Stage A call_id={h_a.object_id}", flush=True)
                res_a = _wait_for_spawned_call(h_a, stage_label="Stage A")
                results["stage_a"] = res_a
                total_cost_usd += float(res_a.get("estimated_cost_usd", 0.0))

            if "b" in clean_stages:
                print(f"[OPD Pipeline] Spawning Stage B on {cfg.gpu_stage_b}...", flush=True)
                h_b = run_stage_b_teacher_logprobs.with_options(gpu=cfg.gpu_stage_b).spawn(cfg_dict)
                print(f"[OPD Pipeline] Stage B call_id={h_b.object_id}", flush=True)
                res_b = _wait_for_spawned_call(h_b, stage_label="Stage B")
                results["stage_b"] = res_b
                total_cost_usd += float(res_b.get("estimated_cost_usd", 0.0))

            if "c" in clean_stages:
                print(f"[OPD Pipeline] Spawning Stage C on {cfg.gpu_stage_c}...", flush=True)
                h_c = run_stage_c_train_opd.with_options(gpu=cfg.gpu_stage_c).spawn(cfg_dict)
                print(f"[OPD Pipeline] Stage C call_id={h_c.object_id}", flush=True)
                res_c = _wait_for_spawned_call(h_c, stage_label="Stage C")
                results["stage_c"] = res_c
                total_cost_usd += float(res_c.get("estimated_gpu_cost_usd", 0.0))

    return {
        "app_name": APP_NAME,
        "volume_name": VOLUME_NAME,
        "stages_executed": list(clean_stages),
        "total_wall_seconds": round(time.perf_counter() - t0, 2),
        "total_estimated_gpu_cost_usd": round(total_cost_usd, 4),
        "merged_dir": f"{cfg.out_dir.rstrip('/')}/merged" if "c" in clean_stages else None,
        "results": results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.train.modal_opd",
        description="Modal 3-stage White-Box Top-K Logit OPD pipeline (Qwen3-235B FP8 -> Qwen3-4B).",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default="a,b,c",
        help="Comma-separated stages to run: a (rollouts), b (235B logprobs), c (Reverse-KL LoRA).",
    )
    parser.add_argument(
        "--student-model-path",
        type=str,
        default=f"{VOLUME_MOUNT}/outputs/stage2_dapt_v2_lora/merged",
        help="Student checkpoint path on Modal volume or HF model ID.",
    )
    parser.add_argument(
        "--teacher-model",
        type=str,
        default=DEFAULT_TEACHER_MODEL,
        help="White-box teacher HF model ID (must share exact 151,936 vocab with student).",
    )
    parser.add_argument(
        "--train-cases",
        type=str,
        default=f"{VOLUME_MOUNT}/data/train_cases.jsonl",
        help="Train EvalCase JSONL path on Modal volume.",
    )
    parser.add_argument(
        "--rollouts-path",
        type=str,
        default=f"{VOLUME_MOUNT}/data/opd_235b_r1_student_rollouts.jsonl.gz",
        help="Stage A output / Stage B input path on Modal volume.",
    )
    parser.add_argument(
        "--teacher-logprobs-path",
        type=str,
        default=f"{VOLUME_MOUNT}/data/opd_235b_r1_teacher_logprobs.jsonl.gz",
        help="Stage B output / Stage C input path on Modal volume.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=f"{VOLUME_MOUNT}/outputs/stage3_opd_235b_r1",
        help="Stage C LoRA & merged checkpoint output directory on Modal volume.",
    )
    parser.add_argument("--num-cases", type=int, default=1000, help="Stratified rollout case count.")
    parser.add_argument(
        "--student-prompt-mode",
        choices=PROMPT_MODES,
        default="zero_shot",
        help="Prompt mode fed to student during Stage A rollouts and Stage C training.",
    )
    parser.add_argument(
        "--teacher-prompt-mode",
        choices=PROMPT_MODES,
        default="best_prompt",
        help="Prompt mode fed to 235B teacher during Stage B logprob extraction.",
    )
    parser.add_argument("--topk", type=int, default=20, help="Top-K teacher logprobs cached per token.")
    parser.add_argument("--gpu-stage-a", type=str, default="A10G", help="Modal GPU for Stage A.")
    parser.add_argument("--gpu-stage-b", type=str, default="H100:4", help="Modal GPU for Stage B.")
    parser.add_argument("--gpu-stage-c", type=str, default="A100-80GB", help="Modal GPU for Stage C.")
    parser.add_argument("--lora-r", type=int, default=32, help="LoRA rank for Stage C.")
    parser.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha for Stage C.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Peak learning rate for Stage C.")
    parser.add_argument("--epochs", type=float, default=1.0, help="Training epochs for Stage C.")
    parser.add_argument("--max-steps", type=int, default=-1, help="Optional optimizer step cap.")
    parser.add_argument("--grad-accum", type=int, default=16, help="Grad accumulation for Stage C.")
    parser.add_argument(
        "--kl-clip",
        type=float,
        default=None,
        help="Optional per-token reverse-KL upper clamp (default: None — no hard zero-grad clamp).",
    )
    parser.add_argument(
        "--save-every-steps",
        type=int,
        default=25,
        help="Mid-run checkpoint save + Modal volume commit cadence (steps).",
    )
    parser.add_argument("--alpha-ce", type=float, default=0.05, help="Verifier-gated CE anchor weight.")
    parser.add_argument("--reward-gate", type=float, default=0.75, help="Minimum reward for CE anchor.")
    parser.add_argument("--alpha-pg", type=float, default=0.0, help="Optional OPD PG loss weight.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--eval-teacher",
        action="store_true",
        help="Run a 250-case Modal eval benchmark of the 235B FP8 teacher (no OPD training).",
    )
    parser.add_argument(
        "--eval-cases",
        type=Path,
        default=Path("data/eval/eval_cases.jsonl"),
        help="Local eval_cases.jsonl path used with --eval-teacher.",
    )
    parser.add_argument(
        "--eval-out-dir",
        type=Path,
        default=Path("results/stage1/whitebox_235b"),
        help="Local output directory for --eval-teacher prediction JSONL files.",
    )
    parser.add_argument(
        "--eval-prompt-modes",
        type=str,
        default="best_prompt,zero_shot",
        help="Comma-separated prompt modes for --eval-teacher (reuses single 235B vLLM engine).",
    )
    parser.add_argument(
        "--eval-students",
        type=str,
        default=None,
        help=(
            "Comma-separated 'stage_name=/vol/kyc/.../merged' checkpoint pairs to benchmark "
            "in parallel on A10G (e.g. stage3_opd_235b_r1=/vol/kyc/outputs/stage3_opd_235b_r1/merged,...)."
        ),
    )
    parser.add_argument(
        "--student-eval-out-dir",
        type=Path,
        default=Path("results/stage3/opd_235b"),
        help="Local output directory for --eval-students prediction JSONL files.",
    )
    parser.add_argument(
        "--no-unguided",
        action="store_true",
        help="Disable unguided raw JSON sweep during --eval-students.",
    )
    parser.add_argument(
        "--dry-run",
        "--check-config",
        dest="dry_run",
        action="store_true",
        help="Print JSON pipeline plan and exit without launching Modal containers.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.eval_teacher:
        modes = tuple(m.strip() for m in args.eval_prompt_modes.split(",") if m.strip())
        summary = run_teacher_eval_pipeline(
            teacher_model=args.teacher_model,
            eval_cases_path=args.eval_cases,
            out_dir=args.eval_out_dir,
            prompt_modes=modes,
            gpu_spec=args.gpu_stage_b,
        )
        print(json.dumps(summary, indent=2))
        return 0
    if args.eval_students:
        pairs: list[tuple[str, str]] = []
        for item in args.eval_students.split(","):
            entry = item.strip()
            if not entry:
                continue
            if "=" not in entry:
                raise ValueError(f"Expected 'stage=/path/to/merged', got {entry!r}.")
            sname, spath = entry.split("=", 1)
            pairs.append((sname.strip(), spath.strip()))
        summary = run_student_eval_pipeline(
            pairs,
            eval_cases_path=args.eval_cases,
            out_dir=args.student_eval_out_dir,
            prompt_mode=args.student_prompt_mode,
            gpu_spec=args.gpu_stage_a,
            include_unguided=not args.no_unguided,
        )
        print(json.dumps(summary, indent=2))
        return 0
    stages = tuple(s.strip().lower() for s in args.stages.split(",") if s.strip())
    cfg = OPDPipelineConfig(
        student_model_path=args.student_model_path,
        teacher_model=args.teacher_model,
        train_cases_path=args.train_cases,
        rollouts_path=args.rollouts_path,
        teacher_logprobs_path=args.teacher_logprobs_path,
        out_dir=args.out_dir,
        num_cases=args.num_cases,
        student_prompt_mode=args.student_prompt_mode,
        teacher_prompt_mode=args.teacher_prompt_mode,
        topk=args.topk,
        gpu_stage_a=args.gpu_stage_a,
        gpu_stage_b=args.gpu_stage_b,
        gpu_stage_c=args.gpu_stage_c,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lr=args.lr,
        epochs=args.epochs,
        max_steps=args.max_steps,
        grad_accum=args.grad_accum,
        kl_clip=args.kl_clip,
        save_every_steps=args.save_every_steps,
        alpha_ce=args.alpha_ce,
        reward_gate=args.reward_gate,
        alpha_pg=args.alpha_pg,
        seed=args.seed,
    )
    if args.dry_run:
        plan = build_opd_plan(cfg, stages=stages)
        print(json.dumps(plan, indent=2))
        return 0

    summary = run_opd_pipeline(cfg, stages=stages)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
