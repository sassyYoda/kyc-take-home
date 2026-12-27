"""White-box Top-K Logit On-Policy Distillation (OPD) trainer for Stage 3 KYC.

Implements two-stage cached white-box distillation (following Qwen3 / Thinking
Machines On-Policy Distillation):

1. **Cached Teacher Top-K Logprobs** (produced by Stage A student rollouts +
   Stage B teacher ``prompt_logprobs`` in ``kyc.train.modal_opd``):
   Each record stores ``student_prompt_token_ids``, ``completion_token_ids``
   (length ``T``), exact teacher log-probabilities on the student's sampled
   tokens ``teacher_chosen_logprobs`` (``log p_teacher(y_t | x, y_<t)``), and
   the teacher's top-K sparse distribution ``teacher_topk_ids`` +
   ``teacher_topk_logprobs`` (shape ``[T, K]``) from an identical-vocabulary
   teacher (e.g. ``Qwen/Qwen3-235B-A22B-Instruct-2507-FP8`` -> ``Qwen/Qwen3-4B``,
   both sharing exact ``151,936`` BPE vocabulary).

2. **Exact ``(K+1)``-Bucket Token-Level Reverse-KL Objective**:
   At every completion position ``t``, computes full-vocab student log-probs
   ``log p_s(· | x, y_<t)``, gathers student probabilities on the teacher's
   top-K support ``I_t``, and appends a residual tail bucket capturing all
   remaining probability mass ``1 - sum_{v in I_t} p(v)``. By the Data
   Processing Inequality, the resulting ``(K+1)``-bucket reverse-KL

       KL(p_s || p_t) = sum_{i=1}^{K+1} p_s(i) * (log p_s(i) - log p_t(i))

   is strictly non-negative, vanishes iff ``p_s == p_t`` on all top-K tokens
   and tail mass, and actively penalizes student probability mass placed
   outside the teacher's support without materializing ``[T, 151936]`` teacher
   tensors. Also tracks exact Thinking Machines OPD token-level advantage
   ``log p_teacher(y_t) - log p_student(y_t)`` and supports optional
   verifier-gated CE anchoring on high-reward rollouts.

All math helpers, stratified samplers, contamination checks, and CLI
``--dry-run`` run cleanly on CPU without loading model weights.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import random
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

from kyc.schema import EvalCase

LORA_TARGET_MODULES: Final[tuple[str, ...]] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

DEFAULT_STUDENT_MODEL: Final[str] = "Qwen/Qwen3-4B"
DEFAULT_TEACHER_MODEL: Final[str] = "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8"
REQUIRED_RECORD_KEYS: Final[tuple[str, ...]] = (
    "case_id",
    "student_prompt_token_ids",
    "completion_token_ids",
    "teacher_chosen_logprobs",
    "teacher_topk_ids",
    "teacher_topk_logprobs",
)


# ---------------------------------------------------------------------------
# Pure-Python data, stratification, alignment, and contamination utilities
# ---------------------------------------------------------------------------


def select_stratified_cases(
    cases: Sequence[EvalCase],
    *,
    num_cases: int = 1000,
    seed: int = 42,
) -> list[EvalCase]:
    """Deterministically select a stratified subset preserving ``stratum`` balance."""
    if num_cases <= 0:
        raise ValueError(f"num_cases must be positive, got {num_cases}.")
    if num_cases >= len(cases):
        return list(cases)

    by_stratum: dict[str, list[EvalCase]] = defaultdict(list)
    for case in cases:
        by_stratum[case.stratum].append(case)

    rng = random.Random(seed)
    strata = sorted(by_stratum.keys())
    for stratum in strata:
        by_stratum[stratum].sort(key=lambda c: c.case_id)
        rng.shuffle(by_stratum[stratum])

    total = len(cases)
    allocations: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    assigned = 0
    for stratum in strata:
        exact = num_cases * (len(by_stratum[stratum]) / total)
        floor_n = min(len(by_stratum[stratum]), int(math.floor(exact)))
        allocations[stratum] = floor_n
        assigned += floor_n
        remainders.append((exact - floor_n, stratum))

    # Largest-remainder allocation to hit exact num_cases.
    remainders.sort(key=lambda item: (-item[0], item[1]))
    idx = 0
    while assigned < num_cases and idx < len(remainders):
        _, stratum = remainders[idx]
        if allocations[stratum] < len(by_stratum[stratum]):
            allocations[stratum] += 1
            assigned += 1
        idx += 1

    selected: list[EvalCase] = []
    for stratum in strata:
        selected.extend(by_stratum[stratum][: allocations[stratum]])
    rng.shuffle(selected)
    return selected


def check_opd_contamination(
    case_ids: Sequence[str],
    eval_cases_path: Path,
    *,
    train_cases_by_id: dict[str, EvalCase] | None = None,
) -> dict[str, Any]:
    """Verify zero case_id, applicant name, or document-number overlap with eval split."""
    if not eval_cases_path.is_file():
        raise FileNotFoundError(f"Eval cases file not found: {eval_cases_path}")

    eval_ids: set[str] = set()
    eval_names: set[str] = set()
    eval_doc_nums: set[str] = set()
    with eval_cases_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            ec = EvalCase.model_validate_json(line)
            eval_ids.add(ec.case_id)
            eval_names.add(ec.packet_structured.applicant.full_name.strip().lower())
            eval_doc_nums.add(ec.packet_structured.identity_document.document_number.strip().upper())

    opd_id_set = set(case_ids)
    overlapping_ids = sorted(opd_id_set & eval_ids)

    overlapping_names: list[str] = []
    overlapping_docs: list[str] = []
    if train_cases_by_id:
        opd_names: set[str] = set()
        opd_docs: set[str] = set()
        for cid in opd_id_set:
            case = train_cases_by_id.get(cid)
            if case is None:
                continue
            opd_names.add(case.packet_structured.applicant.full_name.strip().lower())
            opd_docs.add(case.packet_structured.identity_document.document_number.strip().upper())
        overlapping_names = sorted(opd_names & eval_names)
        overlapping_docs = sorted(opd_docs & eval_doc_nums)

    passed = (
        len(overlapping_ids) == 0
        and len(overlapping_names) == 0
        and len(overlapping_docs) == 0
    )
    return {
        "passed": passed,
        "num_opd_cases": len(opd_id_set),
        "num_eval_cases": len(eval_ids),
        "overlapping_case_ids": overlapping_ids,
        "overlapping_applicant_names": overlapping_names,
        "overlapping_document_numbers": overlapping_docs,
    }


def save_opd_records(path: Path, records: Sequence[dict[str, Any]]) -> None:
    """Write OPD teacher-logprob records to ``.jsonl.gz``, ``.jsonl``, or ``.pt``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".pt":
        import torch

        torch.save(list(records), str(path))
        return
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_opd_records(path: Path) -> list[dict[str, Any]]:
    """Load OPD teacher-logprob records from ``.jsonl.gz``, ``.jsonl``, or ``.pt``."""
    if not path.is_file():
        raise FileNotFoundError(f"OPD teacher-logprob dataset not found: {path}")
    if path.suffix == ".pt":
        import torch

        data = torch.load(str(path), map_location="cpu", weights_only=False)
        if not isinstance(data, list):
            raise ValueError(f"Expected list of dicts in {path}, got {type(data).__name__}.")
        return data

    opener = gzip.open if path.suffix == ".gz" else Path.open
    records: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:  # type: ignore[operator]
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


def validate_opd_record(record: dict[str, Any], *, index: int = 0) -> tuple[int, int]:
    """Validate 1-to-1 token alignment of one cached OPD record.

    Returns ``(completion_len, topk)``. Raises ``ValueError`` on misalignment.
    """
    for key in REQUIRED_RECORD_KEYS:
        if key not in record:
            raise ValueError(f"OPD record {index} missing required key {key!r}.")

    prompt_ids = record["student_prompt_token_ids"]
    comp_ids = record["completion_token_ids"]
    chosen_lps = record["teacher_chosen_logprobs"]
    topk_ids = record["teacher_topk_ids"]
    topk_lps = record["teacher_topk_logprobs"]

    if not isinstance(prompt_ids, list) or len(prompt_ids) == 0:
        raise ValueError(f"OPD record {index} has empty student_prompt_token_ids.")
    if not isinstance(comp_ids, list) or len(comp_ids) == 0:
        raise ValueError(f"OPD record {index} has empty completion_token_ids.")

    t_len = len(comp_ids)
    if len(chosen_lps) != t_len:
        raise ValueError(
            f"OPD record {index} length mismatch: completion_token_ids={t_len} vs "
            f"teacher_chosen_logprobs={len(chosen_lps)}."
        )
    if len(topk_ids) != t_len or len(topk_lps) != t_len:
        raise ValueError(
            f"OPD record {index} length mismatch: completion_token_ids={t_len} vs "
            f"teacher_topk_ids={len(topk_ids)}, teacher_topk_logprobs={len(topk_lps)}."
        )

    k = len(topk_ids[0])
    if k < 1:
        raise ValueError(f"OPD record {index} has empty teacher_topk_ids at position 0.")
    for pos in range(t_len):
        if len(topk_ids[pos]) != k or len(topk_lps[pos]) != k:
            raise ValueError(
                f"OPD record {index} inconsistent top-K width at pos {pos}: "
                f"expected {k}, got ids={len(topk_ids[pos])}, lps={len(topk_lps[pos])}."
            )
    return t_len, k


def inspect_opd_dataset(path: Path) -> dict[str, Any]:
    """Validate all records in an OPD teacher-logprob dataset and summarize stats."""
    records = load_opd_records(path)
    if not records:
        raise ValueError(f"OPD dataset {path} contains zero records.")

    comp_lens: list[int] = []
    prompt_lens: list[int] = []
    rewards: list[float] = []
    valid_count = 0
    topk_vals: set[int] = set()
    case_ids: list[str] = []

    for idx, rec in enumerate(records):
        c_len, k = validate_opd_record(rec, index=idx)
        comp_lens.append(c_len)
        prompt_lens.append(len(rec["student_prompt_token_ids"]))
        topk_vals.add(k)
        case_ids.append(str(rec["case_id"]))
        if isinstance(rec.get("student_reward"), (int, float)):
            rewards.append(float(rec["student_reward"]))
        if rec.get("student_schema_valid") is True:
            valid_count += 1

    if len(topk_vals) != 1:
        raise ValueError(f"Inconsistent top-K values across records in {path}: {sorted(topk_vals)}.")

    return {
        "num_records": len(records),
        "unique_case_ids": len(set(case_ids)),
        "topk": next(iter(topk_vals)),
        "mean_prompt_tokens": round(sum(prompt_lens) / len(prompt_lens), 1),
        "max_prompt_tokens": max(prompt_lens),
        "mean_completion_tokens": round(sum(comp_lens) / len(comp_lens), 1),
        "max_completion_tokens": max(comp_lens),
        "student_rollout_reward_mean": (
            round(sum(rewards) / len(rewards), 4) if rewards else None
        ),
        "student_rollout_schema_valid_rate": round(valid_count / len(records), 4),
    }


def extract_completion_teacher_logprobs(
    prompt_logprobs: Sequence[dict[int, Any] | None],
    *,
    teacher_prompt_len: int,
    completion_token_ids: Sequence[int],
    topk: int = 16,
    round_digits: int = 5,
) -> tuple[list[float], list[list[int]], list[list[float]]]:
    """Extract aligned teacher chosen logprob + top-K distribution from vLLM ``prompt_logprobs``.

    For an input token sequence ``teacher_prompt_ids + completion_token_ids``:
    - ``prompt_logprobs[teacher_prompt_len + j]`` gives the exact log-prob
      distribution predicting ``completion_token_ids[j]`` given all preceding tokens.
    - Verifies 1-to-1 alignment: ``completion_token_ids[j]`` must be present in
      ``prompt_logprobs[teacher_prompt_len + j]`` (guaranteed by vLLM).
    """
    t_len = len(completion_token_ids)
    expected_total = teacher_prompt_len + t_len
    if len(prompt_logprobs) < expected_total:
        raise ValueError(
            f"prompt_logprobs too short: got {len(prompt_logprobs)}, expected >= {expected_total}."
        )
    if topk < 1:
        raise ValueError(f"topk must be >= 1, got {topk}.")

    chosen_lps: list[float] = []
    all_topk_ids: list[list[int]] = []
    all_topk_lps: list[list[float]] = []

    def _lp_val(entry: Any) -> float:
        return float(entry.logprob) if hasattr(entry, "logprob") else float(entry)

    for j, tok_id in enumerate(completion_token_ids):
        pos = teacher_prompt_len + j
        lp_dict = prompt_logprobs[pos]
        if not lp_dict or tok_id not in lp_dict:
            raise ValueError(
                f"Teacher prompt_logprobs alignment error at completion pos {j} "
                f"(seq pos {pos}): expected token_id={tok_id} in prompt_logprobs."
            )
        chosen_lp = round(_lp_val(lp_dict[tok_id]), round_digits)
        chosen_lps.append(chosen_lp)

        sorted_items = sorted(
            ((int(tid), _lp_val(val)) for tid, val in lp_dict.items()),
            key=lambda kv: kv[1],
            reverse=True,
        )[:topk]
        if len(sorted_items) < topk:
            # Pad deterministically if a mock/edge dict has fewer than topk entries.
            last_tid, last_lp = sorted_items[-1]
            while len(sorted_items) < topk:
                sorted_items.append((last_tid, min(last_lp - 10.0, -30.0)))

        all_topk_ids.append([tid for tid, _ in sorted_items])
        all_topk_lps.append([round(lp, round_digits) for _, lp in sorted_items])

    return chosen_lps, all_topk_ids, all_topk_lps


# ---------------------------------------------------------------------------
# Differentiable PyTorch Token-Level Reverse-KL & OPD Loss
# ---------------------------------------------------------------------------


def compute_topk_reverse_kl(
    student_logits: Any,
    teacher_topk_ids: Any,
    teacher_topk_logprobs: Any,
    *,
    include_tail_bucket: bool = True,
    kl_clip: float | None = None,
    eps_tail: float = 1e-6,
) -> tuple[Any, Any]:
    """Compute differentiable token-level Reverse-KL ``KL(p_student || p_teacher)``.

    Args:
        student_logits: Tensor of shape ``[T, V]`` (or ``[..., V]``) raw student logits
            at completion positions predicting ``y_0 .. y_{T-1}``.
        teacher_topk_ids: LongTensor of shape ``[T, K]`` (or ``[..., K]``) teacher top-K
            vocabulary token indices.
        teacher_topk_logprobs: FloatTensor of shape ``[T, K]`` (or ``[..., K]``) teacher
            full-vocabulary log-probabilities on ``teacher_topk_ids``.
        include_tail_bucket: When True (recommended), appends a ``(K+1)``-th residual
            bucket ``1 - sum_{v in topK} p(v)`` to both student and teacher distributions.
            Guarantees strict non-negativity, ``KL(p || p) == 0``, and penalizes student
            probability mass outside the teacher's top-K support.
        kl_clip: Optional per-token upper clamp on ``kl_t`` for gradient stability.
        eps_tail: Floor probability for the residual tail bucket to prevent ``log(0)``.

    Returns:
        ``(clipped_kl_per_token, raw_kl_per_token)`` tensors of shape ``[T]`` (or ``[...]``).
    """
    import torch
    import torch.nn.functional as F

    logits_f32 = student_logits.float()
    log_p_s_full = F.log_softmax(logits_f32, dim=-1)
    idx = teacher_topk_ids.long()
    log_p_s_topk = torch.gather(log_p_s_full, dim=-1, index=idx)
    log_p_t_topk = teacher_topk_logprobs.float()

    if include_tail_bucket:
        # Teacher probabilities on top-K + residual tail mass.
        q_topk = torch.exp(log_p_t_topk.clamp(max=0.0))
        q_sum = q_topk.sum(dim=-1, keepdim=True)
        # Guard against tiny FP8/rounding overshoot (>1.0) in cached logprobs.
        q_scale = torch.clamp(q_sum, min=1.0 - eps_tail)
        q_topk_safe = torch.where(
            q_sum > (1.0 - eps_tail),
            q_topk * ((1.0 - eps_tail) / q_scale),
            q_topk,
        )
        q_tail = torch.clamp(1.0 - q_topk_safe.sum(dim=-1, keepdim=True), min=eps_tail)
        q_ext = torch.cat([q_topk_safe, q_tail], dim=-1)
        q_ext = q_ext / q_ext.sum(dim=-1, keepdim=True)
        log_q_ext = torch.log(q_ext.clamp(min=1e-12))

        # Student probabilities on top-K + exact residual tail mass from full-vocab softmax.
        p_topk = torch.exp(log_p_s_topk.clamp(max=0.0))
        p_sum = p_topk.sum(dim=-1, keepdim=True)
        p_tail = torch.clamp(1.0 - p_sum, min=eps_tail)
        p_ext = torch.cat([p_topk, p_tail], dim=-1)
        p_ext = p_ext / p_ext.sum(dim=-1, keepdim=True)
        log_p_ext = torch.log(p_ext.clamp(min=1e-12))

        raw_kl = (p_ext * (log_p_ext - log_q_ext)).sum(dim=-1)
    else:
        # Renormalized reverse-KL restricted purely to teacher top-K support.
        log_p_norm = F.log_softmax(log_p_s_topk, dim=-1)
        log_q_norm = F.log_softmax(log_p_t_topk, dim=-1)
        p_norm = torch.exp(log_p_norm)
        raw_kl = (p_norm * (log_p_norm - log_q_norm)).sum(dim=-1)

    raw_kl = torch.clamp(raw_kl, min=0.0)
    if kl_clip is not None and kl_clip > 0:
        clipped_kl = torch.clamp(raw_kl, max=float(kl_clip))
    else:
        clipped_kl = raw_kl
    return clipped_kl, raw_kl


def compute_opd_sequence_loss(
    student_logits: Any,
    completion_token_ids: Any,
    teacher_chosen_logprobs: Any,
    teacher_topk_ids: Any,
    teacher_topk_logprobs: Any,
    *,
    student_reward: float | None = None,
    kl_clip: float | None = None,
    alpha_ce: float = 0.05,
    reward_gate: float = 0.75,
    alpha_pg: float = 0.0,
    include_tail_bucket: bool = True,
) -> dict[str, Any]:
    """Compute combined OPD Reverse-KL loss and Thinking Machines token-advantage stats.

    Args:
        student_logits: ``[T, V]`` logits predicting ``completion_token_ids[0..T-1]``.
        completion_token_ids: ``[T]`` LongTensor of sampled completion token IDs.
        teacher_chosen_logprobs: ``[T]`` FloatTensor of ``log p_teacher(y_t | x, y_<t)``.
        teacher_topk_ids: ``[T, K]`` LongTensor of teacher top-K token IDs.
        teacher_topk_logprobs: ``[T, K]`` FloatTensor of teacher top-K log-probabilities.
        student_reward: Scalar reward from ``score_completion_reward`` (used to gate CE).
        kl_clip: Per-token clamp for reverse-KL stability.
        alpha_ce: Weight of verifier-gated NLL anchor applied ONLY when
            ``student_reward >= reward_gate`` (0.0 disables CE anchoring).
        reward_gate: Minimum rollout reward to enable CE anchor.
        alpha_pg: Optional weight of Monte-Carlo OPD policy-gradient term
            ``-stop_grad(log p_t(y_t) - log p_s(y_t)) * log p_s(y_t)``.
        include_tail_bucket: Whether to include the ``(K+1)``-th residual tail bucket.

    Returns:
        Dict with differentiable ``loss`` scalar plus detached telemetry scalars:
        ``reverse_kl``, ``raw_reverse_kl``, ``opd_advantage_mean``, ``opd_advantage_std``,
        ``ce_loss``, and ``ce_active``.
    """
    import torch
    import torch.nn.functional as F

    clipped_kl, raw_kl = compute_topk_reverse_kl(
        student_logits,
        teacher_topk_ids,
        teacher_topk_logprobs,
        include_tail_bucket=include_tail_bucket,
        kl_clip=kl_clip,
    )
    loss_rkl = clipped_kl.mean()

    log_p_s_full = F.log_softmax(student_logits.float(), dim=-1)
    comp_idx = completion_token_ids.long().unsqueeze(-1)
    log_p_s_chosen = torch.gather(log_p_s_full, dim=-1, index=comp_idx).squeeze(-1)
    log_p_t_chosen = teacher_chosen_logprobs.float()

    # Exact Thinking Machines OPD token-level advantage: log p_teacher(y_t) - log p_student(y_t)
    token_adv = (log_p_t_chosen - log_p_s_chosen).detach()

    ce_loss = (-log_p_s_chosen).mean()
    ce_active = bool(
        alpha_ce > 0.0
        and student_reward is not None
        and float(student_reward) >= float(reward_gate)
    )

    total_loss = loss_rkl
    if ce_active:
        total_loss = total_loss + float(alpha_ce) * ce_loss
    if alpha_pg > 0.0:
        pg_loss = -(token_adv.clamp(-5.0, 5.0) * log_p_s_chosen).mean()
        total_loss = total_loss + float(alpha_pg) * pg_loss

    return {
        "loss": total_loss,
        "reverse_kl": float(loss_rkl.detach().item()),
        "raw_reverse_kl": float(raw_kl.mean().detach().item()),
        "opd_advantage_mean": float(token_adv.mean().item()),
        "opd_advantage_std": float(token_adv.std(unbiased=False).item()),
        "ce_loss": float(ce_loss.detach().item()),
        "ce_active": ce_active,
    }


# ---------------------------------------------------------------------------
# Stage C Config Builder & PyTorch + PEFT BF16 LoRA Training Loop
# ---------------------------------------------------------------------------


def _count_params(model: Any) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return int(trainable), int(total)


def _estimate_gpu_cost(runtime_seconds: float, hourly_rate_usd: float) -> float:
    return round((max(0.0, runtime_seconds) / 3600.0) * max(0.0, hourly_rate_usd), 6)


def build_opd_config(args: argparse.Namespace) -> dict[str, Any]:
    """Validate CLI args and OPD cached logprob dataset, returning a reproducible config."""
    if args.lr <= 0 or args.epochs <= 0:
        raise ValueError("--lr and --epochs must be positive.")
    if args.lora_r <= 0 or args.lora_alpha <= 0:
        raise ValueError("--lora-r and --lora-alpha must be positive.")
    if args.grad_accum <= 0 or args.max_seq_len < 512:
        raise ValueError("--grad-accum must be >= 1 and --max-seq-len >= 512.")
    if args.kl_clip is not None and args.kl_clip <= 0:
        raise ValueError("--kl-clip must be positive when provided.")
    if args.alpha_ce < 0 or args.alpha_pg < 0:
        raise ValueError("--alpha-ce and --alpha-pg must be non-negative.")

    stats = inspect_opd_dataset(args.data)
    num_records = int(stats["num_records"])
    steps_per_epoch = max(1, (num_records + args.grad_accum - 1) // args.grad_accum)
    est_total_steps = (
        int(args.max_steps)
        if args.max_steps > 0
        else max(1, int(round(steps_per_epoch * args.epochs)))
    )

    contamination: dict[str, Any] | None = None
    if args.eval_cases is not None:
        records = load_opd_records(args.data)
        contamination = check_opd_contamination(
            [str(r["case_id"]) for r in records],
            args.eval_cases,
        )
        if not contamination["passed"]:
            raise ValueError(
                f"Contamination check failed against {args.eval_cases}: {contamination}"
            )

    return {
        "stage": "stage3_opd_235b",
        "init_model_path": str(args.init_model_path),
        "teacher_model": args.teacher_model,
        "data": str(args.data),
        "out_dir": str(args.out_dir),
        "dataset_stats": stats,
        "contamination_check": contamination,
        "lora_r": int(args.lora_r),
        "lora_alpha": int(args.lora_alpha),
        "lora_dropout": float(args.lora_dropout),
        "lr": float(args.lr),
        "weight_decay": float(args.weight_decay),
        "warmup_ratio": float(args.warmup_ratio),
        "max_grad_norm": float(args.max_grad_norm),
        "epochs": float(args.epochs),
        "max_steps": int(args.max_steps),
        "grad_accum": int(args.grad_accum),
        "max_seq_len": int(args.max_seq_len),
        "kl_clip": float(args.kl_clip) if args.kl_clip is not None else None,
        "alpha_ce": float(args.alpha_ce),
        "reward_gate": float(args.reward_gate),
        "alpha_pg": float(args.alpha_pg),
        "include_tail_bucket": not bool(args.no_tail_bucket),
        "save_every_steps": int(getattr(args, "save_every_steps", 25)),
        "bf16": bool(args.bf16),
        "merge": bool(args.merge),
        "seed": int(args.seed),
        "gpu_hourly_usd": float(args.gpu_hourly_usd),
        "estimated_total_steps": est_total_steps,
    }


def _run_opd_training(
    cfg: dict[str, Any],
    *,
    on_checkpoint_save: Any = None,
) -> dict[str, Any]:
    """Execute Stage C On-Policy Reverse-KL LoRA distillation on GPU."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

    t0 = time.perf_counter()
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch_dtype = torch.bfloat16 if (cfg["bf16"] and torch.cuda.is_available()) else torch.float32

    init_model = cfg["init_model_path"]
    print(f"[OPD] Loading student checkpoint from {init_model} ({torch_dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(init_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        init_model,
        torch_dtype=torch_dtype,
        attn_implementation="sdpa" if torch.cuda.is_available() else "eager",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    peft_cfg = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]),
        target_modules=list(LORA_TARGET_MODULES),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_cfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.to(device)
    model.train()

    trainable_params, total_params = _count_params(model)
    print(
        f"[OPD] Trainable params: {trainable_params:,} / {total_params:,} "
        f"({100.0 * trainable_params / max(1, total_params):.2f}%)",
        flush=True,
    )

    records = load_opd_records(Path(cfg["data"]))
    max_seq_len = int(cfg["max_seq_len"])
    usable_records: list[dict[str, Any]] = []
    truncated_count = 0
    for rec in records:
        p_ids = rec["student_prompt_token_ids"]
        c_ids = rec["completion_token_ids"]
        avail = max_seq_len - len(p_ids)
        if avail < 4:
            continue
        if len(c_ids) > avail:
            truncated_count += 1
            rec = {
                **rec,
                "completion_token_ids": c_ids[:avail],
                "teacher_chosen_logprobs": rec["teacher_chosen_logprobs"][:avail],
                "teacher_topk_ids": rec["teacher_topk_ids"][:avail],
                "teacher_topk_logprobs": rec["teacher_topk_logprobs"][:avail],
            }
        usable_records.append(rec)

    if not usable_records:
        raise ValueError("No usable OPD records fit within max_seq_len.")

    grad_accum = int(cfg["grad_accum"])
    epochs = float(cfg["epochs"])
    num_full_epochs = max(1, int(math.ceil(epochs)))
    total_examples_budget = int(round(len(usable_records) * epochs))
    total_opt_steps = max(1, (total_examples_budget + grad_accum - 1) // grad_accum)
    if int(cfg["max_steps"]) > 0:
        total_opt_steps = min(total_opt_steps, int(cfg["max_steps"]))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
        betas=(0.9, 0.95),
    )
    warmup_steps = max(1, int(round(total_opt_steps * float(cfg["warmup_ratio"]))))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_opt_steps,
    )

    print(
        f"[OPD] Starting training: usable={len(usable_records)} (truncated={truncated_count}), "
        f"epochs={epochs}, grad_accum={grad_accum}, total_opt_steps={total_opt_steps}, "
        f"lr={cfg['lr']}, kl_clip={cfg['kl_clip']}, alpha_ce={cfg['alpha_ce']} (gate={cfg['reward_gate']})",
        flush=True,
    )

    global_step = 0
    examples_seen = 0
    skipped_nonfinite = 0
    ce_active_count = 0
    save_every_steps = int(cfg.get("save_every_steps", 25))
    trainable_param_list = [p for p in model.parameters() if p.requires_grad]

    step_history: list[dict[str, Any]] = []
    accum_loss = 0.0
    accum_rkl = 0.0
    accum_raw_rkl = 0.0
    accum_adv = 0.0
    accum_adv_std = 0.0
    accum_ce = 0.0
    accum_count = 0

    all_losses: list[float] = []
    all_rkls: list[float] = []
    all_advs: list[float] = []
    all_adv_stds: list[float] = []
    all_ces: list[float] = []

    def _flush_optimizer_step() -> None:
        nonlocal global_step, accum_loss, accum_rkl, accum_raw_rkl
        nonlocal accum_adv, accum_adv_std, accum_ce, accum_count
        if accum_count <= 0:
            return
        # Divide accumulated gradients by exact valid microbatch count (exact for
        # remainder microbatches AND after any skipped non-finite microbatches).
        if accum_count > 1:
            inv_denom = 1.0 / float(accum_count)
            for p in trainable_param_list:
                if p.grad is not None:
                    p.grad.mul_(inv_denom)

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                trainable_param_list,
                float(cfg["max_grad_norm"]),
            ).item()
        )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

        step_loss = accum_loss / accum_count
        step_rkl = accum_rkl / accum_count
        step_raw_rkl = accum_raw_rkl / accum_count
        step_adv = accum_adv / accum_count
        step_adv_std = accum_adv_std / accum_count
        step_ce = accum_ce / accum_count
        cur_lr = float(scheduler.get_last_lr()[0])

        all_losses.append(step_loss)
        all_rkls.append(step_rkl)
        all_advs.append(step_adv)
        all_adv_stds.append(step_adv_std)
        all_ces.append(step_ce)

        entry = {
            "step": global_step,
            "epoch": round(examples_seen / max(1, len(usable_records)), 3),
            "loss": round(step_loss, 5),
            "reverse_kl": round(step_rkl, 5),
            "raw_reverse_kl": round(step_raw_rkl, 5),
            "opd_advantage_mean": round(step_adv, 5),
            "opd_advantage_std": round(step_adv_std, 5),
            "ce_loss": round(step_ce, 5),
            "grad_norm": round(grad_norm, 4),
            "lr": round(cur_lr, 8),
        }
        step_history.append(entry)
        if global_step == 1 or global_step % 5 == 0 or global_step == total_opt_steps:
            elapsed = time.perf_counter() - t0
            print(
                f"[OPD] step={global_step}/{total_opt_steps} "
                f"epoch={entry['epoch']:.2f} loss={entry['loss']:.4f} "
                f"rkl={entry['reverse_kl']:.4f} raw_rkl={entry['raw_reverse_kl']:.4f} "
                f"opd_adv={entry['opd_advantage_mean']:+.4f}±{entry['opd_advantage_std']:.4f} "
                f"gnorm={entry['grad_norm']:.2f} lr={entry['lr']:.2e} ({elapsed:.1f}s)",
                flush=True,
            )

        if save_every_steps > 0 and global_step % save_every_steps == 0 and global_step < total_opt_steps:
            ckpt_dir = out_dir / "adapter"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            if on_checkpoint_save is not None:
                on_checkpoint_save(global_step, ckpt_dir)

        accum_loss = 0.0
        accum_rkl = 0.0
        accum_raw_rkl = 0.0
        accum_adv = 0.0
        accum_adv_std = 0.0
        accum_ce = 0.0
        accum_count = 0

    optimizer.zero_grad(set_to_none=True)
    rng = random.Random(seed)
    kl_clip_val = float(cfg["kl_clip"]) if cfg.get("kl_clip") is not None else None

    for _epoch_idx in range(num_full_epochs):
        order = list(range(len(usable_records)))
        rng.shuffle(order)
        for rec_idx in order:
            if global_step >= total_opt_steps:
                break
            if examples_seen >= total_examples_budget and int(cfg["max_steps"]) <= 0:
                break

            rec = usable_records[rec_idx]
            p_ids: list[int] = rec["student_prompt_token_ids"]
            c_ids: list[int] = rec["completion_token_ids"]
            p_len = len(p_ids)
            c_len = len(c_ids)

            full_ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=device)
            comp_ids_t = torch.tensor(c_ids, dtype=torch.long, device=device)
            t_chosen_t = torch.tensor(rec["teacher_chosen_logprobs"], dtype=torch.float32, device=device)
            t_topk_ids_t = torch.tensor(rec["teacher_topk_ids"], dtype=torch.long, device=device)
            t_topk_lps_t = torch.tensor(rec["teacher_topk_logprobs"], dtype=torch.float32, device=device)

            outputs = model(input_ids=full_ids)
            # Logit at position (p_len - 1 + j) predicts full_ids[p_len + j] == c_ids[j].
            comp_logits = outputs.logits[0, p_len - 1 : p_len - 1 + c_len, :]

            metrics = compute_opd_sequence_loss(
                comp_logits,
                comp_ids_t,
                t_chosen_t,
                t_topk_ids_t,
                t_topk_lps_t,
                student_reward=rec.get("student_reward"),
                kl_clip=kl_clip_val,
                alpha_ce=float(cfg["alpha_ce"]),
                reward_gate=float(cfg["reward_gate"]),
                alpha_pg=float(cfg["alpha_pg"]),
                include_tail_bucket=bool(cfg["include_tail_bucket"]),
            )

            examples_seen += 1
            loss_val = float(metrics["loss"].detach().item())
            if not math.isfinite(loss_val):
                skipped_nonfinite += 1
                print(
                    f"[OPD] WARNING: non-finite loss ({loss_val}) on case {rec['case_id']}, skipping.",
                    flush=True,
                )
            else:
                metrics["loss"].backward()
                accum_count += 1
                accum_loss += loss_val
                accum_rkl += metrics["reverse_kl"]
                accum_raw_rkl += metrics["raw_reverse_kl"]
                accum_adv += metrics["opd_advantage_mean"]
                accum_adv_std += metrics["opd_advantage_std"]
                accum_ce += metrics["ce_loss"]
                if metrics["ce_active"]:
                    ce_active_count += 1

            is_budget_done = examples_seen >= total_examples_budget and int(cfg["max_steps"]) <= 0
            if accum_count >= grad_accum or (is_budget_done and accum_count > 0):
                _flush_optimizer_step()

        if global_step >= total_opt_steps:
            break

    # Flush any final partial remainder microbatch cleanly.
    if accum_count > 0 and global_step < total_opt_steps:
        _flush_optimizer_step()

    # Save LoRA adapter and optionally merge into standalone HF weights.
    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    merged_dir: str | None = None
    if cfg["merge"]:
        print(f"[OPD] Merging LoRA adapter into {out_dir / 'merged'}...", flush=True)
        merged_model = model.merge_and_unload()
        merged_model.config.use_cache = True
        merged_path = out_dir / "merged"
        merged_path.mkdir(parents=True, exist_ok=True)
        merged_model.save_pretrained(str(merged_path))
        tokenizer.save_pretrained(str(merged_path))
        merged_dir = str(merged_path)

    runtime_s = round(time.perf_counter() - t0, 2)
    meta = {
        **cfg,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
        "num_usable_records": len(usable_records),
        "num_truncated_records": truncated_count,
        "skipped_nonfinite": skipped_nonfinite,
        "examples_seen": examples_seen,
        "global_step": global_step,
        "train_loss": round(sum(all_losses) / max(1, len(all_losses)), 6),
        "loss_first": round(all_losses[0], 6) if all_losses else None,
        "loss_last": round(all_losses[-1], 6) if all_losses else None,
        "reverse_kl_first": round(all_rkls[0], 6) if all_rkls else None,
        "reverse_kl_last": round(all_rkls[-1], 6) if all_rkls else None,
        "reverse_kl_mean": round(sum(all_rkls) / max(1, len(all_rkls)), 6) if all_rkls else None,
        "opd_advantage_first": round(all_advs[0], 6) if all_advs else None,
        "opd_advantage_last": round(all_advs[-1], 6) if all_advs else None,
        "opd_advantage_mean": round(sum(all_advs) / max(1, len(all_advs)), 6) if all_advs else None,
        "opd_advantage_std": (
            round(sum(all_adv_stds) / max(1, len(all_adv_stds)), 6) if all_adv_stds else None
        ),
        "ce_loss_mean": round(sum(all_ces) / max(1, len(all_ces)), 6) if all_ces else None,
        "ce_gated_fraction": round(ce_active_count / max(1, examples_seen), 4),
        "step_history": step_history,
        "runtime_seconds": runtime_s,
        "estimated_gpu_cost_usd": _estimate_gpu_cost(runtime_s, float(cfg["gpu_hourly_usd"])),
        "adapter_dir": str(adapter_dir),
        "merged_dir": merged_dir,
        "dry_run": False,
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.train.logit_opd",
        description="Stage C White-Box Top-K Logit On-Policy Reverse-KL Distillation LoRA trainer.",
    )
    parser.add_argument(
        "--init-model-path",
        type=str,
        required=True,
        help="Student checkpoint path or HF model ID (e.g. /vol/kyc/outputs/stage2_dapt_lora/merged).",
    )
    parser.add_argument(
        "--teacher-model",
        type=str,
        default=DEFAULT_TEACHER_MODEL,
        help="Teacher HF model ID recorded in train_meta.json.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Cached teacher top-K logprob dataset (.jsonl.gz, .jsonl, or .pt).",
    )
    parser.add_argument(
        "--eval-cases",
        type=Path,
        default=None,
        help="Optional eval_cases.jsonl to enforce zero-leak contamination check before training.",
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--lora-r", type=int, default=32, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=64, help="LoRA alpha.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Peak AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument("--warmup-ratio", type=float, default=0.05, help="Linear warmup fraction.")
    parser.add_argument("--max-grad-norm", type=float, default=1.0, help="Gradient clipping norm.")
    parser.add_argument("--epochs", type=float, default=2.0, help="Number of epochs over cached rollouts.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Optional optimizer step cap (-1 runs full --epochs).",
    )
    parser.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps.")
    parser.add_argument("--max-seq-len", type=int, default=4096, help="Max student sequence length.")
    parser.add_argument(
        "--kl-clip",
        type=float,
        default=None,
        help="Optional per-token reverse-KL upper clamp (default: None — no clamping, rely on max-grad-norm).",
    )
    parser.add_argument(
        "--save-every-steps",
        type=int,
        default=25,
        help="Periodic mid-run adapter checkpoint save interval in optimizer steps (0 disables).",
    )
    parser.add_argument(
        "--alpha-ce",
        type=float,
        default=0.05,
        help="Verifier-gated NLL anchor weight on high-reward rollouts (0 disables).",
    )
    parser.add_argument(
        "--reward-gate",
        type=float,
        default=0.75,
        help="Minimum student rollout reward to enable CE anchor.",
    )
    parser.add_argument(
        "--alpha-pg",
        type=float,
        default=0.0,
        help="Optional Thinking Machines OPD policy-gradient weight (0 uses pure analytical reverse-KL).",
    )
    parser.add_argument(
        "--no-tail-bucket",
        action="store_true",
        help="Disable (K+1)-th residual tail bucket (restrict KL strictly to top-K renormalization).",
    )
    parser.add_argument("--bf16", action="store_true", help="Train in bfloat16.")
    parser.add_argument("--merge", action="store_true", help="Merge LoRA adapter into out_dir/merged.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--gpu-hourly-usd",
        type=float,
        default=2.50,
        help="GPU hourly rate for cost estimate in train_meta.json.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate dataset/args and print resolved config JSON without running GPU training.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = build_opd_config(args)
    if args.dry_run:
        print(json.dumps({**cfg, "dry_run": True}, indent=2))
        return 0
    meta = _run_opd_training(cfg)
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
