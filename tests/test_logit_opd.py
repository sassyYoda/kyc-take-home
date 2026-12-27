"""CPU-only synthetic unit tests for White-Box Top-K Logit OPD pipeline."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from kyc.train.data_prep import load_eval_case_map
from kyc.train.logit_opd import (
    check_opd_contamination,
    compute_opd_sequence_loss,
    compute_topk_reverse_kl,
    extract_completion_teacher_logprobs,
    inspect_opd_dataset,
    load_opd_records,
    main as logit_opd_main,
    save_opd_records,
    select_stratified_cases,
    validate_opd_record,
)
from kyc.train.modal_opd import (
    OPDPipelineConfig,
    build_opd_plan,
    main as modal_opd_main,
)


@dataclass
class _MockLogprob:
    logprob: float
    rank: int = 1


def _make_synthetic_record(
    case_id: str = "SYN-OPD-001",
    prompt_len: int = 12,
    comp_len: int = 6,
    topk: int = 4,
    vocab_size: int = 64,
    reward: float = 0.85,
) -> dict[str, Any]:
    torch.manual_seed(7)
    logits = torch.randn(comp_len, vocab_size)
    log_probs = F.log_softmax(logits, dim=-1)
    top_vals, top_idx = torch.topk(log_probs, k=topk, dim=-1)
    comp_ids = top_idx[:, 0].tolist()
    chosen_lps = [round(float(log_probs[t, comp_ids[t]].item()), 5) for t in range(comp_len)]
    return {
        "case_id": case_id,
        "stratum": "clean_approve",
        "is_adversarial": False,
        "student_prompt_token_ids": list(range(1, prompt_len + 1)),
        "completion_token_ids": comp_ids,
        "completion_text": '{"decision": "approve"}',
        "student_reward": reward,
        "student_schema_valid": True,
        "teacher_chosen_logprobs": chosen_lps,
        "teacher_topk_ids": top_idx.tolist(),
        "teacher_topk_logprobs": [[round(float(v), 5) for v in row] for row in top_vals.tolist()],
    }


# ---------------------------------------------------------------------------
# 1. Reverse-KL Mathematical Properties & Gradient Stability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("include_tail_bucket", [True, False])
def test_reverse_kl_zero_when_distributions_identical(include_tail_bucket: bool) -> None:
    torch.manual_seed(42)
    T, V, K = 8, 128, 16
    logits = torch.randn(T, V, dtype=torch.float32) * 1.5
    log_probs = F.log_softmax(logits, dim=-1)
    topk_lps, topk_ids = torch.topk(log_probs, k=K, dim=-1)

    clipped_kl, raw_kl = compute_topk_reverse_kl(
        logits,
        topk_ids,
        topk_lps,
        include_tail_bucket=include_tail_bucket,
        kl_clip=10.0,
    )
    assert clipped_kl.shape == (T,)
    assert raw_kl.shape == (T,)
    assert torch.allclose(raw_kl, torch.zeros_like(raw_kl), atol=1e-5)
    assert torch.allclose(clipped_kl, torch.zeros_like(clipped_kl), atol=1e-5)


@pytest.mark.parametrize("include_tail_bucket", [True, False])
def test_reverse_kl_strictly_positive_and_finite_grads(include_tail_bucket: bool) -> None:
    torch.manual_seed(123)
    T, V, K = 10, 200, 12
    student_logits = (torch.randn(T, V) * 1.2).requires_grad_(True)
    teacher_logits = torch.randn(T, V) * 1.5
    teacher_lps = F.log_softmax(teacher_logits, dim=-1)
    topk_lps, topk_ids = torch.topk(teacher_lps, k=K, dim=-1)

    clipped_kl, raw_kl = compute_topk_reverse_kl(
        student_logits,
        topk_ids,
        topk_lps,
        include_tail_bucket=include_tail_bucket,
        kl_clip=10.0,
    )
    assert torch.all(raw_kl > 0.0)
    assert torch.all(clipped_kl > 0.0)
    assert torch.all(clipped_kl <= 10.0 + 1e-6)

    loss = clipped_kl.mean()
    loss.backward()
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()
    assert float(student_logits.grad.abs().sum().item()) > 0.0


def test_default_kl_clip_none_preserves_gradients_on_severe_off_support() -> None:
    """P0.4 regression: default kl_clip=None must NOT zero out gradients when raw_kl > 10."""
    V, K = 32, 4
    teacher_logits = torch.full((1, V), -20.0)
    teacher_logits[0, :K] = torch.tensor([6.0, 2.0, 1.0, 0.5])
    teacher_lps = F.log_softmax(teacher_logits, dim=-1)
    topk_lps, topk_ids = torch.topk(teacher_lps, k=K, dim=-1)

    # Severe off-support student: puts massive probability on token 25 (outside teacher top-K).
    student_logits = torch.full((1, V), -20.0)
    student_logits[0, 25] = 15.0
    student_logits.requires_grad_(True)

    clipped_kl, raw_kl = compute_topk_reverse_kl(
        student_logits, topk_ids, topk_lps, include_tail_bucket=True
    )
    assert float(raw_kl.item()) > 10.0
    assert torch.allclose(clipped_kl, raw_kl)

    clipped_kl.mean().backward()
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()
    assert float(student_logits.grad.abs().sum().item()) > 0.0
    assert float(student_logits.grad[0, 25].item()) > 0.0


def test_tail_bucket_penalizes_mass_outside_teacher_topk() -> None:
    """When student puts mass outside teacher's top-K, (K+1)-bucket KL must catch it."""
    V, K = 32, 4
    # Teacher puts almost all mass on tokens 0..3.
    teacher_logits = torch.full((1, V), -10.0)
    teacher_logits[0, :K] = torch.tensor([4.0, 3.0, 2.0, 1.0])
    teacher_lps = F.log_softmax(teacher_logits, dim=-1)
    topk_lps, topk_ids = torch.topk(teacher_lps, k=K, dim=-1)

    # Student matches relative ratios on 0..3, EXCEPT puts huge mass on token 20 (outside top-K).
    student_logits = teacher_logits.clone()
    student_logits[0, 20] = 8.0
    student_logits.requires_grad_(True)

    _, raw_kl_tail = compute_topk_reverse_kl(
        student_logits, topk_ids, topk_lps, include_tail_bucket=True
    )
    _, raw_kl_notail = compute_topk_reverse_kl(
        student_logits.detach(), topk_ids, topk_lps, include_tail_bucket=False
    )
    # Without tail bucket, conditional ratios on 0..3 are identical -> KL == 0!
    assert float(raw_kl_notail.item()) < 1e-4
    # With tail bucket, out-of-support mass on token 20 is heavily penalized!
    assert float(raw_kl_tail.item()) > 2.0

    raw_kl_tail.backward()
    assert student_logits.grad is not None
    # Gradient w.r.t. hallucinated token 20 must be positive (so gradient descent reduces it).
    assert float(student_logits.grad[0, 20].item()) > 0.0


def test_opd_sequence_loss_ce_gating_and_advantage_logging() -> None:
    torch.manual_seed(99)
    T, V, K = 6, 64, 8
    student_logits = torch.randn(T, V, requires_grad=True)
    teacher_logits = torch.randn(T, V)
    teacher_lps = F.log_softmax(teacher_logits, dim=-1)
    topk_lps, topk_ids = torch.topk(teacher_lps, k=K, dim=-1)
    comp_ids = torch.randint(0, V, (T,))
    teacher_chosen = teacher_lps[torch.arange(T), comp_ids]

    # High-reward rollout activates CE anchor.
    high = compute_opd_sequence_loss(
        student_logits,
        comp_ids,
        teacher_chosen,
        topk_ids,
        topk_lps,
        student_reward=0.90,
        alpha_ce=0.10,
        reward_gate=0.75,
    )
    assert high["ce_active"] is True
    assert math.isclose(
        float(high["loss"].item()),
        high["reverse_kl"] + 0.10 * high["ce_loss"],
        rel_tol=1e-4,
    )
    # Verify exact Thinking Machines OPD token advantage definition.
    student_chosen = F.log_softmax(student_logits.detach(), dim=-1)[torch.arange(T), comp_ids]
    expected_adv = float((teacher_chosen - student_chosen).mean().item())
    assert math.isclose(high["opd_advantage_mean"], expected_adv, rel_tol=1e-5, abs_tol=1e-5)

    # Low-reward rollout MUST NOT activate CE anchor (pure reverse-KL teacher correction).
    low = compute_opd_sequence_loss(
        student_logits,
        comp_ids,
        teacher_chosen,
        topk_ids,
        topk_lps,
        student_reward=0.20,
        alpha_ce=0.10,
        reward_gate=0.75,
    )
    assert low["ce_active"] is False
    assert math.isclose(float(low["loss"].item()), low["reverse_kl"], rel_tol=1e-5)

    low["loss"].backward()
    assert student_logits.grad is not None
    assert torch.isfinite(student_logits.grad).all()


# ---------------------------------------------------------------------------
# 2. Top-K Extraction, 1-to-1 Alignment, and Serialization Round-Trip
# ---------------------------------------------------------------------------


def test_extract_completion_teacher_logprobs_exact_alignment() -> None:
    teacher_prompt_len = 5
    comp_ids = [101, 202, 303]
    # prompt_logprobs[0] is None; positions 1..4 are prompt; positions 5..7 are completion.
    prompt_logprobs: list[dict[int, Any] | None] = [None] + [
        {i: _MockLogprob(-0.5)} for i in range(1, teacher_prompt_len)
    ]
    for j, tok_id in enumerate(comp_ids):
        # Include tok_id plus 4 other candidates (one case where tok_id is outside top-3!).
        entry = {
            10: _MockLogprob(-0.2),
            11: _MockLogprob(-1.1),
            12: _MockLogprob(-2.3),
            tok_id: _MockLogprob(-0.4 if j < 2 else -5.5),
        }
        prompt_logprobs.append(entry)

    chosen, topk_ids, topk_lps = extract_completion_teacher_logprobs(
        prompt_logprobs,
        teacher_prompt_len=teacher_prompt_len,
        completion_token_ids=comp_ids,
        topk=3,
    )
    assert chosen == [-0.4, -0.4, -5.5]
    assert len(topk_ids) == 3 and all(len(row) == 3 for row in topk_ids)
    # At pos 2, tok_id=303 had lp=-5.5 so top-3 should be [10, 11, 12], while chosen=-5.5!
    assert topk_ids[2] == [10, 11, 12]
    assert topk_lps[2] == [-0.2, -1.1, -2.3]


def test_extract_completion_teacher_logprobs_rejects_misalignment() -> None:
    prompt_logprobs: list[dict[int, Any] | None] = [
        None,
        {1: _MockLogprob(-0.1)},
        {999: _MockLogprob(-0.2)},  # Missing expected token 42!
    ]
    with pytest.raises(ValueError, match="alignment error"):
        extract_completion_teacher_logprobs(
            prompt_logprobs,
            teacher_prompt_len=2,
            completion_token_ids=[42],
            topk=1,
        )


@pytest.mark.parametrize("suffix", [".jsonl.gz", ".jsonl", ".pt"])
def test_opd_record_roundtrip_and_inspect(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"opd_cache{suffix}"
    recs = [
        _make_synthetic_record(case_id="SYN-1", comp_len=5, topk=4, reward=0.9),
        _make_synthetic_record(case_id="SYN-2", comp_len=7, topk=4, reward=0.3),
    ]
    save_opd_records(path, recs)
    loaded = load_opd_records(path)
    assert len(loaded) == 2
    assert validate_opd_record(loaded[0]) == (5, 4)
    assert validate_opd_record(loaded[1]) == (7, 4)

    stats = inspect_opd_dataset(path)
    assert stats["num_records"] == 2
    assert stats["topk"] == 4
    assert stats["student_rollout_reward_mean"] == pytest.approx(0.6, abs=1e-4)
    assert stats["student_rollout_schema_valid_rate"] == 1.0


# ---------------------------------------------------------------------------
# 3. Stratified Selection & Eval Contamination Firewall
# ---------------------------------------------------------------------------


def test_stratified_selection_and_zero_leak_against_eval() -> None:
    train_path = Path("data/train/train_cases.jsonl")
    eval_path = Path("data/eval/eval_cases.jsonl")
    if not (train_path.is_file() and eval_path.is_file()):
        pytest.skip("Local train/eval JSONL not present.")

    train_map = load_eval_case_map(train_path)
    selected = select_stratified_cases(list(train_map.values()), num_cases=1000, seed=42)
    assert len(selected) == 1000
    # Deterministic reproducibility.
    selected_again = select_stratified_cases(list(train_map.values()), num_cases=1000, seed=42)
    assert [c.case_id for c in selected] == [c.case_id for c in selected_again]

    # All 12 strata represented proportionally.
    strata_selected = {c.stratum for c in selected}
    strata_all = {c.stratum for c in train_map.values()}
    assert strata_selected == strata_all

    # Zero-leak contamination check against data/eval/eval_cases.jsonl.
    audit = check_opd_contamination(
        [c.case_id for c in selected],
        eval_path,
        train_cases_by_id=train_map,
    )
    assert audit["passed"] is True
    assert audit["overlapping_case_ids"] == []
    assert audit["overlapping_applicant_names"] == []
    assert audit["overlapping_document_numbers"] == []

    # Inject a synthetic eval case_id leak and verify the firewall catches it!
    eval_map = load_eval_case_map(eval_path)
    leaked_id = next(iter(eval_map.keys()))
    bad_audit = check_opd_contamination([selected[0].case_id, leaked_id], eval_path)
    assert bad_audit["passed"] is False
    assert bad_audit["overlapping_case_ids"] == [leaked_id]


# ---------------------------------------------------------------------------
# 4. CLI Dry-Run & Modal Plan Generation
# ---------------------------------------------------------------------------


def test_logit_opd_cli_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data_path = tmp_path / "opd_235b_teacher_logprobs.jsonl.gz"
    save_opd_records(data_path, [_make_synthetic_record(case_id=f"SYN-{i}") for i in range(4)])

    rc = logit_opd_main(
        [
            "--init-model-path",
            "/vol/kyc/outputs/stage2_dapt_lora/merged",
            "--data",
            str(data_path),
            "--out-dir",
            str(tmp_path / "out"),
            "--bf16",
            "--merge",
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["stage"] == "stage3_opd_235b"
    assert payload["dataset_stats"]["num_records"] == 4
    assert payload["include_tail_bucket"] is True


def test_modal_opd_plan_and_cli_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
    cfg = OPDPipelineConfig(num_cases=1000, topk=20, gpu_stage_b="H100:4")
    plan = build_opd_plan(cfg, stages=("a", "b", "c"))
    assert plan["volume_name"] == "kyc-take-home-vol"
    assert plan["stages"] == ["a", "b", "c"]
    assert len(plan["stage_plans"]) == 3
    assert plan["stage_plans"][1]["tensor_parallel_size"] == 4
    assert plan["stage_plans"][2]["merged_dir"] == "/vol/kyc/outputs/stage3_opd_235b_r1/merged"
    assert plan["stage_plans"][2]["kl_clip"] is None
    assert plan["estimated_total_gpu_cost_usd"] > 0.0

    rc = modal_opd_main(["--stages", "a,b,c", "--num-cases", "1000", "--topk", "20", "--dry-run"])
    assert rc == 0
    cli_plan = json.loads(capsys.readouterr().out)
    assert cli_plan["config"]["teacher_model"] == "Qwen/Qwen3-235B-A22B-Instruct-2507-FP8"
    assert cli_plan["config"]["student_model_path"] == "/vol/kyc/outputs/stage2_dapt_v2_lora/merged"
    assert cli_plan["config"]["out_dir"] == "/vol/kyc/outputs/stage3_opd_235b_r1"
    assert cli_plan["config"]["kl_clip"] is None
