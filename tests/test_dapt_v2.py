"""Unit tests for Stage 2 DAPT v2 corpus, contamination audit, checkpoint callback, and completion-only masking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from kyc.domain import dapt_v2
from kyc.eval.contamination import audit_contamination
from kyc.train import dapt_lora, grpo_rlvr, sft_dpo

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_CASES_PATH = REPO_ROOT / "data" / "eval" / "eval_cases.jsonl"


def test_dapt_v2_uniqueness_priors_and_targeted_drills() -> None:
    records = dapt_v2.build_dapt_v2_dataset(seed=dapt_v2.DEFAULT_SEED)
    summary = dapt_v2.summarize_dapt_v2(records)

    # Size & 100% unique user prompts
    assert 1200 <= summary["total_records"] <= 1500
    assert summary["unique_user_prompts"] == summary["total_records"]
    assert summary["unique_user_prompt_rate"] == 1.0
    for rec in records:
        assert "Walk through this KYC/AML worked example" not in rec["user_prompt"]

    # Balanced decision priors
    dec_ratios = summary["decision_ratios"]
    assert dec_ratios["approve"] >= 0.25
    assert dec_ratios["reject"] >= 0.15
    assert 0.30 <= dec_ratios["escalate"] <= 0.50

    # Balanced risk-tier priors (fixes DAPT v1's 0% medium bug)
    risk_ratios = summary["risk_tier_ratios"]
    assert risk_ratios["low"] >= 0.25
    assert risk_ratios["medium"] >= 0.20
    assert risk_ratios["high"] >= 0.25

    # Explicit targeted drills
    cats = summary["counts_by_category"]
    assert cats["expired_documents"] >= 60
    assert cats["poa_contradictions"] >= 60
    assert cats["address_equiv_approve"] >= 50
    assert cats["false_positive_approve_low"] + cats["false_positive_approve_medium"] >= 60

    # Verify false-positive clearance drills explicitly teach identity.verified=True
    fp_recs = [r for r in records if r["drill_category"].startswith("false_positive_approve")]
    assert fp_recs
    for rec in fp_recs:
        assert "identity.verified=True" in rec["assistant_response"]
        assert "false_positive" in rec["assistant_response"]

    # Verify expired_documents drills explicitly compare expiry_date < onboarding_date
    exp_recs = [r for r in records if r["drill_category"] == "expired_documents"]
    assert exp_recs
    for rec in exp_recs:
        assert "request_unexpired_id" in rec["assistant_response"]
        assert "expiry='mismatch'" in rec["assistant_response"]
        assert rec["risk_tier"] == "medium"
        assert rec["decision"] == "escalate"


def test_dapt_v2_generic_json_replay_purity_and_validity() -> None:
    records = dapt_v2.build_dapt_v2_dataset(seed=dapt_v2.DEFAULT_SEED)
    replay = [r for r in records if r["is_replay"]]
    ratio = len(replay) / len(records)
    assert 0.18 <= ratio <= 0.22

    for rec in replay:
        raw = rec["assistant_response"]
        assert not raw.startswith("```"), "Replay JSON must not be wrapped in markdown fences"
        parsed = json.loads(raw)
        assert isinstance(parsed, dict) and len(parsed) >= 5

        combined = (rec["user_prompt"] + "\n" + raw).lower()
        for forbidden in dapt_v2.FORBIDDEN_REPLAY_TERMS:
            assert forbidden not in combined, (
                f"Forbidden KYC term {forbidden!r} leaked into replay record {rec['doc_id']}"
            )


def test_dapt_v2_zero_eval_contamination(tmp_path: Path) -> None:
    corpus_out = tmp_path / "corpus_v2.jsonl"
    sft_out = tmp_path / "dapt_v2_sft.jsonl"
    summary = dapt_v2.write_dapt_v2_artifacts(
        corpus_out=corpus_out,
        sft_out=sft_out,
        eval_path=EVAL_CASES_PATH,
        seed=dapt_v2.DEFAULT_SEED,
        max_jaccard=0.05,
    )
    assert corpus_out.is_file() and sft_out.is_file()
    audit = audit_contamination(sft_out, EVAL_CASES_PATH, jaccard_threshold=0.35)
    assert audit["passed"] is True
    assert all(v == 0 for v in audit["overlap_counts"].values())
    assert audit["max_5gram_jaccard"] < 0.05
    assert summary["deep_substring_check"]["passed"] is True

    # Confirm dapt_lora recognizes the generated SFT file cleanly
    count, fmt = dapt_lora.inspect_jsonl_dataset(sft_out)
    assert count == summary["total_records"]
    assert fmt == "sft"


def test_completion_only_label_masking_and_prompt_completion_format(tmp_path: Path) -> None:
    # 0% of loss on prompt tokens, 100% on completion tokens
    masked = dapt_lora.mask_prompt_labels([10, 20, 30, 40], [50, 60, 70], max_seq_len=16)
    assert masked["input_ids"] == [10, 20, 30, 40, 50, 60, 70]
    assert masked["attention_mask"] == [1] * 7
    assert masked["labels"] == [-100, -100, -100, -100, 50, 60, 70]
    assert sum(1 for x in masked["labels"][:4] if x != -100) == 0
    assert masked["labels"][4:] == [50, 60, 70]

    # Truncation preserves completion tokens and never produces all -100 labels
    trunc = dapt_lora.mask_prompt_labels([1, 2, 3, 4, 5, 6], [90, 91, 92], max_seq_len=5)
    assert trunc["input_ids"] == [5, 6, 90, 91, 92]
    assert trunc["labels"] == [-100, -100, 90, 91, 92]
    assert any(lbl != -100 for lbl in trunc["labels"])

    # inspect_jsonl_dataset accepts prompt/completion format
    pc_file = tmp_path / "pc.jsonl"
    pc_file.write_text(json.dumps({"prompt": "Hello", "completion": "World"}) + "\n", encoding="utf-8")
    n, fmt = dapt_lora.inspect_jsonl_dataset(pc_file)
    assert (n, fmt) == (1, "sft")


def test_modal_checkpoint_callback_and_cli_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Path guard: only /vol/kyc triggers Modal commit
    assert dapt_lora.should_commit_modal_volume("/vol/kyc/outputs/stage2_dapt_v2_lora") is True
    assert dapt_lora.should_commit_modal_volume("/vol/kyc") is True
    assert dapt_lora.should_commit_modal_volume("/tmp/local_run") is False
    assert dapt_lora.should_commit_modal_volume(tmp_path / "out") is False
    assert dapt_lora.should_commit_modal_volume("/vol/kyc_other/out") is False

    # Fake modal module verifies commit() is called ONLY for /vol/kyc paths
    commits: list[str] = []

    class _FakeVol:
        def __init__(self, name: str) -> None:
            self.name = name

        def commit(self) -> None:
            commits.append(self.name)

    class _FakeModal:
        class Volume:
            @staticmethod
            def from_name(name: str) -> _FakeVol:
                return _FakeVol(name)

    assert dapt_lora.commit_modal_volume_if_needed(tmp_path / "local", modal_module=_FakeModal) is False
    assert commits == []

    assert dapt_lora.commit_modal_volume_if_needed("/vol/kyc/outputs/run1", modal_module=_FakeModal) is True
    assert commits == ["kyc-take-home-vol"]

    # CLI defaults and overrides across all three training scripts
    sft_file = tmp_path / "sft.jsonl"
    sft_file.write_text(
        json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}) + "\n",
        encoding="utf-8",
    )
    grpo_file = tmp_path / "grpo.jsonl"
    grpo_file.write_text(
        json.dumps({"prompt": [{"role": "user", "content": "q"}], "case_id": "C1"}) + "\n",
        encoding="utf-8",
    )

    # dapt_lora defaults: save_steps=50, save_total_limit=2, completion_only=True
    assert dapt_lora.main([
        "--base-model", "Qwen/Qwen3-4B",
        "--data", str(sft_file),
        "--out-dir", str(tmp_path / "dapt_out"),
        "--dry-run",
    ]) == 0
    dapt_cfg = json.loads(capsys.readouterr().out)
    assert dapt_cfg["save_steps"] == 50
    assert dapt_cfg["save_total_limit"] == 2
    assert dapt_cfg["completion_only"] is True

    # dapt_lora disable checkpoints + disable completion_only
    assert dapt_lora.main([
        "--base-model", "Qwen/Qwen3-4B",
        "--data", str(sft_file),
        "--out-dir", str(tmp_path / "dapt_out2"),
        "--save-steps", "0",
        "--no-completion-only",
        "--dry-run",
    ]) == 0
    dapt_cfg2 = json.loads(capsys.readouterr().out)
    assert dapt_cfg2["save_steps"] == 0
    assert dapt_cfg2["completion_only"] is False

    # sft_dpo defaults: save_steps=50, save_total_limit=2, completion_only=True
    assert sft_dpo.main([
        "--task", "sft",
        "--base-model", "Qwen/Qwen3-4B",
        "--data", str(sft_file),
        "--out-dir", str(tmp_path / "sft_out"),
        "--dry-run",
    ]) == 0
    sft_cfg: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert sft_cfg["save_steps"] == 50
    assert sft_cfg["save_total_limit"] == 2
    assert sft_cfg["completion_only"] is True

    # grpo_rlvr defaults: save_steps=25, save_total_limit=2
    assert grpo_rlvr.main([
        "--base-model", "Qwen/Qwen3-4B",
        "--data", str(grpo_file),
        "--out-dir", str(tmp_path / "grpo_out"),
        "--dry-run",
    ]) == 0
    grpo_cfg = json.loads(capsys.readouterr().out)
    assert grpo_cfg["save_steps"] == 25
    assert grpo_cfg["save_total_limit"] == 2
