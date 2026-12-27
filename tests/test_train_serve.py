"""Unit tests for training data prep, Stages 2-4 dry-run configs, Modal vLLM helper, and Stage 1 orchestrator."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from kyc.schema import Decision, EvalCase, ModelPredictionRecord, RiskTierLevel
from kyc.serve import modal_vllm
from kyc.train import dapt_lora, data_prep, grpo_rlvr, sft_dpo
from kyc.bench import run_stage1

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_CASES_PATH = REPO_ROOT / "data" / "eval" / "eval_cases.jsonl"
DOMAIN_CORPUS_PATH = REPO_ROOT / "data" / "domain" / "kyc_domain_corpus.jsonl"


def _load_sample_cases(n: int = 3) -> list[EvalCase]:
    cases: list[EvalCase] = []
    with EVAL_CASES_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                cases.append(EvalCase.model_validate_json(line))
            if len(cases) >= n:
                break
    return cases


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _make_pred(
    case: EvalCase,
    *,
    model_id: str,
    decision: str | None = None,
    risk_tier: str | None = None,
    schema_valid: bool = True,
    raw_override: str | None = None,
    trace: str | None = None,
    latency_ms: float = 100.0,
) -> ModelPredictionRecord:
    if not schema_valid:
        raw = raw_override or "not valid json"
        return ModelPredictionRecord(
            case_id=case.case_id,
            model_id=model_id,
            raw_response=raw,
            parsed_output=None,
            schema_valid=False,
            latency_ms=latency_ms,
            error="invalid json",
        )
    payload = case.ground_truth.model_dump(mode="json")
    if decision is not None:
        payload["decision"] = decision
    if risk_tier is not None:
        payload["risk_tier"]["tier"] = risk_tier
    raw = json.dumps(payload)
    return ModelPredictionRecord(
        case_id=case.case_id,
        model_id=model_id,
        raw_response=raw,
        reasoning_trace=trace,
        parsed_output=payload,
        schema_valid=True,
        latency_ms=latency_ms,
        output_tokens=len(raw) // 4,
    )


# ---------------------------------------------------------------------------
# data_prep tests
# ---------------------------------------------------------------------------


def test_dapt_formatting_pt_and_sft(tmp_path: Path) -> None:
    pt_recs = data_prep.prepare_dapt_records(DOMAIN_CORPUS_PATH, format_mode="pt")
    sft_recs = data_prep.prepare_dapt_records(DOMAIN_CORPUS_PATH, format_mode="sft")

    assert len(pt_recs) > 0
    assert len(pt_recs) == len(sft_recs)
    assert "text" in pt_recs[0] and pt_recs[0]["topic"]
    assert "messages" in sft_recs[0]
    roles = [m["role"] for m in sft_recs[0]["messages"]]
    assert roles == ["system", "user", "assistant"]

    # Check QA splitting explicitly on a synthetic record.
    qa_file = _write_jsonl(
        tmp_path / "qa.jsonl",
        [
            {
                "doc_id": "qa-001",
                "topic": "fatf_rec_10_12",
                "kind": "qa",
                "source_citation": "Synthetic Ref",
                "text": "Q: What is required for a Foreign PEP?\nA: Mandatory EDD controls apply.",
            }
        ],
    )
    qa_out = data_prep.prepare_dapt_records(qa_file, format_mode="sft")
    assert qa_out[0]["messages"][1]["content"].startswith("What is required for a Foreign PEP?")
    assert qa_out[0]["messages"][2]["content"] == "Mandatory EDD controls apply."


def test_sft_distill_rejection_sampling_and_arbitration(tmp_path: Path) -> None:
    cases = _load_sample_cases(3)
    eval_file = _write_jsonl(tmp_path / "cases.jsonl", [c.model_dump(mode="json") for c in cases])

    c0, c1, c2 = cases
    wrong_dec = Decision.REJECT.value if c0.ground_truth.decision != Decision.REJECT else Decision.APPROVE.value
    wrong_tier = RiskTierLevel.HIGH.value if c0.ground_truth.risk_tier.tier != RiskTierLevel.HIGH else RiskTierLevel.LOW.value

    teacher_a = [
        _make_pred(c0, model_id="teacher-a", decision=wrong_dec, risk_tier=wrong_tier),  # lower score
        _make_pred(c1, model_id="teacher-a", schema_valid=False),  # dropped
        _make_pred(c2, model_id="teacher-a", trace="1. Hygiene ok.\n2. MRZ valid."),  # perfect
    ]
    teacher_b = [
        _make_pred(c0, model_id="teacher-b"),  # perfect -> should win arbitration!
        _make_pred(c1, model_id="teacher-b"),  # valid -> should win!
        _make_pred(c2, model_id="teacher-b", decision=wrong_dec),  # lower score
    ]

    p_a = _write_jsonl(tmp_path / "ta.jsonl", [r.model_dump(mode="json") for r in teacher_a])
    p_b = _write_jsonl(tmp_path / "tb.jsonl", [r.model_dump(mode="json") for r in teacher_b])

    recs, stats = data_prep.prepare_sft_distill_records(
        [p_a, p_b],
        eval_cases_path=eval_file,
        prompt_mode="checklist_reasoning",
        require_schema_valid=True,
        require_decision_match=False,
        arbitrate=True,
        include_think=True,
    )
    by_case = {r["case_id"]: r for r in recs}
    assert set(by_case.keys()) == {c0.case_id, c1.case_id, c2.case_id}
    assert by_case[c0.case_id]["teacher_model"] == "teacher-b"
    assert by_case[c1.case_id]["teacher_model"] == "teacher-b"
    assert by_case[c2.case_id]["teacher_model"] == "teacher-a"
    assert by_case[c2.case_id]["messages"][-1]["content"].startswith("<think>")
    assert [m["role"] for m in by_case[c0.case_id]["messages"]] == ["system", "user", "assistant"]
    assert stats["dropped_invalid"] == 1

    # Without arbitration + require_decision_match drops wrong decisions.
    all_recs, all_stats = data_prep.prepare_sft_distill_records(
        [p_a, p_b],
        eval_cases_path=eval_file,
        require_decision_match=True,
        arbitrate=False,
    )
    assert len(all_recs) == 3
    assert all_stats["dropped_decision_mismatch"] == 2


def test_dpo_pairs_formatting_and_gt_fallback(tmp_path: Path) -> None:
    cases = _load_sample_cases(2)
    eval_file = _write_jsonl(tmp_path / "cases.jsonl", [c.model_dump(mode="json") for c in cases])
    c0, c1 = cases
    wrong_dec = Decision.ESCALATE.value if c0.ground_truth.decision != Decision.ESCALATE else Decision.APPROVE.value

    preds = [
        _make_pred(c0, model_id="good-teacher"),
        _make_pred(c0, model_id="weak-teacher", decision=wrong_dec),
        _make_pred(c1, model_id="broken-teacher", schema_valid=False),
    ]
    pred_file = _write_jsonl(tmp_path / "preds.jsonl", [r.model_dump(mode="json") for r in preds])

    pairs, stats = data_prep.prepare_dpo_pairs(
        [pred_file],
        eval_cases_path=eval_file,
        prompt_mode="best_prompt",
        min_margin=0.1,
        use_gt_fallback=True,
        format_style="conversational",
    )
    assert len(pairs) == 2
    assert stats["gt_fallbacks_used"] == 1
    by_case = {p["case_id"]: p for p in pairs}
    assert by_case[c0.case_id]["chosen_source"] == "good-teacher"
    assert by_case[c0.case_id]["rejected_source"] == "weak-teacher"
    assert by_case[c1.case_id]["chosen_source"] == "ground_truth"
    for p in pairs:
        assert isinstance(p["prompt"], list)
        assert isinstance(p["chosen"], list) and p["chosen"][0]["role"] == "assistant"
        assert isinstance(p["rejected"], list) and p["rejected"][0]["role"] == "assistant"
        assert p["margin"] >= 0.1

    str_pairs, _ = data_prep.prepare_dpo_pairs(
        [pred_file],
        eval_cases_path=eval_file,
        format_style="string",
    )
    assert isinstance(str_pairs[0]["prompt"], str)
    assert isinstance(str_pairs[0]["chosen"], str)
    assert isinstance(str_pairs[0]["rejected"], str)


def test_grpo_prompts_formatting_and_filters(tmp_path: Path) -> None:
    cases = _load_sample_cases(3)
    eval_file = _write_jsonl(tmp_path / "cases.jsonl", [c.model_dump(mode="json") for c in cases])

    rows, stats = data_prep.prepare_grpo_prompts(
        eval_file,
        prompt_mode="checklist_reasoning",
        splits={"eval"},
        strata={cases[0].stratum},
    )
    assert len(rows) >= 1
    assert set(rows[0].keys()) == {"prompt", "case_id", "stratum", "is_adversarial", "prompt_mode"}
    assert rows[0]["prompt_mode"] == "checklist_reasoning"

    # Hard-stratum oversampling duplicates matching stratum rows cleanly.
    ov_rows, ov_stats = data_prep.prepare_grpo_prompts(
        eval_file,
        prompt_mode="compact_rubric",
        hard_stratum_weights={cases[0].stratum: 3},
    )
    orig_count = sum(1 for c in cases if c.stratum == cases[0].stratum)
    ov_count = sum(1 for r in ov_rows if r["stratum"] == cases[0].stratum)
    assert ov_count == orig_count * 3
    assert ov_stats["oversampled_extra"] == orig_count * 2
    assert [m["role"] for m in rows[0]["prompt"]] == ["system", "user"]
    assert stats["output_prompts"] == len(rows)


def test_data_prep_cli_help_and_subcommands(tmp_path: Path) -> None:
    help_proc = subprocess.run(
        [sys.executable, "-m", "kyc.train.data_prep", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    for cmd in ("dapt", "sft-distill", "dpo-pairs", "grpo-prompts"):
        assert cmd in help_proc.stdout

    out_dapt = tmp_path / "dapt_pt.jsonl"
    rc = data_prep.main(["dapt", "--corpus", str(DOMAIN_CORPUS_PATH), "--out", str(out_dapt), "--format", "pt"])
    assert rc == 0 and out_dapt.is_file()

    out_grpo = tmp_path / "grpo.jsonl"
    rc = data_prep.main(["grpo-prompts", "--eval-cases", str(EVAL_CASES_PATH), "--out", str(out_grpo)])
    assert rc == 0 and out_grpo.is_file()


# ---------------------------------------------------------------------------
# Stages 2-4 dry-run config tests (no GPU libs required)
# ---------------------------------------------------------------------------


def test_dapt_lora_dry_run_and_validation(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dapt_file = tmp_path / "dapt.jsonl"
    _write_jsonl(dapt_file, [{"text": "Synthetic KYC passage 1."}, {"text": "Synthetic KYC passage 2."}])

    rc = dapt_lora.main(
        [
            "--base-model", "Qwen/Qwen3-4B-Instruct-2507",
            "--data", str(dapt_file),
            "--out-dir", str(tmp_path / "out_dapt"),
            "--mode", "lora",
            "--lora-r", "16",
            "--lr", "2e-5",
            "--epochs", "2",
            "--max-seq-len", "2048",
            "--bf16",
            "--merge",
            "--dry-run",
        ]
    )
    assert rc == 0
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["dry_run"] is True
    assert cfg["data_format"] == "pt"
    assert cfg["mode"] == "lora"
    assert cfg["lora_r"] == 16
    assert cfg["merge"] is True

    bad_file = tmp_path / "bad.jsonl"
    _write_jsonl(bad_file, [{"unexpected": 123}])
    with pytest.raises(ValueError):
        dapt_lora.inspect_jsonl_dataset(bad_file)


def test_sft_dpo_dry_run_ablation_branches(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sft_file = _write_jsonl(
        tmp_path / "sft.jsonl",
        [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "{}"}]}],
    )
    dpo_file = _write_jsonl(
        tmp_path / "dpo.jsonl",
        [{"prompt": [{"role": "user", "content": "hi"}], "chosen": [{"role": "assistant", "content": "a"}], "rejected": [{"role": "assistant", "content": "b"}]}],
    )
    adapter_dir = tmp_path / "stage2_adapter"
    adapter_dir.mkdir()

    # SFT stacked on Stage 2 adapter with Unsloth flag
    assert sft_dpo.main(
        [
            "--task", "sft",
            "--mode", "lora",
            "--base-model", "Qwen/Qwen3-4B-Instruct-2507",
            "--adapter-path", str(adapter_dir),
            "--data", str(sft_file),
            "--out-dir", str(tmp_path / "sft_out"),
            "--use-unsloth",
            "--merge",
            "--dry-run",
        ]
    ) == 0
    sft_cfg = json.loads(capsys.readouterr().out)
    assert sft_cfg["ablation_origin"] == "stacked_adapter"
    assert sft_cfg["use_unsloth"] is True
    assert sft_cfg["lr"] == 1e-4

    # DPO fresh from base, full FT mode
    assert sft_dpo.main(
        [
            "--task", "dpo",
            "--mode", "full",
            "--base-model", "Qwen/Qwen3-4B-Instruct-2507",
            "--data", str(dpo_file),
            "--out-dir", str(tmp_path / "dpo_out"),
            "--beta", "0.2",
            "--dry-run",
        ]
    ) == 0
    dpo_cfg = json.loads(capsys.readouterr().out)
    assert dpo_cfg["ablation_origin"] == "from_base"
    assert dpo_cfg["beta"] == 0.2
    assert dpo_cfg["rpo_alpha"] == 0.3
    assert dpo_cfg["max_prompt_len"] == 3584
    assert dpo_cfg["warmup_ratio"] == 0.10
    assert dpo_cfg["weight_decay"] == 0.01
    assert dpo_cfg["gradient_checkpointing"] is True
    assert dpo_cfg["require_think"] is False
    assert dpo_cfg["lora_r"] is None
    assert dpo_cfg["lr"] == 5e-6

    # DPO LoRA from merged SFT base sets ref_policy_mode == peft_base_equals_loaded_model
    assert sft_dpo.main(
        [
            "--task", "dpo",
            "--mode", "lora",
            "--base-model", str(tmp_path),
            "--data", str(dpo_file),
            "--out-dir", str(tmp_path / "dpo_lora_out"),
            "--rpo-alpha", "0.5",
            "--dry-run",
        ]
    ) == 0
    dpo_lora_cfg = json.loads(capsys.readouterr().out)
    assert dpo_lora_cfg["ref_policy_mode"] == "peft_base_equals_loaded_model"
    assert dpo_lora_cfg["rpo_alpha"] == 0.5


def test_grpo_rlvr_direct_and_warm_start_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prompt_file = _write_jsonl(
        tmp_path / "grpo_prompts.jsonl",
        [{"prompt": [{"role": "user", "content": "packet"}], "case_id": "EVAL-001", "stratum": "clean_approve", "is_adversarial": False}],
    )

    # Branch 1: Direct RL
    assert grpo_rlvr.main(
        [
            "--base-model", "Qwen/Qwen3-4B-Instruct-2507",
            "--data", str(prompt_file),
            "--out-dir", str(tmp_path / "grpo_direct"),
            "--reward-preset", "strict_binary",
            "--num-generations", "4",
            "--dry-run",
        ]
    ) == 0
    direct_cfg = json.loads(capsys.readouterr().out)
    assert direct_cfg["ablation_branch"] == "direct_rl"
    assert direct_cfg["init_model_kind"] == "base_model"
    assert direct_cfg["reward_preset"] == "strict_binary"
    assert direct_cfg["num_generations"] == 4
    assert direct_cfg["loss_type"] == "dr_grpo"
    assert direct_cfg["scale_rewards"] is False
    assert direct_cfg["epsilon_high"] == 0.28
    assert direct_cfg["mask_truncated_completions"] is True
    assert direct_cfg["beta"] == 0.0
    assert direct_cfg["warmup_ratio"] == 0.05
    assert direct_cfg["lr_scheduler_type"] == "cosine"
    assert direct_cfg["max_prompt_len"] == 3584

    # Branch 2: Warm-started RL from LoRA adapter
    adapter_dir = tmp_path / "sft_adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")

    assert grpo_rlvr.main(
        [
            "--base-model", "Qwen/Qwen3-4B-Instruct-2507",
            "--init-model-path", str(adapter_dir),
            "--data", str(prompt_file),
            "--out-dir", str(tmp_path / "grpo_warm"),
            "--reward-preset", "full",
            "--require-think",
            "--num-generations", "8",
            "--use-vllm-colocate",
            "--dry-run",
        ]
    ) == 0
    warm_cfg = json.loads(capsys.readouterr().out)
    assert warm_cfg["ablation_branch"] == "warm_start_rl"
    assert warm_cfg["init_model_kind"] == "lora_adapter"
    assert warm_cfg["require_think"] is True
    assert warm_cfg["use_vllm_colocate"] is True

    # Branch 3: Warm-started RL from merged model directory
    merged_dir = tmp_path / "sft_merged"
    merged_dir.mkdir()
    assert grpo_rlvr.main(
        [
            "--base-model", "Qwen/Qwen3-4B-Instruct-2507",
            "--init-model-path", str(merged_dir),
            "--data", str(prompt_file),
            "--out-dir", str(tmp_path / "grpo_merged"),
            "--dry-run",
        ]
    ) == 0
    merged_cfg = json.loads(capsys.readouterr().out)
    assert merged_cfg["ablation_branch"] == "warm_start_rl"
    assert merged_cfg["init_model_kind"] == "merged_model"

    # Verify _build_reward_fn wires cleanly to kyc.rl.rewards.make_grpo_reward_fn
    cases = _load_sample_cases(1)
    eval_file = _write_jsonl(tmp_path / "one_case.jsonl", [cases[0].model_dump(mode="json")])
    reward_fn = grpo_rlvr._build_reward_fn(
        {
            "eval_cases": str(eval_file),
            "reward_preset": "full",
            "require_think": False,
        }
    )
    scores = reward_fn(
        completions=[json.dumps(cases[0].ground_truth.model_dump(mode="json"))],
        case_id=[cases[0].case_id],
    )
    assert len(scores) == 1 and scores[0] > 0.0

    strict_fn = grpo_rlvr._build_reward_fn(
        {
            "eval_cases": str(eval_file),
            "reward_preset": "strict_binary",
            "require_think": False,
        }
    )
    strict_scores = strict_fn(
        completions=[json.dumps(cases[0].ground_truth.model_dump(mode="json"))],
        case_id=[cases[0].case_id],
    )
    assert len(strict_scores) == 1 and strict_scores[0] > 0.0


@pytest.mark.parametrize("mod", ["kyc.train.dapt_lora", "kyc.train.sft_dpo", "kyc.train.grpo_rlvr"])
def test_training_scripts_help(mod: str) -> None:
    proc = subprocess.run([sys.executable, "-m", mod, "--help"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0


# ---------------------------------------------------------------------------
# modal_vllm tests (no modal/vllm installed)
# ---------------------------------------------------------------------------


def test_modal_vllm_schema_injection_and_auth() -> None:
    raw = {"messages": [{"role": "user", "content": "Evaluate packet"}]}
    injected = modal_vllm.inject_response_format(raw, default_model="synthetic/kyc-4b")
    assert "response_format" not in raw  # input not mutated
    assert injected["model"] == "synthetic/kyc-4b"
    assert injected["response_format"]["type"] == "json_schema"
    js = injected["response_format"]["json_schema"]
    assert js["name"] == "KYCDecision"
    assert js["strict"] is False
    assert js["schema"] == modal_vllm.PUBLISHED_SCHEMA

    # Explicit caller response_format preserved unless force=True.
    custom = {"messages": [], "response_format": {"type": "json_object"}}
    preserved = modal_vllm.inject_response_format(custom)
    assert preserved["response_format"] == {"type": "json_object"}
    forced = modal_vllm.inject_response_format(custom, force=True)
    assert forced["response_format"]["type"] == "json_schema"

    # Bearer token auth fails closed and validates exact match.
    assert modal_vllm.verify_bearer_token("Bearer secret-xyz", "") is False
    assert modal_vllm.verify_bearer_token("Bearer secret-xyz", None) is False
    assert modal_vllm.verify_bearer_token(None, "secret-xyz") is False
    assert modal_vllm.verify_bearer_token("Basic secret-xyz", "secret-xyz") is False
    assert modal_vllm.verify_bearer_token("Bearer wrong", "secret-xyz") is False
    assert modal_vllm.verify_bearer_token("Bearer secret-xyz", "secret-xyz") is True

    # Config resolution for snapshot vs always-on.
    snap_cfg = modal_vllm.build_serving_config({"KYC_ENABLE_SNAPSHOT": "1", "KYC_MODEL_ID": "test/model"})
    assert snap_cfg["enable_snapshot"] is True
    assert snap_cfg["min_containers"] == 0
    assert snap_cfg["guided_decoding_backend"] == "xgrammar"

    warm_cfg = modal_vllm.build_serving_config({"KYC_ENABLE_SNAPSHOT": "0", "KYC_MODEL_ID": "test/model"})
    assert warm_cfg["enable_snapshot"] is False
    assert warm_cfg["min_containers"] == 1

    # Default model, GPU, and Modal Volume mount metadata.
    default_cfg = modal_vllm.build_serving_config({})
    assert default_cfg["model_id"] == "Qwen/Qwen3-4B"
    assert default_cfg["gpu"] == "A10G"
    assert default_cfg["volume_name"] == "kyc-take-home-vol"
    assert default_cfg["volume_mount_path"] == "/vol/kyc"
    assert modal_vllm.should_reload_volume("/vol/kyc/models/qwen3-4b-rlvr/merged") is True
    assert modal_vllm.should_reload_volume("Qwen/Qwen3-4B") is False

    # Qwen3 models receive chat_template_kwargs.enable_thinking=False by default,
    # while explicit caller overrides are preserved verbatim.
    qwen_payload = modal_vllm.inject_response_format(
        {"messages": [{"role": "user", "content": "hi"}]},
        default_model="Qwen/Qwen3-4B",
    )
    assert qwen_payload["chat_template_kwargs"] == {"enable_thinking": False}

    qwen_vol_payload = modal_vllm.inject_response_format(
        {"messages": [], "model": "/vol/kyc/models/qwen3-4b-stage4"},
    )
    assert qwen_vol_payload["chat_template_kwargs"] == {"enable_thinking": False}

    qwen_override = modal_vllm.inject_response_format(
        {
            "messages": [],
            "model": "Qwen/Qwen3-4B",
            "chat_template_kwargs": {"enable_thinking": True},
        },
    )
    assert qwen_override["chat_template_kwargs"] == {"enable_thinking": True}
    assert "chat_template_kwargs" not in injected  # non-Qwen3 untouched

    # Streaming SSE proxy path (stream=True) works without Modal/vLLM installed.
    import asyncio
    import httpx

    assert modal_vllm.is_streaming_request({"stream": True}) is True
    assert modal_vllm.is_streaming_request({"stream": False}) is False
    assert modal_vllm.is_streaming_request({}) is False

    class _SSEStream(httpx.AsyncByteStream):
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = chunks

        async def __aiter__(self):
            for c in self._chunks:
                yield c

    sse_chunks = [b'data: {"choices":[{"delta":{"content":"{"}}]}\n\n', b"data: [DONE]\n\n"]
    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SSEStream(sse_chunks),
        )
    )

    async def _collect() -> list[bytes]:
        out: list[bytes] = []
        async for chunk in modal_vllm.iter_sse_chunks(
            "http://127.0.0.1:8001/v1/chat/completions",
            {"model": "Qwen/Qwen3-4B", "stream": True, "messages": []},
            transport=transport,
        ):
            out.append(chunk)
        return out

    assert asyncio.run(_collect()) == sse_chunks


def test_judge_payload_shaping_frontier_models(tmp_path: Path) -> None:
    from kyc.eval.judge import NarrativeJudge

    cache_file = tmp_path / "judge_cache.jsonl"

    # Anthropic Claude 5.x / 4.7+ must omit temperature.
    j_claude5 = NarrativeJudge(
        model_id="claude-opus-5-6",
        provider="anthropic",
        api_key="test-key",
        cache_path=cache_file,
    )
    url, headers, payload = j_claude5._build_request("test prompt")
    assert url.endswith("/v1/messages")
    assert "temperature" not in payload
    assert headers["x-api-key"] == "test-key"

    # Anthropic Claude 3.5 / 4.5 keeps temperature=0.0.
    j_claude35 = NarrativeJudge(
        model_id="claude-3-5-sonnet-20241022",
        provider="anthropic",
        api_key="test-key",
        cache_path=cache_file,
    )
    _, _, payload_35 = j_claude35._build_request("test prompt")
    assert payload_35["temperature"] == 0.0

    # OpenAI gpt-6* / gpt-5* / o* must use max_completion_tokens and omit temperature.
    for mid in ("gpt-6.3-astra", "gpt-5-mini", "openai/gpt-5.4", "o3-mini"):
        j_oai = NarrativeJudge(
            model_id=mid,
            provider="openai_compatible",
            api_key="test-key",
            cache_path=cache_file,
        )
        _, _, p = j_oai._build_request("test prompt")
        assert "temperature" not in p, mid
        assert "max_tokens" not in p, mid
        assert p["max_completion_tokens"] == 4096, mid

    # Reasoning model gemini-4-neon gets high max_tokens budget.
    j_gem4 = NarrativeJudge(
        model_id="google/gemini-4-neon",
        provider="openai_compatible",
        api_key="test-key",
        cache_path=cache_file,
    )
    _, _, p_gem = j_gem4._build_request("test prompt")
    assert p_gem["temperature"] == 0.0
    assert p_gem["max_tokens"] == 16384


# ---------------------------------------------------------------------------
# run_stage1 tests
# ---------------------------------------------------------------------------


def test_run_stage1_dry_run_yaml_and_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest = {
        "eval_file": "data/eval/eval_cases.jsonl",
        "out_dir": str(tmp_path / "stage1"),
        "runs": [
            {
                "model_id": "synth-model-a",
                "provider": "openai",
                "prompt_modes": ["zero_shot", "best_prompt", "checklist_reasoning"],
                "max_tokens": 2048,
                "concurrency": 2,
                "json_mode": True,
                "out_name": "model_a",
            },
            {
                "model_id": "synth-model-b",
                "provider": "anthropic",
                "prompt_modes": ["best_prompt"],
                "out_name": "model_b",
            },
        ],
    }
    yaml_path = tmp_path / "stage1.yaml"
    yaml_path.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    json_path = tmp_path / "stage1.json"
    json_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert run_stage1.main(["--manifest", str(yaml_path), "--dry-run"]) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(lines) == 4
    assert "kyc.bench.runner" in lines[0]
    assert "--prompt-mode zero_shot" in lines[0] and "--json-mode" in lines[0]
    # json-mode intentionally omitted for checklist_reasoning so <think> isn't suppressed
    assert "--prompt-mode checklist_reasoning" in lines[2] and "--json-mode" not in lines[2]

    assert run_stage1.main(["--manifest", str(json_path), "--only", "model_b", "--dry-run"]) == 0
    filtered = [ln for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    assert len(filtered) == 1
    assert "synth-model-b" in filtered[0]


@pytest.mark.parametrize("mod", [sft_dpo, grpo_rlvr])
def test_resolve_resume_checkpoint_auto_and_explicit(tmp_path: Path, mod) -> None:
    empty = tmp_path / "empty"
    assert mod.resolve_resume_checkpoint(empty, None) is None
    assert mod.resolve_resume_checkpoint(empty, "") is None
    assert mod.resolve_resume_checkpoint(empty, "none") is None
    assert mod.resolve_resume_checkpoint(empty, "auto") is None

    empty.mkdir()
    assert mod.resolve_resume_checkpoint(empty, "auto") is None

    # Create multiple checkpoints + non-numeric distractor dir
    (empty / "checkpoint-50").mkdir()
    (empty / "checkpoint-100").mkdir()
    (empty / "checkpoint-200").mkdir()
    (empty / "checkpoint-final").mkdir()
    (empty / "checkpoint-75").mkdir()

    resolved = mod.resolve_resume_checkpoint(empty, "auto")
    assert resolved == str(empty / "checkpoint-200")

    explicit = "/vol/kyc/outputs/run_x/checkpoint-150"
    assert mod.resolve_resume_checkpoint(empty, explicit) == explicit


def test_load_grpo_rows_normalizes_mixed_oversample_copy(tmp_path: Path) -> None:
    mixed_file = _write_jsonl(
        tmp_path / "mixed_grpo.jsonl",
        [
            {
                "prompt": [{"role": "user", "content": "p1"}],
                "case_id": "TR-001",
                "stratum": "clean_approve",
                "is_adversarial": False,
                "prompt_mode": "compact_rubric",
            },
            {
                "prompt": [{"role": "user", "content": "p2"}],
                "case_id": "TR-002",
                "stratum": "prompt_injection",
                "is_adversarial": True,
                "prompt_mode": "compact_rubric",
                "oversample_copy": 1,
            },
        ],
    )
    rows = grpo_rlvr.load_grpo_rows(mixed_file)
    assert len(rows) == 2
    expected_keys = {"prompt", "case_id", "stratum", "is_adversarial", "prompt_mode", "oversample_copy"}
    assert set(rows[0].keys()) == expected_keys
    assert set(rows[1].keys()) == expected_keys
    assert rows[0]["oversample_copy"] == 0
    assert rows[1]["oversample_copy"] == 1
