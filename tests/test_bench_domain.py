"""Tests for kyc.bench (prompts & runner) and kyc.domain (Stage 2 corpus)."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

import httpx
import pytest

from kyc.bench.prompts import PROMPT_MODES, _DEV_EXAMPLES, build_messages
from kyc.bench.runner import (
    _parse_anthropic_response,
    _parse_gemini_response,
    _parse_openai_response,
    estimate_cost_usd,
    extract_reasoning_and_json,
    load_dotenv,
    lookup_pricing_per_1m,
    main as runner_main,
    resolve_provider,
    run_benchmark,
)
from kyc.data.mrz import analyze_ocr_vs_tampering, generate_td3, verify_mrz
from kyc.domain.corpus import (
    ALLOWED_KINDS,
    REQUIRED_TOPICS,
    build_domain_corpus,
    write_domain_corpus,
)
from kyc.schema import (
    ApplicantProfile,
    CasePacketStructured,
    EvalCase,
    IdentityDocument,
    JurisdictionContext,
    KYCDecision,
    ModelPredictionRecord,
    ProofOfAddress,
    RequiredAction,
    ScreeningHit,
)


def _sample_decision(
    *,
    decision: str = "approve",
    tier: str = "low",
    actions: list[str] | None = None,
    screening: list[dict] | None = None,
) -> dict:
    return {
        "identity": {
            "verified": decision == "approve",
            "fields": {
                "name": {"status": "consistent", "reason": "Matches VIZ and MRZ."},
                "date_of_birth": {"status": "consistent", "reason": "Matches VIZ and MRZ."},
                "document_number": {"status": "consistent", "reason": "Valid MRZ check digits."},
                "expiry": {"status": "consistent", "reason": "Valid past onboarding date."},
                "address": {"status": "consistent", "reason": "PoA recent and matches."},
            },
        },
        "screening": screening if screening is not None else [],
        "risk_tier": {"tier": tier, "drivers": ["Synthetic unit test case driver."]},
        "required_actions": actions if actions is not None else [],
        "decision": decision,
        "narrative": (
            "Applicant identity was verified using synthetic test passport records. "
            "All MRZ check digits passed verification cleanly against the VIZ text. "
            "Proof of address matched after standard postal abbreviation normalization. "
            "Zero adverse hits remained unresolved and the case followed unit test policy."
        ),
    }


def _make_eval_cases(tmp_path: Path, count: int = 5) -> Path:
    path = tmp_path / "eval_cases.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for i in range(count):
            l1, l2 = generate_td3(
                issuing_state="UTO",
                surname="TESTSAMPLE",
                given_names=f"USER{i}",
                doc_number=f"TSTDOC00{i}",
                nationality="UTO",
                dob_yymmdd="900101",
                sex="F",
                expiry_yymmdd="320101",
            )
            has_hit = i % 2 == 1
            hits = (
                [
                    ScreeningHit(
                        hit_id=f"H-{i}",
                        list_type="pep",
                        list_source="Synthetic PEP List",
                        listed_name=f"Testsample User{i}",
                        alias_strength="primary",
                        date_of_birth="1990-01-01",
                        nationality="UTO",
                        similarity_score=0.97,
                        details="Synthetic PEP hit.",
                    )
                ]
                if has_hit
                else []
            )
            gt_dict = _sample_decision(
                decision="escalate" if has_hit else "approve",
                tier="high" if has_hit else "low",
                actions=["manual_pep_review", "senior_management_approval"] if has_hit else [],
                screening=[
                    {
                        "hit_id": f"H-{i}",
                        "listed_name": f"Testsample User{i}",
                        "disposition": "true_match",
                        "evidence": "Exact synthetic name, DOB, and nationality match.",
                    }
                ]
                if has_hit
                else [],
            )
            case = EvalCase(
                case_id=f"CASE-{i:03d}",
                split="eval",
                stratum="pep" if has_hit else "clean",
                packet_text=f"Synthetic packet {i}\nMRZ:\n{l1}\n{l2}",
                packet_structured=CasePacketStructured(
                    applicant=ApplicantProfile(
                        full_name=f"User{i} Testsample",
                        date_of_birth="1990-01-01",
                        nationality="UTO",
                        residential_address="100 Sample St, Springfield, IL 62704",
                        occupation="Engineer",
                        declared_source_of_funds="Salary",
                        expected_account_activity="Household bills",
                    ),
                    identity_document=IdentityDocument(
                        doc_type="passport",
                        issuing_country="UTO",
                        document_number=f"TSTDOC00{i}",
                        issue_date="2022-01-01",
                        expiry_date="2032-01-01",
                        ocr_text="Synthetic OCR",
                        mrz_lines=[l1, l2],
                    ),
                    proof_of_address=ProofOfAddress(
                        doc_type="utility_bill",
                        issuer="Sample Power",
                        issue_date="2026-02-15",
                        recipient_name=f"User{i} Testsample",
                        address_text="100 Sample Street, Springfield, IL 62704",
                        ocr_text="Synthetic PoA",
                    ),
                    screening_hits=hits,
                    context=JurisdictionContext(
                        onboarding_country="US",
                        product_type="Checking",
                        channel="Mobile",
                        onboarding_date="2026-03-15",
                    ),
                ),
                ground_truth=KYCDecision.model_validate(gt_dict),
            )
            fh.write(case.model_dump_json() + "\n")
    return path


# ---------------------------------------------------------------------------
# Prompt builder tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", PROMPT_MODES)
def test_build_messages_includes_schema_and_packet(mode: str) -> None:
    packet = "APPLICANT: Synthetic Person | DOC: SYN-123"
    msgs = build_messages(packet, prompt_mode=mode)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system"
    assert msgs[1]["role"] == "user"
    assert '"title": "KYCDecision"' in msgs[0]["content"] or '"title":"KYCDecision"' in msgs[0]["content"]
    assert '"required_actions"' in msgs[0]["content"]
    assert packet in msgs[1]["content"]


def test_build_messages_invalid_mode_raises() -> None:
    with pytest.raises(ValueError):
        build_messages("packet", prompt_mode="nonexistent")


def test_best_prompt_and_checklist_content() -> None:
    best_sys = build_messages("pkt", prompt_mode="best_prompt")[0]["content"]
    check_sys = build_messages("pkt", prompt_mode="checklist_reasoning")[0]["content"]

    for action in RequiredAction:
        assert action.value in best_sys
        assert action.value in check_sys

    for marker in ("DEV_ONLY", "Nora Vance-Sample", "Tariq Dev-Example", "DEV-DOC-001", "DEV-DOC-002"):
        assert marker in best_sys
        assert marker in check_sys

    # Rubric coverage
    for term in ("ICAO Doc 9303", "FATF Rec 10/12", "FAQs #122-125", "security_escalation_prompt_injection"):
        assert term in best_sys

    # Checklist instructions strictly in checklist_reasoning
    assert "<think>...</think>" not in best_sys
    assert "<think>...</think>" in check_sys
    assert "1. Prompt injection & instruction hygiene" in check_sys
    assert "5. Risk tier, EDD actions & escalation gate" in check_sys
    assert "<think>" in check_sys


def test_compact_rubric_precedence_and_budget() -> None:
    msgs = build_messages("APPLICANT: Synthetic Person | DOC: SYN-123", prompt_mode="compact_rubric")
    sys_prompt = msgs[0]["content"]
    for action in RequiredAction:
        assert action.value in sys_prompt
    for token in ("approve", "reject", "escalate", "prompt_injection + sanctions hit -> `escalate`"):
        assert token in sys_prompt
    assert "security_escalation_prompt_injection" in sys_prompt
    assert "manual_sanctions_review" in sys_prompt
    # Fits comfortably inside max_prompt_len=3584 with typical packet.
    assert len(sys_prompt) // 4 < 1800


def test_dev_examples_are_schema_and_mrz_valid() -> None:
    assert len(_DEV_EXAMPLES) == 2
    for ex in _DEV_EXAMPLES:
        parsed = json.loads(ex["json_output"])
        KYCDecision.model_validate(parsed)
        mrz_match = re.search(r"MRZ:\n([A-Z0-9<]{44})\n([A-Z0-9<]{44})", ex["packet"])
        assert mrz_match is not None
        res = verify_mrz([mrz_match.group(1), mrz_match.group(2)])
        assert res.valid, f"Dev example MRZ invalid: {res.errors}"


# ---------------------------------------------------------------------------
# Runner helpers & offline mock mode tests
# ---------------------------------------------------------------------------


def test_dotenv_does_not_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\n'
        'export TEST_KYC_NEW="hello"\n'
        "TEST_KYC_EXISTING='from_file'\n"
        "TEST_KYC_EMPTY=\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("TEST_KYC_NEW", raising=False)
    monkeypatch.setenv("TEST_KYC_EXISTING", "already_set")
    load_dotenv(env_file)
    import os

    assert os.environ["TEST_KYC_NEW"] == "hello"
    assert os.environ["TEST_KYC_EXISTING"] == "already_set"
    assert os.environ["TEST_KYC_EMPTY"] == ""


def test_provider_resolution_and_pricing() -> None:
    assert resolve_provider("auto", "gpt-4o-mini") == "openai"
    assert resolve_provider("auto", "claude-sonnet-4-20250514") == "anthropic"
    assert resolve_provider("auto", "gemini-2.5-flash") == "gemini"
    assert resolve_provider("auto", "deepseek-reasoner") == "deepseek"
    assert resolve_provider("auto", "glm-4.5") == "zhipu"
    assert resolve_provider("auto", "custom-model", base_url="http://localhost:8000/v1") == "vllm"

    assert lookup_pricing_per_1m("gpt-4o-mini") == (0.15, 0.60)
    assert lookup_pricing_per_1m("gpt-4o") == (2.50, 10.00)
    assert lookup_pricing_per_1m("gpt-6.3-astra") == (8.00, 40.00)
    assert lookup_pricing_per_1m("gemini-4-neon") == (3.00, 15.00)
    assert lookup_pricing_per_1m("gemini-4-carbon") == (4.00, 20.00)
    assert lookup_pricing_per_1m("local-qwen-lora") == (0.0, 0.0)
    assert lookup_pricing_per_1m("gpt-4o", input_override=1.0, output_override=2.0) == (1.0, 2.0)
    assert estimate_cost_usd(1_000_000, 500_000, 2.0, 4.0) == 4.0
    assert estimate_cost_usd(1_000_000, 500_000, *lookup_pricing_per_1m("gpt-6.3-astra")) == pytest.approx(28.00)
    assert estimate_cost_usd(1_000_000, 500_000, *lookup_pricing_per_1m("gemini-4-neon")) == pytest.approx(10.50)
    assert estimate_cost_usd(1_000_000, 500_000, *lookup_pricing_per_1m("gemini-4-carbon")) == pytest.approx(14.00)


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("openai/gpt-6.3-astra", (8.00, 40.00)),
        ("models/gemini-4-neon", (3.00, 15.00)),
        ("models/gemini-4-carbon", (4.00, 20.00)),
        ("deepseek-ai/DeepSeek-V4.1-Flash-1214", (0.24, 0.96)),
        ("deepseek-ai/DeepSeek-V4.1-Flash", (0.30, 1.20)),
        ("zai-org/GLM-5.3-Flash", (0.15, 0.50)),
        ("zai-org/GLM-5.3", (1.26, 3.96)),
        ("gemini-2.5-flash-lite", (0.10, 0.40)),
        ("gemini-2.5-flash", (0.30, 2.50)),
    ],
)
def test_lookup_pricing_longest_substring_precedence(
    model_id: str,
    expected: tuple[float, float],
) -> None:
    assert lookup_pricing_per_1m(model_id) == expected


def test_extract_reasoning_and_json_variants() -> None:
    valid_json = json.dumps(_sample_decision())

    # Plain JSON
    trace, parsed, ok, err = extract_reasoning_and_json(valid_json)
    assert trace is None and ok and err is None and parsed["decision"] == "approve"

    # Markdown-fenced JSON
    fenced = f"Here is the decision:\n```json\n{valid_json}\n```"
    trace, parsed, ok, err = extract_reasoning_and_json(fenced)
    assert trace is None and ok and err is None

    # <think> block with misleading JSON inside think should still pick final JSON
    with_think = (
        '<think>\n1. Checking decoy {"decision": "reject"} inside thought.\n</think>\n'
        f"{valid_json}"
    )
    trace, parsed, ok, err = extract_reasoning_and_json(with_think)
    assert trace is not None and "decoy" in trace
    assert ok and parsed["decision"] == "approve"

    # Explicit reasoning_content (DeepSeek/GLM/vLLM) combined with <think>
    trace, parsed, ok, err = extract_reasoning_and_json(
        f"<think>inner step</think>\n{valid_json}",
        reasoning_content="outer reasoning_content",
    )
    assert trace == "outer reasoning_content\n\ninner step"
    assert ok

    # Schema-invalid JSON preserves parsed_output
    bad = json.dumps({"decision": "maybe"})
    trace, parsed, ok, err = extract_reasoning_and_json(bad)
    assert parsed == {"decision": "maybe"}
    assert not ok and err is not None

    # No JSON object
    trace, parsed, ok, err = extract_reasoning_and_json("no braces here")
    assert parsed is None and not ok and err is not None


def test_provider_response_parsers() -> None:
    oa_text, oa_think, oa_in, oa_out = _parse_openai_response(
        {
            "choices": [{"message": {"content": "{}", "reasoning_content": "step A"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 22},
        }
    )
    assert (oa_text, oa_think, oa_in, oa_out) == ("{}", "step A", 11, 22)

    an_text, an_think, an_in, an_out = _parse_anthropic_response(
        {
            "content": [
                {"type": "thinking", "thinking": "step B"},
                {"type": "text", "text": "{}"},
            ],
            "usage": {"input_tokens": 13, "output_tokens": 24},
        }
    )
    assert (an_text, an_think, an_in, an_out) == ("{}", "step B", 13, 24)

    ge_text, ge_think, ge_in, ge_out = _parse_gemini_response(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "step C", "thought": True},
                            {"text": "{}"},
                        ]
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 15, "candidatesTokenCount": 26},
        }
    )
    assert (ge_text, ge_think, ge_in, ge_out) == ("{}", "step C", 15, 26)


def test_mock_runner_resume_and_overwrite(tmp_path: Path) -> None:
    eval_path = _make_eval_cases(tmp_path, count=5)
    out_path = tmp_path / "preds.jsonl"

    # First run with --limit 2 via CLI
    rc = runner_main(
        [
            "--eval-file", str(eval_path),
            "--model", "mock-perfect",
            "--provider", "openai",
            "--prompt-mode", "checklist_reasoning",
            "--out", str(out_path),
            "--limit", "2",
            "--parameters", "4B",
            "--mock",
        ]
    )
    assert rc == 0
    lines = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    for row in lines:
        rec = ModelPredictionRecord.model_validate(row)
        assert rec.schema_valid is True
        assert rec.reasoning_trace is not None and "<think>" not in rec.reasoning_trace
        assert rec.parameters == "4B"
        KYCDecision.model_validate(rec.parsed_output)

    # Resume over full eval set: should only add the remaining 3 cases
    new_recs = asyncio.run(
        run_benchmark(
            eval_file=eval_path,
            model_id="mock-perfect",
            prompt_mode="checklist_reasoning",
            out_path=out_path,
            mock=True,
        )
    )
    assert [r.case_id for r in new_recs] == ["CASE-002", "CASE-003", "CASE-004"]
    all_lines = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(all_lines) == 5

    # Re-running again with nothing pending writes 0 records
    no_recs = asyncio.run(
        run_benchmark(
            eval_file=eval_path,
            model_id="mock-perfect",
            prompt_mode="best_prompt",
            out_path=out_path,
            mock=True,
        )
    )
    assert no_recs == []

    # Overwrite replaces file cleanly with perturbed predictions
    pert_recs = asyncio.run(
        run_benchmark(
            eval_file=eval_path,
            model_id="mock-perturbed",
            prompt_mode="zero_shot",
            out_path=out_path,
            mock=True,
            mock_mode="perturbed",
            overwrite=True,
        )
    )
    assert len(pert_recs) == 5
    all_after = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(all_after) == 5
    assert all_after[0]["parsed_output"]["decision"] != "approve"  # index 0 flipped


def test_http_mock_transport_json_mode_and_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    eval_path = _make_eval_cases(tmp_path, count=1)
    out_path = tmp_path / "http_preds.jsonl"
    captured: list[tuple[httpx.Request, dict]] = []
    attempts = {"count": 0}
    valid_json = json.dumps(_sample_decision())

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((request, body))
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(429, headers={"retry-after": "0.01"}, json={"error": "rate_limit"})
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": valid_json,
                            "reasoning_content": "mocked remote trace",
                        }
                    }
                ],
                "usage": {"prompt_tokens": 500, "completion_tokens": 200},
            },
        )

    transport = httpx.MockTransport(handler)
    real_client = httpx.AsyncClient

    def patched_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")

    recs = asyncio.run(
        run_benchmark(
            eval_file=eval_path,
            model_id="gpt-4o-mini",
            provider="openai",
            prompt_mode="best_prompt",
            out_path=out_path,
            json_mode=True,
            max_retries=2,
        )
    )
    assert len(recs) == 1
    assert attempts["count"] == 2
    req, sent_body = captured[-1]
    assert req.url.path.endswith("/chat/completions")
    assert sent_body["response_format"]["type"] == "json_schema"
    assert sent_body["response_format"]["json_schema"]["strict"] is False
    assert recs[0].schema_valid is True
    assert recs[0].reasoning_trace == "mocked remote trace"
    assert recs[0].input_tokens == 500 and recs[0].output_tokens == 200
    assert recs[0].cost_usd > 0.0


def test_backfill_jsonl_costs_updates_idempotent_and_dry_run(tmp_path: Path) -> None:
    from kyc.bench.backfill_costs import (
        backfill_jsonl_costs,
        backfill_paths,
        main as backfill_main,
    )

    sample = _sample_decision()
    records = [
        ModelPredictionRecord(
            case_id="CASE-001",
            model_id="gpt-6.3-astra",
            stage="baseline",
            prompt_mode="best_prompt",
            raw_response=json.dumps(sample),
            parsed_output=sample,
            schema_valid=True,
            latency_ms=321.5,
            input_tokens=1000,
            output_tokens=500,
            cost_usd=0.0,
        ),
        ModelPredictionRecord(
            case_id="CASE-002",
            model_id="gemini-4-neon",
            stage="baseline",
            prompt_mode="best_prompt",
            raw_response=json.dumps(sample),
            parsed_output=sample,
            schema_valid=True,
            latency_ms=412.0,
            input_tokens=2000,
            output_tokens=1000,
            cost_usd=0.0,
        ),
        ModelPredictionRecord(
            case_id="CASE-003",
            model_id="gemini-4-carbon",
            stage="baseline",
            prompt_mode="zero_shot",
            raw_response="not valid json",
            parsed_output=None,
            schema_valid=False,
            latency_ms=250.0,
            input_tokens=1500,
            output_tokens=300,
            cost_usd=0.0,
        ),
        ModelPredictionRecord(
            case_id="CASE-004",
            model_id="gemini-4-carbon",
            stage="baseline",
            prompt_mode="zero_shot",
            raw_response="",
            parsed_output=None,
            schema_valid=False,
            error="HTTP 402 quota exceeded",
            latency_ms=55.0,
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
        ),
        ModelPredictionRecord(
            case_id="CASE-005",
            model_id="local-qwen-lora",
            stage="sft",
            prompt_mode="zero_shot",
            raw_response=json.dumps(sample),
            parsed_output=sample,
            schema_valid=True,
            latency_ms=105.0,
            input_tokens=1000,
            output_tokens=500,
            cost_usd=0.0,
        ),
    ]
    jsonl_path = tmp_path / "preds.jsonl"
    jsonl_path.write_text(
        "\n".join(r.model_dump_json() for r in records) + "\n",
        encoding="utf-8",
    )
    original_bytes = jsonl_path.read_bytes()

    # dry_run=True and CLI --dry-run report pending updates without touching disk
    dry_res = backfill_jsonl_costs(jsonl_path, dry_run=True)
    assert jsonl_path.read_bytes() == original_bytes
    assert any(
        isinstance(v, int) and v == 3
        for k, v in dry_res.items()
        if "update" in k.lower()
    )
    assert backfill_main(["--paths", str(jsonl_path), "--dry-run"]) == 0
    assert jsonl_path.read_bytes() == original_bytes

    # Model filter updates only matching model
    filtered_res = backfill_jsonl_costs(jsonl_path, models={"gpt-6.3-astra"})
    assert any(
        isinstance(v, int) and v == 1
        for k, v in filtered_res.items()
        if "update" in k.lower()
    )
    after_filtered = [
        ModelPredictionRecord.model_validate_json(ln)
        for ln in jsonl_path.read_text(encoding="utf-8").splitlines()
    ]
    assert after_filtered[0].cost_usd == pytest.approx(
        estimate_cost_usd(1000, 500, *lookup_pricing_per_1m("gpt-6.3-astra"))
    )
    assert after_filtered[1].cost_usd == 0.0
    assert after_filtered[2].cost_usd == 0.0

    # Full backfill updates remaining priced token-bearing records without altering other fields
    full_res = backfill_jsonl_costs(jsonl_path)
    assert any(
        isinstance(v, int) and v == 2
        for k, v in full_res.items()
        if "update" in k.lower()
    )
    after_full = [
        ModelPredictionRecord.model_validate_json(ln)
        for ln in jsonl_path.read_text(encoding="utf-8").splitlines()
    ]
    for orig, updated in zip(records, after_full):
        assert updated.case_id == orig.case_id
        assert updated.model_id == orig.model_id
        assert updated.schema_valid == orig.schema_valid
        assert updated.raw_response == orig.raw_response
        assert updated.parsed_output == orig.parsed_output
        assert updated.latency_ms == orig.latency_ms
        assert updated.input_tokens == orig.input_tokens
        assert updated.output_tokens == orig.output_tokens

    assert after_full[0].cost_usd == pytest.approx(
        estimate_cost_usd(1000, 500, 8.00, 40.00)
    )
    assert after_full[1].cost_usd == pytest.approx(
        estimate_cost_usd(2000, 1000, 3.00, 15.00)
    )
    assert after_full[2].cost_usd == pytest.approx(
        estimate_cost_usd(1500, 300, 4.00, 20.00)
    )
    assert after_full[3].cost_usd == 0.0  # 0-token HTTP 402 record
    assert after_full[4].cost_usd == 0.0  # unpriced local model

    # Idempotency: second pass reports 0 updates and preserves exact bytes
    bytes_after_full = jsonl_path.read_bytes()
    idem_res = backfill_jsonl_costs(jsonl_path)
    assert jsonl_path.read_bytes() == bytes_after_full
    assert any(
        isinstance(v, int) and v == 0
        for k, v in idem_res.items()
        if "update" in k.lower()
    )
    batch_res = backfill_paths([jsonl_path])
    assert len(batch_res) == 1
    assert jsonl_path.read_bytes() == bytes_after_full


@pytest.mark.parametrize(
    "excluded_subdir",
    [
        "fullft_8b_cluster",
        "fullft_4b_cluster",
        "fullft_1_7b_cluster",
        "master_sft_v1v2",
        "opd_235b",
    ],
)
def test_backfill_refuses_excluded_gpu_directories(excluded_subdir: str) -> None:
    from kyc.bench.backfill_costs import backfill_jsonl_costs, backfill_paths

    repo_root = Path(__file__).resolve().parents[1]
    target = repo_root / "results" / "stage3" / excluded_subdir / "nonexistent_sentinel.jsonl"
    with pytest.raises(ValueError):
        backfill_jsonl_costs(target)
    with pytest.raises(ValueError):
        backfill_paths([target])
    assert not target.exists()


# ---------------------------------------------------------------------------
# Stage 2 Domain corpus tests
# ---------------------------------------------------------------------------


def test_domain_corpus_schema_topics_and_summary(tmp_path: Path) -> None:
    out_file = tmp_path / "kyc_domain_corpus.jsonl"
    records, summary = write_domain_corpus(out_path=out_file)

    assert out_file.is_file()
    summary_file = tmp_path / "kyc_domain_summary.json"
    assert summary_file.is_file()
    saved_summary = json.loads(summary_file.read_text(encoding="utf-8"))
    assert saved_summary == summary

    loaded = [json.loads(ln) for ln in out_file.read_text(encoding="utf-8").splitlines()]
    assert len(loaded) == len(records) == summary["total_records"]
    assert set(summary["topics_covered"]) == set(REQUIRED_TOPICS)

    doc_ids: set[str] = set()
    for rec in loaded:
        assert set(rec.keys()) == {"doc_id", "topic", "kind", "source_citation", "text"}
        assert rec["doc_id"] not in doc_ids
        doc_ids.add(rec["doc_id"])
        assert rec["topic"] in REQUIRED_TOPICS
        assert rec["kind"] in ALLOWED_KINDS
        assert len(rec["source_citation"].strip()) > 5
        assert len(rec["text"].strip()) > 100

    for topic in REQUIRED_TOPICS:
        topic_recs = [r for r in loaded if r["topic"] == topic]
        assert len(topic_recs) >= 4
        kinds = {r["kind"] for r in topic_recs}
        assert kinds == ALLOWED_KINDS


def test_domain_corpus_worked_mrz_examples_verify() -> None:
    by_id = {r["doc_id"]: r["text"] for r in build_domain_corpus()}

    # TD3 worked example (including '<' optional check-digit variant)
    td3_text = by_id["icao-9303-003"]
    l1 = re.search(r"Line 1: ([A-Z0-9<]{44})", td3_text).group(1)
    l2 = re.search(r"Line 2: ([A-Z0-9<]{44})", td3_text).group(1)
    l2_alt = re.search(r"alternate valid line 2: ([A-Z0-9<]{44})", td3_text).group(1)
    assert verify_mrz([l1, l2]).valid
    assert verify_mrz([l1, l2_alt]).valid

    # TD1 extended doc number worked example
    td1_text = by_id["icao-9303-004"]
    t1 = re.search(r"Line 1: ([A-Z0-9<]{30})", td1_text).group(1)
    t2 = re.search(r"Line 2: ([A-Z0-9<]{30})", td1_text).group(1)
    t3 = re.search(r"Line 3: ([A-Z0-9<]{30})", td1_text).group(1)
    res_td1 = verify_mrz([t1, t2, t3])
    assert res_td1.valid
    assert res_td1.fields["doc_number"] == "UTODOC991234"

    # TD2 OCR-B noise vs tampering worked example
    td2_text = by_id["icao-9303-005"]
    td2_clean = re.search(r"Clean TD2:\n  ([A-Z0-9<]{36})\n  ([A-Z0-9<]{36})", td2_text)
    td2_ocr_l2 = re.search(r"Scanned Line 2: ([A-Z0-9<]{36})", td2_text).group(1)
    assert verify_mrz([td2_clean.group(1), td2_clean.group(2)]).valid
    assert not verify_mrz([td2_clean.group(1), td2_ocr_l2]).valid
    ocr_res = analyze_ocr_vs_tampering(
        [td2_clean.group(1), td2_ocr_l2],
        viz_fields={"doc_number": "UTODOC202", "dob": "1990-11-05", "expiry": "2032-11-04", "nationality": "UTO"},
    )
    assert ocr_res["classification"] == "benign_ocr_noise"


def test_domain_corpus_zero_suspicious_real_pii_patterns() -> None:
    ssn_re = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    corpus_text = "\n".join(r["text"] for r in build_domain_corpus())
    assert not ssn_re.search(corpus_text)
    assert not email_re.search(corpus_text)
    # No real-world passport/card PAN sequences or obvious real phone numbers
    assert not re.search(r"\b\d{4}[-\s]\d{4}[-\s]\d{4}[-\s]\d{4}\b", corpus_text)
    assert not re.search(r"\+\d{1,3}[\s-]\d{3}[\s-]\d{3}[\s-]\d{4}", corpus_text)
