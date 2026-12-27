"""Pure-Python tests for parallel Modal benchmark & training orchestrators."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys

import pytest

from kyc.schema import KYCDecision, ModelPredictionRecord
from kyc.serve import modal_bench
from kyc.train import dapt_lora, grpo_rlvr, modal_train, sft_dpo

EXPECTED_MODEL_IDS = {
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-32B",
    "Qwen/Qwen3.5-2B",
    "Qwen/Qwen3.5-4B",
    "microsoft/Phi-4-mini-instruct",
    "mistralai/Ministral-3-3B-Instruct-2512",
    "google/gemma-4-E2B-it",
    "google/gemma-4-E4B-it",
    "Qwen/Qwen4-35B-A3B",
}


def _sample_valid_decision_json() -> str:
    """Strictly synthetic KYCDecision JSON payload for formatting tests."""
    decision = KYCDecision(
        identity={
            "verified": True,
            "fields": {
                "name": {"status": "consistent", "reason": "Synthetic applicant name matches VIZ and MRZ."},
                "date_of_birth": {"status": "consistent", "reason": "Synthetic DOB 1990-05-10 matches VIZ and MRZ."},
                "document_number": {"status": "consistent", "reason": "TESTDOC01 passes synthetic TD3 check digits."},
                "expiry": {"status": "consistent", "reason": "Expiry 2032-05-09 is valid past onboarding date."},
                "address": {"status": "consistent", "reason": "Utility bill dated 2026-02-15 matches submitted address."},
            },
        },
        screening=[],
        risk_tier={
            "tier": "low",
            "drivers": ["All synthetic identity checks passed with zero screening hits."],
        },
        required_actions=[],
        decision="approve",
        narrative=(
            "Synthetic Test-Applicant applied for a checking account on 2026-03-01. "
            "Identity document TESTDOC01 is unexpired (expires 2032-05-09) and consistent across VIZ and MRZ. "
            "Proof of address dated 2026-02-15 is within the 90-day recency window and matches the submitted address. "
            "Screening returned zero candidate hits across sanctions, PEP, and adverse media lists. "
            "The case is rated low risk and approved with no follow-up actions required."
        ),
    )
    return json.dumps(decision.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# modal_bench tests
# ---------------------------------------------------------------------------


def test_default_model_roster_and_permissive_licenses() -> None:
    specs = modal_bench.DEFAULT_MODAL_MODELS
    assert len(specs) == 11
    ids = {spec.model_id for spec in specs}
    assert ids == EXPECTED_MODEL_IDS

    for spec in specs:
        assert spec.license in {"Apache-2.0", "MIT"}, f"Non-permissive license on {spec.model_id}: {spec.license}"
        assert spec.gpu in modal_bench.MODAL_GPU_HOURLY_USD
        assert spec.parameters.strip() != ""
        assert spec.tensor_parallel_size >= 1
        assert spec.max_model_len >= 4096

    phi = next(s for s in specs if s.model_id == "microsoft/Phi-4-mini-instruct")
    assert phi.license == "MIT"
    assert phi.gpu == "L4"

    q32 = next(s for s in specs if s.model_id == "Qwen/Qwen3-32B")
    assert q32.gpu in {"H100", "A100-80GB"}

    q35_moe = next(s for s in specs if s.model_id == "Qwen/Qwen4-35B-A3B")
    assert q35_moe.gpu in {"H100", "A100-80GB"}
    assert "35B-A3B" in q35_moe.parameters


def test_auth_token_warnings_in_docstrings() -> None:
    for mod in (modal_bench, modal_train):
        doc = mod.__doc__ or ""
        assert "ak-" in doc and "as-" in doc
        assert "wk-" in doc and "ws-" in doc
        assert "API Token" in doc


def test_gpu_sizing_logic() -> None:
    assert modal_bench.recommend_gpu_for_model("Qwen/Qwen3-1.7B") == ("L4", 1)
    assert modal_bench.recommend_gpu_for_model("Qwen/Qwen3-4B") == ("L4", 1)
    assert modal_bench.recommend_gpu_for_model("Qwen/Qwen3-8B") == ("A10G", 1)
    assert modal_bench.recommend_gpu_for_model("google/gemma-4-E2B-it") == ("L4", 1)
    assert modal_bench.recommend_gpu_for_model("google/gemma-4-E4B-it") == ("A10G", 1)
    assert modal_bench.recommend_gpu_for_model("Qwen/Qwen3-32B") == ("A100-80GB", 1)
    assert modal_bench.recommend_gpu_for_model("example/Custom-3B-Instruct") == ("L4", 1)
    assert modal_bench.recommend_gpu_for_model("example/Custom-7B-Instruct") == ("A10G", 1)
    assert modal_bench.recommend_gpu_for_model("example/Custom-14B-Instruct") == ("L40S", 1)
    assert modal_bench.recommend_gpu_for_model("example/Custom-32B-Instruct") == ("A100-80GB", 1)
    assert modal_bench.recommend_gpu_for_model("example/Custom-70B-Instruct") == ("H100:2", 2)
    assert modal_bench.recommend_gpu_for_model("example/Custom-120B", params_hint_b=120.0) == ("H100:4", 4)


def test_parse_gpu_spec_and_cost_estimator() -> None:
    assert modal_bench.parse_gpu_spec("l4") == ("L4", 1)
    assert modal_bench.parse_gpu_spec("a100-80gb:2") == ("A100-80GB", 2)
    assert modal_bench.parse_gpu_spec("H100:4") == ("H100", 4)

    # 1 hour on L4 == hourly rate
    l4_rate = modal_bench.MODAL_GPU_HOURLY_USD["L4"]
    assert modal_bench.estimate_gpu_cost_usd("L4", 3600.0) == pytest.approx(l4_rate)
    # 30 minutes on 2x H100 == H100 rate
    h100_rate = modal_bench.MODAL_GPU_HOURLY_USD["H100"]
    assert modal_bench.estimate_gpu_cost_usd("H100:2", 1800.0) == pytest.approx(h100_rate)
    # Clamping negative runtime to 0
    assert modal_bench.estimate_gpu_cost_usd("L4", -10.0) == 0.0
    # Explicit gpu_count override
    assert modal_bench.estimate_gpu_cost_usd("A10G", 3600.0, gpu_count=3) == pytest.approx(
        3 * modal_bench.MODAL_GPU_HOURLY_USD["A10G"]
    )
    with pytest.raises(ValueError, match="Unknown Modal GPU type"):
        modal_bench.estimate_gpu_cost_usd("NONEXISTENT_GPU", 60.0)
    with pytest.raises(ValueError, match="GPU count"):
        modal_bench.parse_gpu_spec("H100:0")


def test_vllm_engine_and_sampling_params_no_deprecated_flags() -> None:
    spec = modal_bench.ModalModelSpec(
        model_id="Qwen/Qwen3-32B",
        gpu="H100:2",
        parameters="32B",
        license="Apache-2.0",
        max_model_len=8192,
        tensor_parallel_size=2,
    )
    engine_kwargs = modal_bench.build_vllm_engine_kwargs(spec)
    assert engine_kwargs["model"] == "Qwen/Qwen3-32B"
    assert engine_kwargs["enable_prefix_caching"] is True
    assert engine_kwargs["gpu_memory_utilization"] == pytest.approx(0.92)
    assert engine_kwargs["tensor_parallel_size"] == 2
    assert engine_kwargs["max_model_len"] == 8192
    assert "guided_decoding_backend" not in engine_kwargs
    assert "guided_json" not in engine_kwargs

    sp_struct = modal_bench.build_sampling_params_kwargs(
        temperature=0.0, max_tokens=1536, use_structured_outputs=True
    )
    assert "structured_outputs" in sp_struct
    assert "json" in sp_struct["structured_outputs"]
    assert "guided_json" not in sp_struct
    assert sp_struct["max_tokens"] == 1536

    sp_think = modal_bench.build_sampling_params_kwargs(
        temperature=0.6, max_tokens=2048, use_structured_outputs=False
    )
    assert "structured_outputs" not in sp_think
    assert "guided_json" not in sp_think
    assert sp_think["top_p"] == pytest.approx(0.95)


def test_format_prediction_record_valid_think_and_invalid() -> None:
    valid_json = _sample_valid_decision_json()
    raw_with_think = f"<think>\n1. Hygiene clean.\n2. Identity valid.\n</think>\n{valid_json}"
    rec = modal_bench.format_prediction_record(
        case_id="CASE-SYNTH-001",
        model_id="Qwen/Qwen3-4B",
        raw_response=raw_with_think,
        prompt_mode="checklist_reasoning",
        stage="baseline",
        parameters="4B",
        latency_ms=421.5,
        input_tokens=1100,
        output_tokens=320,
        cost_usd=0.00042,
    )
    assert isinstance(rec, ModelPredictionRecord)
    assert rec.schema_valid is True
    assert rec.parsed_output is not None
    assert rec.parsed_output["decision"] == "approve"
    assert rec.reasoning_trace is not None
    assert "Hygiene clean" in rec.reasoning_trace
    assert rec.latency_ms == pytest.approx(421.5)
    assert rec.input_tokens == 1100
    assert rec.output_tokens == 320
    assert rec.cost_usd == pytest.approx(0.00042)
    assert rec.parameters == "4B"
    assert rec.error is None

    bad = modal_bench.format_prediction_record(
        case_id="CASE-SYNTH-002",
        model_id="Qwen/Qwen3-1.7B",
        raw_response="Not JSON at all",
        prompt_mode="best_prompt",
        latency_ms=100.0,
        input_tokens=800,
        output_tokens=12,
        cost_usd=0.0001,
    )
    assert bad.schema_valid is False
    assert bad.parsed_output is None
    assert bad.error is not None


def test_resolve_model_specs_custom_and_gpu_override() -> None:
    specs = modal_bench.resolve_model_specs(
        ["Qwen/Qwen3-4B", "example/Synth-12B-IT"],
        gpu_override="H100:2",
        max_model_len_override=4096,
    )
    assert len(specs) == 2
    for spec in specs:
        assert spec.gpu == "H100:2"
        assert spec.tensor_parallel_size == 2
        assert spec.max_model_len == 4096


def test_resolve_model_specs_volume_checkpoint_override_and_stage_filenames() -> None:
    ckpt_path = "/vol/kyc/outputs/stage2_dapt_lora/merged"
    specs = modal_bench.resolve_model_specs([f"Qwen/Qwen3-4B={ckpt_path}"])
    assert len(specs) == 1
    spec = specs[0]
    assert spec.model_id == "Qwen/Qwen3-4B"
    assert spec.model_path == ckpt_path
    assert spec.load_target == ckpt_path
    assert spec.parameters == "4B"
    assert spec.license == "Apache-2.0"
    assert spec.supports_thinking is True
    assert spec.slug == "Qwen__Qwen3-4B"

    spec_dict = spec.to_dict()
    assert spec_dict["model_id"] == "Qwen/Qwen3-4B"
    assert spec_dict["model_path"] == ckpt_path
    assert spec_dict["load_target"] == ckpt_path

    engine_kwargs = modal_bench.build_vllm_engine_kwargs(spec)
    assert engine_kwargs["model"] == ckpt_path

    with pytest.raises(ValueError, match="Invalid model=path"):
        modal_bench.resolve_model_specs(["Qwen/Qwen3-4B="])
    with pytest.raises(ValueError, match="Invalid model=path"):
        modal_bench.resolve_model_specs(["=/vol/kyc/outputs/x/merged"])

    # Baseline keeps backward-compatible filename; non-baseline stages include stage tag.
    from pathlib import Path

    base_plan = modal_bench.build_bench_plan(
        specs,
        eval_cases_path=Path("data/eval/eval_cases.jsonl"),
        out_dir=Path("results/modal_bench"),
        prompt_mode="best_prompt",
        stage="baseline",
    )
    s2_plan = modal_bench.build_bench_plan(
        specs,
        eval_cases_path=Path("data/eval/eval_cases.jsonl"),
        out_dir=Path("results/stage2"),
        prompt_mode="best_prompt",
        stage="stage2_dapt",
    )
    assert base_plan["models"][0]["out_path"].endswith("Qwen__Qwen3-4B__best_prompt.jsonl")
    assert base_plan["models"][0]["volume_out_path"].endswith("bench_outputs/Qwen__Qwen3-4B__best_prompt.jsonl")
    assert s2_plan["models"][0]["out_path"].endswith("Qwen__Qwen3-4B__stage2_dapt__best_prompt.jsonl")
    assert s2_plan["models"][0]["volume_out_path"].endswith(
        "bench_outputs/Qwen__Qwen3-4B__stage2_dapt__best_prompt.jsonl"
    )
    assert base_plan["models"][0]["volume_out_path"] != s2_plan["models"][0]["volume_out_path"]
    assert s2_plan["models"][0]["engine_kwargs"]["model"] == ckpt_path


def test_modal_bench_cli_check_config_and_dry_run() -> None:
    for flag in ("--check-config", "--dry-run"):
        proc = subprocess.run(
            [sys.executable, "-m", "kyc.serve.modal_bench", flag, "--prompt-mode", "best_prompt"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["num_models"] == 11
        assert payload["all_default_licenses_permissive"] is True
        assert payload["use_structured_outputs"] is True
        assert payload["fanout_strategy"] == "spawn"
        assert payload["volume_name"] == "kyc-take-home-vol"
        assert "guided_json" not in proc.stdout
        assert "--guided-decoding-backend" not in proc.stdout

    # Checklist reasoning disables structured outputs automatically so <think> isn't blocked.
    proc_think = subprocess.run(
        [
            sys.executable,
            "-m",
            "kyc.serve.modal_bench",
            "--check-config",
            "--models",
            "Qwen/Qwen3-4B,microsoft/Phi-4-mini-instruct",
            "--prompt-mode",
            "checklist_reasoning",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_think.returncode == 0, proc_think.stderr
    think_plan = json.loads(proc_think.stdout)
    assert think_plan["num_models"] == 2
    assert think_plan["use_structured_outputs"] is False


# ---------------------------------------------------------------------------
# modal_train tests
# ---------------------------------------------------------------------------


def test_modal_train_volume_constants_and_matrix_plan() -> None:
    assert modal_train.VOLUME_NAME == "kyc-take-home-vol"
    assert modal_train.VOLUME_MOUNT == "/vol/kyc"

    jobs = modal_train.build_experiment_matrix(base_model="Qwen/Qwen3-4B")
    ids = {j.job_id for j in jobs}
    assert ids == {
        "stage2_dapt_lora",
        "stage3_sft_lora",
        "stage3_sft_full",
        "stage3_dpo_lora",
        "stage4_grpo_direct_rl",
        "stage4_grpo_warm_start_rl",
    }

    waves = modal_train.group_jobs_into_waves(jobs)
    assert len(waves) == 2
    wave0_ids = {j.job_id for j in waves[0]}
    wave1_ids = {j.job_id for j in waves[1]}
    assert wave0_ids == {
        "stage2_dapt_lora",
        "stage3_sft_lora",
        "stage3_sft_full",
        "stage4_grpo_direct_rl",
    }
    assert wave1_ids == {"stage3_dpo_lora", "stage4_grpo_warm_start_rl"}

    # Verify Direct RL omits --init-model-path while Warm-Start RL passes it.
    # DPO loads stage3_sft_lora/merged as --base-model (no --adapter-path) so pi_ref == pi_SFT.
    by_id = {j.job_id: j for j in jobs}
    assert "--init-model-path" not in by_id["stage4_grpo_direct_rl"].build_cli_command()
    assert "--init-model-path" in by_id["stage4_grpo_warm_start_rl"].build_cli_command()
    dpo_cmd = by_id["stage3_dpo_lora"].build_cli_command()
    assert "--adapter-path" not in dpo_cmd
    assert "/vol/kyc/outputs/stage3_sft_lora/merged" in dpo_cmd

    # Verify every generated CLI command parses cleanly with the real stage parsers.
    for job in jobs:
        cmd = job.build_cli_command()
        cli_args = cmd[3:]  # strip python3 -m <module>
        if job.stage == "dapt":
            dapt_lora.build_arg_parser().parse_args(cli_args)
        elif job.stage in {"sft", "dpo"}:
            sft_dpo.build_arg_parser().parse_args(cli_args)
        elif job.stage == "grpo":
            grpo_rlvr.build_arg_parser().parse_args(cli_args)

    plan = modal_train.build_train_plan(jobs)
    assert plan["num_jobs"] == 6
    assert plan["num_waves"] == 2
    assert plan["volume_name"] == "kyc-take-home-vol"
    assert plan["estimated_parallel_minutes"] < plan["estimated_serial_minutes"]
    assert plan["estimated_total_gpu_cost_usd"] > 0.0


def test_group_jobs_into_waves_validation_errors() -> None:
    base_kwargs = dict(
        stage="sft",
        mode="lora",
        branch="b",
        base_model="Qwen/Qwen3-4B",
        data_path="/vol/kyc/data/x.jsonl",
        out_dir="/vol/kyc/outputs/x",
        gpu="A100-80GB",
    )
    # Unknown dependency
    with pytest.raises(ValueError, match="unknown job"):
        modal_train.group_jobs_into_waves(
            [modal_train.TrainingJobSpec(job_id="a", depends_on=("missing",), **base_kwargs)]
        )
    # Cycle
    with pytest.raises(ValueError, match="cycle"):
        modal_train.group_jobs_into_waves(
            [
                modal_train.TrainingJobSpec(job_id="a", depends_on=("b",), **base_kwargs),
                modal_train.TrainingJobSpec(job_id="b", depends_on=("a",), **base_kwargs),
            ]
        )
    # Duplicate job ID
    with pytest.raises(ValueError, match="Duplicate"):
        modal_train.group_jobs_into_waves(
            [
                modal_train.TrainingJobSpec(job_id="a", **base_kwargs),
                modal_train.TrainingJobSpec(job_id="a", **base_kwargs),
            ]
        )


def test_launch_experiment_matrix_concurrent_waves_and_dry_run() -> None:
    jobs = modal_train.build_experiment_matrix(base_model="Qwen/Qwen3-4B")

    # Dry-run mode succeeds without Modal.
    dry_res = asyncio.run(modal_train.launch_experiment_matrix(jobs, dry_run=True))
    assert dry_res["dry_run"] is True
    assert dry_res["num_waves"] == 2
    assert len(dry_res["jobs"]) == 6
    assert all(entry["status"] == "dry_run" for entry in dry_res["jobs"].values())

    # Async mock launcher verifies concurrent execution inside Wave 0 and barrier before Wave 1.
    events: list[tuple[str, str]] = []
    wave0_active = 0
    max_wave0_concurrency = 0

    async def fake_launcher(job: modal_train.TrainingJobSpec) -> dict:
        nonlocal wave0_active, max_wave0_concurrency
        events.append(("start", job.job_id))
        if not job.depends_on:
            wave0_active += 1
            max_wave0_concurrency = max(max_wave0_concurrency, wave0_active)
            await asyncio.sleep(0.02)
            wave0_active -= 1
        else:
            await asyncio.sleep(0.01)
        events.append(("end", job.job_id))
        return {"job_id": job.job_id, "status": "completed", "meta_path": job.meta_path}

    res = asyncio.run(modal_train.launch_experiment_matrix(jobs, launcher_fn=fake_launcher))
    assert res["dry_run"] is False
    assert max_wave0_concurrency == 4
    assert len(res["jobs"]) == 6

    # Every Wave 0 job must end before any Wave 1 job starts.
    wave0_end_indices = [
        idx for idx, (kind, jid) in enumerate(events)
        if kind == "end" and jid in {"stage2_dapt_lora", "stage3_sft_lora", "stage3_sft_full", "stage4_grpo_direct_rl"}
    ]
    wave1_start_indices = [
        idx for idx, (kind, jid) in enumerate(events)
        if kind == "start" and jid in {"stage3_dpo_lora", "stage4_grpo_warm_start_rl"}
    ]
    assert max(wave0_end_indices) < min(wave1_start_indices)


def test_modal_train_cli_check_config_and_dry_run() -> None:
    for flag in ("--check-config", "--dry-run"):
        proc = subprocess.run(
            [sys.executable, "-m", "kyc.train.modal_train", flag, "--base-model", "Qwen/Qwen3-4B"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, proc.stderr
        payload = json.loads(proc.stdout)
        assert payload["volume_name"] == "kyc-take-home-vol"
        assert payload["volume_mount"] == "/vol/kyc"
        assert payload["num_jobs"] == 6
        assert payload["num_waves"] == 2

    # Filtered subset without full FT or DPO.
    proc_filtered = subprocess.run(
        [
            sys.executable,
            "-m",
            "kyc.train.modal_train",
            "--check-config",
            "--no-full-ft",
            "--no-dpo",
            "--require-think",
            "--num-generations",
            "4",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_filtered.returncode == 0, proc_filtered.stderr
    filtered = json.loads(proc_filtered.stdout)
    assert filtered["num_jobs"] == 4
    job_ids = {
        j["job_id"] for w in filtered["waves"] for j in w["jobs"]
    }
    assert job_ids == {
        "stage2_dapt_lora",
        "stage3_sft_lora",
        "stage4_grpo_direct_rl",
        "stage4_grpo_warm_start_rl",
    }

    # Verify GRPO -> EAOR-DPO ordering & CLI overrides propagate cleanly.
    proc_chain = subprocess.run(
        [
            sys.executable,
            "-m",
            "kyc.train.modal_train",
            "--check-config",
            "--dpo-after-grpo",
            "--no-full-ft",
            "--grpo-lr", "3e-6",
            "--grpo-beta", "0.0",
            "--grpo-temperature", "0.8",
            "--grpo-loss-type", "dapo",
            "--grpo-use-vllm",
            "--dpo-rpo-alpha", "0.4",
            "--sft-init-model", "/vol/kyc/outputs/dapt_v2/merged",
            "--sft-epochs", "3",
            "--sft-lr", "5e-5",
            "--sft-data", "/vol/kyc/data/sft_v2.jsonl",
            "--dpo-data", "/vol/kyc/data/eaor_dpo.jsonl",
            "--grpo-data", "/vol/kyc/data/grpo_v2.jsonl",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_chain.returncode == 0, proc_chain.stderr
    chain = json.loads(proc_chain.stdout)
    assert chain["num_waves"] == 3
    all_jobs = {j["job_id"]: j for w in chain["waves"] for j in w["jobs"]}
    assert all_jobs["stage3_sft_lora"]["base_model"] == "/vol/kyc/outputs/dapt_v2/merged"
    assert all_jobs["stage3_sft_lora"]["data_path"] == "/vol/kyc/data/sft_v2.jsonl"
    assert "--epochs" in all_jobs["stage3_sft_lora"]["command"]
    assert "3.0" in all_jobs["stage3_sft_lora"]["command"]
    assert "--loss-type" in all_jobs["stage4_grpo_warm_start_rl"]["command"]
    assert "dapo" in all_jobs["stage4_grpo_warm_start_rl"]["command"]
    assert "--use-vllm-colocate" in all_jobs["stage4_grpo_warm_start_rl"]["command"]
    assert all_jobs["stage3_dpo_lora"]["depends_on"] == ["stage4_grpo_warm_start_rl"]
    assert all_jobs["stage3_dpo_lora"]["base_model"] == "/vol/kyc/outputs/stage4_grpo_warm_start_rl/merged"
    assert all_jobs["stage3_dpo_lora"]["data_path"] == "/vol/kyc/data/eaor_dpo.jsonl"
    assert "--rpo-alpha" in all_jobs["stage3_dpo_lora"]["command"]
    assert "0.4" in all_jobs["stage3_dpo_lora"]["command"]

    # Verify --sft-resume / --grpo-resume pass-through and detach=True in launchers.
    proc_resume = subprocess.run(
        [
            sys.executable,
            "-m",
            "kyc.train.modal_train",
            "--check-config",
            "--stages", "sft,grpo",
            "--sft-resume", "auto",
            "--grpo-resume", "auto",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc_resume.returncode == 0, proc_resume.stderr
    res_plan = json.loads(proc_resume.stdout)
    res_jobs = {j["job_id"]: j for w in res_plan["waves"] for j in w["jobs"]}
    for jid in ("stage3_sft_lora", "stage3_sft_full", "stage4_grpo_direct_rl", "stage4_grpo_warm_start_rl"):
        cmd = res_jobs[jid]["command"]
        idx = cmd.index("--resume-from-checkpoint")
        assert cmd[idx + 1] == "auto"

    from pathlib import Path

    train_src = Path(modal_train.__file__).read_text(encoding="utf-8")
    assert "with app.run(detach=True):" in train_src
    from kyc.train import modal_opd

    opd_src = Path(modal_opd.__file__).read_text(encoding="utf-8")
    assert opd_src.count("with app.run(detach=True):") == 3
    assert "with app.run():" not in opd_src


def test_modal_train_dapt_and_grpo_eval_cases_overrides() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "kyc.train.modal_train",
            "--check-config",
            "--stages",
            "dapt,grpo",
            "--dapt-data",
            "/vol/kyc/data/distill_v2/dapt_sft_v2.jsonl",
            "--dapt-lr",
            "3e-5",
            "--dapt-epochs",
            "2.5",
            "--dapt-lora-r",
            "64",
            "--dapt-lora-alpha",
            "128",
            "--grpo-eval-cases",
            "/vol/kyc/data/train_v2/train_v2_cases.jsonl",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    jobs = {j["job_id"]: j for w in plan["waves"] for j in w["jobs"]}

    dapt_job = jobs["stage2_dapt_lora"]
    dapt_cmd = dapt_job["command"]
    assert dapt_job["data_path"] == "/vol/kyc/data/distill_v2/dapt_sft_v2.jsonl"
    assert dapt_cmd[dapt_cmd.index("--data") + 1] == "/vol/kyc/data/distill_v2/dapt_sft_v2.jsonl"
    assert dapt_cmd[dapt_cmd.index("--lr") + 1] == "3e-05"
    assert dapt_cmd[dapt_cmd.index("--epochs") + 1] == "2.5"
    assert dapt_cmd[dapt_cmd.index("--lora-r") + 1] == "64"
    assert dapt_cmd[dapt_cmd.index("--lora-alpha") + 1] == "128"
    dapt_lora.build_arg_parser().parse_args(dapt_cmd[3:])

    for jid in ("stage4_grpo_direct_rl", "stage4_grpo_warm_start_rl"):
        grpo_job = jobs[jid]
        grpo_cmd = grpo_job["command"]
        assert grpo_job["eval_cases_path"] == "/vol/kyc/data/train_v2/train_v2_cases.jsonl"
        assert grpo_cmd[grpo_cmd.index("--eval-cases") + 1] == "/vol/kyc/data/train_v2/train_v2_cases.jsonl"
        grpo_rlvr.build_arg_parser().parse_args(grpo_cmd[3:])


def test_modal_train_multigpu_ddp_torchrun_and_batch_overrides() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "kyc.train.modal_train",
            "--check-config",
            "--dapt-mode",
            "full",
            "--gpu-full",
            "H200:4",
            "--gpu-grpo",
            "H200:4",
            "--sft-batch-size",
            "4",
            "--sft-grad-accum",
            "2",
            "--dpo-batch-size",
            "2",
            "--dpo-grad-accum",
            "4",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    plan = json.loads(proc.stdout)
    jobs = {j["job_id"]: j for w in plan["waves"] for j in w["jobs"]}

    # Full-FT DAPT uses gpu_full="H200:4", torchrun x4, --mode full, and no --merge.
    dapt_job = jobs["stage2_dapt_lora"]
    dapt_cmd = dapt_job["command"]
    assert dapt_job["gpu"] == "H200:4"
    assert dapt_job["mode"] == "full"
    assert dapt_job["merge"] is False
    assert dapt_cmd[:5] == [
        "torchrun",
        "--standalone",
        "--nproc_per_node=4",
        "-m",
        "kyc.train.dapt_lora",
    ]
    assert dapt_cmd[dapt_cmd.index("--mode") + 1] == "full"
    assert "--merge" not in dapt_cmd
    dapt_lora.build_arg_parser().parse_args(dapt_cmd[5:])

    # Full-FT SFT uses gpu_full="H200:4", torchrun x4, --mode full, no --merge, and batch/accum overrides.
    sft_full_job = jobs["stage3_sft_full"]
    sft_full_cmd = sft_full_job["command"]
    assert sft_full_job["gpu"] == "H200:4"
    assert sft_full_job["merge"] is False
    assert sft_full_cmd[:5] == [
        "torchrun",
        "--standalone",
        "--nproc_per_node=4",
        "-m",
        "kyc.train.sft_dpo",
    ]
    assert sft_full_cmd[sft_full_cmd.index("--mode") + 1] == "full"
    assert "--merge" not in sft_full_cmd
    assert sft_full_cmd[sft_full_cmd.index("--batch-size") + 1] == "4"
    assert sft_full_cmd[sft_full_cmd.index("--grad-accum") + 1] == "2"
    sft_dpo.build_arg_parser().parse_args(sft_full_cmd[5:])

    # Single-GPU SFT LoRA stays on python3 -m and still receives batch/accum overrides.
    sft_lora_cmd = jobs["stage3_sft_lora"]["command"]
    assert sft_lora_cmd[:3] == ["python3", "-m", "kyc.train.sft_dpo"]
    assert sft_lora_cmd[sft_lora_cmd.index("--batch-size") + 1] == "4"
    assert sft_lora_cmd[sft_lora_cmd.index("--grad-accum") + 1] == "2"
    sft_dpo.build_arg_parser().parse_args(sft_lora_cmd[3:])

    # DPO receives --batch-size and --grad-accum overrides (and torchrun when multi-GPU).
    dpo_cmd = jobs["stage3_dpo_lora"]["command"]
    assert dpo_cmd[:3] == ["python3", "-m", "kyc.train.sft_dpo"]
    assert dpo_cmd[dpo_cmd.index("--batch-size") + 1] == "2"
    assert dpo_cmd[dpo_cmd.index("--grad-accum") + 1] == "4"
    sft_dpo.build_arg_parser().parse_args(dpo_cmd[3:])

    # GRPO does not switch to torchrun even when gpu_count > 1.
    grpo_cmd = jobs["stage4_grpo_direct_rl"]["command"]
    assert grpo_cmd[:3] == ["python3", "-m", "kyc.train.grpo_rlvr"]

    # Direct build_experiment_matrix check for multi-GPU DPO torchrun.
    dpo_multi = modal_train.build_experiment_matrix(
        stages=("dpo",),
        gpu_lora="H200:2",
    )[0]
    assert dpo_multi.build_cli_command()[:5] == [
        "torchrun",
        "--standalone",
        "--nproc_per_node=2",
        "-m",
        "kyc.train.sft_dpo",
    ]
