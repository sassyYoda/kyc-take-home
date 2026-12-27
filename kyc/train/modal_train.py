"""Parallel Modal A100/H100 training orchestrator for Stages 2-4 KYC pipelines.

Backed by a persistent ``modal.Volume("kyc-take-home-vol")`` mounted at ``/vol/kyc``.
Submits Stage 2 (``dapt_lora.py``), Stage 3 (``sft_dpo.py`` — LoRA & Full FT, plus
optional DPO), and Stage 4 (``grpo_rlvr.py`` — Direct RL vs Warm-Start RL ablations)
concurrently via Modal ``.spawn()`` in dependency waves so independent branches train
in parallel while dependent runs (e.g. DPO and Warm-Start RL) automatically wait for
upstream checkpoints and ``train_meta.json`` to commit to the volume.

Deployment & authentication note:
    Running on Modal requires a Modal **API Token** (``ak-`` / ``as-``),
    NOT a Proxy Token (``wk-`` / ``ws-``).

All experiment matrix builders, wave planners, and async fan-out helpers are
importable and testable locally without ``modal`` installed.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from kyc.serve.modal_bench import estimate_gpu_cost_usd, gpu_hourly_rate_usd, parse_gpu_spec

APP_NAME: Final[str] = "kyc-parallel-train"
VOLUME_NAME: Final[str] = "kyc-take-home-vol"
VOLUME_MOUNT: Final[str] = "/vol/kyc"

SUPPORTED_STAGES: Final[tuple[str, ...]] = ("dapt", "sft", "dpo", "grpo")

TRAIN_GPU_HOURLY_USD: Final[dict[str, float]] = {
    "B200": 6.25,
}


def train_gpu_hourly_rate_usd(gpu_spec: str) -> float:
    """Return estimated hourly USD rate including training GPUs like B200 / B200:2."""
    gpu_type, count = parse_gpu_spec(gpu_spec)
    if gpu_type in TRAIN_GPU_HOURLY_USD:
        return TRAIN_GPU_HOURLY_USD[gpu_type] * count
    return gpu_hourly_rate_usd(gpu_spec)


def train_estimate_gpu_cost_usd(gpu_spec: str, runtime_seconds: float) -> float:
    return round((max(0.0, runtime_seconds) / 3600.0) * train_gpu_hourly_rate_usd(gpu_spec), 6)

JobLauncher = Callable[["TrainingJobSpec"], dict[str, Any] | Awaitable[dict[str, Any]]]


@dataclass(frozen=True)
class TrainingJobSpec:
    """Declarative specification for one Stage 2-4 training job on Modal."""

    job_id: str
    stage: Literal["dapt", "sft", "dpo", "grpo"]
    mode: Literal["lora", "full"]
    branch: str
    base_model: str
    data_path: str
    out_dir: str
    gpu: str
    depends_on: tuple[str, ...] = ()
    adapter_or_init_path: str | None = None
    eval_cases_path: str | None = None
    reward_preset: str = "full"
    require_think: bool = False
    num_generations: int = 8
    seed: int = 42
    bf16: bool = True
    merge: bool = True
    estimated_runtime_min: float = 20.0
    extra_args: tuple[str, ...] = ()

    @property
    def module_name(self) -> str:
        if self.stage == "dapt":
            return "kyc.train.dapt_lora"
        if self.stage in {"sft", "dpo"}:
            return "kyc.train.sft_dpo"
        if self.stage == "grpo":
            return "kyc.train.grpo_rlvr"
        raise ValueError(f"Unsupported stage {self.stage!r}.")

    @property
    def meta_path(self) -> str:
        return f"{self.out_dir.rstrip('/')}/train_meta.json"

    def estimated_cost_usd(self) -> float:
        return train_estimate_gpu_cost_usd(self.gpu, self.estimated_runtime_min * 60.0)

    def build_cli_command(self) -> list[str]:
        """Build the exact ``python3 -m ...`` (or ``torchrun`` for multi-GPU DDP) command."""
        hourly_usd = round(train_gpu_hourly_rate_usd(self.gpu), 4)
        _, gpu_count = parse_gpu_spec(self.gpu)
        if gpu_count > 1 and self.stage in {"dapt", "sft", "dpo"}:
            launcher = [
                "torchrun",
                "--standalone",
                f"--nproc_per_node={gpu_count}",
                "-m",
                self.module_name,
            ]
        else:
            launcher = ["python3", "-m", self.module_name]
        cmd = [
            *launcher,
            "--base-model",
            self.base_model,
            "--data",
            self.data_path,
            "--out-dir",
            self.out_dir,
            "--mode",
            self.mode,
            "--gpu-hourly-usd",
            str(hourly_usd),
            "--seed",
            str(self.seed),
        ]
        if self.bf16:
            cmd.append("--bf16")
        if self.mode == "lora" and self.merge:
            cmd.append("--merge")

        if self.stage in {"sft", "dpo"}:
            cmd.extend(["--task", self.stage])
            if self.require_think:
                cmd.append("--require-think")
            if self.adapter_or_init_path:
                cmd.extend(["--adapter-path", self.adapter_or_init_path])
        elif self.stage == "grpo":
            cmd.extend(
                [
                    "--reward-preset",
                    self.reward_preset,
                    "--num-generations",
                    str(self.num_generations),
                ]
            )
            if self.require_think:
                cmd.append("--require-think")
            if self.adapter_or_init_path:
                cmd.extend(["--init-model-path", self.adapter_or_init_path])
            if self.eval_cases_path:
                cmd.extend(["--eval-cases", self.eval_cases_path])

        if self.extra_args:
            cmd.extend(self.extra_args)
        return cmd

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "stage": self.stage,
            "module": self.module_name,
            "mode": self.mode,
            "branch": self.branch,
            "base_model": self.base_model,
            "data_path": self.data_path,
            "out_dir": self.out_dir,
            "meta_path": self.meta_path,
            "gpu": self.gpu,
            "gpu_hourly_usd": round(train_gpu_hourly_rate_usd(self.gpu), 4),
            "depends_on": list(self.depends_on),
            "adapter_or_init_path": self.adapter_or_init_path,
            "eval_cases_path": self.eval_cases_path,
            "reward_preset": self.reward_preset if self.stage == "grpo" else None,
            "require_think": self.require_think if self.stage in {"sft", "dpo", "grpo"} else None,
            "num_generations": self.num_generations if self.stage == "grpo" else None,
            "seed": self.seed,
            "bf16": self.bf16,
            "merge": self.merge,
            "estimated_runtime_min": self.estimated_runtime_min,
            "estimated_cost_usd": self.estimated_cost_usd(),
            "command": self.build_cli_command(),
        }


def build_experiment_matrix(
    *,
    base_model: str = "Qwen/Qwen3-4B",
    volume_root: str = VOLUME_MOUNT,
    out_subdir: str | None = None,
    stages: Sequence[str] | None = None,
    job_ids: Sequence[str] | None = None,
    include_full_ft: bool = True,
    include_dpo: bool = True,
    dpo_after_grpo: bool = False,
    dapt_mode: Literal["lora", "full"] = "lora",
    gpu_lora: str = "A100-80GB",
    gpu_full: str = "H100",
    gpu_grpo: str = "H100",
    reward_preset: str = "full",
    require_think: bool = False,
    sft_require_think: bool | None = None,
    dpo_require_think: bool | None = None,
    num_generations: int = 8,
    dapt_data: str | None = None,
    sft_data: str | None = None,
    dpo_data: str | None = None,
    grpo_data: str | None = None,
    grpo_eval_cases: str | None = None,
    sft_init_model: str | None = None,
    dpo_init_model: str | None = None,
    grpo_init_model: str | None = None,
    use_vllm_colocate: bool = False,
    sft_extra_args: Sequence[str] = (),
    dpo_extra_args: Sequence[str] = (),
    grpo_extra_args: Sequence[str] = (),
    dapt_extra_args: Sequence[str] = (),
    seed: int = 42,
) -> list[TrainingJobSpec]:
    """Build the default Stages 2-4 parallel ablation matrix on the Modal volume."""
    root = volume_root.rstrip("/")
    data_root = f"{root}/data"
    clean_subdir = out_subdir.strip("/ ") if out_subdir else ""
    out_root = f"{root}/outputs/{clean_subdir}" if clean_subdir else f"{root}/outputs"

    selected_stages = (
        frozenset(s.strip().lower() for s in stages if s.strip())
        if stages
        else frozenset(SUPPORTED_STAGES)
    )
    unknown = selected_stages - set(SUPPORTED_STAGES)
    if unknown:
        raise ValueError(
            f"Unsupported stages {sorted(unknown)}; expected subset of {SUPPORTED_STAGES}."
        )
    if num_generations not in {4, 6, 8}:
        raise ValueError(f"num_generations must be 4, 6, or 8, got {num_generations}.")
    if reward_preset not in {"full", "strict_binary", "hillclimb"}:
        raise ValueError(
            f"reward_preset must be 'full', 'strict_binary', or 'hillclimb', got {reward_preset!r}."
        )

    resolved_sft_require_think = (
        bool(require_think) if sft_require_think is None else bool(sft_require_think)
    )
    resolved_dpo_require_think = (
        bool(require_think) if dpo_require_think is None else bool(dpo_require_think)
    )

    # Validate GPU specs up front so misconfigurations fail locally before spawning.
    train_gpu_hourly_rate_usd(gpu_lora)
    train_gpu_hourly_rate_usd(gpu_full)
    train_gpu_hourly_rate_usd(gpu_grpo)

    all_jobs: list[TrainingJobSpec] = []

    resolved_dapt_data = dapt_data or f"{data_root}/dapt_sft.jsonl"
    resolved_sft_data = sft_data or f"{data_root}/sft_distill.jsonl"
    resolved_dpo_data = dpo_data or f"{data_root}/dpo_pairs.jsonl"
    resolved_grpo_data = grpo_data or f"{data_root}/grpo_prompts.jsonl"
    resolved_grpo_eval_cases = grpo_eval_cases or f"{data_root}/train_cases.jsonl"
    sft_base_model = sft_init_model or base_model

    # Stage 2: DAPT (LoRA or Full FT)
    if "dapt" in selected_stages:
        all_jobs.append(
            TrainingJobSpec(
                job_id="stage2_dapt_lora",
                stage="dapt",
                mode=dapt_mode,
                branch="dapt_lora",
                base_model=base_model,
                data_path=resolved_dapt_data,
                out_dir=f"{out_root}/stage2_dapt_lora",
                gpu=gpu_full if dapt_mode == "full" else gpu_lora,
                seed=seed,
                merge=(dapt_mode == "lora"),
                estimated_runtime_min=15.0,
                extra_args=tuple(dapt_extra_args),
            )
        )

    # Stage 3: SFT (LoRA & Full FT)
    sft_lora_id = "stage3_sft_lora"
    sft_lora_out = f"{out_root}/{sft_lora_id}"
    has_sft_lora = "sft" in selected_stages
    if has_sft_lora:
        all_jobs.append(
            TrainingJobSpec(
                job_id=sft_lora_id,
                stage="sft",
                mode="lora",
                branch="sft_lora",
                base_model=sft_base_model,
                data_path=resolved_sft_data,
                out_dir=sft_lora_out,
                gpu=gpu_lora,
                require_think=resolved_sft_require_think,
                seed=seed,
                estimated_runtime_min=20.0,
                extra_args=tuple(sft_extra_args),
            )
        )
        if include_full_ft:
            all_jobs.append(
                TrainingJobSpec(
                    job_id="stage3_sft_full",
                    stage="sft",
                    mode="full",
                    branch="sft_full",
                    base_model=sft_base_model,
                    data_path=resolved_sft_data,
                    out_dir=f"{out_root}/stage3_sft_full",
                    gpu=gpu_full,
                    require_think=resolved_sft_require_think,
                    seed=seed,
                    merge=False,
                    estimated_runtime_min=30.0,
                    extra_args=tuple(sft_extra_args),
                )
            )

    # Stage 4: GRPO RLVR — Direct RL vs Warm-Start RL ablation branches
    has_grpo = "grpo" in selected_stages
    grpo_extra_list = list(grpo_extra_args)
    if use_vllm_colocate and "--use-vllm-colocate" not in grpo_extra_list:
        grpo_extra_list.append("--use-vllm-colocate")

    warm_grpo_id = "stage4_grpo_warm_start_rl"
    warm_grpo_out = f"{out_root}/{warm_grpo_id}"
    direct_grpo_id = "stage4_grpo_direct_rl"
    direct_grpo_out = f"{out_root}/{direct_grpo_id}"
    if has_grpo:
        all_jobs.append(
            TrainingJobSpec(
                job_id=direct_grpo_id,
                stage="grpo",
                mode="lora",
                branch="grpo_direct_rl",
                base_model=base_model,
                data_path=resolved_grpo_data,
                eval_cases_path=resolved_grpo_eval_cases,
                out_dir=direct_grpo_out,
                gpu=gpu_grpo,
                reward_preset=reward_preset,
                require_think=require_think,
                num_generations=num_generations,
                seed=seed,
                estimated_runtime_min=40.0,
                extra_args=tuple(grpo_extra_list),
            )
        )
        if grpo_init_model:
            warm_deps: tuple[str, ...] = ()
            warm_init: str | None = grpo_init_model
        elif has_sft_lora:
            warm_deps = (sft_lora_id,)
            warm_init = f"{sft_lora_out}/merged"
        else:
            warm_deps = ()
            warm_init = None
        all_jobs.append(
            TrainingJobSpec(
                job_id=warm_grpo_id,
                stage="grpo",
                mode="lora",
                branch="grpo_warm_start_rl",
                base_model=base_model,
                data_path=resolved_grpo_data,
                eval_cases_path=resolved_grpo_eval_cases,
                out_dir=warm_grpo_out,
                gpu=gpu_grpo,
                depends_on=warm_deps,
                adapter_or_init_path=warm_init,
                reward_preset=reward_preset,
                require_think=require_think,
                num_generations=num_generations,
                seed=seed,
                estimated_runtime_min=35.0,
                extra_args=tuple(grpo_extra_list),
            )
        )

    # Stage 3 DPO / EAOR-DPO: load merged SFT (or GRPO when dpo_after_grpo=True) as
    # --base-model with fresh LoRA so TRL's ref_model=None sets pi_ref == pi_SFT/pi_GRPO!
    if "dpo" in selected_stages and include_dpo:
        if dpo_init_model:
            dpo_deps: tuple[str, ...] = ()
            dpo_base = dpo_init_model
        elif dpo_after_grpo and has_grpo:
            dpo_deps = (warm_grpo_id,)
            dpo_base = f"{warm_grpo_out}/merged"
        elif has_sft_lora:
            dpo_deps = (sft_lora_id,)
            dpo_base = f"{sft_lora_out}/merged"
        else:
            dpo_deps = ()
            dpo_base = base_model
        all_jobs.append(
            TrainingJobSpec(
                job_id="stage3_dpo_lora",
                stage="dpo",
                mode="lora",
                branch="eaor_dpo_after_grpo" if (dpo_after_grpo and has_grpo) else "dpo_lora",
                base_model=dpo_base,
                data_path=resolved_dpo_data,
                out_dir=f"{out_root}/stage3_dpo_lora",
                gpu=gpu_lora,
                depends_on=dpo_deps,
                adapter_or_init_path=None,
                require_think=resolved_dpo_require_think,
                seed=seed,
                estimated_runtime_min=20.0,
                extra_args=tuple(dpo_extra_args),
            )
        )

    if job_ids:
        wanted = {j.strip() for j in job_ids if j.strip()}
        filtered: list[TrainingJobSpec] = []
        known_ids = {j.job_id for j in all_jobs}
        missing = wanted - known_ids
        if missing:
            raise ValueError(
                f"Unknown job_ids {sorted(missing)}; available: {sorted(known_ids)}."
            )
        for job in all_jobs:
            if job.job_id not in wanted:
                continue
            # Keep only dependencies that are also inside the selected subset.
            pruned_deps = tuple(dep for dep in job.depends_on if dep in wanted)
            if pruned_deps != job.depends_on:
                job = TrainingJobSpec(
                    **{**job.__dict__, "depends_on": pruned_deps}  # type: ignore[arg-type]
                )
            filtered.append(job)
        all_jobs = filtered

    return all_jobs


def group_jobs_into_waves(jobs: Sequence[TrainingJobSpec]) -> list[list[TrainingJobSpec]]:
    """Topologically group training jobs into concurrent execution waves.

    Raises ``ValueError`` if any dependency is unknown or forms a cycle.
    """
    by_id: dict[str, TrainingJobSpec] = {}
    for job in jobs:
        if job.job_id in by_id:
            raise ValueError(f"Duplicate job_id {job.job_id!r}.")
        by_id[job.job_id] = job

    for job in jobs:
        for dep in job.depends_on:
            if dep not in by_id:
                raise ValueError(
                    f"Job {job.job_id!r} depends on unknown job {dep!r}."
                )

    remaining = dict(by_id)
    completed: set[str] = set()
    waves: list[list[TrainingJobSpec]] = []

    while remaining:
        ready = [
            job
            for job in remaining.values()
            if all(dep in completed for dep in job.depends_on)
        ]
        if not ready:
            stuck = sorted(remaining.keys())
            raise ValueError(f"Dependency cycle detected among jobs: {stuck}.")
        waves.append(ready)
        for job in ready:
            completed.add(job.job_id)
            del remaining[job.job_id]

    return waves


def build_train_plan(jobs: Sequence[TrainingJobSpec], *, volume_root: str = VOLUME_MOUNT) -> dict[str, Any]:
    """Return a JSON-serializable plan describing waves, commands, volume, and cost."""
    waves = group_jobs_into_waves(jobs)
    total_cost = sum(job.estimated_cost_usd() for job in jobs)
    est_parallel_minutes = sum(
        max((job.estimated_runtime_min for job in wave), default=0.0) for wave in waves
    )
    est_serial_minutes = sum(job.estimated_runtime_min for job in jobs)

    return {
        "app_name": APP_NAME,
        "volume_name": VOLUME_NAME,
        "volume_mount": volume_root,
        "num_jobs": len(jobs),
        "num_waves": len(waves),
        "estimated_serial_minutes": round(est_serial_minutes, 1),
        "estimated_parallel_minutes": round(est_parallel_minutes, 1),
        "estimated_total_gpu_cost_usd": round(total_cost, 4),
        "waves": [
            {
                "wave_index": idx,
                "parallel_job_ids": [job.job_id for job in wave],
                "jobs": [job.to_dict() for job in wave],
            }
            for idx, wave in enumerate(waves)
        ],
        "modal_installed": modal is not None,
        "auth_note": (
            "Modal execution requires an API Token (ak-/as-), NOT a Proxy Token (wk-/ws-)."
        ),
    }


def _wait_for_vllm_server_health(
    host: str,
    port: int,
    serve_proc: subprocess.Popen[str],
    log_path: Path,
    timeout_s: float = 600.0,
) -> None:
    """Poll ``http://<host>:<port>/health`` until HTTP 200 or server exit."""
    url = f"http://{host}:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = serve_proc.poll()
        if rc is not None:
            tail = ""
            if log_path.is_file():
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            raise RuntimeError(
                f"trl vllm-serve exited early with code {rc} before becoming healthy.\n"
                f"SERVER LOG TAIL:\n{tail}"
            )
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(2.0)
    raise TimeoutError(f"trl vllm-serve did not become healthy at {url} within {timeout_s}s.")


def _extract_cli_flag_value(cmd: Sequence[str], flag: str) -> str | None:
    for idx, token in enumerate(cmd):
        if token == flag and idx + 1 < len(cmd):
            return cmd[idx + 1]
    return None


def _execute_training_job_local(job_dict: dict[str, Any]) -> dict[str, Any]:
    """Execute one training job subprocess inside a Modal GPU container."""
    from collections import deque

    t0 = time.perf_counter()
    cmd: list[str] = list(job_dict["command"])
    out_dir = Path(job_dict["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    _, gpu_count = parse_gpu_spec(job_dict["gpu"])
    vllm_mode_arg = _extract_cli_flag_value(cmd, "--vllm-mode")
    has_grpo_ddp_flag = "--grpo-ddp" in cmd
    if has_grpo_ddp_flag:
        cmd = [tok for tok in cmd if tok != "--grpo-ddp"]
    use_ddp_colocate = (
        job_dict["stage"] == "grpo"
        and gpu_count > 1
        and (has_grpo_ddp_flag or bool(job_dict.get("grpo_ddp", False)))
        and vllm_mode_arg != "server"
    )
    use_server_split = (
        not use_ddp_colocate
        and job_dict["stage"] == "grpo"
        and gpu_count == 2
    )

    serve_proc: subprocess.Popen[str] | None = None
    serve_log_fh: Any = None
    proc_env: dict[str, str] | None = None

    try:
        if use_ddp_colocate:
            # Launch accelerate DDP across all GPUs on the node, each running colocated vLLM.
            mixed_prec = "bf16" if job_dict.get("bf16", True) else "fp16"
            if len(cmd) >= 3 and cmd[0] == "python3" and cmd[1] == "-m":
                cmd = [
                    "accelerate",
                    "launch",
                    "--num_processes",
                    str(gpu_count),
                    "--mixed_precision",
                    mixed_prec,
                    "-m",
                    *cmd[2:],
                ]
            if "--use-vllm-colocate" not in cmd:
                cmd.append("--use-vllm-colocate")
            if "--vllm-mode" not in cmd:
                cmd.extend(["--vllm-mode", "colocate"])
        elif use_server_split:
            server_host = _extract_cli_flag_value(cmd, "--vllm-server-host") or "127.0.0.1"
            server_port = int(_extract_cli_flag_value(cmd, "--vllm-server-port") or "8000")
            max_prompt = int(_extract_cli_flag_value(cmd, "--max-prompt-len") or "3584")
            max_comp = int(_extract_cli_flag_value(cmd, "--max-completion-len") or "1536")
            serve_max_len = max(5120, max_prompt + max_comp)

            init_path = job_dict.get("adapter_or_init_path")
            if init_path and not (Path(init_path) / "adapter_config.json").is_file():
                serve_model = str(init_path)
            else:
                serve_model = str(job_dict["base_model"])

            serve_cmd = [
                "trl",
                "vllm-serve",
                "--model",
                serve_model,
                "--host",
                server_host,
                "--port",
                str(server_port),
                "--max-model-len",
                str(serve_max_len),
                "--gpu-memory-utilization",
                "0.85",
            ]
            if job_dict.get("bf16", True):
                serve_cmd.extend(["--dtype", "bfloat16"])
            serve_log_path = out_dir / "vllm_serve.log"
            serve_log_fh = serve_log_path.open("w", encoding="utf-8")
            serve_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
            print(
                f"[{job_dict['job_id']}] Launching GPU-0 vLLM server: {' '.join(serve_cmd)}",
                flush=True,
            )
            serve_proc = subprocess.Popen(
                serve_cmd,
                stdout=serve_log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                env=serve_env,
            )
            _wait_for_vllm_server_health(server_host, server_port, serve_proc, serve_log_path)

            # Rewrite trainer command for GPU-1 server client mode.
            cleaned_cmd: list[str] = []
            skip_next = False
            for idx, tok in enumerate(cmd):
                if skip_next:
                    skip_next = False
                    continue
                if tok == "--use-vllm-colocate":
                    continue
                if tok == "--vllm-mode":
                    skip_next = True
                    continue
                cleaned_cmd.append(tok)
            cleaned_cmd.extend(["--vllm-mode", "server"])
            if "--vllm-server-host" not in cleaned_cmd:
                cleaned_cmd.extend(["--vllm-server-host", server_host])
            if "--vllm-server-port" not in cleaned_cmd:
                cleaned_cmd.extend(["--vllm-server-port", str(server_port)])
            if "--beta" not in cleaned_cmd:
                cleaned_cmd.extend(["--beta", "0.0"])
            cmd = cleaned_cmd
            proc_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}

        print(f"[{job_dict['job_id']}] Running: {' '.join(cmd)}", flush=True)
        tail: deque[str] = deque(maxlen=200)
        with subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=proc_env,
        ) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                tail.append(line)
                print(f"[{job_dict['job_id']}] {line}", end="", flush=True)
            returncode = proc.wait()
    finally:
        if serve_proc is not None:
            if serve_proc.poll() is None:
                serve_proc.terminate()
                try:
                    serve_proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    serve_proc.kill()
                    serve_proc.wait()
        if serve_log_fh is not None:
            serve_log_fh.close()

    runtime_s = round(time.perf_counter() - t0, 2)
    cost_usd = train_estimate_gpu_cost_usd(job_dict["gpu"], runtime_s)

    if returncode != 0:
        tail_text = "".join(tail)[-4000:]
        raise RuntimeError(
            f"Training job {job_dict['job_id']!r} failed (exit {returncode}).\n"
            f"OUTPUT TAIL:\n{tail_text}"
        )

    meta_file = out_dir / "train_meta.json"
    train_meta: dict[str, Any] | None = None
    if meta_file.is_file():
        train_meta = json.loads(meta_file.read_text(encoding="utf-8"))

    return {
        "job_id": job_dict["job_id"],
        "stage": job_dict["stage"],
        "branch": job_dict["branch"],
        "gpu": job_dict["gpu"],
        "status": "completed",
        "out_dir": str(out_dir),
        "meta_path": str(meta_file),
        "runtime_seconds": runtime_s,
        "estimated_cost_usd": cost_usd,
        "train_meta": train_meta,
    }


def is_qwen35_job(job: TrainingJobSpec) -> bool:
    """Return True when a training job targets Qwen3.5 (``qwen3_5``) text-only track."""
    candidates = [
        str(job.base_model or ""),
        str(job.adapter_or_init_path or ""),
        str(job.out_dir or ""),
    ]
    for cand in candidates:
        lower = cand.lower()
        if "qwen3.5" in lower or "qwen3_5" in lower:
            return True
    return False


def select_modal_worker_name(job: TrainingJobSpec) -> str:
    """Select the Modal worker function name for ``job`` (isolated Qwen3.5 vs Qwen3)."""
    cmd_list = job.build_cli_command()
    _, job_gpu_count = parse_gpu_spec(job.gpu)
    use_vllm_worker = job.stage == "grpo" and (
        "--use-vllm-colocate" in cmd_list
        or "--vllm-mode" in cmd_list
        or job_gpu_count == 2
    )
    if is_qwen35_job(job) or ("b200" in str(job.gpu).lower()):
        return "run_qwen35_grpo_job" if use_vllm_worker else "run_qwen35_training_job"
    return "run_grpo_vllm_job" if use_vllm_worker else "run_training_job"


# ---------------------------------------------------------------------------
# Modal app & persistent volume definition (guarded for CPU-only imports)
# ---------------------------------------------------------------------------

try:
    import modal  # type: ignore[import-not-found]
except ImportError:
    modal = None


if modal is not None:
    train_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    train_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.5",
            "transformers>=4.51,<5.0",
            "peft>=0.15",
            "trl>=0.16,<0.20",
            "datasets>=3.2",
            "accelerate>=1.2",
            "sentencepiece>=0.2",
            "protobuf>=4.25",
            "hf_transfer>=0.1.8",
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
    grpo_vllm_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.5",
            "transformers>=4.51,<5.0",
            "peft>=0.15",
            "trl>=0.18,<0.20",
            "vllm>=0.8.5,<0.11",
            "datasets>=3.2",
            "accelerate>=1.2",
            "sentencepiece>=0.2",
            "protobuf>=4.25",
            "hf_transfer>=0.1.8",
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
    qwen35_train_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.6",
            "torchvision",
            "transformers==5.24.1",
            "peft>=0.18.0",
            "trl==1.20.0",
            "datasets>=3.2",
            "accelerate>=1.2",
            "sentencepiece>=0.2",
            "protobuf>=4.25",
            "hf_transfer>=0.1.8",
            "numpy>=1.26",
            "scikit-learn>=1.4",
            "pydantic>=2.7",
            "jsonschema>=4.20",
            "pyyaml>=6.0",
            "httpx>=0.27",
        )
        .env(
            {
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        .add_local_python_source("kyc")
    )
    qwen35_grpo_image = (
        modal.Image.from_registry(
            "nvidia/cuda:13.0.1-devel-ubuntu22.04",
            add_python="3.11",
        )
        .pip_install(
            "vllm==0.35.0",
            "flashinfer-cubin>=0.6.13",
            "ninja>=1.11",
            "transformers==5.24.1",
            "peft>=0.18.0",
            "trl==1.20.0",
            "aiohttp>=3.13.3",
            "datasets>=3.2",
            "accelerate>=1.2",
            "sentencepiece>=0.2",
            "protobuf>=4.25",
            "hf_transfer>=0.1.8",
            "numpy>=1.26",
            "scikit-learn>=1.4",
            "pydantic>=2.7",
            "jsonschema>=4.20",
            "pyyaml>=6.0",
            "httpx>=0.27",
        )
        .env(
            {
                "CUDA_HOME": "/usr/local/cuda",
                "HF_HUB_ENABLE_HF_TRANSFER": "1",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        .add_local_python_source("kyc")
    )
    app = modal.App(name=APP_NAME, image=train_image)

    @app.function(
        gpu="A100-80GB",
        volumes={VOLUME_MOUNT: train_volume},
        timeout=21600,
    )
    def run_training_job(job_dict: dict[str, Any]) -> dict[str, Any]:
        """Modal GPU worker writing checkpoints and ``train_meta.json`` to the persistent volume."""
        train_volume.reload()
        result = _execute_training_job_local(job_dict)
        train_volume.commit()
        return result

    @app.function(
        image=grpo_vllm_image,
        gpu="H100",
        volumes={VOLUME_MOUNT: train_volume},
        timeout=36000,
    )
    def run_grpo_vllm_job(job_dict: dict[str, Any]) -> dict[str, Any]:
        """Isolated Modal GPU worker with colocated vLLM installed for fast GRPO rollouts."""
        train_volume.reload()
        result = _execute_training_job_local(job_dict)
        train_volume.commit()
        return result

    @app.function(
        image=qwen35_train_image,
        gpu="A100-80GB",
        volumes={VOLUME_MOUNT: train_volume},
        timeout=21600,
    )
    def run_qwen35_training_job(job_dict: dict[str, Any]) -> dict[str, Any]:
        """Isolated Modal GPU worker for Qwen3.5 (qwen3_5) text-only SFT/DPO."""
        train_volume.reload()
        result = _execute_training_job_local(job_dict)
        train_volume.commit()
        return result

    @app.function(
        image=qwen35_grpo_image,
        gpu="H200",
        volumes={VOLUME_MOUNT: train_volume},
        timeout=36000,
    )
    def run_qwen35_grpo_job(job_dict: dict[str, Any]) -> dict[str, Any]:
        """Isolated Modal GPU worker for Qwen3.5 (qwen3_5) text-only GRPO + vLLM."""
        train_volume.reload()
        result = _execute_training_job_local(job_dict)
        train_volume.commit()
        return result


async def _invoke_launcher(launcher: JobLauncher, job: TrainingJobSpec) -> dict[str, Any]:
    outcome = launcher(job)
    if inspect.isawaitable(outcome):
        return await outcome
    return outcome


async def launch_experiment_matrix(
    jobs: Sequence[TrainingJobSpec],
    *,
    launcher_fn: JobLauncher | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Launch training jobs wave-by-wave, fanning out concurrently within each wave.

    When ``launcher_fn`` is omitted and ``dry_run=False``, submits every job in each
    wave concurrently via Modal ``run_training_job.with_options(gpu=...).spawn(...)``
    and awaits all handles before proceeding to the next wave.
    """
    waves = group_jobs_into_waves(jobs)
    wave_results: list[dict[str, Any]] = []
    all_results: dict[str, dict[str, Any]] = {}

    if dry_run:
        for idx, wave in enumerate(waves):
            entries = [
                {
                    "job_id": job.job_id,
                    "status": "dry_run",
                    "gpu": job.gpu,
                    "out_dir": job.out_dir,
                    "meta_path": job.meta_path,
                    "estimated_cost_usd": job.estimated_cost_usd(),
                }
                for job in wave
            ]
            for entry in entries:
                all_results[entry["job_id"]] = entry
            wave_results.append({"wave_index": idx, "results": entries})
        return {
            "dry_run": True,
            "volume_name": VOLUME_NAME,
            "volume_mount": VOLUME_MOUNT,
            "num_waves": len(waves),
            "waves": wave_results,
            "jobs": all_results,
        }

    if launcher_fn is not None:
        for idx, wave in enumerate(waves):
            results = await asyncio.gather(
                *[_invoke_launcher(launcher_fn, job) for job in wave]
            )
            for res in results:
                all_results[res["job_id"]] = res
            wave_results.append({"wave_index": idx, "results": list(results)})
        return {
            "dry_run": False,
            "volume_name": VOLUME_NAME,
            "volume_mount": VOLUME_MOUNT,
            "num_waves": len(waves),
            "waves": wave_results,
            "jobs": all_results,
        }

    if modal is None:
        raise RuntimeError(
            "Modal is not installed in this environment. Install `modal` and configure "
            "an API Token (ak-/as-) — NOT a Proxy Token (wk-/ws-)."
        )

    worker_registry = {
        "run_training_job": run_training_job,
        "run_grpo_vllm_job": run_grpo_vllm_job,
        "run_qwen35_training_job": run_qwen35_training_job,
        "run_qwen35_grpo_job": run_qwen35_grpo_job,
    }
    with app.run(detach=True):
        for idx, wave in enumerate(waves):
            handles = []
            for job in wave:
                worker_fn = worker_registry[select_modal_worker_name(job)]
                handles.append(
                    (
                        job,
                        worker_fn.with_options(gpu=job.gpu).spawn(job.to_dict()),
                    )
                )
            # Wait concurrently for all spawned GPU containers in this wave to complete.
            results = await asyncio.gather(
                *[asyncio.to_thread(handle.get) for _, handle in handles]
            )
            for res in results:
                all_results[res["job_id"]] = res
            wave_results.append({"wave_index": idx, "results": list(results)})

    return {
        "dry_run": False,
        "volume_name": VOLUME_NAME,
        "volume_mount": VOLUME_MOUNT,
        "num_waves": len(waves),
        "waves": wave_results,
        "jobs": all_results,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.train.modal_train",
        description=(
            "Parallel Modal A100/H100 training launcher for Stages 2-4 KYC pipelines "
            "(backed by modal.Volume('kyc-take-home-vol'))."
        ),
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="Qwen/Qwen3-4B",
        help="Base HuggingFace model ID for training runs.",
    )
    parser.add_argument(
        "--volume-root",
        type=str,
        default=VOLUME_MOUNT,
        help="Mount path for the persistent Modal Volume.",
    )
    parser.add_argument(
        "--out-subdir",
        type=str,
        default=None,
        help="Optional subdirectory under <volume-root>/outputs/ (e.g. qwen3_1.7b) to avoid output collisions.",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default=",".join(SUPPORTED_STAGES),
        help="Comma-separated subset of stages: dapt,sft,dpo,grpo.",
    )
    parser.add_argument(
        "--jobs",
        "--job-ids",
        dest="jobs",
        type=str,
        default=None,
        help="Optional comma-separated subset of specific job IDs.",
    )
    parser.add_argument(
        "--no-full-ft",
        action="store_true",
        help="Skip Stage 3 Full FT ablation job.",
    )
    parser.add_argument(
        "--no-dpo",
        action="store_true",
        help="Skip Stage 3 DPO job.",
    )
    parser.add_argument(
        "--dpo-after-grpo",
        action="store_true",
        help="Order GRPO -> EAOR-DPO (stage3_dpo_lora starts from stage4_grpo_warm_start_rl/merged).",
    )
    parser.add_argument("--dapt-data", type=str, default=None, help="Override DAPT dataset JSONL path on volume.")
    parser.add_argument("--sft-data", type=str, default=None, help="Override SFT dataset JSONL path on volume.")
    parser.add_argument("--dpo-data", type=str, default=None, help="Override DPO dataset JSONL path on volume.")
    parser.add_argument("--grpo-data", type=str, default=None, help="Override GRPO prompt JSONL path on volume.")
    parser.add_argument("--grpo-eval-cases", type=str, default=None, help="Override GRPO --eval-cases JSONL path on volume.")
    parser.add_argument("--sft-init-model", type=str, default=None, help="Override SFT starting model (e.g. merged DAPT v2).")
    parser.add_argument("--dpo-init-model", type=str, default=None, help="Override DPO starting model (merged checkpoint).")
    parser.add_argument("--grpo-init-model", type=str, default=None, help="Override GRPO warm-start --init-model-path (e.g. merged OPD).")
    parser.add_argument("--sft-epochs", type=float, default=None, help="Optional --epochs override for SFT.")
    parser.add_argument("--sft-max-steps", type=int, default=None, help="Optional --max-steps override for SFT.")
    parser.add_argument("--sft-save-steps", type=int, default=None, help="Optional --save-steps override for SFT.")
    parser.add_argument("--sft-lr", type=float, default=None, help="Optional --lr override for SFT.")
    parser.add_argument("--sft-batch-size", type=int, default=None, help="Optional --batch-size override for SFT.")
    parser.add_argument("--sft-grad-accum", type=int, default=None, help="Optional --grad-accum override for SFT.")
    parser.add_argument(
        "--sft-decision-token-weight",
        type=float,
        default=None,
        help="Optional --decision-token-weight override for SFT.",
    )
    parser.add_argument(
        "--sft-lr-scheduler-type",
        type=str,
        default=None,
        help="Optional --lr-scheduler-type override for SFT.",
    )
    parser.add_argument(
        "--sft-require-think",
        action="store_true",
        default=None,
        help="Forward --require-think specifically to SFT jobs.",
    )
    parser.add_argument(
        "--sft-resume",
        type=str,
        default=None,
        help="Pass --resume-from-checkpoint <val> (e.g. 'auto') to SFT jobs.",
    )
    parser.add_argument("--dpo-lr", type=float, default=None, help="Optional --lr override for DPO.")
    parser.add_argument("--dpo-beta", type=float, default=None, help="Optional --beta override for DPO.")
    parser.add_argument("--dpo-epochs", type=float, default=None, help="Optional --epochs override for DPO.")
    parser.add_argument("--dpo-rpo-alpha", type=float, default=None, help="Optional --rpo-alpha override for DPO.")
    parser.add_argument(
        "--dpo-loss-type",
        type=str,
        default=None,
        help="Optional --dpo-loss-type override for DPO (e.g. sigmoid, apo_zero, ipo).",
    )
    parser.add_argument("--dpo-batch-size", type=int, default=None, help="Optional --batch-size override for DPO.")
    parser.add_argument("--dpo-grad-accum", type=int, default=None, help="Optional --grad-accum override for DPO.")
    parser.add_argument(
        "--dpo-edit-mask",
        action="store_true",
        help="Forward --dpo-edit-mask to DPO jobs.",
    )
    parser.add_argument(
        "--dpo-edit-mask-weight",
        type=float,
        default=None,
        help="Forward --dpo-edit-mask-weight to DPO jobs.",
    )
    parser.add_argument(
        "--dpo-save-steps",
        type=int,
        default=None,
        help="Optional --save-steps override for DPO.",
    )
    parser.add_argument(
        "--dpo-require-think",
        action="store_true",
        default=None,
        help="Forward --require-think specifically to DPO jobs.",
    )
    parser.add_argument("--gpu-lora", type=str, default="A100-80GB", help="GPU for LoRA jobs.")
    parser.add_argument("--gpu-full", type=str, default="H100", help="GPU for Full FT jobs.")
    parser.add_argument("--gpu-grpo", type=str, default="H100", help="GPU for GRPO RLVR jobs.")
    parser.add_argument(
        "--reward-preset",
        choices=("full", "strict_binary", "hillclimb"),
        default="full",
        help="Reward shaping preset for Stage 4 GRPO runs.",
    )
    parser.add_argument(
        "--require-think",
        action="store_true",
        help="Require <think>...</think> block in Stage 4 GRPO (and SFT/DPO unless overridden).",
    )
    parser.add_argument(
        "--num-generations",
        type=int,
        choices=(4, 6, 8),
        default=8,
        help="Rollouts per prompt for Stage 4 GRPO.",
    )
    parser.add_argument(
        "--grpo-ddp",
        action="store_true",
        help="Use accelerate DDP + colocated vLLM across multi-GPU GRPO (e.g. H200:2) instead of vllm-serve split.",
    )
    parser.add_argument(
        "--grpo-vllm-enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Forward --vllm-enable-prefix-caching / --no-vllm-enable-prefix-caching to GRPO jobs.",
    )
    parser.add_argument(
        "--grpo-vllm-kv-cache-dtype",
        choices=("auto", "fp8"),
        default=None,
        help="Forward --vllm-kv-cache-dtype to GRPO jobs.",
    )
    parser.add_argument(
        "--grpo-gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Forward --gradient-checkpointing / --no-gradient-checkpointing to GRPO jobs.",
    )
    parser.add_argument(
        "--grpo-logprob-chunk-size",
        type=int,
        default=None,
        help="Forward --logprob-chunk-size to GRPO jobs.",
    )
    parser.add_argument(
        "--grpo-use-liger-loss",
        action="store_true",
        help="Forward --use-liger-loss to GRPO jobs.",
    )
    parser.add_argument(
        "--grpo-debug-samples",
        action="store_true",
        help="Forward --debug-samples to GRPO jobs.",
    )
    parser.add_argument(
        "--use-vllm-colocate",
        "--grpo-use-vllm",
        dest="grpo_use_vllm",
        action="store_true",
        help="Route GRPO jobs to grpo_vllm_image with --use-vllm-colocate.",
    )
    parser.add_argument("--grpo-lr", type=float, default=None, help="Optional --lr override for GRPO.")
    parser.add_argument("--grpo-beta", type=float, default=None, help="Optional --beta override for GRPO.")
    parser.add_argument("--grpo-epochs", type=float, default=None, help="Optional --epochs override for GRPO.")
    parser.add_argument("--grpo-lora-r", type=int, default=None, help="Optional --lora-r override for GRPO.")
    parser.add_argument("--grpo-lora-alpha", type=int, default=None, help="Optional --lora-alpha override for GRPO.")
    parser.add_argument("--grpo-temperature", type=float, default=None, help="Optional --temperature override for GRPO.")
    parser.add_argument(
        "--grpo-loss-type",
        choices=("grpo", "dr_grpo", "dapo", "bnpo", "cispo", "sapo"),
        default=None,
        help="Optional --loss-type override for GRPO.",
    )
    parser.add_argument(
        "--grpo-lr-scheduler-type",
        type=str,
        default=None,
        help="Optional --lr-scheduler-type override for GRPO.",
    )
    parser.add_argument(
        "--grpo-max-grad-norm",
        type=float,
        default=None,
        help="Optional --max-grad-norm override for GRPO.",
    )
    parser.add_argument(
        "--grpo-use-tis",
        action="store_true",
        help="Forward --use-tis to GRPO jobs.",
    )
    parser.add_argument(
        "--grpo-tis-cap",
        type=float,
        default=None,
        help="Optional --tis-cap override for GRPO.",
    )
    parser.add_argument("--grpo-max-steps", type=int, default=None, help="Optional --max-steps override for GRPO.")
    parser.add_argument("--grpo-max-prompt-len", type=int, default=None, help="Optional --max-prompt-len override for GRPO.")
    parser.add_argument("--grpo-max-completion-len", type=int, default=None, help="Optional --max-completion-len override for GRPO.")
    parser.add_argument("--grpo-batch-size", type=int, default=None, help="Optional --batch-size override for GRPO.")
    parser.add_argument("--grpo-grad-accum", type=int, default=None, help="Optional --grad-accum override for GRPO.")
    parser.add_argument("--grpo-use-gdpo", action="store_true", help="Forward --use-gdpo to GRPO jobs.")
    parser.add_argument(
        "--use-cds-po",
        "--grpo-use-cds-po",
        dest="grpo_use_cds_po",
        action="store_true",
        help="Forward --use-cds-po to GRPO jobs.",
    )
    parser.add_argument(
        "--cds-po-eta",
        "--grpo-cds-po-eta",
        dest="grpo_cds_po_eta",
        type=float,
        default=None,
        help="Optional --cds-po-eta override for GRPO (default in grpo_rlvr: 0.30).",
    )
    parser.add_argument(
        "--cds-po-gamma",
        "--grpo-cds-po-gamma",
        dest="grpo_cds_po_gamma",
        type=float,
        default=None,
        help="Optional --cds-po-gamma override for GRPO (default in grpo_rlvr: 0.50).",
    )
    parser.add_argument(
        "--use-cctpo",
        "--grpo-use-cctpo",
        dest="grpo_use_cctpo",
        action="store_true",
        help="Forward --use-cctpo to GRPO jobs.",
    )
    parser.add_argument(
        "--cctpo-margin-weight",
        "--grpo-cctpo-margin-weight",
        dest="grpo_cctpo_margin_weight",
        type=float,
        default=None,
        help="Optional --cctpo-margin-weight override for GRPO (default in grpo_rlvr: 0.15).",
    )
    parser.add_argument(
        "--cctpo-inv-weight",
        "--grpo-cctpo-inv-weight",
        dest="grpo_cctpo_inv_weight",
        type=float,
        default=None,
        help="Optional --cctpo-inv-weight override for GRPO (default in grpo_rlvr: 0.05).",
    )
    parser.add_argument(
        "--grpo-filter-zero-std",
        dest="grpo_filter_zero_std",
        action="store_const",
        const=True,
        default=None,
        help="Forward --filter-zero-std-groups to GRPO jobs.",
    )
    parser.add_argument(
        "--grpo-no-filter-zero-std",
        dest="grpo_filter_zero_std",
        action="store_const",
        const=False,
        help="Forward --no-filter-zero-std-groups to GRPO jobs.",
    )
    parser.add_argument(
        "--grpo-vllm-mode",
        choices=("colocate", "server"),
        default=None,
        help="Forward --vllm-mode to GRPO jobs.",
    )
    parser.add_argument(
        "--grpo-vllm-gpu-util",
        type=float,
        default=None,
        help="Forward --vllm-gpu-memory-utilization to GRPO jobs.",
    )
    parser.add_argument(
        "--grpo-save-steps",
        type=int,
        default=None,
        help="Optional --save-steps override for GRPO.",
    )
    parser.add_argument(
        "--grpo-save-total-limit",
        type=int,
        default=None,
        help="Optional --save-total-limit override for GRPO.",
    )
    parser.add_argument(
        "--grpo-resume",
        type=str,
        default=None,
        help="Pass --resume-from-checkpoint <val> (e.g. 'auto') to GRPO jobs.",
    )
    parser.add_argument(
        "--dapt-mode",
        choices=("lora", "full"),
        default="lora",
        help="Training mode for Stage 2 DAPT (lora or full).",
    )
    parser.add_argument("--dapt-lr", type=float, default=None, help="Optional --lr override for DAPT.")
    parser.add_argument("--dapt-epochs", type=float, default=None, help="Optional --epochs override for DAPT.")
    parser.add_argument("--dapt-lora-r", type=int, default=None, help="Optional --lora-r override for DAPT.")
    parser.add_argument("--dapt-lora-alpha", type=int, default=None, help="Optional --lora-alpha override for DAPT.")
    parser.add_argument("--dapt-batch-size", type=int, default=None, help="Optional --batch-size override for DAPT.")
    parser.add_argument("--dapt-grad-accum", type=int, default=None, help="Optional --grad-accum override for DAPT.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Print resolved parallel training matrix JSON and exit without calling Modal.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Alias for --check-config.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    job_ids = [j.strip() for j in args.jobs.split(",") if j.strip()] if args.jobs else None
    sft_extra: list[str] = []
    if args.sft_epochs is not None:
        sft_extra.extend(["--epochs", str(args.sft_epochs)])
    if args.sft_max_steps is not None:
        sft_extra.extend(["--max-steps", str(args.sft_max_steps)])
    if args.sft_save_steps is not None:
        sft_extra.extend(["--save-steps", str(args.sft_save_steps)])
    if args.sft_lr is not None:
        sft_extra.extend(["--lr", str(args.sft_lr)])
    if args.sft_batch_size is not None:
        sft_extra.extend(["--batch-size", str(args.sft_batch_size)])
    if args.sft_grad_accum is not None:
        sft_extra.extend(["--grad-accum", str(args.sft_grad_accum)])
    if args.sft_decision_token_weight is not None:
        sft_extra.extend(["--decision-token-weight", str(args.sft_decision_token_weight)])
    if args.sft_lr_scheduler_type is not None:
        sft_extra.extend(["--lr-scheduler-type", str(args.sft_lr_scheduler_type)])
    if args.sft_resume:
        sft_extra.extend(["--resume-from-checkpoint", str(args.sft_resume)])

    dpo_extra: list[str] = []
    if args.dpo_lr is not None:
        dpo_extra.extend(["--lr", str(args.dpo_lr)])
    if args.dpo_beta is not None:
        dpo_extra.extend(["--beta", str(args.dpo_beta)])
    if args.dpo_epochs is not None:
        dpo_extra.extend(["--epochs", str(args.dpo_epochs)])
    if args.dpo_rpo_alpha is not None:
        dpo_extra.extend(["--rpo-alpha", str(args.dpo_rpo_alpha)])
    if args.dpo_loss_type is not None:
        dpo_extra.extend(["--dpo-loss-type", str(args.dpo_loss_type)])
    if args.dpo_edit_mask:
        dpo_extra.append("--dpo-edit-mask")
    if args.dpo_edit_mask_weight is not None:
        dpo_extra.extend(["--dpo-edit-mask-weight", str(args.dpo_edit_mask_weight)])
    if args.dpo_save_steps is not None:
        dpo_extra.extend(["--save-steps", str(args.dpo_save_steps)])
    if args.dpo_batch_size is not None:
        dpo_extra.extend(["--batch-size", str(args.dpo_batch_size)])
    if args.dpo_grad_accum is not None:
        dpo_extra.extend(["--grad-accum", str(args.dpo_grad_accum)])

    grpo_extra: list[str] = []
    if args.grpo_lr is not None:
        grpo_extra.extend(["--lr", str(args.grpo_lr)])
    if args.grpo_beta is not None:
        grpo_extra.extend(["--beta", str(args.grpo_beta)])
    if args.grpo_epochs is not None:
        grpo_extra.extend(["--epochs", str(args.grpo_epochs)])
    if args.grpo_lora_r is not None:
        grpo_extra.extend(["--lora-r", str(args.grpo_lora_r)])
    if args.grpo_lora_alpha is not None:
        grpo_extra.extend(["--lora-alpha", str(args.grpo_lora_alpha)])
    if args.grpo_temperature is not None:
        grpo_extra.extend(["--temperature", str(args.grpo_temperature)])
    if args.grpo_loss_type is not None:
        grpo_extra.extend(["--loss-type", str(args.grpo_loss_type)])
    if args.grpo_lr_scheduler_type is not None:
        grpo_extra.extend(["--lr-scheduler-type", str(args.grpo_lr_scheduler_type)])
    if args.grpo_max_grad_norm is not None:
        grpo_extra.extend(["--max-grad-norm", str(args.grpo_max_grad_norm)])
    if args.grpo_use_tis:
        grpo_extra.append("--use-tis")
    if args.grpo_tis_cap is not None:
        grpo_extra.extend(["--tis-cap", str(args.grpo_tis_cap)])
    if args.grpo_max_steps is not None:
        grpo_extra.extend(["--max-steps", str(args.grpo_max_steps)])
    if args.grpo_max_prompt_len is not None:
        grpo_extra.extend(["--max-prompt-len", str(args.grpo_max_prompt_len)])
    if args.grpo_max_completion_len is not None:
        grpo_extra.extend(["--max-completion-len", str(args.grpo_max_completion_len)])
    if args.grpo_batch_size is not None:
        grpo_extra.extend(["--batch-size", str(args.grpo_batch_size)])
    if args.grpo_grad_accum is not None:
        grpo_extra.extend(["--grad-accum", str(args.grpo_grad_accum)])
    if args.grpo_use_gdpo:
        grpo_extra.append("--use-gdpo")
    if args.grpo_use_cds_po:
        grpo_extra.append("--use-cds-po")
    if args.grpo_cds_po_eta is not None:
        grpo_extra.extend(["--cds-po-eta", str(args.grpo_cds_po_eta)])
    if args.grpo_cds_po_gamma is not None:
        grpo_extra.extend(["--cds-po-gamma", str(args.grpo_cds_po_gamma)])
    if args.grpo_use_cctpo:
        grpo_extra.append("--use-cctpo")
    if args.grpo_cctpo_margin_weight is not None:
        grpo_extra.extend(["--cctpo-margin-weight", str(args.grpo_cctpo_margin_weight)])
    if args.grpo_cctpo_inv_weight is not None:
        grpo_extra.extend(["--cctpo-inv-weight", str(args.grpo_cctpo_inv_weight)])
    if args.grpo_filter_zero_std is True:
        grpo_extra.append("--filter-zero-std-groups")
    elif args.grpo_filter_zero_std is False:
        grpo_extra.append("--no-filter-zero-std-groups")
    if args.grpo_vllm_mode is not None:
        grpo_extra.extend(["--vllm-mode", str(args.grpo_vllm_mode)])
    if args.grpo_vllm_gpu_util is not None:
        grpo_extra.extend(["--vllm-gpu-memory-utilization", str(args.grpo_vllm_gpu_util)])
    if args.grpo_ddp:
        grpo_extra.append("--grpo-ddp")
    if args.grpo_vllm_enable_prefix_caching is True:
        grpo_extra.append("--vllm-enable-prefix-caching")
    elif args.grpo_vllm_enable_prefix_caching is False:
        grpo_extra.append("--no-vllm-enable-prefix-caching")
    if args.grpo_vllm_kv_cache_dtype is not None:
        grpo_extra.extend(["--vllm-kv-cache-dtype", str(args.grpo_vllm_kv_cache_dtype)])
    if args.grpo_gradient_checkpointing is True:
        grpo_extra.append("--gradient-checkpointing")
    elif args.grpo_gradient_checkpointing is False:
        grpo_extra.append("--no-gradient-checkpointing")
    if args.grpo_logprob_chunk_size is not None:
        grpo_extra.extend(["--logprob-chunk-size", str(args.grpo_logprob_chunk_size)])
    if args.grpo_use_liger_loss:
        grpo_extra.append("--use-liger-loss")
    if args.grpo_debug_samples:
        grpo_extra.append("--debug-samples")
    if args.grpo_save_steps is not None:
        grpo_extra.extend(["--save-steps", str(args.grpo_save_steps)])
    if args.grpo_save_total_limit is not None:
        grpo_extra.extend(["--save-total-limit", str(args.grpo_save_total_limit)])
    if args.grpo_resume:
        grpo_extra.extend(["--resume-from-checkpoint", str(args.grpo_resume)])

    dapt_extra: list[str] = []
    if args.dapt_lr is not None:
        dapt_extra.extend(["--lr", str(args.dapt_lr)])
    if args.dapt_epochs is not None:
        dapt_extra.extend(["--epochs", str(args.dapt_epochs)])
    if args.dapt_lora_r is not None:
        dapt_extra.extend(["--lora-r", str(args.dapt_lora_r)])
    if args.dapt_lora_alpha is not None:
        dapt_extra.extend(["--lora-alpha", str(args.dapt_lora_alpha)])
    if args.dapt_batch_size is not None:
        dapt_extra.extend(["--batch-size", str(args.dapt_batch_size)])
    if args.dapt_grad_accum is not None:
        dapt_extra.extend(["--grad-accum", str(args.dapt_grad_accum)])

    jobs = build_experiment_matrix(
        base_model=args.base_model,
        volume_root=args.volume_root,
        out_subdir=args.out_subdir,
        stages=stages,
        job_ids=job_ids,
        include_full_ft=not args.no_full_ft,
        include_dpo=not args.no_dpo,
        dpo_after_grpo=args.dpo_after_grpo,
        dapt_mode=args.dapt_mode,
        gpu_lora=args.gpu_lora,
        gpu_full=args.gpu_full,
        gpu_grpo=args.gpu_grpo,
        reward_preset=args.reward_preset,
        require_think=args.require_think,
        sft_require_think=args.sft_require_think,
        dpo_require_think=args.dpo_require_think,
        num_generations=args.num_generations,
        dapt_data=args.dapt_data,
        sft_data=args.sft_data,
        dpo_data=args.dpo_data,
        grpo_data=args.grpo_data,
        grpo_eval_cases=args.grpo_eval_cases,
        sft_init_model=args.sft_init_model,
        dpo_init_model=args.dpo_init_model,
        grpo_init_model=args.grpo_init_model,
        use_vllm_colocate=args.grpo_use_vllm,
        sft_extra_args=sft_extra,
        dpo_extra_args=dpo_extra,
        grpo_extra_args=grpo_extra,
        dapt_extra_args=dapt_extra,
        seed=args.seed,
    )
    if args.check_config or args.dry_run:
        plan = build_train_plan(jobs, volume_root=args.volume_root)
        print(json.dumps(plan, indent=2))
        return 0

    summary = asyncio.run(launch_experiment_matrix(jobs))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
