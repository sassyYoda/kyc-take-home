"""Thin orchestration helper for Stage 1 multi-model benchmarking.

Reads a YAML or JSON manifest describing model runs and either prints the exact
``python3 -m kyc.bench.runner ...`` commands (``--dry-run``) or executes them
sequentially.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

from kyc.bench.prompts import PROMPT_MODES

_SAFE_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _slugify(value: str) -> str:
    return _SAFE_SLUG_RE.sub("_", value.strip()).strip("_") or "model"


def load_manifest(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load a Stage 1 YAML or JSON manifest returning ``(defaults, runs)``."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)

    if isinstance(raw, list):
        return {}, raw
    if isinstance(raw, dict):
        runs = raw.get("runs")
        if not isinstance(runs, list):
            raise ValueError(f"Manifest dict in {path} must contain a 'runs' list.")
        defaults = {k: v for k, v in raw.items() if k != "runs"}
        return defaults, runs
    raise ValueError(f"Unsupported manifest root type in {path}: {type(raw).__name__}.")


def build_stage1_commands(
    manifest_path: Path,
    *,
    eval_file_override: Path | None = None,
    out_dir_override: Path | None = None,
    only: str | None = None,
    overwrite: bool = False,
    mock: bool = False,
) -> list[list[str]]:
    """Expand a manifest into concrete ``python3 -m kyc.bench.runner`` argv lists."""
    defaults, runs = load_manifest(manifest_path)
    eval_file = str(eval_file_override or defaults.get("eval_file") or "data/eval/eval_cases.jsonl")
    out_dir = Path(out_dir_override or defaults.get("out_dir") or "outputs/stage1")

    commands: list[list[str]] = []
    for idx, run in enumerate(runs, start=1):
        if not isinstance(run, dict):
            raise ValueError(f"Run entry #{idx} must be a mapping.")
        model_id = run.get("model_id")
        if not model_id or not isinstance(model_id, str):
            raise ValueError(f"Run entry #{idx} missing required string 'model_id'.")
        if only and only.lower() not in model_id.lower() and only.lower() not in str(run.get("out_name", "")).lower():
            continue

        provider = str(run.get("provider") or defaults.get("provider") or "auto")
        prompt_modes = run.get("prompt_modes") or defaults.get("prompt_modes") or ["best_prompt"]
        if isinstance(prompt_modes, str):
            prompt_modes = [prompt_modes]
        max_tokens = int(run.get("max_tokens") or defaults.get("max_tokens") or 2048)
        concurrency = int(run.get("concurrency") or defaults.get("concurrency") or 4)
        temperature = float(run.get("temperature") if run.get("temperature") is not None else defaults.get("temperature", 0.0))
        stage = str(run.get("stage") or defaults.get("stage") or "baseline")
        json_mode = bool(run.get("json_mode", defaults.get("json_mode", False)))
        parameters = run.get("parameters")
        base_url = run.get("base_url") or defaults.get("base_url")
        api_key_env = run.get("api_key_env") or defaults.get("api_key_env")
        limit = run.get("limit") if run.get("limit") is not None else defaults.get("limit")
        use_mock = mock or bool(run.get("mock", defaults.get("mock", False)))
        out_name_base = str(run.get("out_name") or _slugify(model_id))

        for mode in prompt_modes:
            if mode not in PROMPT_MODES:
                raise ValueError(f"Invalid prompt_mode {mode!r} in run {model_id!r}; expected one of {PROMPT_MODES}.")
            out_file = out_dir / f"{out_name_base}__{mode}.jsonl"
            cmd = [
                sys.executable,
                "-m",
                "kyc.bench.runner",
                "--eval-file",
                eval_file,
                "--model",
                model_id,
                "--provider",
                provider,
                "--prompt-mode",
                mode,
                "--out",
                str(out_file),
                "--stage",
                stage,
                "--concurrency",
                str(concurrency),
                "--temperature",
                str(temperature),
                "--max-tokens",
                str(max_tokens),
            ]
            if json_mode and mode != "checklist_reasoning":
                cmd.append("--json-mode")
            if parameters:
                cmd.extend(["--parameters", str(parameters)])
            if base_url:
                cmd.extend(["--base-url", str(base_url)])
            if api_key_env:
                cmd.extend(["--api-key-env", str(api_key_env)])
            if limit is not None:
                cmd.extend(["--limit", str(int(limit))])
            if overwrite:
                cmd.append("--overwrite")
            if use_mock:
                cmd.append("--mock")
            commands.append(cmd)

    return commands


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m kyc.bench.run_stage1",
        description="Execute or dry-run a YAML/JSON manifest of Stage 1 benchmark commands.",
    )
    parser.add_argument("--manifest", type=Path, required=True, help="YAML or JSON manifest file.")
    parser.add_argument("--eval-file", type=Path, default=None, help="Override eval JSONL path.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Override output directory.")
    parser.add_argument("--only", type=str, default=None, help="Substring filter on model_id or out_name.")
    parser.add_argument("--overwrite", action="store_true", help="Pass --overwrite to runner.")
    parser.add_argument("--mock", action="store_true", help="Pass --mock to all runner commands.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--fail-fast", action="store_true", help="Stop on first non-zero exit code.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    commands = build_stage1_commands(
        args.manifest,
        eval_file_override=args.eval_file,
        out_dir_override=args.out_dir,
        only=args.only,
        overwrite=args.overwrite,
        mock=args.mock,
    )
    if args.dry_run:
        for cmd in commands:
            print(shlex.join(cmd))
        return 0

    exit_code = 0
    for cmd in commands:
        print(f"Running: {shlex.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, check=False)
        if proc.returncode != 0:
            exit_code = proc.returncode
            if args.fail_fast:
                return exit_code
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
