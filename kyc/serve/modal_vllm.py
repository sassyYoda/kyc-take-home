"""Stage 6 Modal A10G/L4 vLLM (>=0.12, XGrammar) OpenAI-compatible serving scaffold.

Deployment note:
    Modal CLI deployment (``modal deploy kyc/serve/modal_vllm.py``) requires an
    **API Token** (``ak-`` / ``as-``), NOT a Proxy Token (``wk-`` / ``ws-``).

Secrets & environment variables (never hard-code secrets):
    Stored in Modal Secret ``kyc-vllm-secrets`` (and optionally local env):
    - ``KYC_APP_NAME``: Optional Modal App name override (default ``kyc-adjudicator-vllm``).
    - ``KYC_SECRET_NAME``: Optional Modal Secret name override (default ``kyc-vllm-secrets``).
    - ``KYC_SERVED_MODEL_NAME``: Optional public OpenAI model alias passed via ``--served-model-name``.
    - ``KYC_DEFAULT_PROMPT_MODE``: Optional prompt mode from ``kyc.bench.prompts.PROMPT_MODES``
      (e.g. ``compact_checklist``). When set and a request omits any ``role=="system"`` message,
      the corresponding system prompt is prepended without overwriting caller-supplied system prompts.
    - ``KYC_LANGUAGE_MODEL_ONLY``: Set ``1``/``true`` to pass ``--language-model-only`` when supported
      by vLLM (useful for multimodal weights such as Qwen3.5 text-only serving).
    - ``KYC_GPU_MEMORY_UTILIZATION``: Optional vLLM ``--gpu-memory-utilization`` (default ``0.90``).
    - ``KYC_MODEL_ID``: HuggingFace repo ID or mounted Modal Volume path
      (e.g. ``/vol/kyc/models/qwen3-4b-rlvr/merged``; default ``Qwen/Qwen3-4B``).
    - ``KYC_ENDPOINT_TOKEN``: Bearer token required on ``/v1/*`` routes (including weights downloads).
    - ``KYC_ENABLE_SNAPSHOT``: Set ``1``/``true`` for GPU memory snapshot scale-to-zero
      (~$0-$5/wk idle cost); unset/``0`` for always-on ``min_containers=1`` (0ms cold start).
    - ``KYC_MIN_CONTAINERS``: Optional explicit override for ``min_containers``.
    - ``KYC_MAX_CONTAINERS``: Optional max replica count (default ``2``).
    - ``KYC_GPU``: GPU spec (default ``A10G``; set ``L4``/``L40S`` as needed — note L4 has had Modal stockouts).
    - ``KYC_MAX_MODEL_LEN``: vLLM max context length (default ``8192``).
    - ``KYC_SCALEDOWN_WINDOW``: Seconds before scaling idle replica to zero (default ``300``).
    - ``KYC_ENABLE_THINKING``: Set ``1``/``true`` to default Qwen3 ``enable_thinking=True`` (default ``False``).
    - ``KYC_REASONING_PARSER``: vLLM reasoning parser name (defaults to ``"qwen3"`` when
      ``KYC_ENABLE_THINKING=1`` and ``is_qwen3_model(model_id)`` is True).
    - ``KYC_THINKING_TOKEN_BUDGET``: Optional positive integer token budget for ``<think>``
      when ``KYC_ENABLE_THINKING=1`` (wires ``V1ThinkBudgetAdapterLogitsProcessor``).
    - ``KYC_IS_QWEN3``: Explicit ``1``/``true`` override when checkpoint directory names omit ``qwen3``.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)
_THINK_OPEN_PREFIX_RE = re.compile(r"^\s*<think>\s*", re.IGNORECASE)
_DEFAULT_SYSTEM_PROMPT_CACHE: dict[str, str] = {}


def ensure_default_system_prompt(
    payload: Mapping[str, Any],
    default_prompt_mode: str | None,
) -> dict[str, Any]:
    """Prepend the default rubric system prompt when a request omits any ``system`` message.

    Never mutates the caller's mapping or ``messages`` list, and never overwrites
    or appends when a ``role == "system"`` message is already present.
    """
    updated = dict(payload)
    mode = (default_prompt_mode or "").strip()
    if not mode:
        return updated
    messages = updated.get("messages")
    if not isinstance(messages, list) or not messages:
        return updated
    for msg in messages:
        if isinstance(msg, Mapping) and str(msg.get("role") or "").strip().lower() == "system":
            return updated
    system_content = _DEFAULT_SYSTEM_PROMPT_CACHE.get(mode)
    if system_content is None:
        from kyc.bench.prompts import build_messages

        system_content = build_messages("", prompt_mode=mode)[0]["content"]
        _DEFAULT_SYSTEM_PROMPT_CACHE[mode] = system_content
    updated["messages"] = [{"role": "system", "content": system_content}, *messages]
    return updated


def resolve_safe_weight_path(root: Path, rel_path: str) -> tuple[Path | None, int]:
    """Resolve ``rel_path`` strictly inside ``root``; returns ``(path, http_status)``.

    Status is ``200`` for a safe existing regular file, ``403`` for traversal/escape
    attempts, and ``404`` when missing or non-file.
    """
    if not rel_path or "\x00" in rel_path or rel_path.startswith("/") or "\\" in rel_path:
        return None, 403
    root_resolved = root.resolve()
    candidate = (root_resolved / rel_path).resolve()
    if not candidate.is_relative_to(root_resolved):
        return None, 403
    if not candidate.exists() or not candidate.is_file():
        return None, 404
    return candidate, 200


def list_weight_files(root: Path) -> list[dict[str, Any]]:
    """Return sorted relative file paths and sizes for all regular files under ``root``."""
    if not root.is_dir():
        return []
    root_resolved = root.resolve()
    files: list[dict[str, Any]] = []
    for entry in sorted(root_resolved.rglob("*")):
        if not entry.is_file():
            continue
        try:
            resolved = entry.resolve()
            if not resolved.is_relative_to(root_resolved):
                continue
            rel = resolved.relative_to(root_resolved).as_posix()
            size_bytes = resolved.stat().st_size
        except OSError:
            continue
        files.append({"path": rel, "size_bytes": size_bytes})
    return files


def split_reasoning_fallback(
    content: str | None,
    reasoning_content: str | None = None,
) -> tuple[str, str | None]:
    """Safely split on the last ``</think>`` when reasoning parser leaves tags or empty content."""
    text = str(content) if content is not None else ""
    reasoning = reasoning_content.strip() if reasoning_content and reasoning_content.strip() else None

    matches = list(_THINK_CLOSE_RE.finditer(text))
    if matches:
        last = matches[-1]
        pre = _THINK_OPEN_PREFIX_RE.sub("", text[: last.start()]).strip()
        post = text[last.end() :].strip()
        if pre:
            if reasoning is None:
                reasoning = pre
            elif pre not in reasoning:
                reasoning = f"{reasoning}\n\n{pre}"
        return post, reasoning

    if not text.strip() and reasoning:
        r_matches = list(_THINK_CLOSE_RE.finditer(reasoning))
        if r_matches:
            last = r_matches[-1]
            pre = _THINK_OPEN_PREFIX_RE.sub("", reasoning[: last.start()]).strip()
            post = reasoning[last.end() :].strip()
            return post, (pre or None)

    return text, reasoning

try:
    from fastapi import Request as FastAPIRequest  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - CPU-only test environments
    FastAPIRequest = Any  # type: ignore[misc, assignment]

from kyc.schema import load_json_schema

APP_NAME: Final[str] = "kyc-adjudicator-vllm"
MODAL_SECRET_NAME: Final[str] = "kyc-vllm-secrets"
MODAL_VOLUME_NAME: Final[str] = "kyc-take-home-vol"
MODAL_VOLUME_MOUNT_PATH: Final[str] = "/vol/kyc"
DEFAULT_MODEL_ID: Final[str] = "Qwen/Qwen3-4B"
DEFAULT_GPU: Final[str] = "A10G"
MIN_VLLM_VERSION: Final[str] = "0.12.0"

PUBLISHED_SCHEMA: Final[dict[str, Any]] = load_json_schema()

DEFAULT_RESPONSE_FORMAT: Final[dict[str, Any]] = {
    "type": "json_schema",
    "json_schema": {
        "name": "KYCDecision",
        "schema": PUBLISHED_SCHEMA,
        "strict": False,
    },
}


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def build_serving_config(
    env: Mapping[str, str] | None = None,
    *,
    snapshot_override: bool | None = None,
) -> dict[str, Any]:
    """Resolve Modal vLLM deployment config from environment variables without importing modal."""
    source = os.environ if env is None else env
    app_name = (source.get("KYC_APP_NAME") or APP_NAME).strip() or APP_NAME
    secret_name = (source.get("KYC_SECRET_NAME") or MODAL_SECRET_NAME).strip() or MODAL_SECRET_NAME
    enable_snapshot = (
        snapshot_override
        if snapshot_override is not None
        else _parse_bool(source.get("KYC_ENABLE_SNAPSHOT"), default=False)
    )
    raw_min = source.get("KYC_MIN_CONTAINERS")
    if raw_min is not None and raw_min.strip() != "":
        min_containers = max(0, int(raw_min))
    else:
        min_containers = 0 if enable_snapshot else 1

    max_containers = max(min_containers, int(source.get("KYC_MAX_CONTAINERS") or "2"))
    scaledown_window = max(30, int(source.get("KYC_SCALEDOWN_WINDOW") or "300"))
    max_model_len = max(1024, int(source.get("KYC_MAX_MODEL_LEN") or "8192"))
    gpu = (source.get("KYC_GPU") or DEFAULT_GPU).strip()
    model_id = (source.get("KYC_MODEL_ID") or DEFAULT_MODEL_ID).strip()
    served_model_name = (source.get("KYC_SERVED_MODEL_NAME") or "").strip() or None
    default_prompt_mode = (source.get("KYC_DEFAULT_PROMPT_MODE") or "").strip() or None
    if default_prompt_mode is not None:
        from kyc.bench.prompts import PROMPT_MODES

        if default_prompt_mode not in PROMPT_MODES:
            raise ValueError(
                f"Unsupported KYC_DEFAULT_PROMPT_MODE={default_prompt_mode!r}; expected one of {PROMPT_MODES}."
            )
    language_model_only = _parse_bool(source.get("KYC_LANGUAGE_MODEL_ONLY"), default=False)
    raw_gpu_util = (source.get("KYC_GPU_MEMORY_UTILIZATION") or "").strip()
    gpu_memory_utilization = float(raw_gpu_util) if raw_gpu_util else 0.90
    if not (0.1 <= gpu_memory_utilization <= 0.98):
        raise ValueError(
            f"KYC_GPU_MEMORY_UTILIZATION must be in [0.1, 0.98], got {gpu_memory_utilization}."
        )
    enable_thinking = _parse_bool(source.get("KYC_ENABLE_THINKING"), default=False)
    raw_parser = (source.get("KYC_REASONING_PARSER") or "").strip()
    if raw_parser:
        reasoning_parser: str | None = raw_parser
    elif enable_thinking and is_qwen3_model(model_id, env=source):
        reasoning_parser = "qwen3"
    else:
        reasoning_parser = None
    raw_budget = (source.get("KYC_THINKING_TOKEN_BUDGET") or "").strip()
    thinking_token_budget = max(0, int(raw_budget)) if raw_budget else 0
    logits_processor = (
        "kyc.serve.modal_bench_v3:V1ThinkBudgetAdapterLogitsProcessor"
        if (enable_thinking and thinking_token_budget > 0)
        else None
    )

    return {
        "app_name": app_name,
        "secret_name": secret_name,
        "volume_name": MODAL_VOLUME_NAME,
        "volume_mount_path": MODAL_VOLUME_MOUNT_PATH,
        "model_id": model_id,
        "served_model_name": served_model_name,
        "default_prompt_mode": default_prompt_mode,
        "language_model_only": language_model_only,
        "gpu_memory_utilization": gpu_memory_utilization,
        "gpu": gpu,
        "min_vllm_version": MIN_VLLM_VERSION,
        "guided_decoding_backend": "xgrammar",
        "enable_thinking": enable_thinking,
        "reasoning_parser": reasoning_parser,
        "thinking_token_budget": thinking_token_budget,
        "logits_processor": logits_processor,
        "enable_snapshot": enable_snapshot,
        "min_containers": min_containers,
        "max_containers": max_containers,
        "scaledown_window": scaledown_window,
        "max_model_len": max_model_len,
        "endpoints": [
            "/v1/chat/completions",
            "/v1/models",
            "/v1/weights/manifest",
            "/v1/weights/files/{file_path}",
            "/health",
        ],
        "auth_required_env": "KYC_ENDPOINT_TOKEN",
    }


def should_reload_volume(model_id: str) -> bool:
    """Return True when ``model_id`` resides on the mounted Modal Volume."""
    return model_id.startswith(MODAL_VOLUME_MOUNT_PATH)


def is_qwen3_model(
    model_id: str | None,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True for Qwen3 / Qwen3.5 model IDs or local/volume checkpoint directories."""
    source = os.environ if env is None else env
    raw_flag = source.get("KYC_IS_QWEN3")
    if raw_flag is not None and raw_flag.strip() != "":
        return _parse_bool(raw_flag, default=False)

    text = (model_id or "").strip()
    if "qwen3" in text.lower():
        return True

    if text:
        model_dir = Path(text)
        if model_dir.is_dir():
            cfg_path = model_dir / "config.json"
            if cfg_path.is_file():
                try:
                    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    cfg = {}
                if isinstance(cfg, dict):
                    model_type = str(cfg.get("model_type") or "").lower()
                    if "qwen3" in model_type:
                        return True
                    architectures = cfg.get("architectures") or []
                    if isinstance(architectures, list) and any(
                        "qwen3" in str(arch).lower() for arch in architectures
                    ):
                        return True
    return False


def is_streaming_request(payload: Mapping[str, Any]) -> bool:
    """Return True when the caller requested OpenAI SSE streaming (``stream=True``)."""
    return bool(payload.get("stream"))


async def iter_sse_chunks(
    url: str,
    payload: Mapping[str, Any],
    *,
    timeout: float = 180.0,
    transport: Any = None,
) -> Any:
    """Async generator proxying upstream vLLM SSE byte chunks for ``stream=True`` requests."""
    import httpx

    client_kwargs: dict[str, Any] = {"timeout": timeout}
    if transport is not None:
        client_kwargs["transport"] = transport
    async with httpx.AsyncClient(**client_kwargs) as client:
        async with client.stream("POST", url, json=dict(payload)) as resp:
            async for chunk in resp.aiter_bytes():
                if chunk:
                    yield chunk


def inject_response_format(
    payload: Mapping[str, Any],
    *,
    schema: dict[str, Any] | None = None,
    schema_name: str = "KYCDecision",
    strict: bool = False,
    force: bool = False,
    default_model: str | None = None,
    enable_thinking: bool | None = None,
    thinking_token_budget: int | None = None,
    model_is_qwen3: bool | None = None,
) -> dict[str, Any]:
    """Return a copy of a chat-completions payload with Draft 2020-12 JSON Schema enforcement.

    Injects ``response_format`` whenever the caller omits it (or sets it to ``None``),
    or unconditionally when ``force=True``. For Qwen3 / Qwen3.5 models, also defaults
    ``chat_template_kwargs={"enable_thinking": <KYC_ENABLE_THINKING or False>}``
    when omitted. Never mutates the input mapping.
    """
    updated = dict(payload)
    if default_model and not updated.get("model"):
        updated["model"] = default_model

    if force or updated.get("response_format") is None:
        target_schema = PUBLISHED_SCHEMA if schema is None else schema
        updated["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema_name,
                "schema": target_schema,
                "strict": strict,
            },
        }

    effective_model = str(updated.get("model") or default_model or "")
    treat_as_qwen3 = is_qwen3_model(effective_model) if model_is_qwen3 is None else bool(model_is_qwen3)
    if treat_as_qwen3 and updated.get("chat_template_kwargs") is None:
        default_enable_thinking = (
            _parse_bool(os.environ.get("KYC_ENABLE_THINKING"), default=False)
            if enable_thinking is None
            else bool(enable_thinking)
        )
        updated["chat_template_kwargs"] = {"enable_thinking": default_enable_thinking}
    if (
        updated.get("thinking_token_budget") is None
        and thinking_token_budget is not None
        and int(thinking_token_budget) > 0
    ):
        ck = updated.get("chat_template_kwargs")
        if isinstance(ck, Mapping) and ck.get("enable_thinking") is True:
            updated["thinking_token_budget"] = int(thinking_token_budget)
    return updated


def verify_bearer_token(auth_header: str | None, expected_token: str | None) -> bool:
    """Constant-time Bearer token check; fails closed when ``expected_token`` is unset."""
    if not expected_token:
        return False
    if not auth_header:
        return False
    parts = auth_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    provided = parts[1].strip()
    if not provided:
        return False
    return hmac.compare_digest(provided, expected_token)


# ---------------------------------------------------------------------------
# Modal deployment definition (guarded so CPU-only test environments import cleanly)
# ---------------------------------------------------------------------------

try:
    import modal  # type: ignore[import-not-found]
except ImportError:
    modal = None


if modal is not None:
    _CFG = build_serving_config()

    vllm_image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            f"vllm>={MIN_VLLM_VERSION}",
            "xgrammar>=0.1.18",
            "transformers>=4.48",
            "fastapi>=0.115",
            "httpx>=0.27",
            "pydantic>=2.7",
            "jsonschema>=4.20",
        )
        .add_local_python_source("kyc")
    )

    app = modal.App(name=_CFG["app_name"], image=vllm_image)
    kyc_volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=True)

    _cls_kwargs: dict[str, Any] = {
        "gpu": _CFG["gpu"],
        "secrets": [modal.Secret.from_name(_CFG["secret_name"])],
        "volumes": {MODAL_VOLUME_MOUNT_PATH: kyc_volume},
        "min_containers": _CFG["min_containers"],
        "max_containers": _CFG["max_containers"],
        "scaledown_window": _CFG["scaledown_window"],
        "timeout": 600,
    }
    if _CFG["enable_snapshot"]:
        _cls_kwargs["enable_memory_snapshot"] = True
        _cls_kwargs["experimental_options"] = {"enable_gpu_snapshot": True}

    @app.cls(**_cls_kwargs)
    @modal.concurrent(max_inputs=32)
    class KYCVLLMServer:
        """OpenAI-compatible vLLM (>=0.12, XGrammar) server behind Bearer auth."""

        @modal.enter(snap=_CFG["enable_snapshot"])
        def start_engine(self) -> None:
            import subprocess
            import time

            import httpx

            self.model_id = os.environ.get("KYC_MODEL_ID") or DEFAULT_MODEL_ID
            self.endpoint_token = os.environ.get("KYC_ENDPOINT_TOKEN", "")
            self.vllm_port = 8001
            self.vllm_base_url = f"http://127.0.0.1:{self.vllm_port}"

            if should_reload_volume(self.model_id):
                kyc_volume.reload()

            cfg = build_serving_config()
            max_model_len = str(cfg["max_model_len"])
            self.served_model_name = cfg["served_model_name"] or self.model_id
            self.explicit_served_model_name = cfg["served_model_name"]
            self.default_prompt_mode = cfg["default_prompt_mode"]
            self.language_model_only = bool(cfg["language_model_only"])
            self.gpu_memory_utilization = float(cfg["gpu_memory_utilization"])
            self.enable_thinking = bool(cfg["enable_thinking"])
            self.reasoning_parser = cfg["reasoning_parser"]
            self.thinking_token_budget = int(cfg["thinking_token_budget"])
            self.is_qwen3 = is_qwen3_model(self.model_id)
            lp_spec = cfg["logits_processor"]

            chat_template_path: str | None = None
            if self.enable_thinking:
                try:
                    from kyc.serve.modal_bench_v3 import prepare_thinking_chat_template_file

                    chat_template_path = prepare_thinking_chat_template_file(self.model_id)
                except Exception as exc:
                    print(f"[modal_vllm] WARN: chat_template patch skipped: {exc}", flush=True)

            cli_help_text = ""
            if lp_spec or self.language_model_only:
                try:
                    help_proc = subprocess.run(
                        ["python3", "-m", "vllm.entrypoints.openai.api_server", "--help-all"],
                        capture_output=True,
                        text=True,
                        timeout=15,
                        check=False,
                    )
                    cli_help_text = help_proc.stdout + help_proc.stderr
                    if "--logits-processors" not in cli_help_text and lp_spec:
                        help_proc2 = subprocess.run(
                            ["python3", "-m", "vllm.entrypoints.openai.api_server", "--help"],
                            capture_output=True,
                            text=True,
                            timeout=15,
                            check=False,
                        )
                        cli_help_text = cli_help_text + "\n" + help_proc2.stdout + help_proc2.stderr
                except Exception as exc:
                    print(f"[modal_vllm] WARN: vLLM CLI flag check failed: {exc}", flush=True)

            use_lp = bool(lp_spec and "--logits-processors" in cli_help_text)
            use_lm_only = bool(self.language_model_only and "--language-model-only" in cli_help_text)
            self.using_logits_processor = use_lp

            def _build_cmd(with_lp: bool) -> list[str]:
                base_cmd = [
                    "python3",
                    "-m",
                    "vllm.entrypoints.openai.api_server",
                    "--model",
                    self.model_id,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.vllm_port),
                    "--max-model-len",
                    max_model_len,
                    "--dtype",
                    "bfloat16",
                    "--gpu-memory-utilization",
                    str(self.gpu_memory_utilization),
                    "--enable-prefix-caching",
                    "--enable-chunked-prefill",
                ]
                if self.explicit_served_model_name:
                    base_cmd.extend(["--served-model-name", self.explicit_served_model_name])
                if use_lm_only:
                    base_cmd.append("--language-model-only")
                if self.reasoning_parser:
                    base_cmd.extend(["--reasoning-parser", str(self.reasoning_parser)])
                if with_lp and lp_spec:
                    base_cmd.extend(["--logits-processors", str(lp_spec)])
                if chat_template_path:
                    base_cmd.extend(["--chat-template", chat_template_path])
                return base_cmd

            proc_env = dict(os.environ)
            if self.thinking_token_budget > 0:
                proc_env["KYC_THINKING_TOKEN_BUDGET"] = str(self.thinking_token_budget)

            print(
                f"[modal_vllm] model={self.model_id} served_model_name={self.served_model_name} "
                f"default_prompt_mode={self.default_prompt_mode} is_qwen3={self.is_qwen3} "
                f"reasoning_parser={self.reasoning_parser} enable_thinking={self.enable_thinking} "
                f"thinking_token_budget={self.thinking_token_budget} "
                f"logits_processor={lp_spec if use_lp else None} language_model_only={use_lm_only} "
                f"chat_template={chat_template_path}",
                flush=True,
            )
            self.proc = subprocess.Popen(_build_cmd(with_lp=use_lp), env=proc_env)

            deadline = time.time() + 420.0
            while time.time() < deadline:
                if self.proc.poll() is not None:
                    if use_lp:
                        print(
                            f"[modal_vllm] WARN: vLLM exited ({self.proc.returncode}) with "
                            f"--logits-processors {lp_spec}; retrying with native thinking_token_budget only.",
                            flush=True,
                        )
                        use_lp = False
                        self.using_logits_processor = False
                        self.proc = subprocess.Popen(_build_cmd(with_lp=False), env=proc_env)
                        time.sleep(2.0)
                        continue
                    raise RuntimeError(f"vLLM process exited early with code {self.proc.returncode}")
                try:
                    resp = httpx.get(f"{self.vllm_base_url}/health", timeout=2.0)
                    if resp.status_code == 200:
                        # 1-request XGrammar warmup on boot (non-thinking) so schema compiles immediately.
                        try:
                            warmup_payload = inject_response_format(
                                {
                                    "model": self.served_model_name,
                                    "messages": [{"role": "user", "content": "Warmup"}],
                                    "temperature": 0.0,
                                    "max_tokens": 16,
                                },
                                schema=PUBLISHED_SCHEMA,
                                schema_name="KYCDecision",
                                strict=False,
                                force=True,
                                default_model=self.served_model_name,
                                enable_thinking=False,
                                model_is_qwen3=self.is_qwen3,
                            )
                            httpx.post(
                                f"{self.vllm_base_url}/v1/chat/completions",
                                json=warmup_payload,
                                timeout=90.0,
                            )
                        except Exception as exc:  # pragma: no cover - defensive warmup
                            print(f"[warn] XGrammar boot warmup skipped: {exc}", flush=True)
                        return
                except httpx.HTTPError:
                    pass
                time.sleep(2.0)
            raise TimeoutError("Timed out waiting for local vLLM server to report /health=200.")

        @modal.exit()
        def stop_engine(self) -> None:
            proc = getattr(self, "proc", None)
            if proc is not None and proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)

        @modal.asgi_app()
        def api(self) -> Any:
            import httpx
            from fastapi import FastAPI, HTTPException, Request
            from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

            web_app = FastAPI(title="Zorbe KYC Adjudicator vLLM Gateway")

            def _require_auth(request: FastAPIRequest) -> None:
                if not verify_bearer_token(
                    request.headers.get("authorization"),
                    self.endpoint_token,
                ):
                    raise HTTPException(status_code=401, detail="Invalid or missing Bearer token.")

            @web_app.get("/health")
            async def health() -> dict[str, Any]:
                return {
                    "status": "ok",
                    "model_id": self.model_id,
                    "served_model_name": getattr(self, "served_model_name", self.model_id),
                    "default_prompt_mode": getattr(self, "default_prompt_mode", None),
                    "gpu": _CFG["gpu"],
                    "min_containers": _CFG["min_containers"],
                    "max_containers": _CFG["max_containers"],
                    "scaledown_window": _CFG["scaledown_window"],
                    "volume_mount_path": MODAL_VOLUME_MOUNT_PATH,
                    "guided_decoding_backend": "xgrammar",
                    "enable_thinking": getattr(self, "enable_thinking", False),
                    "reasoning_parser": getattr(self, "reasoning_parser", None),
                    "weights_manifest_path": "/v1/weights/manifest",
                }

            @web_app.get("/v1/models")
            async def list_models(request: FastAPIRequest) -> Any:
                _require_auth(request)
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.get(f"{self.vllm_base_url}/v1/models")
                    return JSONResponse(status_code=resp.status_code, content=resp.json())

            @web_app.get("/v1/weights/manifest")
            async def weights_manifest(request: FastAPIRequest) -> Any:
                _require_auth(request)
                root = Path(self.model_id)
                if not root.is_dir():
                    raise HTTPException(
                        status_code=404,
                        detail=f"Weights directory not mounted locally: {self.model_id}",
                    )
                files = list_weight_files(root)
                return {
                    "served_model_name": getattr(self, "served_model_name", self.model_id),
                    "model_id": self.model_id,
                    "base_path": str(root.resolve()),
                    "file_count": len(files),
                    "total_bytes": sum(item["size_bytes"] for item in files),
                    "files": files,
                }

            @web_app.get("/v1/weights/files/{file_path:path}")
            async def weights_file(file_path: str, request: FastAPIRequest) -> Any:
                _require_auth(request)
                root = Path(self.model_id)
                if not root.is_dir():
                    raise HTTPException(status_code=404, detail="Weights directory not found.")
                resolved, status = resolve_safe_weight_path(root, file_path)
                if status == 403:
                    raise HTTPException(status_code=403, detail="Forbidden file path.")
                if resolved is None or status == 404:
                    raise HTTPException(status_code=404, detail="File not found.")
                media_type = (
                    "application/json"
                    if resolved.suffix.lower() == ".json"
                    else "application/octet-stream"
                )
                return FileResponse(
                    path=resolved,
                    filename=resolved.name,
                    media_type=media_type,
                )

            @web_app.post("/v1/chat/completions")
            async def chat_completions(request: FastAPIRequest) -> Any:
                _require_auth(request)
                raw_payload = await request.json()
                if not isinstance(raw_payload, dict):
                    raise HTTPException(status_code=400, detail="Request body must be a JSON object.")
                # Prepend default KYC system rubric only when caller omitted system role.
                with_sys = ensure_default_system_prompt(
                    raw_payload,
                    getattr(self, "default_prompt_mode", None),
                )
                # Enforce Draft 2020-12 KYCDecision JSON Schema whenever omitted by caller,
                # and wire thinking defaults cleanly for Qwen3 / Qwen3.5 aliases.
                payload = inject_response_format(
                    with_sys,
                    schema=PUBLISHED_SCHEMA,
                    schema_name="KYCDecision",
                    strict=False,
                    force=False,
                    default_model=getattr(self, "served_model_name", self.model_id),
                    enable_thinking=getattr(self, "enable_thinking", None),
                    thinking_token_budget=getattr(self, "thinking_token_budget", None),
                    model_is_qwen3=getattr(self, "is_qwen3", None),
                )
                target_url = f"{self.vllm_base_url}/v1/chat/completions"
                if is_streaming_request(payload):
                    return StreamingResponse(
                        iter_sse_chunks(target_url, payload, timeout=180.0),
                        media_type="text/event-stream",
                        headers={
                            "Cache-Control": "no-cache",
                            "X-Accel-Buffering": "no",
                        },
                    )
                async with httpx.AsyncClient(timeout=180.0) as client:
                    resp = await client.post(target_url, json=payload)
                    try:
                        body = resp.json()
                    except Exception:
                        return JSONResponse(
                            status_code=resp.status_code,
                            content={"error": {"message": resp.text[:1000]}},
                        )
                    if isinstance(body, dict) and resp.status_code == 200:
                        choices = body.get("choices")
                        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                            msg = choices[0].get("message")
                            if isinstance(msg, dict):
                                raw_r = msg.get("reasoning_content") or msg.get("reasoning")
                                clean_c, clean_r = split_reasoning_fallback(
                                    msg.get("content"),
                                    str(raw_r) if raw_r is not None else None,
                                )
                                msg["content"] = clean_c
                                if clean_r is not None:
                                    msg["reasoning_content"] = clean_r
                    return JSONResponse(status_code=resp.status_code, content=body)

            return web_app


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect Modal A10G/L4 vLLM deployment config (deploy with `modal deploy kyc/serve/modal_vllm.py`)."
    )
    parser.add_argument(
        "--snapshot",
        action="store_true",
        help="Enable GPU memory snapshot scale-to-zero mode in resolved config preview.",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Print resolved serving configuration JSON and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = build_serving_config(snapshot_override=True if args.snapshot else None)
    cfg["modal_installed"] = modal is not None
    cfg["schema_title"] = PUBLISHED_SCHEMA.get("title")
    cfg["deploy_note"] = (
        "Deploy with `modal deploy kyc/serve/modal_vllm.py` using an API Token (ak-/as-), "
        "NOT a Proxy Token (wk-/ws-)."
    )
    print(json.dumps(cfg, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
