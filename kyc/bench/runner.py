"""Unified async multi-provider benchmark runner for KYC case adjudication.

Supports:
- OpenAI-compatible Chat Completions (OpenAI, OpenRouter, Together, Fireworks,
  DeepSeek, Zhipu/GLM, Lambda Inference, local/hosted vLLM) via ``httpx``.
- Anthropic Messages API directly via ``httpx``.
- Google Gemini ``generateContent`` API directly via ``httpx``.
- Offline ``--mock`` mode (zero network or API key required) for CI/smoke tests.

Features:
- Minimal ``.env`` loader (never overrides existing environment variables).
- Automatic resume from existing ``--out`` JSONL unless ``--overwrite`` is set.
- Exponential backoff retries on transient HTTP 429/5xx and transport failures.
- Extraction of ``reasoning_content`` and ``<think>...</think>`` traces.
- Strict schema validation against ``KYCDecision`` and approximate cost tracking.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import httpx
from pydantic import ValidationError

from kyc.bench.prompts import PROMPT_MODES, build_messages
from kyc.schema import (
    Decision,
    EvalCase,
    KYCDecision,
    ModelPredictionRecord,
    RiskTierLevel,
    load_json_schema,
)

SUPPORTED_PROVIDERS: Final[tuple[str, ...]] = (
    "auto",
    "openai",
    "anthropic",
    "gemini",
    "openrouter",
    "together",
    "fireworks",
    "deepseek",
    "zhipu",
    "lambda",
    "vllm",
)

RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
ANTHROPIC_VERSION: Final[str] = "2023-06-01"

# Approximate USD pricing per 1M tokens: (input_usd, output_usd).
# Ordered/matched by longest lowercase substring so specific variants beat prefixes.
DEFAULT_PRICING_PER_1M: Final[dict[str, tuple[float, float]]] = {
    # OpenAI (2025-2026)
    "gpt-6.3-astra": (8.00, 40.00),  # Dec 2026 standard <=272K context API pricing
    "gpt-5.4": (2.50, 15.00),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5": (1.25, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "o4-mini": (1.10, 4.40),
    "o3-mini": (1.10, 4.40),
    "o3": (2.00, 8.00),
    "o1-mini": (1.10, 4.40),
    "o1": (15.00, 60.00),
    # Anthropic (2025-2026; 5.x rates are estimates — verify on billing dashboard)
    "claude-opus-5": (5.00, 25.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-haiku-5": (0.80, 4.00),
    "claude-fable-5": (3.00, 15.00),
    "claude-opus-4": (15.00, 75.00),
    "claude-sonnet-4": (3.00, 15.00),
    "claude-haiku-4": (0.80, 4.00),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    # Google Gemini (2025-2026)
    "gemini-4-carbon": (4.00, 20.00),  # Dec 2026 Gemini 4 Carbon standard API pricing
    "gemini-4-neon": (3.00, 15.00),    # Dec 2026 AI Studio / Vertex standard (incl. thinking tokens)
    "gemini-3.1-pro": (2.00, 12.00),
    "gemini-3-pro": (2.00, 12.00),
    "gemini-3-flash": (0.50, 3.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash": (0.10, 0.40),
    # Together serverless live (Dec 2026)
    "qwen-2-1.5b-instruct": (0.10, 0.10),
    "muse-glimmer-30b": (0.35, 1.50),
    "muse-spark-open-816b": (1.25, 4.25),
    "kimi-k3.1-pro": (2.00, 10.00),
    "minimax-m3.1-flash": (0.15, 0.60),
    "inkling-2-small": (0.30, 1.00),
    # Qwen (hosted API / router averages)
    "qwen3.5-397b": (0.60, 3.60),
    "qwen3.5-9b": (0.17, 0.25),
    "qwen3-235b": (0.22, 0.88),
    "qwen3-32b": (0.10, 0.30),
    "qwen2.5-72b": (0.35, 0.40),
    "qwen-max": (1.60, 6.40),
    "qwen-plus": (0.40, 1.20),
    # Google Gemma (Together live)
    "gemma-4-31b": (0.39, 0.97),
    # DeepSeek (2025-2026 Together live)
    "deepseek-v4.1-flash-1214": (0.24, 0.96),
    "deepseek-v4.1-flash": (0.30, 1.20),
    "deepseek-reasoner": (0.55, 2.19),
    "deepseek-r1": (0.55, 2.19),
    "deepseek-chat": (0.27, 1.10),
    "deepseek-v3": (0.27, 1.10),
    # Zhipu / GLM (2026 Together live)
    "glm-5.3-flash": (0.15, 0.50),
    "glm-5.3": (1.26, 3.96),
    "glm-5.2": (1.40, 4.40),
    "glm-5.1": (1.40, 4.40),
    "glm-5": (1.00, 3.20),
    "glm-4.5-air": (0.20, 1.10),
    "glm-4.5": (0.60, 2.20),
    "glm-4-plus": (0.70, 0.70),
    "glm-4-flash": (0.00, 0.00),
    "glm-4": (0.50, 0.50),
}


@dataclass(frozen=True)
class ProviderSpec:
    """Routing configuration for a single provider."""

    name: str
    protocol: str  # "openai_compat" | "anthropic" | "gemini"
    default_base_url: str
    default_api_key_env: str | None
    allow_missing_key: bool = False


PROVIDER_SPECS: Final[dict[str, ProviderSpec]] = {
    "openai": ProviderSpec(
        "openai", "openai_compat", "https://api.openai.com/v1", "OPENAI_API_KEY"
    ),
    "openrouter": ProviderSpec(
        "openrouter", "openai_compat", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"
    ),
    "together": ProviderSpec(
        "together", "openai_compat", "https://api.together.xyz/v1", "TOGETHER_API_KEY"
    ),
    "fireworks": ProviderSpec(
        "fireworks",
        "openai_compat",
        "https://api.fireworks.ai/inference/v1",
        "FIREWORKS_API_KEY",
    ),
    "deepseek": ProviderSpec(
        "deepseek", "openai_compat", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"
    ),
    "zhipu": ProviderSpec(
        "zhipu", "openai_compat", "https://open.bigmodel.cn/api/paas/v4", "ZHIPU_API_KEY"
    ),
    "lambda": ProviderSpec(
        "lambda", "openai_compat", "https://api.lambda.ai/v1", "LAMBDA_API_KEY"
    ),
    "vllm": ProviderSpec(
        "vllm",
        "openai_compat",
        "http://localhost:8000/v1",
        "KYC_ENDPOINT_TOKEN",
        allow_missing_key=True,
    ),
    "anthropic": ProviderSpec(
        "anthropic", "anthropic", "https://api.anthropic.com/v1", "ANTHROPIC_API_KEY"
    ),
    "gemini": ProviderSpec(
        "gemini",
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta",
        "GEMINI_API_KEY",
    ),
}

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def load_dotenv(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE pairs from a ``.env`` file without overriding existing env vars."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        os.environ.setdefault(key, val)


def resolve_provider(provider: str, model_id: str, base_url: str | None = None) -> str:
    """Resolve ``auto`` provider from model identifier or explicit base URL."""
    if provider != "auto":
        if provider not in PROVIDER_SPECS:
            raise ValueError(f"Unsupported provider {provider!r}; expected one of {SUPPORTED_PROVIDERS}.")
        return provider

    if base_url:
        lower_url = base_url.lower()
        if "anthropic" in lower_url:
            return "anthropic"
        if "googleapis" in lower_url:
            return "gemini"
        return "vllm"

    lower = model_id.lower()
    if "claude" in lower:
        return "anthropic"
    if "gemini" in lower:
        return "gemini"
    if "deepseek" in lower and "/" not in lower:
        return "deepseek"
    if lower.startswith("glm"):
        return "zhipu"
    if "/" in model_id and os.environ.get("OPENROUTER_API_KEY"):
        return "openrouter"
    if any(lower.startswith(prefix) for prefix in ("gpt-", "o1", "o3", "o4")):
        return "openai"
    return "openai"


def lookup_pricing_per_1m(
    model_id: str,
    input_override: float | None = None,
    output_override: float | None = None,
) -> tuple[float, float]:
    """Return ``(input_usd_per_1m, output_usd_per_1m)`` for ``model_id``."""
    lower = model_id.lower()
    # Check exact or longest substring match so e.g. gpt-4o-mini beats gpt-4o.
    default_in, default_out = 0.0, 0.0
    for key in sorted(DEFAULT_PRICING_PER_1M, key=len, reverse=True):
        if key in lower:
            default_in, default_out = DEFAULT_PRICING_PER_1M[key]
            break
    in_cost = default_in if input_override is None else input_override
    out_cost = default_out if output_override is None else output_override
    return in_cost, out_cost


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    input_cost_per_1m: float,
    output_cost_per_1m: float,
) -> float:
    """Compute approximate USD cost from token counts and per-1M pricing."""
    cost = (input_tokens * input_cost_per_1m + output_tokens * output_cost_per_1m) / 1_000_000.0
    return round(cost, 8)


def _extract_balanced_json_objects(text: str) -> list[dict[str, Any]]:
    """Scan ``text`` for balanced ``{...}`` JSON objects while respecting strings."""
    objects: list[dict[str, Any]] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        in_string = False
        escaped = False
        for j in range(i, n):
            ch = text[j]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[i : j + 1]
                        try:
                            parsed = json.loads(candidate)
                        except json.JSONDecodeError:
                            break
                        if isinstance(parsed, dict):
                            objects.append(parsed)
                        i = j
                        break
        i += 1
    return objects


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract a single JSON dict from raw model text (plain, fenced, or embedded)."""
    stripped = text.strip()
    if not stripped:
        return None
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    for match in _FENCE_RE.finditer(stripped):
        candidate = match.group(1).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    objs = _extract_balanced_json_objects(stripped)
    if objs:
        return objs[-1]
    return None


def extract_reasoning_and_json(
    raw_text: str,
    reasoning_content: str | None = None,
) -> tuple[str | None, dict[str, Any] | None, bool, str | None]:
    """Separate reasoning trace (``reasoning_content`` or ``<think>``) and validate JSON.

    Returns ``(reasoning_trace, parsed_output, schema_valid, validation_error)``.
    """
    think_chunks = [m.group(1).strip() for m in _THINK_RE.finditer(raw_text) if m.group(1).strip()]
    body = _THINK_RE.sub("", raw_text).strip()

    trace_parts: list[str] = []
    if reasoning_content and reasoning_content.strip():
        trace_parts.append(reasoning_content.strip())
    trace_parts.extend(think_chunks)
    trace: str | None = "\n\n".join(trace_parts) if trace_parts else None

    parsed = extract_json_object(body)
    if parsed is None:
        return trace, None, False, "No valid JSON object found in model response."

    try:
        validated = KYCDecision.model_validate(parsed)
        return trace, validated.model_dump(mode="json"), True, None
    except ValidationError as exc:
        return trace, parsed, False, exc.errors()[0].get("msg", str(exc)) if exc.errors() else str(exc)


def load_eval_cases(path: Path, limit: int | None = None) -> list[EvalCase]:
    """Load ``EvalCase`` JSONL records from disk."""
    cases: list[EvalCase] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                cases.append(EvalCase.model_validate_json(line))
            except ValidationError as exc:
                raise ValueError(f"Invalid EvalCase on line {line_no} of {path}: {exc}") from exc
            if limit is not None and len(cases) >= limit:
                break
    return cases


def load_completed_case_ids(out_path: Path) -> set[str]:
    """Read already-written ``case_id`` values from ``out_path`` for automatic resume."""
    completed: set[str] = set()
    if not out_path.is_file():
        return completed
    with out_path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            case_id = obj.get("case_id")
            if isinstance(case_id, str) and case_id:
                completed.add(case_id)
    return completed


def _build_mock_record(
    case: EvalCase,
    index: int,
    *,
    model_id: str,
    stage: str,
    prompt_mode: str,
    parameters: str | None,
    mock_mode: str,
) -> ModelPredictionRecord:
    """Create a deterministic offline mock prediction record from ``case``."""
    payload = case.ground_truth.model_dump(mode="json")
    if mock_mode == "perturbed":
        # Intentionally perturb a deterministic subset for pipeline smoke tests.
        if index % 4 == 0:
            flipped = {
                Decision.APPROVE.value: Decision.ESCALATE.value,
                Decision.ESCALATE.value: Decision.APPROVE.value,
                Decision.REJECT.value: Decision.ESCALATE.value,
            }
            payload["decision"] = flipped[payload["decision"]]
        if index % 5 == 0 and payload["required_actions"]:
            payload["required_actions"] = payload["required_actions"][:-1]
        if index % 6 == 0:
            payload["risk_tier"]["tier"] = (
                RiskTierLevel.MEDIUM.value
                if payload["risk_tier"]["tier"] != RiskTierLevel.MEDIUM.value
                else RiskTierLevel.HIGH.value
            )

    json_str = json.dumps(payload)
    if prompt_mode == "checklist_reasoning":
        raw = (
            "<think>\n"
            f"1. Hygiene: Mock inspection for {case.case_id}.\n"
            "2. Identity & MRZ: Checked mock document fields and expiry.\n"
            "3. PoA: Checked mock address format and recency.\n"
            f"4. Screening: Reviewed {len(case.packet_structured.screening_hits)} candidate hit(s).\n"
            f"5. Risk & Gate: tier={payload['risk_tier']['tier']}, decision={payload['decision']}.\n"
            "</think>\n"
            f"{json_str}"
        )
    else:
        raw = json_str

    trace, parsed, schema_valid, err = extract_reasoning_and_json(raw)
    if mock_mode == "invalid" and index % 3 == 0:
        raw = "NOT_VALID_JSON"
        trace, parsed, schema_valid, err = extract_reasoning_and_json(raw)

    return ModelPredictionRecord(
        case_id=case.case_id,
        model_id=model_id,
        stage=stage,
        prompt_mode=prompt_mode,
        raw_response=raw,
        reasoning_trace=trace,
        parsed_output=parsed,
        schema_valid=schema_valid,
        latency_ms=12.5,
        input_tokens=max(100, len(case.packet_text) // 4),
        output_tokens=max(60, len(raw) // 4),
        cost_usd=0.0,
        error=err,
        parameters=parameters,
    )


async def _post_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    max_retries: int,
) -> dict[str, Any]:
    """POST JSON with exponential backoff on HTTP 429/5xx and transient errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
                retry_after = resp.headers.get("retry-after")
                delay = (
                    float(retry_after)
                    if retry_after and retry_after.replace(".", "", 1).isdigit()
                    else min(30.0, (1.5**attempt) * 1.0) + random.uniform(0.0, 0.5)
                )
                await asyncio.sleep(delay)
                continue
            resp.raise_for_status()
            return resp.json()
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            delay = min(30.0, (1.5**attempt) * 1.0) + random.uniform(0.0, 0.5)
            await asyncio.sleep(delay)
        except httpx.HTTPStatusError as exc:
            last_exc = exc
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Request failed without an exception.")


def _parse_openai_response(data: dict[str, Any]) -> tuple[str, str | None, int, int]:
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("OpenAI-compatible response contained no choices.")
    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    reasoning = message.get("reasoning_content") or message.get("reasoning")
    usage = data.get("usage") or {}
    in_tok = int(usage.get("prompt_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or 0)
    return str(content), (str(reasoning) if reasoning else None), in_tok, out_tok


def _parse_anthropic_response(data: dict[str, Any]) -> tuple[str, str | None, int, int]:
    blocks = data.get("content") or []
    text_parts: list[str] = []
    think_parts: list[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text_parts.append(str(block.get("text", "")))
        elif btype == "thinking":
            think_parts.append(str(block.get("thinking", "")))
    usage = data.get("usage") or {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    reasoning = "\n\n".join(p for p in think_parts if p.strip()) or None
    return "".join(text_parts), reasoning, in_tok, out_tok


def _parse_gemini_response(data: dict[str, Any]) -> tuple[str, str | None, int, int]:
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("Gemini response contained no candidates.")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text_parts: list[str] = []
    think_parts: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("thought") is True:
            think_parts.append(str(part.get("text", "")))
        elif "text" in part:
            text_parts.append(str(part["text"]))
    usage = data.get("usageMetadata") or {}
    in_tok = int(usage.get("promptTokenCount") or 0)
    cand_tok = int(usage.get("candidatesTokenCount") or 0)
    thoughts_tok = int(usage.get("thoughtsTokenCount") or 0)
    total_tok = int(usage.get("totalTokenCount") or 0)
    if total_tok > 0 and in_tok > 0:
        out_tok = max(cand_tok, total_tok - in_tok)
    else:
        out_tok = cand_tok + thoughts_tok
    reasoning = "\n\n".join(p for p in think_parts if p.strip()) or None
    return "".join(text_parts), reasoning, in_tok, out_tok


async def _call_provider(
    client: httpx.AsyncClient,
    spec: ProviderSpec,
    *,
    base_url: str,
    api_key: str | None,
    model_id: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    json_mode: bool,
    disable_thinking: bool = False,
    schema: dict[str, Any],
    max_retries: int,
) -> tuple[str, str | None, int, int]:
    """Dispatch a single completion call to OpenAI-compatible, Anthropic, or Gemini."""
    clean_base = base_url.rstrip("/")

    if spec.protocol == "openai_compat":
        url = f"{clean_base}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        is_openai_reasoning = spec.name == "openai" and model_id.lower().startswith(
            ("gpt-6", "gpt-5", "o1", "o3", "o4")
        )
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
        }
        if is_openai_reasoning:
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["temperature"] = temperature
            payload["max_tokens"] = max_tokens
        if disable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        if json_mode:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "KYCDecision",
                    "schema": schema,
                    "strict": False,
                },
            }
        data = await _post_with_retry(
            client, url, headers=headers, payload=payload, max_retries=max_retries
        )
        return _parse_openai_response(data)

    if spec.protocol == "anthropic":
        url = f"{clean_base}/messages"
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key or "",
            "anthropic-version": ANTHROPIC_VERSION,
        }
        system_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
        user_msgs = [m for m in messages if m["role"] != "system"]
        lower_model = model_id.lower()
        omit_temp = lower_model.startswith(
            ("claude-opus-5", "claude-sonnet-5", "claude-haiku-5", "claude-fable-5", "claude-opus-4-7", "claude-opus-4-8")
        )
        payload = {
            "model": model_id,
            "system": system_msg,
            "messages": user_msgs,
            "max_tokens": max_tokens,
        }
        if not omit_temp:
            payload["temperature"] = temperature
        data = await _post_with_retry(
            client, url, headers=headers, payload=payload, max_retries=max_retries
        )
        return _parse_anthropic_response(data)

    if spec.protocol == "gemini":
        url = f"{clean_base}/models/{model_id}:generateContent"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["x-goog-api-key"] = api_key
        system_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
        user_text = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
        gen_config: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"
        payload = {
            "systemInstruction": {"parts": [{"text": system_msg}]},
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "generationConfig": gen_config,
        }
        data = await _post_with_retry(
            client, url, headers=headers, payload=payload, max_retries=max_retries
        )
        return _parse_gemini_response(data)

    raise ValueError(f"Unsupported protocol: {spec.protocol!r}")


async def run_benchmark(
    *,
    eval_file: Path,
    model_id: str,
    provider: str = "auto",
    prompt_mode: str = "best_prompt",
    out_path: Path,
    stage: str = "baseline",
    base_url: str | None = None,
    api_key_env: str | None = None,
    concurrency: int = 4,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    json_mode: bool = False,
    disable_thinking: bool = False,
    parameters: str | None = None,
    limit: int | None = None,
    mock: bool = False,
    mock_mode: str = "perfect",
    overwrite: bool = False,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
    timeout_s: float = 120.0,
    max_retries: int = 4,
) -> list[ModelPredictionRecord]:
    """Execute benchmark over ``eval_file`` and append ``ModelPredictionRecord`` lines to ``out_path``."""
    load_dotenv()

    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"Invalid prompt_mode {prompt_mode!r}; expected one of {PROMPT_MODES}.")

    if json_mode and prompt_mode == "checklist_reasoning":
        print(
            "Warning: --json-mode may suppress <think>...</think> blocks in checklist_reasoning mode.",
            file=sys.stderr,
        )

    cases = load_eval_cases(eval_file, limit=limit)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if overwrite and out_path.exists():
        out_path.unlink()
        completed_ids: set[str] = set()
    else:
        completed_ids = load_completed_case_ids(out_path)

    pending = [(idx, c) for idx, c in enumerate(cases) if c.case_id not in completed_ids]
    if not pending:
        return []

    records: list[ModelPredictionRecord] = []
    if mock:
        with out_path.open("a", encoding="utf-8") as fh:
            for idx, case in pending:
                rec = _build_mock_record(
                    case,
                    idx,
                    model_id=model_id,
                    stage=stage,
                    prompt_mode=prompt_mode,
                    parameters=parameters,
                    mock_mode=mock_mode,
                )
                fh.write(rec.model_dump_json() + "\n")
                records.append(rec)
        return records

    resolved_name = resolve_provider(provider, model_id, base_url=base_url)
    spec = PROVIDER_SPECS[resolved_name]
    resolved_base_url = (
        base_url
        or (os.environ.get("KYC_ENDPOINT_URL") if resolved_name == "vllm" else None)
        or spec.default_base_url
    )
    key_env = api_key_env or spec.default_api_key_env
    api_key = os.environ.get(key_env) if key_env else None
    if not api_key and not spec.allow_missing_key:
        raise EnvironmentError(
            f"Missing API key in environment variable {key_env!r} for provider {resolved_name!r}."
        )

    in_price, out_price = lookup_pricing_per_1m(
        model_id,
        input_override=input_cost_per_1m,
        output_override=output_cost_per_1m,
    )
    schema = load_json_schema()
    sem = asyncio.Semaphore(max(1, concurrency))
    write_lock = asyncio.Lock()

    async with httpx.AsyncClient(timeout=timeout_s) as client:
        with out_path.open("a", encoding="utf-8") as fh:

            async def _process_one(case: EvalCase) -> ModelPredictionRecord:
                messages = build_messages(case.packet_text, prompt_mode=prompt_mode)
                async with sem:
                    t0 = time.perf_counter()
                    try:
                        raw, reasoning_content, in_tok, out_tok = await _call_provider(
                            client,
                            spec,
                            base_url=resolved_base_url,
                            api_key=api_key,
                            model_id=model_id,
                            messages=messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            json_mode=json_mode,
                            disable_thinking=disable_thinking,
                            schema=schema,
                            max_retries=max_retries,
                        )
                        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        trace, parsed, schema_valid, val_err = extract_reasoning_and_json(
                            raw, reasoning_content=reasoning_content
                        )
                        cost = estimate_cost_usd(in_tok, out_tok, in_price, out_price)
                        rec = ModelPredictionRecord(
                            case_id=case.case_id,
                            model_id=model_id,
                            stage=stage,
                            prompt_mode=prompt_mode,
                            raw_response=raw,
                            reasoning_trace=trace,
                            parsed_output=parsed,
                            schema_valid=schema_valid,
                            latency_ms=latency_ms,
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            cost_usd=cost,
                            error=val_err,
                            parameters=parameters,
                        )
                    except Exception as exc:
                        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        rec = ModelPredictionRecord(
                            case_id=case.case_id,
                            model_id=model_id,
                            stage=stage,
                            prompt_mode=prompt_mode,
                            latency_ms=latency_ms,
                            error=f"{type(exc).__name__}: {exc}",
                            parameters=parameters,
                        )

                async with write_lock:
                    fh.write(rec.model_dump_json() + "\n")
                    fh.flush()
                    records.append(rec)
                return rec

            await asyncio.gather(*(_process_one(case) for _, case in pending))

    return records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified multi-provider benchmark runner for Zorbe KYC case adjudication."
    )
    parser.add_argument("--eval-file", type=Path, required=True, help="Input EvalCase JSONL file.")
    parser.add_argument("--model", type=str, required=True, help="Model ID (e.g. gpt-4o-mini, claude-sonnet-4-20250514).")
    parser.add_argument(
        "--provider",
        type=str,
        default="auto",
        choices=SUPPORTED_PROVIDERS,
        help="API provider routing.",
    )
    parser.add_argument(
        "--prompt-mode",
        type=str,
        default="best_prompt",
        choices=PROMPT_MODES,
        help="Prompt rubric mode.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output ModelPredictionRecord JSONL path.")
    parser.add_argument("--stage", type=str, default="baseline", help="Experiment stage tag.")
    parser.add_argument("--base-url", type=str, default=None, help="Override provider base URL.")
    parser.add_argument("--api-key-env", type=str, default=None, help="Override env var holding API key.")
    parser.add_argument("--concurrency", type=int, default=4, help="Max concurrent requests.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=2048, help="Max output tokens.")
    parser.add_argument("--json-mode", action="store_true", help="Request JSON Schema / JSON response format.")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Send chat_template_kwargs={'enable_thinking': False} on OpenAI-compatible endpoints.",
    )
    parser.add_argument("--parameters", type=str, default=None, help='Optional parameter label (e.g. "4B").')
    parser.add_argument("--limit", type=int, default=None, help="Run at most N cases from eval file.")
    parser.add_argument("--mock", action="store_true", help="Offline mock mode (no network or API key).")
    parser.add_argument(
        "--mock-mode",
        type=str,
        default="perfect",
        choices=("perfect", "perturbed", "invalid"),
        help="Mock output behavior when --mock is enabled.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output file instead of resuming.")
    parser.add_argument("--input-cost-per-1m", type=float, default=None, help="Override input USD cost per 1M tokens.")
    parser.add_argument("--output-cost-per-1m", type=float, default=None, help="Override output USD cost per 1M tokens.")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds.")
    parser.add_argument("--max-retries", type=int, default=4, help="Max retries for transient 429/5xx errors.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    records = asyncio.run(
        run_benchmark(
            eval_file=args.eval_file,
            model_id=args.model,
            provider=args.provider,
            prompt_mode=args.prompt_mode,
            out_path=args.out,
            stage=args.stage,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            concurrency=args.concurrency,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            json_mode=args.json_mode,
            disable_thinking=args.disable_thinking,
            parameters=args.parameters,
            limit=args.limit,
            mock=args.mock,
            mock_mode=args.mock_mode,
            overwrite=args.overwrite,
            input_cost_per_1m=args.input_cost_per_1m,
            output_cost_per_1m=args.output_cost_per_1m,
            timeout_s=args.timeout,
            max_retries=args.max_retries,
        )
    )
    valid_count = sum(1 for r in records if r.schema_valid)
    total_cost = sum(r.cost_usd for r in records)
    print(
        f"Wrote {len(records)} new record(s) to {args.out} "
        f"(schema_valid={valid_count}/{len(records)}, est_cost_usd=${total_cost:.6f})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
