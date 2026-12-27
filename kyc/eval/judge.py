"""Independent LLM judge interface for semantic narrative claim grounding.

Uses a held-out frontier LLM API (OpenAI-compatible or Anthropic via `httpx`)
with a persistent JSONL disk cache keyed by sha256(model_id, packet_text, narrative).
Gracefully falls back to the deterministic provenance auditor in `metrics.py`
when no API key is configured, `enabled=False`, or an API call fails.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

import httpx

from kyc.eval.metrics import (
    deterministic_unsupported_claims,
    extract_json_object,
    split_sentences,
)

DEFAULT_CACHE_PATH = Path("results/cache/narrative_judge.jsonl")
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"

_JUDGE_SYSTEM_PROMPT = """You are an independent compliance audit judge verifying factual grounding.
Given a KYC CASE PACKET and a numbered list of sentences from an analyst NARRATIVE,
determine for each sentence whether EVERY factual claim in it (names, aliases, dates,
document numbers, scores, addresses, list sources, occupations, amounts, events, and
check-digit claims) is directly supported by or strictly entailed by the CASE PACKET.

Rules:
- Treat reformatted equivalent dates (e.g. 1985-04-12 vs 12 Apr 1985) and equivalent
  score formats (e.g. 0.92 vs 92%) as supported.
- Policy conclusions/recommendations (e.g. "escalate for manual review") are supported
  if they do not invent new facts.
- Flag any fabricated, altered, misattributed, or unverified factual claim.

Respond ONLY with strict JSON matching:
{"sentences": [{"index": 0, "supported": true, "unsupported_claims": []}]}"""


def _cache_key(model_id: str, packet_text: str, narrative: str) -> str:
    payload = json.dumps([model_id, packet_text, narrative], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _resolve_provider_and_auth(
    provider: Literal["auto", "openai_compatible", "anthropic"],
    model_id: str,
    api_key: str | None,
    base_url: str | None,
) -> tuple[str, str | None, str]:
    """Resolve provider type, API key, and base URL from args and env vars."""
    if provider == "auto":
        if model_id.lower().startswith("claude"):
            resolved_provider = "anthropic"
        else:
            resolved_provider = "openai_compatible"
    else:
        resolved_provider = provider

    if resolved_provider == "anthropic":
        key = api_key if api_key is not None else os.getenv("ANTHROPIC_API_KEY")
        url = (base_url or DEFAULT_ANTHROPIC_BASE_URL).rstrip("/")
        return resolved_provider, (key or None), url

    if api_key is not None:
        key = api_key
        url = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
    elif os.getenv("OPENAI_API_KEY"):
        key = os.getenv("OPENAI_API_KEY")
        url = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
    elif os.getenv("OPENROUTER_API_KEY"):
        key = os.getenv("OPENROUTER_API_KEY")
        url = (base_url or DEFAULT_OPENROUTER_BASE_URL).rstrip("/")
    else:
        key = None
        url = (base_url or DEFAULT_OPENAI_BASE_URL).rstrip("/")
    return resolved_provider, (key or None), url


class NarrativeJudge:
    """Cached LLM-as-a-judge for semantic grounding of KYC narratives."""

    def __init__(
        self,
        model_id: str = "gpt-4.1-mini",
        *,
        provider: Literal["auto", "openai_compatible", "anthropic"] = "auto",
        api_key: str | None = None,
        base_url: str | None = None,
        cache_path: Path = DEFAULT_CACHE_PATH,
        enabled: bool = True,
        timeout_seconds: float = 45.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.model_id = model_id
        self.enabled = enabled
        self.timeout_seconds = timeout_seconds
        self.cache_path = Path(cache_path)
        self._http_client = http_client

        self.provider, self.api_key, self.base_url = _resolve_provider_and_auth(
            provider, model_id, api_key, base_url
        )
        self._cache: dict[str, dict[str, Any]] = {}
        self._load_cache()

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                key = entry.get("cache_key")
                if isinstance(key, str) and isinstance(entry.get("result"), dict):
                    self._cache[key] = entry["result"]
            except json.JSONDecodeError:
                continue

    def _append_cache(self, key: str, result: dict[str, Any]) -> None:
        self._cache[key] = result
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"cache_key": key, "model_id": self.model_id, "result": result}
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _build_user_prompt(self, packet_text: str, sentences: list[str]) -> str:
        numbered = "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences))
        return f"CASE PACKET:\n{packet_text}\n\nNARRATIVE SENTENCES:\n{numbered}"

    def _build_request(self, user_prompt: str) -> tuple[str, dict[str, str], dict[str, Any]]:
        assert self.api_key is not None
        model_tail = self.model_id.lower().rsplit("/", 1)[-1]

        if self.provider == "anthropic":
            omit_temp = model_tail.startswith(
                (
                    "claude-opus-5",
                    "claude-sonnet-5",
                    "claude-haiku-5",
                    "claude-fable-5",
                    "claude-opus-4-7",
                    "claude-opus-4-8",
                )
            )
            payload: dict[str, Any] = {
                "model": self.model_id,
                "max_tokens": 1024,
                "system": _JUDGE_SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_prompt}],
            }
            if not omit_temp:
                payload["temperature"] = 0.0
            headers = {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
            return f"{self.base_url}/v1/messages", headers, payload

        is_openai_reasoning = model_tail.startswith(("gpt-6", "gpt-5", "o1", "o3", "o4"))
        is_thinking_model = model_tail.startswith(("gemini-4", "glm-5", "qwen3.5"))
        payload = {
            "model": self.model_id,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        if is_openai_reasoning:
            payload["max_completion_tokens"] = 4096
        else:
            payload["temperature"] = 0.0
            payload["max_tokens"] = 16384 if is_thinking_model else 1024
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        return f"{self.base_url}/chat/completions", headers, payload

    def _call_llm(self, user_prompt: str) -> str:
        url, headers, payload = self._build_request(user_prompt)
        client = self._http_client or httpx.Client(timeout=self.timeout_seconds)
        owns_client = self._http_client is None
        try:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            if self.provider == "anthropic":
                blocks = data.get("content", [])
                return "".join(
                    b.get("text", "") for b in blocks if b.get("type") == "text"
                )
            return data["choices"][0]["message"]["content"] or ""
        finally:
            if owns_client:
                client.close()

    def _fallback(
        self,
        case_id: str,
        packet_text: str,
        narrative: str,
        error: str | None = None,
    ) -> dict[str, Any]:
        det = deterministic_unsupported_claims(narrative, packet_text)
        return {
            "case_id": case_id,
            "model_id": self.model_id,
            "source": "deterministic_fallback",
            "cached": False,
            "sentence_count": det["sentence_count"],
            "sentence_count_valid": det["sentence_count_valid"],
            "unsupported_sentence_count": det["unsupported_sentence_count"],
            "unsupported_claims_rate": det["unsupported_claims_rate"],
            "unsupported_claims": det["unsupported_claims"],
            "error": error,
        }

    def _parse_judge_payload(
        self,
        raw_text: str,
        sentences: list[str],
    ) -> tuple[int, list[dict[str, Any]]]:
        parsed, err = extract_json_object(raw_text, strip_think=True)
        if parsed is None:
            raise ValueError(f"judge returned invalid JSON: {err}")
        items = parsed.get("sentences")
        if not isinstance(items, list):
            raise ValueError("judge JSON missing 'sentences' list")

        unsupported_indices: set[int] = set()
        unsupported_claims: list[dict[str, Any]] = []
        n = len(sentences)
        for item in items:
            if not isinstance(item, dict):
                continue
            idx = item.get("index")
            if not isinstance(idx, int) or idx < 0 or idx >= n:
                continue
            supported = bool(item.get("supported", True))
            claims = item.get("unsupported_claims", [])
            if not isinstance(claims, list):
                claims = [str(claims)] if claims else []
            if (not supported) or claims:
                unsupported_indices.add(idx)
                for c in claims or ["unsupported sentence"]:
                    unsupported_claims.append({
                        "sentence_index": idx,
                        "type": "semantic",
                        "token": str(c),
                    })
        return len(unsupported_indices), unsupported_claims

    def judge_narrative(
        self,
        case_id: str,
        packet_text: str,
        narrative: str,
    ) -> dict[str, Any]:
        """Judge semantic grounding of `narrative` against `packet_text`."""
        sentences = split_sentences(narrative)
        key = _cache_key(self.model_id, packet_text, narrative)

        if key in self._cache:
            cached = dict(self._cache[key])
            cached["case_id"] = case_id
            cached["cached"] = True
            return cached

        if not self.enabled or not self.has_api_key:
            reason = "judge disabled" if not self.enabled else "no API key configured"
            return self._fallback(case_id, packet_text, narrative, error=reason)

        if not sentences:
            result = {
                "case_id": case_id,
                "model_id": self.model_id,
                "source": "llm_judge",
                "cached": False,
                "sentence_count": 0,
                "sentence_count_valid": False,
                "unsupported_sentence_count": 0,
                "unsupported_claims_rate": 1.0,
                "unsupported_claims": [],
                "error": None,
            }
            self._append_cache(key, result)
            return result

        try:
            raw_text = self._call_llm(self._build_user_prompt(packet_text, sentences))
            unsupp_count, unsupp_claims = self._parse_judge_payload(raw_text, sentences)
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            return self._fallback(case_id, packet_text, narrative, error=str(exc))

        result = {
            "case_id": case_id,
            "model_id": self.model_id,
            "source": "llm_judge",
            "cached": False,
            "sentence_count": len(sentences),
            "sentence_count_valid": 4 <= len(sentences) <= 8,
            "unsupported_sentence_count": unsupp_count,
            "unsupported_claims_rate": unsupp_count / len(sentences),
            "unsupported_claims": unsupp_claims,
            "error": None,
        }
        self._append_cache(key, result)
        return result

    def judge_batch(
        self,
        items: list[tuple[str, str, str]],
    ) -> dict[str, dict[str, Any]]:
        """Judge a batch of `(case_id, packet_text, narrative)` tuples."""
        return {
            case_id: self.judge_narrative(case_id, packet_text, narrative)
            for case_id, packet_text, narrative in items
        }
