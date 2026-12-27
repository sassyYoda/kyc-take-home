#!/usr/bin/env python3
"""Run held-out Claude Opus 5.6 NarrativeJudge across ID and Hard KYC cohorts.

Compares semantic claim grounding (via `kyc.eval.judge.NarrativeJudge` using
`claude-opus-5-6`, omitting `temperature`) against the deterministic provenance
auditor (`kyc.eval.metrics.deterministic_unsupported_claims`) across:
  - Full ID eval (`data/eval/eval_cases.jsonl`, N=250):
      o2-cds-po-cctpo-4b, o2-cds-po-cctpo-qwen35-2b, w2-qwen35-4b-sft-o2-a50,
      gpt-6.3-astra, gemini-4-neon
  - Stratified Hard eval slice (`data/eval_hard/eval_hard_cases.jsonl`,
    5 per stratum x 12 strata = 60, seed=42):
      o2-cds-po-cctpo-4b, o2-cds-po-cctpo-qwen35-2b, gpt-6.3-astra

Outputs:
  - results/final/narrative_judge/raw/<split>__<model_label>.jsonl
  - results/final/narrative_judge/narrative_judge_summary.json
  - results/final/narrative_judge/narrative_judge_report.md
  - Cache append to results/cache/narrative_judge.jsonl (thread-safe)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kyc.eval.judge import DEFAULT_CACHE_PATH, _JUDGE_SYSTEM_PROMPT, _cache_key, NarrativeJudge
from kyc.eval.metrics import deterministic_unsupported_claims, split_sentences

# Pricing from kyc/bench/runner.py (USD per 1M tokens)
ANTHROPIC_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "claude-opus-5": (5.00, 25.00),
}
DEFAULT_RATE_IN = 5.00
DEFAULT_RATE_OUT = 25.00
BATCH_DISCOUNT = 0.50  # Anthropic Message Batches API: 50% off input & output tokens
ANTHROPIC_MAX_TOKENS = 2048  # Avoid truncation from adaptive thinking (~700-900 tokens)
ANTHROPIC_EFFORT = "low"

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504, 529})
FATAL_AUTH_STATUS_CODES = frozenset({401, 402, 403})

ID_EVAL_PATH = ROOT / "data/eval/eval_cases.jsonl"
HARD_EVAL_PATH = ROOT / "data/eval_hard/eval_hard_cases.jsonl"

ID_MODELS: list[tuple[str, str]] = [
    (
        "o2-cds-po-cctpo-4b",
        "results/stage5_hillclimb/o2_cds_po_cctpo_4b/id/o2-cds-po-cctpo-4b__o2_rl__compact_checklist.jsonl",
    ),
    (
        "o2-cds-po-cctpo-qwen35-2b",
        "results/stage5_hillclimb/o2_cds_po_cctpo_qwen35_2b/id/o2-cds-po-cctpo-qwen35-2b__o2_rl__compact_checklist.jsonl",
    ),
    (
        "w2-qwen35-4b-sft-o2-a50",
        "results/stage5_hillclimb/w2_soup_qwen35_4b/id/w2-qwen35-4b-sft-o2-a50__w2_soup__compact_checklist.jsonl",
    ),
    ("gpt-6.3-astra", "results/stage1/all/gpt63_astra_best.jsonl"),
    ("gemini-4-neon", "results/stage1/all/gemini4_neon_best.jsonl"),
]

HARD_MODELS: list[tuple[str, str]] = [
    (
        "o2-cds-po-cctpo-4b",
        "results/stage5_hillclimb/o2_cds_po_cctpo_4b/hard/o2-cds-po-cctpo-4b__o2_rl__compact_checklist.jsonl",
    ),
    (
        "o2-cds-po-cctpo-qwen35-2b",
        "results/stage5_hillclimb/o2_cds_po_cctpo_qwen35_2b/hard/o2-cds-po-cctpo-qwen35-2b__o2_rl__compact_checklist.jsonl",
    ),
    ("gpt-6.3-astra", "results/eval_hard_calibration/predictions/gpt63_astra_best.jsonl"),
]


class AuthBillingError(RuntimeError):
    """Raised immediately on HTTP 401/402/403 from Anthropic API."""


class BudgetExceededError(RuntimeError):
    """Raised when cumulative API spend crosses --max-cost-usd."""


def load_dotenv_safe(env_path: Path = ROOT / ".env") -> None:
    """Load key=value pairs from .env into os.environ without printing values."""
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def get_pricing_rates(model_id: str) -> tuple[float, float]:
    """Return (input_usd_per_1m, output_usd_per_1m) for a model ID."""
    lower = model_id.lower()
    for prefix, rates in ANTHROPIC_PRICING_PER_1M.items():
        if prefix in lower:
            return rates
    return (DEFAULT_RATE_IN, DEFAULT_RATE_OUT)


def compute_cost_usd(
    input_tokens: int,
    output_tokens: int,
    rate_in: float,
    rate_out: float,
) -> float:
    return (input_tokens / 1_000_000.0) * rate_in + (output_tokens / 1_000_000.0) * rate_out


class TrackedNarrativeJudge(NarrativeJudge):
    """Thread-safe NarrativeJudge subclass with retry/backoff, auth fail-fast, and usage tracking."""

    def __init__(
        self,
        model_id: str = "claude-opus-5-6",
        *,
        cache_path: Path = DEFAULT_CACHE_PATH,
        max_retries: int = 4,
        max_cost_usd: float = 35.0,
        max_workers: int = 8,
        timeout_seconds: float = 60.0,
    ) -> None:
        self._lock = threading.Lock()
        self._local = threading.local()
        self.max_retries = max_retries
        self.max_cost_usd = max_cost_usd
        self.max_workers = max_workers
        self.rate_in, self.rate_out = get_pricing_rates(model_id)

        self.api_calls = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cache_read_tokens = 0
        self.total_cache_creation_tokens = 0
        self.retries_used = 0
        self.fatal_error: BaseException | None = None

        limits = httpx.Limits(
            max_connections=max(16, max_workers * 2),
            max_keepalive_connections=max(8, max_workers),
        )
        client = httpx.Client(timeout=timeout_seconds, limits=limits)
        super().__init__(
            model_id=model_id,
            provider="anthropic",
            cache_path=cache_path,
            enabled=True,
            timeout_seconds=timeout_seconds,
            http_client=client,
        )

    def close(self) -> None:
        if self._http_client is not None:
            self._http_client.close()

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return compute_cost_usd(
                self.total_input_tokens,
                self.total_output_tokens,
                self.rate_in,
                self.rate_out,
            )

    def usage_snapshot(self) -> dict[str, Any]:
        with self._lock:
            cost = compute_cost_usd(
                self.total_input_tokens,
                self.total_output_tokens,
                self.rate_in,
                self.rate_out,
            )
            return {
                "api_calls": self.api_calls,
                "retries_used": self.retries_used,
                "input_tokens": self.total_input_tokens,
                "output_tokens": self.total_output_tokens,
                "cache_read_input_tokens": self.total_cache_read_tokens,
                "cache_creation_input_tokens": self.total_cache_creation_tokens,
                "rate_input_usd_per_1m": self.rate_in,
                "rate_output_usd_per_1m": self.rate_out,
                "estimated_cost_usd": round(cost, 6),
            }

    def _build_request(self, user_prompt: str) -> tuple[str, dict[str, str], dict[str, Any]]:
        assert self.api_key is not None
        url, headers, payload = super()._build_request(user_prompt)
        if self.provider == "anthropic":
            payload["max_tokens"] = ANTHROPIC_MAX_TOKENS
            payload["thinking"] = {"type": "adaptive"}
            payload["output_config"] = {"effort": ANTHROPIC_EFFORT}
        return url, headers, payload

    def _append_cache(self, key: str, result: dict[str, Any]) -> None:
        with self._lock:
            super()._append_cache(key, result)

    def _call_llm(self, user_prompt: str) -> str:
        if self.fatal_error is not None:
            raise self.fatal_error
        with self._lock:
            spent = compute_cost_usd(
                self.total_input_tokens,
                self.total_output_tokens,
                self.rate_in,
                self.rate_out,
            )
            if spent >= self.max_cost_usd:
                err = BudgetExceededError(
                    f"Budget guard triggered: spent ${spent:.4f} >= max ${self.max_cost_usd:.2f}"
                )
                self.fatal_error = err
                raise err

        url, headers, payload = self._build_request(user_prompt)
        assert self._http_client is not None

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._http_client.post(url, headers=headers, json=payload)
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    with self._lock:
                        self.retries_used += 1
                    sleep_s = min(30.0, (1.5 * (2**attempt)) + random.uniform(0.1, 0.8))
                    time.sleep(sleep_s)
                    continue
                raise

            if resp.status_code in FATAL_AUTH_STATUS_CODES:
                body_preview = resp.text[:400]
                err = AuthBillingError(
                    f"HTTP {resp.status_code} from Anthropic API: {body_preview}"
                )
                with self._lock:
                    self.fatal_error = err
                raise err

            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                with self._lock:
                    self.retries_used += 1
                retry_after = resp.headers.get("retry-after")
                try:
                    sleep_s = float(retry_after) if retry_after else 0.0
                except ValueError:
                    sleep_s = 0.0
                if sleep_s <= 0:
                    sleep_s = min(30.0, (2.0 * (2**attempt)) + random.uniform(0.1, 1.0))
                time.sleep(sleep_s)
                continue

            if resp.status_code >= 400:
                body_preview = resp.text[:400]
                raise httpx.HTTPStatusError(
                    f"HTTP {resp.status_code}: {body_preview}",
                    request=resp.request,
                    response=resp,
                )

            data = resp.json()
            usage = data.get("usage") or {}
            in_tok = int(usage.get("input_tokens") or 0)
            out_tok = int(usage.get("output_tokens") or 0)
            cr_tok = int(usage.get("cache_read_input_tokens") or 0)
            cc_tok = int(usage.get("cache_creation_input_tokens") or 0)

            with self._lock:
                self.api_calls += 1
                self.total_input_tokens += in_tok
                self.total_output_tokens += out_tok
                self.total_cache_read_tokens += cr_tok
                self.total_cache_creation_tokens += cc_tok

            self._local.last_usage = {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cache_read_input_tokens": cr_tok,
                "cache_creation_input_tokens": cc_tok,
                "stop_reason": data.get("stop_reason"),
            }
            blocks = data.get("content", [])
            return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

        assert last_exc is not None
        raise last_exc

    def judge_narrative_tracked(
        self,
        case_id: str,
        packet_text: str,
        narrative: str,
    ) -> dict[str, Any]:
        """Thread-safe judge call returning result dict with optional usage metadata."""
        self._local.last_usage = None
        # Check cache safely under lock
        from kyc.eval.judge import _cache_key

        key = _cache_key(self.model_id, packet_text, narrative)
        with self._lock:
            if key in self._cache:
                cached = dict(self._cache[key])
                cached["case_id"] = case_id
                cached["cached"] = True
                return cached

        res = super().judge_narrative(case_id, packet_text, narrative)
        # Re-propagate fatal auth/billing or budget errors instead of falling back
        if self.fatal_error is not None:
            raise self.fatal_error
        usage = getattr(self._local, "last_usage", None)
        if usage is not None and not res.get("cached"):
            res["usage"] = usage
            # Note: cache entry was written without usage; fine to keep cache minimal.
        return res


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def select_hard_slice(
    hard_cases: list[dict[str, Any]],
    per_stratum: int = 5,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically sample `per_stratum` cases from each stratum (sorted)."""
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in hard_cases:
        by_stratum[str(row["stratum"])].append(row)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for stratum in sorted(by_stratum):
        pool = sorted(by_stratum[stratum], key=lambda r: str(r["case_id"]))
        if len(pool) < per_stratum:
            raise ValueError(
                f"Stratum {stratum!r} has only {len(pool)} cases < {per_stratum}"
            )
        selected.extend(rng.sample(pool, per_stratum))
    selected.sort(key=lambda r: str(r["case_id"]))
    return selected


def binary_agreement_stats(
    det_flags: list[int],
    llm_flags: list[int],
) -> dict[str, Any]:
    """Compute confusion matrix, raw agreement, Cohen's kappa, and det P/R/F1 vs LLM."""
    assert len(det_flags) == len(llm_flags)
    n = len(det_flags)
    if n == 0:
        return {
            "count": 0,
            "both_supported": 0,
            "det_only_flagged": 0,
            "llm_only_flagged": 0,
            "both_flagged": 0,
            "raw_agreement": None,
            "cohens_kappa": None,
            "det_precision_vs_llm": None,
            "det_recall_vs_llm": None,
            "det_f1_vs_llm": None,
        }

    both_supp = sum(1 for d, l in zip(det_flags, llm_flags) if d == 0 and l == 0)
    det_only = sum(1 for d, l in zip(det_flags, llm_flags) if d == 1 and l == 0)
    llm_only = sum(1 for d, l in zip(det_flags, llm_flags) if d == 0 and l == 1)
    both_flag = sum(1 for d, l in zip(det_flags, llm_flags) if d == 1 and l == 1)

    po = (both_supp + both_flag) / n
    p_det_1 = (det_only + both_flag) / n
    p_llm_1 = (llm_only + both_flag) / n
    pe = p_det_1 * p_llm_1 + (1.0 - p_det_1) * (1.0 - p_llm_1)
    kappa: float | None = None
    if (1.0 - pe) > 1e-12:
        kappa = (po - pe) / (1.0 - pe)

    tp, fp, fn = both_flag, det_only, llm_only
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "count": n,
        "both_supported": both_supp,
        "det_only_flagged": det_only,
        "llm_only_flagged": llm_only,
        "both_flagged": both_flag,
        "raw_agreement": round(po, 4),
        "cohens_kappa": round(kappa, 4) if kappa is not None else None,
        "det_precision_vs_llm": round(prec, 4),
        "det_recall_vs_llm": round(rec, 4),
        "det_f1_vs_llm": round(f1, 4),
    }


def _average_ranks(values: list[float]) -> np.ndarray:
    """Compute 1-based average ranks with tie handling."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(xs: list[float], ys: list[float]) -> float | None:
    """Compute Spearman rank correlation coefficient without scipy."""
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx <= 1e-12 or sy <= 1e-12:
        return None
    rho = float(np.corrcoef(rx, ry)[0, 1])
    if math.isnan(rho):
        return None
    return round(rho, 4)


def flagged_indices(claims: list[dict[str, Any]]) -> set[int]:
    out: set[int] = set()
    for c in claims or []:
        idx = c.get("sentence_index")
        if isinstance(idx, int):
            out.add(idx)
    return out


def summarize_model_rows(
    split: str,
    model_label: str,
    pred_path: str,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    case_count = len(rows)
    valid_json_count = sum(1 for r in rows if r["valid_json"])
    scored_rows = [r for r in rows if r["has_narrative"]]
    llm_judge_count = sum(1 for r in scored_rows if r["llm_source"] == "llm_judge")
    fallback_count = sum(
        1 for r in scored_rows if r["llm_source"] == "deterministic_fallback"
    )
    cached_count = sum(1 for r in scored_rows if r["llm_cached"])

    total_sentences = sum(r["sentence_count"] for r in scored_rows)
    sentence_count_valid = sum(1 for r in scored_rows if r["sentence_count_valid"])
    sentence_count_valid_rate = (
        sentence_count_valid / len(scored_rows) if scored_rows else 0.0
    )

    llm_unsupp_sent = sum(r["llm_unsupported_sentence_count"] for r in scored_rows)
    det_unsupp_sent = sum(r["det_unsupported_sentence_count"] for r in scored_rows)

    llm_unsupp_rate = (llm_unsupp_sent / total_sentences) if total_sentences else 0.0
    det_unsupp_rate = (det_unsupp_sent / total_sentences) if total_sentences else 0.0

    # Mean per-case unsupported rate (comparable to rubric macro mean)
    llm_case_mean_rate = (
        sum(r["llm_unsupported_claims_rate"] for r in scored_rows) / len(scored_rows)
        if scored_rows
        else 0.0
    )
    det_case_mean_rate = (
        sum(r["det_unsupported_claims_rate"] for r in scored_rows) / len(scored_rows)
        if scored_rows
        else 0.0
    )

    sent_det_flags: list[int] = []
    sent_llm_flags: list[int] = []
    case_det_flags: list[int] = []
    case_llm_flags: list[int] = []
    case_det_rates: list[float] = []
    case_llm_rates: list[float] = []

    llm_examples: list[dict[str, Any]] = []
    det_only_examples: list[dict[str, Any]] = []

    for r in scored_rows:
        n_s = r["sentence_count"]
        d_idx = flagged_indices(r["det_unsupported_claims"])
        l_idx = flagged_indices(r["llm_unsupported_claims"])
        for i in range(n_s):
            d_f = 1 if i in d_idx else 0
            l_f = 1 if i in l_idx else 0
            sent_det_flags.append(d_f)
            sent_llm_flags.append(l_f)
        case_det_flags.append(1 if d_idx else 0)
        case_llm_flags.append(1 if l_idx else 0)
        case_det_rates.append(float(r["det_unsupported_claims_rate"]))
        case_llm_rates.append(float(r["llm_unsupported_claims_rate"]))

        sents = r.get("sentences") or []
        if len(llm_examples) < 3 and r["llm_unsupported_claims"]:
            first = r["llm_unsupported_claims"][0]
            s_i = first.get("sentence_index", 0)
            llm_examples.append(
                {
                    "case_id": r["case_id"],
                    "stratum": r["stratum"],
                    "sentence_index": s_i,
                    "sentence": sents[s_i] if 0 <= s_i < len(sents) else "",
                    "llm_claims": [
                        c["token"]
                        for c in r["llm_unsupported_claims"]
                        if c.get("sentence_index") == s_i
                    ],
                    "det_also_flagged_sentence": s_i in d_idx,
                    "det_tokens": [
                        f"{c['type']}:{c['token']}"
                        for c in r["det_unsupported_claims"]
                        if c.get("sentence_index") == s_i
                    ],
                }
            )
        if len(det_only_examples) < 2 and (d_idx - l_idx):
            s_i = sorted(d_idx - l_idx)[0]
            det_only_examples.append(
                {
                    "case_id": r["case_id"],
                    "stratum": r["stratum"],
                    "sentence_index": s_i,
                    "sentence": sents[s_i] if 0 <= s_i < len(sents) else "",
                    "det_tokens": [
                        f"{c['type']}:{c['token']}"
                        for c in r["det_unsupported_claims"]
                        if c.get("sentence_index") == s_i
                    ],
                }
            )

    model_input_tokens = sum(
        int((r.get("llm_usage") or {}).get("input_tokens") or 0) for r in scored_rows
    )
    model_output_tokens = sum(
        int((r.get("llm_usage") or {}).get("output_tokens") or 0) for r in scored_rows
    )

    llm_cases_flagged = sum(case_llm_flags)
    det_cases_flagged = sum(case_det_flags)

    return {
        "split": split,
        "model_label": model_label,
        "prediction_file": pred_path,
        "case_count": case_count,
        "valid_json_count": valid_json_count,
        "scored_narrative_count": len(scored_rows),
        "llm_judge_count": llm_judge_count,
        "fallback_count": fallback_count,
        "cached_count": cached_count,
        "total_sentences": total_sentences,
        "sentence_count_valid_count": sentence_count_valid,
        "sentence_count_valid_rate": round(sentence_count_valid_rate, 4),
        "llm_unsupported_sentence_count": llm_unsupp_sent,
        "llm_unsupported_claims_rate": round(llm_unsupp_rate, 4),
        "llm_case_mean_unsupported_rate": round(llm_case_mean_rate, 4),
        "llm_cases_with_flagged_claim": llm_cases_flagged,
        "llm_case_flagged_rate": round(
            llm_cases_flagged / len(scored_rows) if scored_rows else 0.0, 4
        ),
        "det_unsupported_sentence_count": det_unsupp_sent,
        "det_unsupported_claims_rate": round(det_unsupp_rate, 4),
        "det_case_mean_unsupported_rate": round(det_case_mean_rate, 4),
        "det_cases_with_flagged_claim": det_cases_flagged,
        "det_case_flagged_rate": round(
            det_cases_flagged / len(scored_rows) if scored_rows else 0.0, 4
        ),
        "sentence_level_agreement": binary_agreement_stats(sent_det_flags, sent_llm_flags),
        "case_level_agreement": binary_agreement_stats(case_det_flags, case_llm_flags),
        "case_level_spearman_rho": spearman_corr(case_det_rates, case_llm_rates),
        "examples_llm_flagged": llm_examples,
        "examples_det_only_false_positives": det_only_examples,
        "new_api_input_tokens": model_input_tokens,
        "new_api_output_tokens": model_output_tokens,
    }


def evaluate_model(
    split: str,
    model_label: str,
    pred_rel_path: str,
    cases_by_id: dict[str, dict[str, Any]],
    case_ids_order: list[str],
    judge: TrackedNarrativeJudge | None,
    *,
    workers: int,
    dry_run: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pred_path = ROOT / pred_rel_path
    preds = load_jsonl(pred_path)
    preds_by_id = {str(p["case_id"]): p for p in preds}

    work_items: list[tuple[str, str, str, str, bool]] = []
    missing_rows: list[dict[str, Any]] = []

    for cid in case_ids_order:
        case = cases_by_id[cid]
        stratum = str(case.get("stratum", ""))
        pkt = str(case["packet_text"])
        pred = preds_by_id.get(cid)
        valid_json = bool(pred and pred.get("schema_valid"))
        parsed = pred.get("parsed_output") if pred else None
        narrative = (
            parsed.get("narrative", "")
            if isinstance(parsed, dict) and isinstance(parsed.get("narrative"), str)
            else ""
        )
        if not narrative.strip():
            missing_rows.append(
                {
                    "case_id": cid,
                    "stratum": stratum,
                    "valid_json": valid_json,
                    "has_narrative": False,
                    "sentence_count": 0,
                    "sentence_count_valid": False,
                    "sentences": [],
                    "llm_source": "no_valid_narrative",
                    "llm_cached": False,
                    "llm_unsupported_sentence_count": 0,
                    "llm_unsupported_claims_rate": 0.0,
                    "llm_unsupported_claims": [],
                    "llm_error": pred.get("error") if pred else "missing prediction",
                    "llm_usage": None,
                    "det_unsupported_sentence_count": 0,
                    "det_unsupported_claims_rate": 0.0,
                    "det_unsupported_claims": [],
                }
            )
        else:
            work_items.append((cid, stratum, pkt, narrative, valid_json))

    results_map: dict[str, dict[str, Any]] = {}

    def _run_one(item: tuple[str, str, str, str, bool]) -> dict[str, Any]:
        cid, stratum, pkt, narrative, valid_json = item
        sents = split_sentences(narrative)
        det = deterministic_unsupported_claims(narrative, pkt)
        if dry_run or judge is None:
            llm_res = {
                "source": "dry_run",
                "cached": False,
                "unsupported_sentence_count": 0,
                "unsupported_claims_rate": 0.0,
                "unsupported_claims": [],
                "error": None,
                "usage": None,
            }
        else:
            llm_res = judge.judge_narrative_tracked(cid, pkt, narrative)
        return {
            "case_id": cid,
            "stratum": stratum,
            "valid_json": valid_json,
            "has_narrative": True,
            "sentence_count": det["sentence_count"],
            "sentence_count_valid": det["sentence_count_valid"],
            "sentences": sents,
            "llm_source": llm_res["source"],
            "llm_cached": bool(llm_res.get("cached", False)),
            "llm_unsupported_sentence_count": int(
                llm_res["unsupported_sentence_count"]
            ),
            "llm_unsupported_claims_rate": float(llm_res["unsupported_claims_rate"]),
            "llm_unsupported_claims": llm_res.get("unsupported_claims") or [],
            "llm_error": llm_res.get("error"),
            "llm_usage": llm_res.get("usage"),
            "det_unsupported_sentence_count": int(
                det["unsupported_sentence_count"]
            ),
            "det_unsupported_claims_rate": float(det["unsupported_claims_rate"]),
            "det_unsupported_claims": det.get("unsupported_claims") or [],
        }

    t0 = time.time()
    if dry_run or judge is None or workers <= 1:
        for item in work_items:
            row = _run_one(item)
            results_map[row["case_id"]] = row
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run_one, item): item[0] for item in work_items}
            done = 0
            for fut in as_completed(futs):
                row = fut.result()  # propagates AuthBillingError / BudgetExceededError
                results_map[row["case_id"]] = row
                done += 1
                if done % 50 == 0 or done == len(work_items):
                    spent = judge.spent_usd
                    print(
                        f"  [{split}:{model_label}] {done}/{len(work_items)} done "
                        f"({time.time() - t0:.1f}s, cumulative API spend=${spent:.4f})",
                        flush=True,
                    )

    for mrow in missing_rows:
        results_map[mrow["case_id"]] = mrow

    ordered_rows = [results_map[cid] for cid in case_ids_order]
    summary = summarize_model_rows(split, model_label, pred_rel_path, ordered_rows)
    return ordered_rows, summary


def _fmt_pct(v: float | None) -> str:
    return "—" if v is None else f"{100.0 * v:.2f}%"


def _fmt_num(v: float | None, nd: int = 4) -> str:
    return "—" if v is None else f"{v:.{nd}f}"


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    meta = summary["metadata"]
    usage = summary["anthropic_usage"]
    lines.append("# Stage 5A Held-Out NarrativeJudge Report (`claude-opus-5-6`)")
    lines.append("")
    lines.append(f"- **Generated (UTC)**: `{meta['timestamp_utc']}`")
    lines.append(
        f"- **Judge Model**: `{meta['judge_model']}` (provider: `anthropic`, `temperature` omitted, "
        f"`max_tokens={ANTHROPIC_MAX_TOKENS}`, `thinking=adaptive`, `effort={ANTHROPIC_EFFORT}`)"
    )
    lines.append(f"- **Cache File**: `{meta['cache_path']}`")
    lines.append(
        f"- **Hard Eval Slice**: 60 cases (5 per stratum × 12 strata, `seed={meta['hard_seed']}`)"
    )
    mode_tag = usage.get("mode", "realtime")
    batch_tag = f" | **Batch ID**: `{usage['batch_id']}`" if usage.get("batch_id") else ""
    think_tag = f" (thinking: `{usage['thinking_tokens']:,}`)" if usage.get("thinking_tokens") else ""
    lines.append(
        f"- **Mode**: `{mode_tag}`{batch_tag} | **API Calls**: `{usage['api_calls']}` (retries: `{usage['retries_used']}`) | "
        f"**Input Tokens**: `{usage['input_tokens']:,}` | **Output Tokens**: `{usage['output_tokens']:,}`{think_tag} | "
        f"**Rate**: `${usage['rate_input_usd_per_1m']:.2f}` / `${usage['rate_output_usd_per_1m']:.2f}` per 1M | "
        f"**Estimated Cost**: **`${usage['estimated_cost_usd']:.4f}`**"
    )
    lines.append("")

    for split_key, title in [
        ("id", "ID Eval (`data/eval/eval_cases.jsonl`, N=250)"),
        ("hard_60", "Hard Eval Stratified Slice (`data/eval_hard/eval_hard_cases.jsonl`, N=60)"),
    ]:
        models = summary["results"].get(split_key, [])
        if not models:
            continue
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            "| Model | Valid JSON | LLM Judged | Fallback | Cached | Sentences | 4–8 Valid | "
            "LLM Unsupp. Sent | LLM Unsupp. Rate | Det Unsupp. Sent | Det Unsupp. Rate | "
            "Sent Agreement | Sent Cohen's κ | Case Spearman ρ |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in models:
            sa = m["sentence_level_agreement"]
            lines.append(
                f"| `{m['model_label']}` "
                f"| {m['valid_json_count']}/{m['case_count']} "
                f"| {m['llm_judge_count']} "
                f"| {m['fallback_count']} "
                f"| {m['cached_count']} "
                f"| {m['total_sentences']} "
                f"| {_fmt_pct(m['sentence_count_valid_rate'])} "
                f"| {m['llm_unsupported_sentence_count']} "
                f"| {_fmt_pct(m['llm_unsupported_claims_rate'])} "
                f"| {m['det_unsupported_sentence_count']} "
                f"| {_fmt_pct(m['det_unsupported_claims_rate'])} "
                f"| {_fmt_pct(sa['raw_agreement'])} "
                f"| {_fmt_num(sa['cohens_kappa'], 3)} "
                f"| {_fmt_num(m['case_level_spearman_rho'], 3)} |"
            )
        lines.append("")

        lines.append(f"### Sentence-Level Confusion Matrix (`det` vs `claude-opus-5-6`) — {split_key}")
        lines.append("")
        lines.append(
            "| Model | Both Supported | Det Only (Det FP) | LLM Only (Det FN) | Both Flagged | Det Precision | Det Recall | Det F1 |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for m in models:
            sa = m["sentence_level_agreement"]
            lines.append(
                f"| `{m['model_label']}` "
                f"| {sa['both_supported']} "
                f"| {sa['det_only_flagged']} "
                f"| {sa['llm_only_flagged']} "
                f"| {sa['both_flagged']} "
                f"| {_fmt_num(sa['det_precision_vs_llm'], 3)} "
                f"| {_fmt_num(sa['det_recall_vs_llm'], 3)} "
                f"| {_fmt_num(sa['det_f1_vs_llm'], 3)} |"
            )
        lines.append("")

    # Overall pooled agreement across all judged sentences
    for label, agg in [
        ("Pooled (ID + Hard 60)", summary.get("pooled_agreement")),
        ("ID Only", summary.get("id_pooled_agreement")),
        ("Hard 60 Only", summary.get("hard_pooled_agreement")),
    ]:
        if not agg:
            continue
        sa = agg["sentence_level"]
        ca = agg["case_level"]
        lines.append(
            f"- **{label}**: `{sa['count']}` sentences — raw agreement `{_fmt_pct(sa['raw_agreement'])}`, "
            f"Cohen's κ `{_fmt_num(sa['cohens_kappa'], 3)}` "
            f"(both_supp={sa['both_supported']}, det_only={sa['det_only_flagged']}, "
            f"llm_only={sa['llm_only_flagged']}, both_flag={sa['both_flagged']}); "
            f"case-level κ `{_fmt_num(ca['cohens_kappa'], 3)}`, Spearman ρ `{_fmt_num(agg['case_spearman_rho'], 3)}`."
        )
    lines.append("")

    lines.append("## Representative Flagged Claim Examples (`claude-opus-5-6`)")
    lines.append("")
    for split_key in ("id", "hard_60"):
        models = summary["results"].get(split_key, [])
        if not models:
            continue
        lines.append(f"### Split: `{split_key}`")
        lines.append("")
        for m in models:
            exs = m["examples_llm_flagged"]
            lines.append(f"**`{m['model_label']}`** ({m['llm_unsupported_sentence_count']} semantic-flagged sentences):")
            if not exs:
                lines.append("- None flagged by `claude-opus-5-6`.")
            else:
                for ex in exs:
                    det_tag = "det=FLAGGED" if ex["det_also_flagged_sentence"] else "det=OK"
                    lines.append(
                        f"- `{ex['case_id']}` ({ex['stratum']}, sent #{ex['sentence_index']}, {det_tag}): "
                        f"claims={json.dumps(ex['llm_claims'], ensure_ascii=False)} | "
                        f"\"{ex['sentence']}\""
                    )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def compute_pooled(rows: list[dict[str, Any]]) -> dict[str, Any]:
    scored = [r for r in rows if r["has_narrative"]]
    sent_det: list[int] = []
    sent_llm: list[int] = []
    case_det: list[int] = []
    case_llm: list[int] = []
    case_det_r: list[float] = []
    case_llm_r: list[float] = []
    for r in scored:
        d_idx = flagged_indices(r["det_unsupported_claims"])
        l_idx = flagged_indices(r["llm_unsupported_claims"])
        for i in range(r["sentence_count"]):
            sent_det.append(1 if i in d_idx else 0)
            sent_llm.append(1 if i in l_idx else 0)
        case_det.append(1 if d_idx else 0)
        case_llm.append(1 if l_idx else 0)
        case_det_r.append(float(r["det_unsupported_claims_rate"]))
        case_llm_r.append(float(r["llm_unsupported_claims_rate"]))
    return {
        "scored_narratives": len(scored),
        "sentence_level": binary_agreement_stats(sent_det, sent_llm),
        "case_level": binary_agreement_stats(case_det, case_llm),
        "case_spearman_rho": spearman_corr(case_det_r, case_llm_r),
    }


def _collect_unique_uncached(
    datasets: list[tuple[str, str, str, dict[str, dict[str, Any]], list[str]]],
    judge: TrackedNarrativeJudge,
) -> dict[str, dict[str, Any]]:
    """Collect unique uncached `(cache_key -> {case_id, packet_text, narrative, sentences})` items."""
    unique: dict[str, dict[str, Any]] = {}
    for split, label, pred_rel, cases_by_id, case_order in datasets:
        preds = load_jsonl(ROOT / pred_rel)
        preds_by_id = {str(p["case_id"]): p for p in preds}
        for cid in case_order:
            pred = preds_by_id.get(cid)
            parsed = pred.get("parsed_output") if pred else None
            narrative = (
                parsed.get("narrative", "")
                if isinstance(parsed, dict) and isinstance(parsed.get("narrative"), str)
                else ""
            )
            if not narrative.strip():
                continue
            pkt = str(cases_by_id[cid]["packet_text"])
            key = _cache_key(judge.model_id, pkt, narrative)
            if key in judge._cache or key in unique:
                continue
            sents = split_sentences(narrative)
            if not sents:
                # Write empty-narrative result straight to cache (no API call needed)
                judge._append_cache(
                    key,
                    {
                        "case_id": cid,
                        "model_id": judge.model_id,
                        "source": "llm_judge",
                        "cached": False,
                        "sentence_count": 0,
                        "sentence_count_valid": False,
                        "unsupported_sentence_count": 0,
                        "unsupported_claims_rate": 1.0,
                        "unsupported_claims": [],
                        "error": None,
                    },
                )
                continue
            unique[key] = {
                "cache_key": key,
                "case_id": cid,
                "packet_text": pkt,
                "narrative": narrative,
                "sentences": sents,
            }
    return unique


def run_anthropic_batch(
    datasets: list[tuple[str, str, str, dict[str, dict[str, Any]], list[str]]],
    judge: TrackedNarrativeJudge,
    out_dir: Path,
    *,
    resume_batch_id: str | None = None,
    submit_only: bool = False,
    poll_seconds: int = 15,
    max_wait_seconds: int = 1800,
) -> dict[str, Any]:
    """Submit or resume an Anthropic Message Batch (50% discount) and populate judge cache."""
    assert judge.api_key is not None
    manifest_path = out_dir / "batch_manifest.json"
    headers = {
        "x-api-key": judge.api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    base_url = f"{judge.base_url}/v1/messages/batches"

    # Build lookup of all items so we can map custom_id -> (cache_key, sentences, packet, narrative, case_id)
    unique_items = _collect_unique_uncached(datasets, judge)
    all_by_key: dict[str, dict[str, Any]] = dict(unique_items)

    client = httpx.Client(timeout=120.0)
    try:
        if resume_batch_id:
            batch_id = resume_batch_id
            if not manifest_path.exists():
                raise RuntimeError(f"Missing manifest for resume: {manifest_path}")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            id_to_key: dict[str, str] = manifest["custom_id_to_cache_key"]
            # Re-hydrate any key that wasn't already in judge._cache
            for split, label, pred_rel, cases_by_id, case_order in datasets:
                preds = load_jsonl(ROOT / pred_rel)
                preds_by_id = {str(p["case_id"]): p for p in preds}
                for cid in case_order:
                    pred = preds_by_id.get(cid)
                    parsed = pred.get("parsed_output") if pred else None
                    narrative = (
                        parsed.get("narrative", "")
                        if isinstance(parsed, dict) and isinstance(parsed.get("narrative"), str)
                        else ""
                    )
                    if not narrative.strip():
                        continue
                    pkt = str(cases_by_id[cid]["packet_text"])
                    key = _cache_key(judge.model_id, pkt, narrative)
                    if key not in all_by_key:
                        all_by_key[key] = {
                            "cache_key": key,
                            "case_id": cid,
                            "packet_text": pkt,
                            "narrative": narrative,
                            "sentences": split_sentences(narrative),
                        }
            print(f"Resuming Anthropic batch: {batch_id} ({len(id_to_key)} items)", flush=True)
        else:
            if not unique_items:
                print("All items already cached! Skipping batch submission.", flush=True)
                return {
                    "mode": "batch",
                    "batch_id": None,
                    "api_calls": 0,
                    "retries_used": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "thinking_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 0,
                    "rate_input_usd_per_1m": round(judge.rate_in * BATCH_DISCOUNT, 4),
                    "rate_output_usd_per_1m": round(judge.rate_out * BATCH_DISCOUNT, 4),
                    "estimated_cost_usd": 0.0,
                    "errored_count": 0,
                }

            requests_payload: list[dict[str, Any]] = []
            id_to_key = {}
            for idx, (key, item) in enumerate(sorted(unique_items.items())):
                custom_id = f"r_{idx:05d}"
                id_to_key[custom_id] = key
                user_prompt = judge._build_user_prompt(item["packet_text"], item["sentences"])
                requests_payload.append(
                    {
                        "custom_id": custom_id,
                        "params": {
                            "model": judge.model_id,
                            "max_tokens": ANTHROPIC_MAX_TOKENS,
                            "system": _JUDGE_SYSTEM_PROMPT,
                            "thinking": {"type": "adaptive"},
                            "output_config": {"effort": ANTHROPIC_EFFORT},
                            "messages": [{"role": "user", "content": user_prompt}],
                        },
                    }
                )

            print(
                f"Submitting Anthropic Message Batch: {len(requests_payload)} unique uncached calls "
                f"(model={judge.model_id}, max_tokens={ANTHROPIC_MAX_TOKENS}, effort={ANTHROPIC_EFFORT})...",
                flush=True,
            )
            resp = client.post(base_url, headers=headers, json={"requests": requests_payload})
            if resp.status_code in FATAL_AUTH_STATUS_CODES:
                raise AuthBillingError(f"HTTP {resp.status_code}: {resp.text[:400]}")
            if resp.status_code >= 400:
                raise RuntimeError(f"Batch submit failed HTTP {resp.status_code}: {resp.text[:500]}")
            batch_info = resp.json()
            batch_id = batch_info["id"]
            out_dir.mkdir(parents=True, exist_ok=True)
            manifest_path.write_text(
                json.dumps(
                    {
                        "batch_id": batch_id,
                        "model_id": judge.model_id,
                        "created_at": batch_info.get("created_at"),
                        "request_count": len(requests_payload),
                        "custom_id_to_cache_key": id_to_key,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            print(f"Submitted batch_id={batch_id} (saved manifest to {manifest_path})", flush=True)
            if submit_only:
                return {"mode": "batch_submit_only", "batch_id": batch_id}

        # Poll until ended
        t_start = time.time()
        batch_status: dict[str, Any] = {}
        while True:
            r = client.get(f"{base_url}/{batch_id}", headers=headers)
            if r.status_code in FATAL_AUTH_STATUS_CODES:
                raise AuthBillingError(f"HTTP {r.status_code}: {r.text[:400]}")
            if r.status_code in RETRYABLE_STATUS_CODES:
                time.sleep(poll_seconds)
                continue
            r.raise_for_status()
            batch_status = r.json()
            ps = batch_status.get("processing_status")
            rc = batch_status.get("request_counts", {})
            elapsed = time.time() - t_start
            print(
                f"  [batch {batch_id}] status={ps} counts={rc} elapsed={elapsed:.0f}s",
                flush=True,
            )
            if ps == "ended":
                break
            if elapsed >= max_wait_seconds:
                raise TimeoutError(
                    f"Batch {batch_id} still {ps} after {elapsed:.0f}s. "
                    f"Resume with --mode batch --resume-batch {batch_id}"
                )
            time.sleep(poll_seconds)

        results_url = batch_status.get("results_url")
        if not results_url:
            raise RuntimeError(f"Batch ended without results_url: {batch_status}")

        # Stream results JSONL
        api_calls = 0
        in_tok = 0
        out_tok = 0
        think_tok = 0
        cr_tok = 0
        cc_tok = 0
        succeeded = 0
        errored_keys: list[tuple[str, str]] = []

        with client.stream("GET", results_url, headers=headers) as stream:
            stream.raise_for_status()
            for line in stream.iter_lines():
                if not line or not line.strip():
                    continue
                rec = json.loads(line)
                cid = rec.get("custom_id", "")
                key = id_to_key.get(cid)
                res = rec.get("result") or {}
                rtype = res.get("type")
                if rtype != "succeeded":
                    errored_keys.append((key or cid, f"{rtype}: {str(res.get('error'))[:200]}"))
                    continue
                msg = res.get("message") or {}
                usage = msg.get("usage") or {}
                api_calls += 1
                in_tok += int(usage.get("input_tokens") or 0)
                out_tok += int(usage.get("output_tokens") or 0)
                cr_tok += int(usage.get("cache_read_input_tokens") or 0)
                cc_tok += int(usage.get("cache_creation_input_tokens") or 0)
                details = usage.get("output_tokens_details") or {}
                think_tok += int(details.get("thinking_tokens") or 0)

                if not key or key not in all_by_key:
                    continue
                item = all_by_key[key]
                sents = item["sentences"]
                blocks = msg.get("content") or []
                raw_text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
                try:
                    unsupp_count, unsupp_claims = judge._parse_judge_payload(raw_text, sents)
                except ValueError as exc:
                    errored_keys.append((key, f"parse_error({msg.get('stop_reason')}): {exc}"))
                    continue

                cache_result = {
                    "case_id": item["case_id"],
                    "model_id": judge.model_id,
                    "source": "llm_judge",
                    "cached": False,
                    "sentence_count": len(sents),
                    "sentence_count_valid": 4 <= len(sents) <= 8,
                    "unsupported_sentence_count": unsupp_count,
                    "unsupported_claims_rate": unsupp_count / len(sents),
                    "unsupported_claims": unsupp_claims,
                    "error": None,
                }
                judge._append_cache(key, cache_result)
                succeeded += 1

        rate_in = judge.rate_in * BATCH_DISCOUNT
        rate_out = judge.rate_out * BATCH_DISCOUNT
        cost = compute_cost_usd(in_tok, out_tok, rate_in, rate_out)
        print(
            f"Batch complete: succeeded={succeeded}, errored={len(errored_keys)}, "
            f"in={in_tok:,}, out={out_tok:,} (thinking={think_tok:,}), "
            f"batch_cost=${cost:.4f}",
            flush=True,
        )
        if errored_keys:
            print(f"Sample batch errors: {errored_keys[:5]}", flush=True)

        return {
            "mode": "batch",
            "batch_id": batch_id,
            "api_calls": api_calls,
            "retries_used": 0,
            "succeeded": succeeded,
            "errored_count": len(errored_keys),
            "errored_samples": errored_keys[:10],
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thinking_tokens": think_tok,
            "cache_read_input_tokens": cr_tok,
            "cache_creation_input_tokens": cc_tok,
            "rate_input_usd_per_1m": round(rate_in, 4),
            "rate_output_usd_per_1m": round(rate_out, 4),
            "estimated_cost_usd": round(cost, 6),
        }
    finally:
        client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Stage 5A NarrativeJudge audit.")
    parser.add_argument("--model", default="claude-opus-5-6")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-cost-usd", type=float, default=35.0)
    parser.add_argument("--hard-per-stratum", type=int, default=5)
    parser.add_argument("--hard-seed", type=int, default=42)
    parser.add_argument("--cache-path", default=str(DEFAULT_CACHE_PATH))
    parser.add_argument("--out-dir", default="results/final/narrative_judge")
    parser.add_argument(
        "--pilot",
        type=int,
        default=0,
        help="Run only N calls on ID champion model to verify auth & real token cost.",
    )
    parser.add_argument(
        "--mode",
        choices=("batch", "realtime"),
        default="batch",
        help="Execution mode: 'batch' (Anthropic Message Batches API, 50% discount) or 'realtime'.",
    )
    parser.add_argument(
        "--resume-batch",
        default=None,
        help="Resume polling/downloading an existing Anthropic batch_id.",
    )
    parser.add_argument(
        "--submit-only",
        action="store_true",
        help="In batch mode, submit the batch and exit with batch_id saved to batch_manifest.json.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-hard", action="store_true")
    parser.add_argument("--only-hard", action="store_true")
    args = parser.parse_args()

    load_dotenv_safe()
    if not args.dry_run and not os.getenv("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY is not set in environment or .env", file=sys.stderr)
        return 2

    id_cases = load_jsonl(ID_EVAL_PATH)
    id_by_id = {str(r["case_id"]): r for r in id_cases}
    id_order = [str(r["case_id"]) for r in id_cases]

    hard_cases = load_jsonl(HARD_EVAL_PATH)
    hard_slice = select_hard_slice(
        hard_cases, per_stratum=args.hard_per_stratum, seed=args.hard_seed
    )
    hard_by_id = {str(r["case_id"]): r for r in hard_slice}
    hard_order = [str(r["case_id"]) for r in hard_slice]

    cache_path = ROOT / args.cache_path if not Path(args.cache_path).is_absolute() else Path(args.cache_path)
    out_dir = ROOT / args.out_dir if not Path(args.out_dir).is_absolute() else Path(args.out_dir)

    judge: TrackedNarrativeJudge | None = None
    if not args.dry_run:
        judge = TrackedNarrativeJudge(
            model_id=args.model,
            cache_path=cache_path,
            max_cost_usd=args.max_cost_usd,
            max_workers=args.workers,
        )

    try:
        if args.pilot > 0:
            label, pred_rel = ID_MODELS[0]
            pilot_order = id_order[: args.pilot]
            print(f"Running pilot ({args.pilot} calls) on ID:{label} with {args.model}...")
            rows, summ = evaluate_model(
                "pilot",
                label,
                pred_rel,
                id_by_id,
                pilot_order,
                judge,
                workers=min(args.workers, args.pilot),
                dry_run=args.dry_run,
            )
            usage = judge.usage_snapshot() if judge else {}
            calls = max(1, usage.get("api_calls", 0))
            avg_in = usage.get("input_tokens", 0) / calls
            avg_out = usage.get("output_tokens", 0) / calls
            rate_in, rate_out = get_pricing_rates(args.model)
            per_call_cost = compute_cost_usd(avg_in, avg_out, rate_in, rate_out)
            est_total_calls = len(ID_MODELS) * len(id_order) + len(HARD_MODELS) * len(hard_order)
            print(json.dumps({
                "pilot_summary": {
                    "llm_judge_count": summ["llm_judge_count"],
                    "fallback_count": summ["fallback_count"],
                    "cached_count": summ["cached_count"],
                    "llm_unsupported_sentence_count": summ["llm_unsupported_sentence_count"],
                    "det_unsupported_sentence_count": summ["det_unsupported_sentence_count"],
                },
                "usage": usage,
                "avg_input_tokens_per_call": round(avg_in, 1),
                "avg_output_tokens_per_call": round(avg_out, 1),
                "est_cost_per_call_usd": round(per_call_cost, 6),
                "projected_total_calls": est_total_calls,
                "projected_total_cost_usd": round(per_call_cost * est_total_calls, 2),
            }, indent=2))
            if summ["fallback_count"] > 0:
                print("WARNING: Pilot hit fallback:", [r["llm_error"] for r in rows if r["llm_error"]])
            return 0

        raw_dir = out_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        results_by_split: dict[str, list[dict[str, Any]]] = {"id": [], "hard_60": []}
        id_all_rows: list[dict[str, Any]] = []
        hard_all_rows: list[dict[str, Any]] = []

        datasets: list[tuple[str, str, str, dict[str, dict[str, Any]], list[str]]] = []
        if not args.only_hard:
            for label, pred_rel in ID_MODELS:
                datasets.append(("id", label, pred_rel, id_by_id, id_order))
        if not args.skip_hard:
            for label, pred_rel in HARD_MODELS:
                datasets.append(("hard_60", label, pred_rel, hard_by_id, hard_order))

        batch_usage: dict[str, Any] | None = None
        if not args.dry_run and judge is not None and args.mode == "batch":
            batch_usage = run_anthropic_batch(
                datasets,
                judge,
                out_dir,
                resume_batch_id=args.resume_batch,
                submit_only=args.submit_only,
            )
            if args.submit_only:
                return 0
            # Retry any rare errored/uncached items via realtime API so fallback_count -> 0
            remaining = _collect_unique_uncached(datasets, judge)
            if remaining:
                print(
                    f"Retrying {len(remaining)} uncached/errored items via realtime API...",
                    flush=True,
                )

        if not args.only_hard:
            for label, pred_rel in ID_MODELS:
                print(f"=== Evaluating ID:{label} ({len(id_order)} cases) ===", flush=True)
                rows, summ = evaluate_model(
                    "id",
                    label,
                    pred_rel,
                    id_by_id,
                    id_order,
                    judge,
                    workers=args.workers,
                    dry_run=args.dry_run,
                )
                save_jsonl(raw_dir / f"id__{label}.jsonl", rows)
                results_by_split["id"].append(summ)
                id_all_rows.extend(rows)

        if not args.skip_hard:
            for label, pred_rel in HARD_MODELS:
                print(
                    f"=== Evaluating HARD-60:{label} ({len(hard_order)} cases) ===",
                    flush=True,
                )
                rows, summ = evaluate_model(
                    "hard_60",
                    label,
                    pred_rel,
                    hard_by_id,
                    hard_order,
                    judge,
                    workers=args.workers,
                    dry_run=args.dry_run,
                )
                save_jsonl(raw_dir / f"hard_60__{label}.jsonl", rows)
                results_by_split["hard_60"].append(summ)
                hard_all_rows.extend(rows)

        if batch_usage is not None and judge is not None:
            rt = judge.usage_snapshot()
            usage_final = {
                "mode": "batch+realtime_retry" if rt["api_calls"] > 0 else "batch",
                "batch_id": batch_usage.get("batch_id"),
                "api_calls": batch_usage.get("api_calls", 0) + rt["api_calls"],
                "batch_api_calls": batch_usage.get("api_calls", 0),
                "realtime_retry_calls": rt["api_calls"],
                "retries_used": rt["retries_used"],
                "input_tokens": batch_usage.get("input_tokens", 0) + rt["input_tokens"],
                "output_tokens": batch_usage.get("output_tokens", 0) + rt["output_tokens"],
                "thinking_tokens": batch_usage.get("thinking_tokens", 0),
                "cache_read_input_tokens": batch_usage.get("cache_read_input_tokens", 0) + rt["cache_read_input_tokens"],
                "cache_creation_input_tokens": batch_usage.get("cache_creation_input_tokens", 0) + rt["cache_creation_input_tokens"],
                "rate_input_usd_per_1m": batch_usage["rate_input_usd_per_1m"],
                "rate_output_usd_per_1m": batch_usage["rate_output_usd_per_1m"],
                "batch_cost_usd": batch_usage["estimated_cost_usd"],
                "realtime_retry_cost_usd": rt["estimated_cost_usd"],
                "estimated_cost_usd": round(
                    batch_usage["estimated_cost_usd"] + rt["estimated_cost_usd"], 6
                ),
            }
        elif judge is not None:
            usage_final = judge.usage_snapshot()
        else:
            usage_final = {
                "api_calls": 0,
                "retries_used": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "rate_input_usd_per_1m": DEFAULT_RATE_IN,
                "rate_output_usd_per_1m": DEFAULT_RATE_OUT,
                "estimated_cost_usd": 0.0,
            }

        pooled_rows = id_all_rows + hard_all_rows
        summary = {
            "metadata": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "judge_model": args.model,
                "provider": "anthropic",
                "cache_path": str(cache_path.relative_to(ROOT))
                if cache_path.is_relative_to(ROOT)
                else str(cache_path),
                "hard_seed": args.hard_seed,
                "hard_per_stratum": args.hard_per_stratum,
                "hard_slice_case_ids": hard_order,
                "max_cost_usd": args.max_cost_usd,
                "workers": args.workers,
                "dry_run": args.dry_run,
            },
            "anthropic_usage": usage_final,
            "results": results_by_split,
            "id_pooled_agreement": compute_pooled(id_all_rows) if id_all_rows else None,
            "hard_pooled_agreement": compute_pooled(hard_all_rows) if hard_all_rows else None,
            "pooled_agreement": compute_pooled(pooled_rows) if pooled_rows else None,
        }

        summary_path = out_dir / "narrative_judge_summary.json"
        report_path = out_dir / "narrative_judge_report.md"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        report_md = render_markdown_report(summary)
        report_path.write_text(report_md, encoding="utf-8")

        print(f"\nSaved: {summary_path}")
        print(f"Saved: {report_path}")
        print(f"Anthropic usage: {json.dumps(usage_final)}")
        return 0
    except (AuthBillingError, BudgetExceededError) as exc:
        print(f"FATAL ABORT: {exc}", file=sys.stderr)
        if judge is not None:
            print(
                f"Usage before abort: {json.dumps(judge.usage_snapshot())}",
                file=sys.stderr,
            )
        return 3
    finally:
        if judge is not None:
            judge.close()


if __name__ == "__main__":
    raise SystemExit(main())
