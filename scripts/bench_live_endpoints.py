#!/usr/bin/env python3
"""Live HTTPS verification and online benchmarking for Zorbe KYC Modal endpoints.

Verifies health, Bearer auth fail-closed (401 without token), weights download routes,
default system-prompt fallback (user-only message), zero ``<think>`` leak inside
``choices[0].message.content``, Draft 2020-12 schema validity, offline parity,
sequential single-request latency/cost (N=30, c=1), and concurrent burst latency/cost
(N=24, c=8).

NEVER writes Bearer tokens into JSON reports, Markdown reports, or stdout logs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kyc.bench.prompts import build_messages
from kyc.eval.metrics import score_predictions, validate_decision
from kyc.schema import EvalCase, ModelPredictionRecord, load_json_schema
from kyc.serve.modal_bench import MODAL_GPU_HOURLY_USD
from kyc.serve.modal_vllm import split_reasoning_fallback

DEFAULT_EVAL_PATH = REPO_ROOT / "data" / "eval" / "eval_cases.jsonl"
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "stage6_serving"
PUBLISHED_SCHEMA = load_json_schema()

DEFAULT_OFFLINE_PREDS = {
    "4b": REPO_ROOT
    / "results/stage5_hillclimb/o2_cds_po_cctpo_4b/id/o2-cds-po-cctpo-4b__o2_rl__compact_checklist.jsonl",
    "2b": REPO_ROOT
    / "results/stage5_hillclimb/o2_cds_po_cctpo_qwen35_2b/id/o2-cds-po-cctpo-qwen35-2b__o2_rl__compact_checklist.jsonl",
}


def _load_dotenv(env_path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not env_path.is_file():
        return values
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def _load_eval_cases(path: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                cases.append(EvalCase.model_validate_json(line))
    return cases


def _select_stratified_cases(cases: Sequence[EvalCase], n: int) -> list[EvalCase]:
    """Deterministically select ``n`` cases stratified across (decision, stratum)."""
    buckets: dict[tuple[str, str], list[EvalCase]] = defaultdict(list)
    for c in cases:
        buckets[(c.ground_truth.decision.value, c.stratum)].append(c)
    ordered_keys = sorted(buckets.keys())
    selected: list[EvalCase] = []
    idx = 0
    while len(selected) < min(n, len(cases)):
        added = False
        for key in ordered_keys:
            bucket = buckets[key]
            if idx < len(bucket):
                selected.append(bucket[idx])
                added = True
                if len(selected) >= min(n, len(cases)):
                    break
        if not added:
            break
        idx += 1
    return selected


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (pct / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _has_think_leak(text: str | None) -> bool:
    if not text:
        return False
    low = text.lower()
    return "<think>" in low or "</think>" in low


def _load_offline_preds(path: Path | None) -> dict[str, ModelPredictionRecord]:
    if path is None or not path.is_file():
        return {}
    out: dict[str, ModelPredictionRecord] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = ModelPredictionRecord.model_validate_json(line)
                out[rec.case_id] = rec
    return out


def _estimate_reasoning_tokens(resp_json: dict[str, Any], reasoning: str | None) -> int:
    usage = resp_json.get("usage") or {}
    if isinstance(usage, dict):
        details = usage.get("completion_tokens_details") or {}
        if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
            return int(details["reasoning_tokens"])
    if reasoning:
        return max(1, len(reasoning) // 4)
    return 0


def _build_record_from_http(
    *,
    case: EvalCase,
    model_id: str,
    prompt_mode: str,
    resp_status: int,
    resp_text: str,
    resp_json: dict[str, Any] | None,
    latency_ms: float,
    cost_usd: float,
    parameters: str,
) -> tuple[ModelPredictionRecord, bool, int]:
    """Return ``(record, think_leaked_in_content, reasoning_tokens)``."""
    if resp_status != 200 or not isinstance(resp_json, dict):
        return (
            ModelPredictionRecord(
                case_id=case.case_id,
                model_id=model_id,
                stage="live_serving",
                prompt_mode=prompt_mode,
                raw_response="",
                schema_valid=False,
                latency_ms=latency_ms,
                cost_usd=cost_usd,
                error=f"HTTP {resp_status}: {resp_text[:300]}",
                parameters=parameters,
            ),
            False,
            0,
        )
    choices = resp_json.get("choices") or []
    first = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = first.get("message") or {}
    raw_content = str(msg.get("content") or "") if isinstance(msg, dict) else ""
    raw_reasoning = (
        msg.get("reasoning_content") or msg.get("reasoning") if isinstance(msg, dict) else None
    )
    think_leaked = _has_think_leak(raw_content)
    clean_content, clean_reasoning = split_reasoning_fallback(
        raw_content, str(raw_reasoning) if raw_reasoning is not None else None
    )
    usage = resp_json.get("usage") or {}
    in_tok = int(usage.get("prompt_tokens") or 0) if isinstance(usage, dict) else 0
    out_tok = int(usage.get("completion_tokens") or 0) if isinstance(usage, dict) else 0
    r_tok = _estimate_reasoning_tokens(resp_json, clean_reasoning)

    parsed_obj: dict[str, Any] | None = None
    parse_err: str | None = None
    try:
        candidate = json.loads(raw_content)
        if isinstance(candidate, dict):
            parsed_obj = candidate
        else:
            parse_err = f"Expected JSON object, got {type(candidate).__name__}"
    except Exception as exc:
        parse_err = f"JSON parse error: {exc}"

    rec = ModelPredictionRecord(
        case_id=case.case_id,
        model_id=model_id,
        stage="live_serving",
        prompt_mode=prompt_mode,
        raw_response=raw_content,
        reasoning_trace=clean_reasoning,
        parsed_output=parsed_obj,
        schema_valid=False,
        latency_ms=latency_ms,
        input_tokens=in_tok,
        output_tokens=out_tok,
        cost_usd=cost_usd,
        error=parse_err,
        parameters=parameters,
    )
    validated, errs = validate_decision(rec)
    if validated is not None and not errs and not think_leaked:
        rec = rec.model_copy(update={"schema_valid": True, "error": None})
    else:
        err_msg = "; ".join(errs) if errs else parse_err
        if think_leaked:
            err_msg = f"think_tag_leaked_in_content; {err_msg or ''}".strip("; ")
        rec = rec.model_copy(update={"schema_valid": False, "error": err_msg})
    return rec, think_leaked, r_tok


async def _run_batch(
    *,
    base_url: str,
    token: str,
    model_name: str,
    parameters: str,
    cases: Sequence[EvalCase],
    concurrency: int,
    hourly_rate_usd: float,
    prompt_mode: str = "compact_checklist",
    max_tokens: int = 3072,
    timeout_s: float = 240.0,
) -> tuple[list[ModelPredictionRecord], dict[str, Any]]:
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    sem = asyncio.Semaphore(max(1, concurrency))
    t_wall_start = time.perf_counter()

    async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
        async def _call(case: EvalCase) -> tuple[ModelPredictionRecord, bool, int]:
            payload: dict[str, Any] = {
                "model": model_name,
                "messages": build_messages(case.packet_text, prompt_mode=prompt_mode),
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "KYCDecision",
                        "schema": PUBLISHED_SCHEMA,
                        "strict": False,
                    },
                },
            }
            async with sem:
                t0 = time.perf_counter()
                try:
                    resp = await client.post(
                        f"{base_url}/v1/chat/completions", headers=headers, json=payload
                    )
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    resp_json = None
                    try:
                        resp_json = resp.json()
                    except Exception:
                        resp_json = None
                    return _build_record_from_http(
                        case=case,
                        model_id=model_name,
                        prompt_mode=prompt_mode,
                        resp_status=resp.status_code,
                        resp_text=resp.text,
                        resp_json=resp_json if isinstance(resp_json, dict) else None,
                        latency_ms=latency_ms,
                        cost_usd=0.0,
                        parameters=parameters,
                    )
                except Exception as exc:
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    return (
                        ModelPredictionRecord(
                            case_id=case.case_id,
                            model_id=model_name,
                            stage="live_serving",
                            prompt_mode=prompt_mode,
                            raw_response="",
                            schema_valid=False,
                            latency_ms=latency_ms,
                            error=f"{type(exc).__name__}: {exc}",
                            parameters=parameters,
                        ),
                        False,
                        0,
                    )

        results = list(await asyncio.gather(*(_call(c) for c in cases)))

    wall_s = time.perf_counter() - t_wall_start
    n = max(1, len(cases))
    total_cost_usd = (wall_s / 3600.0) * hourly_rate_usd
    cost_per_case = total_cost_usd / n
    cost_per_1k = cost_per_case * 1000.0

    records: list[ModelPredictionRecord] = []
    think_leaks = 0
    reasoning_tokens: list[int] = []
    for rec, leaked, r_tok in results:
        records.append(rec.model_copy(update={"cost_usd": cost_per_case}))
        if leaked:
            think_leaks += 1
        reasoning_tokens.append(r_tok)

    latencies = [r.latency_ms for r in records]
    in_toks = [r.input_tokens or 0 for r in records]
    out_toks = [r.output_tokens or 0 for r in records]
    valid_count = sum(1 for r in records if r.schema_valid)
    total_out_toks = sum(out_toks)
    per_req_tps = [
        (r.output_tokens or 0) / max(r.latency_ms / 1000.0, 1e-6)
        for r in records
        if r.schema_valid
    ]

    summary = {
        "n_cases": len(cases),
        "concurrency": concurrency,
        "wall_seconds": round(wall_s, 3),
        "throughput_cases_per_s": round(len(cases) / max(wall_s, 1e-6), 4),
        "latency_p50_ms": round(_percentile(latencies, 50.0), 1),
        "latency_p95_ms": round(_percentile(latencies, 95.0), 1),
        "latency_mean_ms": round(statistics.fmean(latencies), 1) if latencies else 0.0,
        "latency_min_ms": round(min(latencies), 1) if latencies else 0.0,
        "latency_max_ms": round(max(latencies), 1) if latencies else 0.0,
        "avg_prompt_tokens": round(statistics.fmean(in_toks), 1) if in_toks else 0.0,
        "avg_completion_tokens": round(statistics.fmean(out_toks), 1) if out_toks else 0.0,
        "avg_reasoning_tokens_est": round(statistics.fmean(reasoning_tokens), 1)
        if reasoning_tokens
        else 0.0,
        "mean_output_tok_per_s_per_req": round(statistics.fmean(per_req_tps), 2)
        if per_req_tps
        else 0.0,
        "aggregate_output_tok_per_s": round(total_out_toks / max(wall_s, 1e-6), 2),
        "schema_valid_count": valid_count,
        "schema_valid_rate": round(valid_count / n, 4),
        "think_leak_count": think_leaks,
        "gpu_hourly_usd": hourly_rate_usd,
        "total_cost_usd": round(total_cost_usd, 6),
        "cost_per_1k_cases_usd": round(cost_per_1k, 4),
    }
    return records, summary


def _compare_with_offline(
    cases: Sequence[EvalCase],
    live_records: Sequence[ModelPredictionRecord],
    offline_map: dict[str, ModelPredictionRecord],
) -> dict[str, Any]:
    if not offline_map:
        return {"available": False}
    live_by_id = {r.case_id: r for r in live_records}
    matched = 0
    decision_agree = 0
    live_correct = 0
    off_correct = 0
    mismatches: list[dict[str, Any]] = []
    for c in cases:
        lr = live_by_id.get(c.case_id)
        or_ = offline_map.get(c.case_id)
        if not lr or not or_:
            continue
        matched += 1
        ld = (lr.parsed_output or {}).get("decision") if lr.schema_valid else None
        od = (or_.parsed_output or {}).get("decision") if or_.schema_valid else None
        gt = c.ground_truth.decision.value
        if ld == od:
            decision_agree += 1
        else:
            mismatches.append({"case_id": c.case_id, "gt": gt, "live": ld, "offline": od})
        if ld == gt:
            live_correct += 1
        if od == gt:
            off_correct += 1
    if matched == 0:
        return {"available": False}
    off_recs = [offline_map[c.case_id] for c in cases if c.case_id in offline_map]
    off_metrics = score_predictions(
        [c for c in cases if c.case_id in offline_map], off_recs
    )
    return {
        "available": True,
        "matched_cases": matched,
        "decision_agreement_rate": round(decision_agree / matched, 4),
        "live_decision_accuracy": round(live_correct / matched, 4),
        "offline_decision_accuracy": round(off_correct / matched, 4),
        "offline_screening_macro_f1": round(float(off_metrics["screening_macro_f1"]), 4),
        "mismatches": mismatches,
    }


def _verify_endpoint_contract(
    *,
    base_url: str,
    token: str,
    expected_model: str,
    sample_case: EvalCase,
    timeout_s: float = 240.0,
) -> dict[str, Any]:
    """Run health, 401 auth fail-closed, weights download, and user-only fallback checks."""
    checks: dict[str, Any] = {}
    auth_headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        # 1. GET /health (may wake scale-to-zero container)
        t0 = time.perf_counter()
        r_health = client.get(f"{base_url}/health")
        cold_or_health_ms = (time.perf_counter() - t0) * 1000.0
        checks["health_status"] = r_health.status_code
        checks["health_latency_ms"] = round(cold_or_health_ms, 1)
        checks["health_body"] = r_health.json() if r_health.status_code == 200 else r_health.text[:300]

        # 2. Unauthenticated 401 checks
        r_models_noauth = client.get(f"{base_url}/v1/models")
        r_chat_noauth = client.post(
            f"{base_url}/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "ping"}]},
        )
        r_manifest_noauth = client.get(f"{base_url}/v1/weights/manifest")
        checks["models_noauth_status"] = r_models_noauth.status_code
        checks["chat_noauth_status"] = r_chat_noauth.status_code
        checks["weights_manifest_noauth_status"] = r_manifest_noauth.status_code

        # 3. Authenticated /v1/models
        r_models = client.get(f"{base_url}/v1/models", headers=auth_headers)
        models_body = r_models.json() if r_models.status_code == 200 else {}
        model_ids = [
            item.get("id") for item in (models_body.get("data") or []) if isinstance(item, dict)
        ]
        checks["models_auth_status"] = r_models.status_code
        checks["served_models"] = model_ids
        checks["expected_model_present"] = expected_model in model_ids

        # 4. Authenticated /v1/weights/manifest and /v1/weights/files/config.json
        r_manifest = client.get(f"{base_url}/v1/weights/manifest", headers=auth_headers)
        manifest_body = r_manifest.json() if r_manifest.status_code == 200 else {}
        checks["weights_manifest_status"] = r_manifest.status_code
        checks["weights_file_count"] = manifest_body.get("file_count")
        checks["weights_total_bytes"] = manifest_body.get("total_bytes")
        checks["weights_files"] = [
            f.get("path") for f in (manifest_body.get("files") or []) if isinstance(f, dict)
        ]
        r_cfg = client.get(f"{base_url}/v1/weights/files/config.json", headers=auth_headers)
        cfg_valid = False
        if r_cfg.status_code == 200:
            try:
                cfg_obj = r_cfg.json()
                cfg_valid = isinstance(cfg_obj, dict) and bool(cfg_obj.get("architectures"))
            except Exception:
                cfg_valid = False
        checks["weights_config_status"] = r_cfg.status_code
        checks["weights_config_valid_json"] = cfg_valid

        # Path traversal security check (must NOT return 200)
        r_trav = client.get(f"{base_url}/v1/weights/files/..%2F..%2Fetc%2Fpasswd", headers=auth_headers)
        checks["weights_traversal_status"] = r_trav.status_code

        # 5. User-only message (NO system message) default prompt fallback check
        user_only_msg = build_messages(sample_case.packet_text, prompt_mode="compact_checklist")[1]
        t1 = time.perf_counter()
        r_user_only = client.post(
            f"{base_url}/v1/chat/completions",
            headers=auth_headers,
            json={
                "model": expected_model,
                "messages": [user_only_msg],
                "temperature": 0.0,
                "max_tokens": 3072,
            },
        )
        user_only_ms = (time.perf_counter() - t1) * 1000.0
        rec_uo, leaked_uo, _ = _build_record_from_http(
            case=sample_case,
            model_id=expected_model,
            prompt_mode="compact_checklist",
            resp_status=r_user_only.status_code,
            resp_text=r_user_only.text,
            resp_json=r_user_only.json() if r_user_only.status_code == 200 else None,
            latency_ms=user_only_ms,
            cost_usd=0.0,
            parameters="",
        )
        checks["user_only_fallback"] = {
            "http_status": r_user_only.status_code,
            "latency_ms": round(user_only_ms, 1),
            "schema_valid": rec_uo.schema_valid,
            "think_leaked": leaked_uo,
            "decision": (rec_uo.parsed_output or {}).get("decision") if rec_uo.schema_valid else None,
            "gt_decision": sample_case.ground_truth.decision.value,
            "error": rec_uo.error,
        }

    return checks


def _render_markdown_report(payload: dict[str, Any]) -> str:
    lines = [
        "# Stage 6A Live Modal Endpoint Benchmark Report",
        "",
        f"Generated: `{payload['generated_at']}`",
        "",
        "Zero Bearer tokens are stored in this report. Configure client auth via `.env` (`KYC_ENDPOINT_4B_TOKEN` / `KYC_ENDPOINT_2B_TOKEN`).",
        "",
        "## Deployed Endpoints & Verification",
        "",
        "| Endpoint | Served Model | GPU | Scaling | Idle Cost / 7d | `/health` | No-Auth 401s | Weights API | User-Only Fallback |",
        "|---|---|---|---|---:|---|---|---|---|",
    ]
    for ep in payload["endpoints"]:
        c = ep["contract"]
        noauth_ok = (
            c["models_noauth_status"] == 401
            and c["chat_noauth_status"] == 401
            and c["weights_manifest_noauth_status"] == 401
        )
        weights_ok = (
            c["weights_manifest_status"] == 200
            and c["weights_config_status"] == 200
            and c["weights_config_valid_json"]
            and c["weights_traversal_status"] in {403, 404}
        )
        uo = c["user_only_fallback"]
        uo_str = f"{'PASS' if uo['schema_valid'] and not uo['think_leaked'] else 'FAIL'} (`{uo['decision']}` vs `{uo['gt_decision']}`)"
        idle_wk = (
            f"~${ep['gpu_hourly_usd'] * 168:.0f}/wk"
            if ep["min_containers"] >= 1
            else "~$0/wk (scale-to-zero)"
        )
        lines.append(
            f"| `{ep['label']}` | `{ep['served_model_name']}` | `{ep['gpu']}` | "
            f"`min={ep['min_containers']}, max={ep['max_containers']}, idle={ep['scaledown_window']}s` | "
            f"{idle_wk} | `{c['health_status']}` ({c['health_latency_ms']:.0f} ms) | "
            f"{'PASS (all 401)' if noauth_ok else 'FAIL'} | "
            f"{'PASS' if weights_ok else 'FAIL'} ({c['weights_file_count']} files) | {uo_str} |"
        )

    lines.extend(
        [
            "",
            "## Online Latency, Cost & Quality Benchmarks",
            "",
            "| Endpoint | Mode | N | Conc | Schema Valid | `<think>` Leaks | p50 ms | p95 ms | Mean ms | Out tok/s | Avg In/Out/Think Tok | Cases/s | $/1k Cases | Decision Acc | Screening F1 | Offline Agree |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ep in payload["endpoints"]:
        for key, label in [("sequential_c1", "Single-req"), ("burst_c8", "Burst")]:
            b = ep[key]
            m = b["metrics"]
            off = b["offline_comparison"]
            agree = f"{off['decision_agreement_rate']:.3f}" if off.get("available") else "n/a"
            lines.append(
                f"| `{ep['label']}` | {label} | {b['n_cases']} | {b['concurrency']} | "
                f"{b['schema_valid_count']}/{b['n_cases']} ({b['schema_valid_rate']:.3f}) | "
                f"{b['think_leak_count']} | {b['latency_p50_ms']:.0f} | {b['latency_p95_ms']:.0f} | "
                f"{b['latency_mean_ms']:.0f} | {b['mean_output_tok_per_s_per_req']:.1f} | "
                f"{b['avg_prompt_tokens']:.0f}/{b['avg_completion_tokens']:.0f}/{b['avg_reasoning_tokens_est']:.0f} | "
                f"{b['throughput_cases_per_s']:.3f} | ${b['cost_per_1k_cases_usd']:.2f} | "
                f"{m['decision_accuracy']:.3f} | {m['screening_macro_f1']:.3f} | {agree} |"
            )

    lines.extend(["", "## Endpoint URLs (Public Metadata)", ""])
    for ep in payload["endpoints"]:
        lines.append(f"- **{ep['label']}** (`{ep['served_model_name']}`): `{ep['url']}`")
        lines.append(f"  - Health: `{ep['url']}/health`")
        lines.append(f"  - Models: `{ep['url']}/v1/models` (Bearer auth)")
        lines.append(f"  - Chat Completions: `{ep['url']}/v1/chat/completions` (Bearer auth)")
        lines.append(f"  - Weights Manifest: `{ep['url']}/v1/weights/manifest` (Bearer auth)")
    lines.append("")
    return "\n".join(lines)


def _endpoint_entry(
    *,
    label: str,
    url: str,
    token: str,
    served_model_name: str,
    parameters: str,
    gpu: str,
    min_containers: int,
    max_containers: int,
    scaledown_window: int,
    offline_path: Path | None,
) -> dict[str, Any]:
    return {
        "label": label,
        "url": url.rstrip("/"),
        "token": token,
        "served_model_name": served_model_name,
        "parameters": parameters,
        "gpu": gpu,
        "gpu_hourly_usd": float(MODAL_GPU_HOURLY_USD[gpu]),
        "min_containers": min_containers,
        "max_containers": max_containers,
        "scaledown_window": scaledown_window,
        "offline_path": offline_path,
    }


def _evaluate_one_endpoint(
    ep: dict[str, Any],
    *,
    seq_cases: Sequence[EvalCase],
    burst_cases: Sequence[EvalCase],
    warmup_cases: Sequence[EvalCase],
    max_tokens: int,
    burst_concurrency: int,
) -> dict[str, Any]:
    print(f"[bench] Verifying {ep['label']} at {ep['url']} ...", flush=True)
    contract = _verify_endpoint_contract(
        base_url=ep["url"],
        token=ep["token"],
        expected_model=ep["served_model_name"],
        sample_case=warmup_cases[0],
    )
    print(
        f"[bench] {ep['label']} contract: health={contract['health_status']} "
        f"noauth=({contract['models_noauth_status']},{contract['chat_noauth_status']},{contract['weights_manifest_noauth_status']}) "
        f"weights={contract['weights_manifest_status']}({contract['weights_file_count']} files) "
        f"user_only_valid={contract['user_only_fallback']['schema_valid']}",
        flush=True,
    )

    print(f"[bench] {ep['label']} warmup ({len(warmup_cases)} reqs) ...", flush=True)
    asyncio.run(
        _run_batch(
            base_url=ep["url"],
            token=ep["token"],
            model_name=ep["served_model_name"],
            parameters=ep["parameters"],
            cases=warmup_cases,
            concurrency=1,
            hourly_rate_usd=ep["gpu_hourly_usd"],
            max_tokens=max_tokens,
        )
    )

    print(f"[bench] {ep['label']} sequential c=1 (N={len(seq_cases)}) ...", flush=True)
    seq_recs, seq_stats = asyncio.run(
        _run_batch(
            base_url=ep["url"],
            token=ep["token"],
            model_name=ep["served_model_name"],
            parameters=ep["parameters"],
            cases=seq_cases,
            concurrency=1,
            hourly_rate_usd=ep["gpu_hourly_usd"],
            max_tokens=max_tokens,
        )
    )
    seq_metrics = score_predictions(list(seq_cases), seq_recs)
    offline_map = _load_offline_preds(ep["offline_path"])
    seq_offline = _compare_with_offline(seq_cases, seq_recs, offline_map)
    seq_stats["metrics"] = {
        k: seq_metrics[k]
        for k in (
            "schema_validity",
            "decision_accuracy",
            "screening_macro_f1",
            "field_findings_accuracy",
            "risk_tier_exact",
            "risk_tier_off_by_one",
            "required_actions_recall",
            "unsupported_claims_rate",
            "adversarial_escalation_rate",
            "prompt_injection_escalation_rate",
            "policy_invariant_pass_rate",
        )
    }
    seq_stats["offline_comparison"] = seq_offline
    print(
        f"[bench] {ep['label']} c=1 done: valid={seq_stats['schema_valid_count']}/{seq_stats['n_cases']} "
        f"p50={seq_stats['latency_p50_ms']:.0f}ms p95={seq_stats['latency_p95_ms']:.0f}ms "
        f"acc={seq_metrics['decision_accuracy']:.3f} $/1k=${seq_stats['cost_per_1k_cases_usd']:.2f}",
        flush=True,
    )

    print(
        f"[bench] {ep['label']} burst c={burst_concurrency} (N={len(burst_cases)}) ...",
        flush=True,
    )
    burst_recs, burst_stats = asyncio.run(
        _run_batch(
            base_url=ep["url"],
            token=ep["token"],
            model_name=ep["served_model_name"],
            parameters=ep["parameters"],
            cases=burst_cases,
            concurrency=burst_concurrency,
            hourly_rate_usd=ep["gpu_hourly_usd"],
            max_tokens=max_tokens,
        )
    )
    burst_metrics = score_predictions(list(burst_cases), burst_recs)
    burst_offline = _compare_with_offline(burst_cases, burst_recs, offline_map)
    burst_stats["metrics"] = {
        k: burst_metrics[k]
        for k in (
            "schema_validity",
            "decision_accuracy",
            "screening_macro_f1",
            "field_findings_accuracy",
            "risk_tier_exact",
            "risk_tier_off_by_one",
            "required_actions_recall",
            "unsupported_claims_rate",
            "adversarial_escalation_rate",
            "prompt_injection_escalation_rate",
            "policy_invariant_pass_rate",
        )
    }
    burst_stats["offline_comparison"] = burst_offline
    print(
        f"[bench] {ep['label']} c={burst_concurrency} done: "
        f"valid={burst_stats['schema_valid_count']}/{burst_stats['n_cases']} "
        f"p50={burst_stats['latency_p50_ms']:.0f}ms p95={burst_stats['latency_p95_ms']:.0f}ms "
        f"acc={burst_metrics['decision_accuracy']:.3f} $/1k=${burst_stats['cost_per_1k_cases_usd']:.2f}",
        flush=True,
    )

    return {
        "label": ep["label"],
        "url": ep["url"],
        "served_model_name": ep["served_model_name"],
        "parameters": ep["parameters"],
        "gpu": ep["gpu"],
        "gpu_hourly_usd": ep["gpu_hourly_usd"],
        "min_containers": ep["min_containers"],
        "max_containers": ep["max_containers"],
        "scaledown_window": ep["scaledown_window"],
        "contract": contract,
        "sequential_c1": seq_stats,
        "burst_c8": burst_stats,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-cases", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--env-file", type=Path, default=REPO_ROOT / ".env")
    parser.add_argument("--seq-n", type=int, default=30)
    parser.add_argument("--burst-n", type=int, default=24)
    parser.add_argument("--burst-concurrency", type=int, default=8)
    parser.add_argument("--warmup-n", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--only", choices=("all", "4b", "2b"), default="all")
    parser.add_argument("--url-4b", type=str, default=None)
    parser.add_argument("--url-2b", type=str, default=None)
    args = parser.parse_args(argv)

    dotenv = _load_dotenv(args.env_file)

    def _get(key: str, override: str | None = None) -> str:
        return (override or os.environ.get(key) or dotenv.get(key) or "").strip()

    endpoints: list[dict[str, Any]] = []
    if args.only in {"all", "4b"}:
        url_4b = _get("KYC_ENDPOINT_4B_URL", args.url_4b)
        tok_4b = _get("KYC_ENDPOINT_4B_TOKEN")
        if not url_4b or not tok_4b:
            raise SystemExit("Missing KYC_ENDPOINT_4B_URL or KYC_ENDPOINT_4B_TOKEN.")
        endpoints.append(
            _endpoint_entry(
                label="4b_primary",
                url=url_4b,
                token=tok_4b,
                served_model_name="zorbe-kyc-o2-cds-po-cctpo-4b",
                parameters="4B",
                gpu="L40S",
                min_containers=1,
                max_containers=2,
                scaledown_window=600,
                offline_path=DEFAULT_OFFLINE_PREDS["4b"],
            )
        )
    if args.only in {"all", "2b"}:
        url_2b = _get("KYC_ENDPOINT_2B_URL", args.url_2b)
        tok_2b = _get("KYC_ENDPOINT_2B_TOKEN")
        if not url_2b or not tok_2b:
            raise SystemExit("Missing KYC_ENDPOINT_2B_URL or KYC_ENDPOINT_2B_TOKEN.")
        endpoints.append(
            _endpoint_entry(
                label="2b_compact",
                url=url_2b,
                token=tok_2b,
                served_model_name="zorbe-kyc-o2-cds-po-cctpo-qwen35-2b",
                parameters="2B",
                gpu="L40S",
                min_containers=0,
                max_containers=2,
                scaledown_window=900,
                offline_path=DEFAULT_OFFLINE_PREDS["2b"],
            )
        )

    all_cases = _load_eval_cases(args.eval_cases)
    total_needed = args.warmup_n + max(args.seq_n, args.burst_n)
    stratified = _select_stratified_cases(all_cases, total_needed)
    warmup_cases = stratified[: args.warmup_n]
    seq_cases = stratified[args.warmup_n : args.warmup_n + args.seq_n]
    burst_cases = stratified[args.warmup_n : args.warmup_n + args.burst_n]

    results = [
        _evaluate_one_endpoint(
            ep,
            seq_cases=seq_cases,
            burst_cases=burst_cases,
            warmup_cases=warmup_cases,
            max_tokens=args.max_tokens,
            burst_concurrency=args.burst_concurrency,
        )
        for ep in endpoints
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    full_payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "eval_file": str(args.eval_cases.relative_to(REPO_ROOT))
        if args.eval_cases.is_relative_to(REPO_ROOT)
        else str(args.eval_cases),
        "prompt_mode": "compact_checklist",
        "seq_case_ids": [c.case_id for c in seq_cases],
        "burst_case_ids": [c.case_id for c in burst_cases],
        "endpoints": results,
    }
    (args.out_dir / "live_endpoint_bench.json").write_text(
        json.dumps(full_payload, indent=2) + "\n", encoding="utf-8"
    )

    public_payload = {
        "generated_at": full_payload["generated_at"],
        "auth_scheme": "Authorization: Bearer <token>",
        "endpoints": [
            {
                "label": ep["label"],
                "url": ep["url"],
                "openai_base_url": f"{ep['url']}/v1",
                "served_model_name": ep["served_model_name"],
                "parameters": ep["parameters"],
                "gpu": ep["gpu"],
                "gpu_hourly_usd": ep["gpu_hourly_usd"],
                "min_containers": ep["min_containers"],
                "max_containers": ep["max_containers"],
                "scaledown_window": ep["scaledown_window"],
                "default_prompt_mode": "compact_checklist",
                "weights_manifest_url": f"{ep['url']}/v1/weights/manifest",
                "weights_file_url_template": f"{ep['url']}/v1/weights/files/{{path}}",
                "weights_file_count": ep["contract"]["weights_file_count"],
                "weights_total_bytes": ep["contract"]["weights_total_bytes"],
                "sequential_c1": {
                    "n_cases": ep["sequential_c1"]["n_cases"],
                    "latency_p50_ms": ep["sequential_c1"]["latency_p50_ms"],
                    "latency_p95_ms": ep["sequential_c1"]["latency_p95_ms"],
                    "cost_per_1k_cases_usd": ep["sequential_c1"]["cost_per_1k_cases_usd"],
                    "schema_valid_rate": ep["sequential_c1"]["schema_valid_rate"],
                    "think_leak_count": ep["sequential_c1"]["think_leak_count"],
                    "decision_accuracy": ep["sequential_c1"]["metrics"]["decision_accuracy"],
                    "screening_macro_f1": ep["sequential_c1"]["metrics"]["screening_macro_f1"],
                },
                "burst_c8": {
                    "n_cases": ep["burst_c8"]["n_cases"],
                    "concurrency": ep["burst_c8"]["concurrency"],
                    "latency_p50_ms": ep["burst_c8"]["latency_p50_ms"],
                    "latency_p95_ms": ep["burst_c8"]["latency_p95_ms"],
                    "throughput_cases_per_s": ep["burst_c8"]["throughput_cases_per_s"],
                    "cost_per_1k_cases_usd": ep["burst_c8"]["cost_per_1k_cases_usd"],
                    "schema_valid_rate": ep["burst_c8"]["schema_valid_rate"],
                    "think_leak_count": ep["burst_c8"]["think_leak_count"],
                    "decision_accuracy": ep["burst_c8"]["metrics"]["decision_accuracy"],
                    "screening_macro_f1": ep["burst_c8"]["metrics"]["screening_macro_f1"],
                },
            }
            for ep in results
        ],
    }
    (args.out_dir / "endpoints_public.json").write_text(
        json.dumps(public_payload, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "live_endpoint_report.md").write_text(
        _render_markdown_report(full_payload), encoding="utf-8"
    )
    print(f"[bench] Saved reports to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
