# Stage 6A Live Modal Endpoint Benchmark Report

Generated: `2026-12-27T21:28:18.832112+00:00`

Zero Bearer tokens are stored in this report. Configure client auth via `.env` (`KYC_ENDPOINT_4B_TOKEN` / `KYC_ENDPOINT_2B_TOKEN`).

## Deployed Endpoints & Verification

| Endpoint | Served Model | GPU | Scaling | Idle Cost / 7d | `/health` | No-Auth 401s | Weights API | User-Only Fallback |
|---|---|---|---|---:|---|---|---|---|
| `4b_primary` | `zorbe-kyc-o2-cds-po-cctpo-4b` | `L40S` | `min=1, max=2, idle=600s` | ~$328/wk | `200` (127 ms) | PASS (all 401) | PASS (6 files) | PASS (`approve` vs `approve`) |
| `2b_compact` | `zorbe-kyc-o2-cds-po-cctpo-qwen35-2b` | `L40S` | `min=0, max=2, idle=900s` | ~$0/wk (scale-to-zero) | `200` (312 ms) | PASS (all 401) | PASS (7 files) | PASS (`approve` vs `approve`) |

## Online Latency, Cost & Quality Benchmarks

| Endpoint | Mode | N | Conc | Schema Valid | `<think>` Leaks | p50 ms | p95 ms | Mean ms | Out tok/s | Avg In/Out/Think Tok | Cases/s | $/1k Cases | Decision Acc | Screening F1 | Offline Agree |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `4b_primary` | Single-req | 30 | 1 | 30/30 (1.000) | 0 | 14589 | 16869 | 14845 | 69.8 | 2264/1037/300 | 0.067 | $8.04 | 0.967 | 1.000 | 1.000 |
| `4b_primary` | Burst | 24 | 8 | 24/24 (1.000) | 0 | 18836 | 21036 | 18328 | 57.0 | 2262/1044/301 | 0.403 | $1.34 | 0.958 | 1.000 | 1.000 |
| `2b_compact` | Single-req | 30 | 1 | 30/30 (1.000) | 0 | 8463 | 9986 | 8597 | 118.8 | 2275/1022/306 | 0.116 | $4.66 | 0.967 | 1.000 | 1.000 |
| `2b_compact` | Burst | 24 | 8 | 24/24 (1.000) | 0 | 11356 | 13162 | 11150 | 92.2 | 2275/1028/308 | 0.653 | $0.83 | 0.958 | 1.000 | 1.000 |

## Endpoint URLs (Public Metadata)

- **4b_primary** (`zorbe-kyc-o2-cds-po-cctpo-4b`): `https://avahuja3--kyc-adjudicator-4b-kycvllmserver-api.us-east.modal.run`
  - Health: `https://avahuja3--kyc-adjudicator-4b-kycvllmserver-api.us-east.modal.run/health`
  - Models: `https://avahuja3--kyc-adjudicator-4b-kycvllmserver-api.us-east.modal.run/v1/models` (Bearer auth)
  - Chat Completions: `https://avahuja3--kyc-adjudicator-4b-kycvllmserver-api.us-east.modal.run/v1/chat/completions` (Bearer auth)
  - Weights Manifest: `https://avahuja3--kyc-adjudicator-4b-kycvllmserver-api.us-east.modal.run/v1/weights/manifest` (Bearer auth)
- **2b_compact** (`zorbe-kyc-o2-cds-po-cctpo-qwen35-2b`): `https://avahuja3--kyc-adjudicator-2b-kycvllmserver-api.us-east.modal.run`
  - Health: `https://avahuja3--kyc-adjudicator-2b-kycvllmserver-api.us-east.modal.run/health`
  - Models: `https://avahuja3--kyc-adjudicator-2b-kycvllmserver-api.us-east.modal.run/v1/models` (Bearer auth)
  - Chat Completions: `https://avahuja3--kyc-adjudicator-2b-kycvllmserver-api.us-east.modal.run/v1/chat/completions` (Bearer auth)
  - Weights Manifest: `https://avahuja3--kyc-adjudicator-2b-kycvllmserver-api.us-east.modal.run/v1/weights/manifest` (Bearer auth)
