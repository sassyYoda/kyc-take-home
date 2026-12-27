# Zorbe KYC Case Adjudication — Open-Weight Specialist Pipeline

End-to-end distillation and RLVR post-training pipeline for **100% synthetic, zero-PII KYC onboarding adjudication**. Both shipped **Apache-2.0** specialists achieve **`740/740` (`100.0%`) Draft 2020-12 schema validity (`0` errors)** across all three frozen evaluation suites (`ID N=250`, `OOD N=250`, `Hard N=240`) with **`0/90` contamination leaks** (`global_max_5gram_jaccard = 0.1002 < 0.35`).

- **Published JSON Schema (Draft 2020-12):** [`schema/kyc_decision.schema.json`](schema/kyc_decision.schema.json) (`KYCDecision`, `extra="forbid"`)
- **Full Benchmark Tables:** [`benchmark_table.md`](results/final/reports/benchmark_table.md) (ID) · [`ood_benchmark_table.md`](results/final/reports/ood_benchmark_table.md) (OOD) · [`hard_benchmark_table.md`](results/final/reports/hard_benchmark_table.md) (Hard)
- **Semantic NarrativeJudge Audit:** [`narrative_judge_report.md`](results/final/narrative_judge/narrative_judge_report.md)
- **Live Endpoint Report:** [`live_endpoint_report.md`](results/stage6_serving/live_endpoint_report.md)

---

## Headline 3-Suite Comparison (`invalid = 0` scoring)

| Model (Tier / Base) | Schema Valid (740) | ID Acc (N=250) | OOD Acc (N=250) | Hard Acc (N=240) | ScrF1 (ID / OOD / Hard) | AdvEsc (ID / Hard) | Cost / 1k Cases |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`zorbe-kyc-o2-cds-po-cctpo-4b`** *(Shipped · `Qwen3-4B`)* | **740/740 (1.000)** | **0.968** | **0.984** | **0.929** | **0.990 / 1.000 / 0.940** | 0.940 / 0.767 | **$8.04** (c=1) · **$1.34** (c=8) |
| **`zorbe-kyc-o2-cds-po-cctpo-qwen35-2b`** *(Shipped · `Qwen3.5-2B`)* | **740/740 (1.000)** | **0.960** | 0.924 | 0.783 | 0.970 / **1.000** / 0.847 | **0.960** / 0.721 | **$4.66** (c=1) · **$0.83** (c=8) |
| `o2-cds-po-cctpo-1.7b` *(`Qwen3-1.7B`)* | **740/740 (1.000)** | 0.936 | 0.940 | 0.729 | 0.985 / 0.972 / 0.832 | 0.940 / 0.767 | $0.92 *(offline proxy)* |
| `w2-qwen35-4b-sft-o2-a50` *(`Qwen3.5-4B`)* | **740/740 (1.000)** | **0.996** | 0.972 | 0.900 | 0.960 / **1.000** / 0.942 | **1.000** / 0.791 | $1.38 *(offline proxy)* |
| `w2-o2p2-4b` *(`Qwen3-4B`)* | **740/740 (1.000)** | 0.976 | **0.988** | 0.921 | 0.990 / **1.000** / 0.940 | 0.940 / 0.767 | $1.03 *(offline proxy)* |
| `w2-soup-8b-a50` *(`Qwen3-8B`)* | **740/740 (1.000)** | 0.988 | 0.972 | 0.900 | **1.000 / 1.000 / 0.977** | **1.000** / 0.791 | $1.12 *(offline proxy)* |
| `gemini-4-neon` *(Closed #1 ID)* | 243/250 (0.972†) | 0.936† | — | — | 0.962 / — / — | 0.920 / — | $110.69 *(API)* |
| `claude-opus-5-6` *(Closed #1 Hard)* | 250/250 ID · 240/240 H | 0.932 | — | 0.833 | 0.910 / — / 0.816 | 0.940 / 0.884 | $105.62 ID · $119.41 H |
| `gpt-6.3-astra` *(Closed #1 OOD)* | 248/250 · 249/250 · 240/240 | 0.912 | 0.900 | 0.808 | 0.906 / 0.878 / 0.810 | 0.940 / 0.907 | $85.10 ID · $90.83 OOD · $98.60 H |

*†`gemini-4-neon`: `234/250 = 0.936` under the invalid=0 rule (`243/250 = 0.972` valid).*

## Semantic `NarrativeJudge` Audit (`claude-opus-5-6`, Message Batches API)

Batch ID `msgbatch_01WUdHGBkHoG5P3ps8j9UB5a` (`1,418` calls, `0` retries, `0` fallbacks, `$23.55` batch / `~$23.81` incl. pilot):

| Split / Model | Valid | LLM Sem. Unsupp ↓ | Det Lex. Unsupp ↓ | Raw Agree | Sent Cohen's κ | Case Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|
| **ID:** `o2-cds-po-cctpo-4b` *(Shipped)* | 250/250 | 4.57% (78/1,708) | 0.70% (12/1,708) | 94.96% | 0.033 | 0.090 |
| **ID:** `o2-cds-po-cctpo-qwen35-2b` *(Shipped)* | 250/250 | 4.86% (82/1,687) | 0.36% (6/1,687) | 95.26% | 0.085 | 0.172 |
| **ID:** `w2-qwen35-4b-sft-o2-a50` | 250/250 | **1.96%** (33/1,684) | 0.36% (6/1,684) | 97.80% | 0.045 | 0.046 |
| **ID:** `gpt-6.3-astra` | 248/250 | **0.53%** (9/1,708) | 1.11% (19/1,708) | 98.36% | -0.007 | -0.041 |
| **ID:** `gemini-4-neon` | 243/250 | 6.69% (101/1,510) | 7.22% (109/1,510) | 86.49% | -0.044 | 0.070 |
| **Hard-60:** `o2-cds-po-cctpo-4b` | 60/60 | 6.41% (25/390) | 0.26% (1/390) | 93.33% | -0.005 | -0.084 |
| **Hard-60:** `o2-cds-po-cctpo-qwen35-2b` | 60/60 | 14.74% (56/380) | 1.32% (5/380) | 84.47% | 0.009 | 0.151 |
| **Hard-60:** `gpt-6.3-astra` | 60/60 | **0.73%** (3/410) | 0.24% (1/410) | 99.02% | -0.004 | 0.689 |

Pooled across `9,477` sentences: `both_supported=8,942`, `det_only=148`, `llm_only=376`, `both_flagged=11` (**Cohen's `κ = 0.017`**) — regex/lexical checks catch invented tokens, whereas semantic LLM judging catches contradictions constructed from packet-valid tokens.

---

## Live OpenAI-Compatible Endpoints (Modal `L40S`)

> **Auth note:** Bearer tokens are **never** committed to this repo and are provided separately in the submission. Export `KYC_ENDPOINT_4B_TOKEN` and `KYC_ENDPOINT_2B_TOKEN` in your shell before running examples.

| Endpoint | Served Model Name | Base URL | GPU / Scaling | `c=1` p50 / p95 (`$/1k`) | `c=8` p50 / p95 (`$/1k`, `cases/s`) | Offline Agree / `<think>` Leaks |
|---|---|---|---|---:|---:|---:|
| **`4B Primary`** | `zorbe-kyc-o2-cds-po-cctpo-4b` | `https://avahuja3--kyc-adjudicator-4b-kycvllmserver-api.us-east.modal.run` | `L40S` · `min=1, max=2, idle=600s` (~$327.60/wk) | **14.6s / 16.9s** ($8.04) | **18.8s / 21.0s** (**$1.34**, 0.403/s) | **100.0%** / **0** |
| **`2B Compact`** | `zorbe-kyc-o2-cds-po-cctpo-qwen35-2b` | `https://avahuja3--kyc-adjudicator-2b-kycvllmserver-api.us-east.modal.run` | `L40S` · `min=0, max=2, idle=900s` (~$0/wk idle) | **8.5s / 10.0s** ($4.66) | **11.4s / 13.2s** (**$0.83**, 0.653/s) | **100.0%** / **0** |

### Quickstart (`curl`)

```bash
# 4B Primary
curl -sS https://avahuja3--kyc-adjudicator-4b-kycvllmserver-api.us-east.modal.run/v1/chat/completions \
  -H "Authorization: Bearer $KYC_ENDPOINT_4B_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model":"zorbe-kyc-o2-cds-po-cctpo-4b","messages":[{"role":"user","content":"<synthetic KYC case packet>"}],"temperature":0.0,"max_tokens":3072}'

# 2B Compact
curl -sS https://avahuja3--kyc-adjudicator-2b-kycvllmserver-api.us-east.modal.run/v1/chat/completions \
  -H "Authorization: Bearer $KYC_ENDPOINT_2B_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"model":"zorbe-kyc-o2-cds-po-cctpo-qwen35-2b","messages":[{"role":"user","content":"<synthetic KYC case packet>"}],"temperature":0.0,"max_tokens":3072}'
```

### Quickstart (Python `openai` SDK)

```python
import os
from openai import OpenAI

# 4B Primary (swap URL, token env var, and model name for 2B Compact)
client_4b = OpenAI(
    base_url="https://avahuja3--kyc-adjudicator-4b-kycvllmserver-api.us-east.modal.run/v1",
    api_key=os.environ["KYC_ENDPOINT_4B_TOKEN"],
)
resp_4b = client_4b.chat.completions.create(
    model="zorbe-kyc-o2-cds-po-cctpo-4b",
    messages=[{"role": "user", "content": "<synthetic KYC case packet>"}],
    temperature=0.0,
    max_tokens=3072,
)
print(resp_4b.choices[0].message.content)  # Pure Draft 2020-12 KYCDecision JSON

# 2B Compact
client_2b = OpenAI(
    base_url="https://avahuja3--kyc-adjudicator-2b-kycvllmserver-api.us-east.modal.run/v1",
    api_key=os.environ["KYC_ENDPOINT_2B_TOKEN"],
)
resp_2b = client_2b.chat.completions.create(
    model="zorbe-kyc-o2-cds-po-cctpo-qwen35-2b",
    messages=[{"role": "user", "content": "<synthetic KYC case packet>"}],
    temperature=0.0,
    max_tokens=3072,
)
print(resp_2b.choices[0].message.content)
```

*When `system` is omitted, `modal_vllm.py` automatically injects the canonical `compact_checklist` adjudication rubric. Custom `system` messages are preserved verbatim.*

### Model Weights (Hugging Face Hub & Authenticated Direct Download)

- **4B Primary (`zorbe-kyc-o2-cds-po-cctpo-4b`):** [`https://huggingface.co/sassyYoda/zorbe-kyc-o2-cds-po-cctpo-4b`](https://huggingface.co/sassyYoda/zorbe-kyc-o2-cds-po-cctpo-4b) (Apache-2.0, `model.safetensors`, tokenizer, config, model card)
- **2B Compact (`zorbe-kyc-o2-cds-po-cctpo-qwen35-2b`):** [`https://huggingface.co/sassyYoda/zorbe-kyc-o2-cds-po-cctpo-qwen35-2b`](https://huggingface.co/sassyYoda/zorbe-kyc-o2-cds-po-cctpo-qwen35-2b) (Apache-2.0, `model.safetensors`, tokenizer, processor config, model card)

```bash
# Inspect downloadable safetensors manifests (Bearer auth required)
curl -sS -H "Authorization: Bearer $KYC_ENDPOINT_4B_TOKEN" \
  https://avahuja3--kyc-adjudicator-4b-kycvllmserver-api.us-east.modal.run/v1/weights/manifest
curl -sS -H "Authorization: Bearer $KYC_ENDPOINT_2B_TOKEN" \
  https://avahuja3--kyc-adjudicator-2b-kycvllmserver-api.us-east.modal.run/v1/weights/manifest

# Download individual files from /v1/weights/files/{path} (e.g., model.safetensors)
curl -L -H "Authorization: Bearer $KYC_ENDPOINT_4B_TOKEN" \
  -o config.json \
  https://avahuja3--kyc-adjudicator-4b-kycvllmserver-api.us-east.modal.run/v1/weights/files/config.json

# Or upload both merged checkpoints directly from Modal Volume to Hugging Face Hub
python3 scripts/push_to_hf.py --namespace <your-hf-username>
```

---

## Reproducibility & Verification

```bash
# 1. Regenerate frozen 250-case held-out eval set (SHA-256 080fe02853c24758d386c482c7115dc4252c1d1e007a61fc16bcb7cb1a018daa)
python3 -m kyc.eval.generate_eval --out data/eval/eval_cases.jsonl

# 2. Reproduce ID benchmark report tables (JSON + Markdown) from saved predictions
python3 -m kyc.eval.reproduce \
  --eval-file data/eval/eval_cases.jsonl \
  --predictions-dir results/final/reports/id_predictions \
  --out-dir results/final/reports \
  --baseline-stage baseline

# 3. Run full unit & integrity test suite
python3 -m pytest -q
```

### Frozen Eval Digests & Contamination Firewall

`results/final/reports/final_contamination_summary.json`: **`90/90` checks PASS** (`30` train/corpus files × `3` frozen splits), **`0` entity/document/name/hash leaks**, **`global_max_5gram_jaccard = 0.1002 < 0.35`**, **`0` PII violations**.

- `data/eval/eval_cases.jsonl` (ID, N=250): `080fe02853c24758d386c482c7115dc4252c1d1e007a61fc16bcb7cb1a018daa`
- `data/train_v2/ood_stress_dev.jsonl` (OOD, N=250): `429cbb5289c73fec6b25756152af5bd281d5f6f875f441e3fb3218474265dda6`
- `data/eval_hard/eval_hard_cases.jsonl` (Hard, N=240): `ec5223b6914e8fcf42f26be7de7fb46788ef139669fc3ed255b8249e580f5f3a`

## Synthetic Data & License

All datasets, fixtures, and model training traces are **100% synthetic and zero-PII** (fictional individuals, `UTO`-style synthetic issuing states, synthetic ICAO 9303 MRZ check digits). Open-weight checkpoints are based strictly on **Apache-2.0** bases (`Qwen/Qwen3-4B`, `Qwen/Qwen3.5-2B`).
