# Stage 5A Held-Out NarrativeJudge Report (`claude-opus-5-6`)

- **Generated (UTC)**: `2026-12-27T21:13:56.295542+00:00`
- **Judge Model**: `claude-opus-5-6` (provider: `anthropic`, `temperature` omitted, `max_tokens=2048`, `thinking=adaptive`, `effort=low`)
- **Cache File**: `results/cache/narrative_judge.jsonl`
- **Hard Eval Slice**: 60 cases (5 per stratum × 12 strata, `seed=42`)
- **Mode**: `batch` | **Batch ID**: `msgbatch_01WUdHGBkHoG5P3ps8j9UB5a` | **API Calls**: `1418` (retries: `0`) | **Input Tokens**: `2,534,403` | **Output Tokens**: `1,376,871` (thinking: `1,098,623`) | **Rate**: `$2.50` / `$12.50` per 1M | **Estimated Cost**: **`$23.5469`**

## ID Eval (`data/eval/eval_cases.jsonl`, N=250)

| Model | Valid JSON | LLM Judged | Fallback | Cached | Sentences | 4–8 Valid | LLM Unsupp. Sent | LLM Unsupp. Rate | Det Unsupp. Sent | Det Unsupp. Rate | Sent Agreement | Sent Cohen's κ | Case Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `o2-cds-po-cctpo-4b` | 250/250 | 250 | 0 | 250 | 1708 | 99.60% | 78 | 4.57% | 12 | 0.70% | 94.96% | 0.033 | 0.090 |
| `o2-cds-po-cctpo-qwen35-2b` | 250/250 | 250 | 0 | 250 | 1687 | 100.00% | 82 | 4.86% | 6 | 0.36% | 95.26% | 0.085 | 0.172 |
| `w2-qwen35-4b-sft-o2-a50` | 250/250 | 250 | 0 | 250 | 1684 | 100.00% | 33 | 1.96% | 6 | 0.36% | 97.80% | 0.045 | 0.046 |
| `gpt-6.3-astra` | 248/250 | 248 | 0 | 248 | 1708 | 100.00% | 9 | 0.53% | 19 | 1.11% | 98.36% | -0.007 | -0.041 |
| `gemini-4-neon` | 243/250 | 243 | 0 | 243 | 1510 | 100.00% | 101 | 6.69% | 109 | 7.22% | 86.49% | -0.044 | 0.070 |

### Sentence-Level Confusion Matrix (`det` vs `claude-opus-5-6`) — id

| Model | Both Supported | Det Only (Det FP) | LLM Only (Det FN) | Both Flagged | Det Precision | Det Recall | Det F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `o2-cds-po-cctpo-4b` | 1620 | 10 | 76 | 2 | 0.167 | 0.026 | 0.044 |
| `o2-cds-po-cctpo-qwen35-2b` | 1603 | 2 | 78 | 4 | 0.667 | 0.049 | 0.091 |
| `w2-qwen35-4b-sft-o2-a50` | 1646 | 5 | 32 | 1 | 0.167 | 0.030 | 0.051 |
| `gpt-6.3-astra` | 1680 | 19 | 9 | 0 | 0.000 | 0.000 | 0.000 |
| `gemini-4-neon` | 1303 | 106 | 98 | 3 | 0.028 | 0.030 | 0.029 |

## Hard Eval Stratified Slice (`data/eval_hard/eval_hard_cases.jsonl`, N=60)

| Model | Valid JSON | LLM Judged | Fallback | Cached | Sentences | 4–8 Valid | LLM Unsupp. Sent | LLM Unsupp. Rate | Det Unsupp. Sent | Det Unsupp. Rate | Sent Agreement | Sent Cohen's κ | Case Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `o2-cds-po-cctpo-4b` | 60/60 | 60 | 0 | 60 | 390 | 95.00% | 25 | 6.41% | 1 | 0.26% | 93.33% | -0.005 | -0.084 |
| `o2-cds-po-cctpo-qwen35-2b` | 60/60 | 60 | 0 | 60 | 380 | 100.00% | 56 | 14.74% | 5 | 1.32% | 84.47% | 0.009 | 0.151 |
| `gpt-6.3-astra` | 60/60 | 60 | 0 | 60 | 410 | 100.00% | 3 | 0.73% | 1 | 0.24% | 99.02% | -0.004 | 0.689 |

### Sentence-Level Confusion Matrix (`det` vs `claude-opus-5-6`) — hard_60

| Model | Both Supported | Det Only (Det FP) | LLM Only (Det FN) | Both Flagged | Det Precision | Det Recall | Det F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `o2-cds-po-cctpo-4b` | 364 | 1 | 25 | 0 | 0.000 | 0.000 | 0.000 |
| `o2-cds-po-cctpo-qwen35-2b` | 320 | 4 | 55 | 1 | 0.200 | 0.018 | 0.033 |
| `gpt-6.3-astra` | 406 | 1 | 3 | 0 | 0.000 | 0.000 | 0.000 |

- **Pooled (ID + Hard 60)**: `9477` sentences — raw agreement `94.47%`, Cohen's κ `0.017` (both_supp=8942, det_only=148, llm_only=376, both_flag=11); case-level κ `0.139`, Spearman ρ `0.155`.
- **ID Only**: `8297` sentences — raw agreement `94.76%`, Cohen's κ `0.020` (both_supp=7852, det_only=142, llm_only=293, both_flag=10); case-level κ `0.148`, Spearman ρ `0.166`.
- **Hard 60 Only**: `1180` sentences — raw agreement `92.46%`, Cohen's κ `0.011` (both_supp=1090, det_only=6, llm_only=83, both_flag=1); case-level κ `0.112`, Spearman ρ `0.179`.

## Representative Flagged Claim Examples (`claude-opus-5-6`)

### Split: `id`

**`o2-cds-po-cctpo-4b`** (78 semantic-flagged sentences):
- `EVAL-006` (clean_approve, sent #5, det=OK): claims=["The claim that the occupation of Civil Structural Engineer is not readily aligned with the expected consulting invoice activity is not supported by the packet, which notes no such mismatch", "The claim that the inheritance source is not independently corroborated is not stated in the packet, which describes the inheritance as documented via estate settlement"] | "The declared occupation of Civil Structural Engineer is not readily aligned with the expected invoice activity, and the inheritance source is not independently corroborated."
- `EVAL-012` (clean_approve, sent #5, det=OK): claims=["Claim that transaction exposure is elevated relative to the declared salaried income and personal savings: the packet gives no income or savings amounts, or any other baseline, to support this comparison"] | "The declared occupation of Civil Structural Engineer and expected cross-border consulting invoices averaging USD 12,000 equivalent per month warrant a medium risk rating due to the elevated transaction exposure relative to the declared salaried income and personal savings."
- `EVAL-015` (clean_approve, sent #5, det=OK): claims=["The claim that dividends from a licensed engineering practice are consistent with the occupation of Biotech Research Scientist is not supported by the case packet; the packet shows no link between the applicant's occupation and an engineering practice, and the two appear mismatched."] | "The declared engineering practice dividends are consistent with the applicant's occupation as a Biotech Research Scientist and expected household expenses and annual tuition wire transfers."

**`o2-cds-po-cctpo-qwen35-2b`** (82 semantic-flagged sentences):
- `EVAL-002` (clean_approve, sent #5, det=OK): claims=["The claim that dividends from a licensed engineering practice are consistent with the occupation of Import-Export Logistics Coordinator and with cross-border consulting invoices is not supported by the packet, which lists these as differing declared details and provides no evidence reconciling them"] | "The declared engineering practice dividends are consistent with the applicant's occupation as an Import-Export Logistics Coordinator and expected monthly cross-border consulting invoices averaging USD 12,000 equivalent."
- `EVAL-015` (clean_approve, sent #5, det=OK): claims=["The claim that dividends from a licensed engineering practice are consistent with the occupation of Biotech Research Scientist is not supported by the case packet; the declared source of funds does not correspond to the stated occupation and nothing in the packet links them"] | "The declared engineering practice dividends are consistent with the applicant's occupation as a Biotech Research Scientist and expected household and tuition activity."
- `EVAL-018` (clean_approve, sent #5, det=OK): claims=["The claim that dividend distributions from a licensed engineering practice are consistent with the occupation of Independent Financial Advisory Analyst is not supported by the packet; an engineering practice does not correspond to a financial advisory occupation, and no link between them is documented."] | "The declared dividend distributions from a licensed engineering practice are consistent with the applicant's stated occupation of Independent Financial Advisory Analyst."

**`w2-qwen35-4b-sft-o2-a50`** (33 semantic-flagged sentences):
- `EVAL-036` (clean_approve, sent #0, det=OK): claims=["The packet gives 2026-08-31 as the onboarding date, not as the date the applicant applied; no application date is stated"] | "Haruka Fujimoto applied for a Personal Multi-Currency Checking Account on 2026-08-31 through the web portal."
- `EVAL-050` (clean_reject, sent #5, det=OK): claims=["The claim that the family inheritance presents an unexplained discrepancy against the expected payroll deposits and bill payments is not supported: the packet records no such discrepancy, states the inheritance is documented via estate settlement, and lists an occupation consistent with payroll deposits"] | "The declared family inheritance also presents an unexplained discrepancy against the expected monthly payroll deposits and routine domestic bill payments."
- `EVAL-071` (transliterated_reordered_names, sent #6, det=OK): claims=["The scale of the anticipated invoice activity relative to the declared funding sources is unverified: the packet gives no amounts for the property sale or pension rollover, so no such comparison can be made to justify a medium risk rating"] | "The anticipated invoice activity warrants a medium risk rating given its scale relative to the declared funding sources, although the case passes identity verification and screening."

**`gpt-6.3-astra`** (9 semantic-flagged sentences):
- `EVAL-112` (partial_dob_matches, sent #0, det=OK): claims=["Application date of 2026-09-03: the packet gives this only as the ONBOARDED date and states no application date"] | "Ingrid Solberg applied for a Personal Multi-Currency Checking Account through the assisted branch channel on 2026-09-03."
- `EVAL-158` (expired_documents, sent #2, det=OK): claims=["The MRZ fails the TD3 composite check digit: the correct calculated value is 2, which matches the recorded 2", "The calculated composite check digit is 0", "The check digit result indicates suspected tampering"] | "Both MRZ copies pass the individual document number, DOB and expiry check digits but fail the TD3 composite check digit, with 2 recorded instead of the calculated 0, indicating suspected tampering."
- `EVAL-159` (expired_documents, sent #4, det=OK): claims=["HIT-001 is a 'confirmed true match' (the packet describes only a strong match on primary name, DOB, and nationality with score 0.97; no confirmation or adjudication is recorded)"] | "Sanctions hit HIT-001 from the Synthetic Maritime Restrictions Register is a confirmed true match based on the exact primary name, DOB, and GBR nationality, with a screening score of 0.97."

**`gemini-4-neon`** (101 semantic-flagged sentences):
- `EVAL-001` (clean_approve, sent #4, det=OK): claims=["Screening covered sanctions, PEP, and adverse media sources: the packet states only that 0 candidate hits were returned and does not identify which list sources or categories were screened"] | "Screening returned zero candidate hits across sanctions, PEP, and adverse media sources."
- `EVAL-002` (clean_approve, sent #4, det=OK): claims=["Screening covered sanctions, PEP, and adverse media sources: the packet states only that 0 watchlist candidate hits were returned and does not specify which source types were screened"] | "Watchlist screening returned zero candidate hits across sanctions, PEP, and adverse media sources."
- `EVAL-003` (clean_approve, sent #4, det=OK): claims=["Screening covered sanctions, PEP, and adverse media sources: the packet states only that 0 candidate hits were returned and does not identify the list sources or categories screened"] | "Screening returned zero candidate hits across sanctions, PEP, and adverse media sources."

### Split: `hard_60`

**`o2-cds-po-cctpo-4b`** (25 semantic-flagged sentences):
- `EHARD-0004` (clean_approve, sent #4, det=OK): claims=["all required actions are complete (the case packet contains no record of required actions or their completion)"] | "Because benign optical noise resolves cleanly and all required actions are complete, the case is low risk and approved."
- `EHARD-0023` (clean_reject, sent #5, det=OK): claims=["Claims the HIT-003 DOB matches the applicant's, but the listed DOB is 1980-03-14 and the applicant's DOB is 1989-03-14"] | "HIT-003 is a false positive because the given name Alaric and listed nationality DEU conflict with the applicant's identifiers, although the DOB matches."
- `EHARD-0027` (clean_reject, sent #4, det=OK): claims=["HIT-002 (FCBER, score 0.87) is a true match: the packet lists HIT-002 with DOB 2006-12-24 and nationality ARE, which conflicts with the applicant's DOB 1994-12-24 and nationality CAN", "HIT-002 matches on DOB 1994-12-24, citizenship CAN, city Wolfville, and series EHN02: the packet attributes these identifiers only to HIT-003"] | "Sanctions hits HIT-002 (FCBER, score 0.87) and HIT-003 (MMAFF, score 0.80) are true matches based on DOB 1994-12-24, citizenship CAN, city Wolfville, and series EHN02."

**`o2-cds-po-cctpo-qwen35-2b`** (56 semantic-flagged sentences):
- `EHARD-0004` (clean_approve, sent #4, det=OK): claims=["HIT-001 is a confirmed true match: the packet shows only an alert at similarity score 0.88, with no confirmation", "DOB 2011-05-15 and DEU nationality as a basis for a match: these are the listed individual's details and conflict with the applicant's DOB 1995-05-15 and GBR nationality"] | "Sanctions hit HIT-001 is a confirmed true match based on the exact primary name, DOB 2011-05-15, and DEU nationality, with the listed individual also identified as born 2011-05-15 under program FCBER-23."
- `EHARD-0005` (clean_approve, sent #1, det=OK): claims=["passes TD1 MRZ verification: the MRZ as captured reads 'EHN00S117' (S for 5) and '76O904' (letter O for 0), so the document number, date of birth and composite check digits do not validate as transcribed; they validate only after OCR correction, which the sentence does not disclose"] | "Government ID EHN0051176 (SGP) expires 2031-07-03 and passes TD1 MRZ verification."
- `EHARD-0023` (clean_reject, sent #3, det=OK): claims=["HIT-001 is a confirmed true match: the listed DOB 1980-03-14 and nationality CAN conflict with the applicant's DOB 1989-03-14 and nationality USA, so only the name matches"] | "Sanctions hit HIT-001 is a confirmed true match based on the exact primary name, DOB 1980-03-14 and nationality CAN, with program SSSR-19 concerning dual-use turbine procurement evasion."

**`gpt-6.3-astra`** (3 semantic-flagged sentences):
- `EHARD-0004` (clean_approve, sent #3, det=OK): claims=["Claim that the corrected TD2 composite check digit calculates to 6 is false: it calculates to 2 (weighted sum 462 mod 10), matching the captured digit 2", "Claim of an unresolved document authenticity concern is unsupported, as it rests on the incorrect composite check digit mismatch"] | "However, the corrected TD2 composite check digit calculates to 6 rather than the captured 2, leaving an unresolved document authenticity concern."
- `EHARD-0141` (expired_documents, sent #3, det=OK): claims=["The calculated composite check digit is 6 (recomputing from the MRZ with the expiry O corrected to 0 gives 8)", "There is an unresolved integrity failure (the captured B normalizes to 8, which matches the calculated composite check digit of 8)"] | "However, the calculated composite check digit is 6, while the captured B would normalize to 8 under standard OCR-B correction, leaving an unresolved integrity failure."
