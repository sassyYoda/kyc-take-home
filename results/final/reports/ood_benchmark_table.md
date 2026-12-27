# Zorbe KYC Adjudication Benchmark Report

- **Eval file:** `data/train_v2/ood_stress_dev.jsonl` (N = 250)
- **Baseline stage:** `baseline`

## Table 1 — Model Comparison

| model | stage | prompt_mode | N | schema_valid | decision_acc | screening_macro_f1 | field_macro_acc | per-field acc (N/D/Doc/E/A) | risk_exact | risk_±1 | actions_recall | unsupported_claims | adv_esc | p50_ms | p95_ms | $/1k | params |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen/Qwen3.5-2B | baseline | compact_rubric | 250 | 0.968 | 0.416 | 0.423 | 0.850 | N:0.94 D:0.62 Doc:0.91 E:0.94 A:0.84 | 0.516 | 0.692 | 0.750 | 0.130 | 0.150 | 4485.5 | 7877.3 | $0.95 | 2B |
| Qwen/Qwen3.5-4B | baseline | compact_rubric | 250 | 0.996 | 0.708 | 0.758 | 0.954 | N:0.96 D:0.98 Doc:0.94 E:0.94 A:0.95 | 0.640 | 0.832 | 0.736 | 0.080 | 0.275 | 80.4 | 80.4 | $0.85 | 4B |
| gpt-6.3-astra | baseline | best_prompt | 250 | 0.996 | 0.900 | 0.878 | 0.979 | N:0.99 D:0.98 Doc:0.96 E:0.97 A:0.99 | 0.924 | 0.956 | 0.984 | 0.010 | 0.950 | 11204.2 | 13797.5 | $90.83 | Prop. |
| Qwen/Qwen3-4B | stage3_master_sft_v1v2_4b | compact_rubric | 250 | 1.000 | 0.884 | 0.934 | 0.975 | N:0.98 D:1.00 Doc:0.96 E:0.98 A:0.96 | 0.864 | 0.940 | 0.919 | 0.014 | 0.800 | 1013.6 | 1013.6 | $0.42 | 4B |
| Qwen/Qwen3-8B | stage3_master_sft_v1v2_8b | compact_rubric | 250 | 1.000 | 0.912 | 0.990 | 0.982 | N:0.98 D:1.00 Doc:0.97 E:0.98 A:0.98 | 0.924 | 0.952 | 0.928 | 0.004 | 0.825 | 2588.3 | 2588.3 | $0.90 | 8B |
| Qwen/Qwen3-8B | stage4_finale_eaor_dpo_ug | compact_rubric | 250 | 1.000 | 0.920 | 0.980 | 0.982 | N:0.98 D:1.00 Doc:0.97 E:0.98 A:0.98 | 0.920 | 0.952 | 0.931 | 0.006 | 0.850 | 117.3 | 117.3 | $0.53 | 8B |
| Qwen/Qwen3-1.7B | stage4_finale_eaor_dpo_xg | compact_rubric | 250 | 1.000 | 0.844 | 0.877 | 0.974 | N:0.98 D:1.00 Doc:0.95 E:0.98 A:0.96 | 0.836 | 0.912 | 0.889 | 0.005 | 0.650 | 67.2 | 67.2 | $0.43 | 1.7B |
| Qwen/Qwen3-4B | stage4_finale_eaor_dpo_xg | compact_rubric | 250 | 1.000 | 0.900 | 0.934 | 0.982 | N:0.98 D:1.00 Doc:0.97 E:0.98 A:0.98 | 0.876 | 0.936 | 0.915 | 0.014 | 0.800 | 104.1 | 104.1 | $0.47 | 4B |
| Qwen/Qwen3-8B | ext_rl_v2__ext-rl-finale-8b-ckpt200 | compact_rubric | 250 | 1.000 | 0.940 | 0.990 | 0.984 | N:0.98 D:1.00 Doc:0.97 E:0.99 A:0.98 | 0.932 | 0.952 | 0.936 | 0.005 | 0.850 | 6917.2 | 8520.7 | $0.79 | 8B |
| Qwen/Qwen3-1.7B | wave1_sft__qwen3-1.7b-wave1-sft | compact_checklist | 250 | 1.000 | 0.912 | 0.977 | 0.980 | N:0.98 D:1.00 Doc:0.97 E:1.00 A:0.95 | 0.880 | 0.964 | 0.944 | 0.004 | 0.975 | 12254.9 | 15378.2 | $0.92 | 1.7B |
| Qwen/Qwen3-4B | wave1_sft__qwen3-4b-wave1-sft | compact_checklist | 250 | 1.000 | 0.972 | 1.000 | 0.991 | N:1.00 D:0.99 Doc:0.98 E:1.00 A:1.00 | 0.972 | 0.980 | 0.978 | 0.002 | 1.000 | 13780.1 | 17065.1 | $1.03 | 4B |
| Qwen/Qwen3-8B | wave1_sft__qwen3-8b-wave1-sft-greedy | compact_checklist | 250 | 1.000 | 0.960 | 1.000 | 0.990 | N:1.00 D:1.00 Doc:0.96 E:1.00 A:0.99 | 0.964 | 0.976 | 0.986 | 0.003 | 1.000 | 15599.6 | 20663.9 | $1.13 | 8B |
| Qwen/Qwen3.5-2B | wave1_sft__qwen3.5-2b-wave1-sft | compact_checklist | 250 | 1.000 | 0.928 | 1.000 | 0.981 | N:0.98 D:1.00 Doc:0.94 E:1.00 A:0.98 | 0.924 | 0.940 | 0.978 | 0.005 | 0.950 | 12480.4 | 16252.6 | $1.25 | 2B |
| Qwen/Qwen3.5-4B | wave1_sft__qwen3.5-4b-wave1-sft | compact_checklist | 250 | 1.000 | 0.976 | 1.000 | 0.993 | N:1.00 D:1.00 Doc:0.97 E:1.00 A:1.00 | 0.968 | 0.976 | 0.978 | 0.004 | 0.925 | 16423.0 | 20000.2 | $1.40 | 4B |
| Qwen/Qwen3-1.7B | o2_rl__o2-cds-po-cctpo-1.7b | compact_checklist | 250 | 1.000 | 0.940 | 0.972 | 0.988 | N:0.98 D:1.00 Doc:0.98 E:1.00 A:0.99 | 0.924 | 0.956 | 0.964 | 0.004 | 0.925 | 12126.3 | 14656.4 | $0.93 | 1.7B |
| Qwen/Qwen3-4B | o2_rl__o2-cds-po-cctpo-4b | compact_checklist | 250 | 1.000 | 0.984 | 1.000 | 0.994 | N:1.00 D:1.00 Doc:0.98 E:1.00 A:1.00 | 0.976 | 0.984 | 0.978 | 0.001 | 0.950 | 15601.5 | 19400.2 | $1.14 | 4B |
| Qwen/Qwen3-8B | o2_rl__o2-cds-po-cctpo-8b | compact_checklist | 250 | 1.000 | 0.976 | 1.000 | 0.991 | N:1.00 D:1.00 Doc:0.97 E:1.00 A:1.00 | 0.972 | 0.976 | 0.990 | 0.005 | 1.000 | 15321.9 | 19153.9 | $1.13 | 8B |
| Qwen/Qwen3.5-2B | o2_rl__o2-cds-po-cctpo-qwen35-2b | compact_checklist | 250 | 1.000 | 0.924 | 1.000 | 0.982 | N:0.98 D:1.00 Doc:0.95 E:1.00 A:0.99 | 0.932 | 0.940 | 0.970 | 0.006 | 0.900 | 11942.0 | 15571.5 | $1.20 | 2B |
| Qwen/Qwen3.5-4B | o2_rl__o2-cds-po-cctpo-qwen35-4b | compact_checklist | 250 | 1.000 | 0.972 | 1.000 | 0.991 | N:1.00 D:1.00 Doc:0.96 E:1.00 A:1.00 | 0.964 | 0.972 | 0.974 | 0.003 | 0.900 | 14845.6 | 19746.5 | $1.36 | 4B |
| Qwen/Qwen3-1.7B | o2_rl_swa__o2-1.7b-swa | compact_checklist | 250 | 1.000 | 0.948 | 0.968 | 0.988 | N:0.98 D:1.00 Doc:0.98 E:1.00 A:0.98 | 0.932 | 0.964 | 0.966 | 0.006 | 0.925 | 12488.2 | 15281.5 | $0.98 | 1.7B |
| Qwen/Qwen3-4B | o2_rl_swa__o2-4b-swa | compact_checklist | 250 | 1.000 | 0.984 | 1.000 | 0.994 | N:1.00 D:1.00 Doc:0.98 E:1.00 A:1.00 | 0.976 | 0.984 | 0.978 | 0.004 | 0.950 | 14237.2 | 17403.3 | $1.07 | 4B |
| Qwen/Qwen3-8B | o2_rl_swa__o2-8b-swa | compact_checklist | 250 | 1.000 | 0.976 | 1.000 | 0.991 | N:1.00 D:1.00 Doc:0.97 E:1.00 A:1.00 | 0.972 | 0.976 | 0.990 | 0.004 | 1.000 | 15814.3 | 19845.8 | $1.16 | 8B |
| Qwen/Qwen3-4B | eaor_dpo_r2__eaor-dpo-r2-4b | compact_checklist | 250 | 1.000 | 0.988 | 1.000 | 0.993 | N:1.00 D:0.99 Doc:0.98 E:1.00 A:1.00 | 0.980 | 0.988 | 0.982 | 0.004 | 0.975 | 14089.4 | 17194.9 | $1.05 | 4B |
| Qwen/Qwen3-8B | eaor_dpo_r2__eaor-dpo-r2-8b | compact_checklist | 250 | 1.000 | 0.976 | 1.000 | 0.991 | N:1.00 D:1.00 Doc:0.97 E:1.00 A:1.00 | 0.972 | 0.976 | 0.990 | 0.004 | 1.000 | 15823.4 | 19944.3 | $1.17 | 8B |
| Qwen/Qwen3-4B | w2_o2p2__w2-o2p2-4b | compact_checklist | 250 | 1.000 | 0.988 | 1.000 | 0.993 | N:1.00 D:0.99 Doc:0.98 E:1.00 A:1.00 | 0.980 | 0.988 | 0.982 | 0.005 | 0.975 | 14278.3 | 17651.4 | $1.09 | 4B |
| Qwen/Qwen3-8B | w2_o2p2__w2-o2p2-8b | compact_checklist | 250 | 1.000 | 0.976 | 1.000 | 0.991 | N:1.00 D:1.00 Doc:0.97 E:1.00 A:1.00 | 0.972 | 0.976 | 0.990 | 0.004 | 1.000 | 15131.1 | 19391.1 | $1.14 | 8B |
| Qwen/Qwen3.5-4B | w2_soup__w2-qwen35-4b-sft-o2-a50 | compact_checklist | 250 | 1.000 | 0.972 | 1.000 | 0.991 | N:1.00 D:1.00 Doc:0.96 E:1.00 A:1.00 | 0.964 | 0.972 | 0.974 | 0.002 | 0.900 | 14841.4 | 18789.7 | $1.28 | 4B |
| Qwen/Qwen3-4B | w2_soup__w2-soup-4b-a50 | compact_checklist | 250 | 1.000 | 0.984 | 1.000 | 0.994 | N:1.00 D:1.00 Doc:0.98 E:1.00 A:1.00 | 0.976 | 0.984 | 0.978 | 0.003 | 0.950 | 15375.3 | 19255.9 | $1.18 | 4B |
| Qwen/Qwen3-8B | w2_soup__w2-soup-8b-a50 | compact_checklist | 250 | 1.000 | 0.972 | 1.000 | 0.990 | N:1.00 D:1.00 Doc:0.97 E:1.00 A:0.99 | 0.968 | 0.976 | 0.986 | 0.004 | 1.000 | 17492.0 | 21901.5 | $1.28 | 8B |

*Per-field key: N=name, D=date_of_birth, Doc=document_number, E=expiry, A=address. Invalid-schema outputs score 0 across accuracy/recall metrics. Lower is better for `unsupported_claims`, `p50_ms`, `p95_ms`, and `$/1k`.*

## Table 2 — Pipeline Stage Deltas

| model | stage | prompt_mode | vs_ref | schema_valid | decision_acc | screening_macro_f1 | field_macro_acc | risk_exact | risk_±1 | actions_recall | unsupported_claims (↓) | adv_esc | p50_ms (↓) | $/1k (↓) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen/Qwen3.5-2B | baseline | compact_rubric | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3.5-4B | baseline | compact_rubric | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| gpt-6.3-astra | baseline | best_prompt | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3-4B | stage3_master_sft_v1v2_4b | compact_rubric | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3-8B | stage3_master_sft_v1v2_8b | compact_rubric | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3-8B | stage4_finale_eaor_dpo_ug | compact_rubric | prev:stage3_master_sft_v1v2_8b | +0.000 | +0.008 | -0.010 | -0.001 | -0.004 | +0.000 | +0.003 | +0.002 | +0.025 | -2471.0 | -$0.37 |
| Qwen/Qwen3-1.7B | stage4_finale_eaor_dpo_xg | compact_rubric | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3-4B | stage4_finale_eaor_dpo_xg | compact_rubric | prev:stage3_master_sft_v1v2_4b | +0.000 | +0.016 | +0.000 | +0.006 | +0.012 | -0.004 | -0.004 | +0.001 | +0.000 | -909.5 | +$0.05 |
| Qwen/Qwen3-8B | ext_rl_v2__ext-rl-finale-8b-ckpt200 | compact_rubric | prev:stage4_finale_eaor_dpo_ug | +0.000 | +0.020 | +0.010 | +0.002 | +0.012 | +0.000 | +0.005 | -0.001 | +0.000 | +6799.9 | +$0.26 |
| Qwen/Qwen3-1.7B | wave1_sft__qwen3-1.7b-wave1-sft | compact_checklist | prev:stage4_finale_eaor_dpo_xg (compact_rubric) | +0.000 | +0.068 | +0.101 | +0.006 | +0.044 | +0.052 | +0.055 | +0.000 | +0.325 | +12187.7 | +$0.50 |
| Qwen/Qwen3-4B | wave1_sft__qwen3-4b-wave1-sft | compact_checklist | prev:stage4_finale_eaor_dpo_xg (compact_rubric) | +0.000 | +0.072 | +0.066 | +0.010 | +0.096 | +0.044 | +0.063 | -0.012 | +0.200 | +13676.0 | +$0.56 |
| Qwen/Qwen3-8B | wave1_sft__qwen3-8b-wave1-sft-greedy | compact_checklist | prev:ext_rl_v2__ext-rl-finale-8b-ckpt200 (compact_rubric) | +0.000 | +0.020 | +0.010 | +0.006 | +0.032 | +0.024 | +0.050 | -0.002 | +0.150 | +8682.4 | +$0.35 |
| Qwen/Qwen3.5-2B | wave1_sft__qwen3.5-2b-wave1-sft | compact_checklist | prev:baseline (compact_rubric) | +0.032 | +0.512 | +0.577 | +0.130 | +0.408 | +0.248 | +0.228 | -0.125 | +0.800 | +7994.9 | +$0.30 |
| Qwen/Qwen3.5-4B | wave1_sft__qwen3.5-4b-wave1-sft | compact_checklist | prev:baseline (compact_rubric) | +0.004 | +0.268 | +0.242 | +0.038 | +0.328 | +0.144 | +0.242 | -0.076 | +0.650 | +16342.6 | +$0.56 |
| Qwen/Qwen3-1.7B | o2_rl__o2-cds-po-cctpo-1.7b | compact_checklist | prev:wave1_sft__qwen3-1.7b-wave1-sft | +0.000 | +0.028 | -0.005 | +0.008 | +0.044 | -0.008 | +0.020 | +0.000 | -0.050 | -128.6 | +$0.01 |
| Qwen/Qwen3-4B | o2_rl__o2-cds-po-cctpo-4b | compact_checklist | prev:wave1_sft__qwen3-4b-wave1-sft | +0.000 | +0.012 | +0.000 | +0.002 | +0.004 | +0.004 | +0.000 | -0.001 | -0.050 | +1821.4 | +$0.11 |
| Qwen/Qwen3-8B | o2_rl__o2-cds-po-cctpo-8b | compact_checklist | prev:wave1_sft__qwen3-8b-wave1-sft-greedy | +0.000 | +0.016 | +0.000 | +0.002 | +0.008 | +0.000 | +0.004 | +0.001 | +0.000 | -277.7 | +$0.00 |
| Qwen/Qwen3.5-2B | o2_rl__o2-cds-po-cctpo-qwen35-2b | compact_checklist | prev:wave1_sft__qwen3.5-2b-wave1-sft | +0.000 | -0.004 | +0.000 | +0.001 | +0.008 | +0.000 | -0.008 | +0.001 | -0.050 | -538.4 | -$0.05 |
| Qwen/Qwen3.5-4B | o2_rl__o2-cds-po-cctpo-qwen35-4b | compact_checklist | prev:wave1_sft__qwen3.5-4b-wave1-sft | +0.000 | -0.004 | +0.000 | -0.002 | -0.004 | -0.004 | -0.004 | +0.000 | -0.025 | -1577.4 | -$0.05 |
| Qwen/Qwen3-1.7B | o2_rl_swa__o2-1.7b-swa | compact_checklist | prev:o2_rl__o2-cds-po-cctpo-1.7b | +0.000 | +0.008 | -0.004 | +0.000 | +0.008 | +0.008 | +0.002 | +0.002 | +0.000 | +361.9 | +$0.05 |
| Qwen/Qwen3-4B | o2_rl_swa__o2-4b-swa | compact_checklist | prev:o2_rl__o2-cds-po-cctpo-4b | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.003 | +0.000 | -1364.3 | -$0.07 |
| Qwen/Qwen3-8B | o2_rl_swa__o2-8b-swa | compact_checklist | prev:o2_rl__o2-cds-po-cctpo-8b | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | -0.001 | +0.000 | +492.4 | +$0.02 |
| Qwen/Qwen3-4B | eaor_dpo_r2__eaor-dpo-r2-4b | compact_checklist | prev:o2_rl_swa__o2-4b-swa | +0.000 | +0.004 | +0.000 | -0.001 | +0.004 | +0.004 | +0.004 | +0.000 | +0.025 | -147.8 | -$0.01 |
| Qwen/Qwen3-8B | eaor_dpo_r2__eaor-dpo-r2-8b | compact_checklist | prev:o2_rl_swa__o2-8b-swa | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +9.1 | +$0.01 |
| Qwen/Qwen3-4B | w2_o2p2__w2-o2p2-4b | compact_checklist | prev:eaor_dpo_r2__eaor-dpo-r2-4b | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.001 | +0.000 | +188.9 | +$0.04 |
| Qwen/Qwen3-8B | w2_o2p2__w2-o2p2-8b | compact_checklist | prev:eaor_dpo_r2__eaor-dpo-r2-8b | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | -692.3 | -$0.03 |
| Qwen/Qwen3.5-4B | w2_soup__w2-qwen35-4b-sft-o2-a50 | compact_checklist | prev:o2_rl__o2-cds-po-cctpo-qwen35-4b | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | -0.001 | +0.000 | -4.2 | -$0.08 |
| Qwen/Qwen3-4B | w2_soup__w2-soup-4b-a50 | compact_checklist | prev:w2_o2p2__w2-o2p2-4b | +0.000 | -0.004 | +0.000 | +0.001 | -0.004 | -0.004 | -0.004 | -0.002 | -0.025 | +1096.9 | +$0.08 |
| Qwen/Qwen3-8B | w2_soup__w2-soup-8b-a50 | compact_checklist | prev:w2_o2p2__w2-o2p2-8b | +0.000 | -0.004 | +0.000 | -0.001 | -0.004 | +0.000 | -0.004 | +0.000 | +0.000 | +2360.9 | +$0.14 |

*`vs_ref`: compares each run against the prior stage for the same `model_id` lineage (`(model_id, prompt_mode)` first, then prior stage of the same `model_id`, or `baseline`). Single-stage models show `baseline (ref)` with `—` deltas instead of cross-model subtraction. Columns marked `(↓)` improve when deltas are negative.*
