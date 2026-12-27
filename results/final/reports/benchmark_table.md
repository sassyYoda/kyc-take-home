# Zorbe KYC Adjudication Benchmark Report

- **Eval file:** `data/eval/eval_cases.jsonl` (N = 250)
- **Baseline stage:** `baseline`

## Table 1 — Model Comparison

| model | stage | prompt_mode | N | schema_valid | decision_acc | screening_macro_f1 | field_macro_acc | per-field acc (N/D/Doc/E/A) | risk_exact | risk_±1 | actions_recall | unsupported_claims | adv_esc | p50_ms | p95_ms | $/1k | params |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen/Qwen3-1.7B | baseline | best_prompt | 250 | 0.988 | 0.460 | 0.460 | 0.876 | N:0.87 D:0.89 Doc:0.88 E:0.86 A:0.88 | 0.596 | 0.804 | 0.550 | 0.026 | 0.540 | 861.9 | 861.9 | $0.36 | 1.7B |
| Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 | baseline | best_prompt | 250 | 0.996 | 0.892 | 0.949 | 0.972 | N:0.97 D:0.99 Doc:0.95 E:0.98 A:0.98 | 0.744 | 0.940 | 0.926 | 0.036 | 0.820 | 666.7 | 666.7 | $14.29 | 235B-A22B-FP8 |
| Qwen/Qwen3-32B | baseline | best_prompt | 250 | 0.992 | 0.788 | 0.901 | 0.958 | N:0.98 D:0.99 Doc:0.95 E:0.93 A:0.95 | 0.700 | 0.880 | 0.801 | 0.008 | 0.600 | 2453.1 | 2453.1 | $2.52 | 32B |
| Qwen/Qwen3-4B | baseline | zero_shot | 250 | 1.000 | 0.560 | 0.473 | 0.966 | N:0.96 D:0.98 Doc:0.97 E:0.96 A:0.96 | 0.572 | 0.888 | 0.699 | 0.002 | 0.540 | 624.9 | 624.9 | $0.32 | 4B |
| Qwen/Qwen3-8B | baseline | best_prompt | 250 | 1.000 | 0.612 | 0.797 | 0.962 | N:0.92 D:0.98 Doc:0.95 E:0.98 A:0.98 | 0.668 | 0.868 | 0.796 | 0.008 | 0.600 | 2899.0 | 2899.0 | $1.06 | 8B |
| Qwen/Qwen3.5-2B | baseline | compact_rubric | 250 | 0.960 | 0.452 | 0.390 | 0.831 | N:0.92 D:0.70 Doc:0.92 E:0.90 A:0.72 | 0.548 | 0.728 | 0.696 | 0.067 | 0.180 | 3638.3 | 7326.6 | $0.91 | 2B |
| Qwen/Qwen3.5-4B | baseline | compact_rubric | 250 | 1.000 | 0.732 | 0.801 | 0.957 | N:0.98 D:0.97 Doc:0.96 E:0.93 A:0.95 | 0.696 | 0.876 | 0.737 | 0.083 | 0.420 | 54.5 | 54.5 | $0.78 | 4B |
| Qwen/Qwen3.5-9B | baseline | best_prompt | 250 | 0.980 | 0.744 | 0.805 | 0.926 | N:0.92 D:0.96 Doc:0.86 E:0.95 A:0.94 | 0.652 | 0.828 | 0.893 | 0.051 | 0.780 | 4919.6 | 5997.6 | $1.40 | 9B |
| arize-ai/qwen-2-1.5b-instruct | baseline | best_prompt | 250 | 0.980 | 0.348 | 0.461 | 0.930 | N:0.96 D:0.95 Doc:0.93 E:0.89 A:0.92 | 0.332 | 0.600 | 0.407 | 0.042 | 0.000 | 2623.6 | 3684.3 | $0.75 | 1.5B |
| claude-opus-5-6 | baseline | best_prompt | 250 | 1.000 | 0.932 | 0.910 | 0.992 | N:1.00 D:0.99 Doc:0.98 E:0.99 A:1.00 | 0.944 | 0.980 | 0.972 | 0.008 | 0.940 | 15648.4 | 18927.2 | $105.62 | Prop. |
| deepseek-ai/DeepSeek-V4.1-Flash-1214 | baseline | zero_shot | 250 | 1.000 | 0.892 | 0.970 | 0.981 | N:0.97 D:0.99 Doc:0.97 E:0.99 A:0.98 | 0.856 | 0.984 | 0.885 | 0.038 | 0.960 | 12836.2 | 24396.9 | $4.86 | MoE |
| gemini-4-neon | baseline | best_prompt | 250 | 0.972 | 0.936 | 0.962 | 0.966 | N:0.97 D:0.97 Doc:0.95 E:0.97 A:0.97 | 0.932 | 0.964 | 0.944 | 0.072 | 0.920 | 31228.6 | 70236.5 | $110.69 | Prop. |
| gpt-6.3-astra | baseline | best_prompt | 250 | 0.992 | 0.912 | 0.906 | 0.983 | N:0.99 D:0.98 Doc:0.96 E:0.98 A:0.99 | 0.916 | 0.972 | 0.964 | 0.011 | 0.940 | 12225.7 | 14604.1 | $85.10 | Prop. |
| Qwen/Qwen3-1.7B | stage3_master_sft_v1v2_1_7b | compact_rubric | 250 | 1.000 | 0.876 | 0.967 | 0.974 | N:0.98 D:0.99 Doc:0.96 E:0.97 A:0.96 | 0.860 | 0.924 | 0.851 | 0.005 | 0.740 | 466.0 | 466.0 | $0.23 | 1.7B |
| Qwen/Qwen3-4B | stage3_master_sft_v1v2_4b | compact_rubric | 250 | 1.000 | 0.904 | 0.929 | 0.986 | N:0.98 D:1.00 Doc:0.98 E:1.00 A:0.98 | 0.876 | 0.952 | 0.914 | 0.007 | 0.920 | 955.8 | 955.8 | $0.39 | 4B |
| Qwen/Qwen3-8B | stage3_master_sft_v1v2_8b | compact_rubric | 250 | 1.000 | 0.900 | 0.970 | 0.983 | N:0.99 D:0.98 Doc:0.98 E:0.99 A:0.97 | 0.896 | 0.976 | 0.935 | 0.006 | 0.920 | 2246.8 | 2246.8 | $0.80 | 8B |
| Qwen/Qwen3-1.7B | stage3_eaor_r1_sft_xg | compact_rubric | 250 | 1.000 | 0.896 | 0.981 | 0.973 | N:0.98 D:0.99 Doc:0.96 E:0.98 A:0.95 | 0.872 | 0.948 | 0.882 | 0.011 | 0.780 | 62.3 | 62.3 | $0.38 | 1.7B |
| Qwen/Qwen3-4B | stage3_eaor_r1_sft_xg | compact_rubric | 250 | 1.000 | 0.912 | 0.948 | 0.983 | N:0.98 D:0.99 Doc:0.98 E:0.98 A:0.98 | 0.876 | 0.956 | 0.922 | 0.006 | 0.940 | 91.8 | 91.8 | $0.45 | 4B |
| Qwen/Qwen3-4B | stage3_opd_235b_r2 | zero_shot | 250 | 0.976 | 0.620 | 0.591 | 0.949 | N:0.96 D:0.97 Doc:0.94 E:0.95 A:0.92 | 0.636 | 0.836 | 0.703 | 0.023 | 0.380 | 116.0 | 116.0 | $0.56 | 4B |
| Qwen/Qwen3-4B | stage3_eaor_r1_dpo_xg | compact_rubric | 250 | 1.000 | 0.916 | 0.912 | 0.983 | N:0.98 D:1.00 Doc:0.98 E:0.99 A:0.97 | 0.868 | 0.948 | 0.918 | 0.006 | 0.880 | 88.7 | 88.7 | $0.48 | 4B |
| Qwen/Qwen3-1.7B | direct_rl_v2 | compact_rubric | 250 | 0.000 | 0.000 | 0.000 | 0.000 | N:0.00 D:0.00 Doc:0.00 E:0.00 A:0.00 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 1654.0 | 1654.0 | $0.59 | 1.7B |
| Qwen/Qwen3-8B | stage4_aligned_grpo_lora_xg | compact_rubric | 250 | 1.000 | 0.896 | 0.960 | 0.984 | N:0.99 D:0.98 Doc:0.99 E:0.99 A:0.97 | 0.904 | 0.972 | 0.929 | 0.006 | 0.920 | 107.0 | 107.0 | $0.51 | 8B |
| Qwen/Qwen3-8B | stage4_finale_eaor_dpo_ug | compact_rubric | 250 | 1.000 | 0.916 | 0.970 | 0.984 | N:0.99 D:0.98 Doc:0.99 E:0.99 A:0.97 | 0.912 | 0.976 | 0.927 | 0.011 | 0.920 | 108.2 | 108.2 | $0.50 | 8B |
| Qwen/Qwen3-1.7B | stage4_finale_eaor_dpo_xg | compact_rubric | 250 | 1.000 | 0.896 | 0.989 | 0.974 | N:0.98 D:1.00 Doc:0.96 E:0.98 A:0.96 | 0.876 | 0.936 | 0.859 | 0.004 | 0.780 | 58.6 | 58.6 | $0.41 | 1.7B |
| Qwen/Qwen3-4B | stage4_finale_eaor_dpo_xg | compact_rubric | 250 | 1.000 | 0.912 | 0.939 | 0.986 | N:0.98 D:1.00 Doc:0.98 E:0.99 A:0.98 | 0.880 | 0.952 | 0.903 | 0.006 | 0.840 | 87.8 | 87.8 | $0.45 | 4B |
| Qwen/Qwen3-4B | stage4_opd_r2_grpo_4b | zero_shot | 250 | 1.000 | 0.764 | 0.625 | 0.978 | N:0.98 D:1.00 Doc:0.96 E:0.99 A:0.96 | 0.680 | 0.852 | 0.739 | 0.009 | 0.440 | 90.6 | 90.6 | $0.55 | 4B |
| Qwen/Qwen3-8B | ext_rl_v2__ext-rl-finale-8b-ckpt200 | compact_rubric | 250 | 1.000 | 0.928 | 0.960 | 0.986 | N:0.98 D:1.00 Doc:0.98 E:1.00 A:0.98 | 0.900 | 0.976 | 0.927 | 0.005 | 0.920 | 6426.2 | 7685.7 | $0.75 | 8B |
| Qwen/Qwen3-1.7B | wave1_sft__qwen3-1.7b-wave1-sft | compact_checklist | 250 | 1.000 | 0.920 | 0.985 | 0.978 | N:0.99 D:1.00 Doc:0.98 E:0.97 A:0.96 | 0.856 | 0.952 | 0.924 | 0.009 | 0.940 | 12259.7 | 14542.9 | $0.91 | 1.7B |
| Qwen/Qwen3-4B | wave1_sft__qwen3-4b-wave1-sft | compact_checklist | 250 | 1.000 | 0.964 | 0.990 | 0.991 | N:0.99 D:1.00 Doc:0.98 E:0.99 A:1.00 | 0.908 | 0.980 | 0.957 | 0.009 | 0.960 | 14990.1 | 17040.5 | $1.05 | 4B |
| Qwen/Qwen3-8B | wave1_sft__qwen3-8b-wave1-sft-greedy | compact_checklist | 250 | 1.000 | 0.984 | 1.000 | 0.995 | N:0.99 D:1.00 Doc:1.00 E:1.00 A:0.99 | 0.924 | 0.996 | 0.972 | 0.003 | 1.000 | 16390.0 | 19436.1 | $1.16 | 8B |
| Qwen/Qwen3.5-2B | wave1_sft__qwen3.5-2b-wave1-sft | compact_checklist | 250 | 1.000 | 0.952 | 0.970 | 0.988 | N:0.99 D:1.00 Doc:0.98 E:1.00 A:0.97 | 0.892 | 0.984 | 0.956 | 0.002 | 0.960 | 12371.1 | 14607.4 | $1.14 | 2B |
| Qwen/Qwen3.5-4B | wave1_sft__qwen3.5-4b-wave1-sft | compact_checklist | 250 | 1.000 | 1.000 | 0.970 | 0.998 | N:1.00 D:1.00 Doc:1.00 E:1.00 A:1.00 | 0.944 | 1.000 | 0.976 | 0.004 | 1.000 | 15892.6 | 18452.5 | $1.34 | 4B |
| Qwen/Qwen3-1.7B | o2_rl__o2-cds-po-cctpo-1.7b | compact_checklist | 250 | 1.000 | 0.936 | 0.985 | 0.985 | N:0.99 D:1.00 Doc:0.98 E:0.98 A:0.97 | 0.864 | 0.960 | 0.942 | 0.007 | 0.940 | 12257.4 | 14653.7 | $0.92 | 1.7B |
| Qwen/Qwen3-4B | o2_rl__o2-cds-po-cctpo-4b | compact_checklist | 250 | 1.000 | 0.968 | 0.990 | 0.993 | N:0.99 D:1.00 Doc:0.98 E:1.00 A:1.00 | 0.912 | 0.980 | 0.952 | 0.007 | 0.940 | 14692.9 | 16847.4 | $1.07 | 4B |
| Qwen/Qwen3-8B | o2_rl__o2-cds-po-cctpo-8b | compact_checklist | 250 | 1.000 | 0.992 | 0.996 | 0.995 | N:0.99 D:1.00 Doc:0.99 E:1.00 A:0.99 | 0.932 | 0.996 | 0.972 | 0.004 | 1.000 | 15976.2 | 18893.0 | $1.14 | 8B |
| Qwen/Qwen3.5-2B | o2_rl__o2-cds-po-cctpo-qwen35-2b | compact_checklist | 250 | 1.000 | 0.960 | 0.970 | 0.988 | N:0.99 D:1.00 Doc:0.97 E:1.00 A:0.98 | 0.900 | 0.984 | 0.952 | 0.004 | 0.960 | 12755.6 | 14894.4 | $1.16 | 2B |
| Qwen/Qwen3.5-4B | o2_rl__o2-cds-po-cctpo-qwen35-4b | compact_checklist | 250 | 1.000 | 0.992 | 0.949 | 0.998 | N:1.00 D:1.00 Doc:0.99 E:1.00 A:1.00 | 0.936 | 0.992 | 0.972 | 0.002 | 0.980 | 15854.7 | 18690.2 | $1.35 | 4B |
| Qwen/Qwen3-1.7B | o2_rl_swa__o2-1.7b-swa | compact_checklist | 250 | 1.000 | 0.932 | 0.985 | 0.985 | N:0.99 D:1.00 Doc:0.98 E:0.99 A:0.96 | 0.860 | 0.968 | 0.940 | 0.007 | 0.940 | 12054.9 | 14348.7 | $0.90 | 1.7B |
| Qwen/Qwen3-4B | o2_rl_swa__o2-4b-swa | compact_checklist | 250 | 1.000 | 0.968 | 0.990 | 0.993 | N:0.99 D:1.00 Doc:0.98 E:1.00 A:1.00 | 0.916 | 0.980 | 0.952 | 0.006 | 0.940 | 14271.8 | 16675.6 | $1.06 | 4B |
| Qwen/Qwen3-8B | o2_rl_swa__o2-8b-swa | compact_checklist | 250 | 1.000 | 0.988 | 1.000 | 0.994 | N:0.99 D:1.00 Doc:0.99 E:1.00 A:0.99 | 0.924 | 0.992 | 0.968 | 0.002 | 0.980 | 16534.9 | 19767.6 | $1.21 | 8B |
| Qwen/Qwen3-4B | eaor_dpo_r2__eaor-dpo-r2-4b | compact_checklist | 250 | 1.000 | 0.968 | 0.990 | 0.993 | N:0.99 D:1.00 Doc:0.98 E:1.00 A:1.00 | 0.916 | 0.980 | 0.954 | 0.007 | 0.940 | 14595.0 | 17088.9 | $1.08 | 4B |
| Qwen/Qwen3-8B | eaor_dpo_r2__eaor-dpo-r2-8b | compact_checklist | 250 | 1.000 | 0.992 | 0.996 | 0.995 | N:0.99 D:1.00 Doc:0.99 E:1.00 A:0.99 | 0.932 | 0.996 | 0.972 | 0.004 | 1.000 | 16339.4 | 19053.0 | $1.21 | 8B |
| Qwen/Qwen3-4B | w2_o2p2__w2-o2p2-4b | compact_checklist | 250 | 1.000 | 0.976 | 0.990 | 0.992 | N:0.99 D:1.00 Doc:0.98 E:0.99 A:1.00 | 0.912 | 0.980 | 0.954 | 0.007 | 0.940 | 14274.3 | 16621.2 | $1.03 | 4B |
| Qwen/Qwen3-8B | w2_o2p2__w2-o2p2-8b | compact_checklist | 250 | 1.000 | 0.988 | 1.000 | 0.995 | N:0.99 D:1.00 Doc:0.99 E:1.00 A:0.99 | 0.928 | 0.992 | 0.972 | 0.003 | 1.000 | 16349.4 | 18974.6 | $1.18 | 8B |
| Qwen/Qwen3.5-4B | w2_soup__w2-qwen35-4b-sft-o2-a50 | compact_checklist | 250 | 1.000 | 0.996 | 0.960 | 0.998 | N:1.00 D:1.00 Doc:0.99 E:1.00 A:1.00 | 0.940 | 0.996 | 0.974 | 0.004 | 1.000 | 15854.5 | 18822.8 | $1.38 | 4B |
| Qwen/Qwen3-4B | w2_soup__w2-soup-4b-a50 | compact_checklist | 250 | 1.000 | 0.972 | 0.990 | 0.993 | N:0.99 D:1.00 Doc:0.98 E:0.99 A:1.00 | 0.912 | 0.980 | 0.954 | 0.007 | 0.940 | 14465.3 | 17570.8 | $1.08 | 4B |
| Qwen/Qwen3-8B | w2_soup__w2-soup-8b-a50 | compact_checklist | 250 | 1.000 | 0.988 | 1.000 | 0.995 | N:0.99 D:1.00 Doc:0.99 E:1.00 A:0.99 | 0.928 | 0.996 | 0.972 | 0.002 | 1.000 | 15920.5 | 18447.7 | $1.12 | 8B |

*Per-field key: N=name, D=date_of_birth, Doc=document_number, E=expiry, A=address. Invalid-schema outputs score 0 across accuracy/recall metrics. Lower is better for `unsupported_claims`, `p50_ms`, `p95_ms`, and `$/1k`.*

## Table 2 — Pipeline Stage Deltas

| model | stage | prompt_mode | vs_ref | schema_valid | decision_acc | screening_macro_f1 | field_macro_acc | risk_exact | risk_±1 | actions_recall | unsupported_claims (↓) | adv_esc | p50_ms (↓) | $/1k (↓) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen/Qwen3-1.7B | baseline | best_prompt | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3-235B-A22B-Instruct-2507-FP8 | baseline | best_prompt | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3-32B | baseline | best_prompt | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3-4B | baseline | zero_shot | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3-8B | baseline | best_prompt | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3.5-2B | baseline | compact_rubric | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3.5-4B | baseline | compact_rubric | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3.5-9B | baseline | best_prompt | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| arize-ai/qwen-2-1.5b-instruct | baseline | best_prompt | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| claude-opus-5-6 | baseline | best_prompt | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| deepseek-ai/DeepSeek-V4.1-Flash-1214 | baseline | zero_shot | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| gemini-4-neon | baseline | best_prompt | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| gpt-6.3-astra | baseline | best_prompt | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3-1.7B | stage3_master_sft_v1v2_1_7b | compact_rubric | prev:baseline (best_prompt) | +0.012 | +0.416 | +0.507 | +0.098 | +0.264 | +0.120 | +0.301 | -0.020 | +0.200 | -395.9 | -$0.13 |
| Qwen/Qwen3-4B | stage3_master_sft_v1v2_4b | compact_rubric | prev:baseline (zero_shot) | +0.000 | +0.344 | +0.455 | +0.020 | +0.304 | +0.064 | +0.215 | +0.005 | +0.380 | +330.9 | +$0.07 |
| Qwen/Qwen3-8B | stage3_master_sft_v1v2_8b | compact_rubric | prev:baseline (best_prompt) | +0.000 | +0.288 | +0.174 | +0.021 | +0.228 | +0.108 | +0.139 | -0.002 | +0.320 | -652.2 | -$0.26 |
| Qwen/Qwen3-1.7B | stage3_eaor_r1_sft_xg | compact_rubric | prev:stage3_master_sft_v1v2_1_7b | +0.000 | +0.020 | +0.014 | -0.001 | +0.012 | +0.024 | +0.031 | +0.006 | +0.040 | -403.7 | +$0.15 |
| Qwen/Qwen3-4B | stage3_eaor_r1_sft_xg | compact_rubric | prev:stage3_master_sft_v1v2_4b | +0.000 | +0.008 | +0.020 | -0.003 | +0.000 | +0.004 | +0.008 | -0.001 | +0.020 | -864.0 | +$0.05 |
| Qwen/Qwen3-4B | stage3_opd_235b_r2 | zero_shot | prev:baseline | -0.024 | +0.060 | +0.118 | -0.018 | +0.064 | -0.052 | +0.004 | +0.021 | -0.160 | -508.9 | +$0.23 |
| Qwen/Qwen3-4B | stage3_eaor_r1_dpo_xg | compact_rubric | prev:stage3_eaor_r1_sft_xg | +0.000 | +0.004 | -0.036 | +0.000 | -0.008 | -0.008 | -0.004 | +0.001 | -0.060 | -3.1 | +$0.03 |
| Qwen/Qwen3-1.7B | direct_rl_v2 | compact_rubric | prev:stage3_eaor_r1_sft_xg | -1.000 | -0.896 | -0.981 | -0.973 | -0.872 | -0.948 | -0.882 | +0.989 | -0.780 | +1591.7 | +$0.21 |
| Qwen/Qwen3-8B | stage4_aligned_grpo_lora_xg | compact_rubric | prev:stage3_master_sft_v1v2_8b | +0.000 | -0.004 | -0.011 | +0.001 | +0.008 | -0.004 | -0.006 | +0.000 | +0.000 | -2139.8 | -$0.29 |
| Qwen/Qwen3-8B | stage4_finale_eaor_dpo_ug | compact_rubric | prev:stage4_aligned_grpo_lora_xg | +0.000 | +0.020 | +0.011 | +0.000 | +0.008 | +0.004 | -0.003 | +0.005 | +0.000 | +1.2 | -$0.01 |
| Qwen/Qwen3-1.7B | stage4_finale_eaor_dpo_xg | compact_rubric | prev:direct_rl_v2 | +1.000 | +0.896 | +0.989 | +0.974 | +0.876 | +0.936 | +0.859 | -0.996 | +0.780 | -1595.4 | -$0.18 |
| Qwen/Qwen3-4B | stage4_finale_eaor_dpo_xg | compact_rubric | prev:stage3_eaor_r1_dpo_xg | +0.000 | -0.004 | +0.026 | +0.003 | +0.012 | +0.004 | -0.015 | -0.001 | -0.040 | -0.9 | -$0.03 |
| Qwen/Qwen3-4B | stage4_opd_r2_grpo_4b | zero_shot | prev:stage3_opd_235b_r2 | +0.024 | +0.144 | +0.035 | +0.030 | +0.044 | +0.016 | +0.036 | -0.014 | +0.060 | -25.4 | -$0.01 |
| Qwen/Qwen3-8B | ext_rl_v2__ext-rl-finale-8b-ckpt200 | compact_rubric | prev:stage4_finale_eaor_dpo_ug | +0.000 | +0.012 | -0.011 | +0.002 | -0.012 | +0.000 | +0.001 | -0.006 | +0.000 | +6318.0 | +$0.25 |
| Qwen/Qwen3-1.7B | wave1_sft__qwen3-1.7b-wave1-sft | compact_checklist | prev:stage4_finale_eaor_dpo_xg (compact_rubric) | +0.000 | +0.024 | -0.004 | +0.004 | -0.020 | +0.016 | +0.065 | +0.005 | +0.160 | +12201.0 | +$0.50 |
| Qwen/Qwen3-4B | wave1_sft__qwen3-4b-wave1-sft | compact_checklist | prev:stage4_opd_r2_grpo_4b (zero_shot) | +0.000 | +0.200 | +0.365 | +0.013 | +0.228 | +0.128 | +0.218 | +0.001 | +0.520 | +14899.4 | +$0.51 |
| Qwen/Qwen3-8B | wave1_sft__qwen3-8b-wave1-sft-greedy | compact_checklist | prev:ext_rl_v2__ext-rl-finale-8b-ckpt200 (compact_rubric) | +0.000 | +0.056 | +0.040 | +0.009 | +0.024 | +0.020 | +0.045 | -0.002 | +0.080 | +9963.8 | +$0.41 |
| Qwen/Qwen3.5-2B | wave1_sft__qwen3.5-2b-wave1-sft | compact_checklist | prev:baseline (compact_rubric) | +0.040 | +0.500 | +0.580 | +0.157 | +0.344 | +0.256 | +0.260 | -0.065 | +0.780 | +8732.8 | +$0.23 |
| Qwen/Qwen3.5-4B | wave1_sft__qwen3.5-4b-wave1-sft | compact_checklist | prev:baseline (compact_rubric) | +0.000 | +0.268 | +0.169 | +0.041 | +0.248 | +0.124 | +0.239 | -0.080 | +0.580 | +15838.1 | +$0.56 |
| Qwen/Qwen3-1.7B | o2_rl__o2-cds-po-cctpo-1.7b | compact_checklist | prev:wave1_sft__qwen3-1.7b-wave1-sft | +0.000 | +0.016 | +0.000 | +0.006 | +0.008 | +0.008 | +0.018 | -0.002 | +0.000 | -2.3 | +$0.02 |
| Qwen/Qwen3-4B | o2_rl__o2-cds-po-cctpo-4b | compact_checklist | prev:wave1_sft__qwen3-4b-wave1-sft | +0.000 | +0.004 | +0.000 | +0.002 | +0.004 | +0.000 | -0.005 | -0.002 | -0.020 | -297.2 | +$0.02 |
| Qwen/Qwen3-8B | o2_rl__o2-cds-po-cctpo-8b | compact_checklist | prev:wave1_sft__qwen3-8b-wave1-sft-greedy | +0.000 | +0.008 | -0.004 | +0.000 | +0.008 | +0.000 | +0.000 | +0.001 | +0.000 | -413.8 | -$0.02 |
| Qwen/Qwen3.5-2B | o2_rl__o2-cds-po-cctpo-qwen35-2b | compact_checklist | prev:wave1_sft__qwen3.5-2b-wave1-sft | +0.000 | +0.008 | +0.000 | +0.000 | +0.008 | +0.000 | -0.004 | +0.002 | +0.000 | +384.6 | +$0.02 |
| Qwen/Qwen3.5-4B | o2_rl__o2-cds-po-cctpo-qwen35-4b | compact_checklist | prev:wave1_sft__qwen3.5-4b-wave1-sft | +0.000 | -0.008 | -0.021 | +0.000 | -0.008 | -0.008 | -0.004 | -0.001 | -0.020 | -37.9 | +$0.01 |
| Qwen/Qwen3-1.7B | o2_rl_swa__o2-1.7b-swa | compact_checklist | prev:o2_rl__o2-cds-po-cctpo-1.7b | +0.000 | -0.004 | +0.000 | +0.000 | -0.004 | +0.008 | -0.002 | +0.001 | +0.000 | -202.5 | -$0.02 |
| Qwen/Qwen3-4B | o2_rl_swa__o2-4b-swa | compact_checklist | prev:o2_rl__o2-cds-po-cctpo-4b | +0.000 | +0.000 | +0.000 | +0.000 | +0.004 | +0.000 | +0.000 | -0.001 | +0.000 | -421.0 | -$0.01 |
| Qwen/Qwen3-8B | o2_rl_swa__o2-8b-swa | compact_checklist | prev:o2_rl__o2-cds-po-cctpo-8b | +0.000 | -0.004 | +0.004 | -0.001 | -0.008 | -0.004 | -0.004 | -0.001 | -0.020 | +558.7 | +$0.07 |
| Qwen/Qwen3-4B | eaor_dpo_r2__eaor-dpo-r2-4b | compact_checklist | prev:o2_rl_swa__o2-4b-swa | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.002 | +0.001 | +0.000 | +323.1 | +$0.02 |
| Qwen/Qwen3-8B | eaor_dpo_r2__eaor-dpo-r2-8b | compact_checklist | prev:o2_rl_swa__o2-8b-swa | +0.000 | +0.004 | -0.004 | +0.001 | +0.008 | +0.004 | +0.004 | +0.002 | +0.020 | -195.5 | +$0.00 |
| Qwen/Qwen3-4B | w2_o2p2__w2-o2p2-4b | compact_checklist | prev:eaor_dpo_r2__eaor-dpo-r2-4b | +0.000 | +0.008 | +0.000 | -0.001 | -0.004 | +0.000 | +0.000 | +0.000 | +0.000 | -320.6 | -$0.05 |
| Qwen/Qwen3-8B | w2_o2p2__w2-o2p2-8b | compact_checklist | prev:eaor_dpo_r2__eaor-dpo-r2-8b | +0.000 | -0.004 | +0.004 | +0.000 | -0.004 | -0.004 | +0.000 | -0.001 | +0.000 | +10.0 | -$0.03 |
| Qwen/Qwen3.5-4B | w2_soup__w2-qwen35-4b-sft-o2-a50 | compact_checklist | prev:o2_rl__o2-cds-po-cctpo-qwen35-4b | +0.000 | +0.004 | +0.011 | +0.000 | +0.004 | +0.004 | +0.002 | +0.001 | +0.020 | -0.2 | +$0.03 |
| Qwen/Qwen3-4B | w2_soup__w2-soup-4b-a50 | compact_checklist | prev:w2_o2p2__w2-o2p2-4b | +0.000 | -0.004 | +0.000 | +0.001 | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +191.0 | +$0.05 |
| Qwen/Qwen3-8B | w2_soup__w2-soup-8b-a50 | compact_checklist | prev:w2_o2p2__w2-o2p2-8b | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | +0.004 | +0.000 | -0.001 | +0.000 | -428.9 | -$0.06 |

*`vs_ref`: compares each run against the prior stage for the same `model_id` lineage (`(model_id, prompt_mode)` first, then prior stage of the same `model_id`, or `baseline`). Single-stage models show `baseline (ref)` with `—` deltas instead of cross-model subtraction. Columns marked `(↓)` improve when deltas are negative.*
