# Zorbe KYC Adjudication Benchmark Report

- **Eval file:** `data/eval_hard/eval_hard_cases.jsonl` (N = 240)
- **Baseline stage:** `baseline`

## Table 1 — Model Comparison

| model | stage | prompt_mode | N | schema_valid | decision_acc | screening_macro_f1 | field_macro_acc | per-field acc (N/D/Doc/E/A) | risk_exact | risk_±1 | actions_recall | unsupported_claims | adv_esc | p50_ms | p95_ms | $/1k | params |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen/Qwen3.5-2B | baseline | compact_rubric | 240 | 0.900 | 0.263 | 0.194 | 0.682 | N:0.89 D:0.05 Doc:0.86 E:0.85 A:0.75 | 0.467 | 0.633 | 0.687 | 0.230 | 0.116 | 4844.3 | 12595.3 | $0.99 | 2B |
| Qwen/Qwen3.5-4B | baseline | compact_rubric | 240 | 1.000 | 0.396 | 0.403 | 0.912 | N:0.97 D:0.79 Doc:0.96 E:0.92 A:0.93 | 0.450 | 0.692 | 0.679 | 0.108 | 0.512 | 4195.5 | 6820.2 | $1.01 | 4B |
| Qwen/Qwen3.5-9B | baseline | best_prompt | 240 | 1.000 | 0.479 | 0.517 | 0.860 | N:0.96 D:0.63 Doc:0.88 E:0.94 A:0.89 | 0.546 | 0.746 | 0.824 | 0.069 | 0.814 | 342.9 | 342.9 | $3.29 | 9B |
| claude-opus-5-6 | baseline | best_prompt | 240 | 1.000 | 0.833 | 0.816 | 0.993 | N:1.00 D:0.99 Doc:0.98 E:0.99 A:1.00 | 0.838 | 0.933 | 0.988 | 0.010 | 0.884 | 18508.5 | 24534.9 | $119.41 | Prop. |
| gpt-6.3-astra | baseline | best_prompt | 240 | 1.000 | 0.808 | 0.810 | 0.987 | N:1.00 D:0.99 Doc:0.97 E:0.97 A:1.00 | 0.825 | 0.917 | 0.992 | 0.007 | 0.907 | 13153.9 | 16813.7 | $98.60 | Prop. |
| Qwen/Qwen3-1.7B | stage4_aligned_grpo_1_7b_xgrammar | compact_rubric | 240 | 1.000 | 0.529 | 0.589 | 0.905 | N:0.99 D:0.88 Doc:0.93 E:0.93 A:0.79 | 0.600 | 0.783 | 0.663 | 0.015 | 0.465 | 117.1 | 117.1 | $0.80 | 1.7B |
| Qwen/Qwen3-4B | stage4_aligned_grpo_4b_xgrammar | compact_rubric | 240 | 1.000 | 0.683 | 0.836 | 0.952 | N:0.98 D:0.97 Doc:0.96 E:0.94 A:0.91 | 0.662 | 0.842 | 0.762 | 0.010 | 0.372 | 132.9 | 132.9 | $0.51 | 4B |
| Qwen/Qwen3-8B | stage4_aligned_grpo_8b_lora_xgrammar | compact_rubric | 240 | 1.000 | 0.750 | 0.878 | 0.954 | N:0.98 D:0.97 Doc:0.96 E:0.94 A:0.92 | 0.675 | 0.867 | 0.806 | 0.012 | 0.535 | 216.1 | 216.1 | $1.13 | 8B |
| Qwen/Qwen3-8B | stage4_finale_eaor_dpo_ug | compact_rubric | 240 | 1.000 | 0.762 | 0.890 | 0.951 | N:0.98 D:0.97 Doc:0.96 E:0.93 A:0.92 | 0.679 | 0.867 | 0.808 | 0.006 | 0.558 | 150.2 | 150.2 | $0.57 | 8B |
| Qwen/Qwen3-8B | ext_rl_v2__ext-rl-finale-8b-ckpt200 | compact_rubric | 240 | 1.000 | 0.812 | 0.884 | 0.957 | N:0.98 D:0.98 Doc:0.96 E:0.94 A:0.92 | 0.708 | 0.896 | 0.830 | 0.003 | 0.674 | 8324.4 | 11184.2 | $0.82 | 8B |
| Qwen/Qwen3-1.7B | wave1_sft__qwen3-1.7b-wave1-sft | compact_checklist | 240 | 0.988 | 0.738 | 0.828 | 0.929 | N:0.98 D:0.87 Doc:0.97 E:0.95 A:0.88 | 0.725 | 0.887 | 0.821 | 0.010 | 0.791 | 14775.7 | 20169.9 | $1.12 | 1.7B |
| Qwen/Qwen3-4B | wave1_sft__qwen3-4b-wave1-sft | compact_checklist | 240 | 1.000 | 0.929 | 0.929 | 0.985 | N:1.00 D:1.00 Doc:0.97 E:0.97 A:0.99 | 0.921 | 0.971 | 0.922 | 0.007 | 0.791 | 17002.6 | 22044.7 | $1.18 | 4B |
| Qwen/Qwen3-8B | wave1_sft__qwen3-8b-wave1-sft-greedy | compact_checklist | 240 | 1.000 | 0.896 | 0.980 | 0.984 | N:0.99 D:1.00 Doc:0.98 E:1.00 A:0.96 | 0.879 | 0.958 | 0.916 | 0.005 | 0.814 | 18022.3 | 24174.5 | $1.23 | 8B |
| Qwen/Qwen3.5-2B | wave1_sft__qwen3.5-2b-wave1-sft | compact_checklist | 240 | 1.000 | 0.787 | 0.865 | 0.956 | N:1.00 D:0.92 Doc:0.97 E:0.99 A:0.90 | 0.821 | 0.912 | 0.891 | 0.018 | 0.721 | 15836.2 | 19449.2 | $1.43 | 2B |
| Qwen/Qwen3.5-4B | wave1_sft__qwen3.5-4b-wave1-sft | compact_checklist | 240 | 1.000 | 0.887 | 0.923 | 0.982 | N:1.00 D:0.98 Doc:0.97 E:0.98 A:0.97 | 0.875 | 0.942 | 0.895 | 0.005 | 0.791 | 17715.1 | 24001.7 | $1.52 | 4B |
| Qwen/Qwen3-1.7B | o2_rl__o2-cds-po-cctpo-1.7b | compact_checklist | 240 | 1.000 | 0.729 | 0.832 | 0.937 | N:0.99 D:0.86 Doc:0.97 E:0.98 A:0.88 | 0.721 | 0.896 | 0.826 | 0.013 | 0.767 | 15366.2 | 19228.7 | $1.07 | 1.7B |
| Qwen/Qwen3-4B | o2_rl__o2-cds-po-cctpo-4b | compact_checklist | 240 | 1.000 | 0.929 | 0.940 | 0.990 | N:1.00 D:1.00 Doc:0.97 E:1.00 A:0.98 | 0.921 | 0.967 | 0.925 | 0.006 | 0.767 | 16354.3 | 21297.6 | $1.15 | 4B |
| Qwen/Qwen3-8B | o2_rl__o2-cds-po-cctpo-8b | compact_checklist | 240 | 1.000 | 0.896 | 0.977 | 0.987 | N:0.99 D:0.99 Doc:0.98 E:1.00 A:0.97 | 0.887 | 0.958 | 0.916 | 0.009 | 0.767 | 18891.2 | 25454.1 | $1.31 | 8B |
| Qwen/Qwen3.5-2B | o2_rl__o2-cds-po-cctpo-qwen35-2b | compact_checklist | 240 | 1.000 | 0.783 | 0.847 | 0.968 | N:1.00 D:0.93 Doc:0.97 E:1.00 A:0.94 | 0.829 | 0.908 | 0.879 | 0.015 | 0.721 | 14058.3 | 17762.7 | $1.26 | 2B |
| Qwen/Qwen3.5-4B | o2_rl__o2-cds-po-cctpo-qwen35-4b | compact_checklist | 240 | 1.000 | 0.900 | 0.947 | 0.982 | N:0.99 D:0.98 Doc:0.98 E:0.98 A:0.97 | 0.887 | 0.950 | 0.893 | 0.007 | 0.791 | 16116.8 | 22088.9 | $1.43 | 4B |
| Qwen/Qwen3-1.7B | o2_rl_swa__o2-1.7b-swa | compact_checklist | 240 | 1.000 | 0.733 | 0.845 | 0.936 | N:0.99 D:0.86 Doc:0.97 E:0.98 A:0.88 | 0.729 | 0.900 | 0.833 | 0.013 | 0.767 | 15236.7 | 19316.0 | $1.08 | 1.7B |
| Qwen/Qwen3-4B | o2_rl_swa__o2-4b-swa | compact_checklist | 240 | 1.000 | 0.925 | 0.940 | 0.989 | N:1.00 D:1.00 Doc:0.97 E:0.99 A:0.98 | 0.917 | 0.967 | 0.921 | 0.008 | 0.767 | 18071.6 | 23362.5 | $1.29 | 4B |
| Qwen/Qwen3-8B | o2_rl_swa__o2-8b-swa | compact_checklist | 240 | 1.000 | 0.892 | 0.977 | 0.985 | N:0.99 D:1.00 Doc:0.98 E:1.00 A:0.96 | 0.883 | 0.963 | 0.907 | 0.007 | 0.767 | 18095.3 | 24109.7 | $1.26 | 8B |
| Qwen/Qwen3-4B | eaor_dpo_r2__eaor-dpo-r2-4b | compact_checklist | 240 | 1.000 | 0.925 | 0.937 | 0.991 | N:1.00 D:1.00 Doc:0.98 E:1.00 A:0.98 | 0.921 | 0.967 | 0.927 | 0.007 | 0.791 | 16822.1 | 21731.7 | $1.16 | 4B |
| Qwen/Qwen3-8B | eaor_dpo_r2__eaor-dpo-r2-8b | compact_checklist | 240 | 1.000 | 0.896 | 0.967 | 0.986 | N:0.99 D:1.00 Doc:0.98 E:1.00 A:0.97 | 0.892 | 0.963 | 0.910 | 0.008 | 0.767 | 19835.4 | 25931.9 | $1.38 | 8B |
| Qwen/Qwen3-4B | w2_o2p2__w2-o2p2-4b | compact_checklist | 240 | 1.000 | 0.921 | 0.940 | 0.988 | N:1.00 D:1.00 Doc:0.97 E:0.99 A:0.98 | 0.912 | 0.967 | 0.922 | 0.008 | 0.767 | 16436.7 | 21465.9 | $1.15 | 4B |
| Qwen/Qwen3-8B | w2_o2p2__w2-o2p2-8b | compact_checklist | 240 | 1.000 | 0.896 | 0.974 | 0.986 | N:0.99 D:1.00 Doc:0.98 E:1.00 A:0.97 | 0.887 | 0.963 | 0.908 | 0.009 | 0.767 | 18180.3 | 24212.7 | $1.26 | 8B |
| Qwen/Qwen3.5-4B | w2_soup__w2-qwen35-4b-sft-o2-a50 | compact_checklist | 240 | 1.000 | 0.900 | 0.942 | 0.982 | N:1.00 D:0.97 Doc:0.97 E:0.98 A:0.97 | 0.892 | 0.954 | 0.897 | 0.004 | 0.791 | 16594.1 | 23267.6 | $1.46 | 4B |
| Qwen/Qwen3-4B | w2_soup__w2-soup-4b-a50 | compact_checklist | 240 | 1.000 | 0.925 | 0.937 | 0.990 | N:1.00 D:1.00 Doc:0.97 E:0.99 A:0.99 | 0.921 | 0.967 | 0.927 | 0.007 | 0.791 | 17002.1 | 22755.0 | $1.21 | 4B |
| Qwen/Qwen3-8B | w2_soup__w2-soup-8b-a50 | compact_checklist | 240 | 1.000 | 0.900 | 0.977 | 0.987 | N:0.99 D:1.00 Doc:0.98 E:1.00 A:0.97 | 0.892 | 0.963 | 0.915 | 0.007 | 0.791 | 18541.7 | 24182.9 | $1.26 | 8B |

*Per-field key: N=name, D=date_of_birth, Doc=document_number, E=expiry, A=address. Invalid-schema outputs score 0 across accuracy/recall metrics. Lower is better for `unsupported_claims`, `p50_ms`, `p95_ms`, and `$/1k`.*

## Table 2 — Pipeline Stage Deltas

| model | stage | prompt_mode | vs_ref | schema_valid | decision_acc | screening_macro_f1 | field_macro_acc | risk_exact | risk_±1 | actions_recall | unsupported_claims (↓) | adv_esc | p50_ms (↓) | $/1k (↓) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen/Qwen3.5-2B | baseline | compact_rubric | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3.5-4B | baseline | compact_rubric | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3.5-9B | baseline | best_prompt | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| claude-opus-5-6 | baseline | best_prompt | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| gpt-6.3-astra | baseline | best_prompt | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3-1.7B | stage4_aligned_grpo_1_7b_xgrammar | compact_rubric | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3-4B | stage4_aligned_grpo_4b_xgrammar | compact_rubric | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3-8B | stage4_aligned_grpo_8b_lora_xgrammar | compact_rubric | baseline (ref) | — | — | — | — | — | — | — | — | — | — | — |
| Qwen/Qwen3-8B | stage4_finale_eaor_dpo_ug | compact_rubric | prev:stage4_aligned_grpo_8b_lora_xgrammar | +0.000 | +0.012 | +0.012 | -0.003 | +0.004 | +0.000 | +0.002 | -0.006 | +0.023 | -65.8 | -$0.56 |
| Qwen/Qwen3-8B | ext_rl_v2__ext-rl-finale-8b-ckpt200 | compact_rubric | prev:stage4_finale_eaor_dpo_ug | +0.000 | +0.050 | -0.006 | +0.006 | +0.029 | +0.029 | +0.023 | -0.002 | +0.116 | +8174.2 | +$0.25 |
| Qwen/Qwen3-1.7B | wave1_sft__qwen3-1.7b-wave1-sft | compact_checklist | prev:stage4_aligned_grpo_1_7b_xgrammar (compact_rubric) | -0.012 | +0.208 | +0.239 | +0.024 | +0.125 | +0.104 | +0.158 | -0.005 | +0.326 | +14658.6 | +$0.31 |
| Qwen/Qwen3-4B | wave1_sft__qwen3-4b-wave1-sft | compact_checklist | prev:stage4_aligned_grpo_4b_xgrammar (compact_rubric) | +0.000 | +0.246 | +0.093 | +0.033 | +0.258 | +0.129 | +0.160 | -0.003 | +0.419 | +16869.7 | +$0.67 |
| Qwen/Qwen3-8B | wave1_sft__qwen3-8b-wave1-sft-greedy | compact_checklist | prev:ext_rl_v2__ext-rl-finale-8b-ckpt200 (compact_rubric) | +0.000 | +0.083 | +0.096 | +0.027 | +0.171 | +0.062 | +0.086 | +0.001 | +0.140 | +9697.9 | +$0.41 |
| Qwen/Qwen3.5-2B | wave1_sft__qwen3.5-2b-wave1-sft | compact_checklist | prev:baseline (compact_rubric) | +0.100 | +0.525 | +0.671 | +0.274 | +0.354 | +0.279 | +0.204 | -0.212 | +0.605 | +10991.8 | +$0.43 |
| Qwen/Qwen3.5-4B | wave1_sft__qwen3.5-4b-wave1-sft | compact_checklist | prev:baseline (compact_rubric) | +0.000 | +0.492 | +0.519 | +0.071 | +0.425 | +0.250 | +0.216 | -0.104 | +0.279 | +13519.6 | +$0.51 |
| Qwen/Qwen3-1.7B | o2_rl__o2-cds-po-cctpo-1.7b | compact_checklist | prev:wave1_sft__qwen3-1.7b-wave1-sft | +0.012 | -0.008 | +0.004 | +0.008 | -0.004 | +0.008 | +0.006 | +0.003 | -0.023 | +590.5 | -$0.05 |
| Qwen/Qwen3-4B | o2_rl__o2-cds-po-cctpo-4b | compact_checklist | prev:wave1_sft__qwen3-4b-wave1-sft | +0.000 | +0.000 | +0.010 | +0.005 | +0.000 | -0.004 | +0.003 | -0.001 | -0.023 | -648.3 | -$0.03 |
| Qwen/Qwen3-8B | o2_rl__o2-cds-po-cctpo-8b | compact_checklist | prev:wave1_sft__qwen3-8b-wave1-sft-greedy | +0.000 | +0.000 | -0.003 | +0.002 | +0.008 | +0.000 | +0.000 | +0.005 | -0.047 | +869.0 | +$0.08 |
| Qwen/Qwen3.5-2B | o2_rl__o2-cds-po-cctpo-qwen35-2b | compact_checklist | prev:wave1_sft__qwen3.5-2b-wave1-sft | +0.000 | -0.004 | -0.018 | +0.012 | +0.008 | -0.004 | -0.012 | -0.003 | +0.000 | -1777.8 | -$0.17 |
| Qwen/Qwen3.5-4B | o2_rl__o2-cds-po-cctpo-qwen35-4b | compact_checklist | prev:wave1_sft__qwen3.5-4b-wave1-sft | +0.000 | +0.013 | +0.024 | +0.000 | +0.012 | +0.008 | -0.002 | +0.002 | +0.000 | -1598.3 | -$0.08 |
| Qwen/Qwen3-1.7B | o2_rl_swa__o2-1.7b-swa | compact_checklist | prev:o2_rl__o2-cds-po-cctpo-1.7b | +0.000 | +0.004 | +0.013 | -0.001 | +0.008 | +0.004 | +0.006 | +0.000 | +0.000 | -129.5 | +$0.01 |
| Qwen/Qwen3-4B | o2_rl_swa__o2-4b-swa | compact_checklist | prev:o2_rl__o2-cds-po-cctpo-4b | +0.000 | -0.004 | +0.000 | -0.001 | -0.004 | +0.000 | -0.004 | +0.002 | +0.000 | +1717.4 | +$0.14 |
| Qwen/Qwen3-8B | o2_rl_swa__o2-8b-swa | compact_checklist | prev:o2_rl__o2-cds-po-cctpo-8b | +0.000 | -0.004 | +0.000 | -0.002 | -0.004 | +0.004 | -0.009 | -0.002 | +0.000 | -795.9 | -$0.05 |
| Qwen/Qwen3-4B | eaor_dpo_r2__eaor-dpo-r2-4b | compact_checklist | prev:o2_rl_swa__o2-4b-swa | +0.000 | +0.000 | -0.002 | +0.002 | +0.004 | +0.000 | +0.006 | -0.001 | +0.023 | -1249.5 | -$0.13 |
| Qwen/Qwen3-8B | eaor_dpo_r2__eaor-dpo-r2-8b | compact_checklist | prev:o2_rl_swa__o2-8b-swa | +0.000 | +0.004 | -0.010 | +0.001 | +0.008 | +0.000 | +0.003 | +0.001 | +0.000 | +1740.1 | +$0.12 |
| Qwen/Qwen3-4B | w2_o2p2__w2-o2p2-4b | compact_checklist | prev:eaor_dpo_r2__eaor-dpo-r2-4b | +0.000 | -0.004 | +0.002 | -0.003 | -0.008 | +0.000 | -0.006 | +0.001 | -0.023 | -385.4 | +$0.00 |
| Qwen/Qwen3-8B | w2_o2p2__w2-o2p2-8b | compact_checklist | prev:eaor_dpo_r2__eaor-dpo-r2-8b | +0.000 | +0.000 | +0.007 | +0.000 | -0.004 | +0.000 | -0.001 | +0.001 | +0.000 | -1655.1 | -$0.11 |
| Qwen/Qwen3.5-4B | w2_soup__w2-qwen35-4b-sft-o2-a50 | compact_checklist | prev:o2_rl__o2-cds-po-cctpo-qwen35-4b | +0.000 | +0.000 | -0.005 | -0.001 | +0.004 | +0.004 | +0.004 | -0.003 | +0.000 | +477.3 | +$0.03 |
| Qwen/Qwen3-4B | w2_soup__w2-soup-4b-a50 | compact_checklist | prev:w2_o2p2__w2-o2p2-4b | +0.000 | +0.004 | -0.002 | +0.002 | +0.008 | +0.000 | +0.006 | -0.001 | +0.023 | +565.4 | +$0.06 |
| Qwen/Qwen3-8B | w2_soup__w2-soup-8b-a50 | compact_checklist | prev:w2_o2p2__w2-o2p2-8b | +0.000 | +0.004 | +0.002 | +0.001 | +0.004 | +0.000 | +0.006 | -0.002 | +0.023 | +361.4 | +$0.00 |

*`vs_ref`: compares each run against the prior stage for the same `model_id` lineage (`(model_id, prompt_mode)` first, then prior stage of the same `model_id`, or `baseline`). Single-stage models show `baseline (ref)` with `—` deltas instead of cross-model subtraction. Columns marked `(↓)` improve when deltas are negative.*
