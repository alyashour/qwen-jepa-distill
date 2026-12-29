# Experiment Summary

## Full-Dataset Comparison (`Qwen3-0.6B`, `best` Checkpoints)

| Benchmark | Examples | Standard KD | Predictive Latent Distillation (PLD) | Delta | Format Rate (KD / PLD) | Speed (tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GSM8K (ID)** | 1,319 | 47.23% (623) | **52.99%** (699) | **+5.76 pts** (+76) | 91.0% / 90.5% | 1825 |
| **SVAMP (OOD)** | 300 | 51.33% (154) | **60.33%** (181) | **+9.00 pts** (+27) | 94.0% / 96.7% | 2077 |
| **ASDiv (OOD)** | 2,249 | 61.85% (1391) | **66.21%** (1489) | **+4.36 pts** (+98) | 94.8% / 94.9% | 2140 |
| **Overall (Micro / Macro)** | **3,868** | **56.05% / 53.47%** | **61.25% / 59.84%** | **+5.20 / +6.37 pts** (+201) | — | — |

## Qwen3-0.6B & Teacher Evaluations

| Run / File | Dataset | N | Rerank N | Accuracy (%) | Format Rate (%) | Tok/s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `full_iter4_qwen06b_kd_best_asdiv` | asdiv | 2249 | 1 | 61.85% | 94.8% | 2145.4 |
| `full_iter4_qwen06b_kd_best_gsm8k` | gsm8k | 1319 | 1 | 47.23% | 91.0% | 1825.3 |
| `full_iter4_qwen06b_kd_best_svamp` | svamp | 300 | 1 | 51.33% | 94.0% | 2085.7 |
| `full_iter5_qwen06b_teacher_jepa_best_asdiv` | asdiv | 2249 | 1 | 66.21% | 94.9% | 2140.1 |
| `full_iter5_qwen06b_teacher_jepa_best_gsm8k` | gsm8k | 1319 | 1 | 52.99% | 90.5% | 1825.1 |
| `full_iter5_qwen06b_teacher_jepa_best_svamp` | svamp | 300 | 1 | 60.33% | 96.7% | 2076.7 |
| `full_iter6_qwen06b_pld_mean_best_asdiv` | asdiv | 2249 | 1 | 63.58% | 94.4% | 2145.3 |
| `full_iter6_qwen06b_pld_mean_best_gsm8k` | gsm8k | 1319 | 1 | 52.24% | 89.8% | 1825.4 |
| `full_iter6_qwen06b_pld_mean_best_svamp` | svamp | 300 | 1 | 55.00% | 95.7% | 2083.3 |
| `iter4_qwen06b_jepa_best_asdiv` | asdiv | 250 | 1 | 60.40% | 96.4% | 1523.9 |
| `iter4_qwen06b_jepa_best_gsm8k` | gsm8k | 250 | 1 | 45.20% | 94.8% | 1411.5 |
| `iter4_qwen06b_jepa_best_svamp` | svamp | 250 | 1 | 54.80% | 95.2% | 1541.3 |
| `iter4_qwen06b_jepa_last_asdiv` | asdiv | 250 | 1 | 54.80% | 95.6% | 1525.1 |
| `iter4_qwen06b_jepa_last_gsm8k` | gsm8k | 250 | 1 | 48.00% | 90.0% | 1405.0 |
| `iter4_qwen06b_jepa_last_svamp` | svamp | 250 | 1 | 54.40% | 95.2% | 1542.5 |
| `iter4_qwen06b_kd_best_asdiv` | asdiv | 250 | 1 | 63.20% | 95.2% | 1524.3 |
| `iter4_qwen06b_kd_best_gsm8k` | gsm8k | 250 | 1 | 46.40% | 90.4% | 1410.2 |
| `iter4_qwen06b_kd_best_svamp` | svamp | 250 | 1 | 52.00% | 93.6% | 1546.2 |
| `iter4_qwen06b_kd_last_asdiv` | asdiv | 250 | 1 | 61.20% | 94.8% | 1521.0 |
| `iter4_qwen06b_kd_last_gsm8k` | gsm8k | 250 | 1 | 46.00% | 92.8% | 1407.9 |
| `iter4_qwen06b_kd_last_svamp` | svamp | 250 | 1 | 51.20% | 94.0% | 1538.9 |
| `iter5_qwen06b_teacher_jepa_best_asdiv` | asdiv | 250 | 1 | 68.40% | 95.6% | 1525.5 |
| `iter5_qwen06b_teacher_jepa_best_gsm8k` | gsm8k | 250 | 1 | 54.00% | 92.4% | 1406.2 |
| `iter5_qwen06b_teacher_jepa_best_svamp` | svamp | 250 | 1 | 58.40% | 96.8% | 1543.6 |
| `iter5_qwen06b_teacher_jepa_last_asdiv` | asdiv | 250 | 1 | 66.40% | 93.2% | 1518.4 |
| `iter5_qwen06b_teacher_jepa_last_gsm8k` | gsm8k | 250 | 1 | 53.60% | 92.4% | 1406.6 |
| `iter5_qwen06b_teacher_jepa_last_svamp` | svamp | 250 | 1 | 58.00% | 94.4% | 1545.7 |
| `iter6_qwen06b_pld_mean_best_asdiv` | asdiv | 250 | 1 | 64.80% | 95.2% | 2045.0 |
| `iter6_qwen06b_pld_mean_best_gsm8k` | gsm8k | 250 | 1 | 48.80% | 89.6% | 1818.8 |
| `iter6_qwen06b_pld_mean_best_svamp` | svamp | 250 | 1 | 53.60% | 95.6% | 2109.3 |
| `iter6_qwen06b_pld_mean_last_asdiv` | asdiv | 250 | 1 | 66.40% | 94.8% | 2039.5 |
| `iter6_qwen06b_pld_mean_last_gsm8k` | gsm8k | 250 | 1 | 53.20% | 88.4% | 1815.4 |
| `iter6_qwen06b_pld_mean_last_svamp` | svamp | 250 | 1 | 55.60% | 96.4% | 2102.7 |
| `qwen06b_init_asdiv` | asdiv | 250 | 1 | 31.20% | 63.6% | 1524.2 |
| `qwen06b_init_gsm8k` | gsm8k | 250 | 1 | 10.80% | 50.0% | 1411.7 |
| `qwen06b_init_svamp` | svamp | 250 | 1 | 19.60% | 65.2% | 1543.6 |
| `teacher_asdiv` | asdiv | 250 | 1 | 84.80% | 89.6% | 152.1 |
| `teacher_gsm8k` | gsm8k | 250 | 1 | 70.40% | 74.0% | 152.6 |
| `teacher_svamp` | svamp | 250 | 1 | 78.00% | 80.4% | 153.4 |
