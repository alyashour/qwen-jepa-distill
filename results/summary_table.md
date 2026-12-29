# Experiment Summary

## Full-Dataset Comparison (`Qwen3-0.6B`, `best` Checkpoints)

| Benchmark | Examples | Standard KD | Predictive Latent Distillation (PLD) | Delta | Format Rate (KD / PLD) | Speed (tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **GSM8K (ID)** | 1,319 | 47.23% (623) | **52.99%** (699) | **+5.76 pts** (+76) | 91.0% / 90.5% | 1825 |
| **SVAMP (OOD)** | 300 | 51.33% (154) | **60.33%** (181) | **+9.00 pts** (+27) | 94.0% / 96.7% | 2077 |
| **ASDiv (OOD)** | 2,249 | 61.85% (1391) | **66.21%** (1489) | **+4.36 pts** (+98) | 94.8% / 94.9% | 2140 |
| **Overall (Micro / Macro)** | **3,868** | **56.05% / 53.47%** | **61.25% / 59.84%** | **+5.20 / +6.37 pts** (+201) | — | — |

## All Recorded Evaluations

| Run / File | Dataset | N | Rerank N | Accuracy (%) | Format Rate (%) | Tok/s |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `full_iter4_qwen06b_kd_best_asdiv` | asdiv | 2249 | 1 | 61.85% | 94.8% | 2145.4 |
| `full_iter4_qwen06b_kd_best_gsm8k` | gsm8k | 1319 | 1 | 47.23% | 91.0% | 1825.3 |
| `full_iter4_qwen06b_kd_best_svamp` | svamp | 300 | 1 | 51.33% | 94.0% | 2085.7 |
| `full_iter5_qwen06b_teacher_jepa_best_asdiv` | asdiv | 2249 | 1 | 66.21% | 94.9% | 2140.1 |
| `full_iter5_qwen06b_teacher_jepa_best_gsm8k` | gsm8k | 1319 | 1 | 52.99% | 90.5% | 1825.1 |
| `full_iter5_qwen06b_teacher_jepa_best_svamp` | svamp | 300 | 1 | 60.33% | 96.7% | 2076.7 |
| `iter2_jepa_10ep_best_asdiv` | asdiv | 250 | 1 | 16.40% | 78.8% | 2722.5 |
| `iter2_jepa_10ep_best_gsm8k` | gsm8k | 250 | 1 | 6.40% | 64.4% | 2635.4 |
| `iter2_jepa_10ep_best_svamp` | svamp | 250 | 1 | 10.40% | 81.6% | 2840.5 |
| `iter2_jepa_10ep_last_asdiv` | asdiv | 250 | 1 | 14.00% | 87.6% | 2529.6 |
| `iter2_jepa_10ep_last_gsm8k` | gsm8k | 250 | 1 | 8.00% | 72.8% | 2278.0 |
| `iter2_jepa_10ep_last_svamp` | svamp | 250 | 1 | 11.20% | 91.2% | 2544.6 |
| `iter2_kd_10ep_best_asdiv` | asdiv | 250 | 1 | 10.80% | 80.4% | 3026.0 |
| `iter2_kd_10ep_best_gsm8k` | gsm8k | 250 | 1 | 8.00% | 64.8% | 2831.6 |
| `iter2_kd_10ep_best_svamp` | svamp | 250 | 1 | 14.00% | 73.2% | 3061.8 |
| `iter2_kd_10ep_last_asdiv` | asdiv | 250 | 1 | 11.60% | 78.4% | 2913.7 |
| `iter2_kd_10ep_last_gsm8k` | gsm8k | 250 | 1 | 8.80% | 66.4% | 2811.2 |
| `iter2_kd_10ep_last_svamp` | svamp | 250 | 1 | 14.40% | 80.8% | 3046.0 |
| `iter3_jepa_infonce_10ep_best_asdiv` | asdiv | 250 | 1 | 10.40% | 67.6% | 3039.9 |
| `iter3_jepa_infonce_10ep_best_gsm8k` | gsm8k | 250 | 1 | 4.00% | 57.2% | 2843.1 |
| `iter3_jepa_infonce_10ep_best_svamp` | svamp | 250 | 1 | 9.60% | 64.4% | 3073.6 |
| `iter3_jepa_infonce_10ep_last_asdiv` | asdiv | 250 | 1 | 7.20% | 79.6% | 3038.6 |
| `iter3_jepa_infonce_10ep_last_gsm8k` | gsm8k | 250 | 1 | 6.80% | 70.4% | 2842.2 |
| `iter3_jepa_infonce_10ep_last_svamp` | svamp | 250 | 1 | 12.80% | 78.4% | 3074.1 |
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
| `jepa_100pct_asdiv` | asdiv | 250 | 1 | 5.20% | 52.4% | 1639.2 |
| `jepa_100pct_gsm8k` | gsm8k | 250 | 1 | 2.40% | 38.0% | 1578.0 |
| `jepa_100pct_rerank4_gsm8k` | gsm8k | 50 | 4 | 2.00% | 78.0% | 840.8 |
| `jepa_100pct_svamp` | svamp | 250 | 1 | 4.00% | 56.0% | 1635.0 |
| `jepa_10pct_asdiv` | asdiv | 250 | 1 | 2.80% | 19.2% | 1554.1 |
| `jepa_10pct_gsm8k` | gsm8k | 250 | 1 | 2.00% | 15.6% | 1488.5 |
| `jepa_10pct_svamp` | svamp | 250 | 1 | 1.60% | 12.8% | 1552.1 |
| `jepa_25pct_asdiv` | asdiv | 250 | 1 | 2.40% | 42.4% | 1640.6 |
| `jepa_25pct_gsm8k` | gsm8k | 250 | 1 | 2.40% | 33.6% | 1581.7 |
| `jepa_25pct_svamp` | svamp | 250 | 1 | 1.20% | 45.6% | 1634.7 |
| `jepa_50pct_asdiv` | asdiv | 250 | 1 | 3.60% | 36.0% | 1641.2 |
| `jepa_50pct_gsm8k` | gsm8k | 250 | 1 | 2.00% | 22.0% | 1582.3 |
| `jepa_50pct_svamp` | svamp | 250 | 1 | 4.00% | 46.8% | 1635.4 |
| `kd_100pct_asdiv` | asdiv | 250 | 1 | 6.00% | 60.8% | 1639.3 |
| `kd_100pct_gsm8k` | gsm8k | 250 | 1 | 3.20% | 34.8% | 1586.0 |
| `kd_100pct_svamp` | svamp | 250 | 1 | 4.80% | 61.6% | 1638.1 |
| `kd_10pct_asdiv` | asdiv | 250 | 1 | 3.20% | 21.6% | 1173.2 |
| `kd_10pct_gsm8k` | gsm8k | 250 | 1 | 2.00% | 14.4% | 1144.3 |
| `kd_10pct_svamp` | svamp | 250 | 1 | 2.00% | 12.8% | 1176.2 |
| `kd_25pct_asdiv` | asdiv | 250 | 1 | 2.40% | 50.4% | 1636.1 |
| `kd_25pct_gsm8k` | gsm8k | 250 | 1 | 2.00% | 30.0% | 1586.0 |
| `kd_25pct_svamp` | svamp | 250 | 1 | 2.00% | 58.8% | 1632.2 |
| `kd_50pct_asdiv` | asdiv | 250 | 1 | 6.00% | 43.6% | 1639.1 |
| `kd_50pct_gsm8k` | gsm8k | 250 | 1 | 2.40% | 22.8% | 1586.9 |
| `kd_50pct_svamp` | svamp | 250 | 1 | 3.20% | 52.0% | 1630.8 |
| `pruned_init_asdiv` | asdiv | 250 | 1 | 0.00% | 0.0% | 2035.3 |
| `pruned_init_gsm8k` | gsm8k | 250 | 1 | 0.40% | 0.0% | 1910.7 |
| `pruned_init_svamp` | svamp | 250 | 1 | 0.00% | 0.0% | 2048.8 |
| `qwen06b_init_asdiv` | asdiv | 250 | 1 | 31.20% | 63.6% | 1524.2 |
| `qwen06b_init_gsm8k` | gsm8k | 250 | 1 | 10.80% | 50.0% | 1411.7 |
| `qwen06b_init_svamp` | svamp | 250 | 1 | 19.60% | 65.2% | 1543.6 |
| `smoke_jepa_gsm8k` | gsm8k | 8 | 1 | 12.50% | 0.0% | 531.9 |
| `teacher_asdiv` | asdiv | 250 | 1 | 84.80% | 89.6% | 152.1 |
| `teacher_gsm8k` | gsm8k | 250 | 1 | 70.40% | 74.0% | 152.6 |
| `teacher_svamp` | svamp | 250 | 1 | 78.00% | 80.4% | 153.4 |
