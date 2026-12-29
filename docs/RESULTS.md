# Results: Standard KD vs. Self-Target LLM-JEPA vs. Predictive Latent Distillation

All experiments below distill `unsloth/Qwen3-4B-bnb-4bit` into `Qwen/Qwen3-0.6B` (596M parameters) on a single 8 GB NVIDIA RTX 5060 using the offline Top-64 teacher cache (`7,473` GSM8K training problems, 95/5 train/val split).

Every student run shares the same optimization setup: 4 epochs, `batch_size=1`, `grad_accum_steps=16` (effective batch size 16), `lr=5e-5` with 5% warmup and cosine decay, `kd_alpha=0.5`, `temperature=2.0`, `kl_type=reverse`, `seed=42`, and `AdamW8bit`. At inference time, all three students are identical `Qwen3-0.6B` checkpoints with zero extra parameters.

## 1. Full-Dataset Comparison (3,868 Test Problems)

Evaluated with greedy decoding (`batch_size=32`) on the full test splits using each run's best validation-CE checkpoint (Epoch 3):

| Benchmark | Split | Examples | Standard KD | PLD Mean Non-`<eos>` (Iter 6) | **PLD Centered `<eos>` (Iter 5)** | Speed (tok/s) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **GSM8K** | In-distribution | 1,319 | 47.23% (623) | 52.24% (689) | **52.99%** (699) | 1,825 |
| **SVAMP** | OOD | 300 | 51.33% (154) | 55.00% (165) | **60.33%** (181) | 2,077 |
| **ASDiv** | OOD | 2,249 | 61.85% (1,391) | 63.58% (1,430) | **66.21%** (1,489) | 2,140 |
| **Overall (Micro / Macro)** | | **3,868** | **56.05% / 53.47%** | **59.05% / 56.94%** | **61.25% / 59.84%** | |

Both PLD variants beat Standard KD on every benchmark. Centered `<eos>` PLD beat mean-pooled non-`<eos>` PLD across the board as well, even though mean-pooled PLD achieved lower validation KL (`0.5866` vs `0.5918`) and slightly higher question-embedding Linear CKA (`0.6598` vs `0.6547`). Because mean-pooling averages early solution tokens alongside the final answer, it is easier to match from surface cues in the question. Centered `<eos>` sits right after the final answer at the end of the reasoning chain, so predicting it pushes the student to anticipate the completed reasoning outcome rather than early phrasing.

![Full-Dataset Comparison](../results/plots/full_dataset_comparison.png)

## 2. 4-Way Progression on 250-Sample Dev Splits

| Model (`Qwen3-0.6B` unless noted) | Best Val CE | Val KL (`best`) | GSM8K | SVAMP | ASDiv | 3-DS Mean | Probe $R^2$ (Ans Mag) | Linear CKA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B` Teacher (4-bit) | — | — | 70.4% | 78.0% | 84.8% | 77.7% | — | 1.0000 |
| Zero-Shot `Qwen3-0.6B` Init | — | — | 10.8% | 19.6% | 31.2% | 20.5% | -0.209 | 0.3376 |
| Standard KD (`best`) | 0.7672 | 0.5973 | 46.4% | 52.0% | 63.2% | 53.9% | -0.254 | 0.6548 |
| Self-Target LLM-JEPA (`best`) | **0.7643** | 0.5970 | 45.2% | 54.8% | 60.4% | 53.5% | -0.120 | 0.6526 |
| **PLD (`best`, ep 3)** | 0.7665 | **0.5918** | **54.0%** | **58.4%** | **68.4%** | **60.3%** | **+0.021** | 0.6547 |
| **PLD (`last`, ep 4)** | 0.7675 | 0.5939 | **53.6%** | **58.0%** | **66.4%** | **59.3%** | **+0.057** | 0.6523 |

Self-target LLM-JEPA matched Standard KD on average accuracy (53.5% vs 53.9%). Having a 0.6B student predict its own View-2 hidden states runs into the student's own representation ceiling. Switching the target to a frozen `Qwen3-4B` embedding removes that ceiling and cuts training time by 35% (41.7 min vs 64.4 min at 5.14 GB peak VRAM) because the student View-2 pass is gone.

![Qwen3-0.6B Ablation Overview](../results/plots/qwen06b_ablation_overview.png)

## 3. Why Mean-Centering Was Required

Raw `teacher_s_emb` vectors come from `Qwen3-4B`'s final `<eos>` hidden state (`last_hidden[-1]`). Across unrelated math problems, those raw vectors already have `0.966` pairwise cosine similarity. In an initial uncentered run, the bias-free projection head (`1024 -> 2560`) collapsed straight onto the shared mean direction by step 214 (`pred_off_diag_sim = 0.9990`, `jepa_cos_sim = 0.984`, `jepa_loss = 0.016`).

Subtracting the training-set mean vector (`jepa_center_target: true`) dropped validation `teacher_off_diag_sim` from `0.96645` to `0.00037` while keeping ~18% of the original vector norm as problem-specific variation. Under centered targets, PLD converged cleanly without collapse:

| Epoch | Step | `val ce` | `val kl` | `val jepa_cos_sim` | `val pred_off_diag_sim` | `val teacher_off_diag_sim` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 444 | 0.82362 | 0.71174 | 0.21050 | 0.10042 | 0.00037 |
| 2 | 888 | 0.77659 | 0.62026 | 0.33028 | 0.05312 | 0.00037 |
| 3 (`best`) | 1,332 | **0.76651** | **0.59180** | 0.36363 | 0.03261 | 0.00037 |
| 4 (`last`) | 1,776 | 0.76748 | 0.59387 | **0.36545** | **0.01661** | 0.00037 |

![Validation Dynamics and PLD Latent Health](../results/plots/qwen06b_val_dynamics.png)

## 4. Representation Probes

Frozen question embeddings from PLD are the only checkpoints that beat a mean-prediction baseline (`R² > 0`) on held-out answer-magnitude regression (`+0.021` on `best`, `+0.057` on `last`, vs `-0.254` for Standard KD and `-0.120` for Self-Target JEPA). Uncentered question-embedding Linear CKA stays flat around `0.655` across all distilled `Qwen3-0.6B` runs.

![Representation Probes](../results/plots/representation_probes.png)

## 5. Caveats & Next Steps

- Results above are from a single seed (`seed=42`). Repeating with a second seed will pin down run-to-run variance.
- Centered `<eos>` outperformed mean-pooled non-`<eos>`, suggesting that **final-state** teacher representations (post-reasoning summary) are a stronger distillation target than averaging over the full solution trajectory. Testing the final-answer token span (`#### <answer>`) or tuning `jepa_weight` are natural next ablations.
