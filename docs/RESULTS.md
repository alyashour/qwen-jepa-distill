# Results: Standard KD vs. Self-Target LLM-JEPA vs. Predictive Latent Distillation

All experiments distill `unsloth/Qwen3-4B-bnb-4bit` into `Qwen/Qwen3-0.6B` (596M parameters) on a single 8 GB NVIDIA RTX 5060 using offline Top-64 teacher caches (`7,473` GSM8K training problems, 95/5 train/val split).

Every run shares the same optimization hyperparameters: 4 epochs, `batch_size=1`, `grad_accum_steps=16` (effective batch size 16), `lr=5e-5` with 5% warmup and cosine decay, `kd_alpha=0.5`, `temperature=2.0`, `kl_type=reverse`, `seed=42`, and `AdamW8bit`. All student checkpoints have identical inference parameters and speed.

## 1. Full-Dataset Comparison Across All Three Regimes (3,868 Test Problems)

| Regime & Model (`best` checkpoint) | GSM8K (1,319) | SVAMP (300) | ASDiv (2,249) | Overall (3,868) | Best Val CE | Val KL | Linear CKA | Probe $R^2$ (Ans Mag) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Plain-Text + Gold:** Standard KD (Iter 4) | 47.23% (623) | 51.33% (154) | 61.85% (1,391) | 56.05% (2,168) | 0.7672 | 0.5973 | 0.6548 | -0.254 |
| **Plain-Text + Gold:** PLD Mean Non-`<eos>` (Iter 6) | 52.24% (689) | 55.00% (165) | 63.58% (1,430) | 59.05% (2,284) | 0.7653 | 0.5866 | 0.6598 | -0.132 |
| **Plain-Text + Gold:** PLD Dual `[PRED]` (Iter 7A) | 52.01% (686) | 55.00% (165) | 65.27% (1,468) | 59.95% (2,319) | 0.7669 | 0.5832 | 0.6588 | -0.174 |
| **Plain-Text + Gold:** PLD Centered `<eos>` (Iter 5) | **52.99%** (699) | **60.33%** (181) | **66.21%** (1,489) | **61.25%** (2,369) | 0.7665 | 0.5918 | 0.6547 | **+0.021** |
| **ChatML + Gold:** Standard KD | 60.42% (797) | **67.33%** (202) | **71.10%** (1,599) | **67.17%** (2,598) | **1.2198** | 1.1101 | 0.4478 | -0.047 |
| **ChatML + Gold:** PLD Centered `<eos>` | **61.33%** (809) | 65.00% (195) | 70.39% (1,583) | 66.88% (2,587) | 1.2289 | **1.1028** | **0.4853** | **+0.181** |
| **ChatML + 4B Gen:** Standard KD (Iter 8) | 68.69% (906) | **77.67%** (233) | **81.06%** (1,823) | **76.58%** (2,962) | 0.3575 | 0.4924 | 0.6750 | +0.030 |
| **ChatML + 4B Gen:** All-5 PLD (Iter 8) | **68.92%** (909) | 77.33% (232) | 79.59% (1,790) | 75.78% (2,931) | **0.3560** | **0.4895** | **0.6778** | **+0.165** |

*Note: Plain-text runs and ChatML + Gold SVAMP/ASDiv used `max_new_tokens=256`. ChatML + Gold GSM8K and all Iteration 8 evals used `max_new_tokens=512` with clean `<|im_end|>` stopping (`96.4%–99.7%` format rate).*

![Full-Dataset Comparison Across Regimes](../results/plots/full_dataset_comparison.png)

## 2. Key Findings

### A. When PLD Worked (Plain-Text + Gold Solutions, Iterations 4–7A)
- **Self-target LLM-JEPA (Iter 4)** matched Standard KD on 250-sample dev splits (`53.5%` vs `53.9%` 3-dataset mean); predicting the 0.6B student's own hidden states hit the student's representation ceiling.
- **Frozen teacher targets + mean-centering (Iter 5)** broke through that ceiling. Raw `<eos>` teacher vectors had `0.966` pairwise cosine similarity across unrelated problems, causing an uncentered run to collapse (`pred_off_diag_sim = 0.999`). Subtracting the training-set mean dropped validation `teacher_off_diag_sim` to `0.00037` and lifted full-dataset accuracy from **56.05% to 61.25%** (+5.20 pts, +201 solved problems).
- **Target pooling ablation (Iter 5 vs 6 vs 7A):** Full-solution mean pooling (Iter 6: 59.05%) and 50/50 Dual `[PRED]` (Iter 7A: 59.95%) both beat Standard KD, but pure centered `<eos>` (Iter 5: 61.25%) beat both—showing that predicting the post-reasoning final state was stronger than averaging early solution tokens.

### B. Why PLD Stopped Helping Once the Data Pipeline Was Fixed (ChatML + Teacher Generations)
- Switching from plain-text prompts (`Question: ... Solution:`) to Qwen3's native non-thinking ChatML template fixed the `<|im_end|>` repetition loop (`Qwen3-4B` puts 100.0% probability on `<|im_end|>` right after `#### <answer>`) and jumped **Standard KD alone** to `67.17%` overall on gold solutions.
- Generating rejection-sampled `Qwen3-4B` ChatML solutions (`6,304 / 7,473` accepted, 84.4%) pushed **Standard KD alone** to **76.58% overall** (`68.69%` GSM8K, `77.67%` SVAMP, `81.06%` ASDiv).
- In Iteration 8, we combined five targeted PLD upgrades—upper-middle teacher layer (28/36), upper-middle student layer (22/28) to avoid competing with `lm_head`, last-12 non-`<eos>` tail pooling, reasoning delta (`h_tail - h_question`), and train-only top-256 gently whitened PCA. Mechanically, all five worked: PLD beat KD on validation CE (`0.3560` vs `0.3575`), validation KL (`0.4895` vs `0.4924`), Linear CKA (`0.6778` vs `0.6750`), and answer-magnitude probe $R^2$ (`0.165` vs `0.030`) with zero collapse (`val jepa_cos_sim = 0.496`, `pred_off_diag = 0.005`).
- **Yet accuracy still trailed Standard KD by -0.80 points overall** (`75.78%` vs `76.58%`, losing by -1.47 pts on ASDiv) at 31% higher training time (`54.3 min` vs `41.4 min`). Once `Qwen3-0.6B` receives clean, in-format per-token Reverse KL on teacher-generated solutions, token-level KD already closes most of the gap to `Qwen3-4B`, and better question-level linear probes do not prevent step-by-step arithmetic execution errors during generation.

![Qwen3-0.6B Ablation Overview](../results/plots/qwen06b_ablation_overview.png)
![Validation Dynamics and PLD Latent Health](../results/plots/qwen06b_val_dynamics.png)
![Representation Probes](../results/plots/representation_probes.png)

## 3. Future Work
- **Smaller student models (larger teacher-student capacity gap):** With `Qwen3-4B -> Qwen3-0.6B`, strong ChatML + teacher-generated KD already gets `Qwen3-0.6B` close to `Qwen3-4B`'s accuracy (~69% GSM8K / ~78% SVAMP / ~81% ASDiv). Testing PLD on much smaller students (e.g., 100M–300M parameters) will open up a wider capacity gap where latent-space guidance has room to separate from token-level KD.
- **Multi-seed verification:** All runs above used `seed=42`.
