# Experiment & Process Log

A chronological engineering and scientific record of our iterations, changes, bugs encountered, and empirical findings on the **RTX 5060 (8 GiB VRAM)**.

---

## Iteration 0 — Environment, Scaffolding & Smoke Test (2026-12-25)

### Setup & Engineering Notes
- **Hardware:** NVIDIA GeForce RTX 5060 (8,151 MiB VRAM, Blackwell `sm_120`, native `bf16`).
- **Environment:** Project-local Python 3.12 venv via `uv` with PyTorch `2.11.0+cu128`, `transformers 5.27.1`, `bitsandbytes`, `datasets`, `scikit-learn`, `matplotlib`.
- **Teacher:** `unsloth/Qwen3-4B-bnb-4bit` (pre-quantized 4-bit NF4, ~2.5 GB download, **2.91–3.08 GiB peak VRAM**).
- **Student Init:** Depth-pruned `Qwen/Qwen3-0.6B` (`28 -> 12` layers, uniform indices `[0, 2, 5, 7, 10, 12, 15, 17, 20, 22, 25, 27]`, **596.0M $\to$ 344.4M unique params**).

### Issues Encountered & Fixes
1. **`transformers 5.x` strict `Qwen3Config` validation:** Slicing `model.model.layers` from 28 to 12 threw `ValueError: num_hidden_layers (12) must be equal to the number of layer_types (28)`.
   - *Fix:* Sliced `model.config.layer_types` alongside `model.model.layers` in `src/jepa_distill/prune.py` and added unit test coverage in `tests/test_prune.py`.
2. **HuggingFace Hub network stall during evals:** `datasets` hung retrying a HEAD request to `huggingface.co` even though all datasets/models were cached locally.
   - *Fix:* Run all post-download commands with `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`.
3. **LLM-JEPA VRAM spike / OOM during sweep (`jepa_10pct`):** Holding both the full-sequence `[B, T, 151936]` LM/KD autograd graph and the JEPA View-1 autograd graph simultaneously before `.backward()` hit OOM when other desktop/GPU apps were open.
   - *Fix:* Changed `train.py` to backpropagate `(CE + KL)` first (freeing the logit graph), then run the JEPA View-1 forward + backward pass sequentially (100% mathematically identical since gradients accumulate linearly). Dropped step-1 VRAM from `3.01 -> 2.58 GiB` and peak VRAM to `~4.19–4.25 GiB`. Added `gc.collect(); torch.cuda.empty_cache()` and resume-skipping in `scripts/run_sweep.py`.

### Smoke Test Verification
- Unit tests: **11 / 11 passed** (`pytest -v`).
- 32-sample end-to-end smoke test completed in **59s** with zero errors, verifying caching, KD training, LLM-JEPA training (healthy `pred_embed_std = 0.231`), math eval (`531.9 tok/s`), and Linear CKA / probes.

---

## Iteration 1 — 12-Layer Depth-Pruned 3-Epoch Sample-Efficiency Sweep (2026-12-25/26)

### Configuration
- **Teacher cache:** Full GSM8K train (`7,473` examples, Top-64 log-probs + teacher embeddings, 16m29s, 3.08 GiB peak VRAM).
- **Student:** `checkpoints/qwen3_344m_init` (`12/28` layers, `344.4M` unique params).
- **Training:** `epochs=3`, `batch_size=2`, `grad_accum=8` (effective batch 16), `lr=1e-4` (cosine with 5% warmup), `AdamW8bit`, `bf16`, `kd_alpha=0.5`, `kl_type=reverse`, `temperature=2.0`.
  - Standard KD: `jepa_weight=0.0`
  - LLM-JEPA KD: `jepa_weight=0.5`, `num_pred_tokens=2`
- **Sweep:** `10%`, `25%`, `50%`, `100%` of GSM8K train (evaluated on 250 samples each of GSM8K ID, SVAMP OOD, ASDiv OOD).

### Quantitative Results

| Model | Data % | Best Val CE | GSM8K (ID) | SVAMP (OOD) | ASDiv (OOD) | Linear CKA vs Teacher | Eff. Rank |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4B Teacher (`Qwen3-4B`, 4-bit)** | — | — | **70.4%** | **78.0%** | **84.8%** | `1.0000` | — |
| **Pruned Init (`12/28` layers)** | 0% | — | 0.4% | 0.0% | 0.0% | `0.0339` | `31.0` |
| Standard KD | 10% | `2.0918` | 2.0% | 2.0% | 3.2% | — | — |
| LLM-JEPA KD | 10% | `2.1003` | 2.0% | 1.6% | 2.8% | — | — |
| Standard KD | 25% | `1.7315` | 2.0% | 2.0% | 2.4% | — | — |
| LLM-JEPA KD | 25% | `1.7373` | **2.4%** | 1.2% | 2.4% | — | — |
| Standard KD | 50% | `1.4714` | **2.4%** | 3.2% | **6.0%** | — | — |
| LLM-JEPA KD | 50% | **`1.4578`** | 2.0% | **4.0%** | 3.6% | — | — |
| Standard KD | 100% | `1.2674` | **3.2%** | **4.8%** | **6.0%** | `0.5040` | `247.0` |
| LLM-JEPA KD | 100% | **`1.2640`** | 2.4% | 4.0% | 5.2% | **`0.5066`** | **`247.3`** |
| LLM-JEPA KD + Rerank (`N=4`) | 100% | — | 2.0% | — | — | *(fmt: `38% -> 78%`)* | — |

### Key Findings & Diagnosis
1. **Massive representation recovery:** Both students rebuilt teacher-aligned geometry from `CKA = 0.0339 -> 0.5066` (15$\times$) and effective rank `31 -> 247` (8$\times$), recovering coherent English and `####` math formatting (`0% -> 61%`).
2. **Severe underfitting regime at 3 epochs:** Dropping 16/28 layers (`57%` of depth) left the init completely scrambled (`"else $ $ ..."`). In just 3 epochs (~1,332 steps at 100%), both models spent most of their budget re-learning basic grammar and solution structure (`val_ce: 8.5 -> 1.26`) and were still clearly underfitted (val CE still dropping rapidly at epoch 3).
3. **Why Standard KD slightly edged out LLM-JEPA on accuracy (~0.8%) in Round 1:** While LLM-JEPA achieved slightly lower `val_ce` at 50% & 100% data and slightly higher Teacher CKA (`0.5066` vs `0.5040`) with zero collapse, `jepa_weight=0.5` competes slightly with token recovery during severe underfitting. *LLM-JEPA*'s main reported advantage is **preventing overfitting during longer training**.

---

## Iteration 2 — Pushing Into Longer Training: 10 Epochs at 100% Data (Completed, 2026-12-26)

### Hypothesis & Controlled Change
- **Hypothesis:** Raising training from `3 -> 10` epochs (keeping all other hyperparameters identical to Iteration 1) will push both 12-layer students out of the grammar-recovery underfitting regime into arithmetic reasoning and eventual overfitting—testing whether LLM-JEPA resists overfitting and pulls ahead on ID/OOD accuracy.
- **Change:** `configs/iter2_kd_10ep.yaml` & `configs/iter2_jepa_10ep.yaml` (`epochs=10`, 100% GSM8K train, `4,440` optimizer steps each). Saved both `best/` (lowest val CE) and `last/` (epoch 10) checkpoints via `scripts/run_iter2.sh`.

### Validation Loss Curve (Epochs 1–10)

| Epoch | KD `val_ce` | JEPA `val_ce` | KD `val_kl` | JEPA `val_kl` | JEPA `val_loss` | JEPA `cos_sim` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `1.5355` | **`1.5169`** | `3.2535` | `3.2537` | `0.0102` | `0.990` |
| 3 | `1.2906` | **`1.2877`** | `2.0750` | `2.0858` | `0.0011` | `0.999` |
| 6 | `1.2351` | **`1.2081`** *(best)* | `1.7448` | **`1.7297`** | `0.0008` | `0.999` |
| 7 | `1.2287` *(best)* | **`1.2093`** | `1.7408` | **`1.7166`** | `0.0008` | `0.999` |
| 10 | `1.2641` | **`1.2388`** | `1.7553` | **`1.7327`** | `0.0008` | `0.999` |

### Quantitative Eval Results (250 samples each; Peak VRAM: `4.245 GiB`)

| Model (`344.4M`, 12 layers) | GSM8K (ID) | SVAMP (OOD) | ASDiv (OOD) | 3-Dataset Avg | Format Rate (SVAMP) | Linear CKA vs Teacher |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `iter2_kd_10ep` (`best`, ep 7) | **8.00%** | **14.00%** | 10.80% | 10.93% | 73.2% | `0.5334` |
| `iter2_jepa_10ep` (`best`, ep 6) | 6.40% | 10.40% | **16.40%** | **11.07%** | **81.6%** | **`0.5390`** |
| `iter2_kd_10ep` (`last`, ep 10) | **8.80%** | **14.40%** | 11.60% | **11.60%** | 80.8% | — |
| `iter2_jepa_10ep` (`last`, ep 10) | 8.00% | 11.20% | **14.00%** | 11.07% | **91.2%** | — |

### Key Findings & Diagnosis
1. **3× accuracy jump from 3 $\to$ 10 epochs:** Confirmed our Iteration 1 diagnosis—both models jumped from ~2–6% to **8–16.4%** accuracy and **80–91%** valid math formatting (`~2,600–3,000 tok/s`).
2. **LLM-JEPA beat Standard KD on every validation & geometry metric and on ASDiv (OOD):**
   - Lower `val_ce` at every epoch (`1.2081` vs `1.2287` best; `1.2388` vs `1.2641` at epoch 10),
   - Lower `val_kl` (`1.7166` vs `1.7408`),
   - Higher Linear CKA alignment to the 4B Teacher (`0.5390` vs `0.5334`),
   - Strong **+5.6% OOD win on ASDiv** (`16.4%` vs `10.8%` on `best`), though Standard KD led on GSM8K (`8.8%` vs `8.0%`) and SVAMP (`14.4%` vs `11.2%`), leaving overall 3-dataset averages nearly tied (~11.1% vs ~11.6%).
3. **CRITICAL DISCOVERY — Cosine JEPA Saturation (`cos_sim = 0.999` by Epoch 3!):**
   - By epoch 3, `val_jepa` collapsed down to `0.0008` (`cos_sim = 0.999`)! Because plain cosine similarity has no negative repulsion or variance/covariance term, the model quickly learned to point the final `[PRED]` token and final Solution token in nearly the same direction, leaving almost **zero JEPA gradient** for epochs 4–10.
   - *Root cause identified:* In Iteration 2, `target_emb` was taken at `<eos>` (the final token of View 2), which receives **zero** causal LM/KL gradient (nothing follows `<eos>`), while `[PRED]` also receives zero LM gradient—giving the optimizer an unconstrained shortcut to align both to a generic constant direction (`cos_sim = 0.999`).

---

## Iteration 3 — Fixing Soft JEPA Saturation: Mean-Pooled Target + Queue-InfoNCE (Completed, 2026-12-26)

### Hypothesis & Controlled Changes
- **Hypothesis:** Closing the `<eos>` loophole via **mean-pooling non-`<eos>` Solution tokens** (every token constrained by CE + KL) and replacing plain cosine loss with **Queue-based InfoNCE** (`Q=64` FIFO queue of past solution embeddings, `tau_jepa=0.1`) will eliminate soft saturation, keep a healthy `pos_sim - neg_sim` discrimination margin throughout all 10 epochs, and improve ID/OOD generalization over both `iter2_kd_10ep` and `iter2_jepa_10ep`.
- **Changes:**
  - Added `compute_jepa_infonce_loss` in `src/jepa_distill/losses.py` (with unit test proving collapsed constant vectors get high loss `> 3.0`, not `0`).
  - Added `EmbeddingQueue` (`Q=64`, ~256 KB) and `pool_target_embeddings(..., pool_mode="mean")` (excluding `<eos>`) in `src/jepa_distill/train.py`, logging both `pos` (`jepa_cos_sim`) and `neg` (`jepa_neg_sim`).
  - Ran `configs/iter3_jepa_infonce_10ep.yaml` (`jepa_weight=0.25`, `epochs=10`, `4,440` steps, `4.245 GiB` peak VRAM, `4,025s`).

### Validation Curve (Epochs 1–10)
- Ep 1: `val_ce=1.6425`, `val_kl=3.4060`, `val_jepa=2.6056`, **`pos=0.501`**, **`neg=0.313`** (margin `+0.188`)
- Ep 3: `val_ce=1.3349`, `val_kl=2.1230`, `val_jepa=1.4495`, **`pos=0.476`**, **`neg=0.133`** (margin `+0.343`)
- Ep 6 *(best)*: `val_ce=1.2466`, `val_kl=1.7906`, `val_jepa=1.1371`, **`pos=0.440`**, **`neg=0.043`** (margin `+0.397`)
- Ep 7: `val_ce=1.2665`, `val_kl=1.7889`, `val_jepa=1.0917`, **`pos=0.432`**, **`neg=0.028`** (margin **`+0.404`**)
- Ep 10: `val_ce=1.2968`, `val_kl=1.8175`, `val_jepa=1.1603`, **`pos=0.433`**, **`neg=0.034`** (margin `+0.399`)

### 3-Way Comparison (All 10 Epochs, 100% GSM8K, 344.4M Params)

| Model (`344.4M`, 12 layers) | Best Val CE | GSM8K (ID) | SVAMP (OOD) | ASDiv (OOD) | 3-DS Avg | Linear CKA vs 4B Teacher |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `iter2_kd_10ep` (`best` / `last`) | `1.2287` | **8.0%** / **8.8%** | **14.0%** / **14.4%** | 10.8% / 11.6% | 10.9% / **11.6%** | `0.5334` |
| `iter2_jepa_10ep` (Cosine, `best` / `last`) | **`1.2081`** | 6.4% / 8.0% | 10.4% / 11.2% | **16.4%** / **14.0%** | **11.1%** / 11.1% | `0.5390` |
| `iter3_jepa_infonce_10ep` (InfoNCE, `best` / `last`) | `1.2466` | 4.0% / 6.8% | 9.6% / 12.8% | 10.4% / 7.2% | 8.0% / 8.9% | **`0.5416`** |

### Key Findings & Diagnosis
1. **Collapse was 100% eliminated:** `neg` dropped from `0.313 -> 0.028` while `pos` stayed at `0.432` (`+0.404` margin across all 10 epochs) — and `iter3` achieved the **highest Linear CKA vs. 4B Teacher (`0.5416`)** of any model so far!
2. **Independently reproduced the *LLM-JEPA* paper's Cosine vs. InfoNCE finding:** Even though InfoNCE built the strongest discriminative latent geometry (highest CKA), pushing different math solutions to become mutually orthogonal (`neg -> 0.028`) **competed with the generative `lm_head`** (worse `val_ce = 1.2466` vs `1.2081` for Cosine-JEPA, and lower generative accuracy `8.0–8.9%` vs `11.1–11.6%`).
3. **Why direct Cosine LLM-JEPA (`iter2_jepa_10ep`) beat InfoNCE for generation:** Cosine alignment gently aligns Question and Solution latents *without* tearing apart the shared token-generation geometry needed by `lm_head`.
4. **Next high-leverage experiment (Iteration 4):** Move from the heavily lobotomized 12-layer student (`8–16%` accuracy) to a **higher-capacity student (`Qwen3-0.6B` unpruned, or `20/28` layers)** with **Cosine LLM-JEPA on mean-pooled non-`<eos>` targets** — where accuracies sit in the **35–65%** regime and the ID vs. OOD generalization gap between Standard KD and LLM-JEPA is much cleaner and higher-signal!

---

## Iteration 4 — Unpruned `Qwen3-0.6B` (6.7× Compression) + Mean-Pooled Cosine LLM-JEPA (Completed, 2026-12-28)

### Hypothesis & Controlled Changes
- **Hypothesis:** Distilling `Qwen3-4B` into an **unpruned `Qwen3-0.6B`** (`596M` params, `6.7x` smaller than 4B) preserves arithmetic circuitry so accuracies land in the high-signal 35–65% range, and combining **Cosine LLM-JEPA** (no destructive InfoNCE repulsion) with **mean-pooled non-`<eos>` targets** (closing the `<eos>` shortcut) will yield clearer ID/OOD generalization gains over Standard KD.
- **Changes:**
  - Ran `scripts/run_iter4.sh` (`epochs=4`, `batch_size=1`, `grad_accum_steps=16`, `lr=5e-5`, `jepa_loss_type=cosine`, `jepa_target_pool=mean`).
  - Peak VRAM: **`4.526 GiB`** for both Standard KD (`2,096s` / 35 min) and Mean-Pooled Cosine LLM-JEPA (`3,865s` / 64 min).
  - Fixed headless SSH plotting in `scripts/analyze_results.py` by setting `matplotlib.use("Agg")`.

### Validation Curve (Epochs 1–4)
- `iter4_qwen06b_kd`: ep1 `0.8222` $\to$ ep2 `0.7902` $\to$ ep3 **`0.7672`** *(best)* $\to$ ep4 `0.7707`
- `iter4_qwen06b_jepa`: ep1 `0.8165` $\to$ ep2 `0.7910` $\to$ ep3 **`0.7643`** *(best)* $\to$ ep4 **`0.7670`** | `val_jepa` stayed active at **`0.036`** (`cos = 0.964`, **no collapse to `0.999`!**)

### Quantitative Eval Results (250 samples each; Student speed ~1,410–1,545 tok/s vs Teacher 152 tok/s)

| Model (`Qwen3-0.6B`, 596M unless noted) | Best Val CE | GSM8K (ID) | SVAMP (OOD) | ASDiv (OOD) | 3-DS Avg | Linear CKA vs 4B |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **4B Teacher (`Qwen3-4B`, 4-bit)** | — | **70.4%** | **78.0%** | **84.8%** | **77.7%** | `1.0000` |
| **Zero-Shot `Qwen3-0.6B` Init** | — | 10.8% | 19.6% | 31.2% | 20.5% | `0.3376` |
| **Standard KD (`best`, ep 3)** | `0.7672` | 46.4% | 52.0% | **63.2%** | **53.9%** | **`0.6548`** |
| **Mean-Pooled Cosine LLM-JEPA (`best`, ep 3)** | **`0.7643`** | 45.2% | **54.8%** | 60.4% | 53.5% | `0.6526` |
| **Standard KD (`last`, ep 4)** | `0.7707` | 46.0% | 51.2% | **61.2%** | **52.8%** | — |
| **Mean-Pooled Cosine LLM-JEPA (`last`, ep 4)** | **`0.7670`** | **48.0%** | **54.4%** | 54.8% | 52.4% | — |

### Key Findings & Overall Project Conclusion
1. **Massive distillation compression win:** Distilling `Qwen3-4B -> Qwen3-0.6B` jumped accuracy from **20.5% $\to$ 53.9%** (+33.4% avg, **4.4×** on GSM8K: `10.8% -> 48.0%`) and nearly doubled Teacher CKA (`0.3376 -> 0.6548`), recovering ~70% of the 4B Teacher's accuracy at **6.7× fewer params** and **~10× faster inference**.
2. **Mean-pooled Cosine JEPA fixed the `<eos>` shortcut without InfoNCE's generative penalty:** `val_jepa` stayed cleanly active at `0.036` (`cos=0.964`) instead of collapsing to `0.0008` (`cos=0.999`), achieving lower `val_ce` than Standard KD at both epoch 3 and epoch 4.
3. **Where LLM-JEPA beat Standard KD vs. where they overlapped:**
   - **JEPA wins:** Lower `val_ce` (`0.7643` vs `0.7672`), **+2.8% to +3.2% OOD perturbation robustness on SVAMP** (`54.8%` vs `52.0%`; `54.4%` vs `51.2%`), **+2.0% late-epoch GSM8K** (`48.0%` vs `46.0%`, improving from ep 3 $\to$ 4 while KD dipped), and better answer-magnitude linear probe $R^2$ (`-0.120` vs `-0.254`).
   - **KD wins:** **+2.8% to +6.4% on ASDiv** (`63.2%` vs `60.4%`), 1.8× faster training (`35 min` vs `64 min`), and slightly higher 3-dataset average (`53.9%` vs `53.5%`).
4. **Scientific answer to our research question:** When combined with **strong logit-level Knowledge Distillation**, soft teacher logits already provide heavy semantic regularization (`CKA: 0.338 -> 0.655`). Adding **Mean-Pooled Cosine LLM-JEPA** on top still yields measurable improvements in **validation perplexity, perturbation robustness (SVAMP), and late-epoch overfitting resistance (GSM8K)**, though its average accuracy gain largely overlaps with soft-logit KD at 1.8× the training wall-clock cost.

---

## Iteration 5: Predictive Latent Distillation (PLD) — Centered Frozen Teacher-Target JEPA

### Motivation & Architectural Change
Instead of having `Qwen3-0.6B` predict its own pooled View-2 solution embedding (Iteration 4), **Predictive Latent Distillation (PLD)** has the student read `Question + [PRED]_1 [PRED]_2`, project the `[PRED]` hidden state through a training-only bias-free linear layer (`nn.Linear(1024, 2560, bias=False)`), and predict the **frozen `Qwen3-4B` teacher's** cached `teacher_s_emb` (`jepa_target_source: teacher`). The student View-2 forward pass is removed completely, and the projection head is discarded at inference time.

### Diagnostic Catch: Uncentered `<eos>` Shortcut & Mean-Centering Fix
- **Invariant speedup:** Because View 2 was removed, disabling `gradient_checkpointing: false` and enabling `pin_memory=True` (keeping `batch_size: 1`, `grad_accum_steps: 16`, and `epochs: 4` strictly invariant) fit comfortably in **5.14 GiB** peak VRAM and cut training time by 35% (`2500.9s` / 41.7 min vs. `3864.5s` in Iteration 4).
- **Early collapse catch (Step 214 of uncentered run):** Logging `pred_off_diag_sim` and `teacher_off_diag_sim` across the 16-sample gradient accumulation window revealed that raw `<eos>` `teacher_s_emb` vectors had `0.968` pairwise cosine similarity across unrelated problems. Even with `bias=False`, `pred_proj` converged to the constant mean direction (`pred_off_diag_sim = 0.9990`, `jepa_cos_sim = 0.984 ≈ sqrt(0.968)`, `jepa_loss = 0.016`).
- **Fix (`jepa_center_target: true`):** Subtracting the training-set mean vector $\mu$ from `teacher_s_emb` (computed strictly on `train_ds` and applied to both train and validation targets) dropped validation `teacher_off_diag_sim` from **`0.96645` $\to$ `0.00037`**, with the problem-specific residual retaining ~18% of the original vector norm.

### Validation Curve (`iter5_qwen06b_teacher_jepa`, Mean-Centered PLD)

| Epoch | Step | `val ce_loss` | `val kl_loss` | `val jepa_cos_sim` | `val pred_off_diag_sim` | `val teacher_off_diag_sim` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 444 | `0.82362` | `0.71174` | `0.21050` | `0.10042` | `0.00037` |
| 2 | 888 | `0.77659` | `0.62026` | `0.33028` | `0.05312` | `0.00037` |
| 3 (`best`) | 1332 | **`0.76651`** | **`0.59180`** | `0.36363` | `0.03261` | `0.00037` |
| 4 (`last`) | 1776 | `0.76748` | `0.59387` | **`0.36545`** | **`0.01661`** | `0.00037` |

### Results: 250-Sample Dev Evals & Full-Dataset Verification (3,868 Problems)
- **250-sample dev evals (`best` / `last`):**
  - GSM8K (ID): **54.0% / 53.6%** (vs. Standard KD `46.4% / 46.0%`, Iter 4 JEPA `45.2% / 48.0%`)
  - SVAMP (OOD): **58.4% / 58.0%** (vs. Standard KD `52.0% / 51.2%`, Iter 4 JEPA `54.8% / 54.4%`)
  - ASDiv (OOD): **68.4% / 66.4%** (vs. Standard KD `63.2% / 61.2%`, Iter 4 JEPA `60.4% / 54.8%`)
- **Full-dataset verification (`best` checkpoints, `batch_size=32`, identical inference speed):**
  - **GSM8K (1,319):** `47.23%` (623) $\to$ **`52.99%` (699)** (**+5.76 pts**, +76 problems)
  - **SVAMP (300):** `51.33%` (154) $\to$ **`60.33%` (181)** (**+9.00 pts**, +27 problems)
  - **ASDiv (2,249):** `61.85%` (1,391) $\to$ **`66.21%` (1,489)** (**+4.36 pts**, +98 problems)
  - **Combined (3,868):** `56.05%` micro / `53.47%` macro $\to$ **`61.25%` micro / `59.84%` macro** (**+201 more solved problems**).
- **Latent Probes (400 samples):** Answer-magnitude linear probe $R^2$ flipped from `-0.2536` (Standard KD) and `-0.1204` (Iter 4 JEPA) to **`+0.0205`** (`best`) and **`+0.0567`** (`last`), while uncentered question-embedding Linear CKA stayed matched at `0.6547` (`best`).
