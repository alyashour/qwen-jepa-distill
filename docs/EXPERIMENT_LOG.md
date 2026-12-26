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

## Iteration 2 — Pushing Into Longer Training: 10 Epochs at 100% Data (Ready to Run, 2026-12-26)

### Hypothesis & Controlled Change
- **Hypothesis:** Raising training from `3 -> 10` epochs (keeping all other hyperparameters identical to Iteration 1) will push both 12-layer students out of the grammar-recovery underfitting regime into arithmetic reasoning and eventual overfitting—testing whether LLM-JEPA resists overfitting and pulls ahead on ID/OOD accuracy.
- **Change:** `configs/iter2_kd_10ep.yaml` & `configs/iter2_jepa_10ep.yaml` (`epochs=10`, 100% GSM8K train, `4,440` optimizer steps each). Added saving of `last/` checkpoint alongside `best/` in `src/jepa_distill/train.py`, and packaged the full run in `scripts/run_iter2.sh`.
- **Results:** *(Run `bash scripts/run_iter2.sh` to populate.)*
