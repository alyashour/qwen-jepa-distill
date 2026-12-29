# Research Report: Knowledge Distillation vs. LLM-JEPA Generalization Efficiency on Qwen3

**Hardware:** Single NVIDIA RTX 5060 (8 GiB VRAM, Blackwell `sm_120`, `bf16`)  
**Teacher:** `unsloth/Qwen3-4B-bnb-4bit` (~4.0B params, 4-bit NF4, offline Top-64 logit cache)  
**Students:** Depth-pruned `Qwen3-0.6B` (`12/28` layers, `344.4M` params) & unpruned `Qwen3-0.6B` (`28/28` layers, `596M` params)  
**Benchmarks:** GSM8K (In-Distribution), SVAMP (OOD perturbation), ASDiv (OOD diverse word problems)

---

## 1. Research Question

> **At identical parameter count and training data, does adding a Joint-Embedding Predictive Architecture (LLM-JEPA) latent-prediction objective to Knowledge Distillation improve sample efficiency and out-of-distribution (OOD) generalization compared to standard token-level Knowledge Distillation?**

---

## 2. Methodology

1. **Offline Top-$K$ Teacher Caching (`data/teacher_cache/`):**  
   To fit 4B $\to$ 0.34B/0.6B distillation on 8 GiB VRAM, `Qwen3-4B` (4-bit NF4, **3.08 GiB peak VRAM**) ran once over all 7,473 GSM8K training examples, caching Top-64 log-probabilities per solution token plus pooled teacher embeddings (~16.5 min total).
2. **Exact Parameter Parity:**  
   Following *LLM-JEPA* (Huang, LeCun & Balestriero, *arXiv:2509.14252*), we appended $k=2$ reserved special tokens (`[PRED]`) to the Question view so the Student's own causal self-attention acts as the JEPA predictor. At inference time, both Standard KD ($\lambda=0$) and LLM-JEPA ($\lambda>0$) have **literally identical architectures and parameter counts**.
3. **Training Objective:**
   $$\mathcal{L}_{\text{total}} = (1 - \alpha)\mathcal{L}_{\text{CE}} + \alpha \mathcal{L}_{\text{KL}}^{\text{rev}}(\tau=2) + \lambda \mathcal{L}_{\text{JEPA}}$$
   Sequential backward passes (backpropagating `CE + KL` before the JEPA View-1 pass) kept peak VRAM at **4.25 GiB** (344M) and **4.53 GiB** (596M).

---

## 3. Summary of Experimental Iterations

### Iterations 1–3: Depth-Pruned `344.4M` Student (`12/28` layers)

| Iteration & Model (`344.4M`, 100% GSM8K) | Epochs | Best Val CE | GSM8K (ID) (`best`/`last`) | SVAMP (OOD) (`best`/`last`) | ASDiv (OOD) (`best`/`last`) | Linear CKA vs 4B |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Untrained Pruned Init (`12/28` layers) | 0 | — | 0.4% | 0.0% | 0.0% | `0.0339` |
| **Iter 1:** Standard KD | 3 | `1.2674` | 3.2% | 4.8% | 6.0% | `0.5040` |
| **Iter 1:** Cosine LLM-JEPA (`<eos>` target) | 3 | **`1.2640`** | 2.4% | 4.0% | 5.2% | `0.5066` |
| **Iter 2:** Standard KD | 10 | `1.2287` | **8.0%** / **8.8%** | **14.0%** / **14.4%** | 10.8% / 11.6% | `0.5334` |
| **Iter 2:** Cosine LLM-JEPA (`<eos>` target) | 10 | **`1.2081`** | 6.4% / 8.0% | 10.4% / 11.2% | **16.4%** / **14.0%** | `0.5390` |
| **Iter 3:** InfoNCE LLM-JEPA (Mean-Pool, `Q=64`) | 10 | `1.2466` | 4.0% / 6.8% | 9.6% / 12.8% | 10.4% / 7.2% | **`0.5416`** |

**Key Findings from Iterations 1–3:**
- **Over-pruning bottleneck:** Deleting 57% of layers (`28 -> 12`) scrambled the model (`CKA = 0.0339`), capping recovery at 8–16% even after 10 epochs.
- **`<eos>` Soft-Saturation Loophole (Iter 2):** Taking `target_emb` at `<eos>` (which receives zero causal LM gradient) let cosine similarity saturate at `0.999` (`val_jepa = 0.0008`) by epoch 3.
- **Cosine vs. InfoNCE Trade-off (Iter 3):** Mean-pooling non-`<eos>` tokens + Queue-InfoNCE (`Q=64`) completely eliminated collapse (`pos=0.432` vs `neg=0.028`) and achieved our **highest Teacher CKA (`0.5416`)**, but contrastive repulsion hurt text generation (`val_ce = 1.2466`, accuracy `8–9%`)—independently reproducing *LLM-JEPA*'s ablation finding that **Cosine outperforms InfoNCE for generative LLMs**.

---

### Iteration 4: Unpruned `Qwen3-0.6B` (`596M`, 6.7× Smaller than Teacher)

Combining the lessons of Iterations 1–3, we distilled `Qwen3-4B` into unpruned `Qwen3-0.6B` (`4 epochs`, `lr=5e-5`, `4.53 GiB` peak VRAM) comparing **Standard KD** vs. **Mean-Pooled Cosine LLM-JEPA** (closes the `<eos>` loophole *without* InfoNCE repulsion):

| Model (`Qwen3-0.6B`, 596M unless noted) | Best Val CE | GSM8K (ID) | SVAMP (OOD) | ASDiv (OOD) | 3-DS Avg | Linear CKA vs 4B | Speed (tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4B Teacher (`Qwen3-4B`, 4-bit)** | — | **70.4%** | **78.0%** | **84.8%** | **77.7%** | `1.0000` | `152` |
| **Zero-Shot `Qwen3-0.6B` Init** | — | 10.8% | 19.6% | 31.2% | 20.5% | `0.3376` | `1,490` |
| **Standard KD (`best`, ep 3)** | `0.7672` | 46.4% | 52.0% | **63.2%** | **53.9%** | **`0.6548`** | `1,493` |
| **Mean-Pooled Cosine LLM-JEPA (`best`, ep 3)** | **`0.7643`** | 45.2% | **54.8%** | 60.4% | 53.5% | `0.6526` | `1,492` |
| **Standard KD (`last`, ep 4)** | `0.7707` | 46.0% | 51.2% | **61.2%** | **52.8%** | — | `1,489` |
| **Mean-Pooled Cosine LLM-JEPA (`last`, ep 4)** | **`0.7670`** | **48.0%** | **54.4%** | 54.8% | 52.4% | — | `1,491` |

---

### Iteration 5: Predictive Latent Distillation (PLD) — Centered Frozen Teacher-Target JEPA

Iteration 4 showed that self-target LLM-JEPA was bounded by `Qwen3-0.6B`'s own solution representations (`val_jepa = 0.036`, `53.5%` vs. `53.9%` 3-DS avg). In Iteration 5, we introduced **Predictive Latent Distillation (PLD)**:
- **Frozen teacher target:** Replace the student View-2 pass with the pre-cached `Qwen3-4B` solution embedding (`teacher_s_emb`, dim `2560`), skipping View-2 compute completely.
- **Training-only bias-free projection:** Map the student's `[PRED]` hidden state (`1024`) to teacher space (`2560`) via a single `nn.Linear(1024, 2560, bias=False)` dropped at inference time.
- **Train-set mean-centering (`jepa_center_target: true`):** Initial diagnostics caught that raw `<eos>` `teacher_s_emb` vectors had `0.966` off-diagonal cosine similarity across unrelated problems, allowing a constant-mean shortcut (`pred_off_diag_sim = 0.999`, `jepa_cos_sim = 0.984 ≈ sqrt(0.968)`). Subtracting the training-set mean $\mu$ from `teacher_s_emb` dropped validation `teacher_off_diag_sim` to `0.00037` and forced genuine problem-specific prediction (`val jepa_cos_sim`: `0.211 -> 0.330 -> 0.364 -> 0.365`; `val pred_off_diag_sim`: `0.100 -> 0.053 -> 0.033 -> 0.017`).

#### 250-Sample Dev Comparison (`Qwen3-0.6B`, 4 Epochs, Matched Hyperparameters)

| Model (`Qwen3-0.6B`, 596M) | Best Val CE | Val KL (`best`) | GSM8K (ID) | SVAMP (OOD) | ASDiv (OOD) | 3-DS Avg | Probe $R^2$ (Ans Mag) | Linear CKA |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Standard KD (`best`)** | `0.7672` | `0.5973` | 46.4% | 52.0% | 63.2% | 53.9% | `-0.254` | `0.6548` |
| **Self-Target LLM-JEPA (`best`)** | **`0.7643`** | `0.5970` | 45.2% | 54.8% | 60.4% | 53.5% | `-0.120` | `0.6526` |
| **PLD (`best`, ep 3)** | `0.7665` | **`0.5918`** | **54.0%** | **58.4%** | **68.4%** | **60.3%** | **`+0.021`** | `0.6547` |
| **PLD (`last`, ep 4)** | `0.7675` | `0.5939` | **53.6%** | **58.0%** | **66.4%** | **59.3%** | **`+0.057`** | `0.6523` |

#### Full-Dataset Verification (3,868 Test Problems, `best` Checkpoints, `batch_size=32`)

| Benchmark (Full Test Split) | Examples | Standard KD | **Predictive Latent Distillation (PLD)** | Gain | Speed (tok/s) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **GSM8K** (In-Distribution) | 1,319 | 47.23% (623) | **52.99%** (699) | **+5.76 pts** (+76) | `1,825` |
| **SVAMP** (OOD) | 300 | 51.33% (154) | **60.33%** (181) | **+9.00 pts** (+27) | `2,077` |
| **ASDiv** (OOD) | 2,249 | 61.85% (1,391) | **66.21%** (1,489) | **+4.36 pts** (+98) | `2,140` |
| **Overall (Micro / Macro)** | **3,868** | **56.05% / 53.47%** | **61.25% / 59.84%** | **+5.20 / +6.37 pts** (+201) | — |

---

## 4. Conclusions

1. **Predictive Latent Distillation (PLD) substantially outperforms Standard KD at identical inference cost:** Predicting a **mean-centered frozen `Qwen3-4B` solution embedding** from `Question + [PRED]` tokens solved **201 more problems across 3,868 full-split test items** (+5.76 pts GSM8K, +9.00 pts SVAMP, +4.36 pts ASDiv), achieved the lowest validation KL (`0.5918`), and flipped the frozen question-embedding answer-magnitude linear probe $R^2$ from negative (`-0.254`) to positive (`+0.021` `best`, `+0.057` `last`) with zero extra inference parameters or latency.
2. **Frozen teacher targets overcome the self-target ceiling:** Self-target LLM-JEPA (Iteration 4) largely overlapped with soft-logit KD (`53.5%` vs. `53.9%` 3-DS avg) because `Qwen3-0.6B` was predicting its own limited representations. Aligning to `Qwen3-4B`'s frozen latent space both lifted accuracy by +6.4 points and removed the View-2 forward pass (cutting training time by 35% to **41.7 min** at `5.14 GiB` peak VRAM with `gradient_checkpointing: false`).
3. **Mean-centering is critical when using `<eos>` teacher embeddings:** Off-diagonal cosine similarity diagnostics immediately exposed the `<eos>` anisotropy shortcut (`teacher_off_diag_sim = 0.966`), and subtracting the training-set mean cleanly eliminated it (`0.00037`) without re-caching.
4. **Next steps:** Confirm variance with a second random seed, and test whether re-caching mean-pooled non-`<eos>` teacher solution embeddings improves PLD further beyond centered `<eos>` targets.
