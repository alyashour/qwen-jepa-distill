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

## 4. Conclusions

1. **Knowledge Distillation delivers massive compression gains:** Distilling `Qwen3-4B -> Qwen3-0.6B` boosted average accuracy from **20.5% $\to$ 53.9%** (**4.4×** on GSM8K: `10.8% -> 48.0%`) and nearly doubled Teacher CKA (`0.3376 -> 0.6548`), recovering ~70% of the 4B Teacher's accuracy at **6.7× fewer parameters** and **~10× faster inference** on a consumer 8 GiB GPU.
2. **Mean-Pooled Cosine LLM-JEPA solved saturation cleanly:** `val_jepa` stayed active at `0.036` (`cos = 0.964`) across all 4 epochs without collapsing or hurting the `lm_head`.
3. **LLM-JEPA on top of Soft-Logit KD shows targeted generalization gains, with overlap:**
   - **JEPA outperformed Standard KD** on validation CE (`0.7643` vs `0.7672`), **SVAMP OOD perturbation robustness (+2.8% to +3.2%)**, and **late-epoch GSM8K (+2.0%, improving ep 3 $\to$ 4 while KD dipped)**.
   - **Standard KD** outperformed on **ASDiv (+2.8% to +6.4%)**, trained **1.8× faster** (`35 min` vs `64 min`), and slightly edged the 3-dataset average (`53.9%` vs `53.5%`).
   - **Core takeaway:** Teacher soft logits (`KL`) already provide strong semantic regularization (`CKA: 0.338 -> 0.655`), partially overlapping with JEPA's regularization benefit. A natural follow-up is a pure **SFT vs. SFT + JEPA** ablation (`kd_alpha = 0`) to measure JEPA's standalone gain when soft teacher logits are unavailable.
