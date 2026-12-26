# Master Concept Sheet: Modern LLMs, Knowledge Distillation & LLM-JEPA

> **How to use this sheet:** Every concept below corresponds directly to code we build in `src/jepa_distill/`. Use it as a study checklist—if you can explain every row below in your own words, you understand the full stack of modern LLM compression, distillation, and JEPA research.

---

## 1. Modern LLM Internals (Qwen3)

| Concept | Intuition | Math / Mechanism | Where in Code |
| :--- | :--- | :--- | :--- |
| **Grouped-Query Attention (GQA)** | Shares Key/Value heads across groups of Query heads to slash KV-cache memory with minimal quality loss. | Qwen3-0.6B has 16 Q heads, 8 KV heads (2:1 ratio), `head_dim=128`. | HuggingFace `Qwen3ForCausalLM` (`prune.py`) |
| **RoPE (Rotary Position Embeddings)** | Encodes relative token distance by rotating Q and K vectors in 2D subspaces—generalizes cleanly to longer sequences. | $q_m^T k_n$ depends only on $(m - n)$. | Inside Qwen3 attention layers |
| **RMSNorm + QK-Norm** | Normalizes activations by root-mean-square (faster than LayerNorm, no mean-centering). QK-Norm stabilizes attention logits at scale. | $\bar{x} = \frac{x}{\sqrt{\frac{1}{d}\sum x_i^2 + \epsilon}} \odot \gamma$ | Qwen3 attention & block pre-norm |
| **SwiGLU MLP** | Gated feedforward block that outperforms ReLU/GELU at the same compute. | $\text{SwiGLU}(x) = (\text{SiLU}(xW_g) \odot xW_u) W_d$ | Qwen3 MLP (`intermediate_size=3072`) |
| **Tied Word Embeddings** | Input token embedding table and final `lm_head` share the exact same `[151936, 1024]` matrix (~155.6M params), saving memory. | $W_{\text{lm\_head}} \equiv W_{\text{embed}}$ | `prune.py` parameter audit |
| **Depth Pruning** | Drops redundant middle Transformer layers from a pretrained model (`28 -> 12` layers, `596M -> 344M`), preserving English fluency & tokenizer compatibility while creating a real capacity gap to recover via distillation. | Uniform stride or cosine-similarity block importance: $\text{imp}(\ell) = 1 - \cos(h_{\ell-1}, h_\ell)$ | `src/jepa_distill/prune.py` |

---

## 2. Systems Engineering for an 8 GiB GPU (RTX 5060)

| Concept | Why We Need It | How It Works | Where in Code |
| :--- | :--- | :--- | :--- |
| **`bfloat16` Mixed Precision** | Cuts weight/activation memory in half vs `fp32` without `fp16` overflow/underflow bugs (same exponent range as `fp32`). | 1 sign, 8 exponent, 7 mantissa bits. Native on RTX 5060 Blackwell. | `train.py`, `teacher_cache.py` |
| **4-bit NF4 Quantization** | Lets us run the 4B-parameter Teacher (`Qwen3-4B`) in ~2.6 GiB VRAM instead of ~8 GiB. | NormalFloat4 quantizes weights into 16 bins matched to a Gaussian distribution; dequantizes on-the-fly in `bf16`. | `teacher_cache.py` (`BitsAndBytesConfig`) |
| **Gradient Checkpointing** | Trades ~25% extra compute for ~60–70% less activation VRAM during backprop. | Drops intermediate layer activations during forward pass and recomputes them during backward pass. | `model.gradient_checkpointing_enable()` in `train.py` |
| **8-bit AdamW (`AdamW8bit`)** | Standard fp32 AdamW stores 12 bytes/param (master weights + $m$ + $v$). For 344M params, that's ~4.1 GiB just for optimizer states! 8-bit AdamW shrinks optimizer states to ~0.7 GiB. | Block-wise dynamic quantization of first & second momentum buffers. | `bitsandbytes.optim.AdamW8bit` in `train.py` |
| **Offline Top-$K$ Logit Caching** | Avoids holding Teacher + Student in VRAM simultaneously, and avoids storing all 151,936 vocab probabilities per token. | Run Teacher *once*, save top $K=64$ token IDs + log-probs per answer token (~250 MB on disk) + residual tail mass. | `teacher_cache.py`, `losses.py` |

---

## 3. Knowledge Distillation (KD)

| Concept | Intuition | Equation | Where in Code |
| :--- | :--- | :--- | :--- |
| **SFT (Supervised Fine-Tuning)** | Standard training on one hard ground-truth token per step. Zero information about runner-up plausible tokens. | $\mathcal{L}_{\text{CE}} = -\log Q(y_t \mid y_{<t})$ | `compute_ce_loss` in `losses.py` |
| **Prompt Masking (`-100`)** | We only want the student penalized for predicting the *solution*, not memorizing the phrasing of the *question*. | Labels at prompt positions set to `-100` (ignored by PyTorch `cross_entropy`). | `data.py`, `train.py` |
| **Temperature Scaling ($\tau$)** | Divides logits by $\tau > 1$ before softmax to reveal the teacher's "dark knowledge" (2nd, 3rd, 4th best tokens). Multiply KL loss by $\tau^2$ so gradient scale stays constant. | $P_\tau = \text{softmax}(z_T / \tau), \quad \mathcal{L} \propto \tau^2 D_{\text{KL}}$ | `compute_topk_kl_loss` in `losses.py` |
| **Forward KL ($D_{\text{KL}}(P \| Q)$)** | **Mode-covering:** heavily penalizes student if $Q(x) \approx 0$ wherever teacher has $P(x) > 0$. Can make small students spread probability too thinly. | $\sum_x P(x) \log \frac{P(x)}{Q(x)}$ | `kl_type="forward"` in `losses.py` |
| **Reverse KL ($D_{\text{KL}}(Q \| P)$)** | **Mode-seeking:** heavily penalizes student if it puts mass where teacher puts $\approx 0$. Helps small generative students lock onto sharp, reliable reasoning modes. | $\sum_x Q(x) \log \frac{Q(x)}{P(x)}$ | `kl_type="reverse"` in `losses.py` |
| **Sequence-Level KD + Rejection Sampling** | Generate solutions from the Teacher, keep only those whose final answer matches ground truth, and distill on them. Gives student cleaner, teacher-aligned reasoning steps. | Filter teacher rollouts by `extract_answer(pred) == gold`. | `teacher_cache.py` |

---

## 4. JEPA & Hybrid LLM-JEPA

| Concept | Intuition | Math / Mechanism | Where in Code |
| :--- | :--- | :--- | :--- |
| **Input-Space vs. Latent-Space Prediction** | Generative LLMs predict raw tokens (wasting capacity on irrelevant phrasing). JEPA predicts the *abstract semantic vector* of a target view from a context view. | Predict $\hat{z}_y = \text{Pred}(\text{Enc}(x))$ to match $z_y = \text{Enc}(y)$. | `losses.py` (`compute_jepa_loss`) |
| **Multi-View Text Pairs** | Math reasoning naturally has two views of the same underlying concept: **View 1** = Question ($x$), **View 2** = Solution ($y$). | Encode View 1 and View 2 separately (no cross-attention leakage between them). | `train.py` |
| **`[PRED]` Predictor Tokens** | Instead of adding a separate MLP module (which would change parameter count), append $k$ special `[PRED]` tokens to View 1. Self-attention over `[Question, [PRED]_1..k]` *is* the nonlinear predictor! | $\hat{z}_y = h_{\text{last}}(\text{last } \texttt{[PRED]})$, $z_y = h_{\text{last}}(\text{last Solution token})$ | `train.py`, `losses.py` |
| **Cosine Similarity JEPA Loss** | LLM-JEPA (Huang, LeCun, Balestriero) showed cosine distance beats MSE and InfoNCE for language. | $\mathcal{L}_{\text{JEPA}} = 1 - \frac{\hat{z}_y \cdot \text{sg}(z_y)}{\|\hat{z}_y\| \|\text{sg}(z_y)\|}$ | `compute_jepa_loss` in `losses.py` |
| **Stop-Gradient (`sg`) & Anti-Collapse** | Without safeguards, JEPA could cheat by outputting the exact same constant vector for every input ("representation collapse"). `sg(z_y)` + joint LM/KD loss prevent collapse. | Target view is `.detach()`ed; we log `embed_std` (per-dimension std) & effective rank every step to verify healthy variance. | `losses.py`, `train.py` |
| **Combined Hybrid Objective** | Setting $\lambda = 0$ recovers Standard KD; $\lambda > 0$ activates LLM-JEPA with **identical inference parameters**. | $\mathcal{L} = (1-\alpha)\mathcal{L}_{\text{CE}} + \alpha \mathcal{L}_{\text{KL}} + \lambda \mathcal{L}_{\text{JEPA}}$ | `train.py` |
| **JEPA Latent Reranking (Bonus Inference Use)** | Uses the JEPA predictor actively at test time: sample $N$ candidate solutions and pick the one whose embedding $z_{y_i}$ best matches $\hat{z}_y$. | $\arg\max_i \cos(\hat{z}_y, z_{y_i})$ | `eval_math.py` (`--rerank-n`) |

---

## 5. Generalization & Scientific Evaluation

| Concept | What It Measures | How We Compute It | Where in Code |
| :--- | :--- | :--- | :--- |
| **In-Distribution (ID) Accuracy** | Did the student learn the training distribution? | Exact numerical match on **GSM8K Test** (1,319 problems). | `eval_math.py` |
| **Out-of-Distribution (OOD) Generalization** | Did the student learn *math reasoning* or just *memorize GSM8K phrasing*? | Exact numerical match on **SVAMP** (structural/lexical perturbations) and **ASDiv** (diverse word problems). | `eval_math.py` |
| **Sample Efficiency Curve** | How much data does each method need to generalize? Directly answers our research question! | Train tuned Standard KD vs. tuned LLM-JEPA at **10%, 25%, 50%, 100%** of GSM8K train and plot ID & OOD accuracy vs. data %. | `scripts/run_sweep.py`, `scripts/analyze_results.py` |
| **Latent Linear Probing** | How linearly separable/structured are the frozen internal representations? | Freeze student, extract Question embeddings, train Ridge/Logistic regression to predict problem properties (e.g., answer magnitude / reasoning length) on OOD data. | `eval_probes.py` |
| **Linear CKA (Centered Kernel Alignment)** | How closely does a 344M student's representation geometry match the 4B Teacher's geometry (even though hidden dims differ: 1024 vs 2560)? | $\text{CKA}(X, Y) = \frac{\|Y^T X\|_F^2}{\|X^T X\|_F \|Y^T Y\|_F}$ on centered representations. | `eval_probes.py` |

---

## Self-Check Questions (Test Yourself!)
1. Why can't a *pure* JEPA model directly generate step-by-step math text, and how does *LLM-JEPA* keep identical inference parameter count?
2. Why do we multiply temperature-scaled KL loss by $\tau^2$?
3. When compressing a 4B teacher into a 344M student, why can Reverse KL behave differently from Forward KL?
4. What would happen to $\mathcal{L}_{\text{JEPA}} = 1 - \cos(\hat{z}_y, z_y)$ if we trained *only* with $\mathcal{L}_{\text{JEPA}}$ and removed both `stop_gradient` and the LM loss?
5. Why is Linear CKA needed instead of plain cosine similarity when comparing Student hidden states (`dim=1024`) to Teacher hidden states (`dim=2560`)?

---

## 6. Iteration 2 Addendum — Diagnostics & Anti-Collapse Fixes

| Concept | Plain-English Meaning | Why It Matters Here |
| :--- | :--- | :--- |
| **`val_ce`** | Cross-entropy loss on held-out unseen validation solutions ($e^{\text{val\_ce}}$ = perplexity). | Tracks generalization & detects when training starts overfitting. |
| **`<eos>` token** | Special End-of-Sequence token appended to every solution so the model knows when to stop generating. | Using only `<eos>` as the JEPA target makes it easy for the model to cheat with a generic "done" vector. |
| **`Format Rate`** | % of generated test answers that properly include `#### <number>`. | Measures recovery of structured math output (jumped `0% -> 91%` from init to ep 10). |
| **Soft JEPA Saturation** | When `cos_sim -> 0.999` (`jepa_loss -> 0.0008`) too early because both views converge to a generic shared direction. | Bad! Leaves near-zero JEPA gradient for later epochs (observed in Iteration 2, epochs 4–10). |
| **Mean-Pooled Target** | Averaging hidden vectors across *all* solution tokens instead of only `<eos>`. | Forces the target embedding to encode the actual reasoning steps, not just "end of text". |
| **InfoNCE (Contrastive)** | Pulls `(Question_i, Solution_i)` together while pushing `Question_i` away from other `Solution_j` in the batch. | Makes generic constant shortcuts impossible by requiring per-problem discrimination. |
| **VICReg** | Variance + Invariance + Covariance regularization (LeCun et al.). | Non-contrastive anti-collapse: forces each dimension to keep variance $\ge 1$ and decorrelates dimensions. |
