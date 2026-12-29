# 03 — JEPA & LLM-JEPA for Language Reasoning

## The Core Idea Behind JEPA
Yann LeCun's **Joint-Embedding Predictive Architecture (JEPA)** asks a simple question:
> *Why force a model to predict every unpredictable surface detail (pixels in video, exact wording in prose) when intelligence is about predicting abstract meaning?*

In a JEPA:
1. A **Context Encoder** maps observed input $x$ to a latent representation $z_x$.
2. A **Target Encoder** maps the target $y$ to a latent representation $z_y$.
3. A **Predictor** maps $z_x \to \hat{z}_y$ to match $z_y$ **in latent space**, never reconstructing raw pixels or tokens.

## Why Pure JEPA Can't Directly Generate Text—and How LLM-JEPA Solves It
A pure JEPA has no text decoder, so it cannot write out `"Step 1: 12 * 5 = 60..."`.
**LLM-JEPA** (Huang, LeCun & Balestriero, *arXiv:2509.14252*) bridges generative LLMs and JEPA with a remarkably clean trick:

1. **Multi-View Split:** Take a `(Question, Solution)` pair:
   - **View 1 (Context):** `Question + [PRED]_1 ... [PRED]_k`
   - **View 2 (Target):** `Solution`
2. **Shared Backbone as Encoder + Predictor:**
   - Pass View 1 through the Student Transformer $\to$ take the final hidden state at the last `[PRED]` token as $\hat{z}_y$.
   - Pass View 2 through the *same* Student Transformer (under `torch.no_grad()` / `.detach()` stop-gradient) $\to$ take the final hidden state at the last Solution token as $z_y$.
3. **Cosine Alignment Loss:**
   $$\mathcal{L}_{\text{JEPA}} = 1 - \cos(\hat{z}_y, \text{stop\_grad}(z_y))$$
4. **Joint Training with Distillation:**
   $$\mathcal{L}_{\text{total}} = (1 - \alpha)\mathcal{L}_{\text{CE}} + \alpha \mathcal{L}_{\text{KL}} + \lambda \mathcal{L}_{\text{JEPA}}$$

### Why This Is Scientifically Clean
- **Exact parameter parity:** At inference time, `[PRED]` tokens aren't needed for greedy generation—the Standard KD student ($\lambda = 0$) and LLM-JEPA student ($\lambda > 0$) have the **exact same 344M parameters**.
- **Built-in collapse protection:** The LM/KD objective anchors the representation space so embeddings cannot collapse to a trivial constant, and we continuously monitor `embed_std` (per-dimension standard deviation across the batch) as a collapse alarm.
- **Bonus Inference-Time Predictor Use (JEPA Latent Reranking):** If we sample $N$ candidate solutions, we *can* run `[Question + [PRED]]` once to get $\hat{z}_y$ and pick the candidate solution whose latent $z_{y_i}$ has the highest cosine similarity to $\hat{z}_y$!

## Extension: Predictive Latent Distillation (PLD)
When distilling from a larger teacher (`Qwen3-4B` $\to$ `Qwen3-0.6B`), standard self-target LLM-JEPA is bounded by the student's own representation quality on View 2. **Predictive Latent Distillation (PLD)** replaces the student View-2 target with the **frozen teacher's** mean-centered solution embedding:

1. **View 1 only (no student View 2):** Pass `Question + [PRED]_1 ... [PRED]_k` through the student backbone to get `pred_emb` (dim `1024`).
2. **Training-only bias-free projection:** Map `pred_emb` into teacher hidden space via `pred_proj = W @ pred_emb` (`nn.Linear(1024, 2560, bias=False)`). Keeping `bias=False` and linear prevents a bias shortcut or MLP from absorbing the mapping; the layer is dropped at inference time.
3. **Train-mean centering:** Subtract the training-set mean $\mu$ from the frozen teacher embedding (`target = teacher_s_emb - mu`) before computing `1 - cos_sim(pred_proj, target)`. This removes the shared `<eos>` anisotropy direction (dropping off-diagonal target similarity from `0.966` to `0.0004`) so the student must predict problem-specific solution structure.

In Iteration 5, PLD improved full-dataset accuracy over Standard KD by **+5.76 pts on GSM8K**, **+9.00 pts on SVAMP**, and **+4.36 pts on ASDiv** (+201 more solved problems out of 3,868) with zero inference overhead.
