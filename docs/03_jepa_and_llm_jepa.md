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
