# 02 — Knowledge Distillation for Modern LLMs

## From SFT to Knowledge Distillation
In **Supervised Fine-Tuning (SFT)**, every answer token has a one-hot target: probability `1.0` on the ground-truth word, `0.0` everywhere else.

In **Knowledge Distillation (KD)**, a larger **Teacher** ($P$) supervises a smaller **Student** ($Q$) in two complementary ways:
1. **Sequence-Level KD:** The teacher generates clean, step-by-step solutions (filtered by ground-truth correctness, called *rejection sampling*).
2. **Logit-Level KL Distillation:** At every answer token, the student matches the teacher's *soft probability distribution* over the vocabulary, softened by temperature $\tau \ge 1$:
   $$P_\tau = \text{softmax}(z_T / \tau), \qquad Q_\tau = \text{softmax}(z_S / \tau)$$

### Why Multiply KL Loss by $\tau^2$?
Dividing logits by $\tau$ shrinks the gradient with respect to the student's logits by $1/\tau^2$. Multiplying the KL term by $\tau^2$ restores the original gradient scale so $\alpha$ stays meaningful as you tune $\tau$.

## Forward KL vs. Reverse KL
Let $P$ be the Teacher and $Q$ be the Student:

- **Forward KL** $D_{\text{KL}}(P \| Q) = \sum_x P(x) \log \frac{P(x)}{Q(x)}$ (**Mode-Covering**):
  - Huge penalty whenever $P(x) > 0$ and $Q(x) \approx 0$.
  - Forces the small student to spread probability mass over *every* phrasing the teacher might use.
- **Reverse KL** $D_{\text{KL}}(Q \| P) = \sum_x Q(x) \log \frac{Q(x)}{P(x)}$ (**Mode-Seeking**):
  - Huge penalty whenever $Q(x) > 0$ and $P(x) \approx 0$.
  - Lets the small student focus tightly on the teacher's sharpest, most reliable mode—often yielding better generation quality in small LLMs (MiniLLM, DistiLLM).

## Offline Top-$K$ Logit Caching (How We Fit 4B $\to$ 344M on 8 GiB VRAM)
Storing full 151,936-dim teacher logits for 7,473 examples $\times$ 250 tokens would take **~560 GB** of disk!
Instead, because teacher distributions are peaked, the **top $K=64$ tokens** hold >99% of the probability mass. We save:
- `topk_ids`: `int32` indices of the top 64 tokens,
- `topk_logprobs`: `float16` log-probabilities of those 64 tokens.

During student training, we form a $(K+1)$-way distribution by placing the remaining tail probability $p_{\text{tail}} = \max(1 - \sum_{i=1}^K P_i, \epsilon)$ into a single tail bucket, and compute exact Forward or Reverse KL over those $K+1$ buckets—using only **~250 MB** of disk and **0 GiB** of teacher VRAM during training!
