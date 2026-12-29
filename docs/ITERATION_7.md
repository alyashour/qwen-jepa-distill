# Iteration 7 Proposals: Predictive Latent Distillation Target Ablations

## Motivation
Iterations 5 and 6 showed that both frozen-teacher PLD variants beat Standard KD on every full-dataset benchmark, with a clear split between the two targets:
- **Centered `<eos>` (Iter 5)** gave the highest math accuracy and flipped the answer-magnitude linear probe positive.
- **Centered full-solution mean (Iter 6)** gave lower validation KL and higher teacher CKA, but lower math accuracy than centered `<eos>`.

Below are the candidate options for Iteration 7.

## Options

### Option A: Dual `[PRED]` Targets
Use both `[PRED]` tokens that are already appended to every question, each with its own training-only bias-free linear head (`1024 -> 2560`):
- `[PRED]_1` predicts the centered full-solution average (`teacher_s_mean_emb`).
- `[PRED]_2` (which causally attends to `[PRED]_1`) predicts the centered final `<eos>` state (`teacher_s_emb`).
- Total JEPA loss is `0.5 * loss_1 + 0.5 * loss_2` so the overall JEPA weight stays unchanged.
- **Setup cost:** Zero re-caching (both targets are already in `data/teacher_cache/`).

### Option B: Tail-Window Mean Pooling (Last $n$ Non-`<eos>` Tokens)
Mean-pool only the last $n$ solution tokens before `<eos>` (e.g., $n = 8$ or $16$, covering the final calculation step and `#### <answer>`), then train-mean center.
- Drops early question-restatement prose without relying on a single `<eos>` token.
- Under cosine similarity, summing the last $n$ tokens is mathematically identical to averaging them because cosine similarity normalizes vector length.
- **Setup cost:** One ~7.5 min `Qwen3-4B` cache augmentation pass.

### Option C: Concatenated Teacher Target (`[centered_mean, centered_eos]`)
L2-normalize and concatenate both centered teacher targets into a single `5120`-dim vector predicted from `[PRED]_2` via one bias-free `1024 -> 5120` linear layer.
- Tests whether predicting a single joint target matches or beats splitting across two `[PRED]` tokens.
- **Setup cost:** Zero re-caching.

### Option D: Robustness & Loss-Weight Checks
- Repeat centered `<eos>` PLD with a second random seed (`seed=123`) to measure run-to-run variance.
- Sweep `jepa_weight` over `{0.25, 0.5, 1.0}`, since mean-centering increases the effective JEPA loss scale compared to uncentered runs.

## Screening Note
Validation CE and KL alone did not rank Iteration 5 above Iteration 6, even though it ultimately proved better. Any 1–2 epoch screening run should be judged by running a fast 250-sample eval on GSM8K, SVAMP, and ASDiv after Epoch 2 rather than relying on loss curves alone.
