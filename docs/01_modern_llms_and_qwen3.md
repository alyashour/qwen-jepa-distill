# 01 — Modern LLMs & the Qwen3 Architecture

## What Changed Since the Original 2017 Transformer?
You already know the classic Transformer (multi-head attention + sinusoidal positional encodings + LayerNorm + ReLU FFN). Modern LLMs like **Qwen3** keep the same core decoder-only skeleton, but upgrade five key pieces for stability, speed, and memory efficiency:

1. **Pre-Norm with RMSNorm:** Normalization happens *before* attention and MLP (not after), using Root Mean Square Normalization (drops mean subtraction—faster and equally effective).
2. **RoPE (Rotary Positional Embeddings):** Instead of adding position vectors to token embeddings, Qwen3 rotates Query and Key vectors by angles proportional to token position. The dot product $q_m^T k_n$ naturally depends on relative distance $(m - n)$.
3. **Grouped-Query Attention (GQA):** In `Qwen3-0.6B`, there are **16 Query heads** but only **8 Key/Value heads** (each KV head serves 2 Q heads). This cuts KV-cache memory in half during generation.
4. **QK-Norm:** Qwen3 applies RMSNorm directly to Q and K projections per head before computing attention scores, preventing attention logit explosions during training.
5. **SwiGLU Feedforward Network:** Replaces `Linear -> ReLU -> Linear` with a gated block `(SiLU(x W_gate) * (x W_up)) W_down`.

## Exact Parameter Anatomy of `Qwen/Qwen3-0.6B` $\to$ Our 344M Student
- `vocab_size = 151,936`, `hidden_size = 1024`, tied embeddings (`embed_tokens` + `lm_head`): **~155.6M params**
- Each of the 28 decoder layers (`intermediate_size = 3072`, 16 Q / 8 KV heads, `head_dim = 128`): **~15.73M params**
- Total `Qwen3-0.6B`: $155.6\text{M} + 28 \times 15.73\text{M} \approx \mathbf{596\text{M}}$ params.
- **Depth-Pruned Student (12 layers):** $155.6\text{M} + 12 \times 15.73\text{M} \approx \mathbf{344\text{M}}$ params (~11.6$\times$ smaller than `Qwen3-4B`).

## Why Depth Pruning Works (and Why We Always Keep Layer 0 and the Last Layer)
In deep Transformers, early layers handle syntax/tokenization and final layers map abstract features back to vocabulary logits, while **middle layers** perform iterative refinement that often has high cosine similarity between input and output ($h_\ell \approx h_{\ell-1}$). Pruning middle layers drops redundant refinement capacity—hurting reasoning accuracy right away, which gives **Knowledge Distillation** and **LLM-JEPA** a clean, measurable recovery task without spending weeks pretraining English grammar from scratch.
