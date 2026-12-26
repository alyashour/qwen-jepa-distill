# Walkthrough: Qwen3 Knowledge Distillation vs. LLM-JEPA Project

## What Was Built

### 1. Learning Guides & Master Concept Sheet
- [CONCEPT_SHEET.md](docs/CONCEPT_SHEET.md) — Master cheat sheet mapping every LLM, VRAM systems, Knowledge Distillation, LLM-JEPA, and evaluation concept directly to the codebase, plus self-check questions.
- [01_modern_llms_and_qwen3.md](docs/01_modern_llms_and_qwen3.md) — GQA, RoPE, RMSNorm, QK-Norm, SwiGLU, tied embeddings, and depth pruning.
- [02_knowledge_distillation.md](docs/02_knowledge_distillation.md) — SFT vs. KD, temperature scaling ($\tau^2$), Forward vs. Reverse KL, and $(K+1)$-bucket Top-$K$ caching.
- [03_jepa_and_llm_jepa.md](docs/03_jepa_and_llm_jepa.md) — JEPA paradigm, multi-view `(Question + [PRED], Solution)` alignment, collapse monitoring, and JEPA latent reranking.

### 2. Core Pipeline (`src/jepa_distill/`)
- [data.py](src/jepa_distill/data.py) — Unified GSM8K (ID), SVAMP (OOD), and ASDiv (OOD) loaders, deterministic subsampling, and numerical answer extraction/matching.
- [prune.py](src/jepa_distill/prune.py) — Uniform & block-importance depth pruning of `Qwen/Qwen3-0.6B` (`28 -> 12` layers, `596.0M -> 344.4M` unique params), including `self_attn.layer_idx` remapping and `config.layer_types` slicing for `transformers 5.x`.
- [teacher_cache.py](src/jepa_distill/teacher_cache.py) — Offline 4-bit NF4 `unsloth/Qwen3-4B-bnb-4bit` caching of Top-64 log-probs and pooled teacher embeddings into sharded `.pt` files.
- [losses.py](src/jepa_distill/losses.py) — Prompt-masked CE loss, $(K+1)$-bucket Top-$K$ Forward/Reverse KL loss, and cosine-similarity LLM-JEPA loss with stop-gradient and batch embedding-std collapse diagnostics.
- [train.py](src/jepa_distill/train.py) — Readable pure-PyTorch training loop (`bf16`, gradient checkpointing, `AdamW8bit`, cosine LR warmup, JSONL logging, best-checkpoint saving).
- [eval_math.py](src/jepa_distill/eval_math.py) — Batched greedy math accuracy evaluator + optional **JEPA Latent Reranking** (`--rerank-n`).
- [eval_probes.py](src/jepa_distill/eval_probes.py) — Linear CKA vs. Teacher, Ridge linear probes, and representation effective rank.
- [run_sweep.py](scripts/run_sweep.py) & [analyze_results.py](scripts/analyze_results.py) — 10%/25%/50%/100% sample-efficiency sweep runner and summary table / matplotlib plot generator.

---

## Verification Results (NVIDIA RTX 5060, 8 GiB VRAM)

### Automated Unit Tests
- `uv run pytest -v` $\to$ **11 / 11 passed in 1.51s** (`test_eval_parser.py`, `test_losses.py`, `test_prune.py`).

### End-to-End Hardware Smoke Test (Total Time: **59 seconds**)

| Stage | Result | Peak VRAM | Notes |
| :--- | :--- | ---: | :--- |
| **Depth Pruning (`prune.py`)** | `596.0M -> 344.4M` unique params (`28 -> 12` layers) | ~1.3 GiB | Kept `[0, 2, 5, 7, 10, 12, 15, 17, 20, 22, 25, 27]` |
| **Teacher Cache (`teacher_cache.py`, 32 samples)** | 32 records cached to `data/teacher_cache_smoke/` | **2.91 GiB** | `unsloth/Qwen3-4B-bnb-4bit`, Top-64 log-probs |
| **Standard KD (`smoke_kd.yaml`, 1 ep / 7 steps)** | `val_ce = 5.390` in **3.9s** | **3.27 GiB** | `bf16` + `AdamW8bit` + grad checkpointing |
| **LLM-JEPA KD (`smoke_jepa.yaml`, 1 ep / 7 steps)** | `val_ce = 4.834`, `jepa_loss: 0.527 -> 0.063`, `cos_sim: 0.473 -> 0.937` in **4.6s** | **3.92 GiB** | `pred_embed_std = 0.231` (healthy, no collapse) |
| **Math Eval (`eval_math.py`, 8 GSM8K test)** | **531.9 tok/s**, 12.5% after just 7 smoke steps | ~1.4 GiB | Generation + parsing verified |
| **Probes & CKA (`eval_probes.py`, 32 samples)** | `Linear CKA vs Teacher = 0.6211`, `effective_rank = 28.12 / 32` | ~1.2 GiB | Full representation geometry pipeline verified |
