# qwen-jepa-distill

This repo compares three ways of distilling `Qwen3-4B` into `Qwen3-0.6B` for math reasoning on a single 8 GB RTX 5060: standard logit distillation (`CE + Reverse KL`), self-target LLM-JEPA, and **Predictive Latent Distillation (PLD)**. Every student keeps the exact same 596M-parameter architecture and inference speed.

## The comparison

[LLM-JEPA](https://arxiv.org/abs/2509.14252) showed that predicting solution embeddings from question tokens improves fine-tuning on math tasks. We wanted to see if that gain still holds when you already have soft teacher logits from a 4B model, and what happens when the JEPA target comes from the teacher instead of the student.

We cached Top-64 token log-probs and solution embeddings from 4-bit `Qwen3-4B` across all 7,473 GSM8K training problems once offline. Then we trained `Qwen3-0.6B` for 4 epochs under matched hyperparameters (`batch_size=1`, `grad_accum=16`, `lr=5e-5`, `kd_alpha=0.5`, `temperature=2.0`, `seed=42`) across three setups:

- **Standard KD:** Next-token cross-entropy plus Reverse KL against the cached Top-64 teacher distribution.
- **Self-Target LLM-JEPA:** Standard KD plus a cosine loss where the student reads `Question + [PRED]_1 [PRED]_2` and predicts its own mean-pooled solution embedding.
- **Predictive Latent Distillation (PLD):** Standard KD plus a cosine loss where the student projects its `[PRED]` hidden state through a training-only, bias-free linear layer (`1024 -> 2560`) to predict the frozen `Qwen3-4B` solution embedding, mean-centered across the training set.

Self-target LLM-JEPA matched standard KD on 250-sample dev splits (53.5% vs 53.9% average across GSM8K, SVAMP, and ASDiv). The 0.6B student was predicting its own limited representations. Switching to frozen teacher targets with PLD fixed that ceiling and removed the View-2 forward pass, cutting 4-epoch training time from 64 minutes down to 41.7 minutes at 5.14 GB peak VRAM.

## Full-dataset results

Evaluated on the full test splits (3,868 problems total, greedy decoding at `batch_size=32`) using the best validation-CE checkpoint from each 4-epoch run:

| Benchmark | Split | Examples | Standard KD | Predictive Latent Distillation (PLD) | Delta |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **GSM8K** | In-distribution | 1,319 | 47.23% (623) | **52.99%** (699) | **+5.76 pts** (+76) |
| **SVAMP** | OOD | 300 | 51.33% (154) | **60.33%** (181) | **+9.00 pts** (+27) |
| **ASDiv** | OOD | 2,249 | 61.85% (1,391) | **66.21%** (1,489) | **+4.36 pts** (+98) |
| **Total (Micro / Macro)** | | **3,868** | **56.05% / 53.47%** | **61.25% / 59.84%** | **+5.20 / +6.37 pts** (+201) |

Both models run at the same inference speed (`1,825 tok/s` on GSM8K and `2,140 tok/s` on ASDiv). The projection layer and `[PRED]` tokens are dropped after training.

One detail mattered a lot. Raw `Qwen3-4B` `<eos>` embeddings already have `0.966` pairwise cosine similarity across unrelated math problems because of shared end-of-sequence anisotropy. In an uncentered test run, the projection head collapsed straight to the average vector (`pred_off_diag_sim = 0.999`, `jepa_cos_sim = 0.984`) by step 214. Subtracting the training-set mean vector from `teacher_s_emb` dropped validation off-diagonal target similarity to `0.0004`, forcing the student to predict problem-specific structure (`val jepa_cos_sim = 0.365`, `pred_off_diag_sim = 0.017`).

## Running the experiments

```bash
# 1. Install dependencies (Python 3.12 + PyTorch cu128)
uv sync --extra dev --python 3.12

# 2. Run unit tests (16 tests)
uv run pytest -v

# 3. Cache offline Top-64 logits and embeddings from Qwen3-4B (~3.1 GB VRAM)
uv run python -m jepa_distill.teacher_cache \
  --teacher-model unsloth/Qwen3-4B-bnb-4bit \
  --output-dir data/teacher_cache

# 4. Run Standard KD and Self-Target LLM-JEPA (Iteration 4)
bash scripts/run_iter4.sh

# 5. Run Predictive Latent Distillation (Iteration 5)
bash scripts/run_iter5.sh
```

## Notes and docs

- [docs/RESEARCH_REPORT.md](docs/RESEARCH_REPORT.md): Full breakdown of all 5 iterations, including the earlier pruned 344M runs and the InfoNCE vs Cosine ablation.
- [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md): Chronological run log with validation curves, VRAM numbers, and failure diagnostics.
- [docs/CONCEPT_SHEET.md](docs/CONCEPT_SHEET.md): Reference mapping each distillation and JEPA concept to the codebase.
- Background notes: [Qwen3 architecture](docs/01_modern_llms_and_qwen3.md), [Knowledge Distillation](docs/02_knowledge_distillation.md), [JEPA, LLM-JEPA, and PLD](docs/03_jepa_and_llm_jepa.md).
