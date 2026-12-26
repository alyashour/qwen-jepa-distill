# Qwen3 Knowledge Distillation vs. LLM-JEPA Generalization Study

A hands-on learning & research project comparing **Standard Token-Level Knowledge Distillation (KD)** against **Hybrid LLM-JEPA Knowledge Distillation** at identical student parameter count (~344M) on an **8 GiB NVIDIA RTX 5060**.

## Research Question
> At identical parameter count (~344M) and training compute, how much more efficient is an LLM-JEPA distilled student than a standard token-level distilled student at generalizing—both across data scales (10%/25%/50%/100% sample efficiency) and out-of-distribution (SVAMP, ASDiv) math reasoning?

## Learning Resources (Start Here!)
- [Concept Sheet](docs/CONCEPT_SHEET.md) — Master cheat-sheet of every concept, equation, and engineering choice in this repo, linked directly to the code.
- [01 — Modern LLMs & Qwen3 Architecture](docs/01_modern_llms_and_qwen3.md)
- [02 — Knowledge Distillation (SFT, KL, Forward vs. Reverse, Top-K)](docs/02_knowledge_distillation.md)
- [03 — JEPA & LLM-JEPA for Language Reasoning](docs/03_jepa_and_llm_jepa.md)

## Quickstart
```bash
# 1. Sync Python 3.12 + PyTorch cu128 environment
uv sync --extra dev

# 2. Run unit tests
uv run pytest -v

# 3. Create depth-pruned 344M student from Qwen3-0.6B (28 -> 12 layers)
uv run python -m jepa_distill.prune --num-layers 12 --output-dir checkpoints/qwen3_344m_init

# 4. Cache offline teacher outputs & Top-K logits from Qwen3-4B (4-bit NF4)
uv run python -m jepa_distill.teacher_cache --max-samples 32 --output-dir data/teacher_cache_smoke

# 5. Run smoke test for Standard KD and LLM-JEPA KD
uv run python -m jepa_distill.train --config configs/smoke_kd.yaml
uv run python -m jepa_distill.train --config configs/smoke_jepa.yaml

# 6. Evaluate & analyze
uv run python -m jepa_distill.eval_math --model-path checkpoints/smoke_jepa/best --dataset gsm8k --max-samples 16
uv run python scripts/analyze_results.py
```
