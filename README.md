# Qwen3 Knowledge Distillation vs. LLM-JEPA Generalization Study

A hands-on learning & research project building on **[LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures](https://arxiv.org/abs/2509.14252)** (Huang, LeCun & Balestriero, 2025) and extending it to **Knowledge Distillation (KD)** — comparing standard token-level KD against Hybrid LLM-JEPA + KD at identical student parameter counts on a single **8 GiB NVIDIA RTX 5060**.

> **Relation to prior work:** The *LLM-JEPA* paper demonstrated that adding a JEPA latent-prediction objective improves standard Supervised Fine-Tuning (SFT) on reasoning tasks like GSM8K. This project tests the open follow-up question: *does LLM-JEPA provide the same generalization boost when stacked on top of logit-level Knowledge Distillation from a larger teacher (`Qwen3-4B`)?*

## Executive Summary & Key Findings

We distilled **`Qwen3-4B` (4-bit NF4)** into both a depth-pruned **`Qwen3-344M`** (`12/28` layers) and an unpruned **`Qwen3-0.6B`** (`596M`, **6.7× smaller & ~10× faster**) on GSM8K, evaluating in-distribution (**GSM8K**) and out-of-distribution (**SVAMP**, **ASDiv**) math reasoning plus internal representation geometry (**Linear CKA**).

### Headline Results (`Qwen3-4B -> Qwen3-0.6B`, 4 Epochs, 4.53 GiB Peak VRAM)

| Model (`Qwen3-0.6B`, 596M unless noted) | Best Val CE | GSM8K (ID) | SVAMP (OOD) | ASDiv (OOD) | 3-DS Avg | Linear CKA vs 4B | Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4B Teacher (`Qwen3-4B`, 4-bit)** | — | **70.4%** | **78.0%** | **84.8%** | **77.7%** | `1.0000` | `152 tok/s` |
| **Zero-Shot `Qwen3-0.6B` Init** | — | 10.8% | 19.6% | 31.2% | 20.5% | `0.3376` | `1,490 tok/s` |
| **Standard KD (`best` / `last`)** | `0.7672` | 46.4% / 46.0% | 52.0% / 51.2% | **63.2%** / **61.2%** | **53.9%** / **52.8%** | **`0.6548`** | `1,493 tok/s` |
| **Mean-Pooled Cosine LLM-JEPA (`best` / `last`)** | **`0.7643`** | 45.2% / **48.0%** | **54.8%** / **54.4%** | 60.4% / 54.8% | 53.5% / 52.4% | `0.6526` | `1,492 tok/s` |

**Takeaways:**
1. **Strong Compression:** Distilling `Qwen3-4B -> Qwen3-0.6B` jumped accuracy from **20.5% $\to$ 53.9%** (**4.4×** on GSM8K) and doubled Teacher CKA (`0.338 -> 0.655`) at **~10× faster inference**.
2. **Cosine vs. InfoNCE & `<eos>` Saturation:** Across 4 iterations, we caught `<eos>` soft saturation (`cos=0.999`), independently reproduced *LLM-JEPA*'s finding that **Cosine beats InfoNCE** for generative LLMs (InfoNCE raised CKA to `0.5416` but hurt text generation), and fixed saturation cleanly via **mean-pooled non-`<eos>` targets** (`cos=0.964`).
3. **JEPA + KD Overlap:** On top of soft-logit KD, Mean-Pooled Cosine LLM-JEPA beat Standard KD on **val CE**, **SVAMP OOD perturbation robustness (+2.8% to +3.2%)**, and **late-epoch GSM8K (+2.0%)**, while Standard KD led on **ASDiv** and trained **1.8× faster** — showing that soft teacher logits already provide strong regularization that partially overlaps with JEPA.

---

## Documentation & Reports
- [Final Research Report](docs/RESEARCH_REPORT.md) — Concise writeup of methodology, all 4 iterations, and conclusions.
- [Experiment & Process Log](docs/EXPERIMENT_LOG.md) — Chronological record of every iteration, bug fix, and metric curve.
- [Master Concept Sheet](docs/CONCEPT_SHEET.md) — Study cheat-sheet mapping every LLM, KD, JEPA, and VRAM concept to code.
- Deep-Dive Guides: [01 Modern LLMs & Qwen3](docs/01_modern_llms_and_qwen3.md) | [02 Knowledge Distillation](docs/02_knowledge_distillation.md) | [03 JEPA & LLM-JEPA](docs/03_jepa_and_llm_jepa.md)

## Quickstart
```bash
# 1. Sync Python 3.12 + PyTorch cu128 environment
uv sync --extra dev --python 3.12

# 2. Run unit tests (12 tests)
uv run pytest -v

# 3. Cache offline Top-64 teacher logits from Qwen3-4B (4-bit NF4, ~3.1 GiB VRAM)
uv run python -m jepa_distill.teacher_cache --teacher-model unsloth/Qwen3-4B-bnb-4bit --output-dir data/teacher_cache

# 4. Run Iteration 4 (Qwen3-0.6B Standard KD vs. Mean-Pooled Cosine LLM-JEPA)
bash scripts/run_iter4.sh
```
