# Qwen3 Knowledge Distillation vs. LLM-JEPA Generalization Study

A hands-on learning & research project building on **[LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures](https://arxiv.org/abs/2509.14252)** (Huang, LeCun & Balestriero, 2025) and extending it to **Knowledge Distillation (KD)** — comparing standard token-level KD against Hybrid LLM-JEPA + KD at identical student parameter counts on a single **8 GiB NVIDIA RTX 5060**.

> **Relation to prior work:** The *LLM-JEPA* paper demonstrated that adding a JEPA latent-prediction objective improves standard Supervised Fine-Tuning (SFT) on reasoning tasks like GSM8K. This project tests the open follow-up question: *does LLM-JEPA provide the same generalization boost when stacked on top of logit-level Knowledge Distillation from a larger teacher (`Qwen3-4B`)?*

## Executive Summary & Key Findings

We distilled **`Qwen3-4B` (4-bit NF4)** into both a depth-pruned **`Qwen3-344M`** (`12/28` layers) and an unpruned **`Qwen3-0.6B`** (`596M`, **6.7× smaller & ~10× faster**) on GSM8K, evaluating in-distribution (**GSM8K**) and out-of-distribution (**SVAMP**, **ASDiv**) math reasoning plus internal representation geometry (**Linear CKA**).

### Headline Results (`Qwen3-4B -> Qwen3-0.6B`, 4 Epochs, <= 5.14 GiB Peak VRAM)

#### 250-Sample Dev Benchmark Comparison (`best` / `last`)

| Model (`Qwen3-0.6B`, 596M unless noted) | Best Val CE | GSM8K (ID) | SVAMP (OOD) | ASDiv (OOD) | 3-DS Avg | Linear CKA vs 4B | Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **4B Teacher (`Qwen3-4B`, 4-bit)** | — | **70.4%** | **78.0%** | **84.8%** | **77.7%** | `1.0000` | `152 tok/s` |
| **Zero-Shot `Qwen3-0.6B` Init** | — | 10.8% | 19.6% | 31.2% | 20.5% | `0.3376` | `1,490 tok/s` |
| **Standard KD (`best` / `last`)** | `0.7672` | 46.4% / 46.0% | 52.0% / 51.2% | 63.2% / 61.2% | 53.9% / 52.8% | **`0.6548`** | `1,493 tok/s` |
| **Self-Target LLM-JEPA (`best` / `last`)** | **`0.7643`** | 45.2% / 48.0% | 54.8% / 54.4% | 60.4% / 54.8% | 53.5% / 52.4% | `0.6526` | `1,492 tok/s` |
| **Predictive Latent Distillation (PLD, Iter 5 `best` / `last`)** | `0.7665` | **54.0%** / **53.6%** | **58.4%** / **58.0%** | **68.4%** / **66.4%** | **60.3%** / **59.3%** | `0.6547` | `1,492 tok/s` |

#### Full-Dataset Verification (3,868 Test Problems, `best` checkpoints)

| Benchmark (Full Test Split) | Examples | Standard KD | **Predictive Latent Distillation (PLD)** | Gain |
| :--- | ---: | ---: | ---: | ---: |
| **GSM8K** (In-Distribution) | 1,319 | 47.23% (623) | **52.99%** (699) | **+5.76 pts** (+76) |
| **SVAMP** (OOD) | 300 | 51.33% (154) | **60.33%** (181) | **+9.00 pts** (+27) |
| **ASDiv** (OOD) | 2,249 | 61.85% (1,391) | **66.21%** (1,489) | **+4.36 pts** (+98) |
| **Overall (Micro / Macro)** | **3,868** | **56.05% / 53.47%** | **61.25% / 59.84%** | **+5.20 / +6.37 pts** (+201) |

**Takeaways:**
1. **Predictive Latent Distillation (PLD) breaks past Standard KD on every benchmark:** Replacing the student's self-target View 2 with a **mean-centered frozen `Qwen3-4B` solution embedding** (mapped via a training-only, bias-free `1024 -> 2560` linear head) improved accuracy by **+5.76 pts on full GSM8K**, **+9.00 pts on full SVAMP**, and **+4.36 pts on full ASDiv** (+201 more solved problems across 3,868 test items) at **identical inference parameters and speed**.
2. **Mean-centering is essential for frozen `<eos>` targets:** Uncentered `teacher_s_emb` vectors had `0.966` off-diagonal cosine similarity across unrelated problems, causing a constant-mean shortcut (`pred_off_diag_sim = 0.999`, `jepa_cos_sim = 0.984`). Subtracting the training-set mean dropped validation `teacher_off_diag_sim` to `0.00037` and forced genuine problem-specific prediction (`val jepa_cos_sim = 0.365`, `pred_off_diag_sim = 0.017`, and positive answer-magnitude probe $R^2$).
3. **Self-Target JEPA vs. PLD:** Self-target LLM-JEPA (Iter 4) was capped by the 0.6B student's own representations and largely overlapped with soft-logit KD (`53.5%` vs `53.9%` 3-DS avg). PLD fixes both the target ceiling and training overhead (skipping View 2 + disabling gradient checkpointing cut training time by 35% to **41.7 min** at 5.14 GiB peak VRAM).

---

## Documentation & Reports
- [Final Research Report](docs/RESEARCH_REPORT.md) — Concise writeup of methodology, all 5 iterations (including Predictive Latent Distillation), and conclusions.
- [Experiment & Process Log](docs/EXPERIMENT_LOG.md) — Chronological record of every iteration, bug fix, and metric curve.
- [Master Concept Sheet](docs/CONCEPT_SHEET.md) — Study cheat-sheet mapping every LLM, KD, JEPA, and VRAM concept to code.
- Deep-Dive Guides: [01 Modern LLMs & Qwen3](docs/01_modern_llms_and_qwen3.md) | [02 Knowledge Distillation](docs/02_knowledge_distillation.md) | [03 JEPA, LLM-JEPA & PLD](docs/03_jepa_and_llm_jepa.md)

## Quickstart
```bash
# 1. Sync Python 3.12 + PyTorch cu128 environment
uv sync --extra dev --python 3.12

# 2. Run unit tests (16 tests)
uv run pytest -v

# 3. Cache offline Top-64 teacher logits & embeddings from Qwen3-4B (4-bit NF4, ~3.1 GiB VRAM)
uv run python -m jepa_distill.teacher_cache --teacher-model unsloth/Qwen3-4B-bnb-4bit --output-dir data/teacher_cache

# 4. Run Iteration 4 (Qwen3-0.6B Standard KD vs. Self-Target LLM-JEPA)
bash scripts/run_iter4.sh

# 5. Run Iteration 5 (Qwen3-0.6B Predictive Latent Distillation / Centered Teacher-Target JEPA)
bash scripts/run_iter5.sh
```
