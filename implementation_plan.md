# Implementation Plan: Knowledge Distillation vs. LLM-JEPA Generalization Study

## Goal Description

This project is both a **hands-on learning track** (modern LLMs, Knowledge Distillation, and Joint-Embedding Predictive Architectures) and a **controlled ML research experiment** running locally on your **NVIDIA RTX 5060 (8 GiB VRAM)**.

### Research Question
> **At identical parameter count (~344M) and training compute, how much more efficient is an LLM-JEPA distilled student than a standard token-level distilled student at generalizing—both across data scales (sample efficiency) and out-of-distribution (OOD) math reasoning?**

### Experimental Setup (4-Way Comparison)

| Model | Params | Training Objective | Purpose |
| :--- | :--- | :--- | :--- |
| **Teacher (`Qwen/Qwen3-4B`)** | ~4.0B (4-bit NF4 for inference/caching) | Pretrained + Instruct | Upper-bound reference & distillation teacher |
| **Pruned Init (`Qwen3-344M-Init`)** | ~344M (12 of 28 layers from `Qwen3-0.6B`) | None (zero-shot) | Lower-bound starting point before distillation |
| **Standard KD Student (`Qwen3-344M-KD`)** | ~344M (exact same architecture) | $\mathcal{L}_{\text{CE}} + \alpha \mathcal{L}_{\text{KL}}$ (Top-$K$ Teacher logits) | Strong modern distillation baseline |
| **LLM-JEPA KD Student (`Qwen3-344M-JEPA`)** | ~344M (**identical inference params**) | $\mathcal{L}_{\text{CE}} + \alpha \mathcal{L}_{\text{KL}} + \lambda \mathcal{L}_{\text{JEPA}}$ | Hybrid LLM-JEPA student (Huang, LeCun & Balestriero) |

### How Hybrid LLM-JEPA Works (and Why It's Apples-to-Apples)

```mermaid
flowchart LR
    subgraph Train["Training Time (LLM-JEPA Student)"]
        Q["View 1: Question + k [PRED] tokens"] --> E1["Student Backbone (12-layer Qwen3)"]
        A["View 2: Solution text"] --> E2["Same Backbone (stop-grad target)"]
        E1 --> Zhat["Predicted Latent z_hat (at last [PRED])"]
        E2 --> Ztgt["Target Latent z_target (at last Solution token)"]
        Zhat --> JLoss["JEPA Loss: 1 - cos_sim(z_hat, stop_grad(z_target))"]
        Ztgt --> JLoss
        QA["Full Sequence: Question + Solution"] --> E3["Same Backbone + LM Head"]
        E3 --> KDLoss["Standard KD Loss: CE + alpha * KL(Teacher || Student)"]
    end
    subgraph Infer["Inference Time (Identical to Standard Student)"]
        IQ["Math Question"] --> IE["Student Backbone + LM Head (344M params)"] --> IA["Generated Step-by-Step Answer"]
    end
```

- **Zero extra parameters at inference:** Because LLM-JEPA uses the transformer's own self-attention over $k$ learnable/designated `[PRED]` tokens as the predictor (following *LLM-JEPA*), both students have the **exact same 344M parameters** at evaluation time.
- **No representation collapse:** Combining $\mathcal{L}_{\text{JEPA}}$ with $\mathcal{L}_{\text{CE}} + \alpha \mathcal{L}_{\text{KL}}$ plus `stop_gradient` on the target view prevents the trivial constant-vector collapse that plagues naive latent losses. We will also log embedding standard deviation and effective rank as explicit health metrics.

---

## User Review Required

> [!IMPORTANT]
> **RTX 5060 (Blackwell `sm_120`, 8 GiB VRAM) Constraints & Choices**
> 1. **Python & PyTorch environment:** Your system Python is 3.14.4, which does not yet have full ML wheel coverage (e.g., `bitsandbytes`, `torch` CUDA 12.8). We will use `uv` to create a clean project-local **Python 3.12** virtual environment with PyTorch `cu128` (required for Blackwell RTX 5060).
> 2. **Offline Teacher Caching (instead of loading Teacher + Student simultaneously):** Loading a 4B teacher + training a 344M student at the same time would squeeze 8 GiB VRAM. Instead, we run `Qwen3-4B` (4-bit NF4, ~2.6 GB VRAM) *once* offline to cache:
>    - Rejection-sampled concise step-by-step solutions on GSM8K train (7,473 examples, using Qwen3 non-thinking mode so sequences stay $\le 512$ tokens),
>    - **Top-$K$ ($K=64$) teacher log-probabilities** per token (~250 MB compressed on disk),
>    - **Teacher pooled hidden states** (~30 MB on disk) for representation-alignment analysis.
>    During student training, the student gets the full 8 GiB VRAM (~3.6 GB used with `bf16` + gradient checkpointing + `AdamW8bit`).
> 3. **Depth Pruning (`Qwen3-0.6B` 28 layers $\to$ 12 layers):** Keeps embeddings (~155.6M tied) + 12 transformer layers (~188.8M) = **~344M params** (~11.6$\times$ smaller than `Qwen3-4B`). This preserves English fluency and tokenizer compatibility with `Qwen3-4B` while creating a real capacity gap for distillation and JEPA to shine.

---

## Proposed Changes

We will scaffold a clean, modular Python repository in `/home/aly/Developer/jepa` alongside concise learning guides so every concept is clear as we build and run each stage.

### Component 1: Environment, Project Scaffolding & Learning Guides

#### [NEW] [pyproject.toml](file:///home/aly/Developer/jepa/pyproject.toml)
- Managed with `uv`, targeting Python 3.12.
- Dependencies: `torch` (`cu128` index), `transformers>=4.51`, `datasets`, `accelerate`, `bitsandbytes`, `safetensors`, `scikit-learn`, `matplotlib`, `pyyaml`, `tqdm`, `pytest`.

#### [NEW] [README.md](file:///home/aly/Developer/jepa/README.md)
- Quickstart commands, hardware budget table, and roadmap linking to the learning guides and experiment scripts.

#### [NEW] [docs/01_modern_llms_and_qwen3.md](file:///home/aly/Developer/jepa/docs/01_modern_llms_and_qwen3.md)
- Concise walkthrough of modern LLM building blocks used in Qwen3 (GQA, RoPE, SwiGLU, RMSNorm, QK-Norm, tied embeddings) and how depth-pruning affects representations.

#### [NEW] [docs/02_knowledge_distillation.md](file:///home/aly/Developer/jepa/docs/02_knowledge_distillation.md)
- Explains sequence-level KD vs. logit-level KD, temperature scaling $\tau$, Forward KL vs. Reverse KL, and why Top-$K$ offline logit caching recovers >99% of the full-vocab KL signal at a fraction of memory/disk cost.

#### [NEW] [docs/03_jepa_and_llm_jepa.md](file:///home/aly/Developer/jepa/docs/03_jepa_and_llm_jepa.md)
- Explains LeCun's JEPA paradigm (input-space vs. latent-space prediction, collapse prevention via EMA/stop-grad/asymmetry) and how *LLM-JEPA* adapts it to discrete text via multi-view `(Question + [PRED], Solution)` cosine alignment.

---

### Component 2: Data Pipeline & Offline Teacher Caching

#### [NEW] [src/jepa_distill/data.py](file:///home/aly/Developer/jepa/src/jepa_distill/data.py)
- Loads and normalizes math reasoning datasets into a unified `(question, solution, final_answer)` schema:
  - **Train / In-Distribution Test:** `openai/gsm8k` (`main` split: 7,473 train / 1,319 test).
  - **Out-of-Distribution (OOD) Generalization Tests:** `ChilleD/SVAMP` (1,000 test problems with surface/structural perturbations) and `EleutherAI/asdiv` (or `MU-NLPC/Calc-asdiv_a`, diverse grade-school word problems).
- Deterministic stratified subsampling helper for the **sample-efficiency curve** (`10%`, `25%`, `50%`, `100%` of GSM8K train).
- Robust final numerical answer parser (`#### <number>` + fallback regex normalization).

#### [NEW] [src/jepa_distill/teacher_cache.py](file:///home/aly/Developer/jepa/src/jepa_distill/teacher_cache.py)
- Loads `Qwen/Qwen3-4B` in 4-bit NF4 (`bitsandbytes`, `bf16` compute).
- Runs a single pass over GSM8K train to:
  1. Optionally generate concise teacher CoT solutions (with `enable_thinking=False` and ground-truth answer filtering, falling back to cleaned gold GSM8K solutions when wrong),
  2. Run teacher forward pass on `(question, solution)` to extract **Top-$K$ ($K=64$) token IDs (`int32`) and log-probs (`float16`)** on the solution tokens, plus last-layer pooled embeddings of question and solution views.
  3. Saves sharded `.pt` / `safetensors` cache files under `data/teacher_cache/` with resumable checkpointing so you never lose progress.

---

### Component 3: Depth-Pruned Student Builder

#### [NEW] [src/jepa_distill/prune.py](file:///home/aly/Developer/jepa/src/jepa_distill/prune.py)
- Downloads `Qwen/Qwen3-0.6B` (28 layers, `hidden_size=1024`, `intermediate_size=3072`).
- Supports two pruning strategies (configurable):
  - **Uniform strided selection** (default): keeps first layer, evenly spaced middle layers, and final layer (`12` layers total $\to$ **~344M params**).
  - **Block-importance (cosine similarity) selection**: measures layer input/output cosine similarity on a 128-sample calibration set and prunes the most redundant layers.
- Saves the pruned student checkpoint to `checkpoints/qwen3_344m_init/` and asserts exact parameter count and valid generation.

---

### Component 4: Distillation & LLM-JEPA Training Engine

#### [NEW] [src/jepa_distill/losses.py](file:///home/aly/Developer/jepa/src/jepa_distill/losses.py)
- **Token Cross-Entropy Loss** ($\mathcal{L}_{\text{CE}}$) masked strictly to solution tokens (prompt tokens ignored with `-100`).
- **Top-$K$ Knowledge Distillation Loss** ($\mathcal{L}_{\text{KL}}$):
  - Computes temperature-scaled student log-probs on the cached Top-$K$ teacher indices (+ residual tail bucket mass so probabilities sum to 1), supporting both **Forward KL** and **Reverse KL** with $\tau^2$ gradient scaling.
- **LLM-JEPA Latent Prediction Loss** ($\mathcal{L}_{\text{JEPA}}$):
  - Appends $k$ predictor tokens (`[PRED]`, initialized cleanly from unused/dedicated special tokens in Qwen3's vocabulary) to the Question view.
  - Extracts predicted latent $\hat{z}_y$ from the last `[PRED]` token's final hidden state, and target latent $z_y$ from the last token of the Solution view (detached via `.detach()` stop-gradient).
  - Computes $\mathcal{L}_{\text{JEPA}} = (1 - \cos(\hat{z}_y, \text{sg}(z_y)))$ (plus optional VICReg-style variance diagnostic logging to verify zero collapse).
  - Combined objective:
    $$\mathcal{L}_{\text{total}} = (1 - \alpha)\mathcal{L}_{\text{CE}} + \alpha \mathcal{L}_{\text{KL}} + \lambda \mathcal{L}_{\text{JEPA}}$$
    *(Setting $\lambda = 0$ gives the exact Standard KD baseline!)*

#### [NEW] [src/jepa_distill/train.py](file:///home/aly/Developer/jepa/src/jepa_distill/train.py)
- Clean, readable PyTorch training loop (no opaque black-box Trainer wrappers so you can actually *see* and learn every step of KD and JEPA!):
  - Mixed precision (`torch.bfloat16`), gradient checkpointing, gradient accumulation, cosine LR schedule with warmup, `AdamW8bit` (`bitsandbytes`).
  - Logs per-step loss breakdown (`ce_loss`, `kl_loss`, `jepa_loss`, `jepa_cos_sim`, `embed_std`, VRAM usage, tokens/sec) to JSONL + console.
  - Periodic validation on a held-out GSM8K validation split + best-checkpoint saving.

#### [NEW] [configs/](file:///home/aly/Developer/jepa/configs/)
- `base_kd.yaml`: Standard KD student config ($\lambda = 0$).
- `jepa_kd.yaml`: LLM-JEPA KD student config ($\lambda > 0$, $k$ `[PRED]` tokens).
- `smoke_test.yaml`: 32-example, 1-epoch fast sanity test config (<2 minutes on RTX 5060).

---

### Component 5: Hyperparameter Tuning & Sample-Efficiency Sweeps

#### [NEW] [scripts/run_sweep.py](file:///home/aly/Developer/jepa/scripts/run_sweep.py)
- **Stage A — Fair Independent Tuning (on 25% GSM8K train + val split for speed):**
  - Tune **Standard KD**: learning rate, KD weight $\alpha \in \{0.3, 0.5, 0.7\}$, temperature $\tau \in \{1.5, 2.0, 3.0\}$.
  - Tune **LLM-JEPA KD**: starting from best KD base (and allowing LR adjustment), tune JEPA weight $\lambda \in \{0.2, 0.5, 1.0\}$ and predictor token count $k \in \{1, 2, 4\}$.
- **Stage B — Sample-Efficiency & Generalization Curve:**
  - Train the tuned **Standard KD** and tuned **LLM-JEPA KD** models at **10%, 25%, 50%, and 100%** of GSM8K training data (with matched seeds and step/epoch budgets).

---

### Component 6: Evaluation, Latent Probing & Analysis

#### [NEW] [src/jepa_distill/eval_math.py](file:///home/aly/Developer/jepa/src/jepa_distill/eval_math.py)
- Greedy (`temperature=0`) batched generation evaluation on:
  - **GSM8K Test** (In-Distribution, 1,319 problems — or fast 250-sample dev subset during tuning, full 1,319 for final results),
  - **SVAMP** (OOD perturbation generalization, 1,000 problems),
  - **ASDiv** (OOD diverse math word problems).
- Reports exact-match accuracy, answer formatting validity rate, and inference tokens/sec.

#### [NEW] [src/jepa_distill/eval_probes.py](file:///home/aly/Developer/jepa/src/jepa_distill/eval_probes.py)
- Directly inspects *why* JEPA differs from standard KD in representation space:
  1. **Latent Linear Probe:** Freeze each model's backbone, extract question embeddings, and train a lightweight ridge/linear probe to predict problem properties (e.g., operation type / difficulty / answer magnitude) on OOD data.
  2. **Teacher Representation Alignment (Linear CKA):** Measures how closely each student's internal hidden representations align with the `Qwen3-4B` teacher's latent space.

#### [NEW] [scripts/analyze_results.py](file:///home/aly/Developer/jepa/scripts/analyze_results.py)
- Aggregates all JSONL metrics and eval results into:
  - Markdown comparison table (Teacher vs. Pruned Init vs. Standard KD vs. LLM-JEPA KD),
  - Plots saved to `results/plots/`:
    1. **Sample-Efficiency Curve** (ID & OOD accuracy vs. % training data),
    2. **Generalization Gap Chart** (ID vs. OOD drop for each model),
    3. **Training Dynamics & Embedding Health** (losses, cosine similarity, embedding std).

---

## Verification Plan

### Automated Tests
After building the codebase, we will create and run unit tests via:
```bash
uv run pytest tests/ -v
```
Covering:
- `tests/test_prune.py`: Verifies `Qwen3-0.6B` depth-pruning produces exact expected layer count, valid forward pass, and identical parameter count for KD and JEPA students.
- `tests/test_losses.py`: Verifies Top-$K$ KL divergence is non-negative and zero when student matches teacher, prompt tokens are properly masked (`-100`), and JEPA cosine loss has gradients flowing *only* through the context/predictor branch (stop-gradient verified on target view).
- `tests/test_eval_parser.py`: Verifies math answer extraction on diverse GSM8K/SVAMP/ASDiv formatting edge cases.

### End-to-End Hardware Smoke Test (RTX 5060, 8 GiB VRAM)
Before launching multi-hour caching or sweeps, we will run a fast end-to-end smoke test (~2–3 minutes):
1. Cache teacher logits on 32 GSM8K samples with `Qwen/Qwen3-4B` (4-bit) and confirm peak VRAM < 6 GB.
2. Prune `Qwen/Qwen3-0.6B` $\to$ 12 layers (`~344M`).
3. Run 1 epoch of `train.py --config configs/smoke_test.yaml` for both `base_kd` and `jepa_kd`, verifying:
   - Peak VRAM stays safely under 7.0 GiB,
   - Both `kl_loss` and `jepa_loss` decrease cleanly with no NaNs,
   - `eval_math.py` successfully generates and scores answers on 16 test items.

### Manual Verification
- Inspect sample generated math solutions side-by-side (`Teacher` vs. `Standard KD` vs. `LLM-JEPA KD`) on GSM8K and SVAMP to qualitatively see reasoning differences.
- Review the generated plots in `results/plots/` and confirm the findings answer the research question clearly.

---

## Iteration 5 Exploration Plan: Frozen Teacher-Target JEPA (Option A)

### Direction Summary
Instead of having `Qwen3-0.6B` predict its **own** pooled solution embedding (Iteration 4), `Qwen3-0.6B` reads `Question + [PRED]_1 [PRED]_2`, passes the resulting hidden state through a training-only linear projection layer, and predicts the **frozen `Qwen3-4B` teacher's** cached `teacher_s_emb` (`last_hidden[-1]`, dim `2560`).

### Additions
- **Training-only projection head:** Add a single trainable `nn.Linear(1024, 2560, bias=False)` mapping student `pred_emb` (`Qwen3-0.6B` hidden dim `1024`) into teacher hidden space (`Qwen3-4B` hidden dim `2560`).
  - **Why `bias=False` and linear (not an MLP):** With a frozen teacher target, the projection head cannot collapse the target, but it could still cheat in two ways:
    1. A **bias term** can learn to point in the average direction of all `teacher_s_emb` vectors and dominate the output, giving high cosine similarity while mostly ignoring `pred_emb` and starving the student backbone of gradient.
    2. A **deep/nonlinear MLP** can absorb too much of the question-to-solution transformation on its own instead of pushing that computation into `Qwen3-0.6B`'s transformer layers.
  - **Why keep it learnable at all:** Aside from the dimension mismatch (`1024` vs. `2560`), `Qwen3-0.6B` and `Qwen3-4B` have independently trained coordinate bases. A bias-free linear map aligns those bases while forcing all problem-specific information to come from `pred_emb`.
- **Optimizer registration:** Include the projection head's parameters in `build_optimizer` alongside `model.parameters()`. Drop the projection head at inference time.
- **Teacher target batching (`make_collate_fn`):** Stack `rec["teacher_s_emb"]` into `batch["teacher_s_emb"]` (shape `[B, 2560]`).
- **New experiment config:** Create `configs/iter5_qwen06b_teacher_jepa.yaml` mirroring `configs/iter4_qwen06b_jepa.yaml` (same `epochs`, `learning_rate`, `kd_alpha`, `jepa_weight`, `num_pred_tokens`, and `seed`) for an apples-to-apples comparison.
- **Sanity check metrics during training:** Log both positive cosine similarity (`pos_sim`) and **off-diagonal cosine similarity** (`off_diag_sim`, average similarity between `pred_proj` for *different* problems in a batch, plus the same statistic on `teacher_s_emb`).
  - If `pos_sim` is high **and** `off_diag_sim` is nearly as high, the projection head is effectively predicting the average teacher vector regardless of the question (or `teacher_s_emb` itself has low variance across problems).

### Changes
- **JEPA target source (`compute_and_backward_losses` in `src/jepa_distill/train.py`):** Replace the student View 2 forward pass with the pre-cached `batch["teacher_s_emb"]` from `Qwen3-4B` (already saved by `src/jepa_distill/teacher_cache.py`).
- **Prediction path:** Pass `pred_emb` (`v1_out.last_hidden_state[row_idx, v1_last]`) through the `nn.Linear(1024, 2560, bias=False)` projection head before calling `compute_jepa_loss(pred_proj, teacher_s_emb)`.
- **Target semantics (Option A first):** Reuse the already-cached `teacher_s_emb` (`last_hidden[-1]` from `Question + Solution`) with zero re-caching required. Only revisit `teacher_cache.py` (standalone `Solution`, mean/final-step pooling, or multi-step/trajectory targets) if diagnostics show `<eos>` is too blurry.

### Removals
- **Student View 2 forward pass:** Stop running `v2_ids` / `v2_mask` through `model.model` inside `torch.no_grad()` every training step (cuts roughly half of the extra JEPA compute overhead).
- **Mean-pooling as a collapse fix:** `pool_target_embeddings(..., pool_mode="mean")` is no longer required because the frozen teacher target cannot be reshaped by the student to cheat.
- **View 2 tensors in the training loop:** Drop `v2_ids`, `v2_mask`, and `v2_last_idx` from Option A training batches.
- **Contrastive queue / InfoNCE:** Not needed for this initial Option A test.

### What Stays the Same
- Same `Qwen3-0.6B` backbone, exact same inference parameter count and speed (projection head and `[PRED]` tokens are unused during greedy generation).
- Same `(1 - kd_alpha) * CE + kd_alpha * ReverseKL` loss (`kd_alpha: 0.5`, `temperature: 2.0`) with sequential backward passes.
- Same `Question + [PRED]_1 [PRED]_2` View 1 input using existing reserved Qwen3 tokens.
- Same evaluation suite: GSM8K (ID), SVAMP (OOD), ASDiv (OOD), validation CE, and Linear CKA vs. `Qwen3-4B`.

### Post-Run Decision Gate
1. Check whether `pos_sim` rises **above** `off_diag_sim` while `val_ce` improves and Linear CKA beats Standard KD (`0.6548`).
2. Check whether `teacher_s_emb` varies meaningfully across different math problems (if random-pair cosine similarity of `teacher_s_emb` is already very high, move from Option A to a richer teacher target such as final-step/mean pooling or per-step trajectory targets).
