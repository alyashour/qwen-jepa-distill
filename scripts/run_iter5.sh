#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

RUN="iter5_qwen06b_teacher_jepa"

echo "=== [1/3] Training 4-epoch Frozen Teacher-Target JEPA on Qwen3-0.6B (100% GSM8K) ==="
uv run python -m jepa_distill.train --config configs/iter5_qwen06b_teacher_jepa.yaml

echo "=== [2/3] Evaluating best & last checkpoints on GSM8K (ID), SVAMP (OOD), ASDiv (OOD) ==="
for ckpt in best last; do
  for ds in gsm8k svamp asdiv; do
    uv run python -m jepa_distill.eval_math \
      --model-path "checkpoints/${RUN}/${ckpt}" \
      --dataset "${ds}" \
      --max-samples 250 \
      --batch-size 16 \
      --output-path "results/evals/${RUN}_${ckpt}_${ds}.json"
  done
done

echo "=== [3/3] Running Linear CKA & probes on best & last + regenerating summary & plots ==="
for ckpt in best last; do
  uv run python -m jepa_distill.eval_probes \
    --model-path "checkpoints/${RUN}/${ckpt}" \
    --teacher-cache-dir data/teacher_cache \
    --max-samples 400 \
    --output-path "results/evals/probes_${RUN}_${ckpt}.json"
done

uv run python scripts/analyze_results.py
echo "=== Iteration 5 complete! Check results/summary_table.md and results/plots/ ==="
