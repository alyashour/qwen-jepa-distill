#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

echo "=== [1/4] Training 10-epoch Standard KD (100% GSM8K) ==="
uv run python -m jepa_distill.train --config configs/iter2_kd_10ep.yaml

echo "=== [2/4] Training 10-epoch LLM-JEPA KD (100% GSM8K) ==="
uv run python -m jepa_distill.train --config configs/iter2_jepa_10ep.yaml

echo "=== [3/4] Evaluating best & last checkpoints on GSM8K (ID), SVAMP (OOD), ASDiv (OOD) ==="
for run in iter2_kd_10ep iter2_jepa_10ep; do
  for ckpt in best last; do
    for ds in gsm8k svamp asdiv; do
      uv run python -m jepa_distill.eval_math \
        --model-path "checkpoints/${run}/${ckpt}" \
        --dataset "${ds}" \
        --max-samples 250 \
        --batch-size 16 \
        --output-path "results/evals/${run}_${ckpt}_${ds}.json"
    done
  done
done

echo "=== [4/4] Running Linear CKA & probes + regenerating summary & plots ==="
uv run python -m jepa_distill.eval_probes \
  --model-path checkpoints/iter2_kd_10ep/best \
  --teacher-cache-dir data/teacher_cache \
  --max-samples 400 \
  --output-path results/evals/probes_iter2_kd_10ep.json

uv run python -m jepa_distill.eval_probes \
  --model-path checkpoints/iter2_jepa_10ep/best \
  --teacher-cache-dir data/teacher_cache \
  --max-samples 400 \
  --output-path results/evals/probes_iter2_jepa_10ep.json

uv run python scripts/analyze_results.py
echo "=== Iteration 2 complete! Check results/summary_table.md and results/plots/ ==="
