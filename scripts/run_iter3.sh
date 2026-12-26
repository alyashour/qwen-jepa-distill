#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

echo "=== [1/3] Training 10-epoch LLM-JEPA (Mean-Pool + Queue-InfoNCE, 100% GSM8K) ==="
uv run python -m jepa_distill.train --config configs/iter3_jepa_infonce_10ep.yaml

echo "=== [2/3] Evaluating best & last checkpoints on GSM8K (ID), SVAMP (OOD), ASDiv (OOD) ==="
for ckpt in best last; do
  for ds in gsm8k svamp asdiv; do
    uv run python -m jepa_distill.eval_math \
      --model-path "checkpoints/iter3_jepa_infonce_10ep/${ckpt}" \
      --dataset "${ds}" \
      --max-samples 250 \
      --batch-size 16 \
      --output-path "results/evals/iter3_jepa_infonce_10ep_${ckpt}_${ds}.json"
  done
done

echo "=== [3/3] Running Linear CKA & probes + regenerating summary & plots ==="
uv run python -m jepa_distill.eval_probes \
  --model-path checkpoints/iter3_jepa_infonce_10ep/best \
  --teacher-cache-dir data/teacher_cache \
  --max-samples 400 \
  --output-path results/evals/probes_iter3_jepa_infonce_10ep.json

uv run python scripts/analyze_results.py
echo "=== Iteration 3 complete! Compare directly against iter2_kd_10ep and iter2_jepa_10ep ==="
