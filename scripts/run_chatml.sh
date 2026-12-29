#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

if [ ! -f data/teacher_cache_chatml/manifest.json ]; then
  echo "=== [1/4] Caching Qwen3-4B Top-64 logits & embeddings under ChatML template ==="
  uv run python -m jepa_distill.teacher_cache \
    --teacher-model unsloth/Qwen3-4B-bnb-4bit \
    --output-dir data/teacher_cache_chatml
fi

echo "=== [2/4] Training 4-epoch ChatML Standard KD & Centered PLD on Qwen3-0.6B ==="
uv run python -m jepa_distill.train --config configs/chatml_qwen06b_kd.yaml
uv run python -m jepa_distill.train --config configs/chatml_qwen06b_pld.yaml

echo "=== [3/4] Running full-dataset evals on best checkpoints (GSM8K, SVAMP, ASDiv) ==="
for run in chatml_qwen06b_kd chatml_qwen06b_pld; do
  for ds in gsm8k svamp asdiv; do
    uv run python -m jepa_distill.eval_math \
      --model-path "checkpoints/${run}/best" \
      --dataset "${ds}" \
      --batch-size 32 \
      --output-path "results/evals/full_${run}_best_${ds}.json"
  done
done

echo "=== [4/4] Running Linear CKA & probes ==="
for run in chatml_qwen06b_kd chatml_qwen06b_pld; do
  uv run python -m jepa_distill.eval_probes \
    --model-path "checkpoints/${run}/best" \
    --teacher-cache-dir data/teacher_cache_chatml \
    --max-samples 400 \
    --output-path "results/evals/probes_${run}_best.json"
done

echo "=== ChatML KD vs. PLD run complete! ==="
