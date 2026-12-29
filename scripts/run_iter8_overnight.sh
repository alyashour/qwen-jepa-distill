#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

CACHE_DIR="data/teacher_cache_chatml_gen"

if [ ! -f "${CACHE_DIR}/manifest.json" ]; then
  echo "=== [1/4] Generating Qwen3-4B ChatML solutions & caching Top-64 logits + layer-28 delta-mid targets ==="
  uv run python -m jepa_distill.teacher_cache \
    --teacher-model unsloth/Qwen3-4B-bnb-4bit \
    --output-dir "${CACHE_DIR}" \
    --generate-solutions \
    --gen-batch-size 16 \
    --gen-max-new-tokens 384 \
    --max-seq-len 512 \
    --teacher-layer-idx 28 \
    --tail-tokens 12
fi

echo "=== [2/4] Training 4-epoch Standard KD & All-5 PCA-PLD on teacher-generated ChatML data ==="
uv run python -m jepa_distill.train --config configs/iter8_chatml_gen_kd.yaml
uv run python -m jepa_distill.train --config configs/iter8_chatml_gen_pld.yaml

echo "=== [3/4] Running full-dataset 512-token evals on best checkpoints (GSM8K, SVAMP, ASDiv) ==="
for run in iter8_chatml_gen_kd iter8_chatml_gen_pld; do
  for ds in gsm8k svamp asdiv; do
    uv run python -m jepa_distill.eval_math \
      --model-path "checkpoints/${run}/best" \
      --dataset "${ds}" \
      --batch-size 32 \
      --max-new-tokens 512 \
      --output-path "results/evals/full512_${run}_best_${ds}.json"
  done
done

echo "=== [4/4] Running Linear CKA & probes ==="
for run in iter8_chatml_gen_kd iter8_chatml_gen_pld; do
  uv run python -m jepa_distill.eval_probes \
    --model-path "checkpoints/${run}/best" \
    --teacher-cache-dir "${CACHE_DIR}" \
    --max-samples 400 \
    --output-path "results/evals/probes_${run}_best.json"
done

echo "=== Overnight Iteration 8 complete! ==="
