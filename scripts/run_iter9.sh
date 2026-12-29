#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

CACHE_DIR="data/teacher_cache_chatml_gen"
INIT_DIR="checkpoints/qwen3_407m_16L_init"

if [ ! -f "${INIT_DIR}/config.json" ]; then
  echo "=== [1/4] Building 16-layer pruned Qwen3-0.6B student (~407M) ==="
  uv run python scripts/prune_qwen06b.py \
    --model-id Qwen/Qwen3-0.6B \
    --target-layers 16 \
    --output-dir "${INIT_DIR}"
fi

echo "=== [2/4] Training 4-epoch Standard KD & All-5 PLD on 16-layer Qwen3 (~407M) ==="
uv run python -m jepa_distill.train --config configs/iter9_qwen407m_kd.yaml
uv run python -m jepa_distill.train --config configs/iter9_qwen407m_pld.yaml

echo "=== [3/4] Running full-dataset 512-token evals on best checkpoints (GSM8K, SVAMP, ASDiv) ==="
for run in iter9_qwen407m_kd iter9_qwen407m_pld; do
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
for run in iter9_qwen407m_kd iter9_qwen407m_pld; do
  uv run python -m jepa_distill.eval_probes \
    --model-path "checkpoints/${run}/best" \
    --teacher-cache-dir "${CACHE_DIR}" \
    --max-samples 400 \
    --output-path "results/evals/probes_${run}_best.json"
done

echo "=== Iteration 9 (16-layer Qwen3 ~407M) complete! ==="
