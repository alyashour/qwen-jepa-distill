#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Note: On the first run, leave HF_HUB_OFFLINE=0 / HF_DATASETS_OFFLINE=0 so
# SmolLM2-1.7B-Instruct, SmolLM2-360M-Instruct, and meta-math/MetaMathQA download.
# After the first download, you can set HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1.

echo "=== [1/2] Training 3-way SmolLM2-360M online comparison (KD vs Frozen PLD vs Floating-Teacher PLD) ==="
uv run python -m jepa_distill.train_online --config configs/smollm2_360m_online_kd.yaml
uv run python -m jepa_distill.train_online --config configs/smollm2_360m_online_pld_frozen.yaml
uv run python -m jepa_distill.train_online --config configs/smollm2_360m_online_pld_float.yaml

echo "=== [2/2] Running full-dataset 512-token evals on best checkpoints (GSM8K, SVAMP, ASDiv) ==="
for run in smollm2_360m_online_kd smollm2_360m_online_pld_frozen smollm2_360m_online_pld_float; do
  for ds in gsm8k svamp asdiv; do
    uv run python -m jepa_distill.eval_math \
      --model-path "checkpoints/${run}/best" \
      --dataset "${ds}" \
      --batch-size 32 \
      --max-new-tokens 512 \
      --output-path "results/evals/full512_${run}_best_${ds}.json"
  done
done

echo "=== SmolLM2-360M online 3-way comparison complete! ==="
