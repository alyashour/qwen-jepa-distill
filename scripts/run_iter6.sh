#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

RUN="iter6_qwen06b_pld_mean"

echo "=== [1/4] Training 4-epoch Mean-Pooled Non-EOS PLD on Qwen3-0.6B (100% GSM8K) ==="
uv run python -m jepa_distill.train --config configs/iter6_qwen06b_pld_mean.yaml

echo "=== [2/4] Evaluating best & last checkpoints on 250-sample dev splits ==="
for ckpt in best last; do
  for ds in gsm8k svamp asdiv; do
    uv run python -m jepa_distill.eval_math \
      --model-path "checkpoints/${RUN}/${ckpt}" \
      --dataset "${ds}" \
      --max-samples 250 \
      --batch-size 32 \
      --output-path "results/evals/${RUN}_${ckpt}_${ds}.json"
  done
done

echo "=== [3/4] Running full-dataset evals on best checkpoint (GSM8K, SVAMP, ASDiv) ==="
for ds in gsm8k svamp asdiv; do
  uv run python -m jepa_distill.eval_math \
    --model-path "checkpoints/${RUN}/best" \
    --dataset "${ds}" \
    --batch-size 32 \
    --output-path "results/evals/full_${RUN}_best_${ds}.json"
done

echo "=== [4/4] Running Linear CKA & probes on best & last + regenerating summary & plots ==="
for ckpt in best last; do
  uv run python -m jepa_distill.eval_probes \
    --model-path "checkpoints/${RUN}/${ckpt}" \
    --teacher-cache-dir data/teacher_cache \
    --max-samples 400 \
    --output-path "results/evals/probes_${RUN}_${ckpt}.json"
done

uv run python scripts/analyze_results.py
echo "=== Iteration 6 complete! Check results/summary_table.md and results/plots/ ==="
