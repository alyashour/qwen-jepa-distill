#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

echo "=== [1/5] Evaluating zero-shot Qwen3-0.6B baseline on GSM8K, SVAMP, ASDiv ==="
for ds in gsm8k svamp asdiv; do
  out="results/evals/qwen06b_init_${ds}.json"
  if [ ! -f "$out" ]; then
    uv run python -m jepa_distill.eval_math \
      --model-path Qwen/Qwen3-0.6B \
      --dataset "${ds}" \
      --max-samples 250 \
      --batch-size 16 \
      --output-path "${out}"
  fi
done

echo "=== [2/5] Training 4-epoch Standard KD on unpruned Qwen3-0.6B (100% GSM8K) ==="
uv run python -m jepa_distill.train --config configs/iter4_qwen06b_kd.yaml

echo "=== [3/5] Training 4-epoch Mean-Pooled Cosine LLM-JEPA on unpruned Qwen3-0.6B (100% GSM8K) ==="
uv run python -m jepa_distill.train --config configs/iter4_qwen06b_jepa.yaml

echo "=== [4/5] Evaluating best & last checkpoints on GSM8K (ID), SVAMP (OOD), ASDiv (OOD) ==="
for run in iter4_qwen06b_kd iter4_qwen06b_jepa; do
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

echo "=== [5/5] Running Linear CKA & probes + regenerating summary & plots ==="
uv run python -m jepa_distill.eval_probes \
  --model-path Qwen/Qwen3-0.6B \
  --teacher-cache-dir data/teacher_cache \
  --max-samples 400 \
  --output-path results/evals/probes_qwen06b_init.json

uv run python -m jepa_distill.eval_probes \
  --model-path checkpoints/iter4_qwen06b_kd/best \
  --teacher-cache-dir data/teacher_cache \
  --max-samples 400 \
  --output-path results/evals/probes_iter4_qwen06b_kd.json

uv run python -m jepa_distill.eval_probes \
  --model-path checkpoints/iter4_qwen06b_jepa/best \
  --teacher-cache-dir data/teacher_cache \
  --max-samples 400 \
  --output-path results/evals/probes_iter4_qwen06b_jepa.json

uv run python scripts/analyze_results.py
echo "=== Iteration 4 complete! Check results/summary_table.md and results/plots/ ==="
