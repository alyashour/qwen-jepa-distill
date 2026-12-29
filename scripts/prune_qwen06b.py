"""Create a uniformly depth-pruned Qwen3-0.6B student checkpoint (e.g., 16/28 layers)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


def select_layers_uniform(total_layers: int, target_layers: int) -> list[int]:
    if target_layers < 2 or target_layers > total_layers:
        raise ValueError(f"target_layers must be in [2, {total_layers}], got {target_layers}")
    if target_layers == total_layers:
        return list(range(total_layers))
    step = (total_layers - 1) / (target_layers - 1)
    selected = [round(i * step) for i in range(target_layers)]
    selected[0] = 0
    selected[-1] = total_layers - 1
    assert len(set(selected)) == target_layers
    return selected


def prune_qwen06b(
    model_id: str,
    target_layers: int,
    output_dir: Path,
) -> dict:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    total_layers = len(model.model.layers)
    keep_indices = select_layers_uniform(total_layers, target_layers)

    pruned_layers = nn.ModuleList([model.model.layers[i] for i in keep_indices])
    for new_idx, layer in enumerate(pruned_layers):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_idx
    model.model.layers = pruned_layers
    model.config.num_hidden_layers = target_layers
    if hasattr(model.config, "layer_types") and isinstance(model.config.layer_types, list):
        model.config.layer_types = [model.config.layer_types[i] for i in keep_indices]

    # Quick forward-pass sanity check on CPU
    with torch.no_grad():
        test_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
        out = model(input_ids=test_ids, use_cache=False)
        assert torch.isfinite(out.logits).all(), "Non-finite logits after pruning!"

    total_params = sum(p.numel() for p in model.parameters())
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    meta = {
        "source_model": model_id,
        "total_layers_before": total_layers,
        "target_layers": target_layers,
        "kept_layer_indices": keep_indices,
        "total_params": total_params,
        "total_params_m": round(total_params / 1e6, 2),
    }
    (output_dir / "prune_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {target_layers}-layer student ({meta['total_params_m']}M params) to {output_dir}")
    print(f"Kept layers: {keep_indices}")
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Uniformly depth-prune Qwen3-0.6B.")
    p.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    p.add_argument("--target-layers", type=int, default=16)
    p.add_argument("--output-dir", type=Path, default=Path("checkpoints/qwen3_407m_16L_init"))
    args = p.parse_args()
    prune_qwen06b(args.model_id, args.target_layers, args.output_dir)


if __name__ == "__main__":
    main()
