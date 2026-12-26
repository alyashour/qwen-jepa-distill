"""Depth-pruning Qwen3-0.6B (28 layers -> 12 layers, ~344M params) for student init."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from jepa_distill.data import format_prompt, load_math_dataset


def select_layers_uniform(total_layers: int, keep_layers: int) -> list[int]:
    """Evenly select `keep_layers` indices, always preserving first (0) and last."""
    if not (2 <= keep_layers <= total_layers):
        raise ValueError(f"keep_layers must be in [2, {total_layers}], got {keep_layers}")
    if keep_layers == total_layers:
        return list(range(total_layers))
    step = (total_layers - 1) / (keep_layers - 1)
    indices = sorted({int(round(i * step)) for i in range(keep_layers)})
    assert len(indices) == keep_layers, f"Duplicate indices generated: {indices}"
    assert indices[0] == 0 and indices[-1] == total_layers - 1
    return indices


@torch.inference_mode()
def select_layers_by_importance(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    texts: list[str],
    keep_layers: int,
) -> list[int]:
    """Keep layers with highest angular change 1 - cos(h_{l-1}, h_l) on calibration data.

    Always preserves layer 0 and the final layer for input/output interface stability.
    """
    total_layers = model.config.num_hidden_layers
    if keep_layers >= total_layers:
        return list(range(total_layers))

    scores = torch.zeros(total_layers, dtype=torch.float64)
    device = next(model.parameters()).device

    for text in texts:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
        out = model(**inputs, output_hidden_states=True, use_cache=False)
        # hidden_states has length total_layers + 1 (embeddings + each layer output)
        hs = out.hidden_states
        for layer_idx in range(total_layers):
            h_in = hs[layer_idx].float().reshape(-1, hs[layer_idx].shape[-1])
            h_out = hs[layer_idx + 1].float().reshape(-1, hs[layer_idx + 1].shape[-1])
            cos = F.cosine_similarity(h_in, h_out, dim=-1).mean().item()
            scores[layer_idx] += 1.0 - cos

    scores /= max(1, len(texts))
    middle_candidates = list(range(1, total_layers - 1))
    middle_ranked = sorted(middle_candidates, key=lambda idx: scores[idx].item(), reverse=True)
    kept_middle = sorted(middle_ranked[: keep_layers - 2])
    return [0] + kept_middle + [total_layers - 1]


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total unique parameters (respecting tied embeddings)."""
    seen_ptrs: set[int] = set()
    total = 0
    for p in model.parameters():
        ptr = p.data_ptr()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total += p.numel()
    embed_params = model.get_input_embeddings().weight.numel()
    layer_params = sum(p.numel() for p in model.model.layers.parameters())
    return {
        "total_unique_params": total,
        "embedding_params": embed_params,
        "decoder_layer_params": layer_params,
    }


def prune_qwen_model(
    model: AutoModelForCausalLM,
    keep_indices: list[int],
) -> AutoModelForCausalLM:
    """In-place depth-pruning of a Qwen3ForCausalLM model."""
    old_layers = model.model.layers
    new_layers = nn.ModuleList([old_layers[i] for i in keep_indices])
    # Update internal layer_idx on attention modules so KV-cache indexing stays valid
    for new_idx, layer in enumerate(new_layers):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_idx

    model.model.layers = new_layers
    model.config.num_hidden_layers = len(keep_indices)
    if getattr(model.config, "layer_types", None) is not None:
        model.config.layer_types = [model.config.layer_types[i] for i in keep_indices]
    return model


def build_pruned_student(
    base_model_id: str,
    num_layers: int,
    output_dir: Path,
    strategy: str = "uniform",
    calib_samples: int = 64,
) -> dict:
    """Download base Qwen3-0.6B, depth-prune to `num_layers`, and save student init."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        dtype=torch.bfloat16,
    ).to(device)
    model.eval()

    orig_layers = model.config.num_hidden_layers
    orig_counts = count_parameters(model)

    if strategy == "uniform":
        keep_indices = select_layers_uniform(orig_layers, num_layers)
    elif strategy == "importance":
        examples = load_math_dataset("gsm8k", split="train", max_samples=calib_samples, seed=42)
        texts = [format_prompt(ex.question) + ex.solution for ex in examples]
        keep_indices = select_layers_by_importance(model, tokenizer, texts, num_layers)
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Use 'uniform' or 'importance'.")

    model = prune_qwen_model(model, keep_indices)
    pruned_counts = count_parameters(model)

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    meta = {
        "base_model_id": base_model_id,
        "strategy": strategy,
        "orig_num_layers": orig_layers,
        "pruned_num_layers": num_layers,
        "kept_layer_indices": keep_indices,
        "orig_params": orig_counts,
        "pruned_params": pruned_counts,
    }
    (output_dir / "pruning_metadata.json").write_text(json.dumps(meta, indent=2))
    print(
        f"Pruned {base_model_id}: {orig_layers} -> {num_layers} layers | "
        f"{orig_counts['total_unique_params'] / 1e6:.1f}M -> "
        f"{pruned_counts['total_unique_params'] / 1e6:.1f}M unique params | "
        f"kept={keep_indices}"
    )
    return meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Depth-prune Qwen3-0.6B into a smaller student.")
    p.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    p.add_argument("--num-layers", type=int, default=12)
    p.add_argument("--strategy", choices=["uniform", "importance"], default="uniform")
    p.add_argument("--calib-samples", type=int, default=64)
    p.add_argument("--output-dir", type=Path, default=Path("checkpoints/qwen3_344m_init"))
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_pruned_student(
        base_model_id=args.base_model,
        num_layers=args.num_layers,
        output_dir=args.output_dir,
        strategy=args.strategy,
        calib_samples=args.calib_samples,
    )
