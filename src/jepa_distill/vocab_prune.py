"""Physical vocabulary pruning and exact token-ID remapping for Qwen3 students."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


class VocabMap:
    """Bidirectional token-ID remap between original teacher vocab and pruned student vocab."""

    def __init__(
        self,
        orig_vocab_size: int,
        new_to_old: list[int],
        fallback_new_id: int,
    ) -> None:
        self.orig_vocab_size = int(orig_vocab_size)
        self.new_to_old_list = [int(x) for x in new_to_old]
        self.new_vocab_size = len(self.new_to_old_list)
        self.fallback_new_id = int(fallback_new_id)

        self.new_to_old = torch.tensor(self.new_to_old_list, dtype=torch.long)
        old_to_new = torch.full((self.orig_vocab_size,), -1, dtype=torch.long)
        for new_id, old_id in enumerate(self.new_to_old_list):
            if 0 <= old_id < self.orig_vocab_size:
                old_to_new[old_id] = new_id
        self.old_to_new = old_to_new

    def map_single(self, old_id: int | None) -> int | None:
        if old_id is None:
            return None
        if 0 <= old_id < self.orig_vocab_size:
            mapped = int(self.old_to_new[old_id].item())
            if mapped >= 0:
                return mapped
        return self.fallback_new_id

    def remap_input_ids(self, ids: torch.Tensor) -> torch.Tensor:
        orig_dev = ids.device
        idx = ids.long().cpu().clamp(0, self.orig_vocab_size - 1)
        mapped = self.old_to_new[idx]
        mapped = torch.where(mapped >= 0, mapped, torch.full_like(mapped, self.fallback_new_id))
        return mapped.to(orig_dev)

    def remap_labels(self, labels: torch.Tensor) -> torch.Tensor:
        orig_dev = labels.device
        lbl = labels.long().cpu()
        ignore = lbl == -100
        safe = lbl.clamp(0, self.orig_vocab_size - 1)
        mapped = self.old_to_new[safe]
        out = torch.where(ignore | (mapped < 0), torch.full_like(mapped, -100), mapped)
        return out.to(orig_dev)

    def remap_topk(self, topk_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Remap teacher Top-K IDs, returning (safe_new_ids, valid_mask)."""
        orig_dev = topk_ids.device
        idx = topk_ids.long().cpu().clamp(0, self.orig_vocab_size - 1)
        mapped = self.old_to_new[idx]
        valid = (mapped >= 0).float()
        safe = mapped.clamp(min=0)
        return safe.to(orig_dev), valid.to(orig_dev)

    def to_dict(self) -> dict:
        return {
            "orig_vocab_size": self.orig_vocab_size,
            "new_vocab_size": self.new_vocab_size,
            "fallback_new_id": self.fallback_new_id,
            "new_to_old": self.new_to_old_list,
        }

    @classmethod
    def from_dict(cls, data: dict) -> VocabMap:
        return cls(
            orig_vocab_size=data["orig_vocab_size"],
            new_to_old=data["new_to_old"],
            fallback_new_id=data["fallback_new_id"],
        )


def load_vocab_map(model_path: str | Path) -> VocabMap | None:
    p = Path(model_path) / "vocab_map.json"
    if not p.exists():
        return None
    return VocabMap.from_dict(json.loads(p.read_text()))


def copy_vocab_map_if_present(src_model_path: str | Path, dst_dir: Path) -> None:
    src = Path(src_model_path) / "vocab_map.json"
    if src.exists():
        shutil.copy2(src, dst_dir / "vocab_map.json")


class VocabRemapTokenizer:
    """Thin wrapper around a base Hugging Face tokenizer for vocab-pruned checkpoints."""

    def __init__(self, base_tokenizer, vocab_map: VocabMap) -> None:
        self.base = base_tokenizer
        self.vocab_map = vocab_map
        self.eos_token_id = vocab_map.map_single(base_tokenizer.eos_token_id)
        base_pad = (
            base_tokenizer.pad_token_id
            if base_tokenizer.pad_token_id is not None
            else base_tokenizer.eos_token_id
        )
        self.pad_token_id = vocab_map.map_single(base_pad)
        self.unk_token_id = vocab_map.fallback_new_id

    @property
    def chat_template(self):
        return getattr(self.base, "chat_template", None)

    @property
    def padding_side(self) -> str:
        return self.base.padding_side

    @padding_side.setter
    def padding_side(self, value: str) -> None:
        self.base.padding_side = value

    def __len__(self) -> int:
        return self.vocab_map.new_vocab_size

    def convert_tokens_to_ids(self, token):
        old_id = self.base.convert_tokens_to_ids(token)
        if isinstance(old_id, list):
            return [self.vocab_map.map_single(x) for x in old_id]
        return self.vocab_map.map_single(old_id)

    def apply_chat_template(self, *args, **kwargs):
        return self.base.apply_chat_template(*args, **kwargs)

    def __call__(self, *args, **kwargs):
        out = self.base(*args, **kwargs)
        if "input_ids" in out:
            ids = out["input_ids"]
            if isinstance(ids, torch.Tensor):
                out["input_ids"] = self.vocab_map.remap_input_ids(ids)
            elif isinstance(ids, list):
                t = torch.tensor(ids, dtype=torch.long)
                out["input_ids"] = self.vocab_map.remap_input_ids(t).tolist()
        return out

    def encode(self, *args, **kwargs):
        ids = self.base.encode(*args, **kwargs)
        if isinstance(ids, torch.Tensor):
            return self.vocab_map.remap_input_ids(ids)
        t = torch.tensor(ids, dtype=torch.long)
        return self.vocab_map.remap_input_ids(t).tolist()

    def decode(self, token_ids, *args, **kwargs) -> str:
        if isinstance(token_ids, torch.Tensor):
            new_ids = token_ids.long().cpu().clamp(0, self.vocab_map.new_vocab_size - 1)
        else:
            new_ids = torch.tensor(list(token_ids), dtype=torch.long).clamp(
                0, self.vocab_map.new_vocab_size - 1
            )
        old_ids = self.vocab_map.new_to_old[new_ids].tolist()
        return self.base.decode(old_ids, *args, **kwargs)


def load_tokenizer_with_remap(model_path: str | Path):
    """Load AutoTokenizer, wrapping it in VocabRemapTokenizer if vocab_map.json exists."""
    base = AutoTokenizer.from_pretrained(model_path)
    if base.pad_token_id is None:
        base.pad_token_id = base.eos_token_id
    vmap = load_vocab_map(model_path)
    if vmap is not None:
        return VocabRemapTokenizer(base, vmap)
    return base


def prune_model_vocab(
    model_path: str,
    cache_dir: Path,
    target_vocab_size: int = 32768,
    output_dir: Path = Path("checkpoints/qwen3_285m_16L_v32k_init"),
) -> dict:
    """Physically prune a student model's embedding & LM head to `target_vocab_size`."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16)
    orig_vocab = int(model.config.vocab_size)
    if target_vocab_size >= orig_vocab:
        raise ValueError(f"target_vocab_size ({target_vocab_size}) must be < orig_vocab ({orig_vocab})")

    # 1. Mandatory special tokens & [PRED] candidates
    mandatory: set[int] = set()
    for tid in getattr(tokenizer, "all_special_ids", []) or []:
        if tid is not None and 0 <= int(tid) < orig_vocab:
            mandatory.add(int(tid))
    for tok in (
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<think>",
        "</think>",
        "<|vision_pad|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|object_ref_start|>",
        "<|object_ref_end|>",
        "<|box_start|>",
        "<|box_end|>",
        "<|quad_start|>",
    ):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and 0 <= int(tid) < orig_vocab:
            mandatory.add(int(tid))

    # 2. All tokens present in teacher cache prompts & solutions + frequency of Top-K logits
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    topk_counts: Counter[int] = Counter()
    for shard_name in manifest["shards"]:
        recs = torch.load(cache_dir / shard_name, weights_only=False)
        for rec in recs:
            for tid in rec["prompt_ids"].tolist():
                mandatory.add(int(tid))
            for tid in rec["solution_ids"].tolist():
                mandatory.add(int(tid))
            # Count unique top-k tokens per record (fast and captures full teacher distribution)
            uniq_topk = torch.unique(rec["topk_ids"]).tolist()
            topk_counts.update(int(x) for x in uniq_topk)

    # Also keep all byte/ASCII base tokens (0..255)
    for tid in range(min(256, orig_vocab)):
        mandatory.add(tid)

    kept = set(mandatory)
    # 3. Fill remaining slots with highest-frequency teacher Top-K tokens
    for tid, _ in topk_counts.most_common():
        if len(kept) >= target_vocab_size:
            break
        if 0 <= tid < orig_vocab:
            kept.add(tid)

    # 4. Fill any remaining slots with lowest-index BPE tokens (most frequent English/common BPE merges)
    tid = 0
    while len(kept) < target_vocab_size and tid < orig_vocab:
        kept.add(tid)
        tid += 1

    new_to_old = sorted(kept)[:target_vocab_size]
    assert len(new_to_old) == target_vocab_size

    # Fallback ID for rare OOV tokens at inference: space token or pad token
    space_ids = tokenizer.encode(" ", add_special_tokens=False)
    fallback_old = space_ids[0] if space_ids and space_ids[0] in kept else int(tokenizer.pad_token_id)
    fallback_new = new_to_old.index(fallback_old)
    vmap = VocabMap(orig_vocab_size=orig_vocab, new_to_old=new_to_old, fallback_new_id=fallback_new)

    # 5. Physically slice embeddings (and lm_head if untied)
    keep_idx_t = torch.tensor(new_to_old, dtype=torch.long)
    old_emb = model.get_input_embeddings().weight.detach()
    new_emb = nn.Embedding(target_vocab_size, old_emb.size(1), dtype=old_emb.dtype)
    with torch.no_grad():
        new_emb.weight.copy_(old_emb[keep_idx_t])
    model.set_input_embeddings(new_emb)

    if getattr(model.config, "tie_word_embeddings", True):
        model.lm_head = nn.Linear(old_emb.size(1), target_vocab_size, bias=False, dtype=old_emb.dtype)
        model.tie_weights()
    else:
        old_head = model.get_output_embeddings().weight.detach()
        new_head = nn.Linear(old_head.size(1), target_vocab_size, bias=False, dtype=old_head.dtype)
        with torch.no_grad():
            new_head.weight.copy_(old_head[keep_idx_t])
        model.set_output_embeddings(new_head)

    model.config.vocab_size = target_vocab_size
    new_eos = vmap.map_single(tokenizer.eos_token_id)
    new_pad = vmap.map_single(tokenizer.pad_token_id)
    new_bos = vmap.map_single(getattr(model.config, "bos_token_id", None))
    model.config.eos_token_id = new_eos
    model.config.pad_token_id = new_pad
    if getattr(model.config, "bos_token_id", None) is not None:
        model.config.bos_token_id = new_bos
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.eos_token_id = new_eos
        model.generation_config.pad_token_id = new_pad
        if getattr(model.generation_config, "bos_token_id", None) is not None:
            model.generation_config.bos_token_id = new_bos

    # Sanity forward pass on CPU
    with torch.no_grad():
        out = model(input_ids=torch.tensor([[0, 1, 2, 3]], dtype=torch.long), use_cache=False)
        assert out.logits.shape == (1, 4, target_vocab_size)
        assert torch.isfinite(out.logits).all()

    total_params = sum(p.numel() for p in model.parameters())
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    (output_dir / "vocab_map.json").write_text(json.dumps(vmap.to_dict()))

    meta = {
        "source_model": model_path,
        "cache_dir": str(cache_dir),
        "orig_vocab_size": orig_vocab,
        "new_vocab_size": target_vocab_size,
        "mandatory_tokens": len(mandatory),
        "total_params": total_params,
        "total_params_m": round(total_params / 1e6, 2),
    }
    (output_dir / "vocab_prune_meta.json").write_text(json.dumps(meta, indent=2))
    print(
        f"Saved vocab-pruned student ({meta['total_params_m']}M params, "
        f"vocab {orig_vocab} -> {target_vocab_size}, mandatory={len(mandatory)}) to {output_dir}"
    )
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description="Physically prune a student model's vocabulary.")
    p.add_argument("--model-path", required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--target-vocab-size", type=int, default=32768)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    prune_model_vocab(args.model_path, args.cache_dir, args.target_vocab_size, args.output_dir)


if __name__ == "__main__":
    main()
