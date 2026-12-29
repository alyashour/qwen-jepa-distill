"""Clean PyTorch training loop for Standard KD and Hybrid LLM-JEPA students."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from jepa_distill.losses import (
    compute_ce_loss,
    compute_jepa_infonce_loss,
    compute_jepa_loss,
    compute_off_diag_cos_sim,
    compute_topk_kl_loss,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_pred_token_ids(tokenizer, num_pred_tokens: int) -> list[int]:
    """Select deterministic reserved token IDs for LLM-JEPA [PRED] tokens.

    Using existing reserved special tokens keeps vocab_size and total parameter
    count 100% identical between Standard KD and LLM-JEPA students.
    """
    candidates = [
        "<|vision_pad|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|object_ref_start|>",
        "<|object_ref_end|>",
        "<|box_start|>",
        "<|box_end|>",
        "<|quad_start|>",
    ]
    ids: list[int] = []
    for tok in candidates:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and tid != tokenizer.unk_token_id and tid not in ids:
            ids.append(int(tid))
        if len(ids) >= num_pred_tokens:
            return ids[:num_pred_tokens]

    # Fallback: use high-index tokens near end of vocab
    vocab_size = len(tokenizer)
    offset = 1
    while len(ids) < num_pred_tokens:
        tid = vocab_size - offset
        if tid not in ids:
            ids.append(tid)
        offset += 1
    return ids[:num_pred_tokens]


class TeacherCacheDataset(Dataset):
    """Loads sharded offline teacher cache records created by teacher_cache.py."""

    def __init__(
        self,
        cache_dir: Path,
        data_fraction: float = 1.0,
        split: str = "train",
        val_fraction: float = 0.1,
        seed: int = 42,
    ) -> None:
        manifest_path = cache_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Teacher cache manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text())

        all_records: list[dict] = []
        for shard_name in manifest["shards"]:
            all_records.extend(torch.load(cache_dir / shard_name, weights_only=False))

        # Deterministic train/val split
        rng = random.Random(seed)
        indices = list(range(len(all_records)))
        rng.shuffle(indices)
        val_count = max(1, int(round(len(indices) * val_fraction))) if len(indices) > 4 else 1
        val_indices = sorted(indices[:val_count])
        train_indices = sorted(indices[val_count:])

        if split == "val":
            selected = val_indices
        elif split == "train":
            if data_fraction < 1.0:
                k = max(1, int(round(len(train_indices) * data_fraction)))
                sub_rng = random.Random(seed + 1)
                shuffled = list(train_indices)
                sub_rng.shuffle(shuffled)
                selected = sorted(shuffled[:k])
            else:
                selected = train_indices
        else:
            raise ValueError(f"split must be 'train' or 'val', got {split}")

        self.records = [all_records[i] for i in selected]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        return self.records[idx]


def make_collate_fn(
    pad_token_id: int,
    pred_token_ids: list[int],
    jepa_target_source: str = "student",
    jepa_teacher_target_key: str = "teacher_s_emb",
    jepa_teacher_target_keys: list[str] | None = None,
):
    """Build a batch collator producing LM/KD tensors and JEPA tensors.

    When `jepa_target_source == "teacher"`, View 2 tensors (`v2_ids`, `v2_mask`,
    `v2_last_idx`) are omitted. For single-target PLD, `jepa_teacher_target_key`
    is stacked into `batch["teacher_s_emb"]`. For multi-target Dual `[PRED]` PLD
    (`len(jepa_teacher_target_keys) > 1`), each target is stacked into
    `batch["teacher_targets"]` (`[B, M, D_teacher]`) alongside `v1_pred_indices`
    (`[B, M]`) pointing to the last `M` `[PRED]` token positions.
    """
    if jepa_target_source not in ("student", "teacher"):
        raise ValueError(
            f"Unsupported jepa_target_source: {jepa_target_source}. Use 'student' or 'teacher'."
        )
    target_keys = list(jepa_teacher_target_keys) if jepa_teacher_target_keys else [jepa_teacher_target_key]
    if len(target_keys) > len(pred_token_ids):
        raise ValueError(
            f"Need at least {len(target_keys)} [PRED] tokens for jepa_teacher_target_keys={target_keys}, "
            f"got {len(pred_token_ids)}."
        )

    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        bsz = len(batch)
        k_top = batch[0]["topk_ids"].shape[-1]

        # Full sequence (prompt + solution) for CE + Top-K KL
        full_seqs = []
        prompt_lens = []
        sol_lens = []
        for rec in batch:
            p_ids = rec["prompt_ids"].long()
            s_ids = rec["solution_ids"].long()
            full_seqs.append(torch.cat([p_ids, s_ids], dim=0))
            prompt_lens.append(len(p_ids))
            sol_lens.append(len(s_ids))

        max_full = max(len(x) for x in full_seqs)
        max_sol = max(sol_lens)

        input_ids = torch.full((bsz, max_full), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_full), dtype=torch.long)
        labels = torch.full((bsz, max_full), -100, dtype=torch.long)

        # Solution-aligned teacher top-K tensors
        topk_ids = torch.zeros((bsz, max_sol, k_top), dtype=torch.long)
        topk_logprobs = torch.zeros((bsz, max_sol, k_top), dtype=torch.float16)
        sol_mask = torch.zeros((bsz, max_sol), dtype=torch.float32)

        # View 1 (Question + [PRED]_1..k) for LLM-JEPA
        pred_t = torch.tensor(pred_token_ids, dtype=torch.long)
        v1_seqs = [torch.cat([rec["prompt_ids"].long(), pred_t], dim=0) for rec in batch]
        max_v1 = max(len(x) for x in v1_seqs)

        v1_ids = torch.full((bsz, max_v1), pad_token_id, dtype=torch.long)
        v1_mask = torch.zeros((bsz, max_v1), dtype=torch.long)
        v1_last_idx = torch.zeros(bsz, dtype=torch.long)
        num_targets = len(target_keys)
        v1_pred_indices = torch.zeros((bsz, num_targets), dtype=torch.long)

        include_v2 = jepa_target_source == "student"
        if include_v2:
            v2_seqs = [rec["solution_ids"].long() for rec in batch]
            max_v2 = max(len(x) for x in v2_seqs)
            v2_ids = torch.full((bsz, max_v2), pad_token_id, dtype=torch.long)
            v2_mask = torch.zeros((bsz, max_v2), dtype=torch.long)
            v2_last_idx = torch.zeros(bsz, dtype=torch.long)

        for i, rec in enumerate(batch):
            seq = full_seqs[i]
            p_len = prompt_lens[i]
            s_len = sol_lens[i]
            input_ids[i, : len(seq)] = seq
            attention_mask[i, : len(seq)] = 1
            labels[i, p_len : p_len + s_len] = seq[p_len : p_len + s_len]

            topk_ids[i, :s_len] = rec["topk_ids"].long()
            topk_logprobs[i, :s_len] = rec["topk_logprobs"]
            sol_mask[i, :s_len] = 1.0

            v1 = v1_seqs[i]
            v1_ids[i, : len(v1)] = v1
            v1_mask[i, : len(v1)] = 1
            v1_last_idx[i] = len(v1) - 1
            for m in range(num_targets):
                v1_pred_indices[i, m] = len(v1) - num_targets + m

            if include_v2:
                v2 = v2_seqs[i]
                v2_ids[i, : len(v2)] = v2
                v2_mask[i, : len(v2)] = 1
                v2_last_idx[i] = len(v2) - 1

        collated: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "prompt_lens": torch.tensor(prompt_lens, dtype=torch.long),
            "sol_lens": torch.tensor(sol_lens, dtype=torch.long),
            "topk_ids": topk_ids,
            "topk_logprobs": topk_logprobs,
            "sol_mask": sol_mask,
            "v1_ids": v1_ids,
            "v1_mask": v1_mask,
            "v1_last_idx": v1_last_idx,
            "v1_pred_indices": v1_pred_indices,
        }

        if include_v2:
            collated["v2_ids"] = v2_ids
            collated["v2_mask"] = v2_mask
            collated["v2_last_idx"] = v2_last_idx

        if num_targets == 1:
            key0 = target_keys[0]
            has_teacher_emb = all(key0 in rec for rec in batch)
            if has_teacher_emb:
                collated["teacher_s_emb"] = torch.stack(
                    [rec[key0].float() for rec in batch], dim=0
                )
            elif jepa_target_source == "teacher":
                raise ValueError(
                    f"jepa_target_source='teacher' requires '{key0}' in every dataset record."
                )
        else:
            has_all = all(all(k in rec for k in target_keys) for rec in batch)
            if has_all:
                stacked = [
                    torch.stack([rec[k].float() for k in target_keys], dim=0)
                    for rec in batch
                ]
                collated["teacher_targets"] = torch.stack(stacked, dim=0)  # [B, M, D]
            elif jepa_target_source == "teacher":
                raise ValueError(
                    f"jepa_target_source='teacher' requires all keys {target_keys} in every dataset record."
                )

        return collated

    return collate


def build_jepa_projection(
    student_hidden_dim: int,
    teacher_hidden_dim: int,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> nn.Linear:
    """Build a training-only bias-free linear projection into teacher hidden space."""
    proj = nn.Linear(student_hidden_dim, teacher_hidden_dim, bias=False)
    if device is not None or dtype is not None:
        proj = proj.to(device=device, dtype=dtype)
    return proj


def extract_solution_logits(
    logits: torch.Tensor,
    prompt_lens: torch.Tensor,
    sol_lens: torch.Tensor,
    max_sol: int,
) -> torch.Tensor:
    """Gather student logits predicting each solution token into [B, max_sol, V]."""
    bsz, _, vocab = logits.shape
    out = logits.new_zeros((bsz, max_sol, vocab))
    for i in range(bsz):
        p_len = int(prompt_lens[i].item())
        s_len = int(sol_lens[i].item())
        out[i, :s_len] = logits[i, p_len - 1 : p_len - 1 + s_len]
    return out


class EmbeddingQueue:
    """Tiny FIFO queue of detached normalized target embeddings for InfoNCE negatives."""

    def __init__(self, max_size: int = 64) -> None:
        self.max_size = max_size
        self.buffer: torch.Tensor | None = None

    def get(self) -> torch.Tensor | None:
        return self.buffer

    @torch.no_grad()
    def enqueue(self, embs: torch.Tensor) -> None:
        items = embs.detach().float().cpu()
        if self.buffer is None:
            self.buffer = items[-self.max_size :]
        else:
            self.buffer = torch.cat([self.buffer, items], dim=0)[-self.max_size :]


def pool_target_embeddings(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    last_idx: torch.Tensor,
    pool_mode: str = "last",
) -> torch.Tensor:
    """Pool View-2 (Solution) hidden states: 'last' (<eos>) or 'mean' (excluding <eos>)."""
    bsz = hidden_states.size(0)
    if pool_mode == "last":
        return hidden_states[torch.arange(bsz, device=hidden_states.device), last_idx]
    if pool_mode == "mean":
        # Exclude padding and the final <eos> token (which has zero LM gradient)
        mask = attention_mask.clone().float()
        for i in range(bsz):
            eos_pos = int(last_idx[i].item())
            if eos_pos > 0:
                mask[i, eos_pos] = 0.0
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (hidden_states.float() * mask.unsqueeze(-1)).sum(dim=1) / denom
    raise ValueError(f"Unsupported jepa_target_pool: {pool_mode}. Use 'last' or 'mean'.")


def compute_and_backward_losses(
    model,
    batch: dict[str, torch.Tensor],
    kd_alpha: float,
    temperature: float,
    kl_type: str,
    jepa_weight: float,
    device: torch.device,
    grad_accum: int = 1,
    do_backward: bool = True,
    jepa_loss_type: str = "cosine",
    jepa_target_pool: str = "last",
    jepa_temperature: float = 0.1,
    jepa_queue: EmbeddingQueue | None = None,
    jepa_target_source: str = "student",
    jepa_proj: nn.Module | None = None,
    collect_embeddings: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
    teacher_target_mean: torch.Tensor | None = None,
) -> dict[str, float]:
    """Run forward passes and (optionally) sequential backward passes for low VRAM.

    Backpropagating (CE + KL) before running the JEPA View-1 pass is 100%
    mathematically identical (gradients add linearly) while freeing the large
    [B, T, vocab_size] logit graph before allocating JEPA activations.
    """
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["labels"].to(device)
    topk_ids = batch["topk_ids"].to(device)
    topk_logprobs = batch["topk_logprobs"].to(device)
    sol_mask = batch["sol_mask"].to(device)

    # 1. Generative + Knowledge Distillation forward (and backward) pass
    out = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    ce_loss = compute_ce_loss(out.logits, labels)

    if kd_alpha > 0.0:
        sol_logits = extract_solution_logits(
            out.logits,
            batch["prompt_lens"],
            batch["sol_lens"],
            max_sol=topk_ids.shape[1],
        )
        kl_loss = compute_topk_kl_loss(
            student_logits=sol_logits,
            topk_ids=topk_ids,
            topk_teacher_logprobs=topk_logprobs,
            mask=sol_mask,
            temperature=temperature,
            kl_type=kl_type,
        )
    else:
        kl_loss = ce_loss.new_zeros(())

    lm_kd_loss = (1.0 - kd_alpha) * ce_loss + kd_alpha * kl_loss
    metrics: dict[str, float] = {
        "ce_loss": ce_loss.item(),
        "kl_loss": kl_loss.item(),
        "jepa_loss": 0.0,
        "jepa_cos_sim": 0.0,
        "jepa_neg_sim": 0.0,
        "pred_embed_std": 0.0,
        "target_embed_std": 0.0,
    }
    total_val = lm_kd_loss.item()

    if do_backward:
        (lm_kd_loss / grad_accum).backward()
    del out, ce_loss, kl_loss, lm_kd_loss

    # 2. LLM-JEPA latent-space prediction pass (View 1 -> student View 2 or frozen teacher target)
    if jepa_weight > 0.0:
        v1_ids = batch["v1_ids"].to(device)
        v1_mask = batch["v1_mask"].to(device)
        v1_last = batch["v1_last_idx"].to(device)

        bsz = v1_ids.size(0)
        row_idx = torch.arange(bsz, device=device)

        if jepa_target_source == "teacher":
            if jepa_proj is None:
                raise ValueError("jepa_proj must be provided when jepa_target_source='teacher'.")

            # Multi-target Dual [PRED] PLD path (e.g., [PRED]_1 -> mean, [PRED]_2 -> eos)
            if isinstance(jepa_proj, nn.ModuleList):
                if "teacher_targets" not in batch:
                    raise ValueError("Batch is missing 'teacher_targets' for multi-head teacher JEPA.")
                teacher_targets = batch["teacher_targets"].to(device=device, dtype=torch.float32)  # [B, M, D]
                v1_pred_idx = batch["v1_pred_indices"].to(device)  # [B, M]
                num_heads = len(jepa_proj)
                if teacher_targets.size(1) != num_heads:
                    raise ValueError(
                        f"teacher_targets has {teacher_targets.size(1)} targets but jepa_proj has {num_heads} heads."
                    )

                v1_out = model.model(input_ids=v1_ids, attention_mask=v1_mask, use_cache=False)
                head_losses = []
                head_cos = []
                head_pred_std = []
                head_tgt_std = []
                proj_dtype = next(jepa_proj[0].parameters()).dtype

                for m in range(num_heads):
                    pred_m = v1_out.last_hidden_state[row_idx, v1_pred_idx[:, m]]
                    pred_proj_m = jepa_proj[m](pred_m.to(proj_dtype))
                    tgt_m = teacher_targets[:, m, :]
                    if teacher_target_mean is not None:
                        tgt_m = tgt_m - teacher_target_mean[m]

                    loss_m, m_metrics = compute_jepa_loss(pred_proj_m, tgt_m)
                    head_losses.append(loss_m)
                    head_cos.append(m_metrics["jepa_cos_sim"])
                    head_pred_std.append(m_metrics["pred_embed_std"])
                    head_tgt_std.append(m_metrics["target_embed_std"])
                    metrics[f"jepa_cos_sim_{m}"] = m_metrics["jepa_cos_sim"]

                    # Track last head (final outcome [PRED]_2) for off-diagonal collapse check
                    if m == num_heads - 1 and collect_embeddings is not None:
                        pred_buf, tgt_buf = collect_embeddings
                        pred_buf.append(F.normalize(pred_proj_m.detach().float(), dim=-1).cpu())
                        tgt_buf.append(F.normalize(tgt_m.detach().float(), dim=-1).cpu())

                jepa_loss = torch.stack(head_losses).mean()
                total_val += jepa_weight * jepa_loss.item()
                metrics["jepa_loss"] = jepa_loss.item()
                metrics["jepa_cos_sim"] = sum(head_cos) / num_heads
                metrics["jepa_neg_sim"] = 0.0
                metrics["pred_embed_std"] = sum(head_pred_std) / num_heads
                metrics["target_embed_std"] = sum(head_tgt_std) / num_heads

                if do_backward:
                    ((jepa_weight * jepa_loss) / grad_accum).backward()

                metrics["total_loss"] = total_val
                return metrics

            if "teacher_s_emb" not in batch:
                raise ValueError("Batch is missing 'teacher_s_emb' for jepa_target_source='teacher'.")

            # Skip student View 2 completely; use frozen cached teacher target
            target_emb = batch["teacher_s_emb"].to(device=device, dtype=torch.float32)
            if teacher_target_mean is not None:
                target_emb = target_emb - teacher_target_mean

            # View 1 (with gradient): Question + [PRED]_1..k -> project into teacher space
            v1_out = model.model(input_ids=v1_ids, attention_mask=v1_mask, use_cache=False)
            pred_emb = v1_out.last_hidden_state[row_idx, v1_last]
            proj_dtype = next(jepa_proj.parameters()).dtype
            pred_for_loss = jepa_proj(pred_emb.to(proj_dtype))
        elif jepa_target_source == "student":
            v2_ids = batch["v2_ids"].to(device)
            v2_mask = batch["v2_mask"].to(device)
            v2_last = batch["v2_last_idx"].to(device)

            # View 2 (stop-gradient): Solution -> target latent z_target
            with torch.no_grad():
                v2_out = model.model(input_ids=v2_ids, attention_mask=v2_mask, use_cache=False)
                target_emb = pool_target_embeddings(
                    v2_out.last_hidden_state, v2_mask, v2_last, pool_mode=jepa_target_pool
                )

            # View 1 (with gradient): Question + [PRED]_1..k -> predicted latent z_hat
            v1_out = model.model(input_ids=v1_ids, attention_mask=v1_mask, use_cache=False)
            pred_for_loss = v1_out.last_hidden_state[row_idx, v1_last]
        else:
            raise ValueError(
                f"Unsupported jepa_target_source: {jepa_target_source}. Use 'student' or 'teacher'."
            )

        if jepa_loss_type == "cosine":
            jepa_loss, jepa_metrics = compute_jepa_loss(pred_for_loss, target_emb)
        elif jepa_loss_type == "infonce":
            q_tensor = jepa_queue.get() if jepa_queue is not None else None
            jepa_loss, jepa_metrics = compute_jepa_infonce_loss(
                pred_for_loss, target_emb, neg_queue=q_tensor, temperature=jepa_temperature
            )
            if do_backward and jepa_queue is not None:
                jepa_queue.enqueue(target_emb)
        else:
            raise ValueError(f"Unsupported jepa_loss_type: {jepa_loss_type}")

        if collect_embeddings is not None:
            pred_buf, tgt_buf = collect_embeddings
            pred_buf.append(F.normalize(pred_for_loss.detach().float(), dim=-1).cpu())
            tgt_buf.append(F.normalize(target_emb.detach().float(), dim=-1).cpu())

        total_val += jepa_weight * jepa_loss.item()
        metrics["jepa_loss"] = jepa_loss.item()
        metrics.update(jepa_metrics)

        if do_backward:
            ((jepa_weight * jepa_loss) / grad_accum).backward()

    metrics["total_loss"] = total_val
    return metrics


@torch.no_grad()
def evaluate_validation(
    model,
    val_loader: DataLoader,
    kd_alpha: float,
    temperature: float,
    kl_type: str,
    jepa_weight: float,
    device: torch.device,
    jepa_loss_type: str = "cosine",
    jepa_target_pool: str = "last",
    jepa_temperature: float = 0.1,
    jepa_queue: EmbeddingQueue | None = None,
    jepa_target_source: str = "student",
    jepa_proj: nn.Module | None = None,
    teacher_target_mean: torch.Tensor | None = None,
) -> dict[str, float]:
    model.eval()
    if jepa_proj is not None:
        jepa_proj.eval()
    sums: dict[str, float] = {}
    val_pred_embs: list[torch.Tensor] = []
    val_target_embs: list[torch.Tensor] = []
    count = 0
    for batch in val_loader:
        m = compute_and_backward_losses(
            model=model,
            batch=batch,
            kd_alpha=kd_alpha,
            temperature=temperature,
            kl_type=kl_type,
            jepa_weight=jepa_weight,
            device=device,
            do_backward=False,
            jepa_loss_type=jepa_loss_type,
            jepa_target_pool=jepa_target_pool,
            jepa_temperature=jepa_temperature,
            jepa_queue=jepa_queue,
            jepa_target_source=jepa_target_source,
            jepa_proj=jepa_proj,
            collect_embeddings=(val_pred_embs, val_target_embs),
            teacher_target_mean=teacher_target_mean,
        )
        for k, v in m.items():
            sums[k] = sums.get(k, 0.0) + v
        count += 1
    model.train()
    if jepa_proj is not None:
        jepa_proj.train()
    out = {k: v / max(1, count) for k, v in sums.items()}
    out["pred_off_diag_sim"] = compute_off_diag_cos_sim(val_pred_embs)
    out["teacher_off_diag_sim"] = compute_off_diag_cos_sim(val_target_embs)
    return out


def build_optimizer(
    model,
    lr: float,
    weight_decay: float,
    use_8bit_adam: bool,
    extra_params=None,
):
    params = list(model.parameters())
    if extra_params is not None:
        params.extend(extra_params)
    if use_8bit_adam and torch.cuda.is_available():
        import bitsandbytes as bnb

        return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay)
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


def train(cfg: dict) -> dict:
    set_seed(int(cfg.get("seed", 42)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    model_path = cfg["student_init_path"]
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)

    if cfg.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    num_pred = int(cfg.get("num_pred_tokens", 2))
    pred_token_ids = get_pred_token_ids(tokenizer, num_pred)

    cache_dir = Path(cfg["teacher_cache_dir"])
    data_fraction = float(cfg.get("data_fraction", 1.0))
    train_ds = TeacherCacheDataset(
        cache_dir=cache_dir,
        data_fraction=data_fraction,
        split="train",
        val_fraction=float(cfg.get("val_fraction", 0.1)),
        seed=int(cfg.get("seed", 42)),
    )
    val_ds = TeacherCacheDataset(
        cache_dir=cache_dir,
        data_fraction=1.0,
        split="val",
        val_fraction=float(cfg.get("val_fraction", 0.1)),
        seed=int(cfg.get("seed", 42)),
    )

    jepa_weight = float(cfg.get("jepa_weight", 0.0))
    jepa_loss_type = str(cfg.get("jepa_loss_type", "cosine"))
    jepa_target_source = str(cfg.get("jepa_target_source", "student"))
    if jepa_target_source not in ("student", "teacher"):
        raise ValueError(
            f"Unsupported jepa_target_source: {jepa_target_source}. Use 'student' or 'teacher'."
        )
    jepa_target_pool = str(cfg.get("jepa_target_pool", "last"))
    jepa_teacher_target_key = str(cfg.get("jepa_teacher_target_key", "teacher_s_emb"))
    raw_target_keys = cfg.get("jepa_teacher_target_keys", None)
    jepa_teacher_target_keys = [str(k) for k in raw_target_keys] if raw_target_keys else [jepa_teacher_target_key]
    jepa_temperature = float(cfg.get("jepa_temperature", 0.1))

    collate_fn = make_collate_fn(
        tokenizer.pad_token_id,
        pred_token_ids,
        jepa_target_source=jepa_target_source,
        jepa_teacher_target_key=jepa_teacher_target_key,
        jepa_teacher_target_keys=jepa_teacher_target_keys,
    )
    batch_size = int(cfg.get("batch_size", 2))
    grad_accum = int(cfg.get("grad_accum_steps", 8))
    pin_mem = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, pin_memory=pin_mem)

    epochs = int(cfg.get("epochs", 3))
    lr = float(cfg.get("learning_rate", 1e-4))
    weight_decay = float(cfg.get("weight_decay", 0.01))
    kd_alpha = float(cfg.get("kd_alpha", 0.5))
    temperature = float(cfg.get("temperature", 2.0))
    kl_type = str(cfg.get("kl_type", "forward"))
    jepa_queue = (
        EmbeddingQueue(max_size=int(cfg.get("jepa_queue_size", 64)))
        if (jepa_weight > 0.0 and jepa_loss_type == "infonce")
        else None
    )

    jepa_center_target = bool(cfg.get("jepa_center_target", False))
    jepa_proj: nn.Module | None = None
    teacher_target_mean: torch.Tensor | None = None
    if jepa_weight > 0.0 and jepa_target_source == "teacher":
        sample0 = train_ds[0]
        for k in jepa_teacher_target_keys:
            if k not in sample0:
                raise ValueError(
                    f"jepa_target_source='teacher' requires '{k}' in teacher cache records."
                )
        teacher_hidden_dim = int(sample0[jepa_teacher_target_keys[0]].shape[-1])
        student_hidden_dim = int(model.config.hidden_size)
        if len(jepa_teacher_target_keys) == 1:
            jepa_proj = build_jepa_projection(
                student_hidden_dim=student_hidden_dim,
                teacher_hidden_dim=teacher_hidden_dim,
                device=device,
                dtype=dtype,
            )
            if jepa_center_target:
                key0 = jepa_teacher_target_keys[0]
                teacher_target_mean = torch.stack(
                    [rec[key0].float() for rec in train_ds], dim=0
                ).mean(dim=0).to(device=device, dtype=torch.float32)
                torch.save(teacher_target_mean.cpu(), output_dir / "teacher_target_mean.pt")
        else:
            jepa_proj = nn.ModuleList(
                [
                    build_jepa_projection(
                        student_hidden_dim=student_hidden_dim,
                        teacher_hidden_dim=teacher_hidden_dim,
                        device=device,
                        dtype=dtype,
                    )
                    for _ in jepa_teacher_target_keys
                ]
            )
            if jepa_center_target:
                means = [
                    torch.stack([rec[k].float() for rec in train_ds], dim=0).mean(dim=0)
                    for k in jepa_teacher_target_keys
                ]
                teacher_target_mean = torch.stack(means, dim=0).to(device=device, dtype=torch.float32)
                torch.save(teacher_target_mean.cpu(), output_dir / "teacher_target_mean.pt")

    trainable_params = list(model.parameters())
    if jepa_proj is not None:
        trainable_params.extend(jepa_proj.parameters())

    optimizer = build_optimizer(
        model=model,
        lr=lr,
        weight_decay=weight_decay,
        use_8bit_adam=bool(cfg.get("use_8bit_adam", True)),
        extra_params=jepa_proj.parameters() if jepa_proj is not None else None,
    )

    total_opt_steps = max(1, math.ceil(len(train_loader) / grad_accum) * epochs)
    warmup_steps = max(1, int(total_opt_steps * float(cfg.get("warmup_ratio", 0.05))))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    metrics_path = output_dir / "metrics.jsonl"
    best_val_ce = float("inf")
    global_step = 0
    start_time = time.time()

    if isinstance(jepa_proj, nn.ModuleList):
        proj_desc = f", dual_proj={len(jepa_proj)}x({jepa_proj[0].in_features}->{jepa_proj[0].out_features}, bias=False, keys={jepa_teacher_target_keys})"
    elif jepa_proj is not None:
        proj_desc = f", proj={jepa_proj.in_features}->{jepa_proj.out_features}(bias=False)"
    else:
        proj_desc = ""
    print(
        f"Training {cfg.get('run_name', output_dir.name)} | "
        f"train={len(train_ds)} val={len(val_ds)} | epochs={epochs} | "
        f"kd_alpha={kd_alpha} ({kl_type}, tau={temperature}) | "
        f"jepa_weight={jepa_weight} ({jepa_loss_type}, src={jepa_target_source}, "
        f"pool={jepa_target_pool}, k={num_pred}{proj_desc})"
    )

    model.train()
    if jepa_proj is not None:
        jepa_proj.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        accum_metrics: dict[str, float] = {}
        accum_pred_embs: list[torch.Tensor] = []
        accum_target_embs: list[torch.Tensor] = []
        accum_count = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            m = compute_and_backward_losses(
                model=model,
                batch=batch,
                kd_alpha=kd_alpha,
                temperature=temperature,
                kl_type=kl_type,
                jepa_weight=jepa_weight,
                device=device,
                grad_accum=grad_accum,
                do_backward=True,
                jepa_loss_type=jepa_loss_type,
                jepa_target_pool=jepa_target_pool,
                jepa_temperature=jepa_temperature,
                jepa_queue=jepa_queue,
                jepa_target_source=jepa_target_source,
                jepa_proj=jepa_proj,
                collect_embeddings=(accum_pred_embs, accum_target_embs),
                teacher_target_mean=teacher_target_mean,
            )

            for k, v in m.items():
                accum_metrics[k] = accum_metrics.get(k, 0.0) + v
            accum_count += 1

            is_update_step = (step_idx % grad_accum == 0) or (step_idx == len(train_loader))
            if is_update_step:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                avg_m = {k: v / accum_count for k, v in accum_metrics.items()}
                avg_m["pred_off_diag_sim"] = compute_off_diag_cos_sim(accum_pred_embs)
                avg_m["teacher_off_diag_sim"] = compute_off_diag_cos_sim(accum_target_embs)
                vram_gb = (
                    torch.cuda.max_memory_allocated() / (1024**3)
                    if device.type == "cuda"
                    else 0.0
                )
                row = {
                    "type": "train",
                    "epoch": epoch,
                    "step": global_step,
                    "lr": scheduler.get_last_lr()[0],
                    "peak_vram_gb": round(vram_gb, 3),
                    "elapsed_s": round(time.time() - start_time, 1),
                    **{k: round(v, 5) for k, v in avg_m.items()},
                }
                with metrics_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")

                if global_step == 1 or global_step % int(cfg.get("log_every", 5)) == 0:
                    print(
                        f"[ep {epoch} step {global_step}/{total_opt_steps}] "
                        f"tot={avg_m['total_loss']:.4f} ce={avg_m['ce_loss']:.4f} "
                        f"kl={avg_m['kl_loss']:.4f} jepa={avg_m['jepa_loss']:.4f} "
                        f"pos={avg_m['jepa_cos_sim']:.3f} "
                        f"pred_off={avg_m['pred_off_diag_sim']:.3f} "
                        f"tgt_off={avg_m['teacher_off_diag_sim']:.3f} "
                        f"neg={avg_m['jepa_neg_sim']:.3f} "
                        f"std={avg_m['pred_embed_std']:.3f} vram={vram_gb:.2f}GB"
                    )
                accum_metrics = {}
                accum_pred_embs = []
                accum_target_embs = []
                accum_count = 0

        val_m = evaluate_validation(
            model=model,
            val_loader=val_loader,
            kd_alpha=kd_alpha,
            temperature=temperature,
            kl_type=kl_type,
            jepa_weight=jepa_weight,
            device=device,
            jepa_loss_type=jepa_loss_type,
            jepa_target_pool=jepa_target_pool,
            jepa_temperature=jepa_temperature,
            jepa_queue=jepa_queue,
            jepa_target_source=jepa_target_source,
            jepa_proj=jepa_proj,
            teacher_target_mean=teacher_target_mean,
        )
        val_row = {
            "type": "val",
            "epoch": epoch,
            "step": global_step,
            **{k: round(v, 5) for k, v in val_m.items()},
        }
        with metrics_path.open("a") as f:
            f.write(json.dumps(val_row) + "\n")
        print(
            f"--> [VAL ep {epoch}] ce={val_m['ce_loss']:.4f} "
            f"kl={val_m['kl_loss']:.4f} jepa={val_m['jepa_loss']:.4f} "
            f"pos={val_m['jepa_cos_sim']:.3f} "
            f"pred_off={val_m['pred_off_diag_sim']:.3f} "
            f"tgt_off={val_m['teacher_off_diag_sim']:.3f} "
            f"neg={val_m['jepa_neg_sim']:.3f}"
        )

        # Save best model by validation generative CE (comparable across lambda=0 and lambda>0)
        if val_m["ce_loss"] < best_val_ce:
            best_val_ce = val_m["ce_loss"]
            best_dir = output_dir / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            (best_dir / "pred_token_ids.json").write_text(json.dumps(pred_token_ids))
            if jepa_proj is not None:
                torch.save(jepa_proj.state_dict(), output_dir / "jepa_proj_best.pt")

    # Also save final-epoch checkpoint to inspect late-epoch overfitting behavior
    last_dir = output_dir / "last"
    last_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(last_dir)
    tokenizer.save_pretrained(last_dir)
    (last_dir / "pred_token_ids.json").write_text(json.dumps(pred_token_ids))
    if jepa_proj is not None:
        torch.save(jepa_proj.state_dict(), output_dir / "jepa_proj.pt")

    summary = {
        "run_name": cfg.get("run_name", output_dir.name),
        "best_val_ce": round(best_val_ce, 5),
        "total_steps": global_step,
        "peak_vram_gb": round(
            torch.cuda.max_memory_allocated() / (1024**3) if device.type == "cuda" else 0.0, 3
        ),
        "elapsed_s": round(time.time() - start_time, 1),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Standard KD or LLM-JEPA student.")
    p.add_argument("--config", type=Path, required=True)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    train(cfg)
