"""Loss functions for Standard KD (CE + Top-K Forward/Reverse KL) and LLM-JEPA."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_ce_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Example-averaged shifted causal next-token cross-entropy loss.

    Prompt tokens and padding positions must be marked with -100 in `labels`.
    Averaging valid tokens per example before averaging across the batch ensures
    exact mathematical invariance across micro-batch sizes (e.g., batch_size=1
    with grad_accum=16 vs. batch_size=4 with grad_accum=4).
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    per_tok = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)).float(),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(shift_labels.shape)
    valid = (shift_labels != -100).float()
    per_ex = (per_tok * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
    has_tokens = valid.sum(dim=1) > 0
    return per_ex[has_tokens].mean() if has_tokens.any() else per_ex.sum() * 0.0


def compute_topk_kl_loss(
    student_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_teacher_logprobs: torch.Tensor,
    mask: torch.Tensor,
    temperature: float = 2.0,
    kl_type: str = "forward",
    topk_valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute (K+1)-bucket Top-K Knowledge Distillation KL loss.

    Args:
        student_logits: [B, T, V] logits at positions predicting solution tokens.
        topk_ids: [B, T, K] int64 indices of teacher's top-K tokens.
        topk_teacher_logprobs: [B, T, K] teacher log_softmax probabilities at tau=1.
        mask: [B, T] float/bool mask (1 for valid solution tokens, 0 for padding).
        temperature: Softmax temperature tau >= 1.0 (gradients scaled by tau^2).
        kl_type: "forward" for D_KL(P || Q) or "reverse" for D_KL(Q || P).
        topk_valid_mask: Optional [B, T, K] mask (1 for kept vocab tokens, 0 for pruned
            teacher tokens whose probability mass folds into the (K+1) tail bucket).
    """
    eps = 1e-7
    tau = float(temperature)
    if tau <= 0:
        raise ValueError(f"temperature must be > 0, got {tau}")

    # 1. Teacher (K+1)-bucket log-probabilities at tau=1 -> softened to tau
    t_topk_log = topk_teacher_logprobs.float()
    t_topk_prob = t_topk_log.exp()
    if topk_valid_mask is not None:
        v = topk_valid_mask.float()
        t_topk_prob = t_topk_prob * v
    t_tail_prob = (1.0 - t_topk_prob.sum(dim=-1, keepdim=True)).clamp(min=eps)
    t_k1_log = torch.cat([t_topk_log, t_tail_prob.log()], dim=-1)
    if topk_valid_mask is not None:
        k1_valid = torch.cat([topk_valid_mask.bool(), torch.ones_like(t_tail_prob, dtype=torch.bool)], dim=-1)
        t_k1_log = t_k1_log.masked_fill(~k1_valid, -1e9)
    p_log = F.log_softmax(t_k1_log / tau, dim=-1)
    p = p_log.exp()

    # 2. Student (K+1)-bucket log-probabilities at tau=1 -> softened to tau
    s_log_full = F.log_softmax(student_logits.float(), dim=-1)
    s_topk_log = s_log_full.gather(dim=-1, index=topk_ids.long())
    s_topk_prob = s_topk_log.exp()
    if topk_valid_mask is not None:
        s_topk_prob = s_topk_prob * v
    s_tail_prob = (1.0 - s_topk_prob.sum(dim=-1, keepdim=True)).clamp(min=eps)
    s_k1_log = torch.cat([s_topk_log, s_tail_prob.log()], dim=-1)
    if topk_valid_mask is not None:
        s_k1_log = s_k1_log.masked_fill(~k1_valid, -1e9)
    q_log = F.log_softmax(s_k1_log / tau, dim=-1)
    q = q_log.exp()

    # 3. Forward KL: sum_x P(x) * (log P(x) - log Q(x))
    #    Reverse KL: sum_x Q(x) * (log Q(x) - log P(x))
    if topk_valid_mask is not None:
        if kl_type == "forward":
            terms = torch.where(k1_valid, p * (p_log - q_log), torch.zeros_like(p))
        elif kl_type == "reverse":
            terms = torch.where(k1_valid, q * (q_log - p_log), torch.zeros_like(q))
        else:
            raise ValueError(f"Unsupported kl_type: {kl_type}. Use 'forward' or 'reverse'.")
        per_tok_kl = terms.sum(dim=-1)
    else:
        if kl_type == "forward":
            per_tok_kl = (p * (p_log - q_log)).sum(dim=-1)
        elif kl_type == "reverse":
            per_tok_kl = (q * (q_log - p_log)).sum(dim=-1)
        else:
            raise ValueError(f"Unsupported kl_type: {kl_type}. Use 'forward' or 'reverse'.")

    # Clamp tiny floating-point negatives around 0
    per_tok_kl = per_tok_kl.clamp(min=0.0) * (tau * tau)

    mask_f = mask.float()
    per_ex = (per_tok_kl * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
    has_tokens = mask_f.sum(dim=1) > 0
    return per_ex[has_tokens].mean() if has_tokens.any() else per_ex.sum() * 0.0


def compute_jepa_loss(
    pred_emb: torch.Tensor,
    target_emb: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute LLM-JEPA cosine similarity loss with stop-gradient on target view.

    Args:
        pred_emb: [B, D] predicted latent from the last [PRED] token of View 1 (Question).
        target_emb: [B, D] target latent from the last token of View 2 (Solution).

    Returns:
        loss: scalar tensor = mean(1 - cos(pred_emb, stop_grad(target_emb)))
        metrics: dict with cosine similarity and batch embedding std (collapse monitor).
    """
    pred_f = pred_emb.float()
    tgt_f = target_emb.detach().float()

    cos_sim = F.cosine_similarity(pred_f, tgt_f, dim=-1)
    loss = (1.0 - cos_sim).mean()

    with torch.no_grad():
        pred_std = (
            pred_f.std(dim=0, unbiased=False).mean().item()
            if pred_f.size(0) > 1
            else pred_f.std().item()
        )
        tgt_std = (
            tgt_f.std(dim=0, unbiased=False).mean().item()
            if tgt_f.size(0) > 1
            else tgt_f.std().item()
        )
        metrics = {
            "jepa_cos_sim": cos_sim.mean().item(),
            "jepa_neg_sim": 0.0,
            "pred_embed_std": pred_std,
            "target_embed_std": tgt_std,
        }
    return loss, metrics


def compute_jepa_infonce_loss(
    pred_emb: torch.Tensor,
    target_emb: torch.Tensor,
    neg_queue: torch.Tensor | None = None,
    temperature: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Contrastive InfoNCE JEPA loss using a FIFO queue of past solution embeddings.

    Prevents soft JEPA saturation (constant-direction shortcuts) even with small
    micro-batches (e.g., batch_size=2 on 8 GiB VRAM) by forcing `pred_emb` to
    match its own `target_emb` more closely than `Q` other recent solutions.
    """
    pred_norm = F.normalize(pred_emb.float(), dim=-1)
    tgt_norm = F.normalize(target_emb.detach().float(), dim=-1)

    # Positive cosine similarity: [B, 1]
    pos_sim = (pred_norm * tgt_norm).sum(dim=-1, keepdim=True)

    # Negative cosine similarities against recent solutions in the queue: [B, Q]
    if neg_queue is not None and neg_queue.numel() > 0:
        queue_norm = F.normalize(neg_queue.detach().float().to(pred_norm.device), dim=-1)
        neg_sim = pred_norm @ queue_norm.T
        logits = torch.cat([pos_sim, neg_sim], dim=-1) / float(temperature)
        neg_sim_mean = neg_sim.mean().item()
    else:
        # Fallback on very first step before queue is populated: in-batch InfoNCE
        sim_matrix = pred_norm @ tgt_norm.T
        bsz = sim_matrix.size(0)
        labels = torch.arange(bsz, device=sim_matrix.device)
        loss = F.cross_entropy(sim_matrix / float(temperature), labels)
        off_diag_mask = ~torch.eye(bsz, dtype=torch.bool, device=sim_matrix.device)
        neg_sim_mean = sim_matrix[off_diag_mask].mean().item() if bsz > 1 else 0.0
        with torch.no_grad():
            pred_std = pred_emb.float().std(dim=0, unbiased=False).mean().item() if bsz > 1 else pred_emb.float().std().item()
            tgt_std = tgt_norm.std(dim=0, unbiased=False).mean().item() if bsz > 1 else tgt_norm.std().item()
        return loss, {
            "jepa_cos_sim": pos_sim.mean().item(),
            "jepa_neg_sim": neg_sim_mean,
            "pred_embed_std": pred_std,
            "target_embed_std": tgt_std,
        }

    # Positive pair is always at column index 0
    labels = torch.zeros(pred_norm.size(0), dtype=torch.long, device=pred_norm.device)
    loss = F.cross_entropy(logits, labels)

    with torch.no_grad():
        bsz = pred_emb.size(0)
        pred_std = pred_emb.float().std(dim=0, unbiased=False).mean().item() if bsz > 1 else pred_emb.float().std().item()
        tgt_std = tgt_norm.std(dim=0, unbiased=False).mean().item() if bsz > 1 else tgt_norm.std().item()
        metrics = {
            "jepa_cos_sim": pos_sim.mean().item(),
            "jepa_neg_sim": neg_sim_mean,
            "pred_embed_std": pred_std,
            "target_embed_std": tgt_std,
        }
    return loss, metrics


def compute_off_diag_cos_sim(
    embeddings: torch.Tensor | list[torch.Tensor],
) -> float:
    """Compute mean pairwise cosine similarity over off-diagonal pairs (i != j).

    Accepts either a [N, D] tensor or a list of [B_i, D] / [D] tensors (such as
    micro-batches of size 1 accumulated across a gradient accumulation window).
    Returns 0.0 when fewer than 2 vectors are provided.
    """
    if isinstance(embeddings, list):
        if not embeddings:
            return 0.0
        parts = [e.unsqueeze(0) if e.ndim == 1 else e for e in embeddings]
        embs = torch.cat(parts, dim=0)
    else:
        embs = embeddings.unsqueeze(0) if embeddings.ndim == 1 else embeddings

    n = embs.size(0)
    if n < 2:
        return 0.0

    with torch.no_grad():
        normed = F.normalize(embs.detach().float(), dim=-1)
        sum_vec = normed.sum(dim=0)
        total_pair_sum = float(torch.dot(sum_vec, sum_vec).item())
        diag_sum = float((normed * normed).sum().item())
        return (total_pair_sum - diag_sum) / float(n * (n - 1))
