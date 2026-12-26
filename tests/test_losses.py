"""Unit tests for CE, Top-K Forward/Reverse KL, and LLM-JEPA stop-gradient losses."""

import torch
import torch.nn.functional as F

from jepa_distill.losses import (
    compute_ce_loss,
    compute_jepa_infonce_loss,
    compute_jepa_loss,
    compute_topk_kl_loss,
)


def test_ce_loss_ignores_prompt_tokens():
    logits = torch.randn(2, 6, 32)
    labels = torch.tensor(
        [
            [-100, -100, -100, 3, 5, 7],
            [-100, -100, 1, 2, 4, -100],
        ]
    )
    loss = compute_ce_loss(logits, labels)
    assert torch.isfinite(loss) and loss.item() > 0


def test_topk_kl_is_zero_when_student_equals_teacher():
    torch.manual_seed(0)
    bsz, seq_len, vocab, k = 2, 5, 128, 16
    logits = torch.randn(bsz, seq_len, vocab)
    log_probs = F.log_softmax(logits, dim=-1)
    topk_vals, topk_ids = torch.topk(log_probs, k=k, dim=-1)
    mask = torch.ones(bsz, seq_len)

    for kl_type in ("forward", "reverse"):
        for tau in (1.0, 2.0, 3.0):
            kl = compute_topk_kl_loss(
                student_logits=logits,
                topk_ids=topk_ids,
                topk_teacher_logprobs=topk_vals,
                mask=mask,
                temperature=tau,
                kl_type=kl_type,
            )
            assert kl.item() < 1e-5, f"Expected ~0 KL for {kl_type}, tau={tau}, got {kl.item()}"


def test_topk_kl_positive_when_distributions_differ():
    torch.manual_seed(1)
    bsz, seq_len, vocab, k = 2, 4, 100, 16
    t_logits = torch.randn(bsz, seq_len, vocab) * 2.0
    s_logits = torch.randn(bsz, seq_len, vocab)
    t_log_probs = F.log_softmax(t_logits, dim=-1)
    topk_vals, topk_ids = torch.topk(t_log_probs, k=k, dim=-1)
    mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=torch.float32)

    for kl_type in ("forward", "reverse"):
        kl = compute_topk_kl_loss(
            student_logits=s_logits,
            topk_ids=topk_ids,
            topk_teacher_logprobs=topk_vals,
            mask=mask,
            temperature=2.0,
            kl_type=kl_type,
        )
        assert kl.item() > 0.01


def test_jepa_loss_stop_gradient_on_target_only():
    torch.manual_seed(2)
    pred = torch.randn(4, 64, requires_grad=True)
    target = torch.randn(4, 64, requires_grad=True)

    loss, metrics = compute_jepa_loss(pred, target)
    loss.backward()

    assert pred.grad is not None and pred.grad.abs().sum().item() > 0
    assert target.grad is None, "Target embedding must be stop-gradient (detached)!"
    assert -1.0 <= metrics["jepa_cos_sim"] <= 1.0
    assert metrics["pred_embed_std"] > 0


def test_jepa_infonce_penalizes_collapsed_constant_vectors():
    # Collapsed constant vectors should get high InfoNCE loss (~log(Q+1)), not ~0
    q_size = 32
    const = torch.ones(2, 64)
    const_queue = torch.ones(q_size, 64)
    collapsed_loss, m_col = compute_jepa_infonce_loss(const, const, neg_queue=const_queue, temperature=0.1)
    assert collapsed_loss.item() > 3.0  # log(33) ~= 3.50
    assert abs(m_col["jepa_cos_sim"] - m_col["jepa_neg_sim"]) < 1e-4

    # Distinct matching pairs should get near-zero InfoNCE loss and stop-grad on target
    torch.manual_seed(7)
    target = torch.randn(2, 64, requires_grad=True)
    pred = target.detach().clone().requires_grad_(True)
    neg_queue = torch.randn(q_size, 64)
    good_loss, m_good = compute_jepa_infonce_loss(pred, target, neg_queue=neg_queue, temperature=0.1)
    good_loss.backward()
    assert good_loss.item() < 0.1
    assert pred.grad is not None and target.grad is None
    assert m_good["jepa_cos_sim"] > m_good["jepa_neg_sim"] + 0.5
