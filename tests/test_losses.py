"""Unit tests for CE, Top-K Forward/Reverse KL, and LLM-JEPA stop-gradient losses."""

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from jepa_distill.losses import (
    compute_ce_loss,
    compute_jepa_infonce_loss,
    compute_jepa_loss,
    compute_off_diag_cos_sim,
    compute_topk_kl_loss,
)
from jepa_distill.train import (
    build_jepa_projection,
    build_optimizer,
    compute_and_backward_losses,
    fit_teacher_pca,
    make_collate_fn,
)
from jepa_distill.vocab_prune import VocabMap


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


class _DummyBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.call_count = 0

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        self.call_count += 1
        h = self.proj(self.embed(input_ids))
        return types.SimpleNamespace(last_hidden_state=h)


class _DummyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=hidden_size)
        self.model = _DummyBackbone(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache).last_hidden_state
        return types.SimpleNamespace(logits=self.lm_head(h))


def test_teacher_target_jepa_gradients_and_bias_free_projection():
    torch.manual_seed(11)
    vocab_size, student_dim, teacher_dim, k_top = 32, 16, 24, 4
    model = _DummyCausalLM(vocab_size=vocab_size, hidden_size=student_dim)
    jepa_proj = build_jepa_projection(student_dim, teacher_dim)
    assert jepa_proj.bias is None, "Teacher JEPA projection head must have bias=False!"

    opt = build_optimizer(model, lr=1e-3, weight_decay=0.0, use_8bit_adam=False, extra_params=jepa_proj.parameters())
    opt_param_ids = {id(p) for group in opt.param_groups for p in group["params"]}
    assert id(jepa_proj.weight) in opt_param_ids

    rec = {
        "prompt_ids": torch.tensor([1, 2, 3], dtype=torch.int32),
        "solution_ids": torch.tensor([4, 5, 6], dtype=torch.int32),
        "topk_ids": torch.randint(0, vocab_size, (3, k_top), dtype=torch.int32),
        "topk_logprobs": F.log_softmax(torch.randn(3, k_top), dim=-1).to(torch.float16),
        "teacher_s_emb": torch.randn(teacher_dim, dtype=torch.float16),
    }
    collate = make_collate_fn(pad_token_id=0, pred_token_ids=[30, 31], jepa_target_source="teacher")
    batch = collate([rec])

    assert "teacher_s_emb" in batch and batch["teacher_s_emb"].shape == (1, teacher_dim)
    assert batch["teacher_s_emb"].dtype == torch.float32
    assert not batch["teacher_s_emb"].requires_grad
    assert "v2_ids" not in batch and "v2_mask" not in batch and "v2_last_idx" not in batch

    pred_buf: list[torch.Tensor] = []
    tgt_buf: list[torch.Tensor] = []
    metrics = compute_and_backward_losses(
        model=model,
        batch=batch,
        kd_alpha=0.0,
        temperature=2.0,
        kl_type="reverse",
        jepa_weight=0.5,
        device=torch.device("cpu"),
        grad_accum=1,
        do_backward=True,
        jepa_loss_type="cosine",
        jepa_target_source="teacher",
        jepa_proj=jepa_proj,
        collect_embeddings=(pred_buf, tgt_buf),
    )

    # Backbone called once for LM forward and once for JEPA View 1 (never for View 2)
    assert model.model.call_count == 2
    assert jepa_proj.weight.grad is not None and jepa_proj.weight.grad.abs().sum().item() > 0
    assert model.model.proj.weight.grad is not None and model.model.proj.weight.grad.abs().sum().item() > 0
    assert batch["teacher_s_emb"].grad is None
    assert -1.0 <= metrics["jepa_cos_sim"] <= 1.0
    assert len(pred_buf) == 1 and pred_buf[0].shape == (1, teacher_dim)
    assert len(tgt_buf) == 1 and tgt_buf[0].shape == (1, teacher_dim)

    # Pure JEPA gradient check on student View 1 path (without CE/KL)
    model.zero_grad(set_to_none=True)
    jepa_proj.zero_grad(set_to_none=True)
    pred_emb = model.model(input_ids=batch["v1_ids"], attention_mask=batch["v1_mask"]).last_hidden_state[:, -1]
    pred_proj = jepa_proj(pred_emb)
    jepa_loss, _ = compute_jepa_loss(pred_proj, batch["teacher_s_emb"])
    jepa_loss.backward()
    assert model.model.proj.weight.grad is not None and model.model.proj.weight.grad.abs().sum().item() > 0
    assert jepa_proj.weight.grad is not None and jepa_proj.weight.grad.abs().sum().item() > 0
    assert batch["teacher_s_emb"].grad is None


def test_off_diag_cos_sim_over_batch_size_one_vectors():
    # Edge cases: empty or single vector -> 0.0
    assert compute_off_diag_cos_sim([]) == 0.0
    assert compute_off_diag_cos_sim([torch.randn(1, 8)]) == 0.0

    # Collapsed identical vectors across batch_size=1 micro-batches -> 1.0
    v = torch.tensor([[1.0, 2.0, -1.0, 0.5]])
    collapsed = [v.clone() for _ in range(16)]
    assert abs(compute_off_diag_cos_sim(collapsed) - 1.0) < 1e-5

    # Orthogonal unit vectors -> 0.0
    eye_vecs = [torch.eye(8)[i : i + 1] for i in range(8)]
    assert abs(compute_off_diag_cos_sim(eye_vecs)) < 1e-6

    # Opposite pair -> -1.0
    assert abs(compute_off_diag_cos_sim([torch.tensor([[1.0, 0.0]]), torch.tensor([[-1.0, 0.0]])]) - (-1.0)) < 1e-6

    # Random batch_size=1 list matches explicit pairwise matrix off-diagonal mean
    torch.manual_seed(99)
    vecs = [torch.randn(1, 32) for _ in range(16)]
    fast_val = compute_off_diag_cos_sim(vecs)

    mat = F.normalize(torch.cat(vecs, dim=0).float(), dim=-1)
    sim = mat @ mat.T
    off_mask = ~torch.eye(16, dtype=torch.bool)
    ref_val = sim[off_mask].mean().item()
    assert abs(fast_val - ref_val) < 1e-5


def test_student_target_jepa_backward_compatibility():
    torch.manual_seed(12)
    vocab_size, student_dim, k_top = 32, 16, 4
    model = _DummyCausalLM(vocab_size=vocab_size, hidden_size=student_dim)
    rec = {
        "prompt_ids": torch.tensor([1, 2, 3], dtype=torch.int32),
        "solution_ids": torch.tensor([4, 5, 6], dtype=torch.int32),
        "topk_ids": torch.randint(0, vocab_size, (3, k_top), dtype=torch.int32),
        "topk_logprobs": F.log_softmax(torch.randn(3, k_top), dim=-1).to(torch.float16),
    }
    collate = make_collate_fn(pad_token_id=0, pred_token_ids=[30, 31])
    batch = collate([rec])
    assert "v2_ids" in batch and "v2_mask" in batch and "v2_last_idx" in batch
    assert "teacher_s_emb" not in batch

    metrics = compute_and_backward_losses(
        model=model,
        batch=batch,
        kd_alpha=0.0,
        temperature=2.0,
        kl_type="reverse",
        jepa_weight=0.5,
        device=torch.device("cpu"),
        grad_accum=1,
        do_backward=True,
        jepa_loss_type="cosine",
        jepa_target_pool="mean",
    )
    # Backbone called 3 times: LM forward + JEPA View 2 + JEPA View 1
    assert model.model.call_count == 3
    assert -1.0 <= metrics["jepa_cos_sim"] <= 1.0


def test_teacher_target_mean_centering_removes_shared_direction():
    torch.manual_seed(21)
    vocab_size, student_dim, teacher_dim, k_top = 32, 16, 24, 4
    model = _DummyCausalLM(vocab_size=vocab_size, hidden_size=student_dim)
    jepa_proj = build_jepa_projection(student_dim, teacher_dim)
    shared = torch.ones(teacher_dim) * 10.0
    raw_targets = [shared + torch.randn(teacher_dim) * 0.5 for _ in range(16)]
    mean_vec = torch.stack(raw_targets, dim=0).mean(dim=0)

    assert compute_off_diag_cos_sim(raw_targets) > 0.95

    collate = make_collate_fn(pad_token_id=0, pred_token_ids=[30, 31], jepa_target_source="teacher")
    pred_buf: list[torch.Tensor] = []
    tgt_buf: list[torch.Tensor] = []
    for t in raw_targets:
        rec = {
            "prompt_ids": torch.tensor([1, 2, 3], dtype=torch.int32),
            "solution_ids": torch.tensor([4, 5, 6], dtype=torch.int32),
            "topk_ids": torch.randint(0, vocab_size, (3, k_top), dtype=torch.int32),
            "topk_logprobs": F.log_softmax(torch.randn(3, k_top), dim=-1).to(torch.float16),
            "teacher_s_emb": t.to(torch.float16),
        }
        batch = collate([rec])
        compute_and_backward_losses(
            model=model,
            batch=batch,
            kd_alpha=0.0,
            temperature=2.0,
            kl_type="reverse",
            jepa_weight=0.5,
            device=torch.device("cpu"),
            do_backward=False,
            jepa_loss_type="cosine",
            jepa_target_source="teacher",
            jepa_proj=jepa_proj,
            collect_embeddings=(pred_buf, tgt_buf),
            teacher_target_mean=mean_vec,
        )
    assert abs(compute_off_diag_cos_sim(tgt_buf)) < 0.1


def test_ce_and_kl_are_invariant_to_microbatch_size_with_variable_lengths():
    torch.manual_seed(42)
    vocab, k_top = 64, 8
    logits = torch.randn(2, 7, vocab)
    # Example 0 has 5 valid solution tokens; Example 1 has only 2 valid tokens
    labels = torch.tensor(
        [
            [-100, 1, 2, 3, 4, 5, -100],
            [-100, -100, -100, -100, 6, 7, -100],
        ]
    )
    ce_bs2 = compute_ce_loss(logits, labels)
    ce_bs1_mean = 0.5 * (
        compute_ce_loss(logits[0:1], labels[0:1]) + compute_ce_loss(logits[1:2], labels[1:2])
    )
    assert abs(ce_bs2.item() - ce_bs1_mean.item()) < 1e-6

    s_logits = torch.randn(2, 5, vocab)
    t_log_probs = F.log_softmax(torch.randn(2, 5, vocab), dim=-1)
    topk_vals, topk_ids = torch.topk(t_log_probs, k=k_top, dim=-1)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.float32)

    for kl_type in ("forward", "reverse"):
        kl_bs2 = compute_topk_kl_loss(s_logits, topk_ids, topk_vals, mask, temperature=2.0, kl_type=kl_type)
        kl_bs1_mean = 0.5 * (
            compute_topk_kl_loss(s_logits[0:1], topk_ids[0:1], topk_vals[0:1], mask[0:1], temperature=2.0, kl_type=kl_type)
            + compute_topk_kl_loss(s_logits[1:2], topk_ids[1:2], topk_vals[1:2], mask[1:2], temperature=2.0, kl_type=kl_type)
        )
        assert abs(kl_bs2.item() - kl_bs1_mean.item()) < 1e-5


def test_collate_custom_teacher_target_key():
    mean_vec = torch.arange(12, dtype=torch.float16)
    eos_vec = torch.zeros(12, dtype=torch.float16)
    rec = {
        "prompt_ids": torch.tensor([1, 2], dtype=torch.int32),
        "solution_ids": torch.tensor([3, 4], dtype=torch.int32),
        "topk_ids": torch.zeros((2, 4), dtype=torch.int32),
        "topk_logprobs": torch.zeros((2, 4), dtype=torch.float16),
        "teacher_s_emb": eos_vec,
        "teacher_s_mean_emb": mean_vec,
    }
    collate = make_collate_fn(
        pad_token_id=0,
        pred_token_ids=[30, 31],
        jepa_target_source="teacher",
        jepa_teacher_target_key="teacher_s_mean_emb",
    )
    batch = collate([rec])
    assert torch.allclose(batch["teacher_s_emb"][0], mean_vec.float())


def test_fit_teacher_pca_and_student_mid_layer_isolation():
    torch.manual_seed(101)
    # 64 samples in 32-dim space with strong shared mean + skewed variance
    shared = torch.ones(32) * 5.0
    raw = shared + torch.randn(64, 32) * torch.linspace(4.0, 0.2, 32)
    mean_vec, pca_mat = fit_teacher_pca(raw, pca_dim=8, whiten_power=0.5)
    assert mean_vec.shape == (32,)
    assert pca_mat.shape == (32, 8)
    compressed = (raw - mean_vec) @ pca_mat
    assert compressed.shape == (64, 8)
    assert abs(compute_off_diag_cos_sim(compressed)) < 0.05

    # Verify student mid-layer alignment routes JEPA gradient only to layers <= idx
    class _TwoLayerBackbone(nn.Module):
        def __init__(self, vocab_size: int = 32, hidden_size: int = 16) -> None:
            super().__init__()
            self.embed = nn.Embedding(vocab_size, hidden_size)
            self.layer1 = nn.Linear(hidden_size, hidden_size)
            self.layer2 = nn.Linear(hidden_size, hidden_size)

        def forward(self, input_ids, attention_mask=None, output_hidden_states=False, use_cache=False):
            h0 = self.embed(input_ids)
            h1 = self.layer1(h0)
            h2 = self.layer2(h1)
            hs = (h0, h1, h2) if output_hidden_states else None
            return types.SimpleNamespace(last_hidden_state=h2, hidden_states=hs)

    class _TwoLayerLM(nn.Module):
        def __init__(self, vocab_size: int = 32, hidden_size: int = 16) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(hidden_size=hidden_size)
            self.model = _TwoLayerBackbone(vocab_size, hidden_size)
            self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache).last_hidden_state
            return types.SimpleNamespace(logits=self.lm_head(h))

    model = _TwoLayerLM()
    jepa_proj = build_jepa_projection(16, 8)
    rec = {
        "prompt_ids": torch.tensor([1, 2, 3], dtype=torch.int32),
        "solution_ids": torch.tensor([4, 5, 6], dtype=torch.int32),
        "topk_ids": torch.randint(0, 32, (3, 4), dtype=torch.int32),
        "topk_logprobs": F.log_softmax(torch.randn(3, 4), dim=-1).to(torch.float16),
        "teacher_s_delta_mid_emb": raw[0].to(torch.float16),
    }
    collate = make_collate_fn(
        pad_token_id=0,
        pred_token_ids=[30, 31],
        jepa_target_source="teacher",
        jepa_teacher_target_key="teacher_s_delta_mid_emb",
    )
    batch = collate([rec])

    # Run CE/KL forward without backward, then JEPA backward only at student layer 1
    model.zero_grad(set_to_none=True)
    jepa_proj.zero_grad(set_to_none=True)
    compute_and_backward_losses(
        model=model,
        batch=batch,
        kd_alpha=0.0,
        temperature=2.0,
        kl_type="reverse",
        jepa_weight=0.5,
        device=torch.device("cpu"),
        do_backward=True,
        jepa_target_source="teacher",
        jepa_proj=jepa_proj,
        teacher_target_mean=mean_vec,
        teacher_pca_matrix=pca_mat,
        jepa_student_layer_idx=1,
    )
    assert jepa_proj.weight.grad is not None and jepa_proj.weight.grad.abs().sum().item() > 0
    assert model.model.layer1.weight.grad is not None and model.model.layer1.weight.grad.abs().sum().item() > 0


def test_vocab_map_and_masked_topk_kl_no_nan_or_double_count():
    torch.manual_seed(55)
    # Original vocab=64, keep 16 tokens (every 4th)
    kept = list(range(0, 64, 4))
    vmap = VocabMap(orig_vocab_size=64, new_to_old=kept, fallback_new_id=0)

    ids = torch.tensor([[0, 4, 5, 12]])  # 5 is pruned -> fallback 0
    assert vmap.remap_input_ids(ids).tolist() == [[0, 1, 0, 3]]

    labels = torch.tensor([[-100, 4, 5, 12]])  # 5 is pruned -> -100
    assert vmap.remap_labels(labels).tolist() == [[-100, 1, -100, 3]]

    topk_old = torch.tensor([[[0, 4, 5, 7]]])  # 5 and 7 are pruned
    safe_new, valid = vmap.remap_topk(topk_old)
    assert safe_new.tolist() == [[[0, 1, 0, 0]]]
    assert valid.tolist() == [[[1.0, 1.0, 0.0, 0.0]]]

    # Masked Top-K KL is finite and non-negative for both forward and reverse KL
    s_logits = torch.randn(1, 1, 16, requires_grad=True)
    t_logprobs = F.log_softmax(torch.randn(1, 1, 64), dim=-1).gather(-1, topk_old)
    mask = torch.ones(1, 1)
    for kl_type in ("forward", "reverse"):
        kl = compute_topk_kl_loss(
            student_logits=s_logits,
            topk_ids=safe_new,
            topk_teacher_logprobs=t_logprobs,
            mask=mask,
            temperature=2.0,
            kl_type=kl_type,
            topk_valid_mask=valid,
        )
        assert torch.isfinite(kl) and kl.item() >= 0.0
        kl.backward()
        assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()
        s_logits.grad = None
