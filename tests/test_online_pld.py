"""Unit tests for model-family abstraction and online floating-teacher LoRA PLD."""

import types

import torch
import torch.nn as nn

from jepa_distill.model_family import format_chat_prompt, resolve_layer_index, select_pred_token_ids
from jepa_distill.train import build_jepa_projection
from jepa_distill.train_online import (
    LoRALinear,
    RunningTargetMean,
    compute_online_step,
    inject_teacher_lora,
    make_online_collate_fn,
)


def test_format_chat_prompt_supports_qwen3_and_smollm2():
    class QwenTok:
        chat_template = "qwen"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            return f"QWEN(think={enable_thinking}):{messages[0]['content']}"

    class SmolTok:
        chat_template = "smol"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return f"SMOL:{messages[0]['content']}"

    q_out = format_chat_prompt("2 + 2?", tokenizer=QwenTok())
    assert q_out.startswith("QWEN(think=False):") and "2 + 2?" in q_out

    s_out = format_chat_prompt("2 + 2?", tokenizer=SmolTok())
    assert s_out.startswith("SMOL:") and "2 + 2?" in s_out

    fallback = format_chat_prompt("2 + 2?", tokenizer=None)
    assert "<|im_start|>user" in fallback and "2 + 2?" in fallback


def test_resolve_layer_index_and_select_pred_tokens():
    assert resolve_layer_index(36, 0.78) == 28
    assert resolve_layer_index(28, 0.78) == 22
    assert resolve_layer_index(16, 0.78) == 12
    assert resolve_layer_index(24, 0.78) == 19
    assert resolve_layer_index(28, -1) == -1
    assert resolve_layer_index(16, 99) == 16

    class DummyTok:
        unk_token_id = 0
        eos_token_id = 1
        pad_token_id = 2

        def __len__(self):
            return 100

        def convert_tokens_to_ids(self, tok):
            return {"<fim_pad>": 10, "<fim_prefix>": 11}.get(tok, None)

    assert select_pred_token_ids(DummyTok(), 2) == [10, 11]


class _TinyLayer(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * (self.self_attn.q_proj(x) + self.self_attn.v_proj(x))


class _TinyBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([_TinyLayer(hidden_size) for _ in range(num_layers)])

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False, use_cache=False):
        h = self.embed(input_ids)
        hs = [h]
        for layer in self.layers:
            h = layer(h)
            hs.append(h)
        return types.SimpleNamespace(
            last_hidden_state=h,
            hidden_states=tuple(hs) if output_hidden_states else None,
        )


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 32, hidden_size: int = 16, num_layers: int = 4) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=hidden_size, num_hidden_layers=num_layers)
        self.model = _TinyBackbone(vocab_size, hidden_size, num_layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False, use_cache=False):
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
            use_cache=use_cache,
        )
        return types.SimpleNamespace(logits=self.lm_head(out.last_hidden_state), hidden_states=out.hidden_states)


def test_lora_linear_identity_at_init_and_teacher_float_gradients():
    torch.manual_seed(7)
    base = nn.Linear(16, 16, bias=False)
    x = torch.randn(2, 5, 16)
    ref = base(x)
    lora = LoRALinear(base, 16, 16, r=4, alpha=8.0, dtype=torch.float32)
    assert torch.allclose(lora(x), ref, atol=1e-6)
    assert not base.weight.requires_grad

    teacher = _TinyCausalLM(vocab_size=32, hidden_size=24, num_layers=4)
    student = _TinyCausalLM(vocab_size=32, hidden_size=16, num_layers=4)
    lora_params = inject_teacher_lora(
        teacher, target_modules=("q_proj", "v_proj"), start_layer_idx=2, r=4, alpha=8.0, dtype=torch.float32
    )
    assert len(lora_params) == 8  # 2 layers * 2 projs * (A, B)
    assert not teacher.model.embed.weight.requires_grad
    assert not teacher.lm_head.weight.requires_grad

    jepa_proj = build_jepa_projection(16, 24)
    collate = make_online_collate_fn(pad_token_id=0, pred_token_ids=[30, 31])
    batch = collate(
        [
            {"prompt_ids": torch.tensor([1, 2, 3]), "solution_ids": torch.tensor([4, 5, 6, 7])},
            {"prompt_ids": torch.tensor([2, 3, 4]), "solution_ids": torch.tensor([5, 6, 7, 8])},
        ]
    )

    running_mean = RunningTargetMean(momentum=0.9)
    metrics = compute_online_step(
        student_model=student,
        teacher_model=teacher,
        batch=batch,
        kd_alpha=0.5,
        temperature=2.0,
        kl_type="reverse",
        topk=8,
        jepa_weight=0.5,
        teacher_float_weight=0.1,
        jepa_proj=jepa_proj,
        device=torch.device("cpu"),
        grad_accum=1,
        do_backward=True,
        student_layer_idx=3,
        teacher_layer_idx=3,
        tail_tokens=3,
        running_mean=running_mean,
    )

    assert metrics["teacher_ce_loss"] > 0
    assert jepa_proj.weight.grad is not None and jepa_proj.weight.grad.abs().sum().item() > 0
    assert student.model.layers[2].self_attn.q_proj.weight.grad is not None
    # Teacher LoRA B weights receive nonzero grad while frozen base teacher weights get None
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in lora_params)
    assert teacher.model.embed.weight.grad is None
    assert teacher.lm_head.weight.grad is None
