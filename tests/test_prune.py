"""Unit tests for depth-pruning index selection and parameter parity."""

import pytest
import torch.nn as nn

from jepa_distill.prune import prune_qwen_model, select_layers_uniform


class _DummyAttn(nn.Module):
    def __init__(self, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.proj = nn.Linear(16, 16)


class _DummyLayer(nn.Module):
    def __init__(self, layer_idx: int):
        super().__init__()
        self.self_attn = _DummyAttn(layer_idx)


class _DummyConfig:
    def __init__(self, num_hidden_layers: int):
        self.num_hidden_layers = num_hidden_layers
        self.layer_types = ["full_attention"] * num_hidden_layers


class _DummyInner(nn.Module):
    def __init__(self, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([_DummyLayer(i) for i in range(num_layers)])


class _DummyQwen(nn.Module):
    def __init__(self, num_layers: int):
        super().__init__()
        self.config = _DummyConfig(num_layers)
        self.model = _DummyInner(num_layers)


def test_select_layers_uniform_bounds_and_count():
    idx = select_layers_uniform(28, 12)
    assert len(idx) == 12
    assert idx[0] == 0
    assert idx[-1] == 27
    assert idx == sorted(set(idx))


def test_select_layers_uniform_invalid():
    with pytest.raises(ValueError):
        select_layers_uniform(28, 1)


def test_prune_remaps_attention_layer_idx():
    model = _DummyQwen(28)
    keep = select_layers_uniform(28, 12)
    pruned = prune_qwen_model(model, keep)
    assert pruned.config.num_hidden_layers == 12
    assert len(pruned.config.layer_types) == 12
    assert len(pruned.model.layers) == 12
    assert [layer.self_attn.layer_idx for layer in pruned.model.layers] == list(range(12))
