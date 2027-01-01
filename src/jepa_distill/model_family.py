"""Model-family abstraction so Qwen3, SmolLM2, and other HF chat LMs swap cleanly."""

from __future__ import annotations

from typing import Any


USER_PROMPT_TEMPLATE = (
    "Solve the following math problem step by step. "
    "End your solution with '#### <number>'.\n\n"
    "{question}"
)

QWEN3_FALLBACK_TEMPLATE = (
    "<|im_start|>user\n"
    "Solve the following math problem step by step. "
    "End your solution with '#### <number>'.\n\n"
    "{question}<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think>\n\n</think>\n\n"
)

# Candidate reserved/unused special tokens across Qwen3, SmolLM2, Llama-3, Gemma
PRED_TOKEN_CANDIDATES = [
    # Qwen3 reserved tokens
    "<|vision_pad|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    # SmolLM2 / StarCoder / general reserved tokens
    "<fim_pad>",
    "<fim_prefix>",
    "<fim_middle>",
    "<fim_suffix>",
    "<file_sep>",
    "<repo_name>",
    "<|reserved_special_token_0|>",
    "<|reserved_special_token_1|>",
    "<|reserved_special_token_2|>",
    "<|reserved_special_token_3|>",
]


def format_chat_prompt(
    question: str,
    tokenizer: Any | None = None,
    enable_thinking: bool = False,
) -> str:
    """Format a math question using the tokenizer's native chat template when available.

    Works seamlessly across Qwen3 (passing `enable_thinking=False`) and models like
    SmolLM2 / Llama-3 whose chat templates do not take `enable_thinking`. Falls back
    to the Qwen3 ChatML template when `tokenizer` is None or has no `chat_template`.
    """
    user_msg = USER_PROMPT_TEMPLATE.format(question=question.strip())
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": user_msg}]
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    return QWEN3_FALLBACK_TEMPLATE.format(question=question.strip())


def resolve_layer_index(num_hidden_layers: int, layer_spec: int | float) -> int:
    """Resolve an explicit layer index or relative depth fraction in (0, 1).

    Examples:
        -1     -> -1 (final layer)
        22     -> 22 (clamped to num_hidden_layers)
        0.78   -> round(0.78 * num_hidden_layers), clamped to [1, num_hidden_layers]
    """
    if isinstance(layer_spec, float) and 0.0 < layer_spec < 1.0:
        idx = int(round(layer_spec * num_hidden_layers))
        return max(1, min(num_hidden_layers, idx))
    idx_int = int(layer_spec)
    if idx_int < 0:
        return idx_int
    return max(1, min(num_hidden_layers, idx_int))


def select_pred_token_ids(tokenizer: Any, num_pred_tokens: int) -> list[int]:
    """Select deterministic reserved token IDs for [PRED] tokens across any model family."""
    ids: list[int] = []
    unk_id = getattr(tokenizer, "unk_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    disallowed = {x for x in (unk_id, eos_id, pad_id) if x is not None}

    for tok in PRED_TOKEN_CANDIDATES:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and int(tid) not in disallowed and int(tid) not in ids:
            ids.append(int(tid))
        if len(ids) >= num_pred_tokens:
            return ids[:num_pred_tokens]

    # Fallback: pick high-index tokens near end of vocab
    vocab_size = len(tokenizer)
    offset = 1
    while len(ids) < num_pred_tokens and offset <= vocab_size:
        tid = vocab_size - offset
        if tid not in disallowed and tid not in ids:
            ids.append(tid)
        offset += 1
    return ids[:num_pred_tokens]
