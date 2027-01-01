"""Interactive CLI to talk to a trained student checkpoint or compare KD vs. PLD side-by-side."""

from __future__ import annotations

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from jepa_distill.data import format_prompt
from jepa_distill.vocab_prune import load_tokenizer_with_remap


def pick_device() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.device("cuda"), dtype
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), torch.float16
    return torch.device("cpu"), torch.float32


def load_model(path: str, device: torch.device, dtype: torch.dtype):
    tok = load_tokenizer_with_remap(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
    return model, tok


@torch.inference_mode()
def generate_reply(
    model,
    tokenizer,
    user_text: str,
    mode: str,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[str, float, int]:
    if mode == "math":
        prompt = format_prompt(user_text, tokenizer=tokenizer)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
    else:
        messages = [{"role": "user", "content": user_text}]
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

    t0 = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    elapsed = time.perf_counter() - t0
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, elapsed, len(gen_ids)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chat with a trained student checkpoint (solo or side-by-side).")
    p.add_argument(
        "--model-path",
        default="checkpoints/iter5_qwen06b_teacher_jepa/best",
        help="Primary model checkpoint path (default: Iteration 5 PLD).",
    )
    p.add_argument(
        "--compare-path",
        default=None,
        help="Optional second checkpoint path to compare side-by-side.",
    )
    p.add_argument(
        "--side-by-side",
        action="store_true",
        help="Shortcut to compare Standard KD (iter4) vs. PLD (iter5).",
    )
    p.add_argument(
        "--mode",
        choices=["math", "free"],
        default="math",
        help="'math' uses the trained Question/Answer prompt; 'free' uses Qwen3 chat template.",
    )
    p.add_argument("--max-new-tokens", type=int, default=256)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device, dtype = pick_device()

    primary_path = args.model_path
    compare_path = args.compare_path
    if args.side_by_side and compare_path is None:
        compare_path = "checkpoints/iter4_qwen06b_kd/best"

    print(f"Loading primary model: {primary_path} ({device}, {dtype})...")
    primary_model, primary_tok = load_model(primary_path, device, dtype)

    compare_model = compare_tok = None
    if compare_path:
        print(f"Loading comparison model: {compare_path}...")
        compare_model, compare_tok = load_model(compare_path, device, dtype)

    print(f"\nReady! Mode={args.mode}. Type a prompt, '/mode math|free' to switch, or 'quit' to exit.")
    mode = args.mode

    while True:
        try:
            q = input(f"\n[{mode}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"q", "quit", "exit"}:
            break
        if q.startswith("/mode "):
            new_mode = q.split(maxsplit=1)[1].strip()
            if new_mode in {"math", "free"}:
                mode = new_mode
                print(f"Switched mode to '{mode}'.")
            else:
                print("Use '/mode math' or '/mode free'.")
            continue

        if compare_model is not None and compare_tok is not None:
            c_text, c_sec, c_toks = generate_reply(
                compare_model, compare_tok, q, mode, args.max_new_tokens, device
            )
            print(f"\n--- {compare_path} ({c_toks} tok, {c_toks / max(c_sec, 1e-6):.0f} tok/s) ---")
            print(c_text)

        p_text, p_sec, p_toks = generate_reply(
            primary_model, primary_tok, q, mode, args.max_new_tokens, device
        )
        header = f"\n--- {primary_path} ({p_toks} tok, {p_toks / max(p_sec, 1e-6):.0f} tok/s) ---"
        print(header)
        print(p_text)


if __name__ == "__main__":
    main()
