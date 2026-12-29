"""Offline Teacher (Qwen3-4B 4-bit NF4) caching of Top-K log-probs and embeddings.

Why offline caching?
On an 8 GiB GPU (RTX 5060), keeping a 4B teacher AND a 344M student + optimizer
in VRAM simultaneously is tight and slow. Running the teacher ONCE offline lets
the student use the full 8 GiB VRAM during training and sweeps.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from jepa_distill.data import (
    MathExample,
    answers_match,
    extract_numerical_answer,
    format_prompt,
    load_math_dataset,
)


def load_teacher_4bit(model_id: str):
    """Load Qwen3-4B in 4-bit NF4 (~2.6 GiB VRAM) with bf16 compute."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    cfg = AutoConfig.from_pretrained(model_id)
    if getattr(cfg, "quantization_config", None) is not None:
        # Already pre-quantized (e.g. unsloth/Qwen3-4B-bnb-4bit)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            device_map="auto",
            dtype=torch.bfloat16,
        )
    else:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_config,
            device_map="auto",
            dtype=torch.bfloat16,
        )
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_teacher_solution(
    model,
    tokenizer,
    question: str,
    max_new_tokens: int = 256,
) -> str:
    """Generate a concise greedy solution from the teacher."""
    prompt = format_prompt(question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    gen_ids = out[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


@torch.inference_mode()
def extract_teacher_record(
    model,
    tokenizer,
    example: MathExample,
    solution_text: str,
    topk: int = 64,
    max_seq_len: int = 512,
) -> dict:
    """Run one teacher forward pass and extract Top-K log-probs + view embeddings.

    Note on temperature invariance:
    Storing exact log-probabilities at tau=1 (log_softmax(z)) preserves raw logits
    up to an additive constant C = logsumexp(z). Therefore, during student training,
    dividing cached log-probs by any temperature tau and applying softmax reproduces
    softmax(z / tau) on the Top-K set!
    """
    prompt_text = format_prompt(example.question)
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=True)
    sol_ids = tokenizer.encode(solution_text, add_special_tokens=False)
    if tokenizer.eos_token_id is not None:
        sol_ids = sol_ids + [tokenizer.eos_token_id]

    full_ids = prompt_ids + sol_ids
    if len(full_ids) > max_seq_len:
        # Preserve the full prompt and truncate only the tail of long solutions
        keep_sol = max(16, max_seq_len - len(prompt_ids))
        sol_ids = sol_ids[:keep_sol]
        full_ids = prompt_ids + sol_ids

    prompt_len = len(prompt_ids)
    input_ids = torch.tensor([full_ids], dtype=torch.long, device=model.device)

    outputs = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    logits = outputs.logits[0]  # [seq_len, vocab]
    last_hidden = outputs.hidden_states[-1][0]  # [seq_len, hidden_size]

    # Next-token prediction at position t predicts token t+1.
    # Solution tokens live at indices [prompt_len .. seq_len - 1],
    # predicted by logits at indices [prompt_len - 1 .. seq_len - 2].
    sol_pred_logits = logits[prompt_len - 1 : len(full_ids) - 1].float()
    log_probs = F.log_softmax(sol_pred_logits, dim=-1)
    topk_vals, topk_ids = torch.topk(log_probs, k=topk, dim=-1)

    # Pooled teacher embeddings for Linear CKA & Predictive Latent Distillation
    q_emb = last_hidden[prompt_len - 1].detach().to(torch.float16).cpu()
    s_emb = last_hidden[-1].detach().to(torch.float16).cpu()
    # Mean-pooled solution hidden states excluding the final <eos> token
    sol_end = len(full_ids) - 1 if len(sol_ids) > 1 else len(full_ids)
    s_mean_emb = last_hidden[prompt_len:sol_end].float().mean(dim=0).detach().to(torch.float16).cpu()

    return {
        "example_id": example.example_id,
        "question": example.question,
        "solution": solution_text,
        "answer": example.answer,
        "prompt_ids": torch.tensor(prompt_ids, dtype=torch.int32),
        "solution_ids": torch.tensor(sol_ids, dtype=torch.int32),
        "topk_ids": topk_ids.to(torch.int32).cpu(),  # [sol_len, K]
        "topk_logprobs": topk_vals.to(torch.float16).cpu(),  # [sol_len, K]
        "teacher_q_emb": q_emb,
        "teacher_s_emb": s_emb,
        "teacher_s_mean_emb": s_mean_emb,
    }


@torch.inference_mode()
def augment_teacher_cache_mean_emb(
    model_id: str,
    cache_dir: Path,
    batch_size: int = 8,
) -> dict:
    """Add mean-pooled non-<eos> `teacher_s_mean_emb` to existing teacher cache shards.

    Runs only `model.model` (skipping `lm_head`) in mini-batches so existing Top-K
    logits and embeddings are preserved untouched while caching runs ~3x faster.
    """
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Teacher cache manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())

    model, tokenizer = load_teacher_4bit(model_id)
    pad_id = tokenizer.pad_token_id
    device = next(model.parameters()).device

    total_updated = 0
    for shard_name in tqdm(manifest["shards"], desc="Augmenting shards with teacher_s_mean_emb"):
        shard_path = cache_dir / shard_name
        records: list[dict] = torch.load(shard_path, weights_only=False)

        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            full_seqs = []
            p_lens = []
            s_lens = []
            for rec in chunk:
                p_ids = rec["prompt_ids"].long()
                s_ids = rec["solution_ids"].long()
                full_seqs.append(torch.cat([p_ids, s_ids], dim=0))
                p_lens.append(len(p_ids))
                s_lens.append(len(s_ids))

            max_len = max(len(x) for x in full_seqs)
            input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
            for i, seq in enumerate(full_seqs):
                input_ids[i, : len(seq)] = seq.to(device)
                attention_mask[i, : len(seq)] = 1

            out = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            hidden = out.last_hidden_state  # [B, T, D_teacher]

            for i, rec in enumerate(chunk):
                p_len = p_lens[i]
                s_len = s_lens[i]
                # Exclude the final <eos> token when solution has >1 token
                end = p_len + s_len - 1 if s_len > 1 else p_len + s_len
                mean_emb = hidden[i, p_len:end].float().mean(dim=0).detach().to(torch.float16).cpu()
                rec["teacher_s_mean_emb"] = mean_emb
                total_updated += 1

        tmp_path = shard_path.with_suffix(".pt.tmp")
        torch.save(records, tmp_path)
        tmp_path.replace(shard_path)

    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )
    manifest["has_teacher_s_mean_emb"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(
        f"Augmented {total_updated} records in {cache_dir} with teacher_s_mean_emb "
        f"(peak VRAM: {peak_vram_gb:.2f} GiB)"
    )
    return manifest


def build_teacher_cache(
    model_id: str,
    output_dir: Path,
    split: str = "train",
    max_samples: int | None = None,
    topk: int = 64,
    max_seq_len: int = 512,
    shard_size: int = 500,
    generate_solutions: bool = False,
    seed: int = 42,
) -> dict:
    """Cache teacher outputs into resumable sharded .pt files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    examples = load_math_dataset("gsm8k", split=split, max_samples=max_samples, seed=seed)
    model, tokenizer = load_teacher_4bit(model_id)

    shards: list[str] = []
    buffer: list[dict] = []
    shard_idx = 0
    teacher_accepted = 0
    total_processed = 0

    pbar = tqdm(examples, desc=f"Caching teacher ({model_id})")
    for ex in pbar:
        sol_text = ex.solution
        if generate_solutions:
            gen = generate_teacher_solution(model, tokenizer, ex.question)
            pred_ans = extract_numerical_answer(gen)
            if answers_match(pred_ans, ex.answer):
                sol_text = gen
                teacher_accepted += 1

        record = extract_teacher_record(
            model=model,
            tokenizer=tokenizer,
            example=ex,
            solution_text=sol_text,
            topk=topk,
            max_seq_len=max_seq_len,
        )
        buffer.append(record)
        total_processed += 1

        if len(buffer) >= shard_size:
            shard_name = f"shard_{shard_idx:04d}.pt"
            torch.save(buffer, output_dir / shard_name)
            shards.append(shard_name)
            buffer = []
            shard_idx += 1

        if total_processed % 16 == 0 and torch.cuda.is_available():
            mem_gb = torch.cuda.max_memory_allocated() / (1024**3)
            pbar.set_postfix(peak_vram_gb=f"{mem_gb:.2f}")

    if buffer:
        shard_name = f"shard_{shard_idx:04d}.pt"
        torch.save(buffer, output_dir / shard_name)
        shards.append(shard_name)

    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )
    manifest = {
        "teacher_model": model_id,
        "dataset": "gsm8k",
        "split": split,
        "num_examples": total_processed,
        "topk": topk,
        "max_seq_len": max_seq_len,
        "generate_solutions": generate_solutions,
        "teacher_accepted": teacher_accepted,
        "peak_vram_gb": round(peak_vram_gb, 3),
        "shards": shards,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Saved {total_processed} teacher records to {output_dir} (peak VRAM: {peak_vram_gb:.2f} GiB)")
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cache offline Qwen3-4B Top-K logits and embeddings.")
    p.add_argument("--teacher-model", default="unsloth/Qwen3-4B-bnb-4bit")
    p.add_argument("--output-dir", type=Path, default=Path("data/teacher_cache"))
    p.add_argument("--split", default="train")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--topk", type=int, default=64)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--shard-size", type=int, default=500)
    p.add_argument(
        "--generate-solutions",
        action="store_true",
        help="Use rejection-sampled teacher generations instead of gold GSM8K solutions.",
    )
    p.add_argument(
        "--augment-mean-emb",
        action="store_true",
        help="Add mean-pooled non-<eos> teacher_s_mean_emb to existing shards in --output-dir.",
    )
    p.add_argument("--batch-size", type=int, default=8, help="Batch size for --augment-mean-emb.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.augment_mean_emb:
        augment_teacher_cache_mean_emb(
            model_id=args.teacher_model,
            cache_dir=args.output_dir,
            batch_size=args.batch_size,
        )
    else:
        build_teacher_cache(
            model_id=args.teacher_model,
            output_dir=args.output_dir,
            split=args.split,
            max_samples=args.max_samples,
            topk=args.topk,
            max_seq_len=args.max_seq_len,
            shard_size=args.shard_size,
            generate_solutions=args.generate_solutions,
            seed=args.seed,
        )
