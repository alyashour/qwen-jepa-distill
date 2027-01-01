"""Math reasoning evaluator (GSM8K ID, SVAMP/ASDiv OOD) with optional JEPA reranking."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from jepa_distill.data import (
    answers_match,
    extract_numerical_answer,
    format_prompt,
    load_math_dataset,
)
from jepa_distill.train import get_pred_token_ids
from jepa_distill.vocab_prune import load_tokenizer_with_remap


def load_eval_model(model_path: str, load_in_4bit: bool = False):
    tokenizer = load_tokenizer_with_remap(model_path)
    tokenizer.padding_side = "left"

    if load_in_4bit:
        cfg = AutoConfig.from_pretrained(model_path)
        if getattr(cfg, "quantization_config", None) is not None:
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                device_map="auto",
                dtype=torch.bfloat16,
            )
        else:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                quantization_config=bnb_cfg,
                device_map="auto",
                dtype=torch.bfloat16,
            )
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = (
            torch.bfloat16
            if (device == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)

    model.eval()
    return model, tokenizer


@torch.inference_mode()
def jepa_rerank_candidates(
    model,
    tokenizer,
    question: str,
    candidates: list[str],
    pred_token_ids: list[int],
) -> tuple[str, list[float]]:
    """Select the candidate solution whose latent z_y best matches JEPA prediction z_hat."""
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(format_prompt(question, tokenizer=tokenizer), add_special_tokens=True)
    v1_ids = torch.tensor([prompt_ids + pred_token_ids], dtype=torch.long, device=device)
    v1_out = model.model(input_ids=v1_ids, use_cache=False)
    z_hat = v1_out.last_hidden_state[0, -1].float()

    scores: list[float] = []
    for cand in candidates:
        c_ids = tokenizer.encode(cand, add_special_tokens=False)
        if not c_ids:
            scores.append(-1.0)
            continue
        v2_ids = torch.tensor([c_ids], dtype=torch.long, device=device)
        v2_out = model.model(input_ids=v2_ids, use_cache=False)
        z_cand = v2_out.last_hidden_state[0, -1].float()
        scores.append(F.cosine_similarity(z_hat, z_cand, dim=0).item())

    best_idx = int(max(range(len(scores)), key=lambda i: scores[i]))
    return candidates[best_idx], scores


@torch.inference_mode()
def evaluate_math(
    model_path: str,
    dataset: str = "gsm8k",
    split: str = "test",
    max_samples: int | None = None,
    batch_size: int = 8,
    max_new_tokens: int = 256,
    load_in_4bit: bool = False,
    rerank_n: int = 1,
    output_path: Path | None = None,
    seed: int = 42,
) -> dict:
    examples = load_math_dataset(dataset, split=split, max_samples=max_samples, seed=seed)
    model, tokenizer = load_eval_model(model_path, load_in_4bit=load_in_4bit)

    pred_ids_file = Path(model_path) / "pred_token_ids.json"
    if pred_ids_file.exists():
        pred_token_ids = json.loads(pred_ids_file.read_text())
    else:
        pred_token_ids = get_pred_token_ids(tokenizer, num_pred_tokens=2)

    records: list[dict] = []
    correct = 0
    formatted = 0
    total_gen_tokens = 0
    t0 = time.time()

    if rerank_n > 1:
        # Sample N candidates per question and pick best via JEPA latent cosine similarity
        for ex in tqdm(examples, desc=f"Eval+JEPA-Rerank(N={rerank_n}) {dataset}"):
            prompt = format_prompt(ex.question, tokenizer=tokenizer)
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                num_return_sequences=rerank_n,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            prompt_len = inputs["input_ids"].shape[1]
            cands = []
            for row in out:
                gen_tokens = row[prompt_len:]
                total_gen_tokens += int((gen_tokens != tokenizer.pad_token_id).sum().item())
                cands.append(tokenizer.decode(gen_tokens, skip_special_tokens=True).strip())

            chosen, scores = jepa_rerank_candidates(model, tokenizer, ex.question, cands, pred_token_ids)
            pred_ans = extract_numerical_answer(chosen)
            is_ok = answers_match(pred_ans, ex.answer)
            correct += int(is_ok)
            formatted += int("####" in chosen)
            records.append(
                {
                    "example_id": ex.example_id,
                    "question": ex.question,
                    "gold": ex.answer,
                    "pred": pred_ans,
                    "correct": is_ok,
                    "generation": chosen,
                    "rerank_scores": [round(s, 4) for s in scores],
                }
            )
    else:
        for start in tqdm(range(0, len(examples), batch_size), desc=f"Eval {dataset}"):
            batch_ex = examples[start : start + batch_size]
            prompts = [format_prompt(ex.question, tokenizer=tokenizer) for ex in batch_ex]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            prompt_width = inputs["input_ids"].shape[1]

            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for ex, row in zip(batch_ex, out):
                gen_tokens = row[prompt_width:]
                total_gen_tokens += int((gen_tokens != tokenizer.pad_token_id).sum().item())
                gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()
                pred_ans = extract_numerical_answer(gen_text)
                is_ok = answers_match(pred_ans, ex.answer)
                correct += int(is_ok)
                formatted += int("####" in gen_text)
                records.append(
                    {
                        "example_id": ex.example_id,
                        "question": ex.question,
                        "gold": ex.answer,
                        "pred": pred_ans,
                        "correct": is_ok,
                        "generation": gen_text,
                    }
                )

    elapsed = max(1e-6, time.time() - t0)
    summary = {
        "model_path": str(model_path),
        "dataset": dataset,
        "split": split,
        "num_examples": len(examples),
        "rerank_n": rerank_n,
        "accuracy": round(correct / max(1, len(examples)), 4),
        "format_rate": round(formatted / max(1, len(examples)), 4),
        "tokens_per_sec": round(total_gen_tokens / elapsed, 1),
        "elapsed_s": round(elapsed, 1),
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": summary, "predictions": records}
        output_path.write_text(json.dumps(payload, indent=2))

    print(
        f"[{dataset}] {model_path} (rerank={rerank_n}): "
        f"acc={summary['accuracy']*100:.2f}% | fmt={summary['format_rate']*100:.1f}% | "
        f"{summary['tokens_per_sec']} tok/s"
    )
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate math reasoning accuracy on GSM8K/SVAMP/ASDiv.")
    p.add_argument("--model-path", required=True)
    p.add_argument("--dataset", choices=["gsm8k", "svamp", "asdiv"], default="gsm8k")
    p.add_argument("--split", default="test")
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--rerank-n", type=int, default=1, help=">1 enables JEPA latent Best-of-N reranking.")
    p.add_argument("--output-path", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_math(
        model_path=args.model_path,
        dataset=args.dataset,
        split=args.split,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        load_in_4bit=args.load_in_4bit,
        rerank_n=args.rerank_n,
        output_path=args.output_path,
        seed=args.seed,
    )
