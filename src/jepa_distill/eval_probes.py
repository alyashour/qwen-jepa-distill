"""Representation quality evaluation: Linear Probes & Teacher-Student Linear CKA."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from jepa_distill.data import format_prompt
from jepa_distill.vocab_prune import load_tokenizer_with_remap


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Linear Centered Kernel Alignment (CKA) between two representation matrices.

    Works even when X [N, D1] and Y [N, D2] have different hidden dimensions
    (e.g., 344M Student D1=1024 vs. 4B Teacher D2=2560).
    """
    x_c = x - x.mean(axis=0, keepdims=True)
    y_c = y - y.mean(axis=0, keepdims=True)
    hsic = np.linalg.norm(y_c.T @ x_c, ord="fro") ** 2
    norm_x = np.linalg.norm(x_c.T @ x_c, ord="fro")
    norm_y = np.linalg.norm(y_c.T @ y_c, ord="fro")
    denom = float(norm_x * norm_y)
    if denom < 1e-12:
        return 0.0
    return float(hsic / denom)


@torch.inference_mode()
def extract_question_embeddings(
    model_path: str,
    questions: list[str],
) -> np.ndarray:
    """Extract final-layer hidden representation of the last question token."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float32
    )
    tokenizer = load_tokenizer_with_remap(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
    model.eval()

    embs = []
    for q in tqdm(questions, desc=f"Extracting embeddings ({Path(model_path).name})"):
        ids = tokenizer.encode(format_prompt(q, tokenizer=tokenizer), return_tensors="pt").to(device)
        out = model.model(input_ids=ids, use_cache=False)
        embs.append(out.last_hidden_state[0, -1].float().cpu().numpy())
    return np.stack(embs, axis=0)


def evaluate_probes(
    model_path: str,
    teacher_cache_dir: Path,
    max_samples: int = 400,
    output_path: Path | None = None,
    seed: int = 42,
) -> dict:
    """Measure Linear CKA vs. Teacher and Ridge probe R^2 on log-answer magnitude."""
    manifest = json.loads((teacher_cache_dir / "manifest.json").read_text())
    records: list[dict] = []
    for shard in manifest["shards"]:
        records.extend(torch.load(teacher_cache_dir / shard, weights_only=False))
        if len(records) >= max_samples:
            break
    records = records[:max_samples]

    questions = [r["question"] for r in records]
    teacher_q = np.stack([r["teacher_q_emb"].float().numpy() for r in records], axis=0)
    y_mag = np.array([math.log1p(abs(float(r["answer"]))) for r in records], dtype=np.float32)
    y_len = np.array([float(len(r["solution_ids"])) for r in records], dtype=np.float32)

    student_q = extract_question_embeddings(model_path, questions)

    cka_score = linear_cka(student_q, teacher_q)

    # Ridge linear probes (train/test split)
    x_tr, x_te, ym_tr, ym_te = train_test_split(student_q, y_mag, test_size=0.25, random_state=seed)
    probe_mag = Ridge(alpha=10.0).fit(x_tr, ym_tr)
    r2_mag = float(r2_score(ym_te, probe_mag.predict(x_te)))

    x_tr, x_te, yl_tr, yl_te = train_test_split(student_q, y_len, test_size=0.25, random_state=seed)
    probe_len = Ridge(alpha=10.0).fit(x_tr, yl_tr)
    r2_len = float(r2_score(yl_te, probe_len.predict(x_te)))

    # Representation health: effective rank (entropy of normalized singular values)
    s_centered = student_q - student_q.mean(axis=0, keepdims=True)
    _, sv, _ = np.linalg.svd(s_centered, full_matrices=False)
    p = sv / max(1e-12, sv.sum())
    eff_rank = float(np.exp(-(p * np.log(p + 1e-12)).sum()))

    result = {
        "model_path": str(model_path),
        "num_samples": len(records),
        "linear_cka_vs_teacher": round(cka_score, 4),
        "probe_r2_answer_magnitude": round(r2_mag, 4),
        "probe_r2_solution_length": round(r2_len, 4),
        "effective_rank": round(eff_rank, 2),
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(result, indent=2))

    print(json.dumps(result, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Linear CKA and latent linear probes.")
    p.add_argument("--model-path", required=True)
    p.add_argument("--teacher-cache-dir", type=Path, required=True)
    p.add_argument("--max-samples", type=int, default=400)
    p.add_argument("--output-path", type=Path, default=None)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_probes(
        model_path=args.model_path,
        teacher_cache_dir=args.teacher_cache_dir,
        max_samples=args.max_samples,
        output_path=args.output_path,
        seed=args.seed,
    )
