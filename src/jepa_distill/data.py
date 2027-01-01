"""Dataset loading, formatting, subsampling, and numerical answer parsing."""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Iterable

from jepa_distill.model_family import QWEN3_FALLBACK_TEMPLATE, format_chat_prompt


PROMPT_TEMPLATE = QWEN3_FALLBACK_TEMPLATE


@dataclass(frozen=True)
class MathExample:
    example_id: str
    question: str
    solution: str
    answer: str
    dataset: str


def format_prompt(question: str, tokenizer=None, enable_thinking: bool = False) -> str:
    """Format a math question consistently across any chat model family."""
    return format_chat_prompt(question, tokenizer=tokenizer, enable_thinking=enable_thinking)


def normalize_number(raw: str) -> str | None:
    """Normalize a raw numerical string into a canonical comparable form."""
    if raw is None:
        return None
    s = str(raw).strip()
    s = s.replace(",", "").replace("$", "").replace("%", "").strip()
    s = s.rstrip(".")
    if not s:
        return None

    # Handle simple fractions like "3/4"
    if re.fullmatch(r"[+-]?\d+/\d+", s):
        num_str, den_str = s.split("/")
        den = float(den_str)
        if den == 0:
            return None
        val = float(num_str) / den
        return _format_float(val)

    try:
        val = float(s)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return _format_float(val)


def _format_float(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.6f}".rstrip("0").rstrip(".")


def extract_numerical_answer(text: str) -> str | None:
    """Extract the final numerical answer from a model generation or solution."""
    if not text:
        return None

    # 1. Explicit GSM8K '#### <number>' marker (prefer the last occurrence)
    hash_matches = re.findall(r"####\s*([+-]?\$?[\d,]+(?:\.\d+)?(?:/\d+)?)", text)
    if hash_matches:
        parsed = normalize_number(hash_matches[-1])
        if parsed is not None:
            return parsed

    # 2. LaTeX \boxed{...}
    boxed_matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed_matches:
        parsed = normalize_number(boxed_matches[-1])
        if parsed is not None:
            return parsed

    # 3. "The answer is <number>" / "Final answer: <number>"
    phrase_matches = re.findall(
        r"(?:final\s+answer|the\s+answer\s+is)\s*[:=]?\s*([+-]?\$?[\d,]+(?:\.\d+)?(?:/\d+)?)",
        text,
        flags=re.IGNORECASE,
    )
    if phrase_matches:
        parsed = normalize_number(phrase_matches[-1])
        if parsed is not None:
            return parsed

    # 4. Fallback: last number in the text
    num_matches = re.findall(r"[+-]?\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", text)
    if num_matches:
        return normalize_number(num_matches[-1])

    return None


def answers_match(pred: str | None, gold: str | None, tol: float = 1e-4) -> bool:
    """Check whether two extracted answers are numerically equivalent."""
    p = normalize_number(pred) if pred is not None else None
    g = normalize_number(gold) if gold is not None else None
    if p is None or g is None:
        return False
    try:
        return abs(float(p) - float(g)) <= tol
    except ValueError:
        return p == g


def _clean_gsm8k_solution(raw_answer: str) -> tuple[str, str]:
    """Remove GSM8K <<calc>> annotations while keeping clean steps + #### final."""
    cleaned = re.sub(r"<<[^>]+>>", "", raw_answer).strip()
    gold = extract_numerical_answer(cleaned) or ""
    return cleaned, gold


def load_math_dataset(
    name: str,
    split: str = "test",
    max_samples: int | None = None,
    seed: int = 42,
) -> list[MathExample]:
    """Load GSM8K (ID), SVAMP (OOD), ASDiv (OOD), or MetaMathQA into unified MathExamples."""
    from datasets import load_dataset

    key = name.lower().strip()
    examples: list[MathExample] = []

    if key == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split=split)
        for idx, row in enumerate(ds):
            sol, gold = _clean_gsm8k_solution(row["answer"])
            examples.append(
                MathExample(
                    example_id=f"gsm8k_{split}_{idx}",
                    question=row["question"].strip(),
                    solution=sol,
                    answer=gold,
                    dataset="gsm8k",
                )
            )
    elif key == "svamp":
        ds = load_dataset("ChilleD/SVAMP", split=split)
        for idx, row in enumerate(ds):
            body = row.get("Body", "").strip()
            q = row.get("Question", "").strip()
            full_q = f"{body} {q}".strip() if body else row.get("question_concat", q).strip()
            gold = normalize_number(str(row["Answer"])) or str(row["Answer"]).strip()
            eq = row.get("Equation", "").strip()
            sol = f"{eq}\n#### {gold}" if eq else f"#### {gold}"
            examples.append(
                MathExample(
                    example_id=f"svamp_{split}_{idx}",
                    question=full_q,
                    solution=sol,
                    answer=gold,
                    dataset="svamp",
                )
            )
    elif key == "asdiv":
        # Try common HuggingFace mirrors for ASDiv
        ds = None
        for repo_id, hf_split in [
            ("EleutherAI/asdiv", "validation"),
            ("MU-NLPC/Calc-asdiv_a", "test"),
        ]:
            try:
                ds = load_dataset(repo_id, split=hf_split)
                break
            except Exception:
                continue
        if ds is None:
            raise RuntimeError("Could not load ASDiv from HuggingFace.")

        for idx, row in enumerate(ds):
            body = str(row.get("body", "")).strip()
            q = str(row.get("question", "")).strip()
            full_q = f"{body} {q}".strip() if body else q
            raw_ans = str(row.get("answer", row.get("result", "")))
            gold = extract_numerical_answer(raw_ans)
            if gold is None:
                continue  # skip non-numeric ASDiv items
            examples.append(
                MathExample(
                    example_id=f"asdiv_{idx}",
                    question=full_q,
                    solution=f"#### {gold}",
                    answer=gold,
                    dataset="asdiv",
                )
            )
    elif key == "metamath":
        ds = load_dataset("meta-math/MetaMathQA", split="train")
        for idx, row in enumerate(ds):
            qtype = str(row.get("type", ""))
            if not qtype.startswith("GSM"):
                continue
            q = str(row.get("query", "")).strip()
            resp = str(row.get("response", "")).strip()
            gold = extract_numerical_answer(resp)
            if not q or gold is None:
                continue
            # Normalize MetaMath's "The answer is: X" ending to "#### X"
            sol = re.sub(r"The answer is:\s*[^\n]+$", f"#### {gold}", resp).strip()
            if "####" not in sol:
                sol = f"{sol}\n#### {gold}"
            examples.append(
                MathExample(
                    example_id=f"metamath_{idx}",
                    question=q,
                    solution=sol,
                    answer=gold,
                    dataset="metamath",
                )
            )
    elif key == "gsm8k+metamath":
        gsm = load_math_dataset("gsm8k", split=split, max_samples=None, seed=seed)
        seen = {ex.question for ex in gsm}
        meta_budget = max(0, max_samples - len(gsm)) if max_samples is not None else None
        meta_all = load_math_dataset("metamath", split="train", max_samples=None, seed=seed)
        meta_dedup = [ex for ex in meta_all if ex.question not in seen]
        if meta_budget is not None and meta_budget < len(meta_dedup):
            rng = random.Random(seed)
            idxs = list(range(len(meta_dedup)))
            rng.shuffle(idxs)
            meta_dedup = [meta_dedup[i] for i in sorted(idxs[:meta_budget])]
        return gsm + meta_dedup
    else:
        raise ValueError(
            f"Unsupported dataset: {name}. Choose from gsm8k, svamp, asdiv, metamath, gsm8k+metamath."
        )

    if max_samples is not None and max_samples < len(examples):
        rng = random.Random(seed)
        indices = list(range(len(examples)))
        rng.shuffle(indices)
        selected = sorted(indices[:max_samples])
        examples = [examples[i] for i in selected]

    return examples


def subsample_examples(
    examples: Iterable[MathExample],
    fraction: float,
    seed: int = 42,
) -> list[MathExample]:
    """Deterministically subsample a fraction (0 < fraction <= 1.0) of examples."""
    items = list(examples)
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")
    if fraction >= 1.0:
        return items
    k = max(1, int(round(len(items) * fraction)))
    rng = random.Random(seed)
    indices = list(range(len(items)))
    rng.shuffle(indices)
    return [items[i] for i in sorted(indices[:k])]
