# Iteration Tracker

Tracks every experimental iteration, its run status, and headline full-dataset (or 250-sample dev) results.

| Iter | Status | Student | Regime / Setup | GSM8K | SVAMP | ASDiv | Overall | Notes |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **1–3** | **Run** *(archived)* | `Qwen3-344M` (12L) | Plain-text + Gold (3–10 ep; Cosine `<eos>` & InfoNCE) | 4–8% | 10–14% | 10–16% | — | 250-sample dev; over-pruned 12L init (`CKA=0.034`), caught `<eos>` saturation and InfoNCE regression |
| **4** | **Run** | `Qwen3-0.6B` (28L) | Plain-text + Gold: Standard KD vs. Self-Target JEPA | 47.2% / 45.2%* | 51.3% / 54.8%* | 61.9% / 60.4%* | 56.1% KD | Full-dataset KD (`n=3,868`); Self-Target JEPA (`*`250-sample) matched KD (`53.5%` vs `53.9%`) |
| **5** | **Run** | `Qwen3-0.6B` (28L) | Plain-text + Gold: Centered `<eos>` PLD | **53.0%** | **60.3%** | **66.2%** | **61.3%** | Full-dataset (`+5.2 pts`, `+201` solved over Iter 4 KD); mean-centering fixed `<eos>` collapse |
| **6** | **Run** | `Qwen3-0.6B` (28L) | Plain-text + Gold: Centered Mean Non-`<eos>` PLD | 52.2% | 55.0% | 63.6% | 59.1% | Full-dataset (`+3.0 pts` over KD, `-2.2 pts` below Iter 5 `<eos>` PLD) |
| **7A** | **Run** *(branch)* | `Qwen3-0.6B` (28L) | Plain-text + Gold: Dual `[PRED]` PLD (50% mean / 50% `<eos>`) | 52.0% | 55.0% | 65.3% | 60.0% | Full-dataset; landed halfway between Iter 6 (`59.1%`) and Iter 5 (`61.3%`) |
| **7B–D** | **Not Run** | `Qwen3-0.6B` (28L) | Tail-window mean, concatenated `[mean, eos]`, seed/weight sweep | — | — | — | — | Superseded by ChatML fix & Iteration 8 |
| **ChatML** | **Run** | `Qwen3-0.6B` (28L) | Native ChatML + Gold: Standard KD vs. Centered `<eos>` PLD | 60.4% vs 61.3% | 67.3% vs 65.0% | 71.1% vs 70.4% | 67.2% vs 66.9% | Fixed `<|im_end|>` looping; PLD tied/trailed KD (`-0.3 pts`) |
| **8** | **Run** | `Qwen3-0.6B` (28L) | ChatML + 4B-Gen (`6,304/7,473` accepted): KD vs. All-5 PLD | 68.7% vs 68.9% | 77.7% vs 77.3% | 81.1% vs 79.6% | **76.6%** vs 75.8% | Full-dataset 512-tok; KD saturated near 4B teacher, All-5 PLD improved CE/KL/CKA/probe but lost `-0.8 pts` |
| **9** | **Not Run** *(paused)* | `Qwen3-407M` (16L, V=152k) | ChatML + 4B-Gen: 16-layer pruned KD vs. All-5 PLD | — | — | — | — | Branch `feat/iter9-qwen407m-16L`; paused to add vocab pruning first |
| **10** | **Run** | `Qwen3-285M` (16L, V=32k) | ChatML + 4B-Gen: 16-layer + Vocab-Pruned KD vs. All-5 PLD | 13.0% vs **17.2%** | 11.0% vs **18.0%** | 15.2% vs **17.7%** | 14.1% vs **17.6%** | Full-dataset 512-tok; PLD beat KD by `+3.5 pts` (`+24.5%` rel, `+134` solved) and raised CKA `0.335 -> 0.448` at 2× faster training (`3.04 GiB` VRAM) |
