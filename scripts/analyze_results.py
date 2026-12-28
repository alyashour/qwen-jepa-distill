"""Aggregate evaluation results and training logs into summary tables & plots."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_eval_summaries(eval_dir: Path) -> list[dict]:
    summaries = []
    if not eval_dir.exists():
        return summaries
    for p in sorted(eval_dir.glob("*.json")):
        data = json.loads(p.read_text())
        if "summary" in data:
            row = dict(data["summary"])
            row["file"] = p.stem
            summaries.append(row)
    return summaries


def write_markdown_table(summaries: list[dict], out_path: Path) -> None:
    lines = [
        "# Experiment Summary Table",
        "",
        "| Run / File | Dataset | Rerank N | Accuracy (%) | Format Rate (%) | Tok/s |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s['file']}` | {s['dataset']} | {s.get('rerank_n', 1)} | "
            f"{s['accuracy']*100:.2f}% | {s['format_rate']*100:.1f}% | {s['tokens_per_sec']} |"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote summary table to {out_path}")


def plot_sample_efficiency(summaries: list[dict], out_path: Path) -> None:
    # Match filenames like kd_10pct_gsm8k or jepa_50pct_svamp
    grouped: dict[tuple[str, str], list[tuple[int, float]]] = {}
    for s in summaries:
        m = re.match(r"^(kd|jepa)_(\d+)pct_(gsm8k|svamp|asdiv)$", s["file"])
        if not m:
            continue
        method, pct_str, ds = m.groups()
        grouped.setdefault((method, ds), []).append((int(pct_str), s["accuracy"] * 100.0))

    if not grouped:
        return

    datasets = sorted({ds for _, ds in grouped})
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4), squeeze=False)
    for ax, ds in zip(axes[0], datasets):
        for method, style in [("kd", "o-"), ("jepa", "s-")]:
            pts = sorted(grouped.get((method, ds), []))
            if pts:
                xs, ys = zip(*pts)
                label = "Standard KD" if method == "kd" else "LLM-JEPA KD"
                ax.plot(xs, ys, style, label=label, linewidth=2)
        ax.set_title(ds.upper())
        ax.set_xlabel("Training Data (%)")
        ax.set_ylabel("Accuracy (%)")
        ax.grid(True, alpha=0.3)
        ax.legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved sample efficiency plot to {out_path}")


def plot_training_dynamics(checkpoints_dir: Path, out_path: Path) -> None:
    metric_files = sorted(checkpoints_dir.glob("*/metrics.jsonl"))
    if not metric_files:
        return

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for mf in metric_files:
        rows = [json.loads(line) for line in mf.read_text().splitlines() if line.strip()]
        train_rows = [r for r in rows if r.get("type") == "train"]
        if not train_rows:
            continue
        steps = [r["step"] for r in train_rows]
        ce = [r["ce_loss"] for r in train_rows]
        cos = [r["jepa_cos_sim"] for r in train_rows]
        label = mf.parent.name
        axes[0].plot(steps, ce, label=label)
        if any(c != 0.0 for c in cos):
            axes[1].plot(steps, cos, label=label)

    axes[0].set_title("Training CE Loss")
    axes[0].set_xlabel("Optimizer Step")
    axes[0].set_ylabel("CE Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title("LLM-JEPA Cosine Similarity")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("cos(z_hat, z_target)")
    axes[1].grid(True, alpha=0.3)
    if axes[1].get_legend_handles_labels()[0]:
        axes[1].legend()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved training dynamics plot to {out_path}")


if __name__ == "__main__":
    eval_dir = Path("results/evals")
    summaries = load_eval_summaries(eval_dir)
    if summaries:
        write_markdown_table(summaries, Path("results/summary_table.md"))
        plot_sample_efficiency(summaries, Path("results/plots/sample_efficiency.png"))
    plot_training_dynamics(Path("checkpoints"), Path("results/plots/training_dynamics.png"))
