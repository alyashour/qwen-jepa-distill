"""Generate publication-grade summary tables and plots for KD vs. LLM-JEPA vs. PLD."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Colorblind-safe palette (Okabe-Ito inspired)
COLORS = {
    "init": "#7F8C8D",
    "kd": "#2E86AB",
    "jepa": "#E67E22",
    "pld_mean": "#6C5CE7",
    "pld": "#1B998B",
    "pld_last": "#146B61",
    "teacher": "#2C3E50",
    "pos": "#1B998B",
    "pred_off": "#D95F02",
    "tgt_off": "#636E72",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#DDDDDD",
            "figure.dpi": 180,
            "savefig.bbox": "tight",
        }
    )


def wilson_ci_95(acc: float, n: int) -> tuple[float, float]:
    """Return (lower_err, upper_err) in percentage points for a 95% Wilson interval."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    denom = 1.0 + (z * z) / n
    center = (acc + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((acc * (1.0 - acc) + (z * z) / (4.0 * n)) / n)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return ((acc - lo) * 100.0, (hi - acc) * 100.0)


def load_eval_map(eval_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not eval_dir.exists():
        return out
    for p in sorted(eval_dir.glob("*.json")):
        data = json.loads(p.read_text())
        if "summary" in data:
            row = dict(data["summary"])
            row["file"] = p.stem
            out[p.stem] = row
    return out


def load_probes(eval_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not eval_dir.exists():
        return out
    for p in sorted(eval_dir.glob("probes_*.json")):
        out[p.stem] = json.loads(p.read_text())
    return out


def load_metrics_jsonl(path: Path) -> tuple[list[dict], list[dict]]:
    if not path.exists():
        return [], []
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    train_rows = [r for r in rows if r.get("type") == "train"]
    val_rows = [r for r in rows if r.get("type") == "val"]
    return train_rows, val_rows


def rolling_mean(values: list[float], window: int = 25) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < window:
        return arr
    kernel = np.ones(window, dtype=np.float64) / window
    # Pad edges so output length matches input length
    pad_l = window // 2
    pad_r = window - 1 - pad_l
    padded = np.pad(arr, (pad_l, pad_r), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def plot_full_dataset_comparison(evals: dict[str, dict], out_path: Path) -> None:
    """Plot full-dataset Standard KD vs. PLD (Mean) vs. PLD (Centered EOS) with 95% Wilson CIs."""
    datasets = [("gsm8k", "GSM8K\n(ID)"), ("svamp", "SVAMP\n(OOD)"), ("asdiv", "ASDiv\n(OOD)")]
    models = [
        ("Standard KD", "full_iter4_qwen06b_kd_best", COLORS["kd"]),
        ("PLD (Mean Non-EOS)", "full_iter6_qwen06b_pld_mean_best", COLORS["pld_mean"]),
        ("PLD (Centered EOS)", "full_iter5_qwen06b_teacher_jepa_best", COLORS["pld"]),
    ]
    present_models = [
        m for m in models if all(f"{m[1]}_{ds}" in evals for ds, _ in datasets)
    ]
    if len(present_models) < 2:
        return

    labels = []
    n_tot = 0
    for ds, title in datasets:
        n = int(evals[f"{present_models[0][1]}_{ds}"]["num_examples"])
        labels.append(f"{title}\n(n={n:,})")
        n_tot += n
    labels.append(f"All Benchmarks\n(n={n_tot:,})")

    x = np.arange(len(labels))
    n_m = len(present_models)
    width = 0.25 if n_m == 3 else 0.36
    offsets = np.linspace(-(n_m - 1) * width / 2, (n_m - 1) * width / 2, n_m)

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    all_vals: list[list[float]] = []
    all_hi: list[list[float]] = []

    for offset, (label, prefix, color) in zip(offsets, present_models):
        vals, lo_e, hi_e = [], [], []
        tot_c = 0
        for ds, _ in datasets:
            r = evals[f"{prefix}_{ds}"]
            n = int(r["num_examples"])
            acc = r["accuracy"]
            vals.append(acc * 100.0)
            lo, hi = wilson_ci_95(acc, n)
            lo_e.append(lo)
            hi_e.append(hi)
            tot_c += round(acc * n)
        micro = tot_c / n_tot
        vals.append(micro * 100.0)
        lo, hi = wilson_ci_95(micro, n_tot)
        lo_e.append(lo)
        hi_e.append(hi)
        all_vals.append(vals)
        all_hi.append(hi_e)

        ax.bar(
            x + offset,
            vals,
            width,
            yerr=[lo_e, hi_e],
            capsize=3.5,
            label=label,
            color=color,
            error_kw={"elinewidth": 1.1, "ecolor": "#333333"},
        )
        is_best = prefix == "full_iter5_qwen06b_teacher_jepa_best"
        for i, (v, h) in enumerate(zip(vals, hi_e)):
            ax.text(
                x[i] + offset,
                v + h + 0.9,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold" if is_best else "normal",
                color="#0F5C54" if is_best else "#222222",
            )

    # Annotate gain of PLD (Centered EOS) over Standard KD
    kd_vals, pld_vals = all_vals[0], all_vals[-1]
    for i in range(len(labels)):
        top_y = max(all_vals[m][i] + all_hi[m][i] for m in range(n_m)) + 5.6
        delta = pld_vals[i] - kd_vals[i]
        ax.text(
            x[i],
            top_y,
            f"PLD vs KD: +{delta:.2f} pts",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#0F5C54",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#E6F5F3", "edgecolor": "#1B998B", "linewidth": 0.8},
        )

    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_title("Full-Dataset Accuracy: Standard KD vs. PLD Target Pooling (Qwen3-0.6B)", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 90)
    ax.legend(loc="upper center", ncol=n_m, frameon=True)
    fig.text(
        0.5,
        -0.02,
        "Error bars: 95% Wilson CI | Identical 596M inference architecture & speed",
        ha="center",
        va="top",
        fontsize=8.8,
        color="#555555",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_qwen06b_ablation_overview(evals: dict[str, dict], out_path: Path) -> None:
    """Plot 4-way Qwen3-0.6B progression on 250-sample matched dev splits + 4B Teacher reference."""
    datasets = [("gsm8k", "GSM8K (ID)"), ("svamp", "SVAMP (OOD)"), ("asdiv", "ASDiv (OOD)")]
    series = [
        ("Zero-Shot Init", "qwen06b_init", COLORS["init"]),
        ("Standard KD", "iter4_qwen06b_kd_best", COLORS["kd"]),
        ("Self-Target LLM-JEPA", "iter4_qwen06b_jepa_best", COLORS["jepa"]),
        ("Predictive Latent Distillation (PLD)", "iter5_qwen06b_teacher_jepa_best", COLORS["pld"]),
    ]

    for _, prefix, _ in series:
        if not all(f"{prefix}_{ds}" in evals for ds, _ in datasets):
            return

    x = np.arange(len(datasets) + 1)
    width = 0.19
    fig, ax = plt.subplots(figsize=(10.5, 5.2))

    offsets = np.linspace(-1.5 * width, 1.5 * width, len(series))
    for offset, (label, prefix, color) in zip(offsets, series):
        vals = [evals[f"{prefix}_{ds}"]["accuracy"] * 100.0 for ds, _ in datasets]
        vals.append(float(np.mean(vals)))
        bars = ax.bar(x + offset, vals, width, label=label, color=color)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.9,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold" if prefix == "iter5_qwen06b_teacher_jepa_best" else "normal",
                color="#222222",
            )

    # Overlay 4B teacher upper-bound markers if present
    if all(f"teacher_{ds}" in evals for ds, _ in datasets):
        t_vals = [evals[f"teacher_{ds}"]["accuracy"] * 100.0 for ds, _ in datasets]
        t_vals.append(float(np.mean(t_vals)))
        for xi, tv in zip(x, t_vals):
            ax.hlines(
                tv,
                xi - 0.39,
                xi + 0.39,
                colors=COLORS["teacher"],
                linestyles="--",
                linewidth=1.6,
                label="Qwen3-4B Teacher (4-bit)" if xi == 0 else None,
            )
            ax.text(xi, tv + 1.0, f"4B: {tv:.1f}%", ha="center", va="bottom", fontsize=8.3, color=COLORS["teacher"])

    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_title("Qwen3-0.6B Ablation Progression (250-Sample Matched Dev Splits, 4 Epochs)")
    ax.set_xticks(x)
    ax.set_xticklabels([title for _, title in datasets] + ["3-Dataset Mean"])
    ax.set_ylim(0, 96)
    ax.legend(loc="upper left", ncol=2, fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_qwen06b_val_dynamics(checkpoints_dir: Path, out_path: Path) -> None:
    """Plot clean 3-panel Qwen3-0.6B training/validation dynamics + PLD collapse diagnostic."""
    runs = [
        ("Standard KD", "iter4_qwen06b_kd", COLORS["kd"], "o-"),
        ("Self-Target LLM-JEPA", "iter4_qwen06b_jepa", COLORS["jepa"], "s-"),
        ("PLD (Mean Non-EOS)", "iter6_qwen06b_pld_mean", COLORS["pld_mean"], "^-"),
        ("PLD (Centered EOS)", "iter5_qwen06b_teacher_jepa", COLORS["pld"], "D-"),
    ]
    loaded: list[tuple[str, str, str, list[dict], list[dict]]] = []
    for label, dirname, color, style in runs:
        tr, va = load_metrics_jsonl(checkpoints_dir / dirname / "metrics.jsonl")
        if tr and va:
            loaded.append((label, color, style, tr, va))

    if not loaded:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    # Panel 1: Validation CE Loss (with faint smoothed train CE)
    ax = axes[0]
    for label, color, style, tr, va in loaded:
        val_ep = [r["epoch"] for r in va]
        val_ce = [r["ce_loss"] for r in va]
        ax.plot(val_ep, val_ce, style, color=color, linewidth=2.2, markersize=6, label=label)
    ax.set_title("Validation Cross-Entropy Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CE Loss (lower is better)")
    ax.set_xticks([1, 2, 3, 4])
    ax.legend(loc="upper right", fontsize=8.8)

    # Panel 2: Validation Reverse KL Loss
    ax = axes[1]
    for label, color, style, tr, va in loaded:
        val_ep = [r["epoch"] for r in va]
        val_kl = [r["kl_loss"] for r in va]
        ax.plot(val_ep, val_kl, style, color=color, linewidth=2.2, markersize=6, label=label)
    ax.set_title("Validation Reverse KL Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Top-64 Reverse KL (lower is better)")
    ax.set_xticks([1, 2, 3, 4])
    ax.legend(loc="upper right", fontsize=8.8)

    # Panel 3: PLD Latent Alignment & Non-Collapse Diagnostic
    ax = axes[2]
    pld_tr, pld_va = load_metrics_jsonl(checkpoints_dir / "iter5_qwen06b_teacher_jepa" / "metrics.jsonl")
    if pld_tr and pld_va:
        steps = [r["step"] for r in pld_tr]
        pos_sm = rolling_mean([r["jepa_cos_sim"] for r in pld_tr], window=25)
        pred_off_sm = rolling_mean([r.get("pred_off_diag_sim", 0.0) for r in pld_tr], window=25)
        tgt_off_sm = rolling_mean([r.get("teacher_off_diag_sim", 0.0) for r in pld_tr], window=25)

        ax.plot(steps, pos_sm, color=COLORS["pos"], linewidth=2.0, label="Train Positive Sim (smoothed)")
        ax.plot(steps, pred_off_sm, color=COLORS["pred_off"], linewidth=1.8, alpha=0.85, label="Train Pred Off-Diag Sim")
        ax.plot(steps, tgt_off_sm, color=COLORS["tgt_off"], linewidth=1.4, linestyle=":", label="Centered Teacher Off-Diag (~0)")

        val_steps = [r["step"] for r in pld_va]
        val_pos = [r["jepa_cos_sim"] for r in pld_va]
        val_pred_off = [r.get("pred_off_diag_sim", 0.0) for r in pld_va]
        ax.scatter(val_steps, val_pos, color="#0D5C54", s=55, zorder=5, marker="D", label="Val Positive Sim")
        ax.scatter(val_steps, val_pred_off, color="#A84300", s=45, zorder=5, marker="X", label="Val Pred Off-Diag Sim")

        ax.axhline(0.0, color="#999999", linewidth=0.9, linestyle="-")
        ax.set_ylim(-0.08, 1.05)
        ax.set_title("PLD Latent Health (Centered Teacher Target)")
        ax.set_xlabel("Optimizer Step")
        ax.set_ylabel("Cosine Similarity")
        ax.legend(loc="upper right", fontsize=8.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_representation_probes(probes: dict[str, dict], out_path: Path) -> None:
    """Plot Linear CKA vs. Qwen3-4B and frozen question-embedding linear probe R^2."""
    entries = [
        ("Zero-Shot\nInit", "probes_qwen06b_init", COLORS["init"]),
        ("Standard\nKD", "probes_iter4_qwen06b_kd", COLORS["kd"]),
        ("Self-Target\nJEPA", "probes_iter4_qwen06b_jepa", COLORS["jepa"]),
        ("PLD Mean\n(best)", "probes_iter6_qwen06b_pld_mean_best", COLORS["pld_mean"]),
        ("PLD EOS\n(best)", "probes_iter5_qwen06b_teacher_jepa_best", COLORS["pld"]),
        ("PLD EOS\n(last)", "probes_iter5_qwen06b_teacher_jepa_last", COLORS["pld_last"]),
    ]
    present = [(lbl, probes[k], c) for lbl, k, c in entries if k in probes]
    if len(present) < 2:
        return

    labels = [x[0] for x in present]
    ckas = [x[1]["linear_cka_vs_teacher"] for x in present]
    r2_ans = [x[1]["probe_r2_answer_magnitude"] for x in present]
    r2_len = [x[1]["probe_r2_solution_length"] for x in present]
    colors = [x[2] for x in present]

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel 1: Linear CKA vs Teacher
    ax = axes[0]
    bars = ax.bar(x, ckas, width=0.55, color=colors)
    for bar, v in zip(bars, ckas):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Teacher Representation Alignment (Linear CKA)")
    ax.set_ylabel("Linear CKA vs. Qwen3-4B (400 samples)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 0.78)

    # Panel 2: Frozen Question-Embedding Probe R^2
    ax = axes[1]
    w = 0.34
    b1 = ax.bar(x - w / 2, r2_ans, w, label="Answer Magnitude R²", color="#1B998B")
    b2 = ax.bar(x + w / 2, r2_len, w, label="Solution Length R²", color="#5C6B73")
    ax.axhline(0.0, color="#222222", linewidth=1.0)
    for bar, v in list(zip(b1, r2_ans)) + list(zip(b2, r2_len)):
        va_align = "bottom" if v >= 0 else "top"
        y_off = 0.008 if v >= 0 else -0.010
        ax.text(bar.get_x() + bar.get_width() / 2, v + y_off, f"{v:+.2f}", ha="center", va=va_align, fontsize=8.3)
    ax.set_title("Frozen Question-Embedding Linear Probes")
    ax.set_ylabel("Held-Out R² (> 0 beats mean baseline)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-0.32, 0.14)
    ax.legend(loc="lower right", fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def write_summary_markdown(evals: dict[str, dict], probes: dict[str, dict], out_path: Path) -> None:
    lines = ["# Experiment Summary", ""]

    # 1. Full-dataset comparison table
    datasets = [("gsm8k", "GSM8K (ID)"), ("svamp", "SVAMP (OOD)"), ("asdiv", "ASDiv (OOD)")]
    if all(f"full_iter4_qwen06b_kd_best_{ds}" in evals and f"full_iter5_qwen06b_teacher_jepa_best_{ds}" in evals for ds, _ in datasets):
        lines += [
            "## Full-Dataset Comparison (`Qwen3-0.6B`, `best` Checkpoints)",
            "",
            "| Benchmark | Examples | Standard KD | Predictive Latent Distillation (PLD) | Delta | Format Rate (KD / PLD) | Speed (tok/s) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        kd_tot_c, pld_tot_c, tot_n = 0, 0, 0
        kd_accs, pld_accs = [], []
        for ds, title in datasets:
            kr = evals[f"full_iter4_qwen06b_kd_best_{ds}"]
            pr = evals[f"full_iter5_qwen06b_teacher_jepa_best_{ds}"]
            n = int(kr["num_examples"])
            kc, pc = round(kr["accuracy"] * n), round(pr["accuracy"] * n)
            kd_tot_c += kc
            pld_tot_c += pc
            tot_n += n
            kd_accs.append(kr["accuracy"] * 100.0)
            pld_accs.append(pr["accuracy"] * 100.0)
            delta = (pr["accuracy"] - kr["accuracy"]) * 100.0
            lines.append(
                f"| **{title}** | {n:,} | {kr['accuracy']*100:.2f}% ({kc}) | "
                f"**{pr['accuracy']*100:.2f}%** ({pc}) | **+{delta:.2f} pts** (+{pc - kc}) | "
                f"{kr['format_rate']*100:.1f}% / {pr['format_rate']*100:.1f}% | {pr['tokens_per_sec']:.0f} |"
            )
        kd_micro = kd_tot_c / tot_n * 100.0
        pld_micro = pld_tot_c / tot_n * 100.0
        kd_macro = float(np.mean(kd_accs))
        pld_macro = float(np.mean(pld_accs))
        lines.append(
            f"| **Overall (Micro / Macro)** | **{tot_n:,}** | **{kd_micro:.2f}% / {kd_macro:.2f}%** | "
            f"**{pld_micro:.2f}% / {pld_macro:.2f}%** | **+{pld_micro - kd_micro:.2f} / +{pld_macro - kd_macro:.2f} pts** (+{pld_tot_c - kd_tot_c}) | — | — |"
        )
        lines.append("")

    # 2. Qwen3-0.6B & Teacher evaluation runs
    relevant_prefixes = (
        "full_iter4_qwen06b_",
        "full_iter5_qwen06b_",
        "full_iter6_qwen06b_",
        "iter4_qwen06b_",
        "iter5_qwen06b_",
        "iter6_qwen06b_",
        "qwen06b_init_",
        "teacher_",
    )
    lines += [
        "## Qwen3-0.6B & Teacher Evaluations",
        "",
        "| Run / File | Dataset | N | Rerank N | Accuracy (%) | Format Rate (%) | Tok/s |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in sorted(evals):
        if not key.startswith(relevant_prefixes):
            continue
        s = evals[key]
        lines.append(
            f"| `{s['file']}` | {s['dataset']} | {s.get('num_examples', '')} | {s.get('rerank_n', 1)} | "
            f"{s['accuracy']*100:.2f}% | {s['format_rate']*100:.1f}% | {s['tokens_per_sec']} |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path}")


def main() -> None:
    configure_style()
    eval_dir = Path("results/evals")
    plots_dir = Path("results/plots")
    checkpoints_dir = Path("checkpoints")

    evals = load_eval_map(eval_dir)
    probes = load_probes(eval_dir)

    if evals:
        write_summary_markdown(evals, probes, Path("results/summary_table.md"))
        plot_full_dataset_comparison(evals, plots_dir / "full_dataset_comparison.png")
        plot_qwen06b_ablation_overview(evals, plots_dir / "qwen06b_ablation_overview.png")
    if probes:
        plot_representation_probes(probes, plots_dir / "representation_probes.png")
    plot_qwen06b_val_dynamics(checkpoints_dir, plots_dir / "qwen06b_val_dynamics.png")


if __name__ == "__main__":
    main()
