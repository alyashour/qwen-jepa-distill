"""Run hyperparameter tuning (Stage A) and sample-efficiency sweeps (Stage B)."""

from __future__ import annotations

import argparse
import copy
import gc
from pathlib import Path

import torch
import yaml

from jepa_distill.eval_math import evaluate_math
from jepa_distill.train import train


def run_sample_efficiency_sweep(
    base_kd_cfg_path: Path,
    jepa_kd_cfg_path: Path,
    fractions: list[float],
    eval_max_samples: int | None,
) -> None:
    """Train and evaluate both KD and LLM-JEPA across data fractions (e.g. 0.1, 0.25, 0.5, 1.0)."""
    base_cfg = yaml.safe_load(base_kd_cfg_path.read_text())
    jepa_cfg = yaml.safe_load(jepa_kd_cfg_path.read_text())

    for frac in fractions:
        pct = int(round(frac * 100))
        for label, template in [("kd", base_cfg), ("jepa", jepa_cfg)]:
            cfg = copy.deepcopy(template)
            cfg["run_name"] = f"{label}_{pct}pct"
            cfg["data_fraction"] = frac
            cfg["output_dir"] = f"checkpoints/sweep_{label}_{pct}pct"

            out_dir = Path(cfg["output_dir"])
            best_ckpt = out_dir / "best"
            if (out_dir / "summary.json").exists() and best_ckpt.exists():
                print(f"\n=== Skipping already-trained {cfg['run_name']} ===")
            else:
                print(f"\n=== Training {cfg['run_name']} (data={pct}%) ===")
                train(cfg)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            for ds in ["gsm8k", "svamp", "asdiv"]:
                out_json = Path("results/evals") / f"{cfg['run_name']}_{ds}.json"
                if out_json.exists():
                    print(f"Skipping existing eval {out_json}")
                    continue
                evaluate_math(
                    model_path=str(best_ckpt),
                    dataset=ds,
                    max_samples=eval_max_samples,
                    output_path=out_json,
                )
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run KD vs. LLM-JEPA sample-efficiency sweep.")
    p.add_argument("--base-kd-config", type=Path, default=Path("configs/base_kd.yaml"))
    p.add_argument("--jepa-kd-config", type=Path, default=Path("configs/jepa_kd.yaml"))
    p.add_argument(
        "--fractions",
        type=float,
        nargs="+",
        default=[0.1, 0.25, 0.5, 1.0],
        help="Training data fractions for sample-efficiency curve.",
    )
    p.add_argument("--eval-max-samples", type=int, default=250)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_sample_efficiency_sweep(
        base_kd_cfg_path=args.base_kd_config,
        jepa_kd_cfg_path=args.jepa_kd_config,
        fractions=args.fractions,
        eval_max_samples=args.eval_max_samples,
    )
