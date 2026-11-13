#!/usr/bin/env python3
"""Plot train vs eval loss curves for every fine-tuning run under hpc_results/models/.

Per-step train loss and per-eval-step eval loss live in each run's *latest*
checkpoint's checkpoint-N/trainer_state.json log_history (not in
train_summary.json, which only stores the final scalar train_loss/eval_metrics).

Usage:
    python scripts/plot_training_curves.py
    python scripts/plot_training_curves.py --models_dir hpc_results/models --out_dir Output/training_curves
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DEFAULT_MODELS_DIR = Path("hpc_results/models")
DEFAULT_OUT_DIR = Path("Output/training_curves")


def latest_checkpoint_dir(run_dir: Path) -> Path | None:
    ckpts = []
    for p in run_dir.glob("checkpoint-*"):
        m = re.fullmatch(r"checkpoint-(\d+)", p.name)
        if p.is_dir() and m:
            ckpts.append((int(m.group(1)), p))
    if not ckpts:
        return None
    return max(ckpts, key=lambda x: x[0])[1]


def load_log_history(run_dir: Path):
    ckpt_dir = latest_checkpoint_dir(run_dir)
    if ckpt_dir is None:
        return None
    state_file = ckpt_dir / "trainer_state.json"
    if not state_file.exists():
        return None
    with open(state_file, "r", encoding="utf-8") as f:
        state = json.load(f)
    return state.get("log_history", [])


def load_run_meta(run_dir: Path):
    summary_file = run_dir / "train_summary.json"
    if not summary_file.exists():
        return {}
    with open(summary_file, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_run(run_name: str, log_history: list, meta: dict, out_dir: Path):
    train_pts = [(e["step"], e["loss"]) for e in log_history if "loss" in e and "step" in e]
    eval_pts = [(e["step"], e["eval_loss"]) for e in log_history if "eval_loss" in e and "step" in e]

    if not train_pts and not eval_pts:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    if train_pts:
        steps, losses = zip(*sorted(train_pts))
        ax.plot(steps, losses, label="train loss", color="tab:blue", linewidth=1.2)
    if eval_pts:
        steps, losses = zip(*sorted(eval_pts))
        ax.plot(steps, losses, label="eval loss", color="tab:orange", marker="o", markersize=4)

    model_label = meta.get("model_label", "")
    dataset_name = meta.get("dataset_name", "")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title(f"{model_label or run_name}\n({dataset_name})" if dataset_name else run_name, fontsize=10)
    ax.legend()
    ax.grid(alpha=0.3)
    plt.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_name}.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    final_train = train_pts[-1][1] if train_pts else None
    min_eval = min((l for _, l in eval_pts), default=None)
    final_eval = eval_pts[-1][1] if eval_pts else None
    # eval loss rising off its minimum by the end of training is the standard
    # overfitting signature (train loss keeps dropping while eval loss does not).
    overfit_flag = (
        min_eval is not None and final_eval is not None
        and final_eval > min_eval * 1.02
    )

    return {
        "run_name": run_name,
        "model_label": model_label,
        "dataset_name": dataset_name,
        "n_train_points": len(train_pts),
        "n_eval_points": len(eval_pts),
        "final_train_loss": final_train,
        "min_eval_loss": min_eval,
        "final_eval_loss": final_eval,
        "eval_loss_rising_at_end": overfit_flag,
        "plot_path": str(out_path),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    run_dirs = sorted(p for p in args.models_dir.iterdir() if p.is_dir())

    rows = []
    skipped = []
    for run_dir in run_dirs:
        log_history = load_log_history(run_dir)
        if not log_history:
            skipped.append(run_dir.name)
            continue
        meta = load_run_meta(run_dir)
        result = plot_run(run_dir.name, log_history, meta, args.out_dir)
        if result is None:
            skipped.append(run_dir.name)
        else:
            rows.append(result)

    df = pd.DataFrame(rows).sort_values("run_name") if rows else pd.DataFrame(rows)
    summary_path = args.out_dir / "training_curves_summary.csv"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(summary_path, index=False)

    print(f"Plotted {len(rows)} runs, skipped {len(skipped)} (no trainer_state.json / no checkpoints).")
    if skipped:
        print("Skipped runs:")
        for s in skipped:
            print(f"  - {s}")
    print(f"Summary CSV: {summary_path}")
    if rows:
        n_overfit = sum(1 for r in rows if r["eval_loss_rising_at_end"])
        print(f"Runs with eval loss rising off its minimum by the end of training: {n_overfit}/{len(rows)}")


if __name__ == "__main__":
    main()
