#!/usr/bin/env python3
"""Merge all per-run benchmark outputs (local + HPC) into one comparison table.

Scans two output layouts:
  - Output/local_benchmark_results/*/benchmark_meta.json   (benchmark_qa_local.py)
  - Output/benchmark_results/**/{ft,base}/benchmark_summary.csv  (benchmark_qa_hpc.py)

Writes Output/results_comparison.csv and a grouped bar chart
Output/results_comparison_chart.png (fine-tuned vs base per model, ROUGE-L).
"""
import json
import re
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.rcParams.update({"font.size": 10})

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_RESULTS_DIR = REPO_ROOT / "Output" / "local_benchmark_results"
HPC_RESULTS_DIR = REPO_ROOT / "hpc_results" / "benchmark_results_hpc"
OUT_CSV = REPO_ROOT / "Output" / "results_comparison.csv"
OUT_CHART = REPO_ROOT / "Output" / "results_comparison_chart.png"

METRIC_KEY_MAP = {
    "rouge1": ["ROUGE-1"],
    "rouge2": ["ROUGE-2"],
    "rougeL": ["ROUGE-L"],
    "bleu": ["BLEU"],
    "meteor": ["METEOR"],
    "bertscore_f1": ["BERTScore F1"],
    "perplexity": [
        "Perplexity (lower better, NOT cross-tokenizer comparable)",
        "Perplexity (lower better)", "Perplexity", "Perplexity (↓ better)",
    ],
}


def _get_metric(metrics: dict, keys: list[str]):
    for k in keys:
        if k in metrics:
            return metrics[k]
    return None


def _recompute_perplexity(run_dir: Path):
    """Recompute corpus-level perplexity from the raw per-item
    perplexity_results.csv that benchmark_qa_local.py saves alongside every
    benchmark_summary.csv, correcting two bugs in that script's own
    aggregation (found 2026-08-03):
      1. `mean_ppl = sum(ppl_vals) / len(ppl_vals)` uses Python's built-in
         sum(), which propagates a single NaN item to the whole result --
         a run with even one degenerate item reports a blank Perplexity.
      2. Per-item perplexity is exp(loss); averaging already-exponentiated
         values arithmetically lets one outlier-loss item dominate the mean
         by orders of magnitude. exp(mean(log(x))) (the geometric mean) is
         the statistically correct way to report corpus-level perplexity
         and is not skewed by a handful of outliers.
    Returns None if no raw file exists or it has no valid values, so callers
    can fall back to whatever (if anything) the summary file already has --
    this only overrides when there's actually something to recompute from.
    """
    pfile = run_dir / "perplexity_results.csv"
    if not pfile.exists():
        return None
    try:
        raw = pd.to_numeric(pd.read_csv(pfile)["perplexity"], errors="coerce")
    except (KeyError, pd.errors.ParserError):
        return None
    valid = raw[raw.notna() & (raw > 0) & np.isfinite(raw)]
    if valid.empty:
        return None
    return round(float(np.exp(np.log(valid).mean())), 4)


DATASET_SNAPSHOT_RE = re.compile(r"(FT_ready_v2_\w+|FT_ready_\d+)")


def _derive_condition(model_label: str) -> str:
    """Task C10 introduced two new training regimes (continued pretraining, and
    CPT followed by a fresh SFT LoRA) alongside the SFT-alone approach every
    other run in this project uses. There's no explicit condition/variant field
    anywhere upstream (run naming is the only signal), so this is inferred from
    the model/run-name string via the "_cpt"/"_cptsft" substrings baked into
    C10's model_label convention (qwen25_7b_cpt, qwen25_7b_cptsft, ...) --
    existing rows never contain "cpt" and fall through to "SFT-alone" unchanged.
    """
    label = str(model_label).lower()
    if "cptsft" in label:
        return "CPT+SFT"
    if re.search(r"(?:^|_)cpt(?:_|$)", label):
        return "CPT-alone"
    return "SFT-alone"


def _derive_dataset_snapshot(meta: dict | None = None, run_dir: str | None = None) -> str:
    """Best-effort extraction of the FT_ready_v2_* dataset snapshot a run used.

    - Local rows: benchmark_meta.json's "benchmark_file" (and, as a fallback,
      "resolved_model"/"model_path", which for HPC-trained checkpoints embed
      the training dataset as "ft__<dataset>__...") reference a
      data/<dataset>/... path.
    - HPC rows: the actual layout is
      <dataset>/<run_name>/{ft,base}/<timestamped_dir>/benchmark_summary.csv,
      so the dataset snapshot is the first path component of run_dir.

    Returns "unknown" if no snapshot id can be found rather than guessing.
    """
    if meta is not None:
        for key in ("benchmark_file", "data_dir", "dataset_file", "dataset_dir", "resolved_model", "model_path"):
            val = meta.get(key)
            if val:
                m = DATASET_SNAPSHOT_RE.search(str(val))
                if m:
                    return m.group(1)
    if run_dir:
        first_component = Path(run_dir).parts[0]
        m = DATASET_SNAPSHOT_RE.search(first_component)
        if m:
            return m.group(1)
    return "unknown"


def collect_local_runs() -> list[dict]:
    """benchmark_qa_local.py output: one benchmark_meta.json per run dir."""
    rows = []
    if not LOCAL_RESULTS_DIR.is_dir():
        return rows
    for meta_path in sorted(LOCAL_RESULTS_DIR.glob("*/benchmark_meta.json")):
        meta = json.loads(meta_path.read_text())
        metrics = meta.get("metrics", {})
        model_label = meta.get("model_label") or meta.get("resolved_model") or meta_path.parent.name
        is_ft = bool(meta.get("model_path")) or bool(re.search(r"checkpoint-\d+|^ft__", model_label))
        row = {
            "model": model_label,
            "fine_tuned": is_ft,
            "source": "local",
            "run_dir": meta_path.parent.name,
            "dataset_snapshot": _derive_dataset_snapshot(meta=meta),
            "condition": _derive_condition(model_label),
        }
        for out_key, src_keys in METRIC_KEY_MAP.items():
            row[out_key] = _get_metric(metrics, src_keys)
        recomputed = _recompute_perplexity(meta_path.parent)
        if recomputed is not None:
            row["perplexity"] = recomputed
        rows.append(row)
    return rows


def collect_hpc_runs() -> list[dict]:
    """benchmark_qa_hpc.py output: <dataset>/<run_name>/{ft,base}/<timestamped_dir>/benchmark_summary.csv.

    benchmark_qa_local.py always nests its own "<dataset>__<model>__<timestamp>"
    subdir under whatever OUTPUT_DIR it's given, so there's one extra path level
    versus the naive <run_name>/{ft,base}/benchmark_summary.csv layout. Multiple
    timestamped attempts can exist per (run_name, variant) — keep only the latest.
    """
    rows = []
    if not HPC_RESULTS_DIR.is_dir():
        return rows
    latest = {}  # (dataset, run_name, variant) -> summary_path
    # Sort by mtime, not path string: the timestamped-dir name embeds the
    # checkpoint number *before* the timestamp (qa_benchmark__checkpoint-{N}__
    # {timestamp}), so a plain lexicographic sort() compares checkpoint numbers
    # as strings first -- "checkpoint-13086" sorts *before* "checkpoint-200"
    # ('1' < '2'), which silently picked the wrong ("first" by string, not by
    # wall-clock) attempt whenever two different checkpoint numbers of the same
    # run were both benchmarked (found via task C17, 2026-08-27: this kept
    # Qwen3-8B's stale checkpoint-200 result over its true final checkpoint-13086
    # run even though the latter was benchmarked 8 days later).
    for summary_path in sorted(HPC_RESULTS_DIR.glob("**/benchmark_summary.csv"),
                                key=lambda p: p.stat().st_mtime):
        rel_parts = summary_path.relative_to(HPC_RESULTS_DIR).parts
        if len(rel_parts) < 5:
            continue  # not the dataset/run_name/{ft,base}/timestamped_dir/file layout
        dataset, run_name, variant = rel_parts[0], rel_parts[1], rel_parts[2]
        if variant not in ("ft", "base"):
            continue
        key = (dataset, run_name, variant)
        # sorted() above (by mtime) means later-benchmarked attempts overwrite
        # earlier ones here, regardless of what their directory names look like.
        latest[key] = summary_path

    for (dataset, run_name, variant), summary_path in latest.items():
        df = pd.read_csv(summary_path)
        metrics = dict(zip(df["Metric"], df["Score"]))
        run_dir = str(summary_path.parent.relative_to(HPC_RESULTS_DIR))
        # Prefer benchmark_meta.json's own recorded "benchmark_file" (ground truth
        # for which snapshot was actually evaluated against) over the run_dir path
        # heuristic, same preference order collect_local_runs() already uses.
        # These normally agree, but task C10 introduced a real divergence: its two
        # CPT-alone rows are filed under a "CPT_ready_v2_6787267/..." output path
        # (reflecting the *training* dataset name) while still being benchmarked
        # against the standard "FT_ready_v2_6787267" file like every other run --
        # the run_dir-only heuristic would misreport those two rows as "unknown".
        meta_path = summary_path.parent / "benchmark_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
        row = {
            "model": run_name,
            "fine_tuned": variant == "ft",
            "source": "hpc",
            "run_dir": run_dir,
            "dataset_snapshot": _derive_dataset_snapshot(meta=meta, run_dir=run_dir),
            "condition": _derive_condition(run_name),
        }
        for out_key, src_keys in METRIC_KEY_MAP.items():
            row[out_key] = _get_metric(metrics, src_keys)
        recomputed = _recompute_perplexity(summary_path.parent)
        if recomputed is not None:
            row["perplexity"] = recomputed
        rows.append(row)
    return rows


def main():
    rows = collect_local_runs() + collect_hpc_runs()
    if not rows:
        print("No benchmark results found under Output/local_benchmark_results or Output/benchmark_results.")
        return

    df = pd.DataFrame(rows)
    cols = ["model", "fine_tuned", "source", "run_dir", "dataset_snapshot", "condition"] + list(METRIC_KEY_MAP.keys())
    df = df[cols].sort_values(["model", "fine_tuned"])
    df.to_csv(OUT_CSV, index=False)
    print(f"Wrote {len(df)} rows -> {OUT_CSV}")

    plot_df = df.dropna(subset=["rougeL"])
    if plot_df.empty:
        print("No rows with ROUGE-L to plot.")
        return

    models = sorted(plot_df["model"].unique())
    base_vals = [plot_df.query("model == @m and not fine_tuned")["rougeL"].mean() for m in models]
    ft_vals = [plot_df.query("model == @m and fine_tuned")["rougeL"].mean() for m in models]

    x = range(len(models))
    width = 0.35
    fig, ax = plt.subplots(figsize=(max(6, len(models) * 1.4), 5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.bar([i - width / 2 for i in x], base_vals, width, label="Base", color="#2a78d6")
    ax.bar([i + width / 2 for i in x], ft_vals, width, label="Fine-tuned", color="#1baf7a")
    ax.set_xticks(list(x))
    ax.set_xticklabels(models, rotation=30, ha="right", color="#0b0b0b")
    ax.set_ylabel("ROUGE-L", color="#0b0b0b")
    ax.set_title("Base vs Fine-tuned — ROUGE-L by model", color="#0b0b0b")
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#c3c2b7")
    ax.tick_params(colors="#898781")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT_CHART, dpi=150)
    print(f"Wrote chart -> {OUT_CHART}")


if __name__ == "__main__":
    main()
