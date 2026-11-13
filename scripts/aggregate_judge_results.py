#!/usr/bin/env python3
"""
Merge every per-file llm_judge_summary.json (written by llm_judge_eval.py) into one
project-wide Output/llm_judge_results/llm_judge_comparison.csv, mirroring the shape
of Output/results_comparison.csv so it's easy to join the two for manuscript Figure 3.

Usage:
    python aggregate_judge_results.py [--manifest Output/llm_judge_results/judge_manifest.csv]
                                       [--out Output/llm_judge_results/llm_judge_comparison.csv]
                                       [--prompt_variant default|concise]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=str,
                     default=str(REPO_ROOT / "Output" / "llm_judge_results" / "judge_manifest.csv"))
    ap.add_argument("--out", type=str, default=None,
                     help="Default: Output/llm_judge_results/llm_judge_comparison[_<variant>].csv")
    ap.add_argument("--prompt_variant", type=str, default="default")
    args = ap.parse_args()

    suffix = "" if args.prompt_variant == "default" else f"_{args.prompt_variant}"
    out_path = Path(args.out) if args.out else (
        REPO_ROOT / "Output" / "llm_judge_results" / f"llm_judge_comparison{suffix}.csv"
    )

    manifest = pd.read_csv(args.manifest)
    rows = []
    for _, r in manifest.iterrows():
        input_path = Path(r["resolved_path"])
        summary_path = input_path.parent / f"llm_judge_summary{suffix}.json"
        if not summary_path.exists():
            print(f"  [SKIP] no summary for {r['run_label']} (fine_tuned={r['fine_tuned']}): {summary_path}")
            continue
        with open(summary_path) as f:
            summary = json.load(f)

        row = {
            "run_label": r["run_label"],
            "fine_tuned": r["fine_tuned"],
            "n_items": summary.get("n_items"),
            "n_judges": summary.get("n_judges"),
            "n_replicates": summary.get("n_replicates"),
            "n_failed": summary.get("n_failed"),
            "n_total_calls": summary.get("n_total_calls"),
            "within_judge_std": summary.get("within_judge_std_mean"),
            "between_judge_std": summary.get("between_judge_std_mean"),
        }
        for dim, val in summary.get("ensemble_scores", {}).items():
            row[f"{dim}_ensemble"] = val
        rows.append(row)

    df = pd.DataFrame(rows).sort_values(["run_label", "fine_tuned"])

    # Carry forward any rows in the existing output that this manifest doesn't
    # cover. Several investigations deliberately append their results here
    # directly instead of joining build_judge_manifest.py's curated ROSTER_RUNS
    # -- D5's corrected data-scaling curve and C20's precision sweep are both
    # diagnostic sweeps, not manuscript-roster entries, and adding them to the
    # roster would conflate them with it (see those tasks' own FUTURE_TASKS.md
    # entries for the reasoning). Without this, a plain regenerate silently
    # deletes all 9 of those rows, since the write below is a full overwrite
    # keyed only off the manifest.
    #
    # This is the same recurring bug class task B5 hit on the *benchmark* side:
    # its checkpoint-200 rows kept vanishing from results_comparison.csv every
    # time a concurrent run reran aggregate_benchmark_results.py, and the
    # standing workaround was "remember to rerun the append script afterwards"
    # -- which failed in practice more than once. Fixed here at the root for
    # the judge side rather than relying on that same discipline. (2026-09-08)
    if out_path.exists():
        existing = pd.read_csv(out_path)
        manifest_keys = set(zip(df["run_label"], df["fine_tuned"]))
        preserved = existing[[
            (rl, ft) not in manifest_keys
            for rl, ft in zip(existing["run_label"], existing["fine_tuned"])
        ]]
        if not preserved.empty:
            print(f"\n  [PRESERVE] carrying forward {len(preserved)} non-manifest row(s) "
                  f"already in {out_path.name}: "
                  f"{', '.join(sorted(preserved['run_label'].unique()))}")
            df = pd.concat([df, preserved], ignore_index=True)
            df = df.sort_values(["run_label", "fine_tuned"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nWrote {len(df)} rows to {out_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
