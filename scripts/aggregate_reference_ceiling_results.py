#!/usr/bin/env python3
"""
Aggregate task A30's reference-ceiling judge summaries (llm_judge_summary[_variant].json,
written by llm_judge_eval.py against data/reference_ceiling_inputs{,_full}/<snapshot>/) into
one Output/llm_judge_results/reference_ceiling_comparison.csv -- one row per
snapshot x scope x prompt_variant. Sibling to aggregate_judge_results.py, kept separate
since this is a dataset-snapshot concept (no run_label/fine_tuned keys), not a model-roster one.

Usage:
    python aggregate_reference_ceiling_results.py
"""
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

SNAPSHOTS = ["6758248", "6766915", "6787267", "v4"]
SCOPES = {
    "sample_200": REPO_ROOT / "data" / "reference_ceiling_inputs",
    "full_corpus": REPO_ROOT / "data" / "reference_ceiling_inputs_full",
}
VARIANTS = ["default", "concise"]


def main():
    rows = []
    for scope, root in SCOPES.items():
        for snapshot in SNAPSHOTS:
            for variant in VARIANTS:
                suffix = "" if variant == "default" else f"_{variant}"
                summary_path = root / snapshot / f"llm_judge_summary{suffix}.json"
                if not summary_path.exists():
                    print(f"  [SKIP] missing {summary_path}")
                    continue
                with open(summary_path) as f:
                    summary = json.load(f)
                row = {
                    "snapshot": snapshot,
                    "scope": scope,
                    "prompt_variant": variant,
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

    df = pd.DataFrame(rows).sort_values(["snapshot", "scope", "prompt_variant"])
    out_path = REPO_ROOT / "Output" / "llm_judge_results" / "reference_ceiling_comparison.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nWrote {len(df)} rows to {out_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
