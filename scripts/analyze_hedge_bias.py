#!/usr/bin/env python3
"""
Task A14: does confidence/specificity asymmetry explain part of A2's residual
fine-tuned-scores-lower judge gap?

For each base/fine-tuned generated_responses.csv pair in the judge manifest, flags
predictions containing hedge language (heuristic phrase list) and joins against the
already-computed llm_judge_results[_concise].csv scores by item id. Reports:
  1. Mean hedge rate, base vs. fine-tuned (does fine-tuning reduce hedging?).
  2. Within each group, mean judge score for hedged vs. non-hedged items (does
     hedging correlate with a higher score, independent of fine-tuning status?).

No new judge calls — pure analysis over existing data.

Usage:
    python analyze_hedge_bias.py [--manifest Output/llm_judge_results/judge_manifest.csv]
                                  [--prompt_variant default|concise]
"""
import argparse
import re
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

HEDGE_PATTERNS = [
    r"\bmay\b", r"\bmight\b", r"\bcould\b", r"\bcan\b", r"\bpossibly\b",
    r"\bpotentially\b", r"\blikely\b", r"\bprobably\b", r"\bgenerally\b",
    r"\btypically\b", r"\busually\b", r"\boften\b", r"\bsometimes\b",
    r"\bin some cases\b", r"\bit is possible that\b", r"\bappears to\b",
    r"\bseems to\b", r"\bsuggests that\b", r"\bit is thought that\b",
    r"\bmay be due to\b", r"\bcould be related to\b", r"\bit is likely\b",
]
HEDGE_RE = re.compile("|".join(HEDGE_PATTERNS), re.IGNORECASE)

OUTLIER_LABELS = {"llama31_8b_balanced", "llama31_8b_safe", "qwen25_7b_balanced",
                   "qwen25_7b_safe", "qwen25_32b"}


def has_hedge(text: str) -> bool:
    return bool(HEDGE_RE.search(str(text)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=str,
                     default=str(REPO_ROOT / "Output" / "llm_judge_results" / "judge_manifest.csv"))
    ap.add_argument("--prompt_variant", type=str, default="default", choices=["default", "concise"])
    ap.add_argument("--core_only", action="store_true", default=True,
                     help="Restrict to the 12 core (non-outlier) configs (default: on)")
    args = ap.parse_args()

    suffix = "" if args.prompt_variant == "default" else f"_{args.prompt_variant}"
    manifest = pd.read_csv(args.manifest)
    if args.core_only:
        manifest = manifest[~manifest["run_label"].isin(OUTLIER_LABELS)]

    rows = []
    for _, r in manifest.iterrows():
        pred_path = Path(r["resolved_path"])
        results_path = pred_path.parent / f"llm_judge_results{suffix}.csv"
        if not pred_path.exists() or not results_path.exists():
            continue
        preds = pd.read_csv(pred_path)[["id", "prediction"]]
        scores = pd.read_csv(results_path)
        merged = preds.merge(scores, on="id", how="inner")
        merged["hedged"] = merged["prediction"].apply(has_hedge)
        merged["run_label"] = r["run_label"]
        merged["fine_tuned"] = r["fine_tuned"]
        rows.append(merged[["run_label", "fine_tuned", "hedged", "overall_ensemble",
                             "accuracy_ensemble", "completeness_ensemble"]])

    all_df = pd.concat(rows, ignore_index=True)

    print(f"=== Hedge-rate by fine-tuning status (variant={args.prompt_variant}, "
          f"{'core-12 only' if args.core_only else 'all configs'}) ===")
    hedge_rate = all_df.groupby("fine_tuned")["hedged"].mean()
    print(hedge_rate.to_string())
    print()

    print("=== Mean judge scores, hedged vs. non-hedged, within each group ===")
    for dim in ["accuracy_ensemble", "completeness_ensemble", "overall_ensemble"]:
        print(f"--- {dim} ---")
        tbl = all_df.groupby(["fine_tuned", "hedged"])[dim].agg(["mean", "count"])
        print(tbl.to_string())
        print()

    print("=== Per-model hedge rate (fine-tuned vs base) ===")
    per_model = all_df.groupby(["run_label", "fine_tuned"])["hedged"].mean().unstack()
    print(per_model.to_string())


if __name__ == "__main__":
    main()
