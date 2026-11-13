#!/usr/bin/env python3
"""
Aggregate scripts/qa_pair_judge_hpc.py output into a per-snapshot / per-judge summary.

Reads every judged chunk-batch JSONL under --results_dir (one file per
snapshot/article/chunk/judge/replicate), pools all per-QA-pair judgments, and reports
decision-tier distribution, mean total_score, and category-score means per
(snapshot, judge_model) and per snapshot (ensemble mean across judges).

Usage:
    python aggregate_qa_pair_judge_results.py --results_dir /work/qa_pair_judge_results \
        --out qa_pair_judge_summary.csv
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

DECISIONS = ["CORE_TRAIN", "TRAIN_OK", "LOW_PRIORITY", "REVIEW_OR_DROP", "DROP"]
SCORE_FIELDS = [
    "score_fine_tuning_behavior_value", "score_question_specificity_and_prompt_quality",
    "score_hallucination_resistance", "score_answer_specificity",
    "score_technical_correctness_and_precision", "score_evidence_aware_answer_behavior",
    "score_electrochemistry_relevance", "score_assistant_usefulness", "score_answer_style_quality",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", type=str, required=True)
    ap.add_argument("--out", type=str, default="qa_pair_judge_summary.csv")
    ap.add_argument("--out_raw", type=str, default="qa_pair_judge_items.csv")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    files = sorted(results_dir.glob("*/**/*__*__r*.jsonl"))
    print(f"Found {len(files)} judged chunk-batch files")

    items = []
    n_files_read = 0
    n_files_bad = 0
    for f in files:
        try:
            lines = f.read_text().splitlines()
        except Exception:
            n_files_bad += 1
            continue
        if not lines:
            continue
        try:
            header = json.loads(lines[0])
        except json.JSONDecodeError:
            n_files_bad += 1
            continue
        snapshot = header.get("snapshot")
        judge = header.get("judge_model")
        replicate = header.get("replicate")
        chunk_stem = header.get("chunk_stem")
        n_files_read += 1
        for line in lines[1:]:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            item["_snapshot"] = snapshot
            item["_judge_model"] = judge
            item["_replicate"] = replicate
            item["_chunk_stem"] = chunk_stem
            items.append(item)

    print(f"Read {n_files_read} files ({n_files_bad} unreadable/corrupt), {len(items)} judged QA-pair items")

    df = pd.DataFrame(items)
    df.to_csv(args.out_raw, index=False)
    print(f"Wrote raw per-item table -> {args.out_raw}")

    summary_rows = []
    for (snapshot, judge), g in df.groupby(["_snapshot", "_judge_model"]):
        valid = g.dropna(subset=["total_score"])
        row = {
            "snapshot": snapshot, "judge_model": judge,
            "n_items_judged": len(g), "n_items_valid": len(valid),
            "n_missing_score": len(g) - len(valid),
            "mean_total_score": round(valid["total_score"].mean(), 2) if len(valid) else None,
        }
        for d in DECISIONS:
            row[f"pct_{d}"] = round((valid["decision"] == d).mean() * 100, 1) if len(valid) else None
        for sf in SCORE_FIELDS:
            if sf in valid.columns:
                row[f"mean_{sf}"] = round(valid[sf].mean(), 2) if len(valid) else None
        n_flagged_review = int((valid["human_review_needed"] == True).sum()) if "human_review_needed" in valid.columns else None  # noqa: E712
        row["n_human_review_needed"] = n_flagged_review
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values(["snapshot", "judge_model"])
    summary_df.to_csv(args.out, index=False)
    print(f"Wrote per-(snapshot,judge) summary -> {args.out}")
    print(summary_df.to_string(index=False))

    print("\n=== Per-snapshot ensemble mean (across judges) ===")
    ens = df.dropna(subset=["total_score"]).groupby("_snapshot")["total_score"].agg(["mean", "count"])
    print(ens.to_string())


if __name__ == "__main__":
    main()
