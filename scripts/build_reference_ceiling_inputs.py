#!/usr/bin/env python3
"""
Build generated_responses.csv-shaped inputs for llm_judge_eval.py where the "prediction"
is the dataset's own reference answer, not a model output -- measures the response-quality
judge's ceiling score against each dataset snapshot's own ground truth. See FUTURE_TASKS.md
task A30. Distinct from task B6's QA-pair judge (llm_judge_eval_qapair.py) -- this reuses the
A2 prediction-vs-reference rubric with prediction=reference.

Usage:
    python build_reference_ceiling_inputs.py
"""
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

SNAPSHOTS = {
    "6758248": REPO_ROOT / "data" / "FT_ready_v2_6758248" / "qa_benchmark.jsonl",
    "6766915": REPO_ROOT / "data" / "FT_ready_v2_6766915" / "qa_benchmark.jsonl",
    "6787267": REPO_ROOT / "data" / "FT_ready_v2_6787267" / "qa_benchmark.jsonl",
    "v4": REPO_ROOT / "data" / "FT_ready_v2_v4" / "qa_benchmark.jsonl",
}

OUT_ROOT = REPO_ROOT / "data" / "reference_ceiling_inputs"


def main():
    for label, src_path in SNAPSHOTS.items():
        rows = []
        with open(src_path) as f:
            for line in f:
                rec = json.loads(line)
                rows.append({
                    "id": rec["id"],
                    "title": rec["title"],
                    "year": rec["year"],
                    "doi": rec["doi"],
                    "question": rec["question"],
                    "reference": rec["answer"],
                    "prediction": rec["answer"],
                })
        out_dir = OUT_ROOT / label
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "generated_responses.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"{label}: {len(rows)} items -> {out_path}")


if __name__ == "__main__":
    main()
