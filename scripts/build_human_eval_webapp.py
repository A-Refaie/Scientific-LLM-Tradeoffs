#!/usr/bin/env python3
"""
Task A13, delivery option B: package the 6+6 generated rater CSVs into a single
self-contained HTML page (for publishing as an Artifact) that walks each rater
through their own Task 1 + Task 2 items in-browser and lets them download their
filled-in responses as CSV (falling back to JSON if CSV downloads aren't
available in the viewer) - matching the column schema
import_human_eval_responses.py expects.

Send each rater their own link with a #r=<n> fragment (e.g. .../webapp#r=3) so
the page opens straight to their item set; the in-page picker is a fallback for
anyone who opens the bare link.

Usage:
    python build_human_eval_webapp.py [--n_raters 6]
        [--domain1_dir Output/llm_judge_results/human_eval]
        [--domain2_dir Output/qa_pair_judge_results/human_eval]
        [--template scripts/_human_eval_webapp_template.html]
        [--out Output/human_eval/webapp.html]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_raters", type=int, default=8)
    ap.add_argument("--domain1_dir", type=str,
                     default=str(REPO_ROOT / "Output" / "llm_judge_results" / "human_eval"))
    ap.add_argument("--domain2_dir", type=str,
                     default=str(REPO_ROOT / "Output" / "qa_pair_judge_results" / "human_eval"))
    ap.add_argument("--template", type=str,
                     default=str(REPO_ROOT / "scripts" / "_human_eval_webapp_template.html"))
    ap.add_argument("--out", type=str,
                     default=str(REPO_ROOT / "Output" / "human_eval" / "webapp.html"))
    args = ap.parse_args()

    d1, d2 = Path(args.domain1_dir), Path(args.domain2_dir)

    domain1 = {}
    for r in range(1, args.n_raters + 1):
        df = pd.read_csv(d1 / f"rater_{r}_sheet.csv")
        domain1[str(r)] = df[["sample_id", "question", "reference", "answer_a", "answer_b"]].to_dict("records")

    domain2 = {}
    for r in range(1, args.n_raters + 1):
        df = pd.read_csv(d2 / f"rater_{r}_chunk_sheet.csv")
        chunk_id = df["chunk_id"].iloc[0]
        chunk_text = df["chunk_text"].iloc[0]
        domain2[str(r)] = {
            "chunk_id": chunk_id,
            "chunk_text": chunk_text,
            "items": df[["sample_id", "question", "answer"]].to_dict("records"),
        }

    data = {"n_raters": args.n_raters, "domain1": domain1, "domain2": domain2}
    data_json = json.dumps(data, ensure_ascii=False)
    # Safe to embed inside a <script type="application/json"> block: only "</" needs
    # escaping so the literal string can't prematurely close the tag.
    data_json = data_json.replace("</", "<\\/")

    template = Path(args.template).read_text()
    if "__DATA_JSON__" not in template:
        raise SystemExit("Template is missing the __DATA_JSON__ placeholder.")
    html = template.replace("__DATA_JSON__", data_json)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)

    size_kb = len(html.encode("utf-8")) / 1024
    print(f"Wrote {out_path} ({size_kb:.0f} KB)")
    print(f"Per-rater links: append #r=<1..{args.n_raters}> to the published artifact URL.")


if __name__ == "__main__":
    main()
