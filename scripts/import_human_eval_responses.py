#!/usr/bin/env python3
"""
Task A13: merge a rater's completed responses (from any delivery method - the
returned .xlsx from export_human_eval_xlsx.py, or the .csv/.json a rater
downloaded from the web app built by build_human_eval_webapp.py) back into the
canonical rater_<n>_sheet.csv / rater_<n>_chunk_sheet.csv files that
analyze_human_eval.py reads.

Matches rows by sample_id and overwrites only the rating columns (leaves
question/reference/answer/chunk_text etc. untouched) - safe to run even if a
rater accidentally edited other cells.

sample_id is NOT stable across a sample regeneration (confirmed repeatedly, tasks
A13g/A13h: pinning/scaling/backfilling can all renumber items even when the
underlying content doesn't change) - so a response file saved for re-import later
should carry `run_label`+`item_id` (domain 1) or `item_id` (domain 2, already
globally unique - the QA-pair's own id) alongside its own `sample_id`. When
present, this script remaps to whatever `sample_id` those same items currently
have (via the live master key) before matching, instead of trusting the file's
own possibly-stale `sample_id` column. See `Output/human_eval/responses/` for
the durable copies of every rater response received so far, saved in this
content-keyed form specifically so a future rebuild can always re-import them
correctly regardless of how much the sample has changed by then.

Usage:
    python import_human_eval_responses.py --rater 3 --domain 1 --file ~/Downloads/rater_3.xlsx
    python import_human_eval_responses.py --rater 3 --domain 2 --file ~/Downloads/rater_3_task2_responses.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

DOMAIN_COLS = {
    1: ["relevance_pref", "accuracy_pref", "completeness_pref", "preferred_answer",
        "confidence_1_5", "notes"],
    2: ["question_specificity_1_5", "answer_specificity_1_5", "technical_correctness_1_5",
        "electrochem_relevance_1_5", "overall_quality_1_5", "decision_tier",
        "confidence_1_5", "notes"],
}
DOMAIN_TARGET = {
    1: (REPO_ROOT / "Output" / "llm_judge_results" / "human_eval", "rater_{r}_sheet.csv"),
    2: (REPO_ROOT / "Output" / "qa_pair_judge_results" / "human_eval", "rater_{r}_chunk_sheet.csv"),
}
DOMAIN_XLSX_SHEET = {1: "Task 1 - Response Quality", 2: "Task 2 - QA Pair Quality"}


def find_header_row(ws):
    """The xlsx Task 2 sheet's header row shifts depending on how many rows the
    source chunk text needed (export_human_eval_xlsx.py splits it at ~30K chars/
    cell) - locate it by scanning for the 'sample_id' header rather than assuming
    a fixed row."""
    for row in range(1, ws.max_row + 1):
        if ws.cell(row, 1).value == "sample_id":
            return row
    raise ValueError("Could not find the 'sample_id' header row in this sheet.")


def load_responses(path, domain):
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(path, data_only=True)
        sheet_name = DOMAIN_XLSX_SHEET[domain]
        if sheet_name not in wb.sheetnames:
            raise SystemExit(f"Sheet '{sheet_name}' not found in {path} "
                              f"(found: {wb.sheetnames})")
        ws = wb[sheet_name]
        header_row = find_header_row(ws)
        headers = [ws.cell(header_row, c).value for c in range(1, ws.max_column + 1)]
        rows = []
        for r in range(header_row + 1, ws.max_row + 1):
            values = [ws.cell(r, c).value for c in range(1, len(headers) + 1)]
            if all(v is None for v in values):
                continue
            rows.append(dict(zip(headers, values)))
        df = pd.DataFrame(rows)

    elif suffix == ".json":
        with open(path) as f:
            data = json.load(f)
        df = pd.DataFrame(data)

    elif suffix == ".csv":
        df = pd.read_csv(path)

    else:
        raise SystemExit(f"Unsupported file type: {suffix} (expected .xlsx, .csv, or .json)")

    if "sample_id" not in df.columns:
        raise SystemExit(f"{path} has no 'sample_id' column - can't match rows.")
    return df


def remap_via_content_key(responses, domain):
    """If the response file carries content keys (run_label+item_id for domain 1,
    item_id for domain 2), remap sample_id to whatever it is in the CURRENT master
    key - handles the response file having been saved against an older sample
    generation. No-op (returns responses unchanged) if the needed columns aren't
    present, so a plain sample_id-only file still works as before."""
    if domain == 1:
        if not {"run_label", "item_id"}.issubset(responses.columns):
            return responses
        master_path = (REPO_ROOT / "Output" / "llm_judge_results" / "human_eval"
                        / "human_eval_answer_key_master.csv")
        master = pd.read_csv(master_path)
        key_cols = ["run_label", "item_id"]
    else:
        if "item_id" not in responses.columns:
            return responses
        master_path = (REPO_ROOT / "Output" / "qa_pair_judge_results" / "human_eval"
                        / "human_eval_qapair_answer_key_master.csv")
        master = pd.read_csv(master_path)
        key_cols = ["item_id"]

    current_sid = master.set_index(key_cols)["sample_id"]
    if not current_sid.index.is_unique:
        current_sid = current_sid[~current_sid.index.duplicated(keep="first")]

    remapped = responses.drop(columns=["sample_id"]).set_index(key_cols)
    new_sample_id = current_sid.reindex(remapped.index)
    n_missing = new_sample_id.isna().sum()
    if n_missing:
        print(f"  [WARN] {n_missing}/{len(remapped)} item(s) from {key_cols} no longer "
              f"exist in the current master key - those rows won't match anything "
              f"(the item likely dropped out of eligibility in a later rebuild).")
    remapped = remapped.reset_index()
    remapped["sample_id"] = new_sample_id.values
    return remapped[remapped["sample_id"].notna()]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rater", type=int, required=True)
    ap.add_argument("--domain", type=int, required=True, choices=[1, 2])
    ap.add_argument("--file", type=str, required=True, help="The rater's returned file")
    args = ap.parse_args()

    responses = load_responses(args.file, args.domain)
    responses = remap_via_content_key(responses, args.domain)
    cols = DOMAIN_COLS[args.domain]
    present_cols = [c for c in cols if c in responses.columns]
    if not present_cols:
        raise SystemExit(f"None of the expected rating columns {cols} found in {args.file} "
                          f"(has: {list(responses.columns)})")

    target_dir, pattern = DOMAIN_TARGET[args.domain]
    target_path = target_dir / pattern.format(r=args.rater)
    if not target_path.exists():
        raise SystemExit(f"Canonical sheet not found: {target_path}")

    canonical = pd.read_csv(target_path)
    for col in present_cols:
        # A still-blank rating column reads back as all-NaN -> float64, which then
        # rejects string values ("A", "CORE_TRAIN", ...) on assignment.
        canonical[col] = canonical[col].astype(object)
    responses_indexed = responses.set_index("sample_id")

    n_updated = 0
    for i, row in canonical.iterrows():
        sid = row["sample_id"]
        if sid not in responses_indexed.index:
            continue
        resp_row = responses_indexed.loc[sid]
        if isinstance(resp_row, pd.DataFrame):  # duplicate sample_id in the response file
            resp_row = resp_row.iloc[0]
        changed = False
        for col in present_cols:
            val = resp_row[col]
            if pd.notna(val) and str(val).strip() != "":
                canonical.at[i, col] = val
                changed = True
        if changed:
            n_updated += 1

    canonical.to_csv(target_path, index=False)
    print(f"Updated {n_updated}/{len(canonical)} rows in {target_path} "
          f"from {args.file} (columns: {present_cols}).")


if __name__ == "__main__":
    main()
