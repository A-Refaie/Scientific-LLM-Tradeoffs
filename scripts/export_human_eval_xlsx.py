#!/usr/bin/env python3
"""
Task A13, delivery option A: convert the 6+6 generated rater CSVs
(build_human_eval_sample.py / build_human_eval_sample_qapair.py) into one .xlsx
per rater with dropdown-validated rating columns, so a rater can just fill cells
in Excel/Google Sheets instead of hand-editing a raw CSV.

Each workbook has two tabs: "Task 1 - Response Quality" (domain 1, one row per
item) and "Task 2 - QA Pair Quality" (domain 2: the chunk text once at the top,
then one row per QA pair to judge below it).

Usage:
    python export_human_eval_xlsx.py [--n_raters 6]
        [--domain1_dir Output/llm_judge_results/human_eval]
        [--domain2_dir Output/qa_pair_judge_results/human_eval]
        [--out_dir Output/human_eval/xlsx]
"""
import argparse
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

REPO_ROOT = Path(__file__).resolve().parent.parent


def clean(value):
    """Strip characters Excel's XML format can't store (control chars etc.)."""
    if isinstance(value, str):
        return ILLEGAL_CHARACTERS_RE.sub("", value)
    return value

DECISION_TIERS = ["CORE_TRAIN", "TRAIN_OK", "LOW_PRIORITY", "REVIEW_OR_DROP", "DROP"]
HEADER_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
HEADER_FONT = Font(bold=True)
WRAP = Alignment(wrap_text=True, vertical="top")


def add_validation(ws, col_letter, first_row, last_row, formula):
    dv = DataValidation(type="list", formula1=formula, allow_blank=True, showErrorMessage=True)
    dv.error = "Please pick a value from the dropdown."
    ws.add_data_validation(dv)
    dv.add(f"{col_letter}{first_row}:{col_letter}{last_row}")


SCALE_0_10 = ",".join(str(n) for n in range(11))


def write_task1(wb, rater_csv):
    df = pd.read_csv(rater_csv)
    ws = wb.create_sheet("Task 1 - Response Quality")
    cols = ["sample_id", "question", "reference", "answer_a", "answer_b",
            "relevance_pref", "accuracy_pref", "completeness_pref", "preferred_answer",
            "confidence_1_5", "notes"]
    widths = [10, 40, 30, 45, 45, 14, 14, 16, 16, 14, 30]
    slider_cols = ["relevance_pref", "accuracy_pref", "completeness_pref", "preferred_answer"]

    legend_row = 1
    ws.cell(row=legend_row, column=cols.index(slider_cols[0]) + 1,
            value="Scale for these 4 columns: 10 = strongly prefer A, 5 = tie/no preference, "
                  "0 = strongly prefer B").font = HEADER_FONT
    ws.merge_cells(start_row=legend_row, start_column=cols.index(slider_cols[0]) + 1,
                   end_row=legend_row, end_column=cols.index(slider_cols[-1]) + 1)
    ws.cell(row=legend_row, column=cols.index("confidence_1_5") + 1,
            value="Confidence: 1 = tough call, 5 = clear-cut").font = HEADER_FONT

    header_row = 2
    for j, (col, w) in enumerate(zip(cols, widths), start=1):
        c = ws.cell(row=header_row, column=j, value=col)
        c.font = HEADER_FONT
        c.fill = HEADER_FILL
        ws.column_dimensions[get_column_letter(j)].width = w

    for i, (_, row) in enumerate(df.iterrows(), start=header_row + 1):
        for j, col in enumerate(cols, start=1):
            cell = ws.cell(row=i, column=j, value=clean(row.get(col, "")))
            if col in ("question", "reference", "answer_a", "answer_b", "notes"):
                cell.alignment = WRAP
        ws.row_dimensions[i].height = 60

    last_row = header_row + len(df)
    for col in slider_cols:
        letter = get_column_letter(cols.index(col) + 1)
        add_validation(ws, letter, header_row + 1, last_row, f'"{SCALE_0_10}"')
    conf_letter = get_column_letter(cols.index("confidence_1_5") + 1)
    add_validation(ws, conf_letter, header_row + 1, last_row, '"1,2,3,4,5"')
    ws.freeze_panes = f"A{header_row + 1}"


def split_for_excel(text, max_len=30000):
    """Excel/openpyxl hard-truncates any cell string at 32,767 chars (verified: the
    Cell.value setter itself clips silently) - split long chunk text across multiple
    cells/rows, breaking on paragraph/whitespace boundaries, so nothing is lost."""
    text = text or ""
    pieces = []
    while len(text) > max_len:
        cut = text.rfind("\n\n", 0, max_len)
        if cut == -1:
            cut = text.rfind(" ", 0, max_len)
        if cut == -1:
            cut = max_len
        pieces.append(text[:cut])
        text = text[cut:]
    if text:
        pieces.append(text)
    return pieces or [""]


def write_task2(wb, rater_csv):
    df = pd.read_csv(rater_csv)
    ws = wb.create_sheet("Task 2 - QA Pair Quality")

    ws.cell(row=1, column=1, value="Source text (read this once before rating the pairs below):").font = HEADER_FONT
    chunk_id = df["chunk_id"].iloc[0] if len(df) else ""
    chunk_text = df["chunk_text"].iloc[0] if len(df) else ""
    ws.cell(row=2, column=1, value=f"Chunk: {chunk_id}")

    text_pieces = split_for_excel(clean(chunk_text))
    text_start_row = 3
    for k, piece in enumerate(text_pieces):
        r = text_start_row + k
        text_cell = ws.cell(row=r, column=1, value=piece)
        text_cell.alignment = WRAP
        ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=11)
        ws.row_dimensions[r].height = 300
    if len(text_pieces) > 1:
        ws.cell(row=text_start_row, column=12,
                 value=f"(source text continues across {len(text_pieces)} rows - "
                       f"Excel caps a single cell at ~32.7K characters)")

    header_row = text_start_row + len(text_pieces) + 1
    cols = ["sample_id", "question", "answer", "question_specificity_1_5",
            "answer_specificity_1_5", "technical_correctness_1_5", "electrochem_relevance_1_5",
            "overall_quality_1_5", "decision_tier", "confidence_1_5", "notes"]
    widths = [10, 45, 45, 14, 14, 14, 14, 14, 16, 14, 30]
    likert_cols = ["question_specificity_1_5", "answer_specificity_1_5",
                   "technical_correctness_1_5", "electrochem_relevance_1_5",
                   "overall_quality_1_5", "confidence_1_5"]

    legend_row = header_row - 1
    ws.cell(row=legend_row, column=cols.index("confidence_1_5") + 1,
            value="Confidence: 1 = tough call, 5 = clear-cut").font = HEADER_FONT

    for j, (col, w) in enumerate(zip(cols, widths), start=1):
        c = ws.cell(row=header_row, column=j, value=col)
        c.font = HEADER_FONT
        c.fill = HEADER_FILL
        ws.column_dimensions[get_column_letter(j)].width = w

    for i, (_, row) in enumerate(df.iterrows(), start=header_row + 1):
        for j, col in enumerate(cols, start=1):
            cell = ws.cell(row=i, column=j, value=clean(row.get(col, "")))
            if col in ("question", "answer", "notes"):
                cell.alignment = WRAP
        ws.row_dimensions[i].height = 60

    last_row = header_row + len(df)
    for col in likert_cols:
        letter = get_column_letter(cols.index(col) + 1)
        add_validation(ws, letter, header_row + 1, last_row, '"1,2,3,4,5"')
    tier_letter = get_column_letter(cols.index("decision_tier") + 1)
    add_validation(ws, tier_letter, header_row + 1, last_row, f'"{",".join(DECISION_TIERS)}"')
    ws.freeze_panes = f"A{header_row + 1}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n_raters", type=int, default=8)
    ap.add_argument("--domain1_dir", type=str,
                     default=str(REPO_ROOT / "Output" / "llm_judge_results" / "human_eval"))
    ap.add_argument("--domain2_dir", type=str,
                     default=str(REPO_ROOT / "Output" / "qa_pair_judge_results" / "human_eval"))
    ap.add_argument("--out_dir", type=str,
                     default=str(REPO_ROOT / "Output" / "human_eval" / "xlsx"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d1, d2 = Path(args.domain1_dir), Path(args.domain2_dir)

    for r in range(1, args.n_raters + 1):
        wb = Workbook()
        wb.remove(wb.active)
        write_task1(wb, d1 / f"rater_{r}_sheet.csv")
        write_task2(wb, d2 / f"rater_{r}_chunk_sheet.csv")
        out_path = out_dir / f"rater_{r}.xlsx"
        wb.save(out_path)
        print(f"  wrote {out_path}")

    print(f"\n{args.n_raters} workbooks written to {out_dir}")


if __name__ == "__main__":
    main()
