"""Task G2: qualitative error analysis (manuscript SS4.5).

Pulls candidate examples for a base-vs-fine-tuned failure-mode taxonomy from
already-produced generated_responses.csv / llm_judge_raw.csv files -- no new
generation or judge calls. Five candidate axes, matching section_notes/4.5's plan:

  1. Low automatic-overlap items (ROUGE-1 proxy for METEOR-disagreement /
     lowest-BERTScore cases -- METEOR itself needs NLTK wordnet data that may
     not be available offline; ROUGE-1 is used as the primary lexical signal,
     read manually to classify into a failure mode).
  2. Hedge-phrase presence vs. judge score (reuses analyze_hedge_bias.py's regex).
  3. Leaked chat-template tokens in fine-tuned predictions.
  4. Same-item comparison: Qwen2.5-7B/Llama-3.1-8B's pre-A9-fix (job 6829214)
     vs. post-A9-fix (job 7985112, default_v2) output on the identical question,
     to see the EOS-token bug's effect on actual generated text.
  5. Truncation heuristic: predictions that stop mid-sentence (no terminal
     punctuation) near the 128-token generation cap.

Usage: python scripts/build_error_analysis_examples.py
Writes candidate tables to Output/error_analysis/*.csv for manual review.
"""

import csv
import re
from pathlib import Path

import pandas as pd
from rouge_score import rouge_scorer

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "Output" / "error_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HEDGE_PATTERNS = [
    r"\bmay\b", r"\bmight\b", r"\bcould\b", r"\bcan\b", r"\bpossibly\b",
    r"\bpotentially\b", r"\blikely\b", r"\bprobably\b", r"\bgenerally\b",
    r"\btypically\b", r"\busually\b", r"\boften\b", r"\bsometimes\b",
    r"\bin some cases\b", r"\bit is possible that\b", r"\bappears to\b",
    r"\bseems to\b", r"\bsuggests that\b", r"\bit is thought that\b",
    r"\bmay be due to\b", r"\bcould be related to\b", r"\bit is likely\b",
]
HEDGE_RE = re.compile("|".join(HEDGE_PATTERNS), re.IGNORECASE)
TURN_MARKER_RE = re.compile(r"<\|/?[a-zA-Z_]+\|>")

scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)


def rouge1(pred, ref):
    if not str(pred).strip() or not str(ref).strip():
        return 0.0
    return scorer.score(str(ref), str(pred))["rouge1"].fmeasure


def load(path):
    return pd.read_csv(path, dtype=str).fillna("")


RUNS = {
    "qwen25_7b_default_v2_base": REPO_ROOT / "hpc_results/benchmark_results_hpc/FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_default_v2__job7985112__task1__20260806-022824/base/qa_benchmark__a75c9dc945567a9b6f568b8503a0307731607bee__20260804-232337/generated_responses.csv",
    "qwen25_7b_default_v2_ft": REPO_ROOT / "hpc_results/benchmark_results_hpc/FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_default_v2__job7985112__task1__20260806-022824/ft/qa_benchmark__checkpoint-200__20260806-124819/generated_responses.csv",
    "qwen25_7b_stale_6829214_ft": REPO_ROOT / "hpc_results/benchmark_results_hpc/FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_2gpu_balanced__job6829214__task3__20260519-152350/ft/qa_benchmark__checkpoint-200__20260803-013316/generated_responses.csv",
    "qwen25_7b_r8_ft": REPO_ROOT / "hpc_results/benchmark_results_hpc/FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_r8__job7904603__task8__20260729-015841/ft/qa_benchmark__checkpoint-200__20260803-192215/generated_responses.csv",
    "llama31_8b_default_v2_base": REPO_ROOT / "hpc_results/benchmark_results_hpc/FT_ready_v2_6787267/ft__FT_ready_v2_6787267__llama31_8b_default_v2__job7985112__task0__20260806-022206/base/qa_benchmark__a2856192dd7c25b842431f39c179a6c2c2f627d1__20260805-000016/generated_responses.csv",
    "llama31_8b_default_v2_ft": REPO_ROOT / "hpc_results/benchmark_results_hpc/FT_ready_v2_6787267/ft__FT_ready_v2_6787267__llama31_8b_default_v2__job7985112__task0__20260806-022206/ft/qa_benchmark__checkpoint-200__20260806-124819/generated_responses.csv",
    "llama31_8b_stale_6829214_ft": REPO_ROOT / "hpc_results/benchmark_results_hpc/FT_ready_v2_6787267/ft__FT_ready_v2_6787267__llama31_8b_2gpu_balanced__job6829214__task2__20260519-133814/ft/qa_benchmark__checkpoint-200__20260803-153843/generated_responses.csv",
    "mistral_nemo_base": REPO_ROOT / "Output/local_benchmark_results/qa_benchmark__Mistral-Nemo-Instruct-2407-bnb-4bit__20260719-015144/generated_responses.csv",
    "mistral_nemo_ft": REPO_ROOT / "Output/local_benchmark_results/qa_benchmark__checkpoint-200__20260719-022228/generated_responses.csv",
    "qwen25_14b_base": REPO_ROOT / "hpc_results/benchmark_results_hpc/FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_14b_4gpu_balanced__job6869386__task2__20260522-004922/base/qa_benchmark__Qwen2.5-14B-Instruct__20260720-010621/generated_responses.csv",
    "qwen25_14b_ft": REPO_ROOT / "hpc_results/benchmark_results_hpc/FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_14b_4gpu_balanced__job6869386__task2__20260522-004922/ft/qa_benchmark__checkpoint-200__20260720-005241/generated_responses.csv",
}


def axis1_low_rouge(run_key, n=15):
    df = load(RUNS[run_key])
    df["rouge1"] = [rouge1(p, r) for p, r in zip(df["prediction"], df["reference"])]
    return df.sort_values("rouge1").head(n)[["id", "question", "reference", "prediction", "rouge1"]]


def axis2_hedge_vs_score(base_key, ft_key, judge_raw_path, n=15):
    base = load(RUNS[base_key]).set_index("id")
    ft = load(RUNS[ft_key]).set_index("id")
    judge = pd.read_csv(judge_raw_path, dtype=str)
    judge["overall"] = pd.to_numeric(judge["overall"], errors="coerce")
    mean_scores = judge.groupby("id")["overall"].mean()

    rows = []
    for item_id in ft.index:
        if item_id not in base.index or item_id not in mean_scores.index:
            continue
        base_pred = base.loc[item_id, "prediction"]
        ft_pred = ft.loc[item_id, "prediction"]
        base_hedge = bool(HEDGE_RE.search(str(base_pred)))
        ft_hedge = bool(HEDGE_RE.search(str(ft_pred)))
        if base_hedge and not ft_hedge:
            rows.append({
                "id": item_id, "question": ft.loc[item_id, "question"],
                "reference": ft.loc[item_id, "reference"],
                "base_prediction": base_pred, "ft_prediction": ft_pred,
                "mean_judge_overall": mean_scores.get(item_id),
            })
    out = pd.DataFrame(rows)
    return out.sort_values("mean_judge_overall").head(n) if not out.empty else out


def axis3_leaked_tokens(run_key, n=10):
    df = load(RUNS[run_key])
    leaked = df[df["prediction"].apply(lambda p: bool(TURN_MARKER_RE.search(str(p))))]
    return leaked.head(n)[["id", "question", "reference", "prediction"]]


def axis4_pre_post_a9(stale_key, fixed_key, base_key, n=10):
    stale = load(RUNS[stale_key]).set_index("id")
    fixed = load(RUNS[fixed_key]).set_index("id")
    base = load(RUNS[base_key]).set_index("id")
    rows = []
    for item_id in fixed.index:
        if item_id not in stale.index:
            continue
        stale_pred = str(stale.loc[item_id, "prediction"])
        fixed_pred = str(fixed.loc[item_id, "prediction"])
        base_pred = str(base.loc[item_id, "prediction"]) if item_id in base.index else ""
        ratio = len(stale_pred) / max(len(fixed_pred), 1)
        rows.append({
            "id": item_id, "question": fixed.loc[item_id, "question"],
            "reference": fixed.loc[item_id, "reference"],
            "base_prediction": base_pred,
            "stale_prefix_prediction": stale_pred,
            "fixed_prediction": fixed_pred,
            "stale_len_over_fixed_len": ratio,
        })
    out = pd.DataFrame(rows)
    return out.sort_values("stale_len_over_fixed_len", ascending=False).head(n)


def axis5_truncation(run_key, n=10):
    df = load(RUNS[run_key])
    def looks_truncated(pred):
        p = str(pred).strip()
        return len(p) > 200 and p[-1] not in ".!?\"')]"
    trunc = df[df["prediction"].apply(looks_truncated)]
    trunc = trunc.copy()
    trunc["pred_len"] = trunc["prediction"].str.len()
    return trunc.sort_values("pred_len", ascending=False).head(n)[["id", "question", "reference", "prediction"]]


if __name__ == "__main__":
    print("Axis 1: low-ROUGE-1 items (Qwen2.5-7B default_v2 FT)")
    a1 = axis1_low_rouge("qwen25_7b_default_v2_ft")
    a1.to_csv(OUT_DIR / "axis1_low_rouge_qwen7b.csv", index=False)
    print(a1[["id", "rouge1"]].to_string())

    print("\nAxis 1b: low-ROUGE-1 items (Mistral-Nemo FT)")
    a1b = axis1_low_rouge("mistral_nemo_ft")
    a1b.to_csv(OUT_DIR / "axis1_low_rouge_mistral.csv", index=False)

    print("\nAxis 1c: low-ROUGE-1 items (Qwen2.5-14B FT)")
    a1c = axis1_low_rouge("qwen25_14b_ft")
    a1c.to_csv(OUT_DIR / "axis1_low_rouge_qwen14b.csv", index=False)

    print("\nAxis 2: hedge-vs-score (Qwen2.5-7B default_v2)")
    judge_raw = REPO_ROOT / "hpc_results/benchmark_results_hpc/FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_pack__job7729735__task11__20260719-095834/ft/qa_benchmark__checkpoint-200__20260731-151927/llm_judge_raw.csv"
    if judge_raw.exists():
        a2 = axis2_hedge_vs_score("qwen25_7b_default_v2_base", "qwen25_7b_default_v2_ft", judge_raw)
        a2.to_csv(OUT_DIR / "axis2_hedge_vs_score.csv", index=False)
        print(f"  {len(a2)} candidate hedge-contrast items")
    else:
        print("  judge_raw not found, skipping")

    print("\nAxis 3: leaked chat-template tokens (Qwen2.5-7B default_v2 FT)")
    a3 = axis3_leaked_tokens("qwen25_7b_default_v2_ft")
    a3.to_csv(OUT_DIR / "axis3_leaked_tokens_qwen7b_ft.csv", index=False)
    print(f"  {len(a3)} leaked items found in this checkpoint")
    for run_key in ["llama31_8b_default_v2_ft", "mistral_nemo_ft", "qwen25_14b_ft"]:
        a3x = axis3_leaked_tokens(run_key)
        a3x.to_csv(OUT_DIR / f"axis3_leaked_tokens_{run_key}.csv", index=False)
        print(f"  {run_key}: {len(a3x)} leaked items")

    print("\nAxis 4: pre- vs. post-A9-fix generation (Qwen2.5-7B)")
    a4q = axis4_pre_post_a9("qwen25_7b_stale_6829214_ft", "qwen25_7b_default_v2_ft", "qwen25_7b_default_v2_base")
    a4q.to_csv(OUT_DIR / "axis4_pre_post_a9_qwen7b.csv", index=False)
    print(a4q[["id", "stale_len_over_fixed_len"]].to_string())

    print("\nAxis 4b: pre- vs. post-A9-fix generation (Llama-3.1-8B)")
    a4l = axis4_pre_post_a9("llama31_8b_stale_6829214_ft", "llama31_8b_default_v2_ft", "llama31_8b_default_v2_base")
    a4l.to_csv(OUT_DIR / "axis4_pre_post_a9_llama8b.csv", index=False)
    print(a4l[["id", "stale_len_over_fixed_len"]].to_string())

    print("\nAxis 5: truncation heuristic (Qwen2.5-7B default_v2 FT)")
    a5 = axis5_truncation("qwen25_7b_default_v2_ft")
    a5.to_csv(OUT_DIR / "axis5_truncation_qwen7b.csv", index=False)
    print(f"  {len(a5)} candidate truncated items")

    print("\nDone. CSVs written to", OUT_DIR)
