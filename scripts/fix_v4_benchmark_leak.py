"""Recompute automatic-metric benchmark results for FT_ready_v2_v4's already-run
base/FT checkpoints after dropping the 20 FEC/SEI-leak-contaminated benchmark
items (task B8, following B7's audit and scripts/find_fec_sei_leak.py).

Predictions are generated per-question, independent of which other rows are in
the benchmark file, so recomputing the corpus-level metrics over the remaining
8,936 items from the *existing* generated_responses.csv/perplexity_results.csv
is numerically equivalent to rerunning benchmark_qa_local.py against the
corrected qa_benchmark.jsonl -- verified by reproducing the original (pre-fix)
full-corpus numbers from these same raw files before trusting this approach
(see FUTURE_TASKS.md task B8). This avoids reloading the 7B model on a GPU
just to regenerate 8,936 identical predictions.

Writes a new timestamped run directory (suffixed "_b8leakfix") alongside each
original run dir, containing the corrected generated_responses.csv,
perplexity_results.csv, benchmark_summary.csv, benchmark_meta.json, and a
copy-through of the (unaffected -- see README_b8leakfix.txt) llm_judge_summary
files, so aggregate_benchmark_results.py's "keep latest timestamped dir" logic
picks this up automatically without destroying the original (contaminated)
run as an audit trail.
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
from evaluate import load as load_metric

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAKED_IDS_FILE = REPO_ROOT / "Output" / "b8_leak_fix" / "leaked_benchmark_items.jsonl"

RUN_DIRS = {
    "base": REPO_ROOT / "hpc_results/benchmark_results_hpc/FT_ready_v2_v4/"
             "ft__FT_ready_v2_v4__qwen25_7b_default_v2__job8189131__task0__20260819-035348/"
             "base/qa_benchmark__a75c9dc945567a9b6f568b8503a0307731607bee__20260819-084518",
    "ft": REPO_ROOT / "hpc_results/benchmark_results_hpc/FT_ready_v2_v4/"
          "ft__FT_ready_v2_v4__qwen25_7b_default_v2__job8189131__task0__20260819-035348/"
          "ft/qa_benchmark__checkpoint-200__20260819-064334",
}


def load_leaked_ids() -> set:
    ids = set()
    with open(LEAKED_IDS_FILE) as f:
        for line in f:
            ids.add(json.loads(line)["id"])
    return ids


def fix_run(variant: str, run_dir: Path, leaked_ids: set):
    print(f"\n=== {variant}: {run_dir} ===")
    responses = pd.read_csv(run_dir / "generated_responses.csv")
    ppl = pd.read_csv(run_dir / "perplexity_results.csv")
    n_before = len(responses)

    responses_fixed = responses[~responses["id"].isin(leaked_ids)].reset_index(drop=True)
    ppl_fixed = ppl[~ppl["id"].isin(leaked_ids)].reset_index(drop=True)
    n_after = len(responses_fixed)
    n_dropped = n_before - n_after
    print(f"  generated_responses.csv: {n_before} -> {n_after} ({n_dropped} dropped)")
    assert n_dropped == len(leaked_ids & set(responses["id"])), \
        "dropped-row count doesn't match leaked-id overlap -- investigate before trusting output"

    predictions = responses_fixed["prediction"].fillna("").tolist()
    references = responses_fixed["reference"].tolist()

    ppl_mean = round(float(ppl_fixed["perplexity"].mean()), 4)
    bpc_mean = round(float(ppl_fixed["bits_per_char"].mean()), 4)

    print("  Computing ROUGE/BLEU/BERTScore/METEOR on corrected set...")
    rouge = load_metric("rouge")
    bleu = load_metric("sacrebleu")
    bertscore = load_metric("bertscore")
    meteor = load_metric("meteor")

    rouge_res = rouge.compute(predictions=predictions, references=references, use_stemmer=True)
    bleu_res = bleu.compute(predictions=predictions, references=[[r] for r in references])
    bert_res = bertscore.compute(predictions=predictions, references=references, lang="en")
    meteor_vals = [meteor.compute(predictions=[p], references=[r])["meteor"]
                   for p, r in zip(predictions, references)]

    bert_p = sum(bert_res["precision"]) / len(bert_res["precision"])
    bert_r = sum(bert_res["recall"]) / len(bert_res["recall"])
    bert_f1 = sum(bert_res["f1"]) / len(bert_res["f1"])
    meteor_avg = sum(meteor_vals) / len(meteor_vals)

    summary = pd.DataFrame([
        {"Metric": "Perplexity (lower better, NOT cross-tokenizer comparable)", "Score": ppl_mean},
        {"Metric": "Bits-per-char (lower better, cross-tokenizer comparable)", "Score": bpc_mean},
        {"Metric": "ROUGE-1", "Score": round(float(rouge_res["rouge1"]), 4)},
        {"Metric": "ROUGE-2", "Score": round(float(rouge_res["rouge2"]), 4)},
        {"Metric": "ROUGE-L", "Score": round(float(rouge_res["rougeL"]), 4)},
        {"Metric": "BLEU", "Score": round(bleu_res["score"] / 100.0, 4)},
        {"Metric": "BERTScore Precision", "Score": round(bert_p, 4)},
        {"Metric": "BERTScore Recall", "Score": round(bert_r, 4)},
        {"Metric": "BERTScore F1", "Score": round(bert_f1, 4)},
        {"Metric": "METEOR", "Score": round(meteor_avg, 4)},
    ])

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = run_dir.parent / f"{run_dir.name}_b8leakfix_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=False)

    responses_fixed.to_csv(out_dir / "generated_responses.csv", index=False)
    ppl_fixed.to_csv(out_dir / "perplexity_results.csv", index=False)
    summary.to_csv(out_dir / "benchmark_summary.csv", index=False)

    orig_meta = json.loads((run_dir / "benchmark_meta.json").read_text())
    fixed_meta = {
        **orig_meta,
        "benchmark_examples": n_after,
        "metrics": {row["Metric"]: float(row["Score"]) for _, row in summary.iterrows()},
        "b8_leak_fix": {
            "source_run_dir": str(run_dir.relative_to(REPO_ROOT)),
            "n_items_dropped": n_dropped,
            "reason": "FEC/SEI/hard-carbon fact-family leak (task B7/B8) -- "
                      "reference answers were fabricated for these topically-unrelated articles",
            "leaked_ids_file": str(LEAKED_IDS_FILE.relative_to(REPO_ROOT)),
            "method": "recomputed corpus metrics from existing per-item predictions/"
                      "perplexities with contaminated rows excluded; did not regenerate "
                      "predictions since generation is per-question and independent of "
                      "other benchmark rows (verified by reproducing the original "
                      "full-corpus numbers from these same raw files first)",
        },
    }
    with open(out_dir / "benchmark_meta.json", "w") as f:
        json.dump(fixed_meta, f, indent=2)

    for judge_file in ("llm_judge_summary.json", "llm_judge_summary_concise.json",
                        "llm_judge_raw.csv", "llm_judge_raw_concise.csv",
                        "llm_judge_results.csv", "llm_judge_results_concise.csv"):
        src = run_dir / judge_file
        if src.exists():
            shutil.copy2(src, out_dir / judge_file)

    print(f"  -> wrote corrected run dir: {out_dir.relative_to(REPO_ROOT)}")
    print(f"  ROUGE-1 {summary.loc[summary.Metric=='ROUGE-1','Score'].iloc[0]}  "
          f"BERTScore-F1 {summary.loc[summary.Metric=='BERTScore F1','Score'].iloc[0]}  "
          f"Perplexity {ppl_mean}")
    return out_dir, fixed_meta


def main():
    leaked_ids = load_leaked_ids()
    print(f"Loaded {len(leaked_ids)} leaked benchmark item ids")
    results = {}
    for variant, run_dir in RUN_DIRS.items():
        out_dir, meta = fix_run(variant, run_dir, leaked_ids)
        results[variant] = {"out_dir": str(out_dir.relative_to(REPO_ROOT)), "metrics": meta["metrics"]}

    with open(REPO_ROOT / "Output" / "b8_leak_fix" / "fix_run_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nDone. Summary written to Output/b8_leak_fix/fix_run_summary.json")


if __name__ == "__main__":
    main()
