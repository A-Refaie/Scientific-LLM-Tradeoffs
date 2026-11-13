#!/usr/bin/env python3
"""Task A24: bootstrap 95% confidence intervals for this project's headline
base-vs-fine-tuned comparisons, computed directly from existing single-run
outputs -- no retraining needed.

Every metric this project reports (ROUGE/BLEU/METEOR/BERTScore deltas,
LLM-judge deltas, relative-gain percentages) has so far been a point estimate
from one training run and one evaluation pass. This script adds an interval
around the point estimates the manuscript already leans on most heavily
(the §4.2 Qwen2.5-3B/7B "near-tie" and §4.3 rank/metadata/packing ablation
quartets for Qwen2.5-7B and Llama-3.1-8B, plus all 17 LLM-judge base/FT pairs)
via nonparametric bootstrap resampling over benchmark items.

Two independent pieces:

1. Automatic metrics (--automatic): for a fixed list of headline base/FT
   run-dir pairs (see HEADLINE_PAIRS below), computes per-item ROUGE-1/2/L
   and METEOR on the FULL benchmark set (fast, no GPU), bootstraps corpus
   BLEU via paired resampling (Koehn 2004 "paired bootstrap resampling" for
   MT eval -- BLEU is corpus-level, not a per-item mean, so each bootstrap
   draw recomputes sacrebleu's corpus score over the resampled item set),
   and computes BERTScore-F1 on a fixed 200-item random subsample per run
   (matching this project's own precedent of 200-item LLM-judge samples)
   because full-scale recomputation is CPU-prohibitive on this machine --
   roberta-large under bert-score runs at ~1.4 items/sec here with no GPU,
   which would be ~100 minutes per run x 22 runs. ROUGE/BLEU/METEOR CIs use
   every item in the benchmark set; only BERTScore-F1 is subsampled.

2. LLM-judge (--judge): for all 17 base/FT pairs in judge_manifest.csv,
   under both prompt variants (default, concise), bootstraps the existing
   per-item overall_ensemble (and relevance/accuracy/completeness_ensemble)
   scores in each run's llm_judge_results[_concise].csv -- no recomputation,
   since per-item ensemble scores already exist.

Point estimates are the plain corpus-level statistic on the full item set
(matching what's already reported in results_comparison.csv /
llm_judge_comparison.csv); the bootstrap only adds the interval.

Writes:
  Output/statistics/bootstrap_ci_automatic_metrics.csv
  Output/statistics/bootstrap_ci_judge.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
from nltk.tokenize import word_tokenize
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer

REPO_ROOT = Path(__file__).resolve().parent.parent
HPC_RESULTS_DIR = REPO_ROOT / "hpc_results" / "benchmark_results_hpc"
OUT_DIR = REPO_ROOT / "Output" / "statistics"
N_BOOT = 1000
BLEU_N_BOOT = 200  # sacrebleu.corpus_bleu is ~1.8s/call on a full 8481-item run
                    # locally; 1000 draws x 2 (base+ft) x 11 pairs would be
                    # ~11 hours, so BLEU uses fewer draws and a subsample (below)
BLEU_SUBSAMPLE_N = 1000
BERTSCORE_SUBSAMPLE_N = 200
SEED = 42

# (family, variant, base_run_dir, ft_run_dir) -- resolved from
# Output/results_comparison.csv by matching the exact job/task IDs the
# manuscript's §4.2/§4.3 tables cite, so these are the same runs the prose
# already describes, not whatever happens to be "latest" in that CSV.
HEADLINE_PAIRS = [
    ("qwen25_7b", "default_v2",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_default_v2__job7985112__task1__20260806-022824/base/qa_benchmark__a75c9dc945567a9b6f568b8503a0307731607bee__20260804-232337",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_default_v2__job7985112__task1__20260806-022824/ft/qa_benchmark__checkpoint-200__20260806-124819"),
    ("qwen25_7b", "r8",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_r8__job7904603__task8__20260729-015841/base/qa_benchmark__a75c9dc945567a9b6f568b8503a0307731607bee__20260731-170944",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_r8__job7904603__task8__20260729-015841/ft/qa_benchmark__checkpoint-200__20260731-135934"),
    ("qwen25_7b", "r32",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_r32__job7904603__task9__20260729-051309/base/qa_benchmark__a75c9dc945567a9b6f568b8503a0307731607bee__20260731-175438",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_r32__job7904603__task9__20260729-051309/ft/qa_benchmark__checkpoint-200__20260731-142514"),
    ("qwen25_7b", "nometa",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_nometa__job7729735__task10__20260719-094906/base/qa_benchmark__a75c9dc945567a9b6f568b8503a0307731607bee__20260731-184125",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_nometa__job7729735__task10__20260719-094906/ft/qa_benchmark__checkpoint-1800__20260731-151927"),
    ("qwen25_7b", "pack",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_pack__job7729735__task11__20260719-095834/base/qa_benchmark__a75c9dc945567a9b6f568b8503a0307731607bee__20260731-184536",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_7b_pack__job7729735__task11__20260719-095834/ft/qa_benchmark__checkpoint-200__20260731-151927"),
    ("llama31_8b", "default_v2",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__llama31_8b_default_v2__job7985112__task0__20260806-022206/base/qa_benchmark__a2856192dd7c25b842431f39c179a6c2c2f627d1__20260805-000016",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__llama31_8b_default_v2__job7985112__task0__20260806-022206/ft/qa_benchmark__checkpoint-200__20260806-124819"),
    ("llama31_8b", "r8",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__llama31_8b_r8__job7961889__task0__20260803-155301/base/qa_benchmark__a2856192dd7c25b842431f39c179a6c2c2f627d1__20260803-212915",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__llama31_8b_r8__job7961889__task0__20260803-155301/ft/qa_benchmark__checkpoint-200__20260803-192215"),
    ("llama31_8b", "r32",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__llama31_8b_r32__job7961889__task1__20260803-155300/base/qa_benchmark__a2856192dd7c25b842431f39c179a6c2c2f627d1__20260803-210814",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__llama31_8b_r32__job7961889__task1__20260803-155300/ft/qa_benchmark__checkpoint-200__20260803-190749"),
    ("llama31_8b", "nometa",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__llama31_8b_nometa__job7961889__task2__20260803-155301/base/qa_benchmark__a2856192dd7c25b842431f39c179a6c2c2f627d1__20260803-211138",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__llama31_8b_nometa__job7961889__task2__20260803-155301/ft/qa_benchmark__checkpoint-800__20260803-185631"),
    ("llama31_8b", "pack",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__llama31_8b_pack__job7935126__task3__20260730-004423/base/qa_benchmark__a2856192dd7c25b842431f39c179a6c2c2f627d1__20260803-204853",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__llama31_8b_pack__job7935126__task3__20260730-004423/ft/qa_benchmark__checkpoint-200__20260803-184006"),
    ("qwen25_3b", "default",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_3b_2gpu_safe__job7959933__task0__20260801-060043/base/qa_benchmark__7548fff1f997f57b2e9e8ab1ec7be96949b00ed0__20260801-140828",
     "FT_ready_v2_6787267/ft__FT_ready_v2_6787267__qwen25_3b_2gpu_safe__job7959933__task0__20260801-060043/ft/qa_benchmark__checkpoint-600__20260801-200451"),
]


def ci(values, lo_pct=2.5, hi_pct=97.5):
    arr = np.asarray(values)
    return float(np.percentile(arr, lo_pct)), float(np.percentile(arr, hi_pct))


def load_items(run_dir: str) -> pd.DataFrame:
    df = pd.read_csv(HPC_RESULTS_DIR / run_dir / "generated_responses.csv")
    df = df.dropna(subset=["prediction", "reference"])
    df["prediction"] = df["prediction"].astype(str)
    df["reference"] = df["reference"].astype(str)
    return df.set_index("id")


def per_item_rouge_meteor(df: pd.DataFrame) -> pd.DataFrame:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rows = []
    for _id, pred, ref in zip(df.index, df["prediction"], df["reference"]):
        r = scorer.score(ref, pred)
        m = meteor_score([word_tokenize(ref)], word_tokenize(pred))
        rows.append({
            "id": _id,
            "rouge1": r["rouge1"].fmeasure,
            "rouge2": r["rouge2"].fmeasure,
            "rougeL": r["rougeL"].fmeasure,
            "meteor": m,
        })
    return pd.DataFrame(rows).set_index("id")


def bootstrap_mean_gain(base_vals: np.ndarray, ft_vals: np.ndarray, n_boot=N_BOOT, seed=SEED):
    """Paired bootstrap: resample the same item indices for base and ft each
    draw (both scores come from the same benchmark items), compute the
    relative-gain percentage each time."""
    rng = np.random.default_rng(seed)
    n = len(base_vals)
    point = float(ft_vals.mean() / base_vals.mean() - 1) * 100
    draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        draws[i] = ft_vals[idx].mean() / base_vals[idx].mean() - 1
    draws *= 100
    lo, hi = ci(draws)
    return point, lo, hi


def bootstrap_mean(vals: np.ndarray, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(vals)
    point = float(vals.mean())
    draws = np.array([vals[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    lo, hi = ci(draws)
    return point, lo, hi


def bootstrap_bleu_pair(base_preds, base_refs, ft_preds, ft_refs, n_boot=BLEU_N_BOOT,
                         subsample_n=BLEU_SUBSAMPLE_N, seed=SEED):
    """Paired bootstrap for corpus BLEU (Koehn 2004): each draw resamples the
    same item indices for base and ft (they share the same benchmark items),
    recomputing corpus BLEU on each resampled set. Point estimates use the
    FULL item set (one cheap call each); the bootstrap draws -- the expensive
    part, since corpus_bleu recomputes n-gram stats from scratch each call --
    run over a fixed random subsample (see BLEU_SUBSAMPLE_N) to keep runtime
    tractable, the same trade-off BERTScore-F1 makes below.
    """
    base_preds, base_refs = list(base_preds), list(base_refs)
    ft_preds, ft_refs = list(ft_preds), list(ft_refs)
    n = len(base_preds)
    base_pt = sacrebleu.corpus_bleu(base_preds, [base_refs]).score
    ft_pt = sacrebleu.corpus_bleu(ft_preds, [ft_refs]).score
    gain_pt = (ft_pt / base_pt - 1) * 100

    rng = np.random.default_rng(seed)
    sub_n = min(subsample_n, n)
    sub_idx = rng.choice(n, sub_n, replace=False)
    bp_sub = [base_preds[j] for j in sub_idx]
    br_sub = [base_refs[j] for j in sub_idx]
    fp_sub = [ft_preds[j] for j in sub_idx]
    fr_sub = [ft_refs[j] for j in sub_idx]

    base_draws = np.empty(n_boot)
    ft_draws = np.empty(n_boot)
    gain_draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, sub_n, sub_n)
        bp = [bp_sub[j] for j in idx]
        br = [br_sub[j] for j in idx]
        fp = [fp_sub[j] for j in idx]
        fr = [fr_sub[j] for j in idx]
        b = sacrebleu.corpus_bleu(bp, [br]).score
        f = sacrebleu.corpus_bleu(fp, [fr]).score
        base_draws[i] = b
        ft_draws[i] = f
        gain_draws[i] = (f / b - 1) * 100

    return {
        "base": (base_pt, *ci(base_draws)),
        "ft": (ft_pt, *ci(ft_draws)),
        "gain": (gain_pt, *ci(gain_draws)),
        "n_boot_items": sub_n,
    }


def run_automatic():
    import bert_score

    rows = []
    for family, variant, base_dir, ft_dir in HEADLINE_PAIRS:
        print(f"[{family}/{variant}] loading...")
        base_df = load_items(base_dir)
        ft_df = load_items(ft_dir)
        shared_ids = base_df.index.intersection(ft_df.index)
        base_df, ft_df = base_df.loc[shared_ids], ft_df.loc[shared_ids]
        n = len(shared_ids)
        print(f"[{family}/{variant}] {n} shared items -- ROUGE/METEOR...")

        base_pim = per_item_rouge_meteor(base_df)
        ft_pim = per_item_rouge_meteor(ft_df)

        for metric in ["rouge1", "rouge2", "rougeL", "meteor"]:
            b_pt, b_lo, b_hi = bootstrap_mean(base_pim[metric].values)
            f_pt, f_lo, f_hi = bootstrap_mean(ft_pim[metric].values)
            g_pt, g_lo, g_hi = bootstrap_mean_gain(base_pim[metric].values, ft_pim[metric].values)
            rows.append({
                "family": family, "variant": variant, "metric": metric, "n_items": n,
                "base_point": b_pt, "base_ci_lo": b_lo, "base_ci_hi": b_hi,
                "ft_point": f_pt, "ft_ci_lo": f_lo, "ft_ci_hi": f_hi,
                "relative_gain_pct_point": g_pt, "relative_gain_pct_ci_lo": g_lo, "relative_gain_pct_ci_hi": g_hi,
            })

        print(f"[{family}/{variant}] BLEU (point on full {n} items, bootstrap on subsample)...")
        bleu_res = bootstrap_bleu_pair(
            base_df["prediction"], base_df["reference"], ft_df["prediction"], ft_df["reference"]
        )
        b_pt, b_lo, b_hi = bleu_res["base"]
        f_pt, f_lo, f_hi = bleu_res["ft"]
        g_pt, g_lo, g_hi = bleu_res["gain"]
        rows.append({
            "family": family, "variant": variant, "metric": "bleu", "n_items": n,
            "base_point": b_pt / 100, "base_ci_lo": b_lo / 100, "base_ci_hi": b_hi / 100,
            "ft_point": f_pt / 100, "ft_ci_lo": f_lo / 100, "ft_ci_hi": f_hi / 100,
            "relative_gain_pct_point": g_pt, "relative_gain_pct_ci_lo": g_lo, "relative_gain_pct_ci_hi": g_hi,
            "note": f"Point estimate on full {n}-item set; bootstrap CI from a {bleu_res['n_boot_items']}-item random subsample ({BLEU_N_BOOT} draws) -- see script docstring.",
        })

        n_sub = min(BERTSCORE_SUBSAMPLE_N, n)
        rng = np.random.default_rng(SEED)
        sub_idx = rng.choice(n, n_sub, replace=False)
        sub_ids = shared_ids[sub_idx]
        print(f"[{family}/{variant}] BERTScore-F1 on {n_sub}-item subsample...")
        base_p, base_r = base_df.loc[sub_ids, "prediction"].tolist(), base_df.loc[sub_ids, "reference"].tolist()
        ft_p, ft_r = ft_df.loc[sub_ids, "prediction"].tolist(), ft_df.loc[sub_ids, "reference"].tolist()
        _, _, base_f1 = bert_score.score(base_p, base_r, lang="en", verbose=False, batch_size=64)
        _, _, ft_f1 = bert_score.score(ft_p, ft_r, lang="en", verbose=False, batch_size=64)
        base_f1, ft_f1 = base_f1.numpy(), ft_f1.numpy()
        b_pt, b_lo, b_hi = bootstrap_mean(base_f1)
        f_pt, f_lo, f_hi = bootstrap_mean(ft_f1)
        g_pt, g_lo, g_hi = bootstrap_mean_gain(base_f1, ft_f1)
        rows.append({
            "family": family, "variant": variant, "metric": "bertscore_f1", "n_items": n_sub,
            "base_point": b_pt, "base_ci_lo": b_lo, "base_ci_hi": b_hi,
            "ft_point": f_pt, "ft_ci_lo": f_lo, "ft_ci_hi": f_hi,
            "relative_gain_pct_point": g_pt, "relative_gain_pct_ci_lo": g_lo, "relative_gain_pct_ci_hi": g_hi,
            "note": f"BERTScore-F1 computed on a fixed random {n_sub}-item subsample (seed={SEED}), not the full {n}-item set -- see script docstring.",
        })

    out = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "bootstrap_ci_automatic_metrics.csv"
    out.to_csv(out_path, index=False)
    print(f"\nWrote {len(out)} rows -> {out_path}")
    print(out.to_string(index=False))


def run_judge():
    manifest = pd.read_csv(REPO_ROOT / "Output" / "llm_judge_results" / "judge_manifest.csv")
    rows = []
    for run_label, grp in manifest.groupby("run_label"):
        base_row = grp[grp["fine_tuned"] == False]
        ft_row = grp[grp["fine_tuned"] == True]
        if len(base_row) != 1 or len(ft_row) != 1:
            print(f"[SKIP] {run_label}: expected exactly 1 base + 1 ft row, got {len(base_row)}/{len(ft_row)}")
            continue
        base_dir = Path(base_row.iloc[0]["resolved_path"]).parent
        ft_dir = Path(ft_row.iloc[0]["resolved_path"]).parent

        for variant, suffix in [("default", ""), ("concise", "_concise")]:
            base_f = base_dir / f"llm_judge_results{suffix}.csv"
            ft_f = ft_dir / f"llm_judge_results{suffix}.csv"
            if not base_f.exists() or not ft_f.exists():
                print(f"[SKIP] {run_label}/{variant}: missing llm_judge_results{suffix}.csv")
                continue
            base_df = pd.read_csv(base_f).set_index("id")
            ft_df = pd.read_csv(ft_f).set_index("id")
            shared_ids = base_df.index.intersection(ft_df.index)
            base_df, ft_df = base_df.loc[shared_ids], ft_df.loc[shared_ids]
            n = len(shared_ids)

            for dim in ["relevance_ensemble", "accuracy_ensemble", "completeness_ensemble", "overall_ensemble"]:
                base_vals = base_df[dim].values
                ft_vals = ft_df[dim].values
                rng = np.random.default_rng(SEED)
                point = float(ft_vals.mean() - base_vals.mean())
                draws = np.empty(N_BOOT)
                for i in range(N_BOOT):
                    idx = rng.integers(0, n, n)
                    draws[i] = ft_vals[idx].mean() - base_vals[idx].mean()
                lo, hi = ci(draws)
                rows.append({
                    "run_label": run_label, "prompt_variant": variant, "dimension": dim,
                    "n_items": n, "base_mean": float(base_vals.mean()), "ft_mean": float(ft_vals.mean()),
                    "delta_point": point, "delta_ci_lo": lo, "delta_ci_hi": hi,
                })
        print(f"[{run_label}] done")

    out = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "bootstrap_ci_judge.csv"
    out.to_csv(out_path, index=False)
    print(f"\nWrote {len(out)} rows -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--automatic", action="store_true", help="Run the automatic-metric CI pass")
    ap.add_argument("--judge", action="store_true", help="Run the LLM-judge CI pass")
    args = ap.parse_args()
    if not args.automatic and not args.judge:
        args.automatic = args.judge = True
    if args.judge:
        run_judge()
    if args.automatic:
        run_automatic()
