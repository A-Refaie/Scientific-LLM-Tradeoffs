#!/usr/bin/env python3
"""
Task A13: analyze completed human-eval rating sheets from both
build_human_eval_sample.py (domain 1: response quality, pairwise) and
build_human_eval_sample_qapair.py (domain 2: QA-pair training-data quality,
chunk-grounded).

Built ahead of any actual ratings landing so it's ready the moment raters return
sheets - safe to run at any point, including with all sheets still blank (reports
"0 rated" rather than erroring). Re-run after each batch of returned sheets.

Rates all 4 axes the domain-1 judge scores (relevance, accuracy, completeness,
overall) and 4 of the domain-2 judge's 9 axes (question specificity, answer
specificity, technical correctness, electrochemistry relevance), per user
instruction (2026-08-25) to mirror the judge's own criteria rather than
collapsing straight to a holistic call.

Domain 1 is rated on a 0-10 slider per axis (10 = strongly prefer A, 0 = strongly
prefer B, 5 = tie - 2026-08-25, replaced the original A/B/Tie buttons per user
instruction, so the human score is continuous and directly comparable to the
judge ensemble's own continuous per-axis delta, not just sign-comparable).
Outputs, per axis (relevance/accuracy/completeness/overall):
  - Calibration IRR (mean within-item SD across raters + mean pairwise Spearman
    correlation) on the calibration items - the IRR signal CRITICAL_REVIEW.md
    flagged as missing, adapted for a continuous rather than nominal scale.
  - Spearman correlation between the human's signed lean (fine-tuned minus base,
    -5..+5) and the judge ensemble's own per-axis delta - the actual tie-breaker
    computation for CRITICAL_REVIEW.md's M2 (on the "overall" axis; the other 3
    are diagnostic - do humans and the judge disagree on accuracy specifically,
    or only on style/completeness?).

Domain 2 outputs (chunks can have 2 or 3+ raters - raters_per_chunk is split as
evenly as possible across a fixed n_chunks, e.g. 8 raters / 3 chunks -> [3, 3, 2] -
2026-08-25 - so stats are pooled across every within-item rater PAIR rather than
assuming exactly 2 raters/item):
  - Cohen's kappa (nominal: 5-tier decision) pooled across all within-item rater
    pairs.
  - Human-vs-ensemble decision-tier agreement (confusion matrix + accuracy).
  - For overall_quality_1_5 and each of the 4 rated sub-axes: multiply-rated-item
    agreement (exact-match rate + mean absolute difference, pooled across
    within-item rater pairs) and Spearman correlation against the judge
    ensemble's own score for that axis.

Usage:
    python analyze_human_eval.py
        [--domain1_dir Output/llm_judge_results/human_eval]
        [--domain2_dir Output/qa_pair_judge_results/human_eval]
        [--n_raters 8]
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_rater_sheets(out_dir, filename_pattern, n_raters):
    frames = []
    for r in range(1, n_raters + 1):
        f = out_dir / filename_pattern.format(r=r)
        if not f.exists():
            print(f"  [WARN] missing sheet: {f}")
            continue
        df = pd.read_csv(f)
        df["rater"] = r
        frames.append(df)
    if not frames:
        raise SystemExit(f"No rater sheets found under {out_dir}")
    return pd.concat(frames, ignore_index=True)


D1_AXES = {"relevance": "relevance_pref", "accuracy": "accuracy_pref",
           "completeness": "completeness_pref", "overall": "preferred_answer"}

# Each axis is rated on a 0-10 slider: 10 = strongly prefer A, 0 = strongly prefer B,
# 5 = tie/no preference (2026-08-25, replaced the original A/B/Tie buttons per user
# instruction, so the human score is continuous and directly comparable - not just
# sign-comparable - to the judge ensemble's own continuous per-axis delta).


def analyze_axis_d1(merged, axis, pref_col, n_raters):
    print(f"\n--- axis: {axis} ({pref_col}) ---")
    sub = merged.copy()
    sub[pref_col] = pd.to_numeric(sub[pref_col], errors="coerce")
    sub = sub[sub[pref_col].notna()]
    if sub.empty:
        print("  No ratings yet on this axis.")
        return

    # human_delta_ft_minus_base: positive = human leaned toward the fine-tuned side,
    # on the same -5..+5 scale as (value-5), sign-aligned with the judge's own delta.
    a_minus_b = sub[pref_col] - 5
    ft_is_a = sub["a_is"] == "fine_tuned"
    sub["human_delta_ft_minus_base"] = np.where(ft_is_a, a_minus_b, -a_minus_b)

    # --- Calibration IRR: mean per-item SD across raters + mean pairwise correlation ---
    calib = sub[sub["is_calibration"]]
    if not calib.empty:
        pivot = calib.pivot_table(index="sample_id", columns="rater", values=pref_col, aggfunc="first")
        # pivot_table only creates columns for raters actually present in `calib` (which
        # is already filtered to non-null pref_col) - reindex to the full rater roster so
        # dropna(how="any") below correctly requires ALL n_raters, not just whichever
        # raters happen to have submitted so far (verified bug: with 1/8 raters submitted,
        # pivot had exactly 1 column, dropna(how="any") was vacuously true for every row,
        # and reported "9/9 items with all 8 raters in" with a meaningless SD=nan).
        pivot = pivot.reindex(columns=range(1, n_raters + 1))
        full = pivot.dropna(axis=0, how="any")
        if len(full) >= 2:
            mean_sd = full.std(axis=1, ddof=1).mean()
            corrs = []
            for r1, r2 in combinations(pivot.columns, 2):
                pair = pivot[[r1, r2]].dropna()
                if len(pair) >= 3 and pair[r1].nunique() > 1 and pair[r2].nunique() > 1:
                    rho, _ = spearmanr(pair[r1], pair[r2])
                    corrs.append(rho)
            corr_str = f"mean pairwise Spearman rho={np.mean(corrs):.3f} (n={len(corrs)} rater pairs)" \
                if corrs else "not enough variance for pairwise correlation"
            print(f"  Calibration IRR ({len(full)}/{len(pivot)} items with all {n_raters} "
                  f"raters in): mean within-item SD={mean_sd:.2f} (0-10 scale, lower=more "
                  f"agreement)  |  {corr_str}")
        else:
            print(f"  Calibration IRR: not enough fully-rated calibration items yet "
                  f"({len(full)}/{len(pivot)} have all {n_raters} raters).")
    else:
        print("  No calibration items rated yet on this axis.")

    # --- Correlation with the judge's own delta (the actual point of the slider) ---
    delta_col = f"{axis}_delta_ft_minus_base"
    n = len(sub)
    n_lean_ft = (sub["human_delta_ft_minus_base"] > 0).sum()
    n_lean_base = (sub["human_delta_ft_minus_base"] < 0).sum()
    n_neutral = (sub["human_delta_ft_minus_base"] == 0).sum()
    print(f"  Human lean: fine-tuned {n_lean_ft}/{n} ({n_lean_ft / n:.1%}), "
          f"base {n_lean_base}/{n} ({n_lean_base / n:.1%}), "
          f"neutral(=5) {n_neutral}/{n} ({n_neutral / n:.1%})")
    if delta_col in sub.columns:
        valid = sub.dropna(subset=[delta_col])
        if len(valid) >= 3 and valid["human_delta_ft_minus_base"].nunique() > 1:
            rho, p = spearmanr(valid["human_delta_ft_minus_base"], valid[delta_col])
            print(f"  Correlation with judge's own {axis} delta: rho={rho:.3f}, p={p:.3f} "
                  f"(n={len(valid)}) — this is the actual human-vs-judge tie-breaker signal.")
        else:
            print("  Not enough rated/varied items yet for a correlation with the judge's delta.")
        judge_says_ft_worse = (valid[delta_col] < 0).mean() if len(valid) else float("nan")
        if len(valid):
            print(f"    (for reference, the LLM judge ensemble's own {axis} delta scored "
                  f"fine-tuned lower on {judge_says_ft_worse:.1%} of these same items)")

    if axis == "overall":
        print("  By config (mean human delta, fine-tuned minus base, -5..+5):")
        for label, grp in sub.groupby("run_label"):
            print(f"    {label:30s} mean={grp['human_delta_ft_minus_base'].mean():+.2f} (n={len(grp)})")


def analyze_domain1(domain1_dir, n_raters):
    print("\n" + "=" * 70)
    print("DOMAIN 1 — response quality (pairwise base vs. fine-tuned)")
    print("=" * 70)

    master = pd.read_csv(domain1_dir / "human_eval_answer_key_master.csv")
    ratings = load_rater_sheets(domain1_dir, "rater_{r}_sheet.csv", n_raters)

    rated = ratings[pd.to_numeric(ratings["preferred_answer"], errors="coerce").notna()]
    n_total_slots = len(ratings)
    print(f"\nCompletion (gated on the 'overall' axis): {len(rated)}/{n_total_slots} "
          f"rating slots filled.")
    if rated.empty:
        print("No ratings yet — nothing further to compute.")
        return

    delta_cols = [f"{ax}_delta_ft_minus_base" for ax in D1_AXES]
    merged = ratings.merge(
        master[["sample_id", "run_label", "a_is", "b_is", "is_calibration"] + delta_cols],
        on="sample_id", how="left")

    for axis, pref_col in D1_AXES.items():
        analyze_axis_d1(merged, axis, pref_col, n_raters)


# human column -> (label, matching ensemble reference column in the master key)
D2_SCORE_AXES = {
    "overall_quality_1_5": ("overall quality", "ensemble_total_score"),
    "question_specificity_1_5": ("question specificity", "ensemble_question_specificity"),
    "answer_specificity_1_5": ("answer specificity", "ensemble_answer_specificity"),
    "technical_correctness_1_5": ("technical correctness", "ensemble_technical_correctness"),
    "electrochem_relevance_1_5": ("electrochemistry relevance", "ensemble_electrochem_relevance"),
}


def analyze_domain2(domain2_dir, n_raters):
    print("\n" + "=" * 70)
    print("DOMAIN 2 — QA-pair training-data quality (chunk-grounded)")
    print("=" * 70)

    master = pd.read_csv(domain2_dir / "human_eval_qapair_answer_key_master.csv")
    ratings = load_rater_sheets(domain2_dir, "rater_{r}_chunk_sheet.csv", n_raters)

    rated = ratings[ratings["decision_tier"].notna() & (ratings["decision_tier"] != "")]
    print(f"\nCompletion (gated on decision_tier): {len(rated)}/{len(ratings)} "
          f"rating slots filled.")
    if rated.empty:
        print("No ratings yet — nothing further to compute.")
        return

    ensemble_cols = ["sample_id", "chunk_id", "ensemble_decision"] + [
        col for _, col in D2_SCORE_AXES.values()]
    merged = rated.merge(master[ensemble_cols], on="sample_id", how="left")

    # --- Cohen's kappa, pooled across all within-item rater pairs ---
    # Chunks can now have >2 raters (raters_per_chunk is split as evenly as possible
    # across a fixed n_chunks, e.g. 8 raters / 3 chunks -> [3, 3, 2] - 2026-08-25), so
    # an item can have 2 or 3+ raters. Rather than a single n-rater statistic (which
    # needs a constant n across items), pool every within-item rater PAIR - (rater_i,
    # rater_j) for every combination of raters who rated that item - into one Cohen's
    # kappa computation. Reduces to the original 2-rater case when every item has
    # exactly 2 raters.
    kappa_a, kappa_b, n_multiply_rated = [], [], 0
    for sample_id, grp in merged.groupby("sample_id"):
        tiers = grp["decision_tier"].tolist()
        if len(tiers) >= 2:
            n_multiply_rated += 1
            for i, j in combinations(range(len(tiers)), 2):
                kappa_a.append(tiers[i])
                kappa_b.append(tiers[j])
    if len(kappa_a) >= 2:
        kappa = cohen_kappa_score(kappa_a, kappa_b)
        print(f"\nCohen's kappa (decision tier, pooled across {len(kappa_a)} within-item "
              f"rater pairs from {n_multiply_rated} multiply-rated items): {kappa:.3f}")
    else:
        print(f"\nCohen's kappa: not enough multiply-rated items yet "
              f"({n_multiply_rated} so far).")

    # --- Human vs. ensemble decision-tier agreement ---
    agree = (merged["decision_tier"] == merged["ensemble_decision"]).mean()
    print(f"\nHuman-vs-ensemble decision-tier agreement: {agree:.1%} "
          f"({(merged['decision_tier'] == merged['ensemble_decision']).sum()}/{len(merged)})")
    print("\nConfusion matrix (rows=human, cols=ensemble):")
    print(pd.crosstab(merged["decision_tier"], merged["ensemble_decision"]).to_string())

    # --- Per-axis: doubly-rated inter-rater agreement + human-vs-ensemble correlation ---
    print("\nPer-axis (overall quality + the 4 rated rubric sub-axes):")
    for human_col, (label, ensemble_col) in D2_SCORE_AXES.items():
        scored = merged[merged[human_col].notna()].copy()
        if scored.empty:
            print(f"  {label:26s} no ratings yet")
            continue
        scored[human_col] = pd.to_numeric(scored[human_col], errors="coerce")

        # Multiply-rated agreement, pooled across all within-item rater pairs (chunks
        # can have 2 or 3+ raters - see the Cohen's kappa section above).
        diffs, exact = [], 0
        for sample_id, grp in scored.groupby("sample_id"):
            vals = grp[human_col].tolist()
            for v1, v2 in combinations(vals, 2):
                diffs.append(abs(v1 - v2))
                exact += int(v1 == v2)
        irr_str = (f"exact match {exact}/{len(diffs)} ({exact / len(diffs):.0%}), "
                   f"mean |diff| {np.mean(diffs):.2f}" if diffs else "not enough multiply-rated items yet")

        corr_str = "not enough scored items for a correlation"
        valid = scored.dropna(subset=[ensemble_col])
        if len(valid) >= 3:
            rho, p = spearmanr(valid[human_col], valid[ensemble_col])
            corr_str = f"rho={rho:.3f}, p={p:.3f} (n={len(valid)}) vs. {ensemble_col}"
        print(f"  {label:26s} IRR: {irr_str}  |  corr: {corr_str}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain1_dir", type=str,
                     default=str(REPO_ROOT / "Output" / "llm_judge_results" / "human_eval"))
    ap.add_argument("--domain2_dir", type=str,
                     default=str(REPO_ROOT / "Output" / "qa_pair_judge_results" / "human_eval"))
    ap.add_argument("--n_raters", type=int, default=12,
                     help="Used for both domains unless overridden individually - split into "
                          "--n_raters_d1/--n_raters_d2 2026-09-03 because the two domains can "
                          "legitimately have different counts mid-rollout (e.g. domain 2 already "
                          "scaled to N while domain 1 is blocked on stale judge inputs).")
    ap.add_argument("--n_raters_d1", type=int, default=None)
    ap.add_argument("--n_raters_d2", type=int, default=None)
    args = ap.parse_args()

    analyze_domain1(Path(args.domain1_dir), args.n_raters_d1 or args.n_raters)
    analyze_domain2(Path(args.domain2_dir), args.n_raters_d2 or args.n_raters)


if __name__ == "__main__":
    main()
