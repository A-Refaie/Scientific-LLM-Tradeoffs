#!/usr/bin/env python3
"""
Task A13: build blind, randomized, multi-rater human-rating sheets to get a non-LLM
signal on whether A2's fine-tuned-scores-lower judge finding replicates.

Scaled up (2026-08-25) from the original single 48-item sheet to a 6-rater design with
a shared calibration set (for inter-rater reliability) plus a larger, score-range-
stratified coverage set (by design: cover the judge's full observed
score-gap variance, not just typical items, and use >=6 raters within ~1.5h/rater).

For each of the 12 core (non-outlier) checkpoint pairs, uses each config's own
llm_judge_results.csv (both base and fine-tuned sides) to compute per-item
Delta-overall = FT overall_ensemble - base overall_ensemble, bins it into terciles
per config, and samples calibration + coverage items proportionally across
(config x Delta-tercile) strata via scripts/_rater_assignment.py. Presents
(question, reference, Answer A, Answer B) with base/fine-tuned identity randomly
assigned to A/B per item and NOT shown to the rater.

Rates all 4 axes the LLM judge itself scores (relevance, accuracy, completeness, overall -
2026-08-25, by design to mirror the judge's own criteria rather than collapsing
to a single holistic call), each as a blind 0-10 slider (10 = strongly prefer A, 0 =
strongly prefer B, 5 = tie - also 2026-08-25, replacing an initial A/B/Tie design so the
human score is continuous and directly comparable to the judge's own continuous delta).

Outputs, per rater (1..N_RATERS):
  human_eval/rater_<n>_sheet.csv        - give to that rater only: sample_id, question,
                                           reference, answer_a, answer_b, and blank columns
                                           to fill in (relevance_pref/accuracy_pref/
                                           completeness_pref/preferred_answer: each 0-10,
                                           confidence_1_5, notes). preferred_answer is the
                                           "overall" axis, matching the judge's own 4th
                                           criterion alongside relevance/accuracy/completeness.
Plus one combined (keep separate; never give to raters):
  human_eval/human_eval_answer_key_master.csv - sample_id, run_label, item_id, a_is/b_is,
                                           {relevance,accuracy,completeness,overall}_delta_
                                           ft_minus_base, tercile (on the overall delta),
                                           is_calibration, rater_ids

Usage:
    python build_human_eval_sample.py [--n_raters 6] [--calibration_n 15]
                                       [--coverage_per_rater 10] [--seed 42]
                                       [--out_dir Output/llm_judge_results/human_eval]
"""
import argparse
import random
from pathlib import Path

import pandas as pd

from _rater_assignment import assign_raters

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTLIER_LABELS = {"llama31_8b_balanced", "llama31_8b_safe", "qwen25_7b_balanced",
                   "qwen25_7b_safe", "qwen25_32b"}


def bin_terciles(series):
    """Bin a numeric series into 3 roughly-equal-count groups (low/mid/high), robust
    to few unique values (falls back to a single bin if qcut can't split it)."""
    try:
        return pd.qcut(series, 3, labels=["low", "mid", "high"], duplicates="drop")
    except ValueError:
        return pd.Series(["mid"] * len(series), index=series.index)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=str,
                     default=str(REPO_ROOT / "Output" / "llm_judge_results" / "judge_manifest.csv"))
    ap.add_argument("--n_raters", type=int, default=8)
    ap.add_argument("--calibration_n", type=int, default=15,
                     help="Items every rater rates in common (enables IRR stats)")
    ap.add_argument("--coverage_per_rater", type=int, default=10,
                     help="Additional items each rater rates (drawn from --coverage_pool_size, "
                          "with overlap across raters once demand exceeds the pool)")
    ap.add_argument("--coverage_pool_size", type=int, default=60,
                     help="Total distinct coverage items, independent of --n_raters - fixed at "
                          "the original 6-rater design's size (6x10) so scaling up raters adds "
                          "overlap on the same pool rather than pulling in new items")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=str,
                     default=str(REPO_ROOT / "Output" / "llm_judge_results" / "human_eval"))
    ap.add_argument("--force", action="store_true",
                     help="Proceed even if existing rater sheets have real ratings that would "
                          "be overwritten (see the check right before the write loop). Only "
                          "pass this after confirming those ratings are re-importable from "
                          "their original source file. (Added 2026-09-03 after the qapair "
                          "sibling script actually did this to a completed rater's data.)")
    ap.add_argument("--pin_rater", type=int, default=None,
                     help="2026-09-03: 1-indexed rater number whose COVERAGE items must stay "
                          "exactly the same set across a re-run that changes --n_raters (e.g. "
                          "scaling raters up/down). Unlike domain 2's chunk-based lock, this "
                          "rater's specific pool items aren't guaranteed stable by construction "
                          "- the two-pass assignment algorithm's output for a given rater "
                          "depends on n_raters, confirmed directly. Use with --pin_from_master "
                          "(the master key from BEFORE this run) to override this rater's "
                          "coverage list with their previous one after the normal assignment "
                          "runs, rather than trusting the algorithm to reproduce it.")
    ap.add_argument("--pin_from_master", type=str, default=None,
                     help="Path to a prior human_eval_answer_key_master.csv to read --pin_rater's "
                          "existing coverage items (run_label + item_id) from.")
    ap.add_argument("--pin_calibration_from_master", type=str, default=None,
                     help="2026-09-07: path to a prior human_eval_answer_key_master.csv whose "
                          "calibration set should be reused as-is (for whichever of its items "
                          "are still eligible - a fresh selection tops up any that aren't). "
                          "Calibration is shared across every rater, so unlike --pin_rater this "
                          "isn't about one rater's already-submitted work: it's needed because "
                          "changing the eligible item universe at all (e.g. adding a new config) "
                          "reshuffles the calibration selection for EVERY stratum via a shared "
                          "RNG sequence, even strata whose own underlying data didn't change - "
                          "confirmed directly, not assumed (see _rater_assignment.py's docstring "
                          "for the full account). Independent of --pin_rater; use both together "
                          "when a specific rater's coverage also needs preserving.")
    args = ap.parse_args()

    manifest = pd.read_csv(args.manifest)
    manifest = manifest[~manifest["run_label"].isin(OUTLIER_LABELS)]

    base_by_label = {r["run_label"]: r for _, r in manifest[~manifest["fine_tuned"]].iterrows()}
    ft_by_label = {r["run_label"]: r for _, r in manifest[manifest["fine_tuned"]].iterrows()}
    labels = sorted(set(base_by_label) & set(ft_by_label))

    AXES = ["relevance", "accuracy", "completeness", "overall"]
    score_cols = [f"{ax}_ensemble" for ax in AXES]

    item_info = {}            # composite_key -> dict(label, item_id, question, reference, base_pred, ft_pred, deltas per axis)
    item_ids_by_stratum = {}  # (label, tercile) -> list[composite_key]

    for label in labels:
        base_row = base_by_label[label]
        ft_row = ft_by_label[label]
        base_pred_path = Path(base_row["resolved_path"])
        ft_pred_path = Path(ft_row["resolved_path"])
        base_results_path = base_pred_path.parent / "llm_judge_results.csv"
        ft_results_path = ft_pred_path.parent / "llm_judge_results.csv"

        if not all(p.exists() for p in
                   [base_pred_path, ft_pred_path, base_results_path, ft_results_path]):
            print(f"  [SKIP] {label}: missing input file(s)")
            continue

        base_df = pd.read_csv(base_pred_path)[["id", "question", "reference", "prediction"]]
        ft_df = pd.read_csv(ft_pred_path)[["id", "prediction"]]
        base_scores = pd.read_csv(base_results_path)[["id"] + score_cols]
        ft_scores = pd.read_csv(ft_results_path)[["id"] + score_cols]

        # id PRESENCE alone isn't enough - a row can exist with a null prediction (a real
        # generation failure, not hypothetical: confirmed 2026-09-07, qwen3_8b's base side
        # has a genuine NaN prediction for one item that otherwise had valid judge scores,
        # which would have embedded literal NaN into the sample's exported JSON/CSV and
        # broken the web app's JSON.parse outright - caught by the jsdom smoke test, not by
        # this filter, which didn't exist yet). Drop rows with a blank prediction on either
        # side before intersecting.
        base_df = base_df.dropna(subset=["prediction", "question", "reference"])
        ft_df = ft_df.dropna(subset=["prediction"])

        common_ids = (set(base_df["id"]) & set(ft_df["id"])
                      & set(base_scores["id"]) & set(ft_scores["id"]))
        if not common_ids:
            print(f"  [SKIP] {label}: no items with both valid predictions and judge scores")
            continue

        base_indexed = base_df.set_index("id")
        ft_indexed = ft_df.set_index("id")
        base_score_indexed = base_scores.set_index("id")
        ft_score_indexed = ft_scores.set_index("id")

        common_ids = sorted(common_ids)
        deltas_by_axis = {
            ax: pd.Series({iid: ft_score_indexed.loc[iid, f"{ax}_ensemble"]
                           - base_score_indexed.loc[iid, f"{ax}_ensemble"] for iid in common_ids})
            for ax in AXES
        }
        tercile = bin_terciles(deltas_by_axis["overall"])

        for item_id in common_ids:
            key = f"{label}::{item_id}"
            item_info[key] = {
                "label": label,
                "item_id": item_id,
                "question": base_indexed.loc[item_id, "question"],
                "reference": base_indexed.loc[item_id, "reference"],
                "base_pred": base_indexed.loc[item_id, "prediction"],
                "ft_pred": ft_indexed.loc[item_id, "prediction"],
                "deltas": {ax: deltas_by_axis[ax].loc[item_id] for ax in AXES},
                "tercile": tercile.loc[item_id],
            }
            stratum = (label, tercile.loc[item_id])
            item_ids_by_stratum.setdefault(stratum, []).append(key)

    if not item_info:
        raise SystemExit("No eligible items found across any config — check manifest paths.")

    pinned_calibration_ids = None
    if args.pin_calibration_from_master:
        prior_calib = pd.read_csv(args.pin_calibration_from_master)
        prior_calib = prior_calib[prior_calib["is_calibration"]]
        pinned_calibration_ids = [f"{r.run_label}::{r.item_id}" for r in prior_calib.itertuples()]

    # Resolve --pin_rater's valid keys BEFORE calling assign_raters, so they can be
    # reserved from the pool up front - otherwise the calibration top-up or the general
    # coverage selection can independently pick the same item this rater is about to be
    # pinned to, only visible afterward as a same-item-two-sample_ids collision (confirmed
    # 2026-09-08: exactly this happened once calibration_n grew large enough to need a
    # top-up draw that collided with an existing rater pin).
    valid_pinned, stale_pinned, pinned_keys = [], [], []
    if args.pin_rater:
        if not args.pin_from_master:
            raise SystemExit("--pin_rater requires --pin_from_master (the prior master key).")
        prior = pd.read_csv(args.pin_from_master)
        prior_mask = (prior["rater_ids"].apply(lambda s: str(args.pin_rater) in str(s).split(","))
                      & ~prior["is_calibration"])
        pinned_keys = [f"{r.run_label}::{r.item_id}" for r in prior[prior_mask].itertuples()]
        valid_pinned = [k for k in pinned_keys if k in item_info]
        stale_pinned = [k for k in pinned_keys if k not in item_info]

    calibration_keys, rater_coverage = assign_raters(
        item_ids_by_stratum, args.n_raters, args.calibration_n, args.coverage_per_rater,
        args.seed, coverage_pool_size=args.coverage_pool_size,
        pinned_calibration_ids=pinned_calibration_ids, reserved_ids=valid_pinned)

    if pinned_calibration_ids is not None:
        n_carried = len(set(pinned_calibration_ids) & set(calibration_keys))
        print(f"  Pinned calibration set: {n_carried}/{len(pinned_calibration_ids)} prior "
              f"calibration items still eligible and carried over"
              + (f", {len(calibration_keys) - n_carried} fresh backfilled"
                 if n_carried < len(calibration_keys) else "") + ".")

    if args.pin_rater:
        if stale_pinned:
            # A prior item can stop being eligible when its config gets rejudged with a
            # different random item sample (or, worse, a shrunken base/FT id overlap) -
            # confirmed 2026-09-07: 3 of rater 4's 10 items fell out of eligibility this way
            # (qwen25_14b_balanced/safe drew a different 200-item sample after rejudging;
            # mistral_nemo_12b_safe's overlap collapsed to 4 items after its FT side was
            # rejudged against a base side that's always been a separate, smaller 100-item
            # local benchmark). By design: don't force-keep a now-stale item just
            # to preserve pin count (this task's whole point is moving off stale checkpoints)
            # - drop it and top the rater back up to a full coverage_per_rater from whatever
            # the fresh assignment already gave them (a validly-drawn set from the current
            # pool), so the rater ends up with (still-valid old items) + (fresh new ones)
            # rather than fewer items than everyone else.
            print(f"  [WARN] --pin_rater {args.pin_rater}: {len(stale_pinned)} prior items no "
                  f"longer eligible, dropped: {stale_pinned}")
            need = len(pinned_keys) - len(valid_pinned)
            fresh_assigned = rater_coverage.get(args.pin_rater - 1, [])
            replacements = [k for k in fresh_assigned if k not in valid_pinned][:need]
            if len(replacements) < need:
                all_pool_keys = [k for keys in item_ids_by_stratum.values() for k in keys]
                excluded = set(valid_pinned) | set(replacements) | set(calibration_keys)
                extra = [k for k in all_pool_keys if k not in excluded]
                replacements += extra[:need - len(replacements)]
            print(f"  Backfilled with {len(replacements)} fresh item(s) from the current pool: "
                  f"{replacements}")
            pinned_keys = valid_pinned + replacements
        rater_coverage[args.pin_rater - 1] = pinned_keys
        print(f"  Pinned rater {args.pin_rater} to {len(pinned_keys)} coverage items "
              f"({len(valid_pinned)} carried over from {args.pin_from_master}, "
              f"{len(pinned_keys) - len(valid_pinned)} fresh) - overriding the algorithm's "
              f"fresh assignment for this rater only.")

    rng = random.Random(args.seed)
    master_rows = []
    rater_rows = {r: [] for r in range(args.n_raters)}
    sample_idx = 0

    def make_sample(key, rater_ids, is_calibration):
        nonlocal sample_idx
        info = item_info[key]
        sample_idx += 1
        sample_id = f"S{sample_idx:04d}"

        if rng.random() < 0.5:
            answer_a, answer_b = info["base_pred"], info["ft_pred"]
            a_is, b_is = "base", "fine_tuned"
        else:
            answer_a, answer_b = info["ft_pred"], info["base_pred"]
            a_is, b_is = "fine_tuned", "base"

        row = {
            "sample_id": sample_id,
            "question": info["question"],
            "reference": info["reference"],
            "answer_a": answer_a,
            "answer_b": answer_b,
            "relevance_pref": "",
            "accuracy_pref": "",
            "completeness_pref": "",
            "preferred_answer": "",
            "confidence_1_5": "",
            "notes": "",
        }
        for r in rater_ids:
            rater_rows[r].append(row)

        master_row = {
            "sample_id": sample_id,
            "run_label": info["label"],
            "item_id": info["item_id"],
            "a_is": a_is,
            "b_is": b_is,
            "tercile": info["tercile"],
            "is_calibration": is_calibration,
            "rater_ids": ",".join(str(r + 1) for r in rater_ids),
        }
        for ax, d in info["deltas"].items():
            master_row[f"{ax}_delta_ft_minus_base"] = d
        master_rows.append(master_row)

    # Coverage items can now be drawn by more than one rater (coverage_pool_size is
    # fixed independent of n_raters - see _rater_assignment.py), so invert rater ->
    # keys into key -> raters first: an overlapping item must get exactly ONE
    # sample_id/A-B randomization shared by everyone who drew it, the same way
    # calibration items already work, not a separate re-randomized row per rater.
    key_to_raters = {}
    for r, keys in rater_coverage.items():
        for key in keys:
            key_to_raters.setdefault(key, []).append(r)

    for key in calibration_keys:
        make_sample(key, list(range(args.n_raters)), True)
    for key, raters in key_to_raters.items():
        make_sample(key, raters, False)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Regenerating unconditionally overwrites every rater_<n>_sheet.csv with a blank
    # template, discarding any ratings already collected there. Refuse by default if any
    # existing sheet has real ratings; --force to proceed anyway (e.g. after confirming you
    # can re-import from the rater's original returned file).
    already_rated = []
    for r in range(args.n_raters):
        existing_path = out_dir / f"rater_{r + 1}_sheet.csv"
        if existing_path.exists():
            existing = pd.read_csv(existing_path)
            if "preferred_answer" in existing.columns and existing["preferred_answer"].notna().any():
                already_rated.append((r + 1, int(existing["preferred_answer"].notna().sum()), len(existing)))
    if already_rated and not args.force:
        details = "; ".join(f"rater {r} ({n}/{total} rated)" for r, n, total in already_rated)
        raise SystemExit(
            f"Refusing to overwrite - these sheets have existing ratings: {details}.\n"
            f"Regenerating will blank them out. Either confirm you can re-import their "
            f"ratings afterward with import_human_eval_responses.py (from each rater's "
            f"original returned file) and pass --force, or stop here.")

    for r in range(args.n_raters):
        rows = list(rater_rows[r])
        rng.shuffle(rows)
        pd.DataFrame(rows).to_csv(out_dir / f"rater_{r + 1}_sheet.csv", index=False)

    pd.DataFrame(master_rows).to_csv(out_dir / "human_eval_answer_key_master.csv", index=False)

    n_slots = sum(len(v) for v in rater_coverage.values())
    print(f"\nDomain 1 (response-quality) sample built: "
          f"{len(calibration_keys) + len(key_to_raters)} unique items "
          f"({len(calibration_keys)} calibration x {args.n_raters} raters + "
          f"{len(key_to_raters)} coverage items drawn from a {args.coverage_pool_size}-item "
          f"pool, {n_slots} rating slots total, mean "
          f"{n_slots / len(key_to_raters):.1f}x overlap) across {len(labels)} configs.")
    print(f"  Rater sheets (give one each, blind):  {out_dir}/rater_<1..{args.n_raters}>_sheet.csv")
    print(f"  Answer key (keep separate!):          {out_dir}/human_eval_answer_key_master.csv")


if __name__ == "__main__":
    main()
