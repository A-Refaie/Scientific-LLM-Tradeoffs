#!/usr/bin/env python3
"""
Task A13 (domain 2): chunk-grounded human-rating sheets for the B6 QA-pair
training-data-quality judge, extending A13's human-eval coverage to a second
LLM-judge use-case (2026-08-25) that A13's original
response-quality-only sample never touched.

Unlike domain 1 (pairwise response comparison), this judge scores individual
generated QA training pairs on a 9-category rubric, grounded in the source text
chunk they came from (Output/qa_pair_judge_results/qa_pair_judge_items.csv).
Chunks are large (measured: median ~7,600 words) and a chunk's QA-pair count
varies a lot (median 15, some 100+), so full-scale/full-chunk human replication
isn't feasible in a bounded rater session. Design:

  - Sample size decision, not the item's judged content: rank chunks by their own
    mean ensemble total_score and take one chunk each from the low/mid/high
    terciles (3 chunks total) so the sample spans the judge's real score-range
    variance rather than 3 arbitrary similar chunks.
  - Each chunk is shown, full and untruncated, to >=2 of the N_RATERS raters, split
    as evenly as possible across N_CHUNKS (e.g. 8 raters / 3 chunks -> [3, 3, 2]).
    N_CHUNKS is fixed independent of N_RATERS (2026-08-25, by design:
    scaling up raters should add overlap on the same chunks, not pull in new ones).
  - Each rater judges up to MAX_QA_PER_CHUNK of that chunk's QA pairs, itself
    stratified across the chunk's own total_score range (not just decision-tier
    label) so the within-chunk subset isn't dominated by the CORE_TRAIN majority.

**2026-09-03 extension** (feeding MANUSCRIPT_FLOW_STATUS.md's
Phase 1 three-way comparison): the original tercile split above pools chunk-mean scores
ACROSS ALL SNAPSHOTS, so which snapshot(s) end up covered is incidental to wherever the
global tercile boundaries land - confirmed directly, the 3 original chunks landed entirely
in `FT_ready_v2_6758248`/`FT_ready_v2_6766915`, leaving `FT_ready_v2_6787267` (and
`FT_ready_v2_6775865`) uncovered. `--extend_snapshot <snapshot>` adds 3 MORE chunks (making
6 total) from THAT SNAPSHOT'S OWN low/mid/high tercile specifically, appended after the
original 3 - same per-tercile methodology, just scoped to guarantee that snapshot gets
covered rather than leaving it to chance. Appending (not rebuilding) keeps the original 3
chunks' selection, item subsampling, and sample_id numbering byte-for-byte identical run to
run (verified: reproducible from the same seed), which matters because a rater can have
already submitted real ratings against those sample_ids before this extension runs - use
--lock_rater_to_first_chunk to keep that rater's assignment stable across the extension too
(see that flag's help text).

Rater task per QA pair: 4 of the judge's 9 rubric axes, individually (2026-08-25,
by design) - question specificity, answer specificity, technical
correctness, and electrochemistry relevance, each rated 1-5 - plus the existing
holistic overall quality (1-5) + a decision-tier pick, blind to the judge
ensemble's own tier + confidence (1-5) + optional notes. The other 5 rubric axes
(fine-tuning behavior value, hallucination resistance, evidence-awareness,
assistant usefulness, style) are left out per that same instruction.

Outputs, per rater (1..N_RATERS):
  human_eval/rater_<n>_chunk_sheet.csv - give to that rater only: chunk_id,
    chunk_text (same on every row - read once), sample_id, question, answer, and
    blank columns to fill in (question_specificity_1_5, answer_specificity_1_5,
    technical_correctness_1_5, electrochem_relevance_1_5, overall_quality_1_5,
    decision_tier, confidence_1_5, notes)
Plus one combined (keep separate; never give to raters):
  human_eval/human_eval_qapair_answer_key_master.csv - sample_id, chunk_id,
    snapshot, item_id, ensemble_decision, ensemble_total_score,
    ensemble_question_specificity, ensemble_answer_specificity,
    ensemble_technical_correctness, ensemble_electrochem_relevance,
    score_tercile_in_chunk, rater_ids

Usage:
    python build_human_eval_sample_qapair.py [--n_raters 8] [--n_chunks 3]
        [--max_qa_per_chunk 8] [--seed 42]
        [--items_csv Output/qa_pair_judge_results/qa_pair_judge_items.csv]
        [--out_dir Output/qa_pair_judge_results/human_eval]
"""
import argparse
import random
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent

RUBRIC_AXES = {
    "question_specificity": "score_question_specificity_and_prompt_quality",
    "answer_specificity": "score_answer_specificity",
    "technical_correctness": "score_technical_correctness_and_precision",
    "electrochem_relevance": "score_electrochemistry_relevance",
}

USECOLS = (["id", "article_id", "doi", "title", "question", "answer",
            "decision", "total_score", "_snapshot", "_chunk_stem"]
           + list(RUBRIC_AXES.values()))


def find_chunk_text(snapshot, chunk_stem):
    """Locate the raw chunk text file for a (snapshot, chunk_stem) pair. Snapshot
    labels are like 'FT_ready_v2_6787267' / 'FT_ready_v2_v4'; the actual hpc_results
    directory carries the same numeric/v4 suffix with a different prefix."""
    suffix = snapshot.split("_")[-1]
    candidates = [d for d in (REPO_ROOT / "hpc_results").glob("*Synthetic_data_v2*")
                  if d.is_dir() and d.name.endswith(suffix)]
    for cand in candidates:
        f = cand / "output" / "chunks" / f"{chunk_stem}.txt"
        if f.exists():
            return f
    return None


def bin_terciles(series):
    try:
        return pd.qcut(series, 3, labels=["low", "mid", "high"], duplicates="drop")
    except ValueError:
        return pd.Series(["mid"] * len(series), index=series.index)


def distribute_raters(n_raters, n_chunks):
    """Split n_raters into n_chunks groups as evenly as possible (e.g. 8 raters over
    3 chunks -> [3, 3, 2]), so scaling up raters doesn't require n_raters to be an
    exact multiple of n_chunks."""
    base, remainder = divmod(n_raters, n_chunks)
    return [base + 1] * remainder + [base] * (n_chunks - remainder)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items_csv", type=str,
                     default=str(REPO_ROOT / "Output" / "qa_pair_judge_results" /
                                 "qa_pair_judge_items.csv"))
    ap.add_argument("--n_raters", type=int, default=8)
    ap.add_argument("--n_chunks", type=int, default=3,
                     help="Number of chunks from the GLOBAL (all-snapshots-pooled) tercile "
                          "split. Fixed independent of --n_raters (2026-08-25, per user "
                          "instruction: scaling up raters should add overlap on the same "
                          "chunks, not pull in new ones).")
    ap.add_argument("--extend_snapshot", type=str, default=None,
                     help="2026-09-03: add 3 more chunks from THIS snapshot's OWN low/mid/high "
                          "tercile (appended after the --n_chunks global ones), so a specific "
                          "snapshot the global pooling happened to miss is guaranteed coverage. "
                          "E.g. FT_ready_v2_6787267.")
    ap.add_argument("--max_qa_per_chunk", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", type=str,
                     default=str(REPO_ROOT / "Output" / "qa_pair_judge_results" / "human_eval"))
    ap.add_argument("--force", action="store_true",
                     help="Proceed even if existing rater sheets have real ratings that "
                          "would be overwritten (see the check right before the write loop). "
                          "Only pass this after confirming those ratings are re-importable "
                          "from their original source file.")
    ap.add_argument("--lock_rater_to_first_chunk", type=int, default=None,
                     help="2026-09-03: 1-indexed rater number to force into the FIRST selected "
                          "chunk's rater group, regardless of the shuffle - use this when that "
                          "rater has already submitted real ratings against the first chunk in "
                          "a prior run and a re-run (e.g. adding --extend_snapshot) must not "
                          "move them off it. Only meaningful when the first chunk (by seed and "
                          "--n_chunks) is unchanged from that prior run.")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    print("Loading and deduplicating qa_pair_judge_items.csv (this is a large file)...")
    raw = pd.read_csv(args.items_csv, usecols=USECOLS)

    # Per-QA-pair ensemble reference: majority decision, mean total_score across the
    # up to 3 judge-model rows sharing this id (same replicate sample, no re-judging
    # across judges/replicates for the same id).
    def summarize(group):
        first = group.iloc[0]
        decision_mode = group["decision"].mode()
        out = {
            "article_id": first["article_id"], "doi": first["doi"], "title": first["title"],
            "question": first["question"], "answer": first["answer"],
            "_snapshot": first["_snapshot"], "_chunk_stem": first["_chunk_stem"],
            "ensemble_decision": decision_mode.iloc[0] if len(decision_mode) else None,
            "ensemble_total_score": group["total_score"].mean(),
        }
        for axis, col in RUBRIC_AXES.items():
            out[f"ensemble_{axis}"] = group[col].mean()
        return pd.Series(out)

    items = raw.groupby("id", sort=False).apply(summarize, include_groups=False).reset_index()
    items = items.dropna(subset=["ensemble_total_score", "question", "answer"])
    print(f"  {len(items)} unique QA pairs with a valid ensemble score.")

    def pick_chunks_from_pool(pool_items, seed, pool_label):
        """One chunk per low/mid/high tercile of pool_items' own chunk-mean score."""
        chunk_scores = (pool_items.groupby(["_snapshot", "_chunk_stem"])["ensemble_total_score"]
                        .agg(["mean", "count"]).reset_index())
        chunk_scores = chunk_scores[chunk_scores["count"] >= 2]  # need enough QA pairs to be worth a session
        chunk_scores["tercile"] = bin_terciles(chunk_scores["mean"])

        picked = []
        for tier in ["low", "mid", "high"]:
            tier_pool = chunk_scores[chunk_scores["tercile"] == tier]
            # Only keep chunks whose text file we can actually find on disk.
            tier_pool = tier_pool.sample(frac=1, random_state=seed)
            for _, row in tier_pool.iterrows():
                path = find_chunk_text(row["_snapshot"], row["_chunk_stem"])
                if path is not None:
                    picked.append({**row.to_dict(), "chunk_path": path, "score_tier": tier})
                    break
            else:
                print(f"  [WARN] {pool_label}: no chunk with a locatable text file in tercile '{tier}'")
        return picked

    # Original global pool (chunk-mean score computed across ALL snapshots pooled together -
    # which snapshot(s) end up covered is incidental to wherever the tercile boundaries land,
    # not a deliberate per-snapshot choice; confirmed directly, this landed entirely in
    # FT_ready_v2_6758248/FT_ready_v2_6766915).
    selected_chunks = pick_chunks_from_pool(items, args.seed, "global pool")
    if len(selected_chunks) < args.n_chunks:
        raise SystemExit(f"Only found {len(selected_chunks)} usable chunks "
                          f"(need {args.n_chunks}) - check hpc_results/ is synced locally.")
    selected_chunks = selected_chunks[:args.n_chunks]

    # 2026-09-03 extension: 3 more chunks from one specific snapshot's OWN tercile, appended
    # after the global-pool ones (so the original chunks' selection and sample_id numbering
    # stay byte-identical - see module docstring).
    if args.extend_snapshot:
        snapshot_items = items[items["_snapshot"] == args.extend_snapshot]
        if snapshot_items.empty:
            raise SystemExit(f"--extend_snapshot {args.extend_snapshot}: no judged QA pairs "
                              f"found for this snapshot in {args.items_csv}.")
        extra_chunks = pick_chunks_from_pool(snapshot_items, args.seed, args.extend_snapshot)
        if len(extra_chunks) < 3:
            raise SystemExit(f"--extend_snapshot {args.extend_snapshot}: only found "
                              f"{len(extra_chunks)}/3 usable chunks (need one per tercile) - "
                              f"check hpc_results/ is synced locally for this snapshot.")
        selected_chunks += extra_chunks[:3]

    n_chunks_total = len(selected_chunks)
    raters_per_chunk = distribute_raters(args.n_raters, n_chunks_total)
    if min(raters_per_chunk) < 2:
        print(f"  [WARN] {args.n_raters} raters split across {n_chunks_total} chunks gives "
              f"some chunks only 1 rater (no within-chunk IRR possible there): "
              f"{raters_per_chunk} - accepted for this extension (not enough raters to keep "
              f">=2/chunk across all {n_chunks_total}), but flagging rather than proceeding "
              f"silently.")

    rater_order = list(range(args.n_raters))
    rng.shuffle(rater_order)
    if args.lock_rater_to_first_chunk:
        locked_idx = args.lock_rater_to_first_chunk - 1
        pos = rater_order.index(locked_idx)
        rater_order[0], rater_order[pos] = rater_order[pos], rater_order[0]
        print(f"  Locked rater {args.lock_rater_to_first_chunk} into the first chunk's "
              f"rater group (was at shuffle position {pos}, moved to 0).")

    rater_rows = {r: [] for r in range(args.n_raters)}
    master_rows = []
    sample_idx = 0

    chunk_cursor = 0
    for ci, chunk in enumerate(selected_chunks):
        chunk_id = f"C{ci + 1:02d}_{chunk['score_tier']}"
        chunk_text = chunk["chunk_path"].read_text(errors="ignore")
        n_for_this_chunk = raters_per_chunk[ci]
        raters_for_chunk = rater_order[chunk_cursor:chunk_cursor + n_for_this_chunk]
        chunk_cursor += n_for_this_chunk

        chunk_items = items[(items["_snapshot"] == chunk["_snapshot"])
                             & (items["_chunk_stem"] == chunk["_chunk_stem"])].copy()
        chunk_items["qa_tercile"] = bin_terciles(chunk_items["ensemble_total_score"])

        if len(chunk_items) > args.max_qa_per_chunk:
            per_tier = max(1, args.max_qa_per_chunk // 3)
            picked = []
            for tier in ["low", "mid", "high"]:
                pool = chunk_items[chunk_items["qa_tercile"] == tier]
                picked.append(pool.sample(n=min(per_tier, len(pool)), random_state=args.seed))
            picked_df = pd.concat(picked)
            if len(picked_df) < args.max_qa_per_chunk:
                remaining = chunk_items.drop(picked_df.index)
                extra = remaining.sample(
                    n=min(args.max_qa_per_chunk - len(picked_df), len(remaining)),
                    random_state=args.seed)
                picked_df = pd.concat([picked_df, extra])
            chunk_items = picked_df

        for _, item in chunk_items.iterrows():
            sample_idx += 1
            sample_id = f"Q{sample_idx:04d}"
            row = {
                "sample_id": sample_id,
                "chunk_id": chunk_id,
                "chunk_text": chunk_text,
                "question": item["question"],
                "answer": item["answer"],
                "question_specificity_1_5": "",
                "answer_specificity_1_5": "",
                "technical_correctness_1_5": "",
                "electrochem_relevance_1_5": "",
                "overall_quality_1_5": "",
                "decision_tier": "",
                "confidence_1_5": "",
                "notes": "",
            }
            for r in raters_for_chunk:
                rater_rows[r].append(row)

            master_row = {
                "sample_id": sample_id,
                "chunk_id": chunk_id,
                "snapshot": chunk["_snapshot"],
                "item_id": item["id"],
                "ensemble_decision": item["ensemble_decision"],
                "ensemble_total_score": item["ensemble_total_score"],
                "score_tercile_in_chunk": item["qa_tercile"],
                "rater_ids": ",".join(str(r + 1) for r in raters_for_chunk),
            }
            for axis in RUBRIC_AXES:
                master_row[f"ensemble_{axis}"] = item[f"ensemble_{axis}"]
            master_rows.append(master_row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Regenerating unconditionally overwrites every rater_<n>_chunk_sheet.csv with a blank
    # template, discarding any ratings already collected there - this is not hypothetical,
    # it actually happened running this exact extension on 2026-09-03 (rater 4's completed
    # 8/8 ratings were wiped, then recovered from the original source file). Refuse by
    # default if any existing sheet has real ratings; --force to proceed anyway (e.g. after
    # confirming you can re-import from the rater's original returned file).
    already_rated = []
    for r in range(args.n_raters):
        existing_path = out_dir / f"rater_{r + 1}_chunk_sheet.csv"
        if existing_path.exists():
            existing = pd.read_csv(existing_path)
            if "decision_tier" in existing.columns and existing["decision_tier"].notna().any():
                already_rated.append((r + 1, int(existing["decision_tier"].notna().sum()), len(existing)))
    if already_rated and not args.force:
        details = "; ".join(f"rater {r} ({n}/{total} rated)" for r, n, total in already_rated)
        raise SystemExit(
            f"Refusing to overwrite - these sheets have existing ratings: {details}.\n"
            f"Regenerating will blank them out. Either confirm you can re-import their "
            f"ratings afterward with import_human_eval_responses.py (from each rater's "
            f"original returned file) and pass --force, or stop here.")

    for r in range(args.n_raters):
        pd.DataFrame(rater_rows[r]).to_csv(out_dir / f"rater_{r + 1}_chunk_sheet.csv", index=False)

    pd.DataFrame(master_rows).to_csv(out_dir / "human_eval_qapair_answer_key_master.csv",
                                      index=False)

    n_unique = len(master_rows)
    print(f"\nDomain 2 (QA-pair quality) sample built: {len(selected_chunks)} chunks "
          f"(score terciles: {[c['score_tier'] for c in selected_chunks]}, "
          f"raters/chunk: {raters_per_chunk}), {n_unique} unique QA-pair judgments.")
    print(f"  Rater sheets (give one each, blind):  {out_dir}/rater_<1..{args.n_raters}>_chunk_sheet.csv")
    print(f"  Answer key (keep separate!):          {out_dir}/human_eval_qapair_answer_key_master.csv")


if __name__ == "__main__":
    main()
