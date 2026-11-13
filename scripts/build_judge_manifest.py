#!/usr/bin/env python3
"""
Build the manifest of (model, fine_tuned, run) pairs the A2 LLM-judge ensemble scores.

Reads Output/results_comparison.csv, filters to the FT_ready_v2_6787267 snapshot (the
manuscript's authoritative dataset) and the approved A2 scope (7 cross-model roster
entries, both safe/balanced variants where they exist, plus the 4 Qwen2.5-7B ablation
variants), and resolves each row to its generated_responses.csv path on disk.

Usage:
    python build_judge_manifest.py [--results_csv Output/results_comparison.csv]
                                    [--out Output/llm_judge_results/judge_manifest.csv]
"""
import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_RESULTS_DIR = REPO_ROOT / "Output" / "local_benchmark_results"
HPC_RESULTS_DIR = REPO_ROOT / "hpc_results" / "benchmark_results_hpc"
DATASET_SNAPSHOT = "FT_ready_v2_6787267"

# The 17 fine-tuned run configs in scope for A2, matched by substring against the
# `model` column. Each entry is (label, substring) — label is a short human-readable
# tag used only in the manifest for readability.
ROSTER_RUNS = [
    ("llama31_8b_balanced", "llama31_8b_2gpu_balanced"),
    ("llama31_8b_safe", "llama31_8b_2gpu_safe"),
    ("qwen25_7b_balanced", "qwen25_7b_2gpu_balanced"),
    ("qwen25_7b_safe", "qwen25_7b_2gpu_safe"),
    ("llama32_3b_balanced", "llama32_3b_2gpu_balanced"),
    ("llama32_3b_safe", "llama32_3b_2gpu_safe"),
    ("qwen25_3b_balanced", "qwen25_3b_2gpu_balanced"),
    ("qwen25_3b_safe", "qwen25_3b_2gpu_safe"),
    ("mistral_nemo_12b_balanced", "mistral_nemo_12b_4gpu_balanced"),
    ("mistral_nemo_12b_safe", "mistral_nemo_12b_4gpu_safe"),
    ("qwen25_14b_balanced", "qwen25_14b_4gpu_balanced"),
    ("qwen25_14b_safe", "qwen25_14b_4gpu_safe"),
    ("qwen25_32b", "qwen25_32b_4bit"),
    # C6/C19 roster additions (2026-08-21/2026-08-31), never previously in this
    # manifest. Anchored to the exact job ID, not just the bare model label:
    # DeepSeek-llama31_8b and qwen3_8B each now also have task A24's seed43/44
    # multi-seed reruns (job 8404446) on this same snapshot, whose model strings
    # ("...DeepSeek-llama31_8b_seed43__job8404446...") are also substrings of the
    # bare label -- a bare "DeepSeek-llama31_8b"/"qwen3_8B" match would resolve
    # 3 fine_tuned=True candidates instead of 1, relying on pick_row()'s "first
    # hpc row" tiebreak (row order in results_comparison.csv) to accidentally
    # pick the right one -- the exact same substring-ambiguity risk A18/A19
    # already found and fixed elsewhere in this file, so anchoring precisely
    # here rather than trusting current row order to keep doing so.
    ("deepseek_llama31_8b", "DeepSeek-llama31_8b__job8158240"),
    ("qwen3_8b", "qwen3_8B__job8158240"),
    ("mistral7b_v03", "mistral7b_v03__job8404456"),
    # Task C addition (2026-09-10, user go-ahead given for "both" placement):
    # Phi-4-mini-instruct's new default-config checkpoint (r=16, metadata
    # included, packing off -- this project's real default, never run for this
    # model before) joins the main roster AND doubles as the true-default
    # anchor for its own 4 ablation variants below (same dual-placement
    # precedent as mistral7b_v03, task C19). Substring is unused for
    # resolution here (both sides go through the overrides below) but kept
    # non-empty for the WARN-on-miss diagnostic.
    ("phi4_mini_default", "phi4_mini_default"),
]
ABLATION_RUNS = [
    ("qwen25_7b_ablation_r8", "qwen25_7b_r8"),
    ("qwen25_7b_ablation_r32", "qwen25_7b_r32"),
    ("qwen25_7b_ablation_nometa", "qwen25_7b_nometa"),
    ("qwen25_7b_ablation_pack", "qwen25_7b_pack"),
    # Task C addition (2026-09-10): Phi-4-mini's 4 existing ablation checkpoints
    # (job 7961370, benchmarked since 2026-08-02/03) had zero judge coverage of
    # any kind until now -- added alongside the new default checkpoint above so
    # the whole 5-point Phi-4-mini ablation table gets judge scores in one pass.
    ("phi4_mini_ablation_r8", "phi4_mini_r8"),
    ("phi4_mini_ablation_r32", "phi4_mini_r32"),
    ("phi4_mini_ablation_nometa", "phi4_mini_nometa"),
    ("phi4_mini_ablation_pack", "phi4_mini_pack"),
]
TARGET_RUNS = ROSTER_RUNS + ABLATION_RUNS

# Some base models were benchmarked once (as a bare model name, not a per-run run_dir)
# and reused as the base counterpart for multiple fine-tuned variants of that model,
# rather than being re-benchmarked per run_dir like the other roster entries.
# F6 follow-on gap fix (2026-09-08): mistral_nemo_12b_balanced/safe used to fall back to
# this mapping (a stale 100-item local pilot); now resolved via BASE_DEFAULT_V2_OVERRIDE
# above instead, so this dict is intentionally empty pending any future label needing it.
SHARED_BASE_MODEL = {}

# A20 fix (2026-08-12): job 6829214's fine-tuned checkpoints for Llama-3.1-8B and
# Qwen2.5-7B's default config (the "balanced"/"safe" roster labels) carry task A9's
# EOS-token training bug (adapters never learned to stop generating -> rambling,
# over-long output), superseded by the corrected `_default_v2` retrain, job
# `7985112`. Per A9's own investigation, "safe" and "balanced" never actually
# differed in trained config for job 6829214 (a `merge_job_into_args()` bug silently
# discarded the job-file's batch_size/grad_accum override, so both landed on the
# same effective config) -- job 7985112 accordingly retrained only ONE corrected
# checkpoint per model, which stands in for BOTH labels' fine-tuned side.
# Same substring-ambiguity bug family as A18/A19 (see the comment on `anchored`
# above and A19's fix in plot_c10_comparison.py): the roster substring
# ("llama31_8b_2gpu_balanced" etc.) only ever matches job 6829214's directory, never
# job 7985112's ("llama31_8b_default_v2"), so pick_row()/the anchored substring
# match can't find the corrected checkpoint on its own -- it has to be pointed at
# explicitly. The base side is unaffected (job 7985112 reuses the same, already
# leak-free-per-A18, base predictions as job 6829214 -- see apply_a18_fix.sh).
#
# A21 fix (2026-08-13): the same EOS-token bug independently affected job
# `6869386` too (Mistral-Nemo-12B, Qwen2.5-14B-Instruct, both "balanced"/"safe"
# variants -- found by task G6, root-caused and fixed by task A21). Per G6's
# "bonus finding", `6869386`'s "balanced"/"safe" split silently collapsed to the
# identical effective config for BOTH models (same `merge_job_into_args()` bug
# class as job 6829214 above) -- confirmed directly against `train_runs.csv`
# during A21 (all 4 original rows landed on the same actually-applied
# batch_size=2/grad_accum=8), so A21 retrained only ONE corrected checkpoint per
# model (`mistral_nemo_12b_default_v2` job `8068661`, `qwen25_14b_default_v2` job
# `8069159`), matching A9/A20's own precedent exactly.
FT_DEFAULT_V2_OVERRIDE = {
    "llama31_8b_balanced": "llama31_8b_default_v2",
    "llama31_8b_safe": "llama31_8b_default_v2",
    "qwen25_7b_balanced": "qwen25_7b_default_v2",
    "qwen25_7b_safe": "qwen25_7b_default_v2",
    "mistral_nemo_12b_balanced": "mistral_nemo_12b_default_v2",
    "mistral_nemo_12b_safe": "mistral_nemo_12b_default_v2",
    "qwen25_14b_balanced": "qwen25_14b_default_v2",
    "qwen25_14b_safe": "qwen25_14b_default_v2",
}

# New fix (2026-08-19), found while archiving job 6829214's stale directories per the
# project-wide archive-directory convention: the comment above ("base side is
# unaffected -- job 7985112 reuses the same, already leak-free-per-A18, base
# predictions as job 6829214") was verified true for Llama-3.1-8B (byte-identical
# base files) but FALSE for Qwen2.5-7B -- job 6829214's own base copy is still the
# stale, 15.3%-leaked (1,294/8,481) file task A17 found and fixed, but A17 only
# copied the clean replacement into job 7985112's ("default_v2") own base directory,
# never into job 6829214's separate copy. Since llama31_8b_balanced/safe and
# qwen25_7b_balanced/safe's BASE side previously resolved via the bare roster
# substring match (pointing at job 6829214), this means Qwen's base-side judge
# input has been silently contaminated this whole time -- confirmed directly via
# the same leak regex A15/A17/A18 use, not assumed. Llama's base is unaffected in
# practice (identical content either way) but is included below too for symmetry
# and because job 6829214's directories are being archived out of the live results
# tree in the same pass (see FUTURE_TASKS.md's archive-convention entry) -- without
# this override, archiving would break these 4 labels' base-side resolution
# entirely, not just leave it contaminated.
BASE_DEFAULT_V2_OVERRIDE = {
    "llama31_8b_balanced": "llama31_8b_default_v2",
    "llama31_8b_safe": "llama31_8b_default_v2",
    "qwen25_7b_balanced": "qwen25_7b_default_v2",
    "qwen25_7b_safe": "qwen25_7b_default_v2",
    # F6 follow-on gap fix (2026-09-08): mistral_nemo_12b_balanced/safe's base side
    # previously fell all the way through to the SHARED_BASE_MODEL fallback below (a
    # stale 100-item local pilot), because no row in results_comparison.csv ever
    # matched the bare roster substring ("mistral_nemo_12b_4gpu_balanced"/"safe") with
    # fine_tuned=False -- confirmed via direct grep, 0 matches. Task A27 (2026-08-31)
    # already rebenchmarked this exact base model to full scale (8,481 items) under the
    # seed43 multi-seed run directory; anchoring here points both labels' base
    # resolution at that full-scale copy instead.
    "mistral_nemo_12b_balanced": "mistral_nemo_12b_default_v2_seed43",
    "mistral_nemo_12b_safe": "mistral_nemo_12b_default_v2_seed43",
    # Task C addition (2026-09-10): phi4_mini_default's base side was never
    # rebenchmarked (confirmed byte-identical, md5sum, across all 4 existing
    # Phi-4-mini ablation runs' own base output, so reused as-is) -- point it at
    # the r8 job's base row, matching every other Phi-4-mini label.
    "phi4_mini_default": "phi4_mini_r8",
}

# Task C addition (2026-09-10): phi4_mini_default's fine-tuned side is a flat
# *local* run (Output/local_benchmark_results/..., from a standalone benchmark
# job, not the hpc ft__.../base|ft/ layout the rest of this file assumes) --
# its `model` column is the bare model_label `collect_local_runs()` writes
# (`phi4_mini_default__checkpoint-13086`), with no "ft__{DATASET_SNAPSHOT}__"
# prefix to anchor against. The standard FT_DEFAULT_V2_OVERRIDE path can't
# match it (it always builds an "ft__{snapshot}__..." anchor), so this
# resolves via an exact match instead, mirroring SHARED_BASE_MODEL's own
# exact-match approach on the base side.
FT_LOCAL_OVERRIDE = {
    "phi4_mini_default": "phi4_mini_default__checkpoint-13086",
}


def resolve_path(source: str, run_dir: str) -> Path:
    base = HPC_RESULTS_DIR if source == "hpc" else LOCAL_RESULTS_DIR
    return base / run_dir / "generated_responses.csv"


def pick_row(rows: pd.DataFrame, fine_tuned: bool) -> pd.Series | None:
    """Prefer source=hpc over source=local when both exist for the same (model, fine_tuned)."""
    candidates = rows[rows["fine_tuned"] == fine_tuned]
    if candidates.empty:
        return None
    hpc_rows = candidates[candidates["source"] == "hpc"]
    return hpc_rows.iloc[0] if not hpc_rows.empty else candidates.iloc[0]


def build_manifest(results_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(results_csv)
    df = df[df["dataset_snapshot"] == DATASET_SNAPSHOT]

    manifest_rows = []
    for label, substring in TARGET_RUNS:
        # Anchor to "ft__{DATASET_SNAPSHOT}__{substring}" rather than a bare substring
        # match against `model`: this project has multiple training runs across
        # different dataset snapshots (and even fp16/pooled_dedup variants) that share
        # the same roster substring (e.g. "llama31_8b_2gpu_balanced" matches both
        # job 6774998, trained on FT_ready_v2_6758248, and job 6829214, trained on the
        # authoritative FT_ready_v2_6787267) -- a bare substring match plus pick_row()'s
        # "first hpc row" tiebreak silently picked whichever happened to sort first,
        # not necessarily the canonical run. See A18/A19 in FUTURE_TASKS.md for the
        # same substring-ambiguity bug pattern elsewhere in this project.
        # NOTE (2026-08-19): `matches` is only used as the fallback path below, for
        # labels/sides that have no override entry. It is intentionally *not* used to
        # gate the loop -- a label whose roster substring's only match was an archived,
        # superseded directory (see FUTURE_TASKS.md's archive-convention entry) would
        # otherwise skip both sides entirely, even when both are fully covered by
        # FT_DEFAULT_V2_OVERRIDE/BASE_DEFAULT_V2_OVERRIDE. This bit archiving job
        # 6829214: llama31_8b_balanced/safe and qwen25_7b_balanced/safe's bare roster
        # substring had no other match, so the old empty-check-then-skip short-circuited
        # both overrides too.
        anchored = f"ft__{DATASET_SNAPSHOT}__{substring}"
        matches = df[df["model"].str.contains(anchored, regex=False)]

        for fine_tuned in (False, True):
            if fine_tuned and label in FT_LOCAL_OVERRIDE:
                local_matches = df[(df["model"] == FT_LOCAL_OVERRIDE[label])
                                    & (df["fine_tuned"] == True)]  # noqa: E712
                row = pick_row(local_matches, True)
            elif fine_tuned and label in FT_DEFAULT_V2_OVERRIDE:
                override_anchored = f"ft__{DATASET_SNAPSHOT}__{FT_DEFAULT_V2_OVERRIDE[label]}"
                override_matches = df[df["model"].str.contains(override_anchored, regex=False)]
                row = pick_row(override_matches, True)
            elif not fine_tuned and label in BASE_DEFAULT_V2_OVERRIDE:
                override_anchored = f"ft__{DATASET_SNAPSHOT}__{BASE_DEFAULT_V2_OVERRIDE[label]}"
                override_matches = df[df["model"].str.contains(override_anchored, regex=False)]
                row = pick_row(override_matches, False)
            else:
                row = pick_row(matches, fine_tuned)
            if row is None and not fine_tuned and label in SHARED_BASE_MODEL:
                base_model_name = SHARED_BASE_MODEL[label]
                base_rows = df[(df["model"] == base_model_name) & (df["fine_tuned"] == False)]  # noqa: E712
                row = pick_row(base_rows, False)
            if row is None:
                print(f"  [WARN] no {'fine-tuned' if fine_tuned else 'base'} row for '{label}'")
                continue

            path = resolve_path(row["source"], row["run_dir"])
            exists = path.exists()
            if not exists:
                print(f"  [WARN] resolved path does not exist, skipping: {path}")

            manifest_rows.append({
                "run_label": label,
                "model": row["model"],
                "fine_tuned": fine_tuned,
                "source": row["source"],
                "run_dir": row["run_dir"],
                "resolved_path": str(path),
                "exists": exists,
            })

    return pd.DataFrame(manifest_rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results_csv", type=str,
                     default=str(REPO_ROOT / "Output" / "results_comparison.csv"))
    ap.add_argument("--out", type=str,
                     default=str(REPO_ROOT / "Output" / "llm_judge_results" / "judge_manifest.csv"))
    args = ap.parse_args()

    manifest = build_manifest(Path(args.results_csv))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out_path, index=False)

    n_ok = int(manifest["exists"].sum())
    n_total = len(manifest)
    n_pairs = manifest["run_label"].nunique()
    print(f"\nWrote {n_total} rows ({n_pairs} run configs, base+fine-tuned) to {out_path}")
    print(f"  {n_ok}/{n_total} resolved paths exist on disk")
    if n_ok < n_total:
        missing = manifest[~manifest["exists"]]
        print("  Missing:")
        for _, r in missing.iterrows():
            print(f"    {r['run_label']} (fine_tuned={r['fine_tuned']}, source={r['source']}): {r['resolved_path']}")


if __name__ == "__main__":
    main()
