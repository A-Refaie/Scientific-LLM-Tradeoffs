"""Combine the B1/B2 QA-quality rebuild (data/FT_ready_v2_v4_b1b2, from
data_prep_qa.py's quality filter + near-duplicate dedup) with the B7/B8
FEC/SEI-fact-family leak fix (scripts/find_fec_sei_leak.py) into a single
reconciled FT_ready_v2_v4 snapshot.

These were two independent fixes to the same underlying dataset done in
parallel sessions (task B1/B2/B3 vs. task B7/B8), and B2's dedup already
removed 559/707 (79%) of B8's originally-found leaked pairs as a side effect
of collapsing near-duplicate questions -- but 148 leaked pairs survive dedup
(122 train / 12 val / 14 benchmark) and still need B8's fact-family filter
applied on top. This script applies that filter to FT_ready_v2_v4_b1b2's
already-deduped splits and writes the fully reconciled result.

Usage:
    python scripts/reconcile_v4_b1b2_leak.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from find_fec_sei_leak import is_leaked  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "data" / "FT_ready_v2_v4_b1b2"
OUT_DIR = REPO_ROOT / "data" / "FT_ready_v2_v4_clean"

SPLITS = ["qa_train", "qa_val", "qa_benchmark"]


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = {}
    kept_article_ids = set()

    for split in SPLITS:
        rows = load_jsonl(SRC_DIR / f"{split}.jsonl")
        kept = [r for r in rows if not is_leaked(r.get("answer", ""))]
        dropped = len(rows) - len(kept)
        write_jsonl(kept, OUT_DIR / f"{split}.jsonl")
        stats[split] = {"n_before": len(rows), "n_dropped_leak": dropped, "n_after": len(kept)}
        kept_article_ids.update(r["article_id"] for r in kept)
        print(f"{split}: {len(rows)} -> {len(kept)} ({dropped} FEC/SEI-leaked pairs dropped)")

    # Pass through the other per-dataset files unchanged, except the manifest,
    # which needs its n_qa_pairs counts refreshed to match the cleaned splits.
    for name in ["summaries_all", "summaries_train", "summaries_val", "summaries_benchmark"]:
        src = SRC_DIR / f"{name}.jsonl"
        if src.exists():
            write_jsonl(load_jsonl(src), OUT_DIR / f"{name}.jsonl")

    manifest = load_jsonl(SRC_DIR / "articles_manifest.jsonl")
    qa_counts = Counter()
    for split in SPLITS:
        for r in load_jsonl(OUT_DIR / f"{split}.jsonl"):
            qa_counts[r["article_id"]] += 1
    for art in manifest:
        art["n_qa_pairs"] = qa_counts.get(art["article_id"], 0)
    write_jsonl(manifest, OUT_DIR / "articles_manifest.jsonl")

    src_report = json.loads((SRC_DIR / "split_report.json").read_text(encoding="utf-8"))
    src_report["fec_sei_leak_fix"] = {
        "source": "reconcile_v4_b1b2_leak.py, applying scripts/find_fec_sei_leak.py's "
                   "fact-family filter (task B7/B8) on top of FT_ready_v2_v4_b1b2 "
                   "(task B1 quality filter + B2 dedup)",
        "per_split": stats,
        "n_dropped_total": sum(v["n_dropped_leak"] for v in stats.values()),
    }
    src_report["dataset_name"] = "FT_ready_v2_v4_clean"
    src_report["output_dir"] = str(OUT_DIR)
    (OUT_DIR / "split_report.json").write_text(
        json.dumps(src_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\nWrote reconciled dataset to {OUT_DIR}")
    print(json.dumps(src_report["fec_sei_leak_fix"], indent=2))


if __name__ == "__main__":
    main()
