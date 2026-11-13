#!/usr/bin/env python3
"""
Task C9: build the pooled-union training set for "does more (deduplicated) data
beat the single best snapshot" — pools qa_train.jsonl + qa_val.jsonl from all 4
FT_ready_v2_* snapshots, deduplicates near-identical questions (MinHash LSH, task
B2), and holds the benchmark/val split fixed to FT_ready_v2_6787267 (the project's
authoritative snapshot) so results stay directly comparable to the rest of the
roster.

Leakage guard: the 4 snapshots are independent regenerations of largely the same
article corpus, each re-split temporally on its own -- an article that lands in
6787267's held-out benchmark or val split can land in a *different* snapshot's
train split (measured: 2.1% of 6766915's train articles, 1.0% of 6775865's,
overlap with 6787267's benchmark+val article set). Any QA pair from those articles
is excluded from every snapshot's contribution to the pool before dedup, so the
pooled train set can never contain an article that's in 6787267's benchmark.

Usage:
    python build_pooled_dedup_dataset.py --out_dir data/FT_ready_v2_pooled_dedup \
        --similarity_threshold 0.85
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from datasketch import MinHash, MinHashLSH

REPO_ROOT = Path(__file__).resolve().parent.parent
SNAPSHOTS = ["6758248", "6766915", "6775865", "6787267"]
AUTHORITATIVE = "6787267"
NUM_PERM = 128
SHINGLE_K = 3


def load_jsonl(path: Path) -> list:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def shingles(text: str, k: int = SHINGLE_K) -> set:
    words = re.sub(r"[^\w\s]", " ", text.lower()).split()
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def minhash_for(text: str) -> MinHash:
    mh = MinHash(num_perm=NUM_PERM)
    for sh in shingles(text):
        mh.update(sh.encode("utf8"))
    return mh


def dedup_pool(rows: list, threshold: float) -> tuple:
    """Near-duplicate dedup on `question` via MinHash LSH. Within each duplicate
    cluster, keeps the row with the longest answer. Returns (kept_rows, stats)."""
    lsh = MinHashLSH(threshold=threshold, num_perm=NUM_PERM)
    minhashes = {}
    print(f"Computing MinHash signatures for {len(rows)} pooled QA pairs...")
    for i, row in enumerate(rows):
        mh = minhash_for(row["question"])
        minhashes[i] = mh
        lsh.insert(str(i), mh)
        if (i + 1) % 20000 == 0:
            print(f"  {i + 1}/{len(rows)}")

    print("Clustering near-duplicates (union-find over LSH-matched pairs)...")
    parent = list(range(len(rows)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in range(len(rows)):
        for j in lsh.query(minhashes[i]):
            union(i, int(j))

    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    clusters = list(groups.values())

    kept_rows = []
    n_removed = 0
    cluster_size_hist = defaultdict(int)
    for cluster in clusters:
        cluster_size_hist[len(cluster)] += 1
        if len(cluster) == 1:
            kept_rows.append(rows[cluster[0]])
        else:
            best = max(cluster, key=lambda idx: len(rows[idx].get("answer", "")))
            kept_rows.append(rows[best])
            n_removed += len(cluster) - 1

    stats = {
        "n_input": len(rows), "n_output": len(kept_rows), "n_removed": n_removed,
        "n_clusters": len(clusters),
        "n_clusters_with_duplicates": sum(1 for c in clusters if len(c) > 1),
        "cluster_size_histogram": {str(k): v for k, v in sorted(cluster_size_hist.items())},
    }
    return kept_rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default=str(REPO_ROOT / "data"))
    ap.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "data" / "FT_ready_v2_pooled_dedup"))
    ap.add_argument("--similarity_threshold", type=float, default=0.85)
    args = ap.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    auth_dir = data_root / f"FT_ready_v2_{AUTHORITATIVE}"
    auth_benchmark = load_jsonl(auth_dir / "qa_benchmark.jsonl")
    auth_val = load_jsonl(auth_dir / "qa_val.jsonl")
    auth_train = load_jsonl(auth_dir / "qa_train.jsonl")

    excluded_articles = {r["article_id"] for r in auth_benchmark} | {r["article_id"] for r in auth_val}
    print(f"Excluded article set ({AUTHORITATIVE} benchmark + val): {len(excluded_articles)} articles")

    pool = list(auth_train)  # 6787267's own train never overlaps its own val/benchmark by construction
    contribution = {AUTHORITATIVE: len(auth_train)}

    for snap in SNAPSHOTS:
        if snap == AUTHORITATIVE:
            continue
        snap_dir = data_root / f"FT_ready_v2_{snap}"
        snap_rows = load_jsonl(snap_dir / "qa_train.jsonl") + load_jsonl(snap_dir / "qa_val.jsonl")
        kept = [r for r in snap_rows if r["article_id"] not in excluded_articles]
        n_dropped = len(snap_rows) - len(kept)
        print(f"{snap}: {len(snap_rows)} train+val pairs, dropped {n_dropped} "
              f"(articles overlapping {AUTHORITATIVE}'s benchmark/val), kept {len(kept)}")
        pool.extend(kept)
        contribution[snap] = len(kept)

    print(f"\nPooled (pre-dedup): {len(pool)} QA pairs from {len(SNAPSHOTS)} snapshots")

    kept_rows, dedup_stats = dedup_pool(pool, args.similarity_threshold)
    print(f"\nDedup: {dedup_stats['n_input']} -> {dedup_stats['n_output']} "
          f"({dedup_stats['n_removed']} near-duplicates removed, "
          f"{dedup_stats['n_removed'] / dedup_stats['n_input'] * 100:.1f}%)")

    # Re-key ids to avoid collisions across snapshots (same source article generated
    # 4x can reuse the same {article}_qXXXX id pattern independently per snapshot).
    for i, row in enumerate(kept_rows):
        row["id"] = f"pooled_{i:07d}"

    with (out_dir / "qa_train.jsonl").open("w") as f:
        for row in kept_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_dir / "qa_val.jsonl").open("w") as f:
        for row in auth_val:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_dir / "qa_benchmark.jsonl").open("w") as f:
        for row in auth_benchmark:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = {
        "source_snapshots": SNAPSHOTS,
        "authoritative_snapshot": AUTHORITATIVE,
        "excluded_articles_count": len(excluded_articles),
        "per_snapshot_contribution_pre_dedup": contribution,
        "dedup_stats": dedup_stats,
        "similarity_threshold": args.similarity_threshold,
        "final_train_examples": len(kept_rows),
        "final_val_examples": len(auth_val),
        "final_benchmark_examples": len(auth_benchmark),
    }
    with (out_dir / "pool_dedup_report.json").open("w") as f:
        json.dump(report, f, indent=2)

    print(f"\nWrote pooled dataset to {out_dir}")
    print(f"  train: {len(kept_rows)}  val: {len(auth_val)}  benchmark: {len(auth_benchmark)}")
    print(f"  report: {out_dir / 'pool_dedup_report.json'}")


if __name__ == "__main__":
    main()
