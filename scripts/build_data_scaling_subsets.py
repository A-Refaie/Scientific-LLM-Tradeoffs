"""Task D5: build article-level subsets of a FT_ready dataset's train split for a
data-scaling curve (10/25/50/75/100% of articles). Subsets are nested (10% subset
is a subset of 25%, etc.) so each larger fraction adds articles rather than being
an independent sample, keeping the scaling curve free of resampling noise between
points. Val/benchmark splits are copied unchanged into each subset dir so every
subset is a self-contained data_dir for ft_qa_sft.py (which requires qa_train.jsonl
+ qa_val.jsonl in the same directory).

Usage:
    python scripts/build_data_scaling_subsets.py \
        --source_dir data/FT_ready_v2_v4 \
        --output_prefix data/FT_ready_v2_v4_scale \
        --fractions 10 25 50 75 100 \
        --seed 42
"""
import argparse
import json
import random
import shutil
from pathlib import Path


def load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(records, path: Path):
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            json.dump(r, f, ensure_ascii=False)
            f.write("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_dir", required=True, type=Path)
    ap.add_argument("--output_prefix", required=True, type=Path)
    ap.add_argument("--fractions", nargs="+", type=int, default=[10, 25, 50, 75, 100])
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train_file = args.source_dir / "qa_train.jsonl"
    val_file = args.source_dir / "qa_val.jsonl"
    if not train_file.exists() or not val_file.exists():
        raise FileNotFoundError(f"Expected qa_train.jsonl and qa_val.jsonl under {args.source_dir}")

    train_rows = load_jsonl(train_file)
    article_ids = sorted({r["article_id"] for r in train_rows})
    print(f"Source: {len(train_rows)} train QA rows across {len(article_ids)} articles")

    rng = random.Random(args.seed)
    shuffled = article_ids[:]
    rng.shuffle(shuffled)

    fractions = sorted(args.fractions)
    if fractions[-1] != 100:
        print("Warning: 100 not in --fractions; the full dataset won't be reproduced as a subset.")

    rows_by_article = {}
    for r in train_rows:
        rows_by_article.setdefault(r["article_id"], []).append(r)

    for pct in fractions:
        n_articles = max(1, round(len(shuffled) * pct / 100))
        selected = set(shuffled[:n_articles])
        # filter in original row order (article order doesn't matter for training,
        # but keeps qa_idx-style IDs looking like a natural sub-sequence)
        subset_rows = [r for r in train_rows if r["article_id"] in selected]

        out_dir = Path(f"{args.output_prefix}{pct}")
        out_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(subset_rows, out_dir / "qa_train.jsonl")
        shutil.copy2(val_file, out_dir / "qa_val.jsonl")
        bench_file = args.source_dir / "qa_benchmark.jsonl"
        if bench_file.exists():
            shutil.copy2(bench_file, out_dir / "qa_benchmark.jsonl")

        manifest = {
            "source_dir": str(args.source_dir),
            "fraction_pct": pct,
            "seed": args.seed,
            "n_articles_selected": n_articles,
            "n_articles_total": len(shuffled),
            "n_train_rows": len(subset_rows),
        }
        with (out_dir / "scaling_subset_manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        print(f"  {pct:>3}%: {n_articles}/{len(shuffled)} articles, {len(subset_rows)} train rows -> {out_dir}")


if __name__ == "__main__":
    main()
