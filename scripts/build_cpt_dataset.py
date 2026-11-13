#!/usr/bin/env python3
"""Build a continued-pretraining (CPT) dataset from raw article chunk text,
scoped to exactly the article set already used by an existing FT_ready_v2_*
SFT train split -- so CPT sees the same source articles SFT's QA pairs were
generated from, with zero leakage into that snapshot's val/benchmark splits.

qa_train.jsonl/qa_val.jsonl/qa_benchmark.jsonl are built from whole articles
(scripts/data_prep_qa.py's temporal_split_articles() slices the article list
before flattening to QA rows), so an article's chunks can never straddle two
splits -- taking qa_train.jsonl's article_id set as the CPT-eligible scope is
safe by construction. Verified empirically for FT_ready_v2_6787267 (task C10,
2026-08-04): train/val/benchmark article_id sets are pairwise disjoint
(3986/498/499 articles).

Raw chunk text lives outside data/ -- under the generation run's own
hpc_results/<run>/output/chunks/ directory -- addressed via
generated/chunk_manifest.json (article_id -> ordered chunk file list). That
manifest stores each path with the *training container's* bind-mount prefix
(/work/data/Synthetic_data_v2/...), which doesn't exist on this machine, so
paths are resolved by basename against the local chunks/ directory instead.

**Token-window pre-splitting (added after a real bug found during development):**
raw chunks average ~15,000 tokens, far beyond training's --max_seq_length
(2048). The installed Unsloth/TRL version's SFTTrainer unconditionally
truncates every example to max_seq_length *during tokenization*
(`do_truncation = max_seq_length != 0` in the compiled trainer, applied
regardless of packing_strategy) -- so even with packing_strategy="wrapped",
each long chunk gets truncated to 2048 tokens *before* packing ever sees it,
silently discarding the rest (confirmed empirically: job 7969454 showed only
4,065 packed rows from 4,183 raw chunks -- essentially 1:1, no real packing).
Splitting each chunk into <=max_seq_length-token windows here, upstream of
training, makes that truncation step a no-op (nothing exceeds max_seq_length
anymore) and lets packing correctly recombine windows into dense blocks.
Windows are split on exact token boundaries (via fast-tokenizer offset
mappings, not decode() round-tripping, to avoid whitespace/BPE artifacts) and
only the true final window of each source chunk gets an eos_token suffix --
intermediate windows are left unterminated so "wrapped" packing reconstructs
continuous original text across window boundaries instead of learning a
spurious stop signal mid-document.
"""
import argparse
import json
import random
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def split_into_windows(text, tokenizer, window_tokens):
    """Split text into a list of substrings, each tokenizing to at most
    window_tokens, using character offsets from the fast tokenizer so windows
    are exact text slices rather than decode() reconstructions (which can
    introduce whitespace/BPE-boundary artifacts, e.g. dropped spaces around
    punctuation)."""
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    if not offsets:
        return []
    windows = []
    for i in range(0, len(offsets), window_tokens):
        window_offsets = offsets[i:i + window_tokens]
        start = window_offsets[0][0]
        end = window_offsets[-1][1]
        piece = text[start:end]
        if piece.strip():
            windows.append(piece)
    return windows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ft_ready_dir", type=str,
                     default=str(REPO_ROOT / "data" / "FT_ready_v2_6787267"),
                     help="Existing FT_ready_v2_* dir whose qa_train.jsonl article set scopes CPT")
    ap.add_argument("--generation_run_dir", type=str,
                     default=str(REPO_ROOT / "hpc_results" / "20260518_Synthetic_data_v2_6787267"),
                     help="Raw generation run dir containing generated/chunk_manifest.json and output/chunks/")
    ap.add_argument("--output_dir", type=str,
                     default=str(REPO_ROOT / "data" / "CPT_ready_v2_6787267"))
    ap.add_argument("--val_fraction", type=float, default=0.05,
                     help="Fraction of in-scope articles held out as cpt_val.jsonl, purely for "
                          "loss-based checkpoint selection during CPT -- unrelated to (and disjoint "
                          "from) the SFT val/benchmark splits, which never enter CPT's scope at all.")
    ap.add_argument("--tokenizer", type=str, default="unsloth/Qwen2.5-7B-Instruct",
                     help="Tokenizer used to pre-split chunks into windows. Qwen2.5-7B-Instruct and "
                          "Qwen2.5-3B-Instruct (both C10 CPT models) share an identical tokenizer/vocab "
                          "-- confirmed empirically -- so one shared window split works "
                          "for both training jobs.")
    ap.add_argument("--max_seq_length", type=int, default=2048,
                     help="Must match ft_qa_cpt.py's --max_seq_length for the truncation-avoidance "
                          "workaround (see module docstring) to actually work.")
    ap.add_argument("--window_margin", type=int, default=8,
                     help="Tokens reserved below --max_seq_length per window, to safely absorb the "
                          "eos_token suffix on final windows and any minor re-tokenization drift when "
                          "training re-tokenizes this script's text output from scratch.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ft_ready_dir = Path(args.ft_ready_dir)
    generation_run_dir = Path(args.generation_run_dir)
    output_dir = Path(args.output_dir)

    train_file = ft_ready_dir / "qa_train.jsonl"
    val_file = ft_ready_dir / "qa_val.jsonl"
    benchmark_file = ft_ready_dir / "qa_benchmark.jsonl"
    chunk_manifest_file = generation_run_dir / "generated" / "chunk_manifest.json"
    chunks_dir = generation_run_dir / "output" / "chunks"

    for p in (train_file, val_file, benchmark_file, chunk_manifest_file, chunks_dir):
        if not p.exists():
            raise FileNotFoundError(f"Required input not found: {p}")

    train_article_ids = sorted({row["article_id"] for row in load_jsonl(train_file)})
    val_article_ids = {row["article_id"] for row in load_jsonl(val_file)}
    benchmark_article_ids = {row["article_id"] for row in load_jsonl(benchmark_file)}

    leak = (set(train_article_ids) & val_article_ids) | (set(train_article_ids) & benchmark_article_ids)
    if leak:
        raise RuntimeError(
            f"{len(leak)} article_id(s) appear in qa_train.jsonl AND qa_val/qa_benchmark.jsonl -- "
            f"refusing to build a CPT dataset that could leak benchmark articles. Examples: "
            f"{sorted(leak)[:5]}"
        )
    print(f"[build_cpt_dataset] {len(train_article_ids)} train-split articles, "
          f"0 overlap with {len(val_article_ids)} val / {len(benchmark_article_ids)} benchmark articles.")

    with open(chunk_manifest_file, "r", encoding="utf-8") as f:
        chunk_manifest = json.load(f)

    missing_from_manifest = [a for a in train_article_ids if a not in chunk_manifest]
    if missing_from_manifest:
        print(f"[build_cpt_dataset] WARNING: {len(missing_from_manifest)} train articles have no "
              f"chunk_manifest.json entry, skipping them: {missing_from_manifest[:5]}...")

    raw_chunks = []  # (article_id, chunk_id, text)
    missing_files = []
    for article_id in train_article_ids:
        for manifest_path in chunk_manifest.get(article_id, []):
            chunk_path = chunks_dir / Path(manifest_path).name
            if not chunk_path.exists():
                missing_files.append(str(chunk_path))
                continue
            text = chunk_path.read_text(encoding="utf-8", errors="replace").strip()
            if not text:
                continue
            chunk_id = chunk_path.stem.split("__", 1)[-1]  # "{article_id}_{N}"
            raw_chunks.append({"article_id": article_id, "chunk_id": chunk_id, "text": text})

    if missing_files:
        print(f"[build_cpt_dataset] WARNING: {len(missing_files)} manifest-listed chunk files "
              f"missing on disk, skipped: {missing_files[:5]}...")

    if not raw_chunks:
        raise RuntimeError("No chunk records collected -- check --generation_run_dir.")

    print(f"[build_cpt_dataset] Splitting {len(raw_chunks)} raw chunks into "
          f"<={args.max_seq_length - args.window_margin}-token windows using {args.tokenizer}'s tokenizer...")
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ft_qa_cpt import _resolve_model_path  # reuse the same local-cache resolution as training
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(_resolve_model_path(args.tokenizer))
    window_tokens = args.max_seq_length - args.window_margin

    chunk_records = []  # one row per window
    eos = tokenizer.eos_token
    for raw in raw_chunks:
        windows = split_into_windows(raw["text"], tokenizer, window_tokens)
        for i, piece in enumerate(windows):
            is_last = i == len(windows) - 1
            chunk_records.append({
                "article_id": raw["article_id"],
                "chunk_id": f"{raw['chunk_id']}_w{i}",
                # Only the chunk's true final window gets eos_token -- intermediate
                # windows stay unterminated so "wrapped" packing reconstructs
                # continuous original text instead of a spurious mid-document stop
                # signal. build_cpt_text() in ft_qa_cpt.py does NOT add its own
                # eos_token for CPT rows that already end with one (see there).
                "text": piece + eos if is_last else piece,
            })

    print(f"[build_cpt_dataset] {len(raw_chunks)} raw chunks -> {len(chunk_records)} windowed records "
          f"({len(chunk_records) / len(raw_chunks):.1f}x)")

    # Split by article (not by chunk/window) so a multi-chunk article's pieces stay
    # together, same principle as the SFT temporal split -- deterministic, seeded,
    # sorted first for reproducibility regardless of dict/glob ordering.
    rng = random.Random(args.seed)
    articles_with_chunks = sorted({r["article_id"] for r in chunk_records})
    shuffled = articles_with_chunks[:]
    rng.shuffle(shuffled)
    n_val_articles = max(1, round(len(shuffled) * args.val_fraction))
    val_articles = set(shuffled[:n_val_articles])
    train_articles = set(shuffled[n_val_articles:])

    cpt_train = [r for r in chunk_records if r["article_id"] in train_articles]
    cpt_val = [r for r in chunk_records if r["article_id"] in val_articles]

    write_jsonl(output_dir / "cpt_train.jsonl", cpt_train)
    write_jsonl(output_dir / "cpt_val.jsonl", cpt_val)

    total_words = sum(len(r["text"].split()) for r in chunk_records)
    total_chars = sum(len(r["text"]) for r in chunk_records)

    report = {
        "dataset_name": output_dir.name,
        "input": {
            "ft_ready_dir": str(ft_ready_dir),
            "generation_run_dir": str(generation_run_dir),
            "chunk_manifest_file": str(chunk_manifest_file),
            "chunks_dir": str(chunks_dir),
        },
        "output_dir": str(output_dir),
        "scope": {
            "train_split_articles_from_qa_train": len(train_article_ids),
            "articles_missing_from_chunk_manifest": len(missing_from_manifest),
            "manifest_chunk_files_missing_on_disk": len(missing_files),
            "articles_with_at_least_one_chunk": len(articles_with_chunks),
        },
        "windowing": {
            "tokenizer": args.tokenizer,
            "max_seq_length": args.max_seq_length,
            "window_margin": args.window_margin,
            "window_tokens": window_tokens,
            "raw_chunks": len(raw_chunks),
            "windowed_records": len(chunk_records),
            "expansion_factor": round(len(chunk_records) / len(raw_chunks), 2),
        },
        "splits": {
            "cpt_train": {"n_articles": len(train_articles), "n_records": len(cpt_train)},
            "cpt_val": {"n_articles": len(val_articles), "n_records": len(cpt_val)},
        },
        "volume_estimate": {
            "total_words": total_words,
            "total_chars": total_chars,
            "note": "post-windowing text volume (should closely match pre-windowing volume, since "
                    "splitting into windows doesn't drop content, only re-partitions it into more, "
                    "shorter records).",
        },
        "leakage_check": "PASSED: qa_train.jsonl article_ids have zero overlap with "
                          "qa_val.jsonl/qa_benchmark.jsonl article_ids",
        "seed": args.seed,
        "val_fraction": args.val_fraction,
    }
    with open(output_dir / "split_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[build_cpt_dataset] Wrote {len(cpt_train)} train / {len(cpt_val)} val windowed records "
          f"({len(train_articles)}/{len(val_articles)} articles) -> {output_dir}")
    print(f"[build_cpt_dataset] Volume: {total_words:,} words / {total_chars:,} chars")


if __name__ == "__main__":
    main()
