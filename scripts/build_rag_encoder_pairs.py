#!/usr/bin/env python3
"""Task E2 (encoder fine-tune): build (question, positive_passage) supervision
pairs for contrastively fine-tuning the RAG retriever encoder, using free
supervision already in the dataset -- no manual labeling needed.

Each FT_ready_v2_v4 QA row carries its own `article_id`, which matches
chunk_meta.jsonl's article_id exactly (rag_index_v4, built by
build_rag_index.py). The correct retrieval passage for a training question is
therefore known to be *somewhere* among that article's own passages; which one
specifically is found by picking the passage with the highest word-overlap
against the row's own reference `answer` text (the answer was itself written
from that passage's source text, so this is a reliable proxy for "the passage
that actually contains this fact").

Deliberately run on the TRAIN split only for the encoder's training pairs (and
VAL split for training-time monitoring) -- never the BENCHMARK split, which
must stay held out for the actual RAG recall/generation evaluation (task E2),
mirroring this project's existing train/val/benchmark discipline for the main
LLM fine-tuning.
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import argparse

_WORD_RE = re.compile(r"[a-z0-9]+")


def normalize_words(text):
    return _WORD_RE.findall(text.lower())


_parent_word_cache = {}


def get_parent_words(path):
    if path not in _parent_word_cache:
        text = Path(path).read_text(encoding="utf-8", errors="ignore").strip()
        _parent_word_cache[path] = text.split()
    return _parent_word_cache[path]


def best_matching_passage(answer_words_set, candidates):
    """candidates: list of (chunk_id, path, word_start, word_end). Returns the
    candidate with highest overlap-recall against the answer's word set, and
    that candidate's actual passage text."""
    best = None
    best_score = -1.0
    best_text = None
    for chunk_id, path, word_start, word_end in candidates:
        words = get_parent_words(path)[word_start:word_end]
        passage_word_set = set(w.lower() for w in normalize_words(" ".join(words)))
        if not passage_word_set:
            continue
        overlap = len(answer_words_set & passage_word_set)
        score = overlap / max(len(answer_words_set), 1)
        if score > best_score:
            best_score = score
            best = chunk_id
            best_text = " ".join(words)
    return best, best_score, best_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa_file", required=True, help="qa_train.jsonl or qa_val.jsonl")
    ap.add_argument("--chunk_meta", required=True, help="rag_index_v4/chunk_meta.jsonl")
    ap.add_argument("--output_file", required=True)
    ap.add_argument("--min_score", type=float, default=0.15,
                     help="Drop pairs below this overlap-recall score -- likely a bad/no match")
    args = ap.parse_args()

    print(f"Loading chunk_meta from {args.chunk_meta}")
    by_article = defaultdict(list)
    with open(args.chunk_meta, "r", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            by_article[m["article_id"]].append((m["chunk_id"], m["path"], m["word_start"], m["word_end"]))
    print(f"{len(by_article)} distinct articles in the passage index")

    n_rows = 0
    n_written = 0
    n_no_article = 0
    n_low_score = 0
    scores = []

    with open(args.qa_file, "r", encoding="utf-8") as f_in, \
         open(args.output_file, "w", encoding="utf-8") as f_out:
        for line in f_in:
            row = json.loads(line)
            n_rows += 1
            article_id = row.get("article_id")
            candidates = by_article.get(article_id)
            if not candidates:
                n_no_article += 1
                continue
            answer_words = set(normalize_words(row.get("answer", "")))
            if not answer_words:
                continue
            chunk_id, score, passage_text = best_matching_passage(answer_words, candidates)
            scores.append(score)
            if score < args.min_score:
                n_low_score += 1
                continue
            f_out.write(json.dumps({
                "id": row.get("id"),
                "question": row["question"],
                "positive_chunk_id": chunk_id,
                "positive_text": passage_text,
                "match_score": round(score, 4),
            }, ensure_ascii=False) + "\n")
            n_written += 1
            if n_rows % 5000 == 0:
                print(f"  processed {n_rows} rows, written {n_written}", flush=True)

    scores.sort()
    print(f"Done: {n_rows} rows -> {n_written} pairs written "
          f"({n_no_article} skipped: article not in index, "
          f"{n_low_score} skipped: match_score < {args.min_score})")
    if scores:
        n = len(scores)
        print(f"match_score distribution: min={scores[0]:.3f} p25={scores[n//4]:.3f} "
              f"median={scores[n//2]:.3f} p75={scores[3*n//4]:.3f} max={scores[-1]:.3f}")


if __name__ == "__main__":
    main()
