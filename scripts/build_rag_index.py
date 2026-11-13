#!/usr/bin/env python3
"""Task E2: build a brute-force embedding index over the ingested article-chunk
corpus (Synthetic_data_v2_v4/output/chunks -- the same source text that fed
FT_ready_v2_v4's QA generation) for the RAG baseline in rag_baseline.py.

No FAISS/sentence-transformers dependency -- deliberately. `pip install
sentence-transformers` pulls in transformers>=5.0 which breaks this project's
pinned transformers==4.57.6 (required by unsloth<=5.3.0 and vllm<5) -- confirmed
by trying it (see FUTURE_TASKS.md's known-issues list, task E2). Embeddings are
computed with plain transformers AutoModel + manual mean-pooling instead, using
sentence-transformers/all-MiniLM-L6-v2's raw weights (its model card documents
this "usage without sentence-transformers" path). Even after the pilot-1 fix
below, FAISS still isn't needed: ~250k passages x 384 dims is a ~380MB matrix,
well within a brute-force numpy matmul's reach (retrieve_top_k in
rag_baseline.py batches the query side to bound peak memory).

Passage-level re-chunking (added after pilot 1, 2026-09-03): the corpus's
*.txt files are article-scale QA-generation inputs (median ~8,000 words, up to
~26,500), not retrieval-sized passages. Embedding a single 256-token-truncated
vector per file mostly captured each article's opening paragraph and nothing
past it -- a 20-item pilot got 1/20 correct-source-article hits in the top-3
(see FUTURE_TASKS.md task E2 for the full account). Each source file is now
split into overlapping word-count windows before embedding, and chunk_meta.jsonl
stores (path, word_start, word_end) offsets rather than embedding a truncated
whole-file vector -- rag_baseline.py re-slices the parent file by those offsets
at generation time to get each passage's actual text (not a truncated prefix).
"""
import os
os.environ.setdefault("HF_EVALUATE_OFFLINE", "1")

# Bug 12 (see benchmark_qa_local.py): IPv6 to huggingface.co is blackholed on
# this cluster -- force IPv4-only DNS before any HF/network call.
import socket
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_only_getaddrinfo(*args, **kwargs):
    return [r for r in _orig_getaddrinfo(*args, **kwargs) if r[0] == socket.AF_INET]
socket.getaddrinfo = _ipv4_only_getaddrinfo

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(1)
    counts = mask.sum(1).clamp(min=1e-9)
    return summed / counts


def split_into_passages(words, passage_words, overlap):
    """Sliding word-count window -> list of (start, end) index pairs."""
    n = len(words)
    if n <= passage_words:
        return [(0, n)]
    step = passage_words - overlap
    boundaries = []
    start = 0
    while start < n:
        end = min(start + passage_words, n)
        boundaries.append((start, end))
        if end == n:
            break
        start += step
    return boundaries


def embed_texts(texts, tokenizer, model, device, batch_size, max_length):
    all_vecs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True,
                             max_length=max_length, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            all_vecs.append(pooled.cpu().numpy().astype("float32"))
            if (i // batch_size) % 200 == 0:
                print(f"  embedded {i + len(batch)}/{len(texts)}", flush=True)
    return np.concatenate(all_vecs, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks_dir", required=True,
                     help="Directory of *.txt article-chunk files (e.g. .../Synthetic_data_v2_v4/output/chunks)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--max_length", type=int, default=256,
                     help="Embedding-model max token length (only affects the embedding vector; "
                          "the full passage word window is still used at generation time)")
    ap.add_argument("--passage_words", type=int, default=200,
                     help="Retrieval-passage size in words (source files are article-scale, "
                          "median ~8,000 words -- must be re-chunked, see module docstring)")
    ap.add_argument("--passage_overlap", type=int, default=40)
    ap.add_argument("--embed_model", default=EMBED_MODEL,
                     help="HF repo id or local checkpoint dir (e.g. a finetune_rag_encoder.py output)")
    args = ap.parse_args()

    chunks_dir = Path(args.chunks_dir)
    chunk_paths = sorted(chunks_dir.glob("*.txt"))
    if not chunk_paths:
        raise FileNotFoundError(f"No .txt chunk files found under {chunks_dir}")
    print(f"Found {len(chunk_paths)} article-chunk files under {chunks_dir}")

    texts, meta = [], []
    for p in chunk_paths:
        text = p.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        words = text.split()
        if not words:
            continue
        # chunk filenames are "<article_id>__<article_id>_<idx>.txt"
        article_id = p.stem.split("__")[0]
        for i, (start, end) in enumerate(split_into_passages(words, args.passage_words, args.passage_overlap)):
            texts.append(" ".join(words[start:end]))
            meta.append({
                "chunk_id": f"{p.stem}_p{i}",
                "article_id": article_id,
                "path": str(p),
                "word_start": start,
                "word_end": end,
            })
    print(f"{len(chunk_paths)} article-chunk files -> {len(texts)} retrieval passages "
          f"(passage_words={args.passage_words}, overlap={args.passage_overlap})")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading embedding model {args.embed_model} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(args.embed_model)
    model = AutoModel.from_pretrained(args.embed_model).to(device)

    print(f"Embedding {len(texts)} passages (batch_size={args.batch_size}, max_length={args.max_length})...")
    embeddings = embed_texts(texts, tokenizer, model, device,
                              batch_size=args.batch_size, max_length=args.max_length)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "chunk_embeddings.npy", embeddings)
    with open(out_dir / "chunk_meta.jsonl", "w", encoding="utf-8") as f:
        for m in meta:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    with open(out_dir / "index_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "embed_model": args.embed_model,
            "n_source_files": len(chunk_paths),
            "n_passages": len(texts),
            "embedding_dim": int(embeddings.shape[1]),
            "embed_max_length": args.max_length,
            "passage_words": args.passage_words,
            "passage_overlap": args.passage_overlap,
            "chunks_dir": str(chunks_dir),
        }, f, indent=2)
    print(f"Wrote index: {embeddings.shape} embeddings -> {out_dir}")


if __name__ == "__main__":
    main()
