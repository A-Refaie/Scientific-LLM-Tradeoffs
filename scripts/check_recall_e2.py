#!/usr/bin/env python3
"""Task E2: standalone retrieval-quality check -- recall@k of the correct
source article in the top-k retrieved passages, over the full benchmark set.
CPU-only, no GPU/generation needed; run before committing GPU hours to the
full rag_baseline.py sweep, and reused to compare encoder checkpoints
(base MiniLM vs. finetune_rag_encoder.py output) on equal footing.
"""
import argparse
import json

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(1)
    counts = mask.sum(1).clamp(min=1e-9)
    return summed / counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rag_index_dir", required=True)
    ap.add_argument("--benchmark_file", required=True)
    ap.add_argument("--top_ks", type=int, nargs="+", default=[3, 5, 10])
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.benchmark_file)]
    questions = [r["question"] for r in rows]
    dois = [(r.get("doi") or "").replace("/", "_") for r in rows]
    print("n questions:", len(questions))

    with open(f"{args.rag_index_dir}/index_config.json") as f:
        index_config = json.load(f)
    embed_model = index_config["embed_model"]
    print("embed_model:", embed_model)

    meta = [json.loads(l) for l in open(f"{args.rag_index_dir}/chunk_meta.jsonl")]
    article_ids = np.array([m["article_id"] for m in meta])
    embeddings = np.load(f"{args.rag_index_dir}/chunk_embeddings.npy")
    print("index shape:", embeddings.shape)

    tokenizer = AutoTokenizer.from_pretrained(embed_model)
    model = AutoModel.from_pretrained(embed_model)
    model.eval()

    all_vecs = []
    bs = 128
    with torch.no_grad():
        for i in range(0, len(questions), bs):
            batch = questions[i:i + bs]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt")
            out = model(**enc)
            pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            all_vecs.append(pooled.numpy().astype("float32"))
            if i % 1280 == 0:
                print(f"  embedded {i}/{len(questions)}", flush=True)
    query_embeddings = np.concatenate(all_vecs, axis=0)

    max_k = max(args.top_ks)
    qbs = 256
    hits = {k: 0 for k in args.top_ks}
    for i in range(0, query_embeddings.shape[0], qbs):
        qb = query_embeddings[i:i + qbs]
        sims = qb @ embeddings.T
        idx = np.argsort(-sims, axis=1)[:, :max_k]
        for j in range(qb.shape[0]):
            retrieved_ordered = article_ids[idx[j]].tolist()
            for k in args.top_ks:
                if dois[i + j] in retrieved_ordered[:k]:
                    hits[k] += 1

    for k in args.top_ks:
        print(f"recall@{k}: {hits[k]}/{len(questions)} = {hits[k] / len(questions):.4f}")


if __name__ == "__main__":
    main()
