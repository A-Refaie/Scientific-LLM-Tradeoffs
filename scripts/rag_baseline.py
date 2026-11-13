#!/usr/bin/env python3
"""Task E2: RAG baseline -- retrieval-augmented generation over the same
article-chunk corpus used to build FT_ready_v2_v4, with NO fine-tuning.

For each benchmark question: embed it with the same encoder used to build the
index (build_rag_index.py), retrieve the top-k most similar retrieval-sized
passages (brute-force cosine similarity -- see build_rag_index.py's docstring
for why no FAISS, and for why the corpus is passage-split rather than embedded
as its original article-scale files), prepend them as context, and generate
with a base (non-fine-tuned) model.
Reuses benchmark_qa_local.py's model-loading, chat-template-leak handling
(TURN_MARKER_STOP_STRINGS/truncate_at_turn_marker, task A15), and metrics
(ROUGE/BLEU/BERTScore/METEOR) so results are directly comparable to the E1
base-model baselines and drop into aggregate_benchmark_results.py unchanged.

Perplexity is computed identically to benchmark_qa_local.py: it scores the
*reference* answer text alone (no prompt/context involved), so it is
unaffected by retrieval and remains comparable across all baselines.
"""
import os
os.environ.setdefault("HF_EVALUATE_OFFLINE", "1")

import socket
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_only_getaddrinfo(*args, **kwargs):
    return [r for r in _orig_getaddrinfo(*args, **kwargs) if r[0] == socket.AF_INET]
socket.getaddrinfo = _ipv4_only_getaddrinfo

import unsloth  # noqa: F401 -- must be imported before transformers (unsloth requirement)
import argparse
import gc
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from evaluate import load as load_metric
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_qa_local import (  # noqa: E402
    TURN_MARKER_STOP_STRINGS,
    THINK_SUPPRESS_SUFFIX,
    truncate_at_turn_marker,
    load_jsonl,
    load_model_and_tokenizer,
    build_pipe,
    is_deepseek_reasoning_model,
    compute_perplexity,
    slugify,
    _resolve_model_path,
)
from data_prep_qa import classify_question_type  # noqa: E402

import unsloth.models._utils as _unsloth_utils
import unsloth.models.vision as _unsloth_vision
_noop = lambda *a, **kw: None  # noqa: E731
_unsloth_utils.get_statistics = _noop
_unsloth_vision.get_statistics = _noop

RAG_SYSTEM_PROMPT = (
    "You are an electrochemistry research assistant. Answer accurately and "
    "concisely using scientific language, grounded in the provided context. "
    "If the context does not contain the answer, use your own knowledge."
)

DEFAULTS = {
    "model_name": "unsloth/Qwen2.5-7B-Instruct",
    "model_path": None,
    "benchmark_file": "/work/data/FT_ready_v2_v4/qa_benchmark.jsonl",
    "rag_index_dir": "/work/data/rag_index_v4",
    "output_dir": "/work/benchmark_results/e2_rag_baseline",
    "max_items": None,
    "top_k": 3,
    "max_seq_length": 2048,
    "eval_max_length": 2048,
    "max_new_tokens": 128,
    "load_in_4bit": True,
    "load_in_8bit": False,
    "batch_size": 16,
    "include_metadata": True,
    "embed_max_length": 256,
    "embed_batch_size": 64,
}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=None)
    ap.add_argument("--model_name", type=str, default=None)
    ap.add_argument("--model_path", type=str, default=None)
    ap.add_argument("--benchmark_file", type=str, default=None)
    ap.add_argument("--rag_index_dir", type=str, default=None)
    ap.add_argument("--output_dir", type=str, default=None)
    ap.add_argument("--max_items", type=int, default=None)
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--max_seq_length", type=int, default=None)
    ap.add_argument("--eval_max_length", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=None)
    ap.add_argument("--load_in_4bit", action="store_true", default=None)
    ap.add_argument("--load_in_8bit", action="store_true", default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--include_metadata", action="store_true", default=None)
    args = ap.parse_args()

    cfg = dict(DEFAULTS)
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg.update(json.load(f))
    for key in DEFAULTS:
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    return cfg


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(1)
    counts = mask.sum(1).clamp(min=1e-9)
    return summed / counts


def load_rag_index(rag_index_dir):
    rag_index_dir = Path(rag_index_dir)
    embeddings = np.load(rag_index_dir / "chunk_embeddings.npy")
    meta = []
    with open(rag_index_dir / "chunk_meta.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            meta.append(json.loads(line))
    with open(rag_index_dir / "index_config.json", "r", encoding="utf-8") as f:
        index_config = json.load(f)
    if len(meta) != embeddings.shape[0]:
        raise ValueError(
            f"chunk_meta.jsonl ({len(meta)} rows) / chunk_embeddings.npy "
            f"({embeddings.shape[0]} rows) count mismatch -- rebuild the index"
        )
    return embeddings, meta, index_config


def embed_queries(questions, embed_model_name, device, batch_size, max_length):
    tokenizer = AutoTokenizer.from_pretrained(embed_model_name)
    model = AutoModel.from_pretrained(embed_model_name).to(device)
    model.eval()
    all_vecs = []
    with torch.no_grad():
        for i in range(0, len(questions), batch_size):
            batch = questions[i:i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True,
                             max_length=max_length, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            out = model(**enc)
            pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            all_vecs.append(pooled.cpu().numpy().astype("float32"))
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(all_vecs, axis=0)


def retrieve_top_k(query_embeddings, chunk_embeddings, top_k, query_batch_size=512):
    # Both sides are L2-normalized (see build_rag_index.py), so a plain dot
    # product is cosine similarity -- no ANN index needed. Batched over
    # queries: post-passage-split (task E2 pilot-1 fix) the corpus is ~250k
    # passages, so one all-at-once matmul would materialize an (n_queries x
    # 250k) float32 matrix -- ~9GB for the full 8,936-item benchmark.
    top_idx_parts, top_scores_parts = [], []
    for i in range(0, query_embeddings.shape[0], query_batch_size):
        batch = query_embeddings[i:i + query_batch_size]
        sims = batch @ chunk_embeddings.T
        idx = np.argsort(-sims, axis=1)[:, :top_k]
        scores = np.take_along_axis(sims, idx, axis=1)
        top_idx_parts.append(idx)
        top_scores_parts.append(scores)
    return np.concatenate(top_idx_parts, axis=0), np.concatenate(top_scores_parts, axis=0)


_chunk_word_cache = {}


def load_passage_text(path, word_start, word_end):
    # chunk_meta.jsonl (built by build_rag_index.py) stores word-offset
    # windows into the parent article-scale file, not standalone passage
    # files -- re-slice the parent's word list rather than re-reading per
    # passage (many passages per parent file, so this cache matters).
    if path not in _chunk_word_cache:
        text = Path(path).read_text(encoding="utf-8", errors="ignore").strip()
        _chunk_word_cache[path] = text.split()
    return " ".join(_chunk_word_cache[path][word_start:word_end])


def build_rag_prompt(row, retrieved_texts, include_metadata, suppress_think):
    meta = ""
    if include_metadata:
        parts = []
        if row.get("title"):
            parts.append(f"Title: {row['title']}")
        if row.get("year"):
            parts.append(f"Year: {row['year']}")
        if row.get("doi"):
            parts.append(f"DOI: {row['doi']}")
        if parts:
            meta = "\n".join(parts) + "\n\n"
    context_block = "\n\n".join(f"[Context {i + 1}]\n{t}" for i, t in enumerate(retrieved_texts))
    prompt = (
        f"<|system|>\n{RAG_SYSTEM_PROMPT}\n"
        f"<|user|>\n{meta}Context:\n{context_block}\n\nQuestion: {row['question']}\n"
        f"<|assistant|>\n"
    )
    if suppress_think:
        prompt += THINK_SUPPRESS_SUFFIX
    return prompt


def main():
    cfg = parse_args()

    benchmark_path = Path(cfg["benchmark_file"])
    if not benchmark_path.exists():
        raise FileNotFoundError(f"benchmark_file not found: {benchmark_path}")
    rows = load_jsonl(benchmark_path)
    if cfg["max_items"]:
        rows = rows[: cfg["max_items"]]
    if not rows:
        raise ValueError("No rows loaded from benchmark file")

    questions = [r["question"] for r in rows]
    references = [r["answer"] for r in rows]

    print(f"Loading RAG index from {cfg['rag_index_dir']}")
    chunk_embeddings, chunk_meta, index_config = load_rag_index(cfg["rag_index_dir"])
    embed_model_name = index_config["embed_model"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Embedding {len(questions)} questions with {embed_model_name}")
    query_embeddings = embed_queries(
        questions, embed_model_name, device,
        batch_size=cfg["embed_batch_size"], max_length=cfg["embed_max_length"],
    )

    print(f"Retrieving top-{cfg['top_k']} chunks per question")
    top_idx, top_scores = retrieve_top_k(query_embeddings, chunk_embeddings, cfg["top_k"])

    row_contexts = []
    retrieved_records = []
    for i, r in enumerate(rows):
        idxs = top_idx[i].tolist()
        scores = top_scores[i].tolist()
        chunk_texts, chunk_ids = [], []
        for idx in idxs:
            m = chunk_meta[idx]
            chunk_texts.append(load_passage_text(m["path"], m["word_start"], m["word_end"]))
            chunk_ids.append(m["chunk_id"])
        row_contexts.append(chunk_texts)
        retrieved_records.append({
            "id": r.get("id", f"item_{i}"),
            "question": r["question"],
            "retrieved_chunk_ids": chunk_ids,
            "retrieved_scores": [round(s, 4) for s in scores],
        })

    dataset_name = slugify(benchmark_path.stem)
    resolved_model = _resolve_model_path(cfg["model_path"] or cfg["model_name"])
    model_base = Path(str(resolved_model)).name
    model_slug = slugify(model_base) + f"__rag_top{cfg['top_k']}"
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    out_dir = Path(cfg["output_dir"]) / f"{dataset_name}__{model_slug}__{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "retrieved_chunks.jsonl", "w", encoding="utf-8") as f:
        for rec in retrieved_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    suppress_think = is_deepseek_reasoning_model(resolved_model)

    run_params = {
        "task": "E2_rag_baseline",
        "benchmark_file": str(benchmark_path),
        "rag_index_dir": str(cfg["rag_index_dir"]),
        "embed_model": embed_model_name,
        "top_k": cfg["top_k"],
        "passage_words": index_config.get("passage_words"),
        "passage_overlap": index_config.get("passage_overlap"),
        "output_dir": str(out_dir),
        "model_name": cfg["model_name"],
        "model_path": cfg["model_path"],
        "resolved_model": resolved_model,
        "model_label": model_slug,
        "max_items": cfg["max_items"],
        "include_metadata": cfg["include_metadata"],
        "max_seq_length": cfg["max_seq_length"],
        "eval_max_length": cfg["eval_max_length"],
        "max_new_tokens": cfg["max_new_tokens"],
        "load_in_4bit": cfg["load_in_4bit"],
        "load_in_8bit": cfg["load_in_8bit"],
        "batch_size": cfg["batch_size"],
        "benchmark_examples": len(rows),
        "suppress_think": suppress_think,
        "env": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES")},
    }
    with open(out_dir / "run_params.json", "w", encoding="utf-8") as f:
        json.dump(run_params, f, indent=2)

    print(f"Loading model: {resolved_model}")
    model, tokenizer = load_model_and_tokenizer(
        model_name=resolved_model,
        max_seq_length=cfg["max_seq_length"],
        load_in_4bit=cfg["load_in_4bit"],
        load_in_8bit=cfg["load_in_8bit"],
        dtype=None,
    )

    print("Computing perplexity (reference-only, identical to benchmark_qa_local.py)...")
    ppl_list, ppl_mean, bpc_list, bpc_mean = compute_perplexity(
        model, tokenizer, references, max_length=cfg["eval_max_length"]
    )
    pd.DataFrame({
        "id": [r.get("id", f"item_{i}") for i, r in enumerate(rows)],
        "perplexity": [round(x, 4) for x in ppl_list],
        "bits_per_char": [round(x, 4) for x in bpc_list],
    }).to_csv(out_dir / "perplexity_results.csv", index=False)

    print("Generating RAG-conditioned answers...")
    if suppress_think:
        print("[A28] DeepSeek reasoning model detected -- suppressing <think> block")
    pipe = build_pipe(model, tokenizer)

    prompts = [
        build_rag_prompt(r, row_contexts[i], cfg["include_metadata"], suppress_think)
        for i, r in enumerate(rows)
    ]

    # Safety net: chemistry text (formulas, units, subscripts) tokenizes worse
    # than plain word count suggests -- pilot 1 hit 2,389 actual tokens against
    # a ~1,350-token estimate from 3x300-word chunks, overflowing
    # max_seq_length=2048 and crashing the whole batched pipe() call (no
    # per-item isolation). Passage-level chunking (see build_rag_index.py)
    # makes this rare now, but truncate from the left (drop earliest context,
    # not the question/<|assistant|> marker) so an occasional long item
    # still degrades gracefully instead of taking down the batch
    # instead of taking down the batch.
    tokenizer.truncation_side = "left"
    outputs = pipe(
        prompts,
        max_new_tokens=cfg["max_new_tokens"],
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        batch_size=cfg["batch_size"],
        return_full_text=False,
        stop_strings=TURN_MARKER_STOP_STRINGS,
        tokenizer=tokenizer,
        truncation=True,
        max_length=cfg["max_seq_length"] - cfg["max_new_tokens"],
    )
    predictions = [truncate_at_turn_marker(o[0]["generated_text"].strip()) for o in outputs]

    print("Computing metrics...")
    rouge = load_metric("rouge")
    bleu = load_metric("sacrebleu")
    bertscore = load_metric("bertscore")
    meteor = load_metric("meteor")

    rouge_res = rouge.compute(predictions=predictions, references=references, use_stemmer=True)
    bleu_res = bleu.compute(predictions=predictions, references=[[r] for r in references])
    bert_res = bertscore.compute(predictions=predictions, references=references, lang="en")
    meteor_vals = [meteor.compute(predictions=[p], references=[r])["meteor"]
                   for p, r in zip(predictions, references)]

    bert_p = sum(bert_res["precision"]) / len(bert_res["precision"])
    bert_r = sum(bert_res["recall"]) / len(bert_res["recall"])
    bert_f1 = sum(bert_res["f1"]) / len(bert_res["f1"])
    meteor_avg = sum(meteor_vals) / len(meteor_vals)

    question_types = [r.get("question_type") or classify_question_type(r["question"]) for r in rows]

    pd.DataFrame({
        "id": [r.get("id", f"item_{i}") for i, r in enumerate(rows)],
        "title": [r.get("title", "") for r in rows],
        "year": [r.get("year", "") for r in rows],
        "doi": [r.get("doi", "") for r in rows],
        "question": questions,
        "question_type": question_types,
        "reference": references,
        "prediction": predictions,
        "retrieved_chunk_ids": ["|".join(rec["retrieved_chunk_ids"]) for rec in retrieved_records],
    }).to_csv(out_dir / "generated_responses.csv", index=False)

    rouge1_score = float(rouge_res["rouge1"])
    rouge2_score = float(rouge_res["rouge2"])
    rougeL_score = float(rouge_res["rougeL"])

    summary = pd.DataFrame([
        {"Metric": "Perplexity (lower better, NOT cross-tokenizer comparable)", "Score": round(ppl_mean, 4)},
        {"Metric": "Bits-per-char (lower better, cross-tokenizer comparable)", "Score": round(bpc_mean, 4)},
        {"Metric": "ROUGE-1", "Score": round(rouge1_score, 4)},
        {"Metric": "ROUGE-2", "Score": round(rouge2_score, 4)},
        {"Metric": "ROUGE-L", "Score": round(rougeL_score, 4)},
        {"Metric": "BLEU", "Score": round(bleu_res["score"] / 100.0, 4)},
        {"Metric": "BERTScore Precision", "Score": round(bert_p, 4)},
        {"Metric": "BERTScore Recall", "Score": round(bert_r, 4)},
        {"Metric": "BERTScore F1", "Score": round(bert_f1, 4)},
        {"Metric": "METEOR", "Score": round(meteor_avg, 4)},
    ])
    summary.to_csv(out_dir / "benchmark_summary.csv", index=False)

    category_rows = []
    by_category = defaultdict(list)
    for qtype, pred, ref in zip(question_types, predictions, references):
        by_category[qtype].append((pred, ref))
    for qtype, pairs in sorted(by_category.items()):
        cat_preds = [p for p, _ in pairs]
        cat_refs = [r for _, r in pairs]
        cat_rouge = rouge.compute(predictions=cat_preds, references=cat_refs, use_stemmer=True)
        cat_bleu = bleu.compute(predictions=cat_preds, references=[[r] for r in cat_refs])
        cat_bert = bertscore.compute(predictions=cat_preds, references=cat_refs, lang="en")
        cat_meteor_vals = [meteor.compute(predictions=[p], references=[r])["meteor"]
                            for p, r in zip(cat_preds, cat_refs)]
        category_rows.append({
            "question_type": qtype,
            "n_items": len(pairs),
            "rouge1": round(float(cat_rouge["rouge1"]), 4),
            "rouge2": round(float(cat_rouge["rouge2"]), 4),
            "rougeL": round(float(cat_rouge["rougeL"]), 4),
            "bleu": round(cat_bleu["score"] / 100.0, 4),
            "bertscore_f1": round(sum(cat_bert["f1"]) / len(cat_bert["f1"]), 4),
            "meteor": round(sum(cat_meteor_vals) / len(cat_meteor_vals), 4),
        })
    pd.DataFrame(category_rows).to_csv(out_dir / "benchmark_summary_by_category.csv", index=False)

    benchmark_meta = {**run_params, "metrics": {row["Metric"]: float(row["Score"]) for _, row in summary.iterrows()}}
    with open(out_dir / "benchmark_meta.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_meta, f, indent=2)

    print(f"Done. Results in: {out_dir}")


if __name__ == "__main__":
    main()
