#!/usr/bin/env python3
"""Task E2 (encoder fine-tune): contrastively fine-tune the RAG retriever
encoder (base: sentence-transformers/all-MiniLM-L6-v2) on this project's own
corpus, using the (question, positive_passage) pairs from
build_rag_encoder_pairs.py.

Plain PyTorch, no sentence-transformers library (see build_rag_index.py's
docstring for why: it pulls transformers>=5.0, which breaks this project's
pinned transformers==4.57.6). Standard in-batch-negatives symmetric InfoNCE
("multiple negatives ranking loss") -- the same recipe sentence-transformers
itself uses internally, just written out directly: for a batch of B
(question, positive) pairs encoded by the same tower, the B x B
question-x-positive similarity matrix should be highest on its own diagonal;
every other pairing in the batch acts as a free negative.

Saves a HF-format checkpoint (model.save_pretrained + tokenizer.save_pretrained)
per epoch, directly loadable by build_rag_index.py's --embed_model as a local
path -- no other code changes needed to use the fine-tuned encoder.

Deliberately CPU-only friendly: this is a 22M-param model, and running it on
the CPU-only `batch` SLURM partition avoids competing with (or queuing behind)
this project's GPU-partition jobs, which had a multi-day backlog when this was
written (see FUTURE_TASKS.md task E2).
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


def mean_pool(last_hidden_state, attention_mask):
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = (last_hidden_state * mask).sum(1)
    counts = mask.sum(1).clamp(min=1e-9)
    return summed / counts


def encode(model, tokenizer, texts, device, max_length):
    enc = tokenizer(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    out = model(**enc)
    pooled = mean_pool(out.last_hidden_state, enc["attention_mask"])
    return F.normalize(pooled, p=2, dim=1)


def load_pairs(path):
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            pairs.append((r["question"], r["positive_text"]))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_pairs", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--base_model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--temperature", type=float, default=0.05)
    ap.add_argument("--max_length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print(f"Loading training pairs from {args.train_pairs}")
    pairs = load_pairs(args.train_pairs)
    print(f"{len(pairs)} training pairs")

    print(f"Loading base model {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModel.from_pretrained(args.base_model).to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    n_batches_per_epoch = len(pairs) // args.batch_size
    print(f"{n_batches_per_epoch} batches/epoch (batch_size={args.batch_size}, "
          f"{args.epochs} epochs, lr={args.lr}, temperature={args.temperature})")

    for epoch in range(args.epochs):
        indices = list(range(len(pairs)))
        random.shuffle(indices)
        epoch_loss, epoch_acc, n_seen = 0.0, 0.0, 0
        t0 = time.time()

        for b in range(n_batches_per_epoch):
            batch_idx = indices[b * args.batch_size:(b + 1) * args.batch_size]
            questions = [pairs[i][0] for i in batch_idx]
            positives = [pairs[i][1] for i in batch_idx]

            q_emb = encode(model, tokenizer, questions, device, args.max_length)
            p_emb = encode(model, tokenizer, positives, device, args.max_length)

            logits = q_emb @ p_emb.T / args.temperature
            labels = torch.arange(logits.shape[0], device=device)
            loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                acc = (logits.argmax(dim=1) == labels).float().mean().item()
            epoch_loss += loss.item()
            epoch_acc += acc
            n_seen += 1

            if b % 100 == 0:
                elapsed = time.time() - t0
                print(f"  epoch {epoch} batch {b}/{n_batches_per_epoch} "
                      f"loss={loss.item():.4f} in_batch_acc={acc:.3f} "
                      f"elapsed={elapsed:.0f}s", flush=True)

        print(f"=== Epoch {epoch} done: avg_loss={epoch_loss / n_seen:.4f} "
              f"avg_in_batch_acc={epoch_acc / n_seen:.3f} "
              f"time={time.time() - t0:.0f}s ===")

        epoch_dir = out_root / f"epoch_{epoch}"
        model.save_pretrained(epoch_dir)
        tokenizer.save_pretrained(epoch_dir)
        print(f"Saved checkpoint: {epoch_dir}")

    final_dir = out_root / "final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Saved final checkpoint: {final_dir}")


if __name__ == "__main__":
    main()
