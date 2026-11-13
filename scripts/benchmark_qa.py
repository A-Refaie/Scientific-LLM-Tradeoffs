#!/usr/bin/env python3
import os
import re
import csv
import json
import argparse
from pathlib import Path
from datetime import datetime

import torch
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from evaluate import load as load_metric
from transformers import pipeline
from unsloth import FastLanguageModel

matplotlib.rcParams.update({"font.size": 10})

SYSTEM_PROMPT = (
    "You are an electrochemistry research assistant. "
    "Answer accurately and concisely using scientific language."
)

# Task A15: see the matching fix/comment in benchmark_qa_local.py -- prompt_from_row()
# below uses a hand-written pseudo-chat-template shared across all model families
# rather than each model's own tokenizer.apply_chat_template(). Base (untrained)
# models have no learned stop signal tied to it, leaking fabricated turn markers
# into `prediction` text at up to 45% for some Qwen base checkpoints -- including
# hallucinated closing-tag variants (e.g. "<|/assistant|>") that don't even appear in
# the real prompt template, confirmed via local repro 2026-08-06. A fixed literal list
# can't anticipate every such variant, so the backstop uses a regex instead.
TURN_MARKER_STOP_STRINGS = ["<|system|>", "<|user|>", "<|assistant|>",
                            "<|/system|>", "<|/user|>", "<|/assistant|>"]
TURN_MARKER_RE = re.compile(r"<\|/?[a-zA-Z_]+\|>")


def truncate_at_turn_marker(text: str) -> str:
    """Defensive backstop alongside stop_strings=TURN_MARKER_STOP_STRINGS: catches any
    <|...|>-shaped leak, not just the specific strings in the stop list above."""
    m = TURN_MARKER_RE.search(text)
    return (text[:m.start()] if m else text).rstrip()


def slugify(x: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(x).strip()).strip("_")


def append_csv_row(csv_path: Path, row: dict):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def count_jsonl(path):
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def load_jobs_jsonl(path):
    return load_jsonl(path)


def resolve_bool(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    if s in {"1", "true", "yes", "y", "on"}:
        return True
    if s in {"0", "false", "no", "n", "off"}:
        return False
    return v


def normalize_job(job):
    out = dict(job)
    for key in ["load_in_4bit", "load_in_8bit", "include_metadata", "dry_run"]:
        if key in out:
            out[key] = resolve_bool(out[key])
    return out


def merge_job_into_args(args, required_keys):
    selected_job = None
    if args.jobs_file:
        if args.task_index is None:
            env_idx = os.environ.get("SLURM_ARRAY_TASK_ID")
            if env_idx is None:
                raise ValueError("task_index not provided and SLURM_ARRAY_TASK_ID not set")
            args.task_index = int(env_idx)
        jobs = [normalize_job(j) for j in load_jobs_jsonl(args.jobs_file)]
        if args.task_index < 0 or args.task_index >= len(jobs):
            raise IndexError(f"task_index {args.task_index} out of range for {args.jobs_file}")
        selected_job = jobs[args.task_index]
        for k, v in selected_job.items():
            if not hasattr(args, k):
                setattr(args, k, v)
                continue
            cur = getattr(args, k)
            if cur is None or cur is False:
                setattr(args, k, v)
    missing = [k for k in required_keys if getattr(args, k, None) is None]
    if missing:
        raise ValueError(f"Missing required fields after jobs merge: {missing}")
    return args, selected_job


def load_model_and_tokenizer(model_name, max_seq_length=2048, load_in_4bit=False, load_in_8bit=True, dtype=None):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        dtype=dtype,
    )
    # Only fall back to eos_token when the tokenizer genuinely has no pad token --
    # see ft_qa_sft.py/benchmark_qa_local.py for why unconditionally overwriting it
    # breaks Llama-3.2-3B-Instruct specifically (produces ~41% empty generations).
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def build_pipe(model, tokenizer):
    return pipeline("text-generation", model=model, tokenizer=tokenizer, device_map="auto")


def prompt_from_row(row, include_metadata=False):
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
    return (
        f"<|system|>\n{SYSTEM_PROMPT}\n"
        f"<|user|>\n{meta}{row['question']}\n"
        f"<|assistant|>\n"
    )


def generate_answer(pipe, prompt, max_new_tokens=256):
    out = pipe(
        prompt,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        return_full_text=False,
        stop_strings=TURN_MARKER_STOP_STRINGS,  # task A15, see definition above
        tokenizer=pipe.tokenizer,
    )
    return truncate_at_turn_marker(out[0]["generated_text"].strip())


def compute_perplexity(model, tokenizer, texts, max_length=512):
    model.eval()
    vals = []
    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            outputs = model(**enc, labels=enc["input_ids"])
        vals.append(torch.exp(outputs.loss).item())
    return vals, sum(vals) / max(len(vals), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs_file", type=str, default=None)
    ap.add_argument("--task_index", type=int, default=None)

    ap.add_argument("--data_dir", type=str, default=None)
    ap.add_argument("--model_name", type=str, default=None)
    ap.add_argument("--model_path", type=str, default=None)
    ap.add_argument("--model_label", type=str, default=None)
    ap.add_argument("--results_root", type=str, default=None)
    ap.add_argument("--experiment_index", type=str, default=None)

    ap.add_argument("--run_name", type=str, default=None)
    ap.add_argument("--job_id", type=str, default=os.environ.get("SLURM_ARRAY_JOB_ID", "nojob"))
    ap.add_argument("--timestamp", type=str, default=None)

    ap.add_argument("--max_seq_length", type=int, default=2048)
    ap.add_argument("--eval_max_length", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=256)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--load_in_8bit", action="store_true")
    ap.add_argument("--include_metadata", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    args, selected_job = merge_job_into_args(args, ["data_dir", "results_root"])

    resolved_model = args.model_path or args.model_name
    if not resolved_model:
        raise ValueError("Either model_name or model_path must be provided")

    data_dir = Path(args.data_dir)
    benchmark_file = data_dir / "qa_benchmark.jsonl"
    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir not found: {data_dir}")
    if not benchmark_file.exists():
        raise FileNotFoundError(f"Missing benchmark file: {benchmark_file}")

    dataset_name = slugify(data_dir.name)
    model_base = args.model_label or Path(str(resolved_model)).name
    model_slug = slugify(model_base)
    timestamp = args.timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"bench__{dataset_name}__{model_slug}__job{args.job_id}__task{args.task_index if args.task_index is not None else 'na'}__{timestamp}"
    out_dir = Path(args.results_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(benchmark_file)
    questions = [r["question"] for r in rows]
    references = [r["answer"] for r in rows]

    run_params = {
        "task": "benchmarking",
        "run_name": run_name,
        "job_id": args.job_id,
        "timestamp": timestamp,
        "task_index": args.task_index,
        "jobs_file": args.jobs_file,
        "job_spec": selected_job,
        "dataset_name": dataset_name,
        "data_dir": str(data_dir),
        "benchmark_file": str(benchmark_file),
        "results_dir": str(out_dir),
        "model_name": args.model_name,
        "model_path": args.model_path,
        "resolved_model": resolved_model,
        "model_label": args.model_label,
        "model_slug": model_slug,
        "system_prompt": SYSTEM_PROMPT,
        "include_metadata": args.include_metadata,
        "max_seq_length": args.max_seq_length,
        "eval_max_length": args.eval_max_length,
        "max_new_tokens": args.max_new_tokens,
        "load_in_4bit": args.load_in_4bit,
        "load_in_8bit": args.load_in_8bit,
        "benchmark_examples": count_jsonl(benchmark_file),
        "dry_run": args.dry_run,
        "env": {
            "SLURM_JOB_ID": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "SLURM_ARRAY_TASK_ID": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    }

    with open(out_dir / "run_params.json", "w", encoding="utf-8") as f:
        json.dump(run_params, f, indent=2)

    if args.dry_run:
        print(json.dumps(run_params, indent=2))
        return

    model, tokenizer = load_model_and_tokenizer(
        model_name=resolved_model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        dtype=None,
    )

    ppl_list, ppl_mean = compute_perplexity(model, tokenizer, references, max_length=args.eval_max_length)
    pd.DataFrame({
        "id": [r.get("id", f"item_{i}") for i, r in enumerate(rows)],
        "perplexity": [round(x, 4) for x in ppl_list],
    }).to_csv(out_dir / "perplexity_results.csv", index=False)

    pipe = build_pipe(model, tokenizer)
    predictions = [
        generate_answer(pipe, prompt_from_row(r, include_metadata=args.include_metadata), max_new_tokens=args.max_new_tokens)
        for r in rows
    ]

    rouge = load_metric("rouge")
    bleu = load_metric("sacrebleu")
    bertscore = load_metric("bertscore")
    meteor = load_metric("meteor")

    rouge_res = rouge.compute(predictions=predictions, references=references, use_stemmer=True)
    bleu_res = bleu.compute(predictions=predictions, references=[[r] for r in references])
    bert_res = bertscore.compute(predictions=predictions, references=references, lang="en")
    meteor_vals = [meteor.compute(predictions=[p], references=[r])["meteor"] for p, r in zip(predictions, references)]

    bert_p = sum(bert_res["precision"]) / len(bert_res["precision"])
    bert_r = sum(bert_res["recall"]) / len(bert_res["recall"])
    bert_f1 = sum(bert_res["f1"]) / len(bert_res["f1"])
    meteor_avg = sum(meteor_vals) / len(meteor_vals)

    pd.DataFrame({
        "id": [r.get("id", f"item_{i}") for i, r in enumerate(rows)],
        "title": [r.get("title", "") for r in rows],
        "year": [r.get("year", "") for r in rows],
        "doi": [r.get("doi", "") for r in rows],
        "question": questions,
        "reference": references,
        "prediction": predictions,
    }).to_csv(out_dir / "generated_responses.csv", index=False)

    summary = pd.DataFrame([
        {"Metric": "Perplexity (lower better)", "Score": round(ppl_mean, 4)},
        {"Metric": "ROUGE-1", "Score": round(rouge_res["rouge1"].mid.fmeasure, 4)},
        {"Metric": "ROUGE-2", "Score": round(rouge_res["rouge2"].mid.fmeasure, 4)},
        {"Metric": "ROUGE-L", "Score": round(rouge_res["rougeL"].mid.fmeasure, 4)},
        {"Metric": "BLEU", "Score": round(bleu_res["score"] / 100.0, 4)},
        {"Metric": "BERTScore Precision", "Score": round(bert_p, 4)},
        {"Metric": "BERTScore Recall", "Score": round(bert_r, 4)},
        {"Metric": "BERTScore F1", "Score": round(bert_f1, 4)},
        {"Metric": "METEOR", "Score": round(meteor_avg, 4)},
    ])
    summary.to_csv(out_dir / "benchmark_summary.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    sub1 = summary[summary["Metric"].isin(["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "METEOR"])]
    axes[0].bar(sub1["Metric"], sub1["Score"])
    axes[0].set_title("Text metrics")
    axes[0].tick_params(axis="x", rotation=25)

    sub2 = summary[summary["Metric"].isin(["BERTScore Precision", "BERTScore Recall", "BERTScore F1"])]
    axes[1].bar(sub2["Metric"], sub2["Score"])
    axes[1].set_title("Semantic metrics")
    axes[1].tick_params(axis="x", rotation=25)

    sub3 = summary[summary["Metric"].isin(["Perplexity (lower better)"])]
    axes[2].bar(sub3["Metric"], sub3["Score"])
    axes[2].invert_yaxis()
    axes[2].set_title("Perplexity")
    axes[2].tick_params(axis="x", rotation=25)

    plt.suptitle(f"Electrochemistry QA benchmark: {model_slug}")
    plt.tight_layout()
    plt.savefig(out_dir / "benchmark_metrics.png", dpi=150, bbox_inches="tight")

    benchmark_meta = {
        **run_params,
        "metrics": {row["Metric"]: float(row["Score"]) for _, row in summary.iterrows()},
    }
    with open(out_dir / "benchmark_meta.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_meta, f, indent=2)

    with open(out_dir / "README_run.txt", "w", encoding="utf-8") as f:
        f.write(
            f"Run name: {run_name}\n"
            f"Model name: {args.model_name}\n"
            f"Model path: {args.model_path}\n"
            f"Resolved model: {resolved_model}\n"
            f"Model label: {args.model_label}\n"
            f"Dataset: {data_dir}\n"
            f"Output: {out_dir}\n"
            f"Benchmark file: {benchmark_file}\n"
            f"Job ID: {args.job_id}\n"
            f"Task index: {args.task_index}\n"
            f"Timestamp: {timestamp}\n"
        )

    if args.experiment_index:
        metrics = benchmark_meta["metrics"]
        append_csv_row(
            Path(args.experiment_index),
            {
                "task": "benchmarking",
                "run_name": run_name,
                "timestamp": timestamp,
                "job_id": args.job_id,
                "task_index": args.task_index,
                "dataset_name": dataset_name,
                "model_name": args.model_name or "",
                "model_path": args.model_path or "",
                "model_label": args.model_label or "",
                "results_dir": str(out_dir),
                "benchmark_examples": run_params["benchmark_examples"],
                "perplexity": metrics.get("Perplexity (lower better)"),
                "rouge1": metrics.get("ROUGE-1"),
                "rouge2": metrics.get("ROUGE-2"),
                "rougeL": metrics.get("ROUGE-L"),
                "bleu": metrics.get("BLEU"),
                "bertscore_f1": metrics.get("BERTScore F1"),
                "meteor": metrics.get("METEOR"),
            },
        )


if __name__ == "__main__":
    main()
