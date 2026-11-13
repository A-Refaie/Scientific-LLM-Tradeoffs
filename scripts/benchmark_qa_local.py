#!/usr/bin/env python3
import os
# Bug 7: evaluate.load() hangs without offline flag (metrics are cached locally)
os.environ.setdefault("HF_EVALUATE_OFFLINE", "1")

# Bug 12: IPv6 to huggingface.co is blackholed on this machine (DNS returns AAAA,
# connection hangs instead of failing fast) while IPv4 works fine. Unsloth's HF
# availability check exhausts its 120s retry budget on the IPv6 attempt alone.
# Force IPv4-only DNS resolution process-wide before any HF/network call happens.
import socket
_orig_getaddrinfo = socket.getaddrinfo
def _ipv4_only_getaddrinfo(*args, **kwargs):
    return [r for r in _orig_getaddrinfo(*args, **kwargs) if r[0] == socket.AF_INET]
socket.getaddrinfo = _ipv4_only_getaddrinfo

import unsloth
import re
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from datetime import datetime
import gc
import torch
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from evaluate import load as load_metric
from transformers import pipeline
from unsloth import FastLanguageModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_prep_qa import classify_question_type  # noqa: E402 -- task A4

# Bug 8: Unsloth telemetry times out on local machines — patch after all imports
import unsloth.models._utils as _unsloth_utils
import unsloth.models.vision as _unsloth_vision
_noop = lambda *a, **kw: None  # noqa: E731
_unsloth_utils.get_statistics = _noop
_unsloth_vision.get_statistics = _noop

matplotlib.rcParams.update({"font.size": 10})


def _resolve_model_path(model_name: str) -> str:
    """Return local HF cache snapshot path if available (Bug 9 fix)."""
    if Path(model_name).exists():
        return model_name
    cache_root = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
    slug = "models--" + model_name.replace("/", "--")
    snapshots_dir = cache_root / slug / "snapshots"
    if snapshots_dir.is_dir():
        snapshots = sorted(snapshots_dir.iterdir())
        if snapshots:
            resolved = snapshots[-1]
            has_tokenizer = (resolved / "tokenizer.json").exists() or (resolved / "tokenizer_config.json").exists()
            if not has_tokenizer:
                print(f"[benchmark] Local cache for '{model_name}' at {resolved} is missing tokenizer files "
                      f"(incomplete download) — ignoring cache, downloading from hub instead.")
                return model_name
            print(f"[benchmark] Resolved '{model_name}' → local cache: {resolved}")
            return str(resolved)
    return model_name


# ==========================
# DEFAULTS — overridden by --config <file.json> and/or individual CLI flags.
# See bench_configs/*.json for one config file per model.
# ==========================
models_to_benchmark = [
    "unsloth/Phi-4-mini-instruct",
]

# Path to your benchmark QA file (JSONL with question/answer, and optional title/year/doi)
BENCHMARK_FILE = r"data/mini_workflow/FT_ready_1000/qa_benchmark.jsonl"

# Either a HF model name, or a local model directory from fine-tuning
MODEL_NAME = None  # e.g. "microsoft/Phi-4-mini-instruct"
MODEL_PATH = None  # e.g. "/path/to/your/fine-tuned/model" (overrides MODEL_NAME if set)
MODEL_LABEL = None  # optional override for benchmark_meta.json's "model_label" (default:
                     # derived from MODEL_PATH/MODEL_NAME's basename, which collides when
                     # multiple runs share a bare checkpoint dir name, e.g. "checkpoint-6543")

# Where to put the results (a subfolder with timestamp will be created inside)
OUTPUT_DIR = r"data/mini_workflow/benchmark_results"

# Limit to first N items for fast runs; set to None to use all
MAX_ITEMS = 50

# Sequence / generation settings — must match fine-tuning (Bug 10: no 8-bit)
MAX_SEQ_LENGTH = 2048
EVAL_MAX_LENGTH = 2048
MAX_NEW_TOKENS = 128
LOAD_IN_4BIT = True
LOAD_IN_8BIT = False
# Task A6: when set, main() runs perplexity-only (no generation / text metrics)
# against BENCHMARK_FILE -- for external datasets (e.g. ChemLit-QA, see
# scripts/build_external_benchmark.py) that don't share our prompt format /
# aren't meant for ROUGE-style comparison, just generalization-beyond-training-
# distribution perplexity.
EXTERNAL_BENCHMARK = False
INCLUDE_METADATA = True
BATCH_SIZE = 2  # was hardcoded at the pipe() call site; badly underuses a 44GB L40S
                # for a 3-7B 4-bit model -- a full 8,481-item run timed out at 6h with
                # this default (task A15 re-benchmark, 2026-08-06). Now config-overridable.

SYSTEM_PROMPT = (
    "You are an electrochemistry research assistant. "
    "Answer accurately and concisely using scientific language."
)

# Task A15: prompt_from_row() below uses a hand-written pseudo-chat-template
# (<|system|>/<|user|>/<|assistant|>) shared across all model families rather than
# each model's own tokenizer.apply_chat_template(). Fine-tuned models are trained on
# this exact literal string (see ft_qa_sft.py) and learn where it ends, but base
# (untrained) models have never seen it and have no learned stop signal tied to it --
# confirmed empirically via a project-wide grep for these literal markers leaking into
# `prediction` text at up to 45% for some Qwen base checkpoints (near 0% for
# Llama/Mistral). Bounding generation explicitly at the next turn marker fixes this
# for every model without touching the fine-tuned path (which already works).
#
# Local repro (2026-08-06, unsloth/Qwen2.5-7B-Instruct, load_in_4bit=True, matching
# production config exactly) showed the model doesn't just leak the literal opening
# markers below -- it also hallucinates closing-tag variants that don't even appear
# anywhere in the real prompt template (e.g. "<|/assistant|>"), apparently improvised
# from general open/close-tag conventions seen in pretraining rather than anything it
# learned about this specific template. A fixed literal list can't anticipate every
# such variant, so the defensive backstop below uses a regex covering the whole
# <|...|> family instead of only the enumerated stop_strings.
#
# Widened further (task E2, 2026-09-03): a well-formed-closing regex
# (`<\|/?[a-zA-Z_]+\|>`) still missed 0.75-1% of items in a RAG baseline run --
# further hallucinated variants that don't even close the tag properly
# (`<|/assistant>` missing the final pipe, `<|\assistant|>` with a backslash,
# or generation simply hitting max_new_tokens mid-tag with no closer at all,
# e.g. a bare trailing `<|`). Confirmed via re-scoring with these fragments
# stripped that this had zero effect on ROUGE/BERTScore to 4 decimal places
# (same "small leak rate, negligible metric impact" pattern as task B8) --
# fixed anyway since the underlying regex gap is real and cheap to close.
# `<|` itself essentially never appears in genuine electrochemistry answer
# text, so truncating everything from its first occurrence onward is safe.
TURN_MARKER_STOP_STRINGS = ["<|system|>", "<|user|>", "<|assistant|>",
                            "<|/system|>", "<|/user|>", "<|/assistant|>"]
TURN_MARKER_RE = re.compile(r"<\|.*", re.DOTALL)


def truncate_at_turn_marker(text: str) -> str:
    """Defensive backstop alongside stop_strings=TURN_MARKER_STOP_STRINGS: truncates
    at the first leaked turn-marker-shaped token (any <|... pattern, not just the
    specific strings in the stop list above, and not requiring a well-formed
    closing tag) if one slips through anyway -- e.g. a hallucinated variant
    stop_strings wasn't told to watch for, or a transformers version where
    stop_strings matching has edge cases."""
    m = TURN_MARKER_RE.search(text)
    return (text[:m.start()] if m else text).rstrip()


def _load_config_and_apply_overrides():
    """Load --config <file.json> (if given) and apply individual CLI overrides
    on top of the module-level defaults above. Keeps main()'s body unchanged —
    it just reads these same globals."""
    import argparse
    global models_to_benchmark, BENCHMARK_FILE, MODEL_NAME, MODEL_PATH, MODEL_LABEL, OUTPUT_DIR
    global MAX_ITEMS, MAX_SEQ_LENGTH, EVAL_MAX_LENGTH, MAX_NEW_TOKENS
    global LOAD_IN_4BIT, LOAD_IN_8BIT, INCLUDE_METADATA, BATCH_SIZE, EXTERNAL_BENCHMARK

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default=None,
                     help="JSON file with any of: model_name, model_path, model_label, "
                          "benchmark_file, output_dir, max_items, max_seq_length, "
                          "eval_max_length, max_new_tokens, load_in_4bit, load_in_8bit, "
                          "include_metadata, batch_size")
    ap.add_argument("--model_name", type=str, default=None)
    ap.add_argument("--model_path", type=str, default=None)
    ap.add_argument("--model_label", type=str, default=None)
    ap.add_argument("--benchmark_file", type=str, default=None)
    ap.add_argument("--output_dir", type=str, default=None)
    ap.add_argument("--max_items", type=int, default=None)
    ap.add_argument("--max_seq_length", type=int, default=None)
    ap.add_argument("--eval_max_length", type=int, default=None)
    ap.add_argument("--max_new_tokens", type=int, default=None)
    ap.add_argument("--load_in_4bit", action="store_true", default=None)
    ap.add_argument("--load_in_8bit", action="store_true", default=None)
    ap.add_argument("--include_metadata", action="store_true", default=None)
    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--external_benchmark", action="store_true", default=None,
                     help="Task A6: run perplexity-only against benchmark_file "
                          "(no generation, no ROUGE/BLEU/BERTScore/METEOR)")
    args = ap.parse_args()

    cfg = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    def pick(key, cli_val, current):
        if cli_val is not None:
            return cli_val
        if key in cfg:
            return cfg[key]
        return current

    MODEL_NAME = pick("model_name", args.model_name, MODEL_NAME)
    MODEL_PATH = pick("model_path", args.model_path, MODEL_PATH)
    MODEL_LABEL = pick("model_label", args.model_label, MODEL_LABEL)
    BENCHMARK_FILE = pick("benchmark_file", args.benchmark_file, BENCHMARK_FILE)
    OUTPUT_DIR = pick("output_dir", args.output_dir, OUTPUT_DIR)
    MAX_ITEMS = pick("max_items", args.max_items, MAX_ITEMS)
    MAX_SEQ_LENGTH = pick("max_seq_length", args.max_seq_length, MAX_SEQ_LENGTH)
    EVAL_MAX_LENGTH = pick("eval_max_length", args.eval_max_length, EVAL_MAX_LENGTH)
    MAX_NEW_TOKENS = pick("max_new_tokens", args.max_new_tokens, MAX_NEW_TOKENS)
    LOAD_IN_4BIT = pick("load_in_4bit", args.load_in_4bit, LOAD_IN_4BIT)
    LOAD_IN_8BIT = pick("load_in_8bit", args.load_in_8bit, LOAD_IN_8BIT)
    INCLUDE_METADATA = pick("include_metadata", args.include_metadata, INCLUDE_METADATA)
    BATCH_SIZE = pick("batch_size", args.batch_size, BATCH_SIZE)
    EXTERNAL_BENCHMARK = pick("external_benchmark", args.external_benchmark, EXTERNAL_BENCHMARK)

    models_to_benchmark = [MODEL_PATH or MODEL_NAME] if (MODEL_PATH or MODEL_NAME) else models_to_benchmark


# ==========================
# HELPER FUNCTIONS
# ==========================

def slugify(x: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(x).strip()).strip("_")

def load_jsonl(path: Path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def load_model_and_tokenizer(model_name, max_seq_length=2048,
                             load_in_4bit=False, load_in_8bit=True,
                             dtype=None):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        dtype=dtype,
    )
    # Bug 11: LoRA adapter weights default to float32; base model is bfloat16.
    # Cast the whole model to bfloat16 to avoid dtype mismatch at forward pass.
    if not load_in_4bit and not load_in_8bit:
        model = model.to(torch.bfloat16)
    # Only fall back to eos_token when the tokenizer genuinely has no pad token --
    # see the matching fix/comment in ft_qa_sft.py for why unconditionally
    # overwriting it breaks Llama-3.2-3B-Instruct specifically (real, distinct pad
    # token <|finetune_right_pad_id|> not set as `pad_token` by default; forcing
    # pad==eos made every padded position look like end-of-generation, producing
    # ~41% empty outputs at benchmark time -- confirmed this script independently
    # re-introduces the same bug regardless of what's patched in a checkpoint's
    # saved tokenizer_config.json, since it runs on every load).
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer

def build_pipe(model, tokenizer):
    return pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map="auto",  # multi-GPU allowed
    )

def is_deepseek_reasoning_model(model_name_or_path) -> bool:
    """Task A28: DeepSeek-R1-Distill models emit a <think>...</think> reasoning
    block before their actual answer regardless of this project's fine-tuning
    (the pseudo-chat-template in prompt_from_row() has no learned stop signal for
    it). At this project's standard max_new_tokens=128, a large fraction of
    generations (26-50% across the 3 A24 multi-seed checkpoints, confirmed
    directly against generated_responses.csv) exhaust the whole budget inside
    <think> and never emit an answer at all."""
    return "deepseek" in str(model_name_or_path).lower()

# Task A28 fix: DeepSeek-R1-Distill-Llama-8B's <think>/</think> are real vocabulary
# tokens (128013/128014, confirmed via tokenizer_config.json's added_tokens_decoder),
# not special/skip-on-decode tokens, so they show up literally in `prediction` text
# when the model spends its whole budget there. Pre-filling an already-closed,
# empty reasoning block after <|assistant|> is the standard community technique for
# skipping R1-distill's reasoning step at inference time -- the model sees the block
# as already finished and continues straight into the answer instead of opening a
# new one. Prompt-only, no retraining needed.
THINK_SUPPRESS_SUFFIX = "<think>\n\n</think>\n\n"

def prompt_from_row(row, include_metadata=False, suppress_think=False):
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
    prompt = (
        f"<|system|>\n{SYSTEM_PROMPT}\n"
        f"<|user|>\n{meta}{row['question']}\n"
        f"<|assistant|>\n"
    )
    if suppress_think:
        prompt += THINK_SUPPRESS_SUFFIX
    return prompt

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
    """Returns per-token perplexity (NOT comparable across models with
    different tokenizers) and bits-per-character (tokenizer-agnostic —
    safe for cross-model comparison), both computed on exactly the text
    the model actually scored (i.e. post-truncation)."""
    model.eval()
    ppl_vals, bpc_vals = [], []
    for text in texts:
        enc = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            outputs = model(**enc, labels=enc["input_ids"])
        ppl_vals.append(torch.exp(outputs.loss).item())

        # HF shifts labels internally, so loss is averaged over (seq_len - 1) predicted tokens.
        num_predicted = enc["input_ids"].shape[1] - 1
        scored_text = tokenizer.decode(enc["input_ids"][0], skip_special_tokens=True)
        num_chars = max(len(scored_text), 1)
        if num_predicted > 0:
            nll_nats_total = outputs.loss.item() * num_predicted
            bpc_vals.append(nll_nats_total / math.log(2) / num_chars)
        else:
            bpc_vals.append(float("nan"))

    # A single degenerate item (e.g. a 1-token reference answer, where the
    # shifted-label loss is undefined -> NaN) must not silently NaN out the
    # whole run's aggregate -- confirmed happening in practice (task A3,
    # 2026-08-21: one 1-token answer among 8702 items zeroed both aggregates).
    # Per-item NaNs are still kept in ppl_vals/bpc_vals for transparency.
    finite_ppl = [x for x in ppl_vals if not math.isnan(x)]
    finite_bpc = [x for x in bpc_vals if not math.isnan(x)]
    mean_ppl = sum(finite_ppl) / max(len(finite_ppl), 1)
    mean_bpc = sum(finite_bpc) / max(len(finite_bpc), 1)
    return ppl_vals, mean_ppl, bpc_vals, mean_bpc


# ==========================
# MAIN
# ==========================

def main(model_name: str | None = None):
    if model_name is None:
        model_name = MODEL_NAME
    resolved_model = _resolve_model_path(MODEL_PATH or model_name)
    if not resolved_model:
        raise ValueError("Either MODEL_NAME or MODEL_PATH must be set at the top of the script")
    
    benchmark_path = Path(BENCHMARK_FILE)
    if not benchmark_path.exists():
        raise FileNotFoundError(f"BENCHMARK_FILE not found: {benchmark_path}")

    rows = load_jsonl(benchmark_path)
    if MAX_ITEMS is not None and MAX_ITEMS > 0:
        rows = rows[:MAX_ITEMS]

    if not rows:
        raise ValueError("No rows loaded from benchmark file")

    questions = [r["question"] for r in rows]
    references = [r["answer"] for r in rows]



    dataset_name = slugify(benchmark_path.stem)
    model_base = Path(str(resolved_model)).name
    model_slug = MODEL_LABEL or slugify(model_base)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    out_root = Path(OUTPUT_DIR)
    out_dir = out_root / f"{dataset_name}__{model_slug}__{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    suppress_think = is_deepseek_reasoning_model(resolved_model)

    run_params = {
        "task": "benchmarking_local_vscode",
        "benchmark_file": str(benchmark_path),
        "output_dir": str(out_dir),
        "model_name": MODEL_NAME,
        "model_path": MODEL_PATH,
        "resolved_model": resolved_model,
        "model_label": model_slug,
        "max_items": MAX_ITEMS,
        "include_metadata": INCLUDE_METADATA,
        "max_seq_length": MAX_SEQ_LENGTH,
        "eval_max_length": EVAL_MAX_LENGTH,
        "max_new_tokens": MAX_NEW_TOKENS,
        "load_in_4bit": LOAD_IN_4BIT,
        "load_in_8bit": LOAD_IN_8BIT,
        "external_benchmark": EXTERNAL_BENCHMARK,
        "benchmark_examples": len(rows),
        "suppress_think": suppress_think,  # task A28
        "env": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    }
    with open(out_dir / "run_params.json", "w", encoding="utf-8") as f:
        json.dump(run_params, f, indent=2)

    print(f"Loading model: {resolved_model}")
    model, tokenizer = load_model_and_tokenizer(
        model_name=resolved_model,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=LOAD_IN_4BIT,
        load_in_8bit=LOAD_IN_8BIT,
        dtype=None,
    )

    print("Computing perplexity...")
    ppl_list, ppl_mean, bpc_list, bpc_mean = compute_perplexity(
        model, tokenizer, references, max_length=EVAL_MAX_LENGTH
    )
    pd.DataFrame({
        "id": [r.get("id", f"item_{i}") for i, r in enumerate(rows)],
        "perplexity": [round(x, 4) for x in ppl_list],
        "bits_per_char": [round(x, 4) for x in bpc_list],
    }).to_csv(out_dir / "perplexity_results.csv", index=False)

    if EXTERNAL_BENCHMARK:
        # Task A6: external datasets weren't generated with our prompt format
        # and aren't meant for ROUGE-style scoring against our own references --
        # stop after perplexity/bits-per-char.
        summary = pd.DataFrame([
            {"Metric": "Perplexity (lower better, NOT cross-tokenizer comparable)", "Score": round(ppl_mean, 4)},
            {"Metric": "Bits-per-char (lower better, cross-tokenizer comparable)", "Score": round(bpc_mean, 4)},
        ])
        summary.to_csv(out_dir / "benchmark_summary.csv", index=False)
        benchmark_meta = {**run_params, "metrics": {row["Metric"]: float(row["Score"]) for _, row in summary.iterrows()}}
        with open(out_dir / "benchmark_meta.json", "w", encoding="utf-8") as f:
            json.dump(benchmark_meta, f, indent=2)
        print(f"[external_benchmark] Done (perplexity-only). Results in: {out_dir}")
        return

    print("Generating answers...")
    if suppress_think:
        print("[A28] DeepSeek reasoning model detected -- suppressing <think> block "
              "(pre-filling an empty, already-closed reasoning block after <|assistant|>)")
    pipe = build_pipe(model, tokenizer)

    # Build all prompts first
    prompts = [
        prompt_from_row(r, include_metadata=INCLUDE_METADATA, suppress_think=suppress_think)
        for r in rows
    ]

    # Batched generation
    outputs = pipe(
        prompts,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        batch_size=BATCH_SIZE,  # config-overridable, see definition above (was hardcoded)
        return_full_text=False, # matches your previous generate_answer behavior
        stop_strings=TURN_MARKER_STOP_STRINGS,  # task A15: bound generation at the
        tokenizer=tokenizer,                    # next turn marker (see definition above)
    )

    # Extract text from pipeline outputs (truncate_at_turn_marker is a defensive
    # backstop alongside stop_strings above -- see task A15)
    predictions = [
        truncate_at_turn_marker(o[0]["generated_text"].strip())
        for o in outputs
    ]
    print("Computing metrics...")
    rouge = load_metric("rouge")
    bleu = load_metric("sacrebleu")
    bertscore = load_metric("bertscore")
    meteor = load_metric("meteor")

    rouge_res = rouge.compute(
        predictions=predictions, references=references, use_stemmer=True
    )
    bleu_res = bleu.compute(
        predictions=predictions, references=[[r] for r in references]
    )
    bert_res = bertscore.compute(
        predictions=predictions, references=references, lang="en"
    )
    meteor_vals = [
        meteor.compute(predictions=[p], references=[r])["meteor"]
        for p, r in zip(predictions, references)
    ]

    bert_p = sum(bert_res["precision"]) / len(bert_res["precision"])
    bert_r = sum(bert_res["recall"]) / len(bert_res["recall"])
    bert_f1 = sum(bert_res["f1"]) / len(bert_res["f1"])
    meteor_avg = sum(meteor_vals) / len(meteor_vals)

    # Task A4: use the row's own question_type if data_prep_qa.py already
    # labeled it, else classify on the fly (older benchmark files predate the field).
    question_types = [
        r.get("question_type") or classify_question_type(r["question"]) for r in rows
    ]

    pd.DataFrame({
        "id": [r.get("id", f"item_{i}") for i, r in enumerate(rows)],
        "title": [r.get("title", "") for r in rows],
        "year": [r.get("year", "") for r in rows],
        "doi": [r.get("doi", "") for r in rows],
        "question": questions,
        "question_type": question_types,
        "reference": references,
        "prediction": predictions,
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

    # Task A4: per-question_type metric breakdown, computed on the same
    # predictions/references (no extra generation needed).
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
        cat_meteor_vals = [
            meteor.compute(predictions=[p], references=[r])["meteor"]
            for p, r in zip(cat_preds, cat_refs)
        ]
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

    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    sub1 = summary[summary["Metric"].isin(["ROUGE-1", "ROUGE-2", "ROUGE-L", "BLEU", "METEOR"])]
    axes[0].bar(sub1["Metric"], sub1["Score"])
    axes[0].set_title("Text metrics")
    axes[0].tick_params(axis="x", rotation=25)

    sub2 = summary[summary["Metric"].isin(
        ["BERTScore Precision", "BERTScore Recall", "BERTScore F1"]
    )]
    axes[1].bar(sub2["Metric"], sub2["Score"])
    axes[1].set_title("Semantic metrics")
    axes[1].tick_params(axis="x", rotation=25)

    sub3 = summary[summary["Metric"].isin(["Perplexity (lower better, NOT cross-tokenizer comparable)"])]
    axes[2].bar(sub3["Metric"], sub3["Score"])
    axes[2].invert_yaxis()
    axes[2].set_title("Perplexity (within-tokenizer only)")
    axes[2].tick_params(axis="x", rotation=25)

    sub4 = summary[summary["Metric"].isin(["Bits-per-char (lower better, cross-tokenizer comparable)"])]
    axes[3].bar(sub4["Metric"], sub4["Score"])
    axes[3].invert_yaxis()
    axes[3].set_title("Bits-per-char (cross-model comparable)")
    axes[3].tick_params(axis="x", rotation=25)

    plt.suptitle(f"Electrochemistry QA benchmark (local): {model_slug}")
    plt.tight_layout()
    plt.savefig(out_dir / "benchmark_metrics.png", dpi=150, bbox_inches="tight")

    benchmark_meta = {
        **run_params,
        "metrics": {row["Metric"]: float(row["Score"]) for _, row in summary.iterrows()},
    }
    with open(out_dir / "benchmark_meta.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_meta, f, indent=2)

    print(f"Done. Results in: {out_dir}")


def benchmark_one_model(model_name: str):
    main(model_name=model_name)


if __name__ == "__main__":
    _load_config_and_apply_overrides()
    for model_name in models_to_benchmark:
        print(f"\n===== Benchmarking {model_name} =====")
        try:
            benchmark_one_model(model_name)
            print(f"[OK] Finished {model_name}")
        except Exception as e:
            print(f"[WARN] Benchmark for {model_name} failed: {e}")
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()  # extra cleanup between models[web:407]
            print(f"[INFO] GPU cache cleared after {model_name}")