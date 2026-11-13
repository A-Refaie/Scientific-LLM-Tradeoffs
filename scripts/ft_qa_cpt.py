#!/usr/bin/env python3
"""Continued pretraining (CPT) on raw article chunk text -- sibling of
ft_qa_sft.py, built for task C10 (CPT vs. SFT vs. CPT+SFT comparison).

Reuses ft_qa_sft.py's scaffolding verbatim (module-prelude fixes, LoRA/
quantization/device_map handling, job-file merge logic, CSV logging) since
none of that is specific to what data gets trained on. What differs is the
training data itself and the training text format: plain causal-LM
continuation of raw chunk text (built by scripts/build_cpt_dataset.py),
no chat template, no system prompt, no metadata -- the model just continues
reading domain text, rather than learning to answer a formatted question.
"""
import os
import sys
import json


def _peek_arg(argv, name):
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
    return None


def _resolve_load_in_8bit_early() -> bool:
    """See ft_qa_sft.py's identical function for the full rationale (must run
    before `import unsloth`, which reads UNSLOTH_COMPILE_DISABLE at import time)."""
    argv = sys.argv[1:]
    if "--load_in_8bit" in argv:
        return True
    jobs_file = _peek_arg(argv, "--jobs_file")
    if not jobs_file:
        return False
    task_index = _peek_arg(argv, "--task_index") or os.environ.get("SLURM_ARRAY_TASK_ID")
    if task_index is None:
        return False
    try:
        with open(jobs_file, "r", encoding="utf-8") as f:
            lines = [ln for ln in f if ln.strip()]
        job = json.loads(lines[int(task_index)])
        return bool(job.get("load_in_8bit", False))
    except Exception:
        return False


if _resolve_load_in_8bit_early():
    # Same bitsandbytes int8_mixed_scaled_mm / torch.compile shape-inference bug
    # ft_qa_sft.py works around -- see that script's module prelude for the full
    # writeup. Qwen2.5-7B's CPT job runs load_in_8bit=true, so this applies here too.
    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")

print(f"[ft_qa_cpt] Pre-import UNSLOTH_COMPILE_DISABLE={os.environ.get('UNSLOTH_COMPILE_DISABLE')!r}", flush=True)


def _patch_psutil_cpu_count_for_slurm_cgroup():
    """See ft_qa_sft.py's identical function for the full rationale."""
    import psutil as _psutil

    cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    try:
        cpus = int(cpus) if cpus else None
    except ValueError:
        cpus = None
    if cpus is None:
        try:
            cpus = len(os.sched_getaffinity(0))
        except AttributeError:
            cpus = os.cpu_count() or 4
    world_size = os.environ.get("LOCAL_WORLD_SIZE") or os.environ.get("WORLD_SIZE") or "1"
    try:
        world_size = max(1, int(world_size))
    except ValueError:
        world_size = 1
    capped = max(1, (cpus // world_size) - 4)

    _real_cpu_count = _psutil.cpu_count

    def _capped_cpu_count(*args, **kwargs):
        return capped

    _psutil.cpu_count = _capped_cpu_count
    print(f"[ft_qa_cpt] Patched psutil.cpu_count() -> {capped} "
          f"(SLURM_CPUS_PER_TASK={cpus}, world_size={world_size}, "
          f"was {_real_cpu_count()})", flush=True)


_patch_psutil_cpu_count_for_slurm_cgroup()

import unsloth
import re
import csv
import argparse
from pathlib import Path
from datetime import datetime

import torch
from datasets import Dataset
from transformers import AutoTokenizer
from trl import SFTTrainer, SFTConfig
from unsloth import FastLanguageModel

import unsloth.models._utils as _unsloth_utils
import unsloth.models.vision as _unsloth_vision
_noop = lambda *a, **kw: None  # noqa: E731
_unsloth_utils.get_statistics = _noop
_unsloth_vision.get_statistics = _noop


def _resolve_model_path(model_name: str) -> str:
    """See ft_qa_sft.py's identical function for the full rationale. Also handles
    a merged CPT checkpoint directory (a plain local path) transparently -- the
    Path(model_name).exists() branch fires immediately for those, same as any
    other local directory, no special-casing needed for CPT+SFT's second stage."""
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
                print(f"[ft_qa_cpt] Local cache for '{model_name}' at {resolved} is missing tokenizer files "
                      f"(incomplete download) — ignoring cache, downloading from hub instead.")
                return model_name
            print(f"[ft_qa_cpt] Resolved '{model_name}' → local cache: {resolved}")
            return str(resolved)
    return model_name


def slugify(x: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(x).strip()).strip("_")


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_csv_row(csv_path: Path, row: dict):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def build_cpt_text(ex):
    # Plain causal-LM continuation: raw window text, used as-is (NOT stripped or
    # eos_token-appended here). scripts/build_cpt_dataset.py already pre-splits
    # every raw chunk into <=max_seq_length-token windows on exact tokenizer
    # offsets and appends eos_token only to each chunk's true final window --
    # intermediate windows are deliberately left unterminated so "wrapped"
    # packing reconstructs continuous original text across window boundaries
    # instead of learning a spurious stop signal mid-document. Appending
    # eos_token again here (or stripping, which could remove meaningful
    # boundary whitespace) would double-terminate final windows and wrongly
    # terminate intermediate ones. No chat template, no system prompt, no
    # metadata -- CPT is not learning a response format, just continuing text.
    return ex["text"]


def load_jobs_jsonl(path):
    return load_jsonl(path)


def safe_dataset_num_proc() -> int:
    """See ft_qa_sft.py's identical function for the full rationale."""
    cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    try:
        cpus = int(cpus) if cpus else None
    except ValueError:
        cpus = None
    if cpus is None:
        try:
            cpus = len(os.sched_getaffinity(0))
        except AttributeError:
            cpus = os.cpu_count() or 4
    ranks_per_node = os.environ.get("LOCAL_WORLD_SIZE") or os.environ.get("WORLD_SIZE") or "1"
    try:
        ranks_per_node = max(1, int(ranks_per_node))
    except ValueError:
        ranks_per_node = 1
    return max(1, cpus // ranks_per_node)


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
    for key in ["load_in_4bit", "load_in_8bit", "packing", "dry_run"]:
        if key in out:
            out[key] = resolve_bool(out[key])
    return out


def merge_job_into_args(args, required_keys):
    # Identical None-default-aware merge to ft_qa_sft.py's merge_job_into_args()
    # (the D4 fix) -- kept in lockstep so a CPT job-file override behaves
    # identically to an SFT one instead of silently being discarded.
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


def make_cpt_dataset(path):
    rows = load_jsonl(path)
    texts = [build_cpt_text(x) for x in rows]
    return Dataset.from_dict({"text": texts}), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs_file", type=str, default=None)
    ap.add_argument("--task_index", type=int, default=None)

    ap.add_argument("--data_dir", type=str, default=None)
    ap.add_argument("--model_name", type=str, default=None)
    ap.add_argument("--model_label", type=str, default=None)
    ap.add_argument("--output_root", type=str, default=None)
    ap.add_argument("--experiment_index", type=str, default=None)

    ap.add_argument("--run_name", type=str, default=None)
    ap.add_argument("--job_id", type=str, default=os.environ.get("SLURM_ARRAY_JOB_ID", "nojob"))
    ap.add_argument("--timestamp", type=str, default=None)

    # None-defaulted so merge_job_into_args() can tell "unset" from "set to the
    # default value" -- see ft_qa_sft.py's D4 writeup for why this matters.
    ap.add_argument("--max_seq_length", type=int, default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--load_in_8bit", action="store_true")
    ap.add_argument("--dtype", type=str, default=None)

    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--grad_accum", type=int, default=None)
    ap.add_argument("--learning_rate", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=None)
    ap.add_argument("--num_epochs", type=int, default=None)
    ap.add_argument("--warmup_ratio", type=float, default=None)
    ap.add_argument("--logging_steps", type=int, default=None)
    ap.add_argument("--save_steps", type=int, default=None)
    ap.add_argument("--eval_steps", type=int, default=None)
    ap.add_argument("--save_total_limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)

    ap.add_argument("--lora_r", type=int, default=None)
    ap.add_argument("--lora_alpha", type=int, default=None)
    ap.add_argument("--lora_dropout", type=float, default=None)

    ap.add_argument("--eval_batch_size", type=int, default=None)

    ap.add_argument("--packing", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    args, selected_job = merge_job_into_args(args, ["data_dir", "model_name", "output_root"])

    _FALLBACK_DEFAULTS = {
        "max_seq_length": 2048, "dtype": "auto",
        "batch_size": 2, "grad_accum": 8, "learning_rate": 2e-4, "weight_decay": 0.01,
        "num_epochs": 3, "warmup_ratio": 0.03, "logging_steps": 10,
        "save_steps": 200, "eval_steps": 200, "save_total_limit": 3, "seed": 42,
        "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0,
    }
    for _k, _v in _FALLBACK_DEFAULTS.items():
        if getattr(args, _k) is None:
            setattr(args, _k, _v)
    if args.eval_batch_size is None:
        args.eval_batch_size = args.batch_size * 4

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir not found: {data_dir}")
    train_file = data_dir / "cpt_train.jsonl"
    val_file = data_dir / "cpt_val.jsonl"
    if not train_file.exists():
        raise FileNotFoundError(f"Missing train file: {train_file}")
    if not val_file.exists():
        raise FileNotFoundError(f"Missing val file: {val_file}")

    dataset_name = slugify(data_dir.name)
    model_slug = slugify(args.model_label or Path(str(args.model_name)).name)
    timestamp = args.timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"cpt__{dataset_name}__{model_slug}__job{args.job_id}__task{args.task_index if args.task_index is not None else 'na'}__{timestamp}"
    output_dir = Path(args.output_root) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    dtype = None if args.dtype == "auto" else getattr(torch, args.dtype)

    eos_token = AutoTokenizer.from_pretrained(
        _resolve_model_path(args.model_name), trust_remote_code=True
    ).eos_token
    if not eos_token:
        raise ValueError(f"Tokenizer for {args.model_name} has no eos_token defined")

    train_ds, train_rows = make_cpt_dataset(train_file)
    val_ds, val_rows = make_cpt_dataset(val_file)

    run_params = {
        "task": "continued_pretraining",
        "run_name": run_name,
        "job_id": args.job_id,
        "timestamp": timestamp,
        "task_index": args.task_index,
        "jobs_file": args.jobs_file,
        "job_spec": selected_job,
        "dataset_name": dataset_name,
        "data_dir": str(data_dir),
        "train_file": str(train_file),
        "val_file": str(val_file),
        "output_dir": str(output_dir),
        "model_name": args.model_name,
        "model_label": args.model_label,
        "model_slug": model_slug,
        "eos_token": eos_token,
        "packing": args.packing,
        "max_seq_length": args.max_seq_length,
        "load_in_4bit": args.load_in_4bit,
        "load_in_8bit": args.load_in_8bit,
        "dtype": args.dtype,
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "num_epochs": args.num_epochs,
        "warmup_ratio": args.warmup_ratio,
        "logging_steps": args.logging_steps,
        "save_steps": args.save_steps,
        "eval_steps": args.eval_steps,
        "seed": args.seed,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "dry_run": args.dry_run,
        "env": {
            "SLURM_JOB_ID": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "SLURM_ARRAY_TASK_ID": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "HF_HOME": os.environ.get("HF_HOME"),
            "HF_HUB_CACHE": os.environ.get("HF_HUB_CACHE"),
            "TRANSFORMERS_CACHE": os.environ.get("TRANSFORMERS_CACHE"),
        },
    }

    with open(output_dir / "run_params.json", "w", encoding="utf-8") as f:
        json.dump(run_params, f, indent=2)

    if args.dry_run:
        print(json.dumps(run_params, indent=2))
        return

    # See ft_qa_sft.py's identical device_map comment for the full rationale
    # (quantized loading implicitly pins one device per process; without
    # quantization, device_map defaults to "auto" and mis-shards across both
    # visible GPUs per DDP rank unless pinned explicitly).
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=_resolve_model_path(args.model_name),
        max_seq_length=args.max_seq_length,
        dtype=dtype,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        device_map={"": local_rank},
    )
    # See ft_qa_sft.py's identical guard: only fall back to eos_token when the
    # tokenizer genuinely has no pad token (Llama-3.2-3B-Instruct has a real,
    # distinct one that must not be overwritten).
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )

    # Built as a genuine trl.SFTConfig (not plain transformers.TrainingArguments,
    # unlike ft_qa_sft.py) so that packing_strategy (see below) actually takes
    # effect. _UnslothSFTTrainer.__init__ only rebuilds `args` into a fresh
    # SFTConfig via `SFTConfig(**args.to_dict())` when the object passed in is a
    # plain TrainingArguments and NOT already an SFTConfig -- `to_dict()` only
    # serializes statically declared dataclass fields, so any SFT-specific field
    # (packing_strategy, dataset_num_proc, dataset_text_field, ...) set as a
    # post-hoc attribute on a plain TrainingArguments, or passed as an explicit
    # top-level kwarg to SFTTrainer() itself, is silently dropped during that
    # rebuild -- confirmed empirically both ways (a local test with
    # packing_strategy="wrapped" passed as an SFTTrainer() kwarg still showed
    # trainer.args.packing_strategy == "bfd" afterward). Constructing SFTConfig
    # directly here sidesteps the rebuild entirely (isinstance(args, SFTConfig)
    # is already True), matching the pattern ft_qa_sft_large.py already uses for
    # unrelated reasons (raw TRL vs. Unsloth's SFTTrainer wrapper).
    training_args = SFTConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        num_train_epochs=args.num_epochs,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        eval_strategy="steps",
        save_strategy="steps",
        save_total_limit=args.save_total_limit,
        ddp_find_unused_parameters=False,
        ddp_timeout=3600,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        report_to="none",
        seed=args.seed,
        run_name=run_name,
        remove_unused_columns=False,
        dataset_text_field="text",
        max_length=args.max_seq_length,
        packing=args.packing,
        # TRL's pack_dataset() defaults to packing_strategy="bfd" (best-fit
        # decreasing), which its own docstring states explicitly "preserves
        # sequence boundaries -- sequences are never cut in the middle." Raw
        # article chunks average ~15,000+ tokens against max_seq_length=2048,
        # so under "bfd" nearly every chunk becomes its own single truncated
        # bin, discarding most of its content. "wrapped" is the standard
        # CPT/pretraining strategy instead: concatenate documents into one
        # token stream and slice it into contiguous max_seq_length blocks, so
        # every token is actually used -- confirmed correct via a local test
        # using the real project tokenizer (30 chunks, 435,150 tokens): "bfd"
        # covered only 56,540 tokens (13%), "wrapped" covered all 435,150
        # (100%). A second, independent bug then surfaced even with "wrapped"
        # set correctly: the installed Unsloth/TRL version's SFTTrainer
        # unconditionally truncates every example to max_seq_length *during
        # tokenization* (`do_truncation = max_seq_length != 0` in the compiled
        # trainer), before packing ever runs, regardless of packing_strategy --
        # confirmed via job 7969454 showing only 4,065 packed rows from 4,183
        # raw chunks (~1:1, i.e. no real packing happened even with "wrapped"
        # correctly set). Fixed upstream in data prep instead of here:
        # scripts/build_cpt_dataset.py now pre-splits every raw chunk into
        # <=max_seq_length-token windows on exact tokenizer offsets, so the
        # per-example truncation step becomes a no-op and "wrapped" packing can
        # do its job recombining windows into dense blocks. Only meaningful for
        # CPT, hence hardcoded here rather than exposed via a job-file key --
        # SFT's QA-pair examples are short enough that "bfd" (trl's own
        # default) is correct there (ft_qa_sft.py's examples are never longer
        # than a couple hundred tokens, so nothing gets silently truncated).
        packing_strategy="wrapped" if args.packing else "bfd",
        dataset_num_proc=safe_dataset_num_proc(),
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=training_args,
    )

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Only rank 0 writes summaries/CSV -- ft_qa_sft.py is missing this guard
    # (confirmed via duplicate consecutive rows in train_runs.csv from both DDP
    # ranks independently writing); ft_qa_sft_large.py already has it correctly,
    # copied here rather than repeating the gap in a brand-new script.
    if trainer.is_world_process_zero():
        train_summary = {
            **run_params,
            "global_step": int(trainer.state.global_step),
            "train_runtime_sec": float(train_result.metrics.get("train_runtime", 0.0)),
            "train_loss": float(train_result.metrics.get("train_loss", 0.0)),
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "eval_metrics": {k: float(v) for k, v in eval_metrics.items() if isinstance(v, (int, float))},
        }

        with open(output_dir / "train_summary.json", "w", encoding="utf-8") as f:
            json.dump(train_summary, f, indent=2)

        with open(output_dir / "README_run.txt", "w", encoding="utf-8") as f:
            f.write(
                f"Run name: {run_name}\n"
                f"Task: continued_pretraining (C10)\n"
                f"Model: {args.model_name}\n"
                f"Model label: {args.model_label}\n"
                f"Dataset: {data_dir}\n"
                f"Output: {output_dir}\n"
                f"Train file: {train_file}\n"
                f"Val file: {val_file}\n"
                f"Job ID: {args.job_id}\n"
                f"Task index: {args.task_index}\n"
                f"Timestamp: {timestamp}\n"
            )

        if args.experiment_index:
            append_csv_row(
                Path(args.experiment_index),
                {
                    "task": "continued_pretraining",
                    "run_name": run_name,
                    "timestamp": timestamp,
                    "job_id": args.job_id,
                    "task_index": args.task_index,
                    "dataset_name": dataset_name,
                    "model_name": args.model_name,
                    "model_label": args.model_label or "",
                    "output_dir": str(output_dir),
                    "train_examples": run_params["train_examples"],
                    "val_examples": run_params["val_examples"],
                    "learning_rate": args.learning_rate,
                    "num_epochs": args.num_epochs,
                    "batch_size": args.batch_size,
                    "grad_accum": args.grad_accum,
                    "lora_r": args.lora_r,
                    "lora_alpha": args.lora_alpha,
                    "lora_dropout": args.lora_dropout,
                    "train_loss": train_summary["train_loss"],
                    "best_model_checkpoint": train_summary["best_model_checkpoint"],
                },
            )


if __name__ == "__main__":
    main()
