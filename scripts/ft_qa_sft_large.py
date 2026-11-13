#!/usr/bin/env python3
"""ft_qa_sft_large.py — LoRA fine-tuning for large models (no Unsloth).

Launch modes
------------
bf16 LoRA + FSDP (recommended for >=30B, multi-GPU sharding):
    accelerate launch --config_file scripts/fsdp_config.yaml \\
        scripts/ft_qa_sft_large.py [args]

QLoRA 4-bit NF4 (any model size, fewer GPUs via device_map=auto):
    python scripts/ft_qa_sft_large.py --load_in_4bit [args]

8-bit LoRA:
    python scripts/ft_qa_sft_large.py --load_in_8bit [args]

FSDP is activated automatically when WORLD_SIZE > 1 (set by accelerate launch).
QLoRA/8-bit modes use device_map="auto" and are incompatible with FSDP — always
launch those with plain python.

Interfaces
----------
- Same --jobs_file / --task_index / --experiment_index as ft_qa_sft.py
- Identical output directory layout — benchmark_qa_hpc.py works unchanged
"""
import os
import re
import csv
import json
import argparse
from pathlib import Path
from datetime import datetime

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig


SYSTEM_PROMPT = (
    "You are an electrochemistry research assistant. "
    "Answer clearly, technically, and faithfully to the provided scientific context."
)

LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]


# ---------------------------------------------------------------------------
# Helpers — identical to ft_qa_sft.py
# ---------------------------------------------------------------------------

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


def build_prompt(ex, eos_token, include_metadata=True):
    meta = ""
    if include_metadata:
        parts = []
        if ex.get("title"):
            parts.append(f"Title: {ex['title']}")
        if ex.get("year"):
            parts.append(f"Year: {ex['year']}")
        if ex.get("doi"):
            parts.append(f"DOI: {ex['doi']}")
        if parts:
            meta = "\n".join(parts) + "\n\n"
    # eos_token must terminate the assistant turn so the model learns to stop
    # generating there (Bug 15: without it, training text never contains a stop
    # signal, so the model runs on into a fabricated follow-up at inference).
    return (
        f"<|system|>\n{SYSTEM_PROMPT}\n"
        f"<|user|>\n{meta}{ex['question'].strip()}\n"
        f"<|assistant|>\n{ex['answer'].strip()}{eos_token}"
    )


def resolve_bool(v):
    if isinstance(v, bool):
        return v
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    return True if s in {"1", "true", "yes", "y", "on"} else (
           False if s in {"0", "false", "no", "n", "off"} else v)


def normalize_job(job):
    out = dict(job)
    for key in ["load_in_4bit", "load_in_8bit", "flash_attn",
                "include_metadata", "packing", "dry_run", "fsdp_offload_params"]:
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
        jobs = [normalize_job(j) for j in load_jsonl(args.jobs_file)]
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


def make_dataset(path, eos_token, include_metadata):
    rows = load_jsonl(path)
    texts = [build_prompt(x, eos_token, include_metadata=include_metadata) for x in rows]
    return Dataset.from_dict({"text": texts}), rows


def _resolve_model_path(model_name: str) -> str:
    """Return local HF cache snapshot path for model_name if available."""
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
                print(f"[ft_qa_sft_large] Local cache for '{model_name}' at {resolved} is missing tokenizer files "
                      f"(incomplete download) — ignoring cache, downloading from hub instead.")
                return model_name
            print(f"[ft_qa_sft_large] Resolved '{model_name}' → local cache: {resolved}")
            return str(resolved)
    return model_name


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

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

    # Tunable hyperparameters default to None here (not their "real" value) so that
    # merge_job_into_args() can tell "not set on the CLI" apart from "explicitly set to
    # the same value as the default" and actually apply --jobs_file overrides; the real
    # defaults are filled in via _FALLBACK_DEFAULTS right after the merge. Without this,
    # any job-file value that happened to differ from the argparse default (e.g. a
    # lora_r sweep) was silently discarded — see D4 ablation bug writeup.
    ap.add_argument("--max_seq_length", type=int, default=None)
    ap.add_argument("--load_in_4bit", action="store_true")
    ap.add_argument("--load_in_8bit", action="store_true")
    # Flash Attention 2: faster + lower memory for long sequences.
    # Requires `flash_attn` package (pip install flash-attn --no-build-isolation).
    # Not available in the default container — set to false unless manually installed.
    ap.add_argument("--flash_attn", action="store_true")

    ap.add_argument("--batch_size", type=int, default=None)
    ap.add_argument("--grad_accum", type=int, default=None)
    ap.add_argument("--learning_rate", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=None)
    ap.add_argument("--num_epochs", type=int, default=None)
    ap.add_argument("--warmup_ratio", type=float, default=None)
    ap.add_argument("--logging_steps", type=int, default=None)
    ap.add_argument("--save_steps", type=int, default=None)
    ap.add_argument("--eval_steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)

    ap.add_argument("--lora_r", type=int, default=None)
    ap.add_argument("--lora_alpha", type=int, default=None)
    ap.add_argument("--lora_dropout", type=float, default=None)

    # CPU offload for FSDP: enables training models that don't fit in GPU VRAM
    # even when sharded. Significantly slower (NVMe/RAM bandwidth bound).
    ap.add_argument("--fsdp_offload_params", action="store_true")

    ap.add_argument("--include_metadata", action="store_true")
    ap.add_argument("--packing", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    # Large models routinely exceed the cluster's per-job wall-time limit (7 days max)
    # partway through training. Pass a checkpoint dir to continue from it, or "auto" to
    # resume from the latest checkpoint under --run_name's existing output_dir.
    ap.add_argument("--resume_from_checkpoint", type=str, default=None)
    # Eval needs no gradients/optimizer state, so it can run at a larger batch size than
    # training even on the same GPU. Defaults to 4x --batch_size (see _FALLBACK_DEFAULTS)
    # unless overridden — periodic in-training eval over a full validation set was
    # measured taking 5.5h per pass at eval_batch_size == train batch_size == 1.
    ap.add_argument("--eval_batch_size", type=int, default=None)
    args = ap.parse_args()

    args, selected_job = merge_job_into_args(args, ["data_dir", "model_name", "output_root"])

    _FALLBACK_DEFAULTS = {
        "max_seq_length": 2048,
        "batch_size": 1, "grad_accum": 16, "learning_rate": 2e-4, "weight_decay": 0.01,
        "num_epochs": 3, "warmup_ratio": 0.03, "logging_steps": 10,
        "save_steps": 200, "eval_steps": 200, "seed": 42,
        "lora_r": 16, "lora_alpha": 32, "lora_dropout": 0,
    }
    for _k, _v in _FALLBACK_DEFAULTS.items():
        if getattr(args, _k) is None:
            setattr(args, _k, _v)
    if args.eval_batch_size is None:
        args.eval_batch_size = args.batch_size * 4

    # Mutual exclusion: can't use both quantization modes
    if args.load_in_4bit and args.load_in_8bit:
        raise ValueError("Specify only one of --load_in_4bit or --load_in_8bit")

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir not found: {data_dir}")
    train_file = data_dir / "qa_train.jsonl"
    val_file = data_dir / "qa_val.jsonl"
    for f in (train_file, val_file):
        if not f.exists():
            raise FileNotFoundError(f"Missing file: {f}")

    dataset_name = slugify(data_dir.name)
    model_slug = slugify(args.model_label or Path(str(args.model_name)).name)
    timestamp = args.timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    task_str = args.task_index if args.task_index is not None else "na"

    # An explicit checkpoint path pins run_name/output_dir to that checkpoint's run
    # directory so a resumed job writes into the same place the original run did,
    # instead of generating a fresh timestamped directory.
    if args.resume_from_checkpoint and args.resume_from_checkpoint != "auto":
        output_dir = Path(args.resume_from_checkpoint).resolve().parent
        run_name = args.run_name or output_dir.name
    else:
        run_name = args.run_name or (
            f"ft__{dataset_name}__{model_slug}__job{args.job_id}__task{task_str}__{timestamp}"
        )
        output_dir = Path(args.output_root) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    resume_checkpoint = args.resume_from_checkpoint
    if resume_checkpoint == "auto":
        from transformers.trainer_utils import get_last_checkpoint
        resume_checkpoint = get_last_checkpoint(str(output_dir))
        if resume_checkpoint is None:
            print(f"[ft_qa_sft_large] --resume_from_checkpoint auto: no checkpoint found "
                  f"under {output_dir}, starting fresh.")
        else:
            print(f"[ft_qa_sft_large] --resume_from_checkpoint auto: resuming from {resume_checkpoint}")

    # Loaded separately (not via the full AutoModelForCausalLM load) so dry_run stays
    # a lightweight, no-GPU-download preview; the full tokenizer is loaded again below.
    eos_token = AutoTokenizer.from_pretrained(
        _resolve_model_path(args.model_name), trust_remote_code=True
    ).eos_token
    if not eos_token:
        raise ValueError(f"Tokenizer for {args.model_name} has no eos_token defined")

    train_ds, train_rows = make_dataset(train_file, eos_token, include_metadata=args.include_metadata)
    val_ds, val_rows = make_dataset(val_file, eos_token, include_metadata=args.include_metadata)

    is_quantized = args.load_in_4bit or args.load_in_8bit
    # FSDP is active when accelerate launches with WORLD_SIZE > 1 and no quantization.
    # Quantized models use device_map="auto" which is incompatible with FSDP.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_fsdp = not is_quantized and world_size > 1

    run_params = {
        "task": "fine_tuning_large",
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
        "resume_from_checkpoint": resume_checkpoint,
        "model_name": args.model_name,
        "model_label": args.model_label,
        "model_slug": model_slug,
        "system_prompt": SYSTEM_PROMPT,
        "eos_token": eos_token,
        "include_metadata": args.include_metadata,
        "packing": args.packing,
        "max_seq_length": args.max_seq_length,
        "load_in_4bit": args.load_in_4bit,
        "load_in_8bit": args.load_in_8bit,
        "flash_attn": args.flash_attn,
        "fsdp_offload_params": args.fsdp_offload_params,
        "use_fsdp": use_fsdp,
        "world_size": world_size,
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
        },
    }

    with open(output_dir / "run_params.json", "w", encoding="utf-8") as f:
        json.dump(run_params, f, indent=2)

    if args.dry_run:
        print(json.dumps(run_params, indent=2))
        return

    # -----------------------------------------------------------------------
    # Model loading
    # -----------------------------------------------------------------------
    model_path = _resolve_model_path(args.model_name)
    attn_impl = "flash_attention_2" if args.flash_attn else "eager"
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    if args.load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation=attn_impl,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    elif args.load_in_8bit:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            load_in_8bit=True,
            device_map="auto",
            trust_remote_code=True,
            attn_implementation=attn_impl,
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    else:
        # Full bf16/fp16 — no device_map so FSDP can shard across GPUs
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=compute_dtype,
            trust_remote_code=True,
            attn_implementation=attn_impl,
        )
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # -----------------------------------------------------------------------
    # LoRA
    # -----------------------------------------------------------------------
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # -----------------------------------------------------------------------
    # Training arguments
    # FSDP sharding strategy is configured entirely in fsdp_config.yaml and
    # picked up by accelerate — no fsdp_* keys needed here.
    # -----------------------------------------------------------------------
    # TRL 0.22.2's SFTTrainer no longer takes dataset_text_field/max_seq_length/packing
    # or tokenizer= directly (Unsloth's SFTTrainer wrapper patches these back in for
    # ft_qa_sft.py, but this script imports raw TRL) — they now live on SFTConfig, and
    # the tokenizer kwarg was renamed processing_class.
    training_args = SFTConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=not is_quantized,
        gradient_checkpointing_kwargs={"use_reentrant": False} if not is_quantized else {},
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
        save_total_limit=3,
        ddp_find_unused_parameters=False,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        report_to="none",
        seed=args.seed,
        run_name=run_name,
        remove_unused_columns=False,
        dataset_text_field="text",
        max_length=args.max_seq_length,
        packing=args.packing,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=training_args,
    )

    train_result = trainer.train(resume_from_checkpoint=resume_checkpoint)
    eval_metrics = trainer.evaluate()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    # Only rank 0 writes summaries and CSV
    if trainer.is_world_process_zero():
        train_summary = {
            **run_params,
            "global_step": int(trainer.state.global_step),
            "train_runtime_sec": float(train_result.metrics.get("train_runtime", 0.0)),
            "train_loss": float(train_result.metrics.get("train_loss", 0.0)),
            "best_model_checkpoint": trainer.state.best_model_checkpoint,
            "eval_metrics": {k: float(v) for k, v in eval_metrics.items()
                             if isinstance(v, (int, float))},
        }

        with open(output_dir / "train_summary.json", "w", encoding="utf-8") as f:
            json.dump(train_summary, f, indent=2)

        with open(output_dir / "README_run.txt", "w", encoding="utf-8") as f:
            f.write(
                f"Run name: {run_name}\n"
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
                    "task": "fine_tuning_large",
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
                    "load_in_4bit": args.load_in_4bit,
                    "load_in_8bit": args.load_in_8bit,
                    "use_fsdp": use_fsdp,
                    "world_size": world_size,
                    "train_loss": train_summary["train_loss"],
                    "best_model_checkpoint": train_summary["best_model_checkpoint"],
                },
            )


if __name__ == "__main__":
    main()
