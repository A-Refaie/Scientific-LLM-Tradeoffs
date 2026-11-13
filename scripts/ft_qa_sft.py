#!/usr/bin/env python3
import os
import sys
import json


def _peek_arg(argv, name):
    """Read a `--name value` pair out of argv without full argparse (safe to call
    before argparse has run / before third-party imports)."""
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
    return None


def _resolve_load_in_8bit_early() -> bool:
    """Peek at CLI args / --jobs_file to determine load_in_8bit *before* `import
    unsloth` runs below. Unsloth reads UNSLOTH_COMPILE_DISABLE as a module-level
    global at import time (unsloth_zoo/compiler.py), so setting it inside main()
    -- after argparse and the --jobs_file merge have run -- would be too late to
    affect this process.
    """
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
    # bitsandbytes' `int8_mixed_scaled_mm` custom op has a shape-inference bug when
    # traced through Unsloth's torch.compile-based module compilation on fused-width
    # projection layers (e.g. Phi-3/Phi-4's combined `gate_up_proj`, which Llama/Qwen
    # don't have): the compiled graph's `assert_size_stride` check for the op's output
    # disagrees with the actual runtime tensor rank --
    #   AssertionError: wrong number of dimensions2 for op:
    #   torch.ops.bitsandbytes.int8_mixed_scaled_mm.default
    # -- crashing every rank on the very first training step. Root-caused against job
    # 7729735 tasks 4-7 (Phi-4-mini, all 4 D1/D2/D4 ablation variants, all failed
    # identically at this assertion inside Phi3MLP_forward -> gate_up_proj -> bnb.matmul).
    # Falling back to Unsloth's eager (non-compiled) path avoids the buggy compiled
    # kernel entirely. Llama/Qwen were unaffected (they have separate gate_proj/up_proj,
    # no fused wide matmul) but 8-bit + compile is the exact combination that broke, so
    # disable compile for all 8-bit runs defensively rather than special-casing by
    # model architecture.
    os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")

# Debug visibility: print the actually-resolved value before `import unsloth` runs,
# since a prior fix attempt silently failed to take effect here (see
# scripts/qa_sft_ablations.slurm for the shell-level UNSLOTH_COMPILE_DISABLE export,
# which is now the primary mechanism -- this setdefault is kept as defense in depth).
print(f"[ft_qa_sft] Pre-import UNSLOTH_COMPILE_DISABLE={os.environ.get('UNSLOTH_COMPILE_DISABLE')!r}", flush=True)


def _patch_psutil_cpu_count_for_slurm_cgroup():
    """Cap psutil.cpu_count() at the source so every unsloth_zoo num_proc fallback
    that calls it directly (unsloth_zoo/dataset_utils.py, e.g. the "Unsloth:
    Tokenizing"/"Packing" progress-bar path) is safe by construction, instead of
    relying on `training_args.dataset_num_proc` being read downstream -- that
    attribute isn't a declared field on plain `TrainingArguments` (only TRL's
    SFTConfig subclass declares it), so it's an ad-hoc attribute that may not
    survive if TRL/HF ever reconstructs the args object internally (e.g. for DDP
    rank sync). Confirmed this actually happens: job 7951451 (all 4 tasks, first
    production run for the new small-model roster) still showed
    "Tokenizing (num_proc=64)" and died on an ".nfs*: Device or resource busy"
    race identical to the original D1 bug, *despite* that fix already being in
    place and exercised successfully once before (job 7935126) -- the earlier
    "success" was plausibly luck (the same race not always triggering a fatal
    error), not evidence the attribute-based override was actually being read.

    psutil.cpu_count() reads the whole node's CPU count (not the SLURM cgroup's
    --cpus-per-task allocation), same root cause as safe_dataset_num_proc()
    below. The unsloth_zoo formula is `min(max(cpu_count+4, 2), 64)`, applied
    independently per DDP rank; feeding it `(cgroup_cpus // world_size) - 4`
    (floored at a small positive number) makes the post-"+4" result land close
    to the true per-rank budget instead of the whole-node count.
    """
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
    print(f"[ft_qa_sft] Patched psutil.cpu_count() -> {capped} "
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
from transformers import AutoTokenizer, TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel

# Disable Unsloth telemetry: times out on local machines (Bug 8).
# Must patch AFTER all unsloth sub-modules are imported (vision.py uses `from ._utils import *`
# which binds get_statistics into its own namespace — patching only _utils is not enough).
import unsloth.models._utils as _unsloth_utils
import unsloth.models.vision as _unsloth_vision
_noop = lambda *a, **kw: None  # noqa: E731
_unsloth_utils.get_statistics = _noop
_unsloth_vision.get_statistics = _noop

def _resolve_model_path(model_name: str) -> str:
    """Return local HF cache snapshot path for model_name if available (Bug 9 fix).

    Passing a local path to from_pretrained sets _is_local=True in transformers,
    which skips the is_base_mistral() hub API call that fails when the network is
    unavailable. Falls back to the original name (HPC / first-download case).
    """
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
                print(f"[ft_qa_sft] Local cache for '{model_name}' at {resolved} is missing tokenizer files "
                      f"(incomplete download) — ignoring cache, downloading from hub instead.")
                return model_name
            print(f"[ft_qa_sft] Resolved '{model_name}' → local cache: {resolved}")
            return str(resolved)
    return model_name


SYSTEM_PROMPT = (
    "You are an electrochemistry research assistant. "
    "Answer clearly, technically, and faithfully to the provided scientific context."
)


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


def count_jsonl(path):
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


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


def load_jobs_jsonl(path):
    return load_jsonl(path)


def safe_dataset_num_proc() -> int:
    """Cap Unsloth's dataset-preprocessing worker count to what this job's SLURM
    cgroup actually has, split across the DDP ranks sharing the node.

    Unsloth's own default (unsloth_zoo.dataset_utils, used for both the initial
    "Tokenizing" pass and -- since it reuses the same map_kwargs dict -- the
    "Packing" pass) computes num_proc from psutil.cpu_count() /
    psutil.virtual_memory().available, both of which report the *whole node's*
    totals, not this job's --cpus-per-task/--mem allocation. On a 48-logical-CPU,
    386GB node with --cpus-per-task=8 --mem=48G, that produced num_proc=52 *per DDP
    rank* -- up to 104 concurrent tokenizer worker processes against an 8-CPU/48G
    cgroup. Root-caused against jobs 7727812/7729735 (Llama-3.1-8B ablation tasks
    0-3, D1/D2/D4): this oversubscription (a) caused the repeated
    ".nfs*: Device or resource busy" temp-dir races visible in every task's log
    during the "Tokenizing"/"Packing" phase, (b) is the likely trigger for the
    transient `ptxas failed with error code -9` (OOM-killed subprocess) seen
    minutes into task 0, before a single training step ran, and (c) for the
    `packing` variant specifically, plausibly let the two ranks' CPU-starved
    preprocessing phases (packing does strictly more multiprocessing work than
    plain tokenizing) drift apart by more than `ddp_timeout`'s default 30 minutes,
    so one rank's watchdog fired an ALLREDUCE timeout while the other was still
    stuck finishing/reaping its own oversubscribed worker pool.
    """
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
    for key in ["load_in_4bit", "load_in_8bit", "include_metadata", "packing", "dry_run"]:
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


def make_dataset(path, eos_token, include_metadata):
    rows = load_jsonl(path)
    texts = [build_prompt(x, eos_token, include_metadata=include_metadata) for x in rows]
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

    # Tunable hyperparameters default to None here (not their "real" value) so that
    # merge_job_into_args() can tell "not set on the CLI" apart from "explicitly set to
    # the same value as the default" and actually apply --jobs_file overrides; the real
    # defaults are filled in via _FALLBACK_DEFAULTS right after the merge. Without this,
    # any job-file value that happened to differ from the argparse default (e.g. a
    # lora_r sweep) was silently discarded — see D4 ablation bug writeup.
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

    # Eval needs no gradients/optimizer state, so it can run at a larger batch size than
    # training even on the same GPU. Defaults to 4x --batch_size (see _FALLBACK_DEFAULTS)
    # unless overridden -- this mirrors the fix already applied to ft_qa_sft_large.py
    # (see "Fix job-config-merge and eval-overhead bugs in SFT scripts"); it had NOT
    # actually been ported to this script despite project notes assuming it had. Periodic
    # in-training eval over a full validation set was measured taking 5.5h/pass at
    # eval_batch_size == train batch_size == 1 on the large-model script, and this script
    # runs eval every --eval_steps (200) over ~8k val examples at batch_size == 2 -- a
    # real, if secondary, contributor to the failed ablation runs' 26h+ wall time.
    ap.add_argument("--eval_batch_size", type=int, default=None)

    ap.add_argument("--include_metadata", action="store_true")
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
    train_file = data_dir / "qa_train.jsonl"
    val_file = data_dir / "qa_val.jsonl"
    if not train_file.exists():
        raise FileNotFoundError(f"Missing train file: {train_file}")
    if not val_file.exists():
        raise FileNotFoundError(f"Missing val file: {val_file}")

    dataset_name = slugify(data_dir.name)
    model_slug = slugify(args.model_label or Path(str(args.model_name)).name)
    timestamp = args.timestamp or datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"ft__{dataset_name}__{model_slug}__job{args.job_id}__task{args.task_index if args.task_index is not None else 'na'}__{timestamp}"
    output_dir = Path(args.output_root) / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    dtype = None if args.dtype == "auto" else getattr(torch, args.dtype)

    # Loaded separately (not via FastLanguageModel) so dry_run stays a lightweight,
    # no-GPU-download preview; the full model+tokenizer are loaded again below.
    eos_token = AutoTokenizer.from_pretrained(
        _resolve_model_path(args.model_name), trust_remote_code=True
    ).eos_token
    if not eos_token:
        raise ValueError(f"Tokenizer for {args.model_name} has no eos_token defined")

    train_ds, train_rows = make_dataset(train_file, eos_token, include_metadata=args.include_metadata)
    val_ds, val_rows = make_dataset(val_file, eos_token, include_metadata=args.include_metadata)

    run_params = {
        "task": "fine_tuning",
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
        "system_prompt": SYSTEM_PROMPT,
        "eos_token": eos_token,
        "include_metadata": args.include_metadata,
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

    # Quantized loading (bitsandbytes) implicitly pins the model to a single device
    # per process -- required, since quantized layers can't be arbitrarily sharded.
    # Without quantization, Unsloth/transformers falls back to `device_map="auto"`,
    # which under DDP tries to auto-shard the model across *every visible GPU* in
    # each rank's process (both GPUs, since CUDA_VISIBLE_DEVICES isn't masked per
    # rank here) instead of placing one full replica on that rank's own device --
    # accelerate then rejects it: "You can't train a model that has been loaded in
    # 8-bit or 4-bit precision on a different device than the one you're training
    # on" (misleading message; this reproduces with load_in_4bit=False too).
    # Confirmed: jobs 7959599/7959602 (Qwen2.5-3B/Llama-3.2-3B, no quantization,
    # 2-GPU DDP) hit this on both ranks; Phi-4-mini's no-quant fix never did,
    # because it also runs nproc_per_node=1 (see qa_sft_ablations.slurm), which
    # sidesteps this entirely (no second GPU to spuriously shard onto). Pinning
    # device_map explicitly to the current rank keeps 2-GPU DDP working without
    # quantization, matching every other model's training methodology.
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=_resolve_model_path(args.model_name),
        max_seq_length=args.max_seq_length,
        dtype=dtype,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        device_map={"": local_rank},
    )
    # Only fall back to eos_token when the tokenizer genuinely has no pad token --
    # unconditionally overwriting it broke Llama-3.2-3B-Instruct, which *does* have
    # a real, distinct pad token (<|finetune_right_pad_id|>) that just isn't set as
    # `pad_token` by default. Forcing pad_token == eos_token there meant every
    # padded position in a batch looked identical to a legitimate end-of-generation
    # token, and the saved checkpoint's tokenizer_config.json carried this forward
    # to inference: benchmarking the resulting checkpoint produced empty output for
    # ~41% of items (job 7960660, both llama32_3b variants), while the base model
    # (which resolves its own correct pad token fresh) and Qwen2.5-3B's fine-tuned
    # checkpoint (whose tokenizer doesn't collide the same way) were unaffected.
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

    training_args = TrainingArguments(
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
        # Default is 1800s (30 min) -- exactly the window inside which the Llama
        # `packing` ablation task (7729735_3) died with a NCCL ALLREDUCE watchdog
        # timeout (observed Timeout(ms)=1819000). That timeout was very likely a
        # downstream symptom of the CPU/RAM oversubscription described in
        # safe_dataset_num_proc() above (one rank's preprocessing lagging the other
        # past the deadline), which this change also fixes at the root; raising the
        # timeout here is a defensive second layer, not the primary fix.
        ddp_timeout=3600,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=torch.cuda.is_available() and not torch.cuda.is_bf16_supported(),
        report_to="none",
        seed=args.seed,
        run_name=run_name,
        remove_unused_columns=False,
    )
    # See safe_dataset_num_proc() docstring: Unsloth's own num_proc heuristic for
    # dataset tokenization/packing (unsloth_zoo.dataset_utils) reads
    # psutil.cpu_count()/psutil.virtual_memory().available, which reflect the whole
    # node rather than this job's SLURM cgroup allocation. Setting this attribute
    # directly on `training_args` before constructing SFTTrainer is how Unsloth's
    # dataset-prep code (`getattr(args, "dataset_num_proc", None)`) picks up an
    # explicit override instead of falling back to that node-wide auto-heuristic.
    training_args.dataset_num_proc = safe_dataset_num_proc()

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=args.packing,
        args=training_args,
    )

    # Diagnostic for task C13 (open question: is 2-GPU DDP actually distributed,
    # or do both ranks silently run as independent world-process-zero trainers --
    # the latter would explain why some 2-GPU runs left 2 full, independent
    # checkpoint histories, see FUTURE_TASKS.md task C13). Written per-rank so a
    # real 2-GPU run's on-disk artifacts directly show whether should_save/
    # is_world_process_zero correctly differ across ranks. Purely additive
    # (new print + new small file), no effect on training.
    ddp_diag = {
        "env_RANK": os.environ.get("RANK"),
        "env_LOCAL_RANK": os.environ.get("LOCAL_RANK"),
        "env_WORLD_SIZE": os.environ.get("WORLD_SIZE"),
        "torch_distributed_is_initialized": torch.distributed.is_initialized(),
        "torch_distributed_rank": torch.distributed.get_rank() if torch.distributed.is_initialized() else None,
        "torch_distributed_world_size": torch.distributed.get_world_size() if torch.distributed.is_initialized() else None,
        "trainer_process_index": trainer.args.process_index,
        "trainer_local_process_index": trainer.args.local_process_index,
        "trainer_is_world_process_zero": trainer.is_world_process_zero(),
        "trainer_should_save": trainer.args.should_save,
    }
    print(f"[ft_qa_sft][ddp_diag] {json.dumps(ddp_diag)}", flush=True)
    with open(output_dir / f"ddp_diag_rank{ddp_diag['env_RANK'] or '0'}.json", "w", encoding="utf-8") as f:
        json.dump(ddp_diag, f, indent=2)

    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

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
                "task": "fine_tuning",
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
