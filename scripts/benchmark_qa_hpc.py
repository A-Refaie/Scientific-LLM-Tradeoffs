#!/usr/bin/env python3
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import pandas as pd

BENCHMARK_SCRIPT = Path(__file__).resolve().parent / "benchmark_qa_local.py"

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train_runs_csv",
        type=str,
        default="/work/experiment_indexes/train_runs.csv",
        help="Path to train_runs.csv inside container",
    )
    parser.add_argument(
        "--benchmark_file",
        type=str,
        default="/work/data/FT_ready_v2_6758248/qa_benchmark.jsonl",
        help="Benchmark QA file inside container",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default="/work/benchmark_results",
        help="Root directory for benchmark outputs inside container",
    )
    parser.add_argument(
        "--array_index",
        type=int,
        default=0,
        help="Index from SLURM_ARRAY_TASK_ID",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=1,
        help="Total number of shards (size of Slurm array)",
    )
    parser.add_argument(
        "--max_items",
        type=int,
        default=None,
        help="MAX_ITEMS for benchmark script; omit or None for full benchmark",
    )
    return parser.parse_args()

def run_benchmark(model_name, model_path, benchmark_file, output_dir, max_items):
    # Runs benchmark_qa_local.py as a fresh subprocess rather than importing it and
    # calling main() in-process: a single long-lived process loading many multi-GB
    # models in a row was found to leak/fragment GPU memory (accelerate's device_map
    # "auto" starts CPU/disk-offloading layers a couple of models in, which the
    # bnb 4-bit quantizer then rejects outright). A fresh process per model
    # guarantees a clean CUDA context every time.
    config = {
        "model_name": model_name,
        "model_path": model_path,
        "benchmark_file": benchmark_file,
        "output_dir": output_dir,
        "max_items": max_items,
        "load_in_4bit": True,
        "load_in_8bit": False,
        "include_metadata": True,
        "batch_size": 16,  # was silently falling back to benchmark_qa_local.py's
        # hardcoded default of 2 (this dict never set the key, and pick() only
        # overrides when the key is present) -- badly underuses an idle 44GB L40S
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(config, f)
        config_path = f.name
    try:
        subprocess.run([sys.executable, str(BENCHMARK_SCRIPT), "--config", config_path])
    finally:
        Path(config_path).unlink(missing_ok=True)

def main():
    args = parse_args()

    df = pd.read_csv(args.train_runs_csv)
    df = df.drop_duplicates(subset=["run_name", "best_model_checkpoint"]).reset_index(drop=True)

    if args.num_shards > 1:
        df = df.iloc[args.array_index :: args.num_shards].reset_index(drop=True)

    for _, row in df.iterrows():
        run_name = row["run_name"]
        ft_checkpoint = row["best_model_checkpoint"]
        base_model = row["model_name"]
        dataset_name = row["dataset_name"]

        # Fine-tuned — benchmark_qa_local.py always nests output in its own
        # "<dataset>__<model>__<timestamp>" subdir, so "done" means any such
        # subdir under here has a benchmark_summary.csv, not one directly inside it.
        ft_output_dir = Path(args.output_root) / dataset_name / run_name / "ft"
        if list(ft_output_dir.glob("*/benchmark_summary.csv")):
            print(f"[SKIP] FT benchmark already exists for {run_name}")
        else:
            print(f"[RUN] FT benchmark for {run_name}")
            run_benchmark(None, ft_checkpoint, args.benchmark_file, str(ft_output_dir), args.max_items)

        # Base model
        base_output_dir = Path(args.output_root) / dataset_name / run_name / "base"
        if list(base_output_dir.glob("*/benchmark_summary.csv")):
            print(f"[SKIP] Base benchmark already exists for {run_name} ({base_model})")
        else:
            print(f"[RUN] Base benchmark for {run_name} with base model {base_model}")
            run_benchmark(base_model, None, args.benchmark_file, str(base_output_dir), args.max_items)

if __name__ == "__main__":
    main()
