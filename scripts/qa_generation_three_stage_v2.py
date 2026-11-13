#!/usr/bin/env python3
"""
Three-stage pipeline for vLLM server workflow.

Behavior in this rewritten version:
- Ingested article text files are written to OUTPUT_ROOT/output/<article>.txt
- Per-article folders are still created at OUTPUT_ROOT/output/<article>/, but left empty after ingest
- All chunk files are written to OUTPUT_ROOT/output/chunks/
- QA generation runs once on a directory of chunk files, not one chunk at a time
- Generated QA files are copied into the corresponding article directory
- Final merged per-article JSONL files are written inside each article directory
- Aggregate outputs are written to OUTPUT_ROOT/final/
"""

import atexit
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml
from transformers import AutoTokenizer
from chunk_data import chunk_data

VLLM_SERVER_PROC = None
VLLM_SERVER_LOG_FH = None

def current_api_base() -> str:
    host = os.environ.get("API_HOST", "127.0.0.1")
    port = os.environ.get("API_PORT", "8000")
    return f"http://{host}:{port}/v1"

def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def run_command(cmd, check: bool = False, timeout=None, env=None):
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    if check and result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(cmd)}\n"
            f"stdout:\n{result.stdout}\n"
            f"stderr:\n{result.stderr}"
        )
    return result


def print_slurm_settings():
    keys = [
        "SLURM_JOB_ID",
        "SLURM_ARRAY_JOB_ID",
        "SLURM_ARRAY_TASK_ID",
        "SLURM_JOB_NAME",
        "SLURM_NNODES",
        "SLURM_NTASKS",
        "SLURM_CPUS_PER_TASK",
        "SLURM_MEM_PER_NODE",
        "SLURM_MEM_PER_CPU",
        "SLURM_JOB_GPUS",
        "SDK_CONFIG",
        "COMBINE_CONFIG",
        "OUTPUT_ROOT",
        "STAGE",
        "NUM_PAIRS_PER_CHUNK",
        "MAX_CHUNKS_PER_ARTICLE",
        "ARTICLE_ALLOWLIST_FILE",
        "QUALITY_MIN_WORD_COUNT",
        "QUALITY_MIN_AVG_WORD_LEN",
        "QUALITY_MAX_AVG_WORD_LEN",
        "QUALITY_MAX_NON_ASCII_FRACTION",
        "NUM_BLOCKS",
        "BLOCK_INDEX",
        "API_PORT",
        "API_HOST",
        "MODEL_NAME",
        "CHUNKER_MODEL_NAME",
        "TENSOR_PARALLEL_SIZE",
        "GLOBAL_MAX_SEQ_LEN",
        "CHUNKER_MAX_SEQ_LENGTH",
        "CHUNK_MAX_GENERATION_TOKENS",
        "CHUNK_OVERLAP",
        "MAX_MODEL_LEN",
        "MAX_NUM_SEQS",
        "MAX_NUM_BATCHED_TOKENS",
        "GPU_MEMORY_UTILIZATION",
        "VLLM_LOG_DIR",
        "KILL_STALE_VLLM",
    ]

    print("=== SLURM / ENV SETTINGS ===", flush=True)
    for key in keys:
        print(f"{key}={os.environ.get(key, '')}", flush=True)
    print("=== END SLURM / ENV SETTINGS ===\n", flush=True)
    
    for env_name in ["SDK_CONFIG", "COMBINE_CONFIG"]:
        path_value = os.environ.get(env_name, "").strip()
        print(f"=== {env_name} SELECTED YAML ===", flush=True)
        print(f"{env_name}={path_value}", flush=True)

        if not path_value:
            print(f"{env_name} is not set.", flush=True)
            print(f"=== END {env_name} SELECTED YAML ===\n", flush=True)
            continue

        path = Path(path_value)
        if not path.exists():
            print(f"File not found: {path}", flush=True)
            print(f"=== END {env_name} SELECTED YAML ===\n", flush=True)
            continue

        try:
            cfg = load_yaml(path)
            generation = cfg.get("generation", {})
            prompts = cfg.get("prompts", {})

            print("--- generation ---", flush=True)
            print(json.dumps(generation, indent=2, ensure_ascii=False), flush=True)

            print("--- prompts ---", flush=True)
            print(json.dumps(prompts, indent=2, ensure_ascii=False), flush=True)
        except Exception as e:
            print(f"Failed to read {path}: {e}", flush=True)

        print(f"=== END {env_name} SELECTED YAML ===\n", flush=True)

def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def reset_dir(path: Path) -> Path:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_preview(path: Path, pattern: str = "*", limit: int = 5):
    if not path.exists():
        return []
    items = sorted(path.glob(pattern))
    return [p.name for p in items[:limit]]


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect_json_records(file_path: Path):
    records = []
    if not file_path.exists():
        return records

    with file_path.open("r", encoding="utf-8") as f:
        if file_path.suffix == ".jsonl":
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        elif file_path.suffix == ".json":
            data = json.load(f)
            if isinstance(data, list):
                records.extend(data)
            else:
                records.append(data)
    return records


def write_jsonl(records, file_path: Path):
    with file_path.open("w", encoding="utf-8") as f:
        for record in records:
            json.dump(record, f, ensure_ascii=False)
            f.write("\n")


def is_tcp_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1.0)
        return sock.connect_ex((host, port)) == 0


def get_block_params():
    num_blocks = int(os.environ.get("NUM_BLOCKS", "1"))
    block_index = int(os.environ.get("BLOCK_INDEX", "0"))
    if num_blocks < 1:
        raise ValueError("NUM_BLOCKS must be >= 1")
    if not (0 <= block_index < num_blocks):
        raise ValueError("BLOCK_INDEX must satisfy 0 <= BLOCK_INDEX < NUM_BLOCKS")
    return num_blocks, block_index


def select_block_items(items):
    num_blocks, block_index = get_block_params()
    return items[block_index::num_blocks]


def block_suffix():
    num_blocks, block_index = get_block_params()
    return f"block_{block_index}_of_{num_blocks}"


def manifest_path(output_root: Path):
    generated_dir = ensure_dir(output_root / "generated")
    return generated_dir / "chunk_manifest.json"


def preflight_check(pdf_folder: Path, config_file: Path, output_root: Path, require_gpu: bool, stage: str):
    print("=== PREFLIGHT CHECK ===", flush=True)
    print(f"Working directory: {Path.cwd()}", flush=True)
    print(f"PDF_FOLDER: {pdf_folder}", flush=True)
    print(f"SDK_CONFIG: {config_file}", flush=True)
    print(f"OUTPUT_ROOT: {output_root}", flush=True)
    print(f"STAGE: {stage}", flush=True)
    if stage == "generate":
        print(f"Generation block assignment: {block_suffix()}", flush=True)

    errors = []

    if not config_file.exists():
        errors.append(f"Missing config file: {config_file}")
    elif not config_file.is_file():
        errors.append(f"Config path is not a file: {config_file}")

    if not pdf_folder.exists():
        errors.append(f"Missing PDF folder: {pdf_folder}")
    elif not pdf_folder.is_dir():
        errors.append(f"PDF folder is not a directory: {pdf_folder}")

    pdf_files = sorted(pdf_folder.glob("*.pdf")) if pdf_folder.exists() else []
    print(f"Found {len(pdf_files)} PDF files", flush=True)
    if pdf_files:
        print("First PDFs:", [p.name for p in pdf_files[:5]], flush=True)

    ensure_dir(output_root)
    ensure_dir(output_root / "output")
    ensure_dir(output_root / "output" / "chunks")
    ensure_dir(output_root / "generated")
    ensure_dir(output_root / "cleaned")
    ensure_dir(output_root / "final")

    write_test = output_root / "write_test.txt"
    try:
        write_test.write_text("ok\n", encoding="utf-8")
        print(f"Write test passed: {write_test}", flush=True)
    except Exception as e:
        errors.append(f"Cannot write to output folder {output_root}: {e}")

    sdk_bin = shutil.which("synthetic-data-kit")
    if sdk_bin is None:
        errors.append("synthetic-data-kit not found in PATH")
    else:
        print(f"synthetic-data-kit found: {sdk_bin}", flush=True)

    if require_gpu:
        try:
            import torch
            print("torch.cuda.is_available():", torch.cuda.is_available(), flush=True)
            print("torch.cuda.device_count():", torch.cuda.device_count(), flush=True)
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    print(f"GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)
        except Exception as e:
            print(f"GPU check warning: {e}", flush=True)

    if errors:
        print("\nPREFLIGHT FAILED", flush=True)
        for err in errors:
            print(f"- {err}", flush=True)
        sys.exit(1)

    print("Preflight passed.\n", flush=True)


def build_one_summary_per_article(article_dir: Path, summaries, config_file: Path):
    if not summaries:
        return None

    merge_input_file = article_dir / "combined_summary_input.txt"
    merge_output_dir = ensure_dir(article_dir / "_merged_summary")
    combined_text = "\n\n===== CHUNK SUMMARY =====\n\n".join(summaries)
    merge_input_file.write_text(combined_text, encoding="utf-8")

    result = run_command([
        "synthetic-data-kit",
        "-c", str(config_file),
        "create",
        str(merge_input_file),
        "--num-pairs", "1",
        "--type", "summary",
        "--api-base", current_api_base(),
        "--output-dir", str(merge_output_dir),
    ])

    print("Merged summary stdout:\n", result.stdout, flush=True)
    if result.returncode != 0:
        print("Merged summary stderr:\n", result.stderr, flush=True)
        return None

    merged_records = []
    for file_path in sorted(merge_output_dir.iterdir()):
        if file_path.suffix in {".json", ".jsonl"}:
            merged_records.extend(collect_json_records(file_path))

    for record in merged_records:
        if "summary" in record:
            return {"summary": record["summary"]}

    return None

def article_chunk_prefix(article_name: str) -> str:
    return f"{article_name}__"


def normalize_chunk_filenames(article_name: str, chunk_paths: Iterable[Path], chunks_dir: Path) -> List[Path]:
    normalized = []
    prefix = article_chunk_prefix(article_name)

    for idx, raw_path in enumerate(chunk_paths, start=1):
        path = Path(raw_path)
        if path.parent != chunks_dir:
            new_name = f"{prefix}{path.name}"
            target = chunks_dir / new_name
            if path.exists() and path.resolve() != target.resolve():
                if target.exists():
                    target.unlink()
                shutil.move(str(path), str(target))
            path = target
        elif not path.name.startswith(prefix):
            target = chunks_dir / f"{prefix}{path.name}"
            if target.exists() and target != path:
                target.unlink()
            if path.exists() and target != path:
                path.rename(target)
            path = target

        if not path.exists():
            fallback = chunks_dir / f"{prefix}chunk_{idx:04d}.txt"
            path = fallback

        normalized.append(path)

    return normalized


def compute_text_quality_metrics(text: str) -> Dict[str, float]:
    words = text.split()
    word_count = len(words)
    avg_word_len = (sum(len(w) for w in words) / word_count) if word_count else 0.0
    non_ascii_count = sum(1 for ch in text if ord(ch) > 127)
    non_ascii_fraction = (non_ascii_count / len(text)) if text else 0.0
    return {
        "word_count": word_count,
        "avg_word_len": avg_word_len,
        "non_ascii_fraction": non_ascii_fraction,
    }


def assess_article_quality(text: str) -> Dict[str, Any]:
    """Task B3: flag likely-garbled ingested text (e.g. from scanned-image
    PDFs with poor OCR, or from PDF-to-text extraction artifacts like
    table-of-contents dot-leaders collapsing into thousands of single-char
    tokens) before it reaches chunking/generation. Thresholds are
    env-overridable since "normal" prose stats vary by source corpus.

    QUALITY_MAX_NON_ASCII_FRACTION default validated against this project's
    real local corpus (2026-08-25): the originally-guessed 0.05 false-
    positived on legitimate English-language articles that simply have
    accented author names or common electrochemistry symbols (µ, °, Ω) --
    e.g. a real, well-formed article scored 0.061 non-ASCII purely from
    French co-author names. The corpus's actual non-ASCII fraction
    distribution has a sharp discontinuity around 0.10-0.20 (p97=0.05,
    p98=0.20) separating normal prose from two real problem classes above
    it: non-English-language articles (mostly Japanese-journal PDFs, up to
    0.92) that would produce nonsense English QA pairs same as garbled OCR
    would, and genuine extraction corruption. 0.10 sits cleanly in that gap.
    """
    metrics = compute_text_quality_metrics(text)
    min_word_count = int(os.environ.get("QUALITY_MIN_WORD_COUNT", "500"))
    min_avg_word_len = float(os.environ.get("QUALITY_MIN_AVG_WORD_LEN", "3.0"))
    max_avg_word_len = float(os.environ.get("QUALITY_MAX_AVG_WORD_LEN", "12.0"))
    max_non_ascii_fraction = float(os.environ.get("QUALITY_MAX_NON_ASCII_FRACTION", "0.10"))

    reasons = []
    if metrics["word_count"] < min_word_count:
        reasons.append(f"word_count={metrics['word_count']}<{min_word_count}")
    if metrics["avg_word_len"] < min_avg_word_len:
        reasons.append(f"avg_word_len={metrics['avg_word_len']:.2f}<{min_avg_word_len}")
    if metrics["avg_word_len"] > max_avg_word_len:
        reasons.append(f"avg_word_len={metrics['avg_word_len']:.2f}>{max_avg_word_len}")
    if metrics["non_ascii_fraction"] > max_non_ascii_fraction:
        reasons.append(f"non_ascii_fraction={metrics['non_ascii_fraction']:.3f}>{max_non_ascii_fraction}")

    metrics["is_low_quality"] = len(reasons) > 0
    metrics["reasons"] = reasons
    return metrics


def compute_low_quality_articles(output_dir: Path) -> Dict[str, Dict[str, Any]]:
    flagged = {}
    for txt_path in sorted(output_dir.glob("*.txt")):
        text = txt_path.read_text(encoding="utf-8", errors="replace")
        metrics = assess_article_quality(text)
        if metrics["is_low_quality"]:
            flagged[txt_path.stem] = metrics
    return flagged


def low_quality_report_path(output_dir: Path) -> Path:
    return output_dir / "low_quality_articles.txt"


def write_low_quality_report(output_dir: Path, flagged: Dict[str, Dict[str, Any]]) -> Path:
    report_path = low_quality_report_path(output_dir)
    with report_path.open("w", encoding="utf-8") as f:
        for article_name in sorted(flagged.keys()):
            reasons = "; ".join(flagged[article_name]["reasons"])
            f.write(f"{article_name}\t{reasons}\n")
    return report_path


def load_low_quality_articles(output_dir: Path) -> set:
    report_path = low_quality_report_path(output_dir)
    if not report_path.exists():
        return set()
    names = set()
    with report_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                names.add(line.split("\t", 1)[0])
    return names


def ingest_pdfs(pdf_folder: Path, config_file: Path, output_dir: Path):
    print("=== INGEST STAGE ===", flush=True)
    pdf_files = sorted(pdf_folder.glob("*.pdf"))
    print(f"PDF count: {len(pdf_files)}", flush=True)

    for pdf_path in pdf_files:
        article_name = pdf_path.stem
        article_output_dir = ensure_dir(output_dir / article_name)
        shared_ingest_txt = output_dir / f"{article_name}.txt"

        if shared_ingest_txt.exists() and shared_ingest_txt.stat().st_size > 0:
            print(f"Skipping already ingested PDF: {pdf_path.name}", flush=True)
            continue

        print(f"Ingesting PDF: {pdf_path.name}", flush=True)
        result = run_command([
            "synthetic-data-kit",
            "-c", str(config_file),
            "ingest", str(pdf_path),
        ])

        print(result.stdout, flush=True)
        if result.returncode != 0:
            print(result.stderr, flush=True)
            continue

        if shared_ingest_txt.exists():
            print(f"Kept ingested text in shared output dir: {shared_ingest_txt}", flush=True)
            print(f"Article directory created but left empty: {article_output_dir}", flush=True)
        else:
            print(f"Expected ingest text not found: {shared_ingest_txt}", flush=True)

    print("=== QUALITY CHECK (poor OCR / garbled text detection) ===", flush=True)
    flagged = compute_low_quality_articles(output_dir)
    report_path = write_low_quality_report(output_dir, flagged)
    print(f"Flagged {len(flagged)} low-quality article(s), written to {report_path}", flush=True)
    for article_name in sorted(flagged.keys())[:10]:
        print(f"  {article_name}: {'; '.join(flagged[article_name]['reasons'])}", flush=True)
    if len(flagged) > 10:
        print(f"  ... and {len(flagged) - 10} more", flush=True)

    print("Ingest stage finished.", flush=True)


def chunk_articles(output_root: Path):
    print("=== CHUNK STAGE ===", flush=True)
    output_dir = ensure_dir(output_root / "output")
    chunks_dir = reset_dir(output_dir / "chunks")
    manifest = manifest_path(output_root)

    article_dirs = sorted([p for p in output_dir.iterdir() if p.is_dir() and p.name != "chunks"])
    print(f"Article folder count for chunking: {len(article_dirs)}", flush=True)

    # Task B3: skip articles flagged as poor-OCR/garbled during ingest. If the
    # ingest stage didn't run in this invocation (e.g. STAGE=chunk against an
    # already-ingested corpus), compute the check fresh here instead of
    # silently skipping nothing.
    low_quality = load_low_quality_articles(output_dir)
    if not low_quality and not low_quality_report_path(output_dir).exists():
        low_quality = set(compute_low_quality_articles(output_dir).keys())
    if low_quality:
        before_count = len(article_dirs)
        article_dirs = [d for d in article_dirs if d.name not in low_quality]
        print(
            f"Skipping {before_count - len(article_dirs)} low-quality article(s) "
            f"(flagged by B3 quality check) out of {before_count}: "
            f"{sorted(low_quality)[:10]}{'...' if len(low_quality) > 10 else ''}",
            flush=True,
        )

    model_name = os.environ.get(
        "CHUNKER_MODEL_NAME",
        os.environ.get("MODEL_NAME", "unsloth/Phi-4-mini-instruct"),
    )
    max_seq_len = int(os.environ.get("CHUNKER_MAX_SEQ_LENGTH", os.environ.get("GLOBAL_MAX_SEQ_LEN", "4096")))
    max_generation_tokens = int(os.environ.get("CHUNK_MAX_GENERATION_TOKENS", "512"))
    overlap = int(os.environ.get("CHUNK_OVERLAP", "64"))

    print(f"Loading tokenizer: {model_name}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    chunk_map = {}

    for article_dir in article_dirs:
        article_name = article_dir.name
        article_txt = output_dir / f"{article_name}.txt"
        if not article_txt.exists():
            print(f"Missing ingested text for chunking: {article_txt}", flush=True)
            continue

        print(f"Chunking article: {article_name}", flush=True)
        raw_chunk_filenames = chunk_data(
            filename=str(article_txt),
            tokenizer=tokenizer,
            max_seq_length=max_seq_len,
            max_generation_tokens=max_generation_tokens,
            overlap=overlap,
            output_folder=str(chunks_dir),
        )

        normalized_chunks = normalize_chunk_filenames(article_name, raw_chunk_filenames, chunks_dir)
        chunk_map[article_name] = [str(x) for x in normalized_chunks if Path(x).exists()]
        print(f"Chunk count for {article_name}: {len(chunk_map[article_name])}", flush=True)

    with manifest.open("w", encoding="utf-8") as f:
        json.dump(chunk_map, f, ensure_ascii=False, indent=2)

    print(f"Wrote chunk manifest: {manifest}", flush=True)
    print(f"Chunk dir preview: {list_preview(chunks_dir, '*', limit=10)}", flush=True)
    print("Chunk stage finished.", flush=True)


def stop_vllm_server():
    global VLLM_SERVER_PROC, VLLM_SERVER_LOG_FH

    if VLLM_SERVER_PROC is not None:
        try:
            if VLLM_SERVER_PROC.poll() is None:
                print("Attempting to terminate the VLLM server gracefully...", flush=True)
                try:
                    os.killpg(os.getpgid(VLLM_SERVER_PROC.pid), signal.SIGTERM)
                except Exception:
                    VLLM_SERVER_PROC.terminate()
                try:
                    VLLM_SERVER_PROC.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    print("Graceful shutdown timed out; killing the VLLM server...", flush=True)
                    try:
                        os.killpg(os.getpgid(VLLM_SERVER_PROC.pid), signal.SIGKILL)
                    except Exception:
                        VLLM_SERVER_PROC.kill()
                    VLLM_SERVER_PROC.wait(timeout=10)
                print("Server terminated gracefully.", flush=True)
        except Exception as e:
            print(f"Warning while stopping vLLM server: {e}", flush=True)
        finally:
            VLLM_SERVER_PROC = None

    if VLLM_SERVER_LOG_FH is not None:
        try:
            VLLM_SERVER_LOG_FH.close()
        except Exception:
            pass
        VLLM_SERVER_LOG_FH = None


def start_vllm_server():
    global VLLM_SERVER_PROC, VLLM_SERVER_LOG_FH

    if VLLM_SERVER_PROC is not None and VLLM_SERVER_PROC.poll() is None:
        print("vLLM server already running.", flush=True)
        return

    model_name = os.environ.get("MODEL_NAME", "unsloth/Phi-4-mini-instruct")
    api_port = int(os.environ.get("API_PORT", "8000"))
    host = os.environ.get("API_HOST", "127.0.0.1")
    gpu_memory_utilization = os.environ.get("GPU_MEMORY_UTILIZATION", "0.92")
    global_max_seq_len = int(os.environ.get("GLOBAL_MAX_SEQ_LEN", "4096"))
    max_model_len = os.environ.get("MAX_MODEL_LEN", str(global_max_seq_len))
    tensor_parallel_size = int(os.environ.get("TENSOR_PARALLEL_SIZE", "1"))
    max_num_seqs = os.environ.get("MAX_NUM_SEQS", "32")
    max_num_batched_tokens = os.environ.get("MAX_NUM_BATCHED_TOKENS", "1024")

    if is_tcp_port_in_use(host, api_port):
        if env_bool("KILL_STALE_VLLM", False):
            run_command(["pkill", "-f", "vllm.entrypoints.openai.api_server"], check=False, timeout=30)
            time.sleep(3)
        if is_tcp_port_in_use(host, api_port):
            raise RuntimeError(
                f"API port {host}:{api_port} is already in use. "
                f"Pick a different API_PORT or stop the old server."
            )

    log_dir = Path(os.environ.get("VLLM_LOG_DIR", "logs"))
    ensure_dir(log_dir)

    job_id = os.environ.get("SLURM_ARRAY_JOB_ID", "local")
    array_id = os.environ.get("SLURM_ARRAY_TASK_ID", "0")
    log_path = log_dir / f"vllm_{job_id}_A{array_id}.log"

    print(f"Starting vLLM server on {host}:{api_port}", flush=True)
    print(f"vLLM log file: {log_path}", flush=True)

    env = os.environ.copy()
    env.pop("VLLM_PORT", None)
    env.pop("VLLM_HOST_IP", None)

    VLLM_SERVER_LOG_FH = log_path.open("a", encoding="utf-8")

    cmd = [
        sys.executable,
        "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_name,
        "--tensor-parallel-size", str(tensor_parallel_size),
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--max-model-len", str(max_model_len),
        "--max-num-seqs", str(max_num_seqs),
        "--max-num-batched-tokens", str(max_num_batched_tokens),
        "--host", host,
        "--port", str(api_port),
    ]

    chat_template = os.environ.get("CHAT_TEMPLATE")
    if chat_template:
        cmd.extend(["--chat-template", chat_template])

    served_model_name = os.environ.get("SERVED_MODEL_NAME")
    if served_model_name:
        cmd.extend(["--served-model-name", served_model_name])

    print("Launching vLLM command:", " ".join(cmd), flush=True)

    VLLM_SERVER_PROC = subprocess.Popen(
        cmd,
        stdout=VLLM_SERVER_LOG_FH,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
        preexec_fn=os.setsid,
    )


def wait_for_vllm_server():
    api_port = os.environ.get("API_PORT", "8000")
    host = os.environ.get("API_HOST", "127.0.0.1")
    url = f"http://{host}:{api_port}/v1/models"

    for _ in range(90):
        if VLLM_SERVER_PROC is not None and VLLM_SERVER_PROC.poll() is not None:
            raise RuntimeError("vLLM server exited before becoming ready.")
        try:
            urllib.request.urlopen(url, timeout=2)
            print(f"vLLM server is ready at {url}", flush=True)
            return
        except Exception:
            time.sleep(5)

    raise RuntimeError("vLLM server failed to become ready in time.")


def load_chunk_manifest(output_root: Path):
    manifest = manifest_path(output_root)
    if not manifest.exists():
        raise FileNotFoundError(
            f"Chunk manifest not found: {manifest}. Run STAGE=chunk first."
        )

    with manifest.open("r", encoding="utf-8") as f:
        return json.load(f)


def stage_block_chunk_inputs(output_root: Path, chunk_map: Dict[str, List[str]], article_names: List[str]) -> Path:
    generated_dir = ensure_dir(output_root / "generated")
    block_input_dir = reset_dir(generated_dir / f"chunk_inputs_{block_suffix()}")

    for article_name in article_names:
        for chunk_filename in chunk_map.get(article_name, []):
            src = Path(chunk_filename)
            if not src.exists():
                continue
            shutil.copy2(src, block_input_dir / src.name)

    return block_input_dir


def article_name_from_chunk_file(chunk_file: Path) -> str:
    name = chunk_file.stem
    if "__" in name:
        return name.split("__", 1)[0]
    return name


def generated_file_matches_chunk(file_path: Path, article_chunk_stems: set) -> bool:
    stem = file_path.stem

    for chunk_stem in article_chunk_stems:
        if stem == chunk_stem:
            return True
        if stem.startswith(chunk_stem):
            return True
        if chunk_stem.startswith(stem):
            return True

        normalized_stem = stem.replace("-", "_")
        normalized_chunk = chunk_stem.replace("-", "_")
        if normalized_stem == normalized_chunk:
            return True
        if normalized_stem.startswith(normalized_chunk):
            return True
        if normalized_chunk.startswith(normalized_stem):
            return True

    return False

def chunk_position_from_file(chunk_file: Path) -> Optional[int]:
    # chunk_data() names chunks "{article}_{i}{ext}" with i 0-indexed in
    # left-to-right article order (see chunk_data.py) -- the three_stage
    # pipeline additionally prefixes "{article}__" (see
    # article_chunk_prefix()/normalize_chunk_filenames()), so the trailing
    # "_<int>" on the stem is the chunk's position within its article.
    match = re.search(r"_(\d+)$", chunk_file.stem)
    return int(match.group(1)) if match else None


def generate_from_chunks(output_root: Path, config_file: Path, combine_config_file: Path, num_pairs_per_chunk: int, max_chunks_per_article: Optional[int] = None):
    print("=== GENERATE STAGE ===", flush=True)

    output_dir = ensure_dir(output_root / "output")
    final_dir = ensure_dir(output_root / "final")
    generated_dir = ensure_dir(output_root / "generated")
    chunk_map = load_chunk_manifest(output_root)

    start_vllm_server()
    wait_for_vllm_server()

    try:
        print("Running synthetic-data-kit system-check...", flush=True)
        result = run_command([
            "synthetic-data-kit",
            "-c", str(config_file),
            "system-check",
            "--api-base", current_api_base(),
        ])
        print(result.stdout, flush=True)
        if result.returncode != 0:
            print(result.stderr, flush=True)
            sys.exit(result.returncode)

        article_names = sorted(chunk_map.keys())

        allowlist_file = os.environ.get("ARTICLE_ALLOWLIST_FILE", "").strip()
        if allowlist_file:
            with open(allowlist_file, "r", encoding="utf-8") as f:
                allowlist = {line.strip() for line in f if line.strip()}
            before_count = len(article_names)
            article_names = [a for a in article_names if a in allowlist]
            missing = allowlist - set(article_names)
            print(
                f"ARTICLE_ALLOWLIST_FILE={allowlist_file}: kept {len(article_names)}/{before_count} articles "
                f"({len(allowlist)} requested, {len(missing)} not found in chunk manifest)",
                flush=True,
            )

        article_names = select_block_items(article_names)
        print(f"Article count assigned to this generation block: {len(article_names)}", flush=True)

        block_input_dir = stage_block_chunk_inputs(output_root, chunk_map, article_names)
        raw_generated_dir = reset_dir(generated_dir / f"raw_qa_{block_suffix()}")

        chunk_files = sorted(p for p in block_input_dir.glob("*.txt") if p.is_file())
        print(f"Chunk file count assigned to this block: {len(chunk_files)}", flush=True)
        print(f"Chunk input preview: {[p.name for p in chunk_files[:10]]}", flush=True)

        if max_chunks_per_article is not None:
            before_count = len(chunk_files)
            chunk_files = [
                p for p in chunk_files
                if (pos := chunk_position_from_file(p)) is not None and pos < max_chunks_per_article
            ]
            print(
                f"MAX_CHUNKS_PER_ARTICLE={max_chunks_per_article}: kept {len(chunk_files)}/{before_count} "
                f"chunk files (dropped later-position chunks per article)",
                flush=True,
            )

        article_generated_files = {article_name: [] for article_name in article_names}

        for chunk_file in chunk_files:
            article_name = article_name_from_chunk_file(chunk_file)
            print(f"Running QA generation for chunk file: {chunk_file}", flush=True)

            before_files = {p.name for p in raw_generated_dir.iterdir() if p.is_file()}

            result = run_command([
                "synthetic-data-kit",
                "-c", str(config_file),
                "create",
                str(chunk_file),
                "--num-pairs", str(num_pairs_per_chunk),
                "--type", "qa",
                "--api-base", current_api_base(),
                "--output-dir", str(raw_generated_dir),
                "--verbose",
            ])

            print(result.stdout, flush=True)
            if result.returncode != 0:
                print(result.stderr, flush=True)
                sys.exit(result.returncode)

            after_files = {p.name for p in raw_generated_dir.iterdir() if p.is_file()}
            new_files = sorted((raw_generated_dir / name) for name in (after_files - before_files))

            if not new_files:
                print(f"Warning: no new output files detected for chunk {chunk_file.name}", flush=True)
                fallback_matches = [
                    p for p in sorted(raw_generated_dir.iterdir())
                    if p.is_file()
                    and p.suffix in {".json", ".jsonl"}
                    and generated_file_matches_chunk(p, {chunk_file.stem})
                ]
                new_files = fallback_matches

            print(f"Detected {len(new_files)} output file(s) for chunk {chunk_file.name}", flush=True)

            if article_name not in article_generated_files:
                article_generated_files[article_name] = []
            article_generated_files[article_name].extend(new_files)

        all_records = []

        for article_name in article_names:
            article_dir = ensure_dir(output_dir / article_name)
            article_file = article_dir / f"{article_name}_qa_pairs.jsonl"
            article_records = []
            chunk_summaries = []

            article_files = []
            seen = set()
            for p in article_generated_files.get(article_name, []):
                if p.exists() and p.suffix in {".json", ".jsonl"} and str(p) not in seen:
                    seen.add(str(p))
                    article_files.append(p)

            if not article_files:
                print(f"No generated QA files found for article: {article_name}", flush=True)
                write_jsonl([], article_file)
                continue

            print(f"Collecting generated QA for article: {article_name}", flush=True)

            for file_path in sorted(article_files):
                shutil.copy2(file_path, article_dir / file_path.name)
                records = collect_json_records(file_path)

                for record in records:
                    if "summary" in record:
                        chunk_summaries.append(record["summary"])

                    record_without_summary = dict(record)
                    record_without_summary.pop("summary", None)
                    if record_without_summary:
                        article_records.append(record_without_summary)

            merged_summary_record = build_one_summary_per_article(
                article_dir=article_dir,
                summaries=chunk_summaries,
                config_file=combine_config_file,
            )

            if merged_summary_record is not None:
                article_records.append(merged_summary_record)

            write_jsonl(article_records, article_file)
            print(f"Wrote article QA file: {article_file}", flush=True)
            all_records.extend(article_records)

        suffix = block_suffix()
        write_jsonl(all_records, final_dir / f"all_qa_pairs.{suffix}.jsonl")

        qa_pairs_list = []
        summaries_list = []
        for record in all_records:
            if "qa_pairs" in record and isinstance(record["qa_pairs"], list):
                qa_pairs_list.extend(record["qa_pairs"])
            if "summary" in record:
                summaries_list.append({"summary": record["summary"]})

        write_jsonl(qa_pairs_list, final_dir / f"qa_pairs_only.{suffix}.jsonl")
        write_jsonl(summaries_list, final_dir / f"summaries_only.{suffix}.jsonl")

        print("\nRaw generated directory preview:", flush=True)
        print(list_preview(raw_generated_dir, "*", limit=20), flush=True)

        print("\nFinal directory preview:", flush=True)
        print(list_preview(final_dir, "*", limit=20), flush=True)
        print("Generate stage finished.", flush=True)

    finally:
        stop_vllm_server()
def main():
    print_slurm_settings()

    script_dir = Path(__file__).resolve().parent
    work_dir = script_dir.parent

    default_pdf_folder = work_dir / "data" / "Scopus_articles" / "oa_pdfs_2010_2026"
    default_config_file = script_dir / "synthetic_data_kit_config.yaml"
    default_output_root = work_dir / "data" / "Synthetic_data_v2"

    pdf_folder = Path(os.environ.get("PDF_FOLDER", str(default_pdf_folder)))
    config_file = Path(os.environ.get("SDK_CONFIG", str(default_config_file)))
    combine_config_file = Path(os.environ.get("COMBINE_CONFIG", str(config_file)))
    output_root = Path(os.environ.get("OUTPUT_ROOT", str(default_output_root)))
    stage = os.environ.get("STAGE", "all").strip().lower()
    num_pairs_per_chunk = int(os.environ.get("NUM_PAIRS_PER_CHUNK", "5"))
    max_chunks_per_article_raw = os.environ.get("MAX_CHUNKS_PER_ARTICLE", "").strip()
    max_chunks_per_article = int(max_chunks_per_article_raw) if max_chunks_per_article_raw else None

    if stage not in {"ingest", "chunk", "generate", "all"}:
        raise ValueError("STAGE must be one of: ingest, chunk, generate, all")

    require_gpu = stage in {"chunk", "generate", "all"}
    preflight_check(pdf_folder, config_file, output_root, require_gpu=require_gpu, stage=stage)

    output_dir = ensure_dir(output_root / "output")

    if stage in {"ingest", "all"}:
        ingest_pdfs(pdf_folder, config_file, output_dir)

    if stage in {"chunk", "all"}:
        chunk_articles(output_root)

    if stage in {"generate", "all"}:
        generate_from_chunks(output_root, config_file, combine_config_file, num_pairs_per_chunk, max_chunks_per_article)

    print("Script completed successfully!", flush=True)


atexit.register(stop_vllm_server)

if __name__ == "__main__":
    main()
