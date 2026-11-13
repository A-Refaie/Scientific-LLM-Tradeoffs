#!/usr/bin/env python3
"""
LLM-as-judge evaluator for electrochemistry QA benchmarks — local vLLM ensemble.

Scores (question, reference, prediction) triples from generated_responses.csv files
using a 3-model ensemble (DeepSeek-R1-Distill-Llama-8B, Mistral-7B-Instruct-v0.3,
gpt-oss-20b), each in triplicate (9 passes/item total), reported as a mean-of-means
ensemble score. No API key, no cost — see manuscript/draft.md §3.5 for the full design.

All three judges are hosted via scripts/qa_llm_judge.slurm on a single HPC GPU
(Ada/L40S, 44GB usable VRAM — comfortably fits any one of the three in full precision,
one at a time). This also runs fine against a local consumer GPU with enough VRAM by
passing --judges/--host/--port directly; the 12GB RTX 3060 in this project doesn't have
enough room for these models in bf16, which is why HPC is the default target.

Usage — against a manifest built by build_judge_manifest.py:
    python llm_judge_eval.py --pairs_csv Output/llm_judge_results/judge_manifest.csv \
        --judges deepseek,mistral,gptoss --items_per_file 200 --replicates 3

Usage — single file, for a quick pilot:
    python llm_judge_eval.py --input path/to/generated_responses.csv \
        --judges deepseek --items_per_file 20 --replicates 3

Outputs alongside each input CSV:
    llm_judge_raw.csv       — one row per (item, judge, replicate)
    llm_judge_results.csv   — one row per item: per-judge means + ensemble mean + std
    llm_judge_summary.json  — aggregate means/stds, metadata
"""
import argparse
import atexit
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent

JUDGE_SYSTEM_DEFAULT = """You are a scientific evaluator assessing AI-generated answers to electrochemistry research questions.

You will receive: a question, a reference answer from the scientific literature, and an AI-generated prediction.
Score the prediction on four dimensions using integer values 1–5:

RELEVANCE (1–5): Does the prediction directly address what was asked?
  1 = off-topic or refuses to answer
  3 = partially answers the question
  5 = fully on-topic and complete

ACCURACY (1–5): Is the scientific content factually correct relative to the reference?
  1 = major factual errors or contradictions
  3 = mostly correct with minor issues or omissions
  5 = accurate and consistent with the reference answer

COMPLETENESS (1–5): Does the prediction cover the key concepts in the reference?
  1 = major omissions — key concepts missing
  3 = covers the main points, misses some details
  5 = comprehensive — captures all key points

OVERALL (1–5): Holistic scientific quality (not a simple average; use your judgment).
  Consider fluency, precision, and whether the answer would be useful to a researcher.

Respond with a JSON object only — no text outside the JSON:
{"relevance": N, "accuracy": N, "completeness": N, "overall": N, "justification": "one concise sentence"}"""

# Second prompt variant (task A2 follow-up, 2026-08-05): the default rubric above
# turned out to systematically reward longer, more elaborate answers over short,
# direct ones that state the same facts — confirmed by spot-checking raw judge
# justifications, which repeatedly penalized concise fine-tuned outputs for
# "incompleteness" even when they correctly stated everything the reference did,
# while rewarding base-model answers that added unreferenced elaboration. This
# variant makes the reference the explicit ceiling for expected content and
# instructs the judge not to treat brevity as a defect or elaboration as a merit.
JUDGE_SYSTEM_CONCISE = """You are a scientific evaluator assessing AI-generated answers to electrochemistry research questions.

You will receive: a question, a reference answer from the scientific literature, and an AI-generated prediction.
Score the prediction on four dimensions using integer values 1–5.

IMPORTANT — evaluate against the REFERENCE ANSWER, not against an idealized maximally-thorough answer:
A short, direct answer that correctly states everything the reference states is a PERFECT answer and should
score 5/5 on every dimension below. Do NOT reward length, elaboration, or extra background context that goes
beyond what the reference itself contains, and do NOT penalize brevity — a concise answer is not an incomplete
one if it captures the reference's actual content. Conversely, a long answer that pads around the correct
content, hedges, adds unverified detail, or drifts off-topic should NOT score higher than a short answer that
states the same facts directly.

RELEVANCE (1–5): Does the prediction directly address what was asked, without padding or drifting off-topic?
  1 = off-topic, refuses to answer, or buries the answer in irrelevant content
  3 = partially answers the question
  5 = directly and fully on-topic (a short, direct answer counts as fully on-topic)

ACCURACY (1–5): Is the scientific content factually correct relative to the reference?
  1 = major factual errors or contradictions
  3 = mostly correct with minor issues or omissions
  5 = accurate and consistent with the reference answer

COMPLETENESS (1–5): Does the prediction cover the key facts that are PRESENT IN THE REFERENCE ANSWER
(not all facts one could imagine being relevant to the general topic)?
  1 = major omissions — key facts stated in the reference are missing
  3 = covers the main point(s) from the reference, misses some reference details
  5 = captures all key facts stated in the reference — a short answer that states exactly what the
      reference states is fully complete and should score 5, even without extra elaboration

OVERALL (1–5): Holistic scientific quality — judged on correctness and directness, not verbosity.
  A concise, correct, on-topic answer should score as high as (or higher than) a longer answer that says the
  same thing with added padding. Do not use length or elaborateness as a tie-breaker; use correctness and
  faithfulness to the reference.

Respond with a JSON object only — no text outside the JSON:
{"relevance": N, "accuracy": N, "completeness": N, "overall": N, "justification": "one concise sentence"}"""

PROMPT_VARIANTS = {
    "default": JUDGE_SYSTEM_DEFAULT,
    "concise": JUDGE_SYSTEM_CONCISE,
}

SCORE_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "relevance": {"type": "integer", "minimum": 1, "maximum": 5},
        "accuracy": {"type": "integer", "minimum": 1, "maximum": 5},
        "completeness": {"type": "integer", "minimum": 1, "maximum": 5},
        "overall": {"type": "integer", "minimum": 1, "maximum": 5},
        "justification": {"type": "string"},
    },
    "required": ["relevance", "accuracy", "completeness", "overall", "justification"],
    "additionalProperties": False,
}

SCORE_DIMS = ["relevance", "accuracy", "completeness", "overall"]

# Per-judge vLLM hosting config. All three are hosted in full precision (bf16, or
# gpt-oss's native mxfp4) — this runs on an HPC L40S (44GB usable VRAM), which fits
# any one of these three at once with plenty of headroom, so there's no need for the
# 4-bit workarounds a 12GB consumer GPU would require. DeepSeek is a reasoning-distilled
# model (emits a <think>...</think> trace before its answer) — it's hosted with vLLM's
# reasoning parser so the trace is returned separately from `content`, and judged via
# the regex-fallback JSON parser rather than guided decoding (combining CoT-style free
# generation with a hard JSON grammar from the first token would suppress the
# reasoning). Mistral and gpt-oss don't reason, so guided_json is used directly for
# reliable structured output.
JUDGE_CONFIGS = {
    "deepseek": {
        "model": "unsloth/deepseek-r1-distill-llama-8b",
        "served_name": "deepseek-judge",
        "extra_server_args": ["--reasoning-parser", "deepseek_r1"],
        # R1-distill models can produce long <think> traces even for a bounded
        # scoring task; 1024 truncated mid-reasoning often enough to matter (seen
        # empirically), so this budget is generous relative to the other two judges.
        "max_tokens": 3072,
        "use_guided_json": False,
        "gpu_memory_utilization": "0.90",
        "max_model_len": "8192",
    },
    "mistral": {
        "model": "unsloth/mistral-7b-instruct-v0.3",
        "served_name": "mistral-judge",
        "extra_server_args": [],
        "max_tokens": 300,
        "use_guided_json": True,
        "gpu_memory_utilization": "0.90",
        "max_model_len": "8192",
    },
    "gptoss": {
        "model": "unsloth/gpt-oss-20b",
        "served_name": "gptoss-judge",
        "extra_server_args": [],
        "max_tokens": 400,
        "use_guided_json": True,
        "gpu_memory_utilization": "0.90",
        "max_model_len": "8192",
    },
}

N_REPLICATES_DEFAULT = 3
REPLICATE_TEMPERATURE = 0.4
MAX_RETRIES = 4
BASE_RETRY_DELAY = 5  # seconds; doubles on each retry

# ── vLLM server lifecycle (adapted from qa_generation_three_stage_v3.py's
#    start_vllm_server/stop_vllm_server/wait_for_vllm_server) ──────────────────────
VLLM_SERVER_PROC = None
VLLM_SERVER_LOG_FH = None


def _handle_termination_signal(signum, frame):
    # Bare SIGTERM (sent by `timeout`, SLURM on cancellation/preemption, etc.) kills
    # the process immediately without running `finally` blocks, orphaning the vLLM
    # child (its own process group via setsid) still holding GPU memory. Convert it
    # into a clean exit so cleanup actually runs.
    stop_vllm_server()
    sys.exit(128 + signum)


signal.signal(signal.SIGTERM, _handle_termination_signal)
signal.signal(signal.SIGINT, _handle_termination_signal)


def is_tcp_port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex((host, port)) == 0


def api_base(host: str, port: int) -> str:
    return f"http://{host}:{port}/v1"


def stop_vllm_server():
    global VLLM_SERVER_PROC, VLLM_SERVER_LOG_FH

    if VLLM_SERVER_PROC is not None:
        try:
            if VLLM_SERVER_PROC.poll() is None:
                print("Stopping vLLM server...", flush=True)
                try:
                    os.killpg(os.getpgid(VLLM_SERVER_PROC.pid), signal.SIGTERM)
                except Exception:
                    VLLM_SERVER_PROC.terminate()
                try:
                    VLLM_SERVER_PROC.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    print("Graceful shutdown timed out; killing...", flush=True)
                    try:
                        os.killpg(os.getpgid(VLLM_SERVER_PROC.pid), signal.SIGKILL)
                    except Exception:
                        VLLM_SERVER_PROC.kill()
                    VLLM_SERVER_PROC.wait(timeout=10)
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

    # Give the OS a moment to release the port before the next judge starts.
    time.sleep(3)


atexit.register(stop_vllm_server)


def start_vllm_server(judge_key: str, host: str, port: int, log_dir: Path):
    global VLLM_SERVER_PROC, VLLM_SERVER_LOG_FH

    cfg = JUDGE_CONFIGS[judge_key]

    if is_tcp_port_in_use(host, port):
        raise RuntimeError(f"API port {host}:{port} is already in use. "
                            f"Stop whatever's using it first.")

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"vllm_judge_{judge_key}_{datetime.now():%Y%m%d-%H%M%S}.log"
    print(f"Starting vLLM server for judge '{judge_key}' ({cfg['model']}) on {host}:{port}",
          flush=True)
    print(f"  log: {log_path}", flush=True)

    VLLM_SERVER_LOG_FH = log_path.open("a", encoding="utf-8")

    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", cfg["model"],
        "--served-model-name", cfg["served_name"],
        "--gpu-memory-utilization", cfg["gpu_memory_utilization"],
        "--max-model-len", cfg["max_model_len"],
        "--host", host,
        "--port", str(port),
        "--enforce-eager",
    ] + cfg["extra_server_args"]

    print("Launching:", " ".join(cmd), flush=True)

    VLLM_SERVER_PROC = subprocess.Popen(
        cmd, stdout=VLLM_SERVER_LOG_FH, stderr=subprocess.STDOUT,
        text=True, preexec_fn=os.setsid,
    )


def wait_for_vllm_server(host: str, port: int, max_polls: int = 240):
    url = f"{api_base(host, port)}/models"
    for i in range(max_polls):
        if VLLM_SERVER_PROC is not None and VLLM_SERVER_PROC.poll() is not None:
            raise RuntimeError(f"vLLM server process exited early (code {VLLM_SERVER_PROC.returncode}); "
                                f"check its log.")
        try:
            r = requests.get(url, timeout=5)
            if r.status_code == 200:
                print(f"vLLM server ready after {i * 5}s", flush=True)
                return
        except requests.exceptions.RequestException:
            pass
        time.sleep(5)
    raise RuntimeError(f"vLLM server did not become ready within {max_polls * 5}s")


# ── Scoring ─────────────────────────────────────────────────────────────────────

def _parse_json_from_text(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    brace = re.search(r"\{.*\}", text, re.DOTALL)
    if brace:
        text = brace.group(0)
    return json.loads(text)


def score_one(host: str, port: int, served_name: str, max_tokens: int,
              use_guided_json: bool, question: str, reference: str, prediction: str,
              prompt_variant: str = "default") -> dict:
    prompt = (
        f"Question: {question}\n\n"
        f"Reference Answer: {reference}\n\n"
        f"AI Prediction: {prediction}"
    )
    payload = {
        "model": served_name,
        "messages": [
            {"role": "system", "content": PROMPT_VARIANTS[prompt_variant]},
            {"role": "user", "content": prompt},
        ],
        "temperature": REPLICATE_TEMPERATURE,
        "max_tokens": max_tokens,
    }
    if use_guided_json:
        payload["response_format"] = {
            "type": "json_schema",
            # vLLM's ChatCompletionRequest parses this inner key via a "schema" wire
            # alias (matching the OpenAI structured-outputs API), not the Python
            # attribute name "json_schema" — using the wrong key here silently
            # resolves to None instead of raising, producing a 400 on every request.
            "json_schema": {"name": "judge_score", "schema": SCORE_JSON_SCHEMA, "strict": True},
        }

    url = f"{api_base(host, port)}/chat/completions"
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(url, json=payload, timeout=120)
            if not resp.ok:
                raise requests.exceptions.HTTPError(f"{resp.status_code}: {resp.text[:500]}")
            content = resp.json()["choices"][0]["message"]["content"]
            if not content:
                # Reasoning models (deepseek) can spend the whole max_tokens budget
                # on the <think> block and never emit a final answer, leaving
                # content empty/None rather than raising — treat as a retryable
                # failure instead of crashing on the missing string.
                raise ValueError("empty content (likely truncated mid-reasoning)")
            parsed = _parse_json_from_text(content)
            for dim in SCORE_DIMS:
                parsed[dim] = int(parsed[dim])
            return parsed
        except (requests.exceptions.RequestException, KeyError, IndexError,
                json.JSONDecodeError, ValueError, TypeError) as e:
            last_err = e
            wait = BASE_RETRY_DELAY * (attempt + 1)
            time.sleep(wait)
    return {
        "relevance": None, "accuracy": None, "completeness": None, "overall": None,
        "justification": f"FAILED after {MAX_RETRIES} retries: {last_err}",
    }


def _variant_suffix(prompt_variant: str) -> str:
    # "default" keeps the original, unsuffixed filenames (backward-compatible with
    # results already produced before prompt variants existed); any other variant
    # gets its own namespaced set of output files so passes don't clobber each other.
    return "" if prompt_variant == "default" else f"_{prompt_variant}"


def judge_file(host: str, port: int, judge_key: str, input_path: Path,
               items_per_file: int | None, n_replicates: int, concurrency: int,
               seed: int, force: bool, prompt_variant: str = "default") -> pd.DataFrame:
    """Score one generated_responses.csv with one judge model, all replicates.
    Returns a long-format dataframe (one row per item x replicate) for this judge."""
    cfg = JUDGE_CONFIGS[judge_key]
    suffix = _variant_suffix(prompt_variant)
    raw_path = input_path.parent / f"llm_judge_raw{suffix}.csv"

    df = pd.read_csv(input_path)
    if items_per_file is not None and items_per_file < len(df):
        df = df.sample(n=items_per_file, random_state=seed).reset_index(drop=True)
    expected_rows = len(df) * n_replicates

    if raw_path.exists() and not force:
        existing = pd.read_csv(raw_path)
        existing_judge_rows = existing[existing.get("judge_model", "") == judge_key]
        # Only skip if this judge's prior pass actually finished (row count matches
        # the current items_per_file x replicates request) — a run interrupted
        # mid-file (e.g. a SLURM time-limit kill) leaves a partial judge_model
        # entry that must NOT be mistaken for "already scored".
        if len(existing_judge_rows) >= expected_rows:
            print(f"  [SKIP] {judge_key} already scored ({len(existing_judge_rows)} rows) in {raw_path}")
            return existing_judge_rows

    n = len(df)
    print(f"  Judging {n} items x {n_replicates} replicates with '{judge_key}' "
          f"({cfg['model']}) ...", flush=True)

    tasks = []
    for _, row in df.iterrows():
        q = str(row.get("question", ""))
        ref = str(row.get("reference", ""))
        pred = str(row.get("prediction", ""))
        item_id = row.get("id")
        for rep in range(n_replicates):
            tasks.append((item_id, q, ref, pred, rep))

    results = []
    done = 0

    def _run(task):
        item_id, q, ref, pred, rep = task
        try:
            scores = score_one(host, port, cfg["served_name"], cfg["max_tokens"],
                                cfg["use_guided_json"], q, ref, pred, prompt_variant)
        except Exception as e:
            # score_one already retries and returns a graceful FAILED dict for the
            # error types it expects; this is a last-resort net so one unexpected
            # exception can't take down an otherwise-successful multi-hour job.
            scores = {"relevance": None, "accuracy": None, "completeness": None,
                      "overall": None, "justification": f"UNEXPECTED ERROR: {e}"}
        return {
            "id": item_id, "judge_model": judge_key, "replicate_idx": rep,
            "parse_failed": scores["overall"] is None,
            **scores,
        }

    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = [ex.submit(_run, t) for t in tasks]
        for fut in as_completed(futures):
            results.append(fut.result())
            done += 1
            if done % 50 == 0 or done == len(tasks):
                print(f"    {done}/{len(tasks)}", flush=True)

    return pd.DataFrame(results)


def aggregate_results(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """From long-format raw scores (item x judge x replicate), compute per-item
    per-judge means, then the mean-of-means ensemble score + within/between-judge std."""
    valid = raw_df.dropna(subset=["overall"])

    per_judge_mean = (
        valid.groupby(["id", "judge_model"])[SCORE_DIMS].mean().reset_index()
    )
    within_judge_std = (
        valid.groupby(["id", "judge_model"])[SCORE_DIMS].std().mean(skipna=True)
    )

    ensemble_rows = []
    for item_id, g in per_judge_mean.groupby("id"):
        row = {"id": item_id, "n_judges": len(g)}
        for dim in SCORE_DIMS:
            row[f"{dim}_ensemble"] = g[dim].mean()
        row["between_judge_std_overall"] = g["overall"].std(ddof=0) if len(g) > 1 else 0.0
        for _, jr in g.iterrows():
            row[f"{jr['judge_model']}_overall"] = jr["overall"]
        ensemble_rows.append(row)
    results_df = pd.DataFrame(ensemble_rows)

    summary = {
        "n_items": int(raw_df["id"].nunique()),
        "n_judges": int(raw_df["judge_model"].nunique()),
        "n_replicates": int(raw_df.groupby(["id", "judge_model"]).size().max()) if len(raw_df) else 0,
        "n_failed": int(raw_df["parse_failed"].sum()),
        "n_total_calls": int(len(raw_df)),
        "ensemble_scores": {
            dim: round(float(results_df[f"{dim}_ensemble"].mean()), 3)
            for dim in SCORE_DIMS
        } if len(results_df) else {},
        "within_judge_std_mean": round(float(within_judge_std.get("overall", float("nan"))), 3)
        if len(within_judge_std) else None,
        "between_judge_std_mean": round(float(results_df["between_judge_std_overall"].mean()), 3)
        if len(results_df) else None,
    }
    return results_df, summary


def process_pair(host: str, port: int, judge_key: str, input_path: Path,
                  items_per_file, n_replicates, concurrency, seed, force,
                  prompt_variant: str = "default") -> pd.DataFrame:
    return judge_file(host, port, judge_key, input_path, items_per_file,
                       n_replicates, concurrency, seed, force, prompt_variant)


def finalize_file(input_path: Path, prompt_variant: str = "default"):
    """Merge all judges' raw scores for this file (already written per-judge to the
    same llm_judge_raw.csv) and (re)write llm_judge_results.csv + summary.json."""
    suffix = _variant_suffix(prompt_variant)
    raw_path = input_path.parent / f"llm_judge_raw{suffix}.csv"
    if not raw_path.exists():
        return
    raw_df = pd.read_csv(raw_path)
    results_df, summary = aggregate_results(raw_df)
    results_df.to_csv(input_path.parent / f"llm_judge_results{suffix}.csv", index=False)
    summary["input"] = str(input_path)
    summary["prompt_variant"] = prompt_variant
    summary["timestamp"] = datetime.now().isoformat()
    with open(input_path.parent / f"llm_judge_summary{suffix}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  -> {summary['ensemble_scores']}  (n_items={summary['n_items']}, "
          f"n_failed={summary['n_failed']}/{summary['n_total_calls']})")


def append_raw(input_path: Path, judge_df: pd.DataFrame, prompt_variant: str = "default"):
    suffix = _variant_suffix(prompt_variant)
    raw_path = input_path.parent / f"llm_judge_raw{suffix}.csv"
    if raw_path.exists():
        existing = pd.read_csv(raw_path)
        existing = existing[existing["judge_model"] != judge_df["judge_model"].iloc[0]] \
            if len(judge_df) else existing
        combined = pd.concat([existing, judge_df], ignore_index=True)
    else:
        combined = judge_df
    combined.to_csv(raw_path, index=False)


def main():
    ap = argparse.ArgumentParser(description="Local vLLM ensemble LLM-as-judge evaluator")
    ap.add_argument("--input", type=str, help="Path to a single generated_responses.csv")
    ap.add_argument("--pairs_csv", type=str,
                     help="Manifest CSV from build_judge_manifest.py (column: resolved_path)")
    ap.add_argument("--judges", type=str, default="deepseek,mistral",
                     help="Comma-separated judge keys to run this invocation: "
                          f"{list(JUDGE_CONFIGS.keys())}")
    ap.add_argument("--items_per_file", type=int, default=None,
                     help="Sample this many items per file (None = all)")
    ap.add_argument("--replicates", type=int, default=N_REPLICATES_DEFAULT)
    ap.add_argument("--concurrency", type=int, default=16,
                     help="Concurrent in-flight requests per judge server")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--log_dir", type=str, default=str(REPO_ROOT / "logs"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--prompt_variant", type=str, default="default",
                     choices=list(PROMPT_VARIANTS.keys()),
                     help="Judge system-prompt variant; non-default variants write to "
                          "namespaced output files (llm_judge_raw_<variant>.csv etc.) "
                          "instead of overwriting the default pass's results.")
    args = ap.parse_args()

    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    for j in judges:
        if j not in JUDGE_CONFIGS:
            print(f"ERROR: unknown judge '{j}'. Valid: {list(JUDGE_CONFIGS.keys())}", file=sys.stderr)
            sys.exit(1)

    if args.input:
        input_paths = [Path(args.input)]
    elif args.pairs_csv:
        manifest = pd.read_csv(args.pairs_csv)
        if "exists" in manifest.columns:
            manifest = manifest[manifest["exists"]]
        input_paths = [Path(p) for p in manifest["resolved_path"].tolist()]
    else:
        ap.print_help()
        sys.exit(1)

    print(f"Judges: {judges}  |  Files: {len(input_paths)}  |  "
          f"items_per_file={args.items_per_file}  |  replicates={args.replicates}")

    # finalize_file() is called after every single file (not just once at the end)
    # so that llm_judge_results.csv/summary.json always reflect whatever's on disk
    # so far — if the job gets killed mid-run (e.g. a SLURM time-limit SIGTERM),
    # completed judges/files still leave usable aggregated output instead of only
    # raw, unaggregated data.
    try:
        for judge_key in judges:
            start_vllm_server(judge_key, args.host, args.port, Path(args.log_dir))
            wait_for_vllm_server(args.host, args.port)
            try:
                for i, input_path in enumerate(input_paths):
                    print(f"\n[{judge_key}] ({i + 1}/{len(input_paths)}) {input_path}")
                    if not input_path.exists():
                        print(f"  [SKIP] file not found: {input_path}")
                        continue
                    judge_df = process_pair(args.host, args.port, judge_key, input_path,
                                             args.items_per_file, args.replicates,
                                             args.concurrency, args.seed, args.force,
                                             args.prompt_variant)
                    append_raw(input_path, judge_df, args.prompt_variant)
                    finalize_file(input_path, args.prompt_variant)
            finally:
                stop_vllm_server()
    finally:
        stop_vllm_server()


if __name__ == "__main__":
    main()
