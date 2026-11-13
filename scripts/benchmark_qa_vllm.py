#!/usr/bin/env python3
"""Task E1: benchmark a model that can't run through benchmark_qa_local.py's
normal Unsloth/transformers loading path, via a local vLLM OpenAI-compatible
server instead. Written for unsloth/gpt-oss-20b specifically -- its MoE
grouped-GEMM Triton kernel crashes on load through Unsloth's FastLanguageModel
in this environment ("Mismatched type for bias between then block (bf16) and
else block (fp32)"), a forward-pass-level failure confirmed via an 8-item
pilot (job 8280962, 2026-08-25) -- but this project already runs gpt-oss-20b
successfully via vLLM elsewhere (task A2's qa_llm_judge.slurm), so this script
reuses that serving pattern instead of debugging the Unsloth/Triton path.

Same ROUGE-1/2/L, BLEU, BERTScore, METEOR computation as benchmark_qa_local.py
(duplicated inline rather than imported, since importing that module pulls in
the full Unsloth import chain for no reason here) so results are directly
comparable in results_comparison.csv. Generation goes through vLLM's real
chat-completions API (system/user messages) rather than
benchmark_qa_local.py's hand-written <|system|>/<|user|>/<|assistant|> literal
template -- gpt-oss is chat-template-trained on its own "harmony" turn format
and vLLM's OpenAI-compatible endpoint already applies that template and
returns clean final-channel text in `message.content` (confirmed working for
the same model/server pattern in llm_judge_eval.py's JUDGE_CONFIGS["gptoss"]),
so this is the correct way to prompt it, not a compromise.

Perplexity/bits-per-char are intentionally NOT computed here: the pilot's
crash happened during that exact computation (a direct model-object forward
pass, unavailable through an HTTP-only serving API without reimplementing
logprob-based scoring), and this project's own benchmark_summary.csv already
labels perplexity "NOT cross-tokenizer comparable" -- so skipping it for one
baseline does not weaken the ROUGE/BLEU/BERTScore/METEOR comparison, which is
what's actually cross-model comparable.
"""
import argparse
import atexit
import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests
from evaluate import load as load_metric

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_prep_qa import classify_question_type  # noqa: E402

os.environ.setdefault("HF_EVALUATE_OFFLINE", "1")

SYSTEM_PROMPT = (
    "You are an electrochemistry research assistant. "
    "Answer accurately and concisely using scientific language."
)

VLLM_SERVER_PROC = None
VLLM_SERVER_LOG_FH = None


def _handle_termination_signal(signum, frame):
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
    time.sleep(3)


atexit.register(stop_vllm_server)


def start_vllm_server(model: str, served_name: str, host: str, port: int,
                       log_dir: Path, gpu_memory_utilization: str, max_model_len: str):
    global VLLM_SERVER_PROC, VLLM_SERVER_LOG_FH
    if is_tcp_port_in_use(host, port):
        raise RuntimeError(f"API port {host}:{port} is already in use.")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"vllm_e1_{served_name}_{datetime.now():%Y%m%d-%H%M%S}.log"
    print(f"Starting vLLM server for '{model}' on {host}:{port}", flush=True)
    print(f"  log: {log_path}", flush=True)
    VLLM_SERVER_LOG_FH = log_path.open("a", encoding="utf-8")
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--served-model-name", served_name,
        "--gpu-memory-utilization", gpu_memory_utilization,
        "--max-model-len", max_model_len,
        "--host", host,
        "--port", str(port),
        "--enforce-eager",
    ]
    print("Launching:", " ".join(cmd), flush=True)
    VLLM_SERVER_PROC = subprocess.Popen(
        cmd, stdout=VLLM_SERVER_LOG_FH, stderr=subprocess.STDOUT,
        text=True, preexec_fn=os.setsid,
    )


def wait_for_vllm_server(host: str, port: int, max_polls: int = 240):
    url = f"{api_base(host, port)}/models"
    for i in range(max_polls):
        if VLLM_SERVER_PROC is not None and VLLM_SERVER_PROC.poll() is not None:
            raise RuntimeError(f"vLLM server process exited early (code {VLLM_SERVER_PROC.returncode}); check its log.")
        try:
            r = requests.get(url, timeout=5)
            if r.status_code == 200:
                print(f"vLLM server ready after {i * 5}s", flush=True)
                return
        except requests.exceptions.RequestException:
            pass
        time.sleep(5)
    raise RuntimeError(f"vLLM server did not become ready within {max_polls * 5}s")


def generate_one(host, port, served_name, max_tokens, meta, question, max_retries=4):
    payload = {
        "model": served_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{meta}{question}"},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    url = f"{api_base(host, port)}/chat/completions"
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = requests.post(url, json=payload, timeout=180)
            if not resp.ok:
                raise requests.exceptions.HTTPError(f"{resp.status_code}: {resp.text[:500]}")
            content = resp.json()["choices"][0]["message"]["content"]
            if content is None:
                raise ValueError("empty content")
            return content.strip()
        except (requests.exceptions.RequestException, KeyError, IndexError, ValueError, TypeError) as e:
            last_err = e
            time.sleep(5 * (attempt + 1))
    print(f"[WARN] generation failed after {max_retries} retries: {last_err}", flush=True)
    return ""


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--served_name", required=True)
    ap.add_argument("--benchmark_file", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_items", type=int, default=None)
    ap.add_argument("--include_metadata", action="store_true", default=False)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8012)
    ap.add_argument("--gpu_memory_utilization", default="0.90")
    ap.add_argument("--max_model_len", default="8192")
    ap.add_argument("--log_dir", default="logs")
    ap.add_argument("--concurrency", type=int, default=16,
                     help="Parallel in-flight chat-completion requests (vLLM continuous-batches "
                          "these on one GPU). Sequential (concurrency=1) generation at "
                          "max_new_tokens=1024 measured ~7-8s/item -- for an 8,956-item file "
                          "that's ~18h, over this project's usual 6h SLURM time limit with no "
                          "incremental checkpointing (the exact already-documented pitfall this "
                          "project's benchmark_qa_hpc.py batch_size fix was for). Concurrency "
                          "avoids re-hitting it instead of just raising the time limit.")
    args = ap.parse_args()

    benchmark_path = Path(args.benchmark_file)
    rows = load_jsonl(benchmark_path)
    if args.max_items is not None and args.max_items > 0:
        rows = rows[:args.max_items]
    if not rows:
        raise ValueError("No rows loaded from benchmark file")

    questions = [r["question"] for r in rows]
    references = [r["answer"] for r in rows]

    model_slug = args.served_name
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = Path(args.output_dir) / f"qa_benchmark__{model_slug}__{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)

    run_params = {
        "task": "e1_baseline_vllm",
        "benchmark_file": str(benchmark_path),
        "output_dir": str(out_dir),
        "model_name": args.model,
        "model_label": model_slug,
        "max_items": args.max_items,
        "include_metadata": args.include_metadata,
        "max_new_tokens": args.max_new_tokens,
        "benchmark_examples": len(rows),
        "generation_method": "vllm_chat_completions (not benchmark_qa_local.py's literal-marker pipeline -- see script docstring)",
        "max_new_tokens_note": "Higher than the 128 used for the other 3 baselines by design, not a mismatch left unnoticed: gpt-oss is trained to emit hidden 'analysis'-channel reasoning before its final answer, and an 8-item pilot at max_new_tokens=128 (job 8301427, first attempt) returned empty content for items where reasoning alone exceeded the budget. Raised so reasoning has room to complete and a final answer is still reached -- this is a genuine, disclosed asymmetry (gpt-oss gets to think before answering, the other baselines don't), not an attempt to force apples-to-apples equivalence.",
        "perplexity_computed": False,
        "perplexity_skip_reason": "gpt-oss-20b's MoE Triton kernel crashes on the direct forward pass benchmark_qa_local.py's compute_perplexity() needs (job 8280962 pilot); perplexity is already documented as NOT cross-tokenizer comparable, so this does not weaken the cross-model comparison.",
    }
    with open(out_dir / "run_params.json", "w", encoding="utf-8") as f:
        json.dump(run_params, f, indent=2)

    start_vllm_server(args.model, args.served_name, args.host, args.port,
                       Path(args.log_dir), args.gpu_memory_utilization, args.max_model_len)
    try:
        wait_for_vllm_server(args.host, args.port)

        print(f"Generating answers (concurrency={args.concurrency})...", flush=True)

        def _meta_for(r):
            if not args.include_metadata:
                return ""
            parts = []
            if r.get("title"):
                parts.append(f"Title: {r['title']}")
            if r.get("year"):
                parts.append(f"Year: {r['year']}")
            if r.get("doi"):
                parts.append(f"DOI: {r['doi']}")
            return ("\n".join(parts) + "\n\n") if parts else ""

        predictions = [None] * len(rows)
        checkpoint_path = out_dir / "_predictions_checkpoint.jsonl"
        done = 0
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex, \
                checkpoint_path.open("w", encoding="utf-8") as ckpt_f:
            futures = {
                ex.submit(generate_one, args.host, args.port, args.served_name,
                          args.max_new_tokens, _meta_for(r), r["question"]): i
                for i, r in enumerate(rows)
            }
            for fut in as_completed(futures):
                i = futures[fut]
                predictions[i] = fut.result()
                ckpt_f.write(json.dumps({"i": i, "prediction": predictions[i]}) + "\n")
                ckpt_f.flush()
                done += 1
                if done % 200 == 0 or done == len(rows):
                    print(f"  {done}/{len(rows)}", flush=True)
    finally:
        stop_vllm_server()

    checkpoint_path.unlink(missing_ok=True)

    print("Computing metrics...", flush=True)
    rouge = load_metric("rouge")
    bleu = load_metric("sacrebleu")
    bertscore = load_metric("bertscore")
    meteor = load_metric("meteor")

    rouge_res = rouge.compute(predictions=predictions, references=references, use_stemmer=True)
    bleu_res = bleu.compute(predictions=predictions, references=[[r] for r in references])
    bert_res = bertscore.compute(predictions=predictions, references=references, lang="en")
    meteor_vals = [
        meteor.compute(predictions=[p], references=[r])["meteor"]
        for p, r in zip(predictions, references)
    ]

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
    }).to_csv(out_dir / "generated_responses.csv", index=False)

    rouge1_score = float(rouge_res["rouge1"])
    rouge2_score = float(rouge_res["rouge2"])
    rougeL_score = float(rouge_res["rougeL"])

    summary = pd.DataFrame([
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

    benchmark_meta = {
        **run_params,
        "metrics": {row["Metric"]: float(row["Score"]) for _, row in summary.iterrows()},
    }
    with open(out_dir / "benchmark_meta.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_meta, f, indent=2)

    print(f"Done. Results in: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
