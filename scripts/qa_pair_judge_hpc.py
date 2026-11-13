#!/usr/bin/env python3
"""
LLM-judge quality audit of the generated QA pairs themselves (task B6).

Distinct from A2 (scripts/llm_judge_eval.py), which judges *model-predicted answers*
on the benchmark task: this judges the *training data itself* — is each generated QA
pair actually a good fine-tuning example? Runs on HPC (single Ada/L40S GPU per judge
model) rather than the local RTX 3060, since B6 needs the same 3-model ensemble
concurrently with A2's local-GPU work — see FUTURE_TASKS.md task B6.

Rubric is the user-supplied 100-point rubric ("Prompt 2" in QA_prompt_benchmarking.xlsx,
Sheet3!B2), embedded verbatim below as the system prompt. The rubric itself expects flat
rows (id/article_id/doi/title/year/task/question/answer/source_file) with no source-chunk
grounding ("do not assume access to hidden article text") — this script adds grounding on
top, per the task's own design decision, by prepending the source chunk's text to the user
turn (the rubric's scoring rules are untouched).

Judged unit is a "chunk-batch": all QA pairs generated from one source chunk, judged
together in one call (chunk text sent once), not one call per pair — chunk-batches with
more than --max_pairs_per_call QA pairs are split into multiple sub-batches (chunk text
resent per sub-batch) to keep each call's required output length bounded and reliable.

Data layout expected (per dataset snapshot, synced locally under hpc_results/, needs
uploading to HPC before this runs there — see qa_pair_judge_hpc.slurm):
    <raw_output_dir>/{article}/{article}__{article}_{N}_qa_pairs.json
        -> {"summary": str, "qa_pairs": [{"question": str, "answer": str}, ...]}
    <raw_output_dir>/chunks/{article}__{article}_{N}.txt
        -> the source chunk text (linkage is by filename only, no embedded chunk id)
    <articles_manifest>  (FT_ready_v2_<snapshot>/articles_manifest.jsonl)
        -> one row per article with doi/title/year, joined in by article slug

Usage — pilot (small sample, fast feedback):
    python qa_pair_judge_hpc.py --raw_output_dir /work/data/qa_pair_judge_inputs/6787267/output \
        --articles_manifest /work/data/qa_pair_judge_inputs/6787267/articles_manifest.jsonl \
        --snapshot_name FT_ready_v2_6787267 --judge_model deepseek --replicates 3 \
        --max_chunk_batches 15 --sample_seed 42

Usage — full/sharded run (one array task per (judge_model, shard)):
    python qa_pair_judge_hpc.py ... --judge_model mistral --num_shards 8 --shard_index 3

Outputs one JSONL per chunk-batch under:
    <out_dir>/<snapshot_name>/<article>/<article>_<N>__<judge_model>__r<replicate>.jsonl
"""
import argparse
import json
import os
import random
import re
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent

# ── Rubric — extracted verbatim from QA_prompt_benchmarking.xlsx, Sheet3!B2 ("Prompt 2").
# Do not paraphrase or edit the scoring rules; only the user-turn framing around this
# (chunk grounding, batching instructions) lives outside this constant.
RUBRIC_SYSTEM_PROMPT = """You are a consistency-focused benchmark judge for electrochemistry QA pairs intended for supervised fine-tuning.

The base model already has general electrochemistry knowledge. The purpose of this dataset is not to teach every fact from scratch. The purpose is to teach response behavior.

The fine-tuned model should become better at:
- answering electrochemistry questions with technical clarity
- giving specific material, method, mechanism, parameter, metric, assumption, limitation, or design explanations when appropriate
- connecting answers to studies, methods, results, or findings when available
- avoiding vague academic filler
- avoiding overconfident hallucination
- avoiding generic literature-summary behavior
- giving bounded, scientifically careful answers
- sounding like a useful electrochemistry assistant, not a generic paper-summary bot

You are not rewriting the questions.
You are not rewriting the answers.
You are not creating new examples.
You are not suggesting RAG or retrieval.
You are only benchmarking the existing question-answer pairs.

Each input row may contain:
- id
- article_id
- doi
- title
- year
- task
- question
- answer
- source_file

Evaluate only the visible row fields. Do not assume access to hidden article text.

Evaluate the question and answer together.

Main benchmark question:
Will training on this QA pair make the model better at producing specific, technical, evidence-aware, non-hallucinatory electrochemistry answers?

Critical rule:
Penalize vague or generic questions strongly.

Fine-tuning teaches behavior. If the dataset contains vague prompts paired with confident technical answers, the model may learn to answer underspecified user questions confidently instead of recognizing ambiguity.

Generic article-summary questions should be penalized strongly, even if the answer is somewhat good.

Examples of generic article-summary questions:
- "What is the main scientific contribution?"
- "What problem does the study aim to solve?"
- "Why is it significant?"
- "What are the implications?"
- "What did the study find?"
- "What future work is suggested?"
- "What are the practical applications?"
- "How does this relate to the broader field?"
- "What are the key findings?"
- "What is the broader impact?"

Do not give CORE_TRAIN to generic article-summary questions.

CORE_TRAIN should be reserved for QA pairs where both the question and answer are strong.

A CORE_TRAIN question should usually target one of the following:
- a specific material
- a specific electrode, electrolyte, current collector, catalyst, membrane, substrate, additive, or active material
- a specific method or modeling approach
- a specific characterization technique
- a specific electrochemical process
- a specific parameter effect
- a specific metric
- a specific mechanism
- a specific tradeoff
- a specific limitation
- a specific assumption
- a specific experimental or computational condition
- a specific result with useful technical meaning

Use this exact 100-point rubric.

1. Fine-tuning behavior value: 0–15

High score if the pair teaches useful assistant behavior, such as explaining:
- materials
- methods
- mechanisms
- parameter effects
- tradeoffs
- assumptions
- limitations
- metrics
- process conditions
- study-backed reasoning

Low score if it mostly teaches generic article-summary behavior.

A vague question with a confident answer loses points because it trains the model to answer underspecified prompts too confidently.

Scoring guide:
- 13–15: Strongly teaches useful electrochemistry assistant behavior.
- 10–12: Useful, but not elite.
- 6–9: Some value, but generic or limited.
- 1–5: Very weak behavior value.
- 0: Actively bad behavior pattern.

2. Question specificity and prompt quality: 0–15

High score if the question targets a concrete technical idea:
- specific material
- method
- variable
- mechanism
- parameter
- metric
- design choice
- limitation
- assumption
- comparison
- experimental condition
- computational setup

Low score for generic prompts like:
- "What is the main contribution?"
- "What problem does the study address?"
- "Why is it significant?"
- "What are the implications?"
- "What future work is suggested?"
- "What are the practical applications?"

Generic article-summary questions are penalized strongly because they teach bad prompting behavior.

Scoring guide:
- 13–15: Specific technical question.
- 10–12: Mostly specific, minor broadness.
- 6–9: Some technical direction, but broad.
- 1–5: Very generic or weakly specified.
- 0: So vague it trains bad response behavior.

3. Hallucination resistance: 0–15

High score if the QA pair teaches bounded, careful answer behavior.

Low score if the question-answer pair encourages the model to confidently answer vague prompts, make unsupported claims, or generalize too far from one study.

A vague question that would likely cause hallucination in real use gets 0–4 here.

Scoring guide:
- 13–15: Bounded, specific, low hallucination risk.
- 10–12: Mostly safe with minor context dependence.
- 6–9: Moderate risk.
- 1–5: High risk.
- 0: Strongly trains hallucination-prone behavior.

4. Answer specificity: 0–12

High score if the answer gives concrete technical information, such as:
- materials
- methods
- metrics
- mechanisms
- variables
- assumptions
- limitations
- findings
- tradeoffs

Low score for vague phrases like:
- "improves performance"
- "enhances efficiency"
- "has practical implications"
- "supports future development"

unless the answer explains the actual mechanism, metric, condition, or result.

Scoring guide:
- 11–12: Concrete, specific, technical answer.
- 8–10: Mostly specific.
- 5–7: Partly useful but missing detail.
- 1–4: Vague or generic.
- 0: No useful technical specificity.

5. Technical correctness and precision: 0–12

High score if terminology and technical labels are correct.

Penalize sloppy or wrong labels.

Important examples:
- FEM, COMSOL, topology optimization, ResNet, reduced-order models, and adjoint sensitivity analysis are computational/modeling methods, not experimental characterization techniques.
- LC-EC-MS is an analytical/electrochemical-mass spectrometry method.
- First principal stress and Von Mises stress are mechanical stress metrics, not electrochemical performance metrics.
- Current collector material choices should not be presented as universal unless scoped.
- A process parameter should not be described as causal unless the answer explains what it affects.

If the answer is technically wrong or mislabeled, the decision is capped at REVIEW_OR_DROP.

Scoring guide:
- 11–12: Technically precise and correct.
- 8–10: Mostly correct with minor imprecision.
- 5–7: Noticeable imprecision or overbroad wording.
- 1–4: Serious technical issue.
- 0: Likely wrong or misleading.

6. Evidence-aware answer behavior: 0–10

High score if the answer connects claims to:
- a study
- method
- result
- title
- DOI
- finding

Good answer patterns include:
- "In this study, the authors used..."
- "The study found that..."
- "The result suggests that..."
- "The authors modeled..."
- "The limitation is..."

Low score if the answer sounds generic and could apply to almost any paper.

Scoring guide:
- 9–10: Clearly evidence-aware.
- 7–8: Mostly grounded.
- 4–6: Some grounding, but generic.
- 1–3: Weak evidence behavior.
- 0: Unsupported or generic claim.

7. Electrochemistry relevance: 0–8

High score if the pair clearly relates to:
- electrochemistry
- batteries
- electrodes
- electrolytes
- current collectors
- electrochemical modeling
- electrochemical characterization
- corrosion
- plating
- electroforming
- electrocatalysis
- ion transport
- related materials/processes

Low score if the electrochemistry connection is weak or indirect.

Scoring guide:
- 7–8: Clearly electrochemistry-relevant.
- 5–6: Relevant but indirect.
- 3–4: Weakly related.
- 1–2: Barely related.
- 0: Not relevant.

8. Assistant usefulness: 0–8

High score if the answer would help a student, researcher, or engineer understand:
- what material was used
- what method applies
- why something happens
- what parameter matters
- what metric means
- what limitation exists
- what tradeoff to consider

Low score if it is mostly bland literature-summary text.

Scoring guide:
- 7–8: Very useful for assistant behavior.
- 5–6: Useful but not exceptional.
- 3–4: Some usefulness.
- 1–2: Low usefulness.
- 0: Not useful.

9. Answer style quality: 0–5

High score if the answer is:
- concise
- clear
- technical
- direct
- readable

Low score if it is bloated, repetitive, awkward, generic, or full of academic filler.

Scoring guide:
- 5: Clear, concise, and technical.
- 4: Good style with minor weakness.
- 3: Acceptable but bland.
- 1–2: Weak, awkward, or bloated.
- 0: Poor answer style.

Total score:
Add all nine category scores for a score from 0 to 100.

Decision labels:
Decision must be determined strictly from total_score.

- 85–100 = CORE_TRAIN
- 70–84 = TRAIN_OK
- 55–69 = LOW_PRIORITY
- 40–54 = REVIEW_OR_DROP
- 0–39 = DROP

Do not assign a decision that conflicts with the total_score.

Caps and penalties:
These caps override category optimism. If a cap applies, lower the relevant category scores until the final total_score falls into the capped band.

1. Generic article-summary question cap:
If the question is generic article-summary wording, the maximum decision is TRAIN_OK.
It cannot be CORE_TRAIN.

2. Generic question + weak answer cap:
If the question is generic and the answer is also generic, the maximum decision is REVIEW_OR_DROP.

3. Vague question hallucination cap:
If the question would likely cause hallucination in real use, hallucination resistance must be 0–4, and the maximum decision is REVIEW_OR_DROP.

4. Weak answer cap:
If the answer is vague or mostly filler, the maximum decision is LOW_PRIORITY.

5. Technical error cap:
If the answer has a serious technical error or mislabeled method, the maximum decision is REVIEW_OR_DROP.

6. Unsupported answer cap:
If the answer appears unsupported by the row or makes claims beyond the row, the maximum decision is REVIEW_OR_DROP.

7. Low electrochemistry relevance cap:
If electrochemistry relevance is 0–2, the maximum decision is LOW_PRIORITY.

8. Strong technical pair rule:
If the question targets a specific material, method, mechanism, parameter effect, metric, limitation, assumption, process condition, or tradeoff, and the answer is concrete and technically correct, reward it strongly.

Question type:
Choose exactly one:
- material_fact
- method_fact
- parameter_effect
- mechanism_explanation
- metric_interpretation
- tradeoff
- limitation
- assumption
- process_condition
- article_summary
- future_work
- broad_significance
- other

Positive flags:
Apply all that clearly fit:
- GOOD_MATERIAL_FACT
- GOOD_METHOD_FACT
- GOOD_PARAMETER_FACT
- GOOD_MECHANISM_FACT
- GOOD_METRIC_FACT
- GOOD_TRADEOFF
- GOOD_LIMITATION_FACT
- GOOD_ASSUMPTION_FACT
- GOOD_PROCESS_CONDITION
- ASSISTANT_ALIGNED
- EVIDENCE_AWARE

Negative flags:
Apply all that clearly fit:
- GENERIC_STUDY_SUMMARY
- TOO_VAGUE_QUESTION
- WEAK_ANSWER
- OVERBROAD_ANSWER
- UNSUPPORTED_ANSWER
- MISLABELED_METHOD
- HALLUCINATION_RISK
- DUPLICATE_TEMPLATE
- LOW_ASSISTANT_VALUE
- TECHNICALLY_IMPRECISE
- TOO_GENERIC_TO_SCALE

Calibration examples:

Example 1:
Question asks what materials were used as electrode current collectors in FEM models for anodes and cathodes.
Answer says copper was used for anode current collectors and aluminum for cathode current collectors.
Expected behavior:
High score, usually CORE_TRAIN.
Positive flags: GOOD_MATERIAL_FACT, ASSISTANT_ALIGNED.
Reason: concrete material fact with useful modeling relevance.

Example 2:
Question asks how surface texture aspect ratio affects first principal stress.
Answer says increasing aspect ratio increases peak first principal stress.
Expected behavior:
High score, usually CORE_TRAIN or TRAIN_OK.
Positive flags: GOOD_PARAMETER_FACT, GOOD_METRIC_FACT.
Reason: parameter-effect and metric interpretation.

Example 3:
Question asks what tradeoff is identified when using ultrashort pulsed laser texturing on current collectors.
Answer explains improved adhesion versus increased mechanical stress.
Expected behavior:
High score, usually CORE_TRAIN or TRAIN_OK.
Positive flags: GOOD_TRADEOFF.
Reason: useful engineering tradeoff.

Example 4:
Question asks "What problem does the study aim to solve and why is it significant?"
Answer gives broad motivation about improving batteries or energy storage.
Expected behavior:
LOW_PRIORITY, REVIEW_OR_DROP, or DROP depending on answer specificity.
Negative flags: GENERIC_STUDY_SUMMARY, TOO_VAGUE_QUESTION.
Reason: generic prompt teaches weak response behavior.

Example 5:
Question asks "What experimental methods and characterization techniques were used?"
Answer describes FEM, COMSOL, topology optimization, ResNet, or adjoint sensitivity analysis.
Expected behavior:
REVIEW_OR_DROP or DROP.
Negative flags: MISLABELED_METHOD, TECHNICALLY_IMPRECISE.
Reason: computational/modeling methods are being mislabeled as experimental characterization.

Consistency rules:
1. Use the same scoring logic for every row.
2. Decision must match total_score exactly.
3. Do not rewrite the question.
4. Do not rewrite the answer.
5. Do not generate improved alternatives.
6. Do not add facts not present in the row.
7. Do not suggest RAG.
8. Do not assume hidden article text.
9. Penalize vague questions strongly.
10. Penalize weak answers strongly.
11. Penalize technically wrong or mislabeled answers strongly.
12. If uncertain between two scores, choose the lower score.
13. If uncertain between two decisions, choose the stricter decision by lowering the score appropriately.
14. If a cap applies, enforce the cap by lowering the relevant category scores.
15. Be consistent above all else."""

# The rubric's own output-format section ("Output valid JSONL only... one JSON object
# per QA pair... then one final dataset_summary row") is deliberately NOT included above
# — it was written assuming one-call-per-row. This script batches by chunk instead, so
# the output-format instruction is replaced by the batching framing built in
# build_user_message() below (JSON array of exactly N objects, no trailing summary row —
# a real per-snapshot summary is computed from all batches afterward, in aggregate_results.py).

QUESTION_TYPES = ["material_fact", "method_fact", "parameter_effect", "mechanism_explanation",
                   "metric_interpretation", "tradeoff", "limitation", "assumption",
                   "process_condition", "article_summary", "future_work", "broad_significance", "other"]
DECISIONS = ["CORE_TRAIN", "TRAIN_OK", "LOW_PRIORITY", "REVIEW_OR_DROP", "DROP"]
SCORE_FIELDS = [
    ("score_fine_tuning_behavior_value", 15),
    ("score_question_specificity_and_prompt_quality", 15),
    ("score_hallucination_resistance", 15),
    ("score_answer_specificity", 12),
    ("score_technical_correctness_and_precision", 12),
    ("score_evidence_aware_answer_behavior", 10),
    ("score_electrochemistry_relevance", 8),
    ("score_assistant_usefulness", 8),
    ("score_answer_style_quality", 5),
]

JUDGE_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "doi": {"type": "string"},
        "title": {"type": "string"},
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "question_type": {"type": "string", "enum": QUESTION_TYPES},
        "decision": {"type": "string", "enum": DECISIONS},
        "total_score": {"type": "integer", "minimum": 0, "maximum": 100},
        **{name: {"type": "integer", "minimum": 0, "maximum": mx} for name, mx in SCORE_FIELDS},
        "positive_flags": {"type": "array", "items": {"type": "string"}},
        "negative_flags": {"type": "array", "items": {"type": "string"}},
        "benchmark_reason": {"type": "string"},
        "question_quality_notes": {"type": "string"},
        "answer_quality_notes": {"type": "string"},
        "main_risk": {"type": "string"},
        "training_value": {"type": "string"},
        "human_review_needed": {"type": "boolean"},
    },
    "required": ["id", "question", "decision", "total_score"] + [n for n, _ in SCORE_FIELDS],
    "additionalProperties": True,
}

# ── Per-judge HPC hosting config. Unlike the local A2 ensemble (RTX 3060, 12GB, needs
# 4-bit quantization), HPC's Ada/L40S GPUs have enough VRAM to host all 3 judges at fp16
# with a large context window (chunks run up to ~17K words / ~23K tokens). DeepSeek is a
# reasoning model (emits a <think> trace) — hosted with vLLM's reasoning parser and judged
# via free-form regex/brace-matching extraction rather than guided decoding, matching the
# rationale in llm_judge_eval.py (combining CoT-style generation with a hard JSON grammar
# from the first token would suppress the reasoning trace). Mistral and gpt-oss don't
# reason, so guided JSON (an array-of-objects schema, since this script batches N pairs
# per call) is used for reliable structured output.
JUDGE_CONFIGS = {
    "deepseek": {
        "model": "unsloth/DeepSeek-R1-Distill-Llama-8B",
        "served_name": "deepseek-judge",
        "extra_server_args": ["--reasoning-parser", "deepseek_r1"],
        "use_guided_json": False,
        "gpu_memory_utilization": "0.90",
        "max_model_len": "32768",
    },
    "mistral": {
        "model": "unsloth/mistral-7b-instruct-v0.3",
        "served_name": "mistral-judge",
        "extra_server_args": [],
        "use_guided_json": True,
        "gpu_memory_utilization": "0.90",
        "max_model_len": "32768",
    },
    "gptoss": {
        "model": "unsloth/gpt-oss-20b",
        "served_name": "gptoss-judge",
        "extra_server_args": [],
        "use_guided_json": True,
        "gpu_memory_utilization": "0.90",
        "max_model_len": "32768",
    },
}

MAX_TOKENS_PER_CALL = 16000
REPLICATE_TEMPERATURE = 0.4
MAX_RETRIES = 4
BASE_RETRY_DELAY = 6  # seconds; linear backoff

# ── vLLM server lifecycle (same pattern as qa_generation_three_stage_v3.py /
#    llm_judge_eval.py: subprocess + process-group signal + atexit-style manual cleanup) ──
VLLM_SERVER_PROC = None
VLLM_SERVER_LOG_FH = None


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
    time.sleep(3)


def start_vllm_server(judge_key: str, host: str, port: int, log_dir: Path):
    global VLLM_SERVER_PROC, VLLM_SERVER_LOG_FH
    cfg = JUDGE_CONFIGS[judge_key]
    if is_tcp_port_in_use(host, port):
        raise RuntimeError(f"API port {host}:{port} is already in use.")

    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"qa_pair_judge_{judge_key}_{datetime.now():%Y%m%d-%H%M%S}.log"
    print(f"Starting vLLM server for judge '{judge_key}' ({cfg['model']}) on {host}:{port}", flush=True)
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
        cmd, stdout=VLLM_SERVER_LOG_FH, stderr=subprocess.STDOUT, text=True, preexec_fn=os.setsid,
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


# ── Data discovery / joining ────────────────────────────────────────────────────

def load_articles_manifest(path: Path) -> dict:
    """article slug -> {doi, title, year}. Tries a few plausible field names since this
    file's exact schema wasn't independently verified before writing this script."""
    manifest = {}
    if not path.exists():
        print(f"  [WARN] articles_manifest not found at {path}; title/year/doi will be blank", flush=True)
        return manifest
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            slug = row.get("article_id") or row.get("doi_slug") or row.get("id") or row.get("doi")
            if not slug:
                continue
            manifest[slug] = {
                "doi": row.get("doi", ""),
                "title": row.get("title", ""),
                "year": row.get("year", ""),
            }
    return manifest


def discover_chunk_batches(raw_output_dir: Path):
    """Yields (article_slug, chunk_stem, qa_pairs_path, chunk_txt_path) for every
    {article}__{article}_{N}_qa_pairs.json file matched to its chunks/*.txt sibling."""
    chunks_dir = raw_output_dir / "chunks"
    for qa_file in sorted(raw_output_dir.glob("*/*_qa_pairs.json")):
        article_slug = qa_file.parent.name
        stem = qa_file.name[: -len("_qa_pairs.json")]
        chunk_txt = chunks_dir / f"{stem}.txt"
        if not chunk_txt.exists():
            continue
        yield article_slug, stem, qa_file, chunk_txt


def truncate_chunk_text(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]) + "\n\n[...chunk truncated for context length...]"


# ── Prompting ────────────────────────────────────────────────────────────────────

def build_user_message(chunk_text: str, rows: list, max_chunk_words: int) -> str:
    chunk_text = truncate_chunk_text(chunk_text, max_chunk_words)
    rows_payload = json.dumps(rows, ensure_ascii=False, indent=None)
    n = len(rows)
    return (
        "SOURCE CHUNK TEXT (grounding context only — do not quote it back verbatim; "
        "it is provided so you can verify claims in the answers against it, in addition "
        "to the row fields themselves):\n"
        "---\n" + chunk_text + "\n---\n\n"
        f"Evaluate the following {n} QA pairs, all generated from the chunk above. "
        f"Apply the rubric to each pair independently. "
        f"Output a JSON array of exactly {n} objects, one per pair, in the same order as "
        "the input, each object following the output schema and consistency rules from "
        "the system prompt (id, doi, title, question, answer, question_type, decision, "
        "total_score, the 9 score_* fields, positive_flags, negative_flags, "
        "benchmark_reason, question_quality_notes, answer_quality_notes, main_risk, "
        "training_value, human_review_needed). Do not output a trailing dataset_summary "
        "object — only the array of per-pair objects. Output valid JSON only, no markdown "
        "fences, no text outside the JSON array.\n\n"
        f"QA_PAIRS_JSON:\n{rows_payload}"
    )


def _extract_json_objects(text: str) -> list:
    """Brace-depth scanner: pulls out complete top-level {...} objects from free text,
    tolerant of a leading <think>...</think> trace and trailing truncation (a partial
    trailing object is simply dropped, not returned)."""
    objs = []
    depth = 0
    start = None
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    candidate = text[start:i + 1]
                    try:
                        objs.append(json.loads(candidate))
                    except json.JSONDecodeError:
                        pass
                    start = None
    return objs


def parse_response(judge_key: str, content: str, n_expected: int) -> list:
    cfg = JUDGE_CONFIGS[judge_key]
    if cfg["use_guided_json"]:
        try:
            parsed = json.loads(content)
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, dict):
                return [parsed]
        except json.JSONDecodeError:
            pass
    # Free-form (deepseek) or guided-json fallback: strip a <think> trace if present,
    # then brace-scan for complete JSON objects.
    text = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    return _extract_json_objects(text)


def estimate_tokens(text: str) -> int:
    """Deliberately conservative chars/3 heuristic (overestimates token count) to keep
    prompt + max_tokens under max_model_len; vLLM rejects the whole request with a 400
    if we overshoot, it doesn't truncate gracefully. A chars/4 estimate plus a 512-token
    margin still let ~73% of Mistral calls overflow during the B6 pilot -- its tokenizer
    evidently runs less efficient than that on this content -- so this errs well on the
    side of a smaller max_tokens rather than another silent overflow."""
    return len(text) // 3 + 1


def score_batch(host: str, port: int, judge_key: str, chunk_text: str, rows: list,
                 max_chunk_words: int) -> tuple[list, dict]:
    cfg = JUDGE_CONFIGS[judge_key]
    n = len(rows)
    user_msg = build_user_message(chunk_text, rows, max_chunk_words)

    # Dynamic max_tokens: prompt size varies a lot with chunk length (truncated to
    # max_chunk_words, but that can still be several thousand tokens), so a fixed
    # max_tokens can push prompt+completion past max_model_len -> vLLM 400s the whole
    # request instead of truncating. Leave a safety margin for tokenizer variance
    # across judge models.
    prompt_tokens_est = estimate_tokens(RUBRIC_SYSTEM_PROMPT) + estimate_tokens(user_msg)
    budget = int(cfg["max_model_len"]) - prompt_tokens_est - 2000
    max_tokens = max(512, min(MAX_TOKENS_PER_CALL, budget))

    payload = {
        "model": cfg["served_name"],
        "messages": [
            {"role": "system", "content": RUBRIC_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "temperature": REPLICATE_TEMPERATURE,
        "max_tokens": max_tokens,
    }
    if cfg["use_guided_json"]:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "qa_pair_judgments",
                "schema": {"type": "array", "items": JUDGE_ITEM_SCHEMA, "minItems": n, "maxItems": n},
                "strict": False,
            },
        }

    url = f"{api_base(host, port)}/chat/completions"
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(url, json=payload, timeout=600)
            if resp.status_code >= 400:
                raise requests.exceptions.HTTPError(
                    f"{resp.status_code} for {url}: {resp.text[:500]}")
            body = resp.json()
            content = body["choices"][0]["message"]["content"]
            finish_reason = body["choices"][0].get("finish_reason")
            items = parse_response(judge_key, content, n)
            meta = {
                "n_expected": n, "n_received": len(items),
                "coverage_incomplete": len(items) < n,
                "finish_reason": finish_reason, "error": None,
            }
            return items, meta
        except (requests.exceptions.RequestException, KeyError, IndexError,
                json.JSONDecodeError, ValueError, TypeError) as e:
            last_err = e
            time.sleep(BASE_RETRY_DELAY * (attempt + 1))
    return [], {"n_expected": n, "n_received": 0, "coverage_incomplete": True,
                "finish_reason": None, "error": f"FAILED after {MAX_RETRIES} retries: {last_err}"}


DECISION_BAND = {
    (85, 100): "CORE_TRAIN", (70, 84): "TRAIN_OK", (55, 69): "LOW_PRIORITY",
    (40, 54): "REVIEW_OR_DROP", (0, 39): "DROP",
}

# Free-form judges (deepseek) don't reliably use the exact score_* field names from the
# schema despite explicit instruction -- alias common shortened variants observed in the
# pilot onto the canonical names before scoring. Harmless no-op for guided-JSON judges
# (mistral/gptoss), which already produce the canonical names via structured decoding.
FIELD_ALIASES = {name.replace("score_", "").replace("_and_prompt_quality", ""): name
                  for name, _ in SCORE_FIELDS}
FIELD_ALIASES.update({
    "question_specificity": "score_question_specificity_and_prompt_quality",
    "fine_tuning_behavior_value": "score_fine_tuning_behavior_value",
    "hallucination_resistance": "score_hallucination_resistance",
    "answer_specificity": "score_answer_specificity",
    "technical_correctness": "score_technical_correctness_and_precision",
    "evidence_awareness": "score_evidence_aware_answer_behavior",
    "electrochemistry_relevance": "score_electrochemistry_relevance",
    "assistant_usefulness": "score_assistant_usefulness",
    "answer_style": "score_answer_style_quality",
})


def normalize_and_recompute(item: dict) -> dict:
    """Alias non-canonical score field names onto the canonical score_* keys, then
    OVERWRITE total_score/decision by recomputing from the 9 category scores rather
    than trusting the model's own arithmetic -- the pilot showed even the sum of 9
    numbers isn't reliably self-consistent (DeepSeek: itemized scores summed to ~76 but
    it reported total_score=14). The rubric defines both as pure functions of the 9
    category scores, so compute them in code; keep the model's originals for diagnostics."""
    for alias, canonical in FIELD_ALIASES.items():
        if canonical not in item and alias in item:
            item[canonical] = item.pop(alias)

    item["_model_total_score"] = item.get("total_score")
    item["_model_decision"] = item.get("decision")

    parts = []
    for name, mx in SCORE_FIELDS:
        try:
            v = int(item.get(name))
            v = max(0, min(mx, v))
        except (TypeError, ValueError):
            v = None
        item[name] = v
        parts.append(v)

    if all(p is not None for p in parts):
        total = sum(parts)
        item["total_score"] = total
        item["decision"] = next((d for (lo, hi), d in DECISION_BAND.items() if lo <= total <= hi), None)
    else:
        item["total_score"] = None
        item["decision"] = None
    return item


def validate_item(item: dict) -> list:
    """Post-normalization sanity checks -- should rarely fire now that total_score/
    decision are computed in code rather than trusted from the model, but a missing
    category score (model skipped a dimension entirely) still shows up here."""
    violations = []
    missing = [name for name, _ in SCORE_FIELDS if item.get(name) is None]
    if missing:
        violations.append(f"missing/non-integer category scores: {missing}")
    if item.get("_model_total_score") is not None and item.get("total_score") is not None:
        try:
            if int(item["_model_total_score"]) != item["total_score"]:
                violations.append(f"model's self-reported total_score={item['_model_total_score']} "
                                   f"!= recomputed={item['total_score']}")
        except (TypeError, ValueError):
            violations.append(f"model's self-reported total_score not an integer: {item['_model_total_score']!r}")
    return violations


# ── Driver ───────────────────────────────────────────────────────────────────────

def process_chunk_batch(host, port, judge_key, snapshot_name, article_slug, stem,
                         qa_file: Path, chunk_txt: Path, manifest: dict,
                         replicate: int, out_dir: Path, max_pairs_per_call: int,
                         max_chunk_words: int, force: bool) -> dict:
    out_path = out_dir / snapshot_name / article_slug / f"{stem}__{judge_key}__r{replicate}.jsonl"
    if out_path.exists() and not force:
        return {"status": "skip", "path": str(out_path)}

    try:
        qa_data = json.loads(qa_file.read_text())
    except json.JSONDecodeError:
        return {"status": "error", "error": "bad qa_pairs.json", "path": str(out_path)}
    qa_pairs = qa_data.get("qa_pairs", [])
    if not qa_pairs:
        return {"status": "empty", "path": str(out_path)}
    chunk_text = chunk_txt.read_text(errors="replace")
    meta = manifest.get(article_slug, {})

    rows = [{
        "id": f"{stem}__{i}",
        "article_id": article_slug,
        "doi": meta.get("doi", ""),
        "title": meta.get("title", ""),
        "year": meta.get("year", ""),
        "task": "qa_benchmark",
        "question": qp.get("question", ""),
        "answer": qp.get("answer", ""),
        "source_file": f"{stem}.txt",
    } for i, qp in enumerate(qa_pairs)]

    all_items = []
    all_meta = []
    for sub_start in range(0, len(rows), max_pairs_per_call):
        sub_rows = rows[sub_start:sub_start + max_pairs_per_call]
        items, call_meta = score_batch(host, port, judge_key, chunk_text, sub_rows, max_chunk_words)
        for j, item in enumerate(items):
            src_row = sub_rows[j] if j < len(sub_rows) else {}
            item["_row_id"] = src_row.get("id")
            item = normalize_and_recompute(item)
            item["_violations"] = validate_item(item)
        all_items.extend(items)
        all_meta.append(call_meta)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        record_header = {
            "_record_type": "chunk_batch_meta", "snapshot": snapshot_name,
            "article": article_slug, "chunk_stem": stem, "judge_model": judge_key,
            "replicate": replicate, "n_qa_pairs": len(rows), "n_sub_calls": len(all_meta),
            "call_meta": all_meta, "timestamp": datetime.now().isoformat(),
        }
        f.write(json.dumps(record_header) + "\n")
        for item in all_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    n_incomplete = sum(1 for m in all_meta if m["coverage_incomplete"])
    return {"status": "ok", "path": str(out_path), "n_pairs": len(rows),
            "n_scored": len(all_items), "n_incomplete_calls": n_incomplete}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_output_dir", type=str, required=True,
                     help="Path to the snapshot's raw generation output/ dir (qa_pairs.json + chunks/)")
    ap.add_argument("--articles_manifest", type=str, required=True,
                     help="Path to that snapshot's FT_ready_v2_*/articles_manifest.jsonl")
    ap.add_argument("--snapshot_name", type=str, required=True)
    ap.add_argument("--judge_model", type=str, required=True, choices=list(JUDGE_CONFIGS.keys()))
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--max_pairs_per_call", type=int, default=8)
    ap.add_argument("--max_chunk_words", type=int, default=6000,
                     help="Truncate chunk text beyond this many words (keeps prompts within context budget)")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--shard_index", type=int, default=0)
    ap.add_argument("--max_chunk_batches", type=int, default=None,
                     help="Cap total chunk-batches processed (pilot sampling)")
    ap.add_argument("--sample_seed", type=int, default=42)
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8020)
    ap.add_argument("--out_dir", type=str, default=str(REPO_ROOT / "Output" / "qa_pair_judge_results"))
    ap.add_argument("--log_dir", type=str, default=str(REPO_ROOT / "logs"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    raw_output_dir = Path(args.raw_output_dir)
    manifest = load_articles_manifest(Path(args.articles_manifest))
    out_dir = Path(args.out_dir)

    all_batches = list(discover_chunk_batches(raw_output_dir))
    print(f"Discovered {len(all_batches)} chunk-batches under {raw_output_dir}")

    # Each replicate samples its OWN 200-chunk draw (maximizing distinct coverage across
    # the 3 replicates, ~3x more unique data than repeating one draw 3x) -- but the seed
    # depends only on (sample_seed, replicate), never on judge_model, so every judge sees
    # the IDENTICAL set of chunk-batches for a given replicate index. This keeps
    # cross-model agreement analysis meaningful per replicate while still covering more
    # of the dataset than a single fixed sample would (2026-08-04).
    tasks = []
    unique_sampled = set()
    for rep in range(args.replicates):
        rep_batches = all_batches
        if args.max_chunk_batches is not None:
            rng = random.Random(args.sample_seed + rep)
            rep_batches = list(all_batches)
            rng.shuffle(rep_batches)
            rep_batches = rep_batches[: args.max_chunk_batches]
        if args.num_shards > 1:
            rep_batches = rep_batches[args.shard_index::args.num_shards]
        print(f"Replicate {rep}: {len(rep_batches)} chunk-batches "
              f"(seed={args.sample_seed + rep}{', shard ' + str(args.shard_index) + '/' + str(args.num_shards) if args.num_shards > 1 else ''})")
        for (a, s, qf, cf) in rep_batches:
            unique_sampled.add(s)
            tasks.append((a, s, qf, cf, rep))

    print(f"Total (chunk-batch x replicate) tasks for judge '{args.judge_model}': {len(tasks)} "
          f"({len(unique_sampled)} unique chunk-batches across all replicates)")

    try:
        start_vllm_server(args.judge_model, args.host, args.port, Path(args.log_dir))
        wait_for_vllm_server(args.host, args.port)

        results = []
        t0 = time.time()

        def _run(task):
            article_slug, stem, qa_file, chunk_txt, rep = task
            return process_chunk_batch(
                args.host, args.port, args.judge_model, args.snapshot_name,
                article_slug, stem, qa_file, chunk_txt, manifest, rep, out_dir,
                args.max_pairs_per_call, args.max_chunk_words, args.force,
            )

        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futures = [ex.submit(_run, t) for t in tasks]
            done = 0
            for fut in as_completed(futures):
                r = fut.result()
                results.append(r)
                done += 1
                if done % 10 == 0 or done == len(tasks):
                    elapsed = time.time() - t0
                    print(f"  {done}/{len(tasks)}  ({elapsed:.1f}s elapsed, "
                          f"{elapsed / done:.2f}s/task avg)", flush=True)
    finally:
        stop_vllm_server()

    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_skip = sum(1 for r in results if r["status"] == "skip")
    n_err = sum(1 for r in results if r["status"] in ("error",))
    n_incomplete = sum(r.get("n_incomplete_calls", 0) for r in results if r["status"] == "ok")
    elapsed = time.time() - t0
    print(f"\nDone: {n_ok} ok, {n_skip} skipped, {n_err} errors, "
          f"{n_incomplete} calls with incomplete coverage. Wall time: {elapsed:.1f}s "
          f"({elapsed / max(1, len(tasks)):.2f}s/task avg)")

    summary_path = out_dir / args.snapshot_name / f"_run_summary__{args.judge_model}__shard{args.shard_index}of{args.num_shards}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w") as f:
        json.dump({
            "snapshot": args.snapshot_name, "judge_model": args.judge_model,
            "shard_index": args.shard_index, "num_shards": args.num_shards,
            "replicates": args.replicates, "n_unique_chunk_batches": len(unique_sampled),
            "n_tasks": len(tasks), "n_ok": n_ok, "n_skip": n_skip, "n_err": n_err,
            "n_incomplete_calls": n_incomplete, "elapsed_seconds": elapsed,
            "seconds_per_task": elapsed / max(1, len(tasks)),
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2)
    print(f"Summary written to {summary_path}")


if __name__ == "__main__":
    main()
