# Scientific-LLM-Tradeoffs

Code, configurations, prompts and protocols for the study *Fine-Tuning Locally Deployable Scientific
Language Models: Reliability and Resource Tradeoffs*. The repository shows how each step of the study
was carried out, from collecting the article corpus to estimating cost and environmental footprint.

The study generated question-answer pairs from 4,983 open-access electrochemistry articles, fine-tuned
eleven open-weight models on them, evaluated the models with reference-based metrics, a three-model
LLM-judge ensemble and a blind expert pilot, compared fine-tuning with continued pretraining and
retrieval-augmented generation, and estimated the cost, energy, emissions and water of each option.
Section numbers below refer to the manuscript (Sections 2 and 3) and its Supplementary Information
(Sections S1 to S14).

**Paper:** <authors>, *Fine-Tuning Locally Deployable Scientific Language Models: Reliability and
Resource Tradeoffs*, https://chemrxiv.org/doi/full/10.26434/chemrxiv.15012130/v1

**License:** the code in this repository is released under the MIT License (see `LICENSE`).

## How the study was done

Each row is one step of the study and points to the files that implement it. Python scripts are in
`scripts/`; all paths are relative to the repository root.

| Step | What was done | Where |
|---|---|---|
| 1. Collect articles (2.1, S1) | Scopus Search API query for open-access electrochemistry articles, run month by month; open-access DOIs extracted; PDFs retrieved through the Unpaywall REST API | `scripts/notebooks/corpus_collection.ipynb`; article list: `data/G4_articles.csv` |
| 2. Audit licenses (S1.1) | open-access status and license of each article | `license_audit.py` |
| 3. Describe the corpus (S1.3) | journals and subfield labels of the articles | `metadata_analysis.py`, `classify_subfields.py` |
| 4. Ingest and chunk (2.1) | PDFs converted to text with synthetic-data-kit and divided into overlapping, token-bounded chunks | `qa_generation_three_stage_v3.py` (ingest and chunk stages), `chunk_data.py` |
| 5. Generate question-answer pairs (2.1, S2, S9) | Phi-4-mini-instruct served through vLLM; five generation runs G1 to G5 | `qa_generation_three_stage_v2.py`, `merge_block_outputs_v3.py`; configs and prompts per run in `configs/generation/` and `configs/prompts/` (see `REPRODUCE.md` section 3) |
| 6. Audit pair quality (S3, S9.1) | three judge models score the pairs on a nine-category, 100-point rubric, with the source chunk shown | `qa_pair_judge_hpc.py` (rubric: `RUBRIC_SYSTEM_PROMPT`), `aggregate_qa_pair_judge_results.py` |
| 7. Partition by article (S1.2) | articles sorted by year and identifier and split about 80:10:10 into training, validation and benchmark | `data_prep_qa.py` (`temporal_split_articles`) |
| 8. Repair the G5 leak; pool and subsample (S9.3, S9.4) | detection and removal of prompt-example facts leaked into G5; pooled corpus with near-duplicate removal; training-set subsets | `find_fec_sei_leak.py`, `fix_v4_benchmark_leak.py`, `reconcile_v4_b1b2_leak.py`, `build_pooled_dedup_dataset.py`, `build_data_scaling_subsets.py` |
| 9. Fine-tune (2.2, S4) | LoRA with Unsloth and TRL; Qwen2.5-32B with 4-bit QLoRA; ablations and seeds | `ft_qa_sft.py` (training system prompt: `SYSTEM_PROMPT`), `ft_qa_sft_large.py`, `configs/training/fsdp_config.yaml` |
| 10. Select checkpoints (S4.2) | validation-loss behaviour of each run | `scan_eval_curves.py`, `plot_training_curves.py` (also writes `Output/training_curves/training_curves_summary.csv`) |
| 11. Benchmark (2.3, S5) | base and tuned models answer the 8,481-item benchmark in 4-bit with greedy decoding; ROUGE, BLEU, METEOR, BERTScore, perplexity | `benchmark_qa_local.py` (answer prompt: `SYSTEM_PROMPT`), `benchmark_qa.py`, `benchmark_qa_hpc.py`, `benchmark_qa_vllm.py` (gpt-oss-20b), `configs/benchmark/` |
| 12. Judge with an LLM ensemble (2.3, S6, S12) | DeepSeek-R1-Distill-Llama-8B, Mistral-7B-Instruct-v0.3 and gpt-oss-20b under a default and a concise rubric; reference-as-prediction ceiling | `llm_judge_eval.py` (`JUDGE_SYSTEM_DEFAULT`, `JUDGE_SYSTEM_CONCISE`, `JUDGE_CONFIGS`), `build_judge_manifest.py`, `build_reference_ceiling_inputs.py` |
| 13. Human pilot (S7, S12.3) | blind sampling and assignment of items to raters, rating sheets and web app, rater instructions, import and analysis | `build_human_eval_sample.py`, `build_human_eval_sample_qapair.py`, `_rater_assignment.py`, `export_human_eval_xlsx.py`, `build_human_eval_webapp.py`, `docs/human_eval_rater_instructions.md`, `import_human_eval_responses.py`, `analyze_human_eval.py` |
| 14. Analyse errors and hedging (3.2, 3.3) | candidate failure examples; hedging phrases against judge scores | `build_error_analysis_examples.py`, `analyze_hedge_bias.py` |
| 15. Continued pretraining (3.4, S13.1, S13.2) | pretraining on chunk text, alone and before fine-tuning; checkpoint sweep of CPT followed by SFT | `build_cpt_dataset.py`, `ft_qa_cpt.py`, `merge_lora_checkpoint.py` |
| 16. Retrieval-augmented generation (3.4, S8.7, S13.3) | passage index, retriever adapted from MiniLM-L6, recall at three passages, answers with retrieved passages | `build_rag_index.py`, `build_rag_encoder_pairs.py`, `finetune_rag_encoder.py`, `check_recall_e2.py`, `rag_baseline.py` (prompt: `RAG_SYSTEM_PROMPT`) |
| 17. Aggregate and test (S5, S10) | per-run outputs combined; paired bootstrap intervals; seed variation | `aggregate_benchmark_results.py`, `aggregate_judge_results.py`, `aggregate_reference_ceiling_results.py`, `bootstrap_ci.py` |
| 18. Cost and footprint (2.4, 3.5, S8, S14) | training, operation and development cost, energy, emissions and water; break-even volumes; cost per acceptable answer | `cost/` (Python model and spreadsheet with live formulas); see `cost/README.md` |
| Running on the cluster (2.2) | SLURM job scripts for each GPU step | `scripts/slurm/`, `environment/` |

`REPRODUCE.md` gives the order of the job scripts, the configuration of each generation run, and the
data behind each figure and table.

## Supporting material

| Path | Contents |
|---|---|
| `REPRODUCE.md` | pipeline order, generation runs G1 to G5, data behind each figure and table |
| `TRANSPARENCY.md` | scope of the repository, how it was prepared, and notes for reuse |
| `Output/` | aggregate result tables (numbers only) with SHA-256 checksums |
| `cost/` | cost and environmental-footprint model, inputs and checks |
| `data/README.md`, `data/G4_articles.csv` | data release policy; DOIs of the 4,983 articles with their benchmark membership |

## What is not here

- No article text, generated question-answer pairs, per-item model outputs or human-rater data
  (`data/README.md`).
- No trained adapters or model weights.
- No scripts that draw figures.

## Quick check

```bash
./setup.sh --install-cpu
```

```bash
./setup.sh
```

This installs the CPU environment and runs a smoke test. The GPU steps need a SLURM cluster and the
article corpus; see `REPRODUCE.md`.
