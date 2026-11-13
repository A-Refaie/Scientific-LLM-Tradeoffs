# Running the pipeline and tracing the results

`README.md` walks through each step of the study and the files that implement it. This file adds the
order in which the pipeline was run, the configuration of each generation run, and the data behind each
figure and table of the manuscript and its Supplementary Information (SI).

## 1. What can be run from this repository

| Task | From this repository alone? | Why |
|---|---|---|
| Install the CPU environment and run the smoke test | yes | `./setup.sh --install-cpu`, then `./setup.sh` |
| Run the cost and footprint model (Sections 2.4 and 3.5, SI S8 and S14) | yes | `cost/`; see `cost/README.md` |
| Read the aggregate results | yes | `Output/` (section 5) |
| Rebuild `Output/results_comparison.csv` | no | most of its rows come from per-item outputs that are not in this repository (section 6) |
| Rebuild judge tables, bootstrap intervals, error-analysis examples | no | they need per-item model and judge outputs, which are not released (`data/README.md`) |
| Generate the QA dataset, train, benchmark, judge | no, needs GPUs and the article corpus | section 2 |

## 2. Pipeline (GPU and cluster)

All job scripts are in `scripts/slurm/`. Before submitting: `export PROJECT_ROOT=<your project directory>`,
add the partition (and account, if needed) directives for your site, build the container
(`environment/Dockerfile.source`, see `KNOWN_ISSUES.md`), and stage the inputs listed under "Inputs not in
this repository". Each Python script documents its arguments in its docstring and `--help`.

| Step | Job script | Python script | Config |
|---|---|---|---|
| 1. Ingest | `qa_ingest_v3.slurm` | `qa_generation_three_stage_v3.py` (ingest stage) | |
| 2. Chunk | `qa_chunk_v3.slurm` | `qa_generation_three_stage_v3.py` (chunk stage), `chunk_data.py` | |
| 3. Generate, runs G1 to G4 | `qa_generate_v2.slurm` | `qa_generation_three_stage_v2.py` | `configs/generation/G*_synthetic_data_kit_config.yaml`, `G1_G4_combine_config.yaml` |
| 3. Generate, run G5 | `qa_generate_v4_full.slurm` | `qa_generation_three_stage_v2.py` | `configs/generation/G5_synthetic_data_kit_config.yaml`, `configs/prompts/G5_prompt.md` |
| 4. Merge generation blocks | `qa_merge_outputs_v3.slurm` | `merge_block_outputs_v3.py` | |
| 5. Partition, repair the G5 leak, pool and subsample (CPU) | | `data_prep_qa.py`, `find_fec_sei_leak.py`, `fix_v4_benchmark_leak.py`, `reconcile_v4_b1b2_leak.py`, `build_pooled_dedup_dataset.py`, `build_data_scaling_subsets.py` | |
| 6. Fine-tune | `qa_sft_array.slurm`, `qa_sft_default_retrain.slurm`, `qa_sft_a21_retrain.slurm`, `qa_sft_ablations.slurm` | `ft_qa_sft.py` | per-run settings in `data/train_jobs_*.jsonl` (not in this repository) |
| 6. Fine-tune Qwen2.5-32B | `qa_sft_large_array.slurm` | `ft_qa_sft_large.py` | `configs/training/fsdp_config.yaml` |
| 7. Continued pretraining | `qa_cpt_array.slurm`, `merge_cpt_checkpoints.slurm` | `build_cpt_dataset.py`, `ft_qa_cpt.py`, `merge_lora_checkpoint.py` | |
| 8. Benchmark | `qa_benchmark_runs.slurm`, `qa_benchmark_a24_multiseed.slurm`, `qa_benchmark_c10_cptsft_sweep.slurm`, `qa_benchmark_e1_baselines.slurm`, `qa_benchmark_e1_gptoss_vllm.slurm` | `benchmark_qa.py`, `benchmark_qa_local.py`, `benchmark_qa_hpc.py`, `benchmark_qa_vllm.py` | `configs/benchmark/*.json` |
| 9. Retrieval-augmented generation | `build_rag_index.slurm`, `finetune_rag_encoder.slurm`, `qa_benchmark_e2_rag.slurm`, `qa_llm_judge_e2.slurm` | `build_rag_index.py`, `build_rag_encoder_pairs.py`, `finetune_rag_encoder.py`, `check_recall_e2.py`, `rag_baseline.py` | |
| 10. LLM-judge ensemble | `qa_llm_judge_array.slurm` | `build_judge_manifest.py`, `llm_judge_eval.py`, `build_reference_ceiling_inputs.py` | |
| 11. QA-pair quality audit | `qa_pair_judge_hpc.slurm` | `qa_pair_judge_hpc.py` | |
| 12. Aggregate (CPU) | | `aggregate_benchmark_results.py`, `aggregate_judge_results.py`, `aggregate_reference_ceiling_results.py`, `aggregate_qa_pair_judge_results.py`, `bootstrap_ci.py` | |

Inputs not in this repository: the article PDFs, the generated QA splits (`data/FT_ready_v2_*`), per-run
training settings (`data/train_jobs_*.jsonl`), trained adapters, per-item benchmark and judge outputs, and
training summaries (`data/README.md`).

## 3. Generation runs G1 to G5

Result files label the runs by dataset snapshot.

| Run | Snapshot label in result files | Generation config | Generation prompt length (characters) | Temperature |
|---|---|---|---:|---:|
| G1 | `FT_ready_v2_6758248` | `configs/generation/G1_synthetic_data_kit_config.yaml` | 3,021 | 0.7 |
| G2 | `FT_ready_v2_6766915` | `configs/generation/G2_G3_synthetic_data_kit_config.yaml` | 1,807 | 0.3 |
| G3 | `FT_ready_v2_6775865` | `configs/generation/G2_G3_synthetic_data_kit_config.yaml` | 1,807 | 0.3 |
| G4 | `FT_ready_v2_6787267` | `configs/generation/G4_synthetic_data_kit_config.yaml` | 3,904 | 0.3 |
| G5 | `FT_ready_v2_v4` | `configs/generation/G5_synthetic_data_kit_config.yaml` | 5,968 | 0.3 |

Prompt lengths are `len()` of the `prompts.qa_generation` string and temperatures are
`generation.temperature`, read with PyYAML from each config. The temperatures agree with SI Table S5.

## 4. Figures and tables

Scripts that draw figures are not part of this repository; this table lists the data and analysis code
behind each item.

| Item | Data in this repository | Analysis code | Note |
|---|---|---|---|
| Figure 1 (study design) | `Output/qa_pair_judge_results/qa_pair_judge_summary.csv`, `data/G4_articles.csv` | `aggregate_qa_pair_judge_results.py` | counts of the data splits come from the QA splits, which are not released |
| Table 1 (roster) | none | none | training settings and summaries are not in this repository |
| Figure 2 (roster, ablations) | `Output/results_comparison.csv`, `Output/statistics/multiseed_variance.csv`, `Output/statistics/bootstrap_ci_automatic_metrics.csv`, `Output/llm_judge_results/llm_judge_comparison.csv` | `aggregate_benchmark_results.py`, `bootstrap_ci.py` | |
| Figure 3 A to C (judge) | `Output/llm_judge_results/llm_judge_comparison.csv`, `llm_judge_comparison_concise.csv`, `Output/statistics/bootstrap_ci_judge.csv` | `llm_judge_eval.py`, `aggregate_judge_results.py`, `bootstrap_ci.py` | |
| Figure 3 D (human pilot) | not released | `analyze_human_eval.py` | human-participant data, `data/README.md` |
| Figure 4 (failure examples) | not released | `build_error_analysis_examples.py` | verbatim QA text |
| Figure 5, CPT and SFT conditions | `Output/results_comparison.csv` (`condition` column), `llm_judge_comparison*.csv`, `reference_ceiling_comparison.csv` | aggregation scripts | |
| Figure 5, retrieval conditions | not in the aggregate tables | `rag_baseline.py`, `llm_judge_eval.py` | per-item outputs are not released |
| Figure 6 (cost and footprint) | `cost/outputs/cost_model_outputs.csv` | `cost/cost_model.py`, `cost/cost_model.xlsx` | |
| SI Table S1 (partition by year) | `data/G4_articles.csv` (`split`: 499 benchmark, 4,484 training or validation, as in Table S1) | `data_prep_qa.py` | |
| SI Figures S1, S2 (journals, subfields) | not released (bibliographic metadata) | `metadata_analysis.py`, `classify_subfields.py` | |
| SI Table S3 (API prices) | `cost/inputs/api_prices.csv` | `cost/` | |
| SI Table S4 (LoRA rank and FLOPs) | none | none | derived from the training code by inspection |
| SI Table S5, Figure S3 (generation runs) | `Output/qa_pair_judge_results/qa_pair_judge_summary.csv`, `Output/results_comparison.csv` | `aggregate_qa_pair_judge_results.py` | empty-chunk rates come from generation logs, which are not in this repository |
| SI Tables S6, S7 (runs, pooled corpus, subsets) | `Output/results_comparison.csv`, `llm_judge_comparison*.csv` | aggregation scripts | |
| SI Tables S8, S9 (between-model differences) | none | none | need per-item outputs; the analysis code is not in this repository |
| SI Table S10 (perplexity) | `Output/results_comparison.csv` | `aggregate_benchmark_results.py` | |
| SI Table S11 (output length) | none | none | need per-item outputs; the analysis code is not in this repository |
| SI Tables S12, S13 (ablations) | `Output/results_comparison.csv`, `llm_judge_comparison*.csv`, `Output/statistics/` | `bootstrap_ci.py` | |
| SI Table S14 (human pilot) | not released | `analyze_human_eval.py` | |
| SI Tables S15, S16 (CPT) | `Output/results_comparison.csv`, `llm_judge_comparison*.csv` | aggregation scripts | |
| SI Table S17 (retrieval) | not in the aggregate tables | `rag_baseline.py`, `check_recall_e2.py` | |
| SI Tables S18 to S23 (cost) | `cost/outputs/` | `cost/` | |

The aggregate tables contain every run of the project, including runs that the manuscript does not
report (for example early configurations that were later retrained); the manuscript's values are the rows
named in the corresponding table or figure.

## 5. Result files in `Output/`

| File | What it holds |
|---|---|
| `results_comparison.csv` | automatic metrics (ROUGE-1/2/L, BLEU, METEOR, BERTScore F1, perplexity) per model, base or fine-tuned, run folder, dataset snapshot and condition (SFT-alone, CPT-alone, CPT+SFT) |
| `llm_judge_results/llm_judge_comparison.csv` | judge-ensemble scores (relevance, accuracy, completeness, overall; 1 to 5), default rubric |
| `llm_judge_results/llm_judge_comparison_concise.csv` | the same under the concise rubric |
| `llm_judge_results/reference_ceiling_comparison.csv` | judge scores when the reference answer is scored as the prediction |
| `llm_judge_results/*manifest*.csv` | which per-item file each judge run scored |
| `qa_pair_judge_results/qa_pair_judge_summary.csv` | QA-pair quality audit: 5 runs x 3 judge models |
| `statistics/*.csv` | bootstrap intervals for automatic metrics and judge scores; variation across seeds 42, 43 and 44 |
| `training_curves/training_curves_summary.csv` | final and minimum losses per training run |

Check the files with `sha256sum -c Output/SHA256SUMS`. In `judge_manifest.csv` and
`training_curves_summary.csv` a path column was made relative to the repository root; no other value was
changed.

## 6. Why the aggregate table cannot be rebuilt here

`scripts/aggregate_benchmark_results.py` rebuilds `Output/results_comparison.csv` from each run's
`benchmark_summary.csv` and `generated_responses.csv`. Most runs were benchmarked on the cluster and their
per-item outputs, which contain article-derived text, are not released.

## 7. Checked commands

```bash
./setup.sh --install-cpu
```

```bash
./setup.sh
```

```bash
python cost/cost_model.py
```

```bash
python cost/build_workbook.py --recalc
```

```bash
python cost/check_against_si.py
```

## 8. Run labels

Some file, run and job-script names carry short labels: `a21` retrains of Mistral-Nemo-12B and
Qwen2.5-14B; `a24` bootstrap intervals and runs with seeds 43 and 44; `b5` the redesigned generation
prompt (G5); `b6` the QA-pair quality audit; `b8` the repair of the G5 leak; `c10` continued pretraining
and the CPT+SFT checkpoint sweep; `d5` the training-set subsets; `e1` untuned baselines; `e2` the
retrieval pilot. Numbers such as `job7985112` are cluster job IDs that identify individual runs.
