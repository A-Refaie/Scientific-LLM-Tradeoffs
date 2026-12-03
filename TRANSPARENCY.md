# Transparency notes

This file documents the scope of the repository, how it was prepared, and points a reader should know
when reusing it. No result value was changed while preparing it; every change made to code or files for this
release is listed at the end.

## Scope of what can be rerun from this repository

1. **Most aggregate rows cannot be rebuilt here.** The rows of `Output/results_comparison.csv` and the judge
   tables come from per-run, per-item outputs that contain article-derived text and are not released.
2. **The aggregate tables include runs that the manuscript does not report**, such as early configurations
   that were later retrained. The manuscript's values are the rows named in the corresponding figure or
   table (`REPRODUCE.md` section 4).
3. **Retrieval-pilot results are not in the aggregate tables.** The values behind SI Table S17 and the
   retrieval conditions of Figure 5 exist only as per-item outputs, which are not released.
4. **Per-run training settings and training summaries are missing.** The fine-tuning job scripts read
   `data/train_jobs_*.jsonl`, which is not included, so `scripts/slurm/qa_sft_*.slurm` and
   `qa_cpt_array.slurm` cannot run as provided. Table 1 also depends on these files.
5. **Code for some analyses in the SI is not included**: the LoRA-rank FLOP estimate (SI S8.9, Table S4),
   the article-level bootstrap intervals and between-model differences (SI S5, S10, Tables S8 and S9), the
   output-length analysis (Table S11), and the count of empty chunks from the generation logs (Table S5).
6. **37 article DOIs are unresolved.** In `data/G4_articles.csv`, 37 of the 4,983 articles carry only the
   project's file-safe identifier, in which `/` and `_` cannot be told apart (`data/README.md`).

## About the cost model

7. **The cost model is a reconstruction.** `cost/` was built from the text and tables of the cost section
   and its SI as they stood on 2026-11-02, before the SI was reorganised; `cost/README.md` maps that
   version's table numbers to the current ones. It reproduces 348 of the 377 values of that version at their
   printed precision. Eleven inputs are not stated in the documents and were derived; several of them from
   reported results, so outputs that use them are consistency checks only. The differences, all at most
   3.7%, are listed in `cost/README.md`.

## Notes on the code

8. **Training and benchmarking use different system prompts.** Fine-tuning (`ft_qa_sft.py` line 170, same
   text in `ft_qa_sft_large.py`) uses "You are an electrochemistry research assistant. Answer clearly,
   technically, and faithfully to the provided scientific context." Benchmarking (`benchmark_qa_local.py`
   line 108, same text in `benchmark_qa.py` and `benchmark_qa_vllm.py`) uses "You are an electrochemistry
   research assistant. Answer accurately and concisely using scientific language."
9. **Unpinned dependencies.** `environment/requirements-gpu.txt` (the environment as used) does not list
   `openpyxl`, `scipy`, `scikit-learn` or `datasketch`, which some scripts import; they are unpinned in
   `environment/requirements-cpu.txt` because the versions used are not recorded. `scripts/bootstrap_ci.py`
   also needs `sacrebleu` and `bert_score`, pinned in the GPU file only.
10. **The container recipe does not build from this layout.** `environment/Dockerfile.source` is the recipe
    as used: it copies `requirements.txt` and `src/` from the original project layout, sets
    `VIRTUAL_ENV=/app/venv` while creating the environment at `/opt/venv`, and its `CMD` names a script that
    is not part of this repository. The job scripts call Python explicitly and do not use `CMD`.
11. **Comments name files that are not included** (`aggregate_results.py`, `llm_judge_eval_qapair.py`,
    `export_to_gguf.py`, `dataset_stats.py`, `plot_c10_comparison.py`, `build_external_benchmark.py`), and
    some comments carry internal run labels and dates (`REPRODUCE.md` section 8).

## Changes made for this release

- Only material described in the manuscript or its SI is included. Left out, among others: scripts and
  configurations for analyses the paper does not report, scripts that draw figures, the meta-prompt used
  to draft the G5 prompt, and benchmark configurations of pilot or superseded runs.
- `scripts/slurm/qa_benchmark_e1_baselines.slurm` now runs only the Llama-3.1-8B configuration; the original
  job script also ran a Mistral-7B baseline that the paper does not report.
- `scripts/notebooks/corpus_collection.ipynb` keeps only the cells for the Scopus search, the extraction of
  open-access DOIs and the Unpaywall PDF download; stored outputs were cleared and a hard-coded email
  address was replaced by a placeholder.
- Personal and site-specific paths, email addresses and cluster names were removed from scripts, configs
  and two result files. In Python files only default path strings changed. In `judge_manifest.csv` and
  `training_curves_summary.csv` only a path column changed.
- Job scripts: comments, mail and partition directives were removed and the cluster project root was
  replaced by `${PROJECT_ROOT}`.
- Comments and docstrings that referred to internal working notes were reworded; in `build_cpt_dataset.py`
  this also changed an argument's help text.
- `scripts/smoke_test.py` and `setup.sh` were adapted to this layout; the smoke test's split check is
  unchanged.
