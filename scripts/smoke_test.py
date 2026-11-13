"""CPU-only smoke test for this repository.

Not a full pipeline re-run (that needs GPU and SLURM resources, see
REPRODUCE.md) -- this is a CPU-only, dependency-free-of-GPU check that a
reader can run right after cloning the repo to confirm: (1) the Python
environment has the packages this project depends on, (2) the key scripts and
configs listed in REPRODUCE.md exist at those paths, and (3) the core
article-level temporal-split logic in data_prep_qa.py actually runs and
produces a temporally-ordered, non-overlapping train/val/benchmark split.

Usage:
    python scripts/smoke_test.py
Exit code 0 if every check passes, 1 otherwise.
"""

import importlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"

# Packages actually exercised by the CPU-only path this smoke test can run
# without a GPU (full-stack packages like vllm/unsloth/bitsandbytes/torch+cuda
# are listed in requirements.txt but are not checked here -- they need an HPC
# GPU node to be meaningfully tested, see the manuscript's dataset/fine-tuning
# scripts instead).
CORE_PACKAGES = ["yaml", "pandas", "openpyxl"]

# Key scripts and configs documented in REPRODUCE.md (paths relative to the
# repository root). If any of these move, update REPRODUCE.md too.
CITED_SCRIPTS = [
    "configs/generation/G4_synthetic_data_kit_config.yaml",
    "configs/generation/G5_synthetic_data_kit_config.yaml",
    "data_prep_qa.py",
    "qa_generation_three_stage_v2.py",
    "qa_generation_three_stage_v3.py",
    "ft_qa_sft.py",
    "ft_qa_sft_large.py",
    "benchmark_qa_local.py",
    "benchmark_qa_hpc.py",
    "benchmark_qa.py",
    "llm_judge_eval.py",
    "license_audit.py",
    "aggregate_benchmark_results.py",
    "aggregate_judge_results.py",
    "bootstrap_ci.py",
    "cost/cost_model.py",
    "cost/cost_model.xlsx",
]


def check_packages():
    print("== Checking core CPU-only Python dependencies ==")
    ok = True
    for pkg in CORE_PACKAGES:
        try:
            importlib.import_module(pkg)
            print(f"  [OK]   {pkg}")
        except ImportError as e:
            print(f"  [FAIL] {pkg}: {e}")
            ok = False
    return ok


def check_cited_scripts():
    print("\n== Checking key scripts and configs exist ==")
    ok = True
    for name in CITED_SCRIPTS:
        rel = name if "/" in name else f"scripts/{name}"
        path = REPO_ROOT / rel
        if path.exists():
            print(f"  [OK]   {rel}")
        else:
            print(f"  [FAIL] {rel} not found")
            ok = False
    return ok


def check_temporal_split():
    print("\n== Functional check: temporal_split_articles() ==")
    sys.path.insert(0, str(SCRIPTS_DIR))
    try:
        from data_prep_qa import temporal_split_articles
    except Exception as e:
        print(f"  [FAIL] could not import temporal_split_articles from data_prep_qa.py: {e}")
        return False

    # Synthetic corpus: 100 articles across three years, matching the function's
    # documented behavior (strict (year, article_id) sort, no shuffling, 80/10/10 cut).
    synthetic = [
        {"article_id": f"a{i:03d}", "year": 2023 + (i % 3)}
        for i in range(100)
    ]
    train, val, benchmark = temporal_split_articles(synthetic)

    ok = True
    if len(train) + len(val) + len(benchmark) != len(synthetic):
        print("  [FAIL] split sizes don't sum to the input corpus size")
        ok = False
    if len(train) != 80 or len(val) != 10 or len(benchmark) != 10:
        print(f"  [FAIL] expected an 80/10/10 split, got {len(train)}/{len(val)}/{len(benchmark)}")
        ok = False

    # The mechanism's claimed no-leakage property is that no article in
    # val/benchmark precedes any article in train, and none in benchmark
    # precedes any in val -- not a clean calendar-year cutoff.
    max_train_key = max((a["year"], a["article_id"]) for a in train)
    min_val_key = min((a["year"], a["article_id"]) for a in val)
    max_val_key = max((a["year"], a["article_id"]) for a in val)
    min_bench_key = min((a["year"], a["article_id"]) for a in benchmark)
    if max_train_key >= min_val_key:
        print("  [FAIL] an article in train sorts after an article in validation -- leakage-ordering violated")
        ok = False
    if max_val_key >= min_bench_key:
        print("  [FAIL] an article in validation sorts after an article in benchmark -- leakage-ordering violated")
        ok = False

    if ok:
        print(f"  [OK]   80/10/10 split produced, no article in val/benchmark precedes one in train")
        print(f"         train={len(train)}, val={len(val)}, benchmark={len(benchmark)}")
    return ok


def main():
    results = [check_packages(), check_cited_scripts(), check_temporal_split()]
    print("\n== Summary ==")
    if all(results):
        print("All smoke-test checks passed.")
        return 0
    print("One or more smoke-test checks failed -- see output above.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
