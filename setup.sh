#!/usr/bin/env bash
# CPU-only entry point for this repository.
#
# This does NOT reproduce the pipeline end to end; that needs GPU and SLURM
# resources (see REPRODUCE.md and scripts/slurm/). It optionally installs a
# Python environment, then runs a CPU-only smoke test that checks the
# environment, confirms the key scripts and configs are present, and exercises
# the article-level temporal-split logic in data_prep_qa.py on synthetic data.
#
# Usage:
#   ./setup.sh                # smoke test only, using whatever environment is active
#   ./setup.sh --install-cpu  # pip install environment/requirements-cpu.txt first
#   ./setup.sh --install-gpu  # pip install environment/requirements-gpu.txt first
#                             # (the pinned CUDA/torch/vllm/unsloth stack used for the
#                             # experiments; meant for a GPU node)

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

case "${1:-}" in
    --install-cpu)
        echo "== Installing CPU dependencies from environment/requirements-cpu.txt =="
        python3 -m pip install -r environment/requirements-cpu.txt
        ;;
    --install-gpu)
        echo "== Installing pinned GPU dependencies from environment/requirements-gpu.txt =="
        python3 -m pip install -r environment/requirements-gpu.txt
        ;;
    "") ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
esac

echo "== Running smoke test =="
python3 scripts/smoke_test.py
