#!/bin/bash
#SBATCH --job-name=qa_benchmark_c10_cptsft_sweep
#SBATCH --output=logs/qa_benchmark_c10_cptsft_sweep_%A_%a.out
#SBATCH --error=logs/qa_benchmark_c10_cptsft_sweep_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --gres=gpu:ada:1
#SBATCH --array=0-11


# Release copy. Original comments were removed; cluster-specific paths are replaced by
# ${PROJECT_ROOT}; mail and partition directives were removed. Before submitting, export
# PROJECT_ROOT (your project directory on the cluster) and add the #SBATCH --partition
# (and, if your cluster needs it, --account) line for your site. See REPRODUCE.md.
: "${PROJECT_ROOT:?export PROJECT_ROOT before submitting}"
set -euo pipefail

mkdir -p ${PROJECT_ROOT}/logs
mkdir -p ${PROJECT_ROOT}/apptainer/cache
mkdir -p ${PROJECT_ROOT}/hf_cache
mkdir -p ${PROJECT_ROOT}/hf_home
mkdir -p ${PROJECT_ROOT}/tmp
mkdir -p ${PROJECT_ROOT}/benchmark_results_c10_cptsft_sweep

export APPTAINER_CACHEDIR=${PROJECT_ROOT}/apptainer/cache
export APPTAINER_BINDPATH=${PROJECT_ROOT}/scripts:/work/scripts,\
${PROJECT_ROOT}/data:/work/data,\
${PROJECT_ROOT}/models:/work/models,\
${PROJECT_ROOT}/benchmark_results_c10_cptsft_sweep:/work/benchmark_results_c10_cptsft_sweep,\
${PROJECT_ROOT}/hf_cache:/work/hf_cache,\
${PROJECT_ROOT}/hf_home:/work/hf_home,\
${PROJECT_ROOT}/hfcache:/work/hfcache,\
${PROJECT_ROOT}/tmp:/work/tmp

export HF_HOME=/work/hf_home
export HF_HUB_CACHE=/work/hf_cache
export TRANSFORMERS_CACHE=/work/hf_cache
export XDG_CACHE_HOME=/work/hf_home
export TMPDIR="/tmp/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "${TMPDIR}"
export PYTHONUNBUFFERED=1

export UNSLOTH_DISABLE_COMPILATION=1
export TORCHDYNAMO_DISABLE=1
export HF_EVALUATE_OFFLINE=1

CONTAINER_IMAGE=${CONTAINER_IMAGE:-${PROJECT_ROOT}/apptainer/images/qa-generation.sif}
CONFIG_FILE="/work/data/c10_cptsft_sweep_bench_configs/task_${SLURM_ARRAY_TASK_ID}.json"

echo "[c10_cptsft_sweep] Task ${SLURM_ARRAY_TASK_ID} / array ${SLURM_ARRAY_JOB_ID}"
echo "[c10_cptsft_sweep] Config: ${CONFIG_FILE}"

apptainer exec --nv "${CONTAINER_IMAGE}" \
  python /work/scripts/benchmark_qa_local.py --config "${CONFIG_FILE}"
