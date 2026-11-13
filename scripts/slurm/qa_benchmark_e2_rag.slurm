#!/bin/bash
#SBATCH --job-name=e2_rag
#SBATCH --output=logs/e2_rag_%A_%a.out
#SBATCH --error=logs/e2_rag_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=6:00:00
#SBATCH --gres=gpu:ada:1


# Release copy. Original comments were removed; cluster-specific paths are replaced by
# ${PROJECT_ROOT}; mail and partition directives were removed. Before submitting, export
# PROJECT_ROOT (your project directory on the cluster) and add the #SBATCH --partition
# (and, if your cluster needs it, --account) line for your site. See REPRODUCE.md.
: "${PROJECT_ROOT:?export PROJECT_ROOT before submitting}"
set -euo pipefail

: "${CFG:?Set CFG=<config filename> at submission, e.g. --export=ALL,CFG=cfg_0_qwen25_7b_pilot.json}"

mkdir -p ${PROJECT_ROOT}/logs
mkdir -p ${PROJECT_ROOT}/apptainer/cache
mkdir -p ${PROJECT_ROOT}/hf_cache
mkdir -p ${PROJECT_ROOT}/hf_home
mkdir -p ${PROJECT_ROOT}/tmp
mkdir -p ${PROJECT_ROOT}/benchmark_results/e2_rag_baseline
mkdir -p ${PROJECT_ROOT}/e2_rag_configs

export APPTAINER_CACHEDIR=${PROJECT_ROOT}/apptainer/cache
export APPTAINER_BINDPATH=${PROJECT_ROOT}/scripts:/work/scripts,\
${PROJECT_ROOT}/data:/work/data,\
${PROJECT_ROOT}/benchmark_results:/work/benchmark_results,\
${PROJECT_ROOT}/e2_rag_configs:/work/e2_rag_configs,\
${PROJECT_ROOT}/hf_cache:/work/hf_cache,\
${PROJECT_ROOT}/hf_home:/work/hf_home,\
${PROJECT_ROOT}/hfcache:/work/hfcache,\
${PROJECT_ROOT}/tmp:/work/tmp

export HF_HOME=/work/hf_home
export HF_HUB_CACHE=/work/hf_cache
export TRANSFORMERS_CACHE=/work/hf_cache
export XDG_CACHE_HOME=/work/hf_home
export TMPDIR="/tmp/${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"
export PYTHONUNBUFFERED=1

export UNSLOTH_DISABLE_COMPILATION=1
export TORCHDYNAMO_DISABLE=1
export HF_EVALUATE_OFFLINE=1
export HF_HUB_OFFLINE=1

CONTAINER_IMAGE=${CONTAINER_IMAGE:-${PROJECT_ROOT}/apptainer/images/qa-generation.sif}

echo "Config: ${CFG}"
cat "${PROJECT_ROOT}/e2_rag_configs/${CFG}"

apptainer exec --nv "${CONTAINER_IMAGE}" \
  python /work/scripts/rag_baseline.py --config "/work/e2_rag_configs/${CFG}"
