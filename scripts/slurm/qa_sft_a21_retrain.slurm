#!/bin/bash
#SBATCH --job-name=qa_sft_a21_retrain
#SBATCH --output=logs/qa_sft_a21_retrain_%A_%a.out
#SBATCH --error=logs/qa_sft_a21_retrain_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --gres=gpu:volta:4
#SBATCH --array=0-1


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
mkdir -p ${PROJECT_ROOT}/models
mkdir -p ${PROJECT_ROOT}/experiment_indexes

export APPTAINER_CACHEDIR=${PROJECT_ROOT}/apptainer/cache
export APPTAINER_BINDPATH=${PROJECT_ROOT}/scripts:/work/scripts,\
${PROJECT_ROOT}/data:/work/data,\
${PROJECT_ROOT}/models:/work/models,\
${PROJECT_ROOT}/experiment_indexes:/work/experiment_indexes,\
${PROJECT_ROOT}/hf_cache:/work/hf_cache,\
${PROJECT_ROOT}/hf_home:/work/hf_home,\
${PROJECT_ROOT}/tmp:/work/tmp

export HF_HOME=/work/hf_home
export HF_HUB_CACHE=/work/hf_cache
export TRANSFORMERS_CACHE=/work/hf_cache
export XDG_CACHE_HOME=/work/hf_home
export TMPDIR="/tmp/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "${TMPDIR}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1

CONTAINER_IMAGE=${CONTAINER_IMAGE:-${PROJECT_ROOT}/apptainer/images/qa-generation.sif}
JOBS_FILE=${JOBS_FILE:-/work/data/train_jobs_a21_retrain.jsonl}
HOST_JOBS_FILE=${HOST_JOBS_FILE:-${PROJECT_ROOT}/data/train_jobs_a21_retrain.jsonl}
EXPERIMENT_INDEX=${EXPERIMENT_INDEX:-/work/experiment_indexes/train_runs.csv}

echo "[a21_retrain] Task ${SLURM_ARRAY_TASK_ID} / array ${SLURM_ARRAY_JOB_ID}"
echo "[a21_retrain] Jobs file: ${JOBS_FILE}"
echo "[a21_retrain] Experiment index: ${EXPERIMENT_INDEX}"

apptainer exec --nv "${CONTAINER_IMAGE}" \
  torchrun --standalone --nproc_per_node=4 /work/scripts/ft_qa_sft.py \
  --jobs_file "${JOBS_FILE}" \
  --task_index "${SLURM_ARRAY_TASK_ID}" \
  --experiment_index "${EXPERIMENT_INDEX}"
