#!/bin/bash
#SBATCH --job-name=qa_sft_array_2gpu
#SBATCH --output=logs/qa_sft_%A_%a.out
#SBATCH --error=logs/qa_sft_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --gres=gpu:ada:2
#SBATCH --array=0-3


# Release copy. Original comments were removed; cluster-specific paths are replaced by
# ${PROJECT_ROOT}; mail and partition directives were removed. Before submitting, export
# PROJECT_ROOT (your project directory on the cluster) and add the #SBATCH --partition
# (and, if your cluster needs it, --account) line for your site. See REPRODUCE.md.
: "${PROJECT_ROOT:?export PROJECT_ROOT before submitting}"
set -euo pipefail

mkdir -p ${PROJECT_ROOT}/logs
mkdir -p ${PROJECT_ROOT}/apptainercache
mkdir -p ${PROJECT_ROOT}/hfcache
mkdir -p ${PROJECT_ROOT}/hfhome
mkdir -p ${PROJECT_ROOT}/tmp
mkdir -p ${PROJECT_ROOT}/models
mkdir -p ${PROJECT_ROOT}/experiment_indexes

export APPTAINER_CACHEDIR=${PROJECT_ROOT}/apptainercache
export APPTAINER_BINDPATH=${PROJECT_ROOT}/scripts:/work/scripts,\
${PROJECT_ROOT}/data:/work/data,\
${PROJECT_ROOT}/models:/work/models,\
${PROJECT_ROOT}/experiment_indexes:/work/experiment_indexes,\
${PROJECT_ROOT}/hfcache:/work/hfcache,\
${PROJECT_ROOT}/hfhome:/work/hfhome,\
${PROJECT_ROOT}/tmp:/work/tmp

export HF_HOME=/work/hfhome
export HF_HUB_CACHE=/work/hfcache
export TRANSFORMERS_CACHE=/work/hfcache
export XDG_CACHE_HOME=/work/hfhome
export TMPDIR="/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "${TMPDIR}"
export PYTHONUNBUFFERED=1

CONTAINER_IMAGE=${CONTAINER_IMAGE:-${PROJECT_ROOT}/apptainer/images/qa-generation.sif}
JOBS_FILE=${JOBS_FILE:-/work/data/train_jobs_1.jsonl}

apptainer exec --nv "${CONTAINER_IMAGE}" \
  torchrun --standalone --nproc_per_node=2 /work/scripts/ft_qa_sft.py \
  --jobs_file "${JOBS_FILE}" \
  --task_index "${SLURM_ARRAY_TASK_ID}"
