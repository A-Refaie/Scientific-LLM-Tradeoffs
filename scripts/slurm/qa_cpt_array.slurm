#!/bin/bash
#SBATCH --job-name=qa_cpt_array
#SBATCH --output=logs/qa_cpt_%A_%a.out
#SBATCH --error=logs/qa_cpt_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --gres=gpu:ada:2
#SBATCH --array=0-1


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
export TMPDIR="/tmp/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "${TMPDIR}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1

CONTAINER_IMAGE=${CONTAINER_IMAGE:-${PROJECT_ROOT}/apptainer/images/qa-generation.sif}
JOBS_FILE=${JOBS_FILE:-/work/data/train_jobs_cpt.jsonl}
HOST_JOBS_FILE=${HOST_JOBS_FILE:-${PROJECT_ROOT}/data/train_jobs_cpt.jsonl}
EXPERIMENT_INDEX=${EXPERIMENT_INDEX:-/work/experiment_indexes/train_runs.csv}

echo "[cpt] Task ${SLURM_ARRAY_TASK_ID} / array ${SLURM_ARRAY_JOB_ID}"
echo "[cpt] Jobs file: ${JOBS_FILE}"

TASK_LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${HOST_JOBS_FILE}")
if echo "${TASK_LINE}" | grep -q '"load_in_8bit"[[:space:]]*:[[:space:]]*true'; then
  export UNSLOTH_COMPILE_DISABLE=1
  echo "[cpt] load_in_8bit=true for task ${SLURM_ARRAY_TASK_ID} -> UNSLOTH_COMPILE_DISABLE=1 (shell-level, pre-torchrun)"
else
  echo "[cpt] load_in_8bit=false for task ${SLURM_ARRAY_TASK_ID} -> leaving UNSLOTH_COMPILE_DISABLE unset"
fi

apptainer exec --nv "${CONTAINER_IMAGE}" \
  torchrun --standalone --nproc_per_node=2 /work/scripts/ft_qa_cpt.py \
  --jobs_file "${JOBS_FILE}" \
  --task_index "${SLURM_ARRAY_TASK_ID}" \
  --experiment_index "${EXPERIMENT_INDEX}"
