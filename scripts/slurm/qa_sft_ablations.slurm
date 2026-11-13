#!/bin/bash
#SBATCH --job-name=qa_sft_ablations
#SBATCH --output=logs/qa_sft_ablations_%A_%a.out
#SBATCH --error=logs/qa_sft_ablations_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --gres=gpu:ada:2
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
JOBS_FILE=${JOBS_FILE:-/work/data/train_jobs_ablations.jsonl}
HOST_JOBS_FILE=${HOST_JOBS_FILE:-${PROJECT_ROOT}/data/train_jobs_ablations.jsonl}
EXPERIMENT_INDEX=${EXPERIMENT_INDEX:-/work/experiment_indexes/train_runs.csv}

echo "[ablation] Task ${SLURM_ARRAY_TASK_ID} / array ${SLURM_ARRAY_JOB_ID}"
echo "[ablation] Jobs file: ${JOBS_FILE}"
echo "[ablation] Experiment index: ${EXPERIMENT_INDEX}"

TASK_LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${HOST_JOBS_FILE}")
if echo "${TASK_LINE}" | grep -q '"load_in_8bit"[[:space:]]*:[[:space:]]*true'; then
  export UNSLOTH_COMPILE_DISABLE=1
  echo "[ablation] load_in_8bit=true for task ${SLURM_ARRAY_TASK_ID} -> UNSLOTH_COMPILE_DISABLE=1 (shell-level, pre-torchrun)"
else
  echo "[ablation] load_in_8bit=false for task ${SLURM_ARRAY_TASK_ID} -> leaving UNSLOTH_COMPILE_DISABLE unset"
fi

if echo "${TASK_LINE}" | grep -q '"model_name"[[:space:]]*:[[:space:]]*"unsloth/Phi-4-mini-instruct"'; then
  NPROC_PER_NODE=1
  echo "[ablation] Phi-4-mini task ${SLURM_ARRAY_TASK_ID} -> nproc_per_node=1 (DDP-unsound LongRopeRotaryEmbedding, see comment above)"
else
  NPROC_PER_NODE=2
fi

apptainer exec --nv "${CONTAINER_IMAGE}" \
  torchrun --standalone --nproc_per_node=${NPROC_PER_NODE} /work/scripts/ft_qa_sft.py \
  --jobs_file "${JOBS_FILE}" \
  --task_index "${SLURM_ARRAY_TASK_ID}" \
  --experiment_index "${EXPERIMENT_INDEX}"
