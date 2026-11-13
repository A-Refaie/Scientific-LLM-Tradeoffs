#!/bin/bash
#SBATCH --job-name=qa_sft_large
#SBATCH --output=logs/qa_sft_large_%A_%a.out
#SBATCH --error=logs/qa_sft_large_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --gres=gpu:4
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
export TMPDIR=/work/tmp
export PYTHONUNBUFFERED=1

CONTAINER_IMAGE=${CONTAINER_IMAGE:-${PROJECT_ROOT}/apptainer/images/qa-generation.sif}
JOBS_FILE=${JOBS_FILE:-/work/data/train_jobs_large_models.jsonl}
EXPERIMENT_INDEX=${EXPERIMENT_INDEX:-/work/experiment_indexes/train_runs.csv}
LAUNCH_MODE=${LAUNCH_MODE:-fsdp}
NUM_GPUS=${NUM_GPUS:-4}
RUN_NAME=${RUN_NAME:-}
RESUME_FROM_CHECKPOINT=${RESUME_FROM_CHECKPOINT:-}

EXTRA_ARGS=()
if [ -n "$RUN_NAME" ]; then
    EXTRA_ARGS+=(--run_name "$RUN_NAME")
fi
if [ -n "$RESUME_FROM_CHECKPOINT" ]; then
    EXTRA_ARGS+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi

if [ "$LAUNCH_MODE" = "qlora" ]; then
    apptainer exec --nv "${CONTAINER_IMAGE}" \
      python /work/scripts/ft_qa_sft_large.py \
      --jobs_file "${JOBS_FILE}" \
      --task_index "${SLURM_ARRAY_TASK_ID}" \
      --experiment_index "${EXPERIMENT_INDEX}" \
      "${EXTRA_ARGS[@]}"
else
    apptainer exec --nv "${CONTAINER_IMAGE}" \
      accelerate launch \
        --config_file /work/scripts/fsdp_config.yaml \
        --num_processes "${NUM_GPUS}" \
      /work/scripts/ft_qa_sft_large.py \
      --jobs_file "${JOBS_FILE}" \
      --task_index "${SLURM_ARRAY_TASK_ID}" \
      --experiment_index "${EXPERIMENT_INDEX}" \
      "${EXTRA_ARGS[@]}"
fi
