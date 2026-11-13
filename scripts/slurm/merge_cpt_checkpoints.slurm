#!/bin/bash
#SBATCH --job-name=merge_cpt_checkpoints
#SBATCH --output=logs/merge_cpt_%A_%a.out
#SBATCH --error=logs/merge_cpt_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --gres=gpu:ada:1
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

export APPTAINER_CACHEDIR=${PROJECT_ROOT}/apptainercache
export APPTAINER_BINDPATH=${PROJECT_ROOT}/scripts:/work/scripts,\
${PROJECT_ROOT}/data:/work/data,\
${PROJECT_ROOT}/models:/work/models,\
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

case "${SLURM_ARRAY_TASK_ID}" in
  0) RUN_NAME="cpt__CPT_ready_v2_6787267__qwen25_7b_cpt"; MERGED_NAME="cpt_merged__qwen25_7b" ;;
  1) RUN_NAME="cpt__CPT_ready_v2_6787267__qwen25_3b_cpt"; MERGED_NAME="cpt_merged__qwen25_3b" ;;
  *) echo "Unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"; exit 1 ;;
esac

RUN_DIR_HOST="${PROJECT_ROOT}/models/${RUN_NAME}"
SUMMARY_HOST="${RUN_DIR_HOST}/train_summary.json"
if [ ! -f "${SUMMARY_HOST}" ]; then
  echo "Missing ${SUMMARY_HOST} -- has the CPT-alone run for task ${SLURM_ARRAY_TASK_ID} completed?"
  exit 1
fi

BEST_CHECKPOINT_WORK=$(grep -oP '"best_model_checkpoint":\s*"\K[^"]+' "${SUMMARY_HOST}" | head -1)
if [ -z "${BEST_CHECKPOINT_WORK}" ]; then
  echo "[merge_cpt] best_model_checkpoint is null/missing in ${SUMMARY_HOST}, falling back to output_dir"
  BEST_CHECKPOINT_WORK=$(grep -oP '"output_dir":\s*"\K[^"]+' "${SUMMARY_HOST}" | head -1)
fi
if [ -z "${BEST_CHECKPOINT_WORK}" ]; then
  echo "train_summary.json for ${RUN_NAME} has no usable checkpoint path"
  exit 1
fi

echo "[merge_cpt] Task ${SLURM_ARRAY_TASK_ID}: merging ${BEST_CHECKPOINT_WORK} -> /work/models/${MERGED_NAME}"

apptainer exec --nv "${CONTAINER_IMAGE}" \
  python /work/scripts/merge_lora_checkpoint.py \
  --checkpoint "${BEST_CHECKPOINT_WORK}" \
  --output_dir "/work/models/${MERGED_NAME}"
