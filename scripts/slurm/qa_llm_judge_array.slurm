#!/bin/bash
#SBATCH --job-name=qa_ref_ceiling_judge
#SBATCH --output=logs/qa_ref_ceiling_judge_%A_%a.out
#SBATCH --error=logs/qa_ref_ceiling_judge_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --gres=gpu:ada:1
#SBATCH --array=0-3


# Release copy. Original comments were removed; cluster-specific paths are replaced by
# ${PROJECT_ROOT}; mail and partition directives were removed. Before submitting, export
# PROJECT_ROOT (your project directory on the cluster) and add the #SBATCH --partition
# (and, if your cluster needs it, --account) line for your site. See REPRODUCE.md.
: "${PROJECT_ROOT:?export PROJECT_ROOT before submitting}"
set -euo pipefail

SNAPSHOTS=(6758248 6766915 6787267 v4)
SNAPSHOT=${SNAPSHOTS[$SLURM_ARRAY_TASK_ID]}

echo "Array task ${SLURM_ARRAY_TASK_ID}: snapshot=${SNAPSHOT}"

mkdir -p ${PROJECT_ROOT}/logs
mkdir -p ${PROJECT_ROOT}/hf_cache
mkdir -p ${PROJECT_ROOT}/hf_home
mkdir -p ${PROJECT_ROOT}/tmp
mkdir -p ${PROJECT_ROOT}/llm_judge_inputs

export APPTAINER_BINDPATH=${PROJECT_ROOT}/scripts:/work/scripts,\
${PROJECT_ROOT}/llm_judge_inputs:/work/llm_judge_inputs,\
${PROJECT_ROOT}/hf_cache:/work/hf_cache,\
${PROJECT_ROOT}/hf_home:/work/hf_home,\
${PROJECT_ROOT}/tmp:/work/tmp,\
${PROJECT_ROOT}/logs:${PROJECT_ROOT}/logs

CONTAINER_IMAGE=${CONTAINER_IMAGE:-${PROJECT_ROOT}/apptainer/images/qa-generation.sif}

INPUT_PATH="/work/llm_judge_inputs/reference_ceiling_full/${SNAPSHOT}/generated_responses.csv"
JUDGES=${JUDGES:-deepseek,mistral,gptoss}
REPLICATES=${REPLICATES:-3}
CONCURRENCY=${CONCURRENCY:-16}
FORCE=${FORCE:-0}
PROMPT_VARIANT=${PROMPT_VARIANT:-default}
PORT_BASE=${PORT_BASE:-8010}
PORT=$((PORT_BASE + SLURM_ARRAY_TASK_ID))

echo "INPUT_PATH      : ${INPUT_PATH}"
echo "JUDGES          : ${JUDGES}"
echo "REPLICATES      : ${REPLICATES}"
echo "PROMPT_VARIANT  : ${PROMPT_VARIANT}"
echo "PORT            : ${PORT}"

FORCE_FLAG=""
if [ "${FORCE}" = "1" ]; then
    FORCE_FLAG="--force"
fi

apptainer exec --nv \
    --env HF_HOME=/work/hf_home \
    --env HF_HUB_CACHE=/work/hf_cache \
    --env TRANSFORMERS_CACHE=/work/hf_cache \
    --env XDG_CACHE_HOME=/work/hf_home \
    --env TMPDIR=/work/tmp \
    "${CONTAINER_IMAGE}" \
    python /work/scripts/llm_judge_eval.py \
    --input "${INPUT_PATH}" \
    --judges "${JUDGES}" \
    --replicates "${REPLICATES}" \
    --concurrency "${CONCURRENCY}" \
    --log_dir ${PROJECT_ROOT}/logs \
    --prompt_variant "${PROMPT_VARIANT}" \
    --port "${PORT}" \
    ${FORCE_FLAG}
