#!/bin/bash
#SBATCH --job-name=e2_llm_judge
#SBATCH --output=logs/e2_llm_judge_%j.out
#SBATCH --error=logs/e2_llm_judge_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --gres=gpu:ada:1


# Release copy. Original comments were removed; cluster-specific paths are replaced by
# ${PROJECT_ROOT}; mail and partition directives were removed. Before submitting, export
# PROJECT_ROOT (your project directory on the cluster) and add the #SBATCH --partition
# (and, if your cluster needs it, --account) line for your site. See REPRODUCE.md.
: "${PROJECT_ROOT:?export PROJECT_ROOT before submitting}"
set -euo pipefail

mkdir -p ${PROJECT_ROOT}/logs
mkdir -p ${PROJECT_ROOT}/hf_cache
mkdir -p ${PROJECT_ROOT}/hf_home
mkdir -p ${PROJECT_ROOT}/tmp
mkdir -p ${PROJECT_ROOT}/e2_rag_configs

export APPTAINER_BINDPATH=${PROJECT_ROOT}/scripts:/work/scripts,\
${PROJECT_ROOT}/e2_rag_configs:/work/e2_rag_configs,\
${PROJECT_ROOT}/benchmark_results:/work/benchmark_results,\
${PROJECT_ROOT}/hf_cache:/work/hf_cache,\
${PROJECT_ROOT}/hf_home:/work/hf_home,\
${PROJECT_ROOT}/tmp:/work/tmp,\
${PROJECT_ROOT}/logs:${PROJECT_ROOT}/logs

CONTAINER_IMAGE=${CONTAINER_IMAGE:-${PROJECT_ROOT}/apptainer/images/qa-generation.sif}

PAIRS_CSV=${PAIRS_CSV:-/work/e2_rag_configs/judge_manifest_e2.csv}
JUDGES=${JUDGES:-deepseek,mistral,gptoss}
ITEMS_PER_FILE=${ITEMS_PER_FILE:-200}
REPLICATES=${REPLICATES:-3}
CONCURRENCY=${CONCURRENCY:-16}
FORCE=${FORCE:-0}
PROMPT_VARIANT=${PROMPT_VARIANT:-default}
PORT=${PORT:-8020}

echo "PAIRS_CSV      : ${PAIRS_CSV}"
echo "JUDGES          : ${JUDGES}"
echo "ITEMS_PER_FILE  : ${ITEMS_PER_FILE}"
echo "REPLICATES      : ${REPLICATES}"
echo "FORCE           : ${FORCE}"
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
    --pairs_csv "${PAIRS_CSV}" \
    --judges "${JUDGES}" \
    --items_per_file "${ITEMS_PER_FILE}" \
    --replicates "${REPLICATES}" \
    --concurrency "${CONCURRENCY}" \
    --log_dir ${PROJECT_ROOT}/logs \
    --prompt_variant "${PROMPT_VARIANT}" \
    --port "${PORT}" \
    ${FORCE_FLAG}
