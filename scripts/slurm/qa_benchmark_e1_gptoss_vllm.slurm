#!/bin/bash
#SBATCH --job-name=e1_gptoss_vllm
#SBATCH --output=logs/e1_gptoss_vllm_%j.out
#SBATCH --error=logs/e1_gptoss_vllm_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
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
mkdir -p ${PROJECT_ROOT}/benchmark_results/e1_baselines/gpt-oss-20b

export APPTAINER_BINDPATH=${PROJECT_ROOT}/scripts:/work/scripts,\
${PROJECT_ROOT}/data:/work/data,\
${PROJECT_ROOT}/benchmark_results:/work/benchmark_results,\
${PROJECT_ROOT}/hf_cache:/work/hf_cache,\
${PROJECT_ROOT}/hf_home:/work/hf_home,\
${PROJECT_ROOT}/hfcache:/work/hfcache,\
${PROJECT_ROOT}/tmp:/work/tmp,\
${PROJECT_ROOT}/logs:${PROJECT_ROOT}/logs

CONTAINER_IMAGE=${CONTAINER_IMAGE:-${PROJECT_ROOT}/apptainer/images/qa-generation.sif}
BENCHMARK_FILE=${BENCHMARK_FILE:-/work/data/FT_ready_v2_v4/qa_benchmark.jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-/work/benchmark_results/e1_baselines/gpt-oss-20b}
PORT=${PORT:-8012}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-1024}
CONCURRENCY=${CONCURRENCY:-16}
MAX_ITEMS_ARG=${MAX_ITEMS:+--max_items ${MAX_ITEMS}}

echo "BENCHMARK_FILE: ${BENCHMARK_FILE}"
echo "MAX_ITEMS: ${MAX_ITEMS:-all}"
echo "MAX_NEW_TOKENS: ${MAX_NEW_TOKENS}"
echo "CONCURRENCY: ${CONCURRENCY}"
echo "PORT: ${PORT}"

apptainer exec --nv \
    --env HF_HOME=/work/hf_home \
    --env HF_HUB_CACHE=/work/hf_cache \
    --env TRANSFORMERS_CACHE=/work/hf_cache \
    --env XDG_CACHE_HOME=/work/hf_home \
    --env TMPDIR=/work/tmp \
    "${CONTAINER_IMAGE}" \
    python /work/scripts/benchmark_qa_vllm.py \
    --model unsloth/gpt-oss-20b \
    --served_name gptoss-e1 \
    --benchmark_file "${BENCHMARK_FILE}" \
    --output_dir "${OUTPUT_DIR}" \
    --include_metadata \
    --max_new_tokens "${MAX_NEW_TOKENS}" \
    --concurrency "${CONCURRENCY}" \
    --port "${PORT}" \
    --log_dir ${PROJECT_ROOT}/logs \
    ${MAX_ITEMS_ARG}
