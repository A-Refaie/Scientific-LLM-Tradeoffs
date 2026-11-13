#!/bin/bash
#SBATCH --job-name=qa_chunk_v3
#SBATCH --output=logs/qa_chunk_v3_%j.out
#SBATCH --error=logs/qa_chunk_v3_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00

# Release copy. Original comments were removed; cluster-specific paths are replaced by
# ${PROJECT_ROOT}; mail and partition directives were removed. Before submitting, export
# PROJECT_ROOT (your project directory on the cluster) and add the #SBATCH --partition
# (and, if your cluster needs it, --account) line for your site. See REPRODUCE.md.
: "${PROJECT_ROOT:?export PROJECT_ROOT before submitting}"
set -euo pipefail
set -x

mkdir -p ${PROJECT_ROOT}/logs
mkdir -p ${PROJECT_ROOT}/data/Synthetic_data_v3/output/chunks
mkdir -p ${PROJECT_ROOT}/data/Synthetic_data_v3/generated
mkdir -p ${PROJECT_ROOT}/data/Synthetic_data_v3/cleaned
mkdir -p ${PROJECT_ROOT}/data/Synthetic_data_v3/final
mkdir -p ${PROJECT_ROOT}/apptainer/cache
mkdir -p ${PROJECT_ROOT}/hf_cache
mkdir -p ${PROJECT_ROOT}/hf_home
mkdir -p ${PROJECT_ROOT}/tmp

export APPTAINER_CACHEDIR=${PROJECT_ROOT}/apptainer/cache
export APPTAINER_BINDPATH="${PROJECT_ROOT}/scripts:/work/scripts,${PROJECT_ROOT}/data:/work/data,${PROJECT_ROOT}/hf_cache:/work/hf_cache,${PROJECT_ROOT}/hf_home:/work/hf_home,${PROJECT_ROOT}/tmp:/work/tmp"

export HF_HOME=/work/hf_home
export HF_HUB_CACHE=/work/hf_cache
export TRANSFORMERS_CACHE=/work/hf_cache
export XDG_CACHE_HOME=/work/hf_home
export TMPDIR=/work/tmp

unset VLLM_PORT
unset VLLM_HOST_IP

export SDK_CONFIG=/work/scripts/config_v3.yaml
export COMBINE_CONFIG=/work/scripts/config_combine_v3.yaml
export OUTPUT_ROOT=/work/data/Synthetic_data_v3
export STAGE=chunk
export API_PORT=8000
export API_HOST=127.0.0.1
export MODEL_NAME=unsloth/Phi-4-mini-instruct
export CHUNKER_MODEL_NAME=unsloth/Phi-4-mini-instruct
export GLOBAL_MAX_SEQ_LEN=64000
export CHUNKER_MAX_SEQ_LENGTH=64000
export CHUNK_MAX_GENERATION_TOKENS=10000
export CHUNK_OVERLAP=1000
export VLLM_LOG_DIR=${PROJECT_ROOT}/logs
export KILL_STALE_VLLM=0

cd ${PROJECT_ROOT}

apptainer exec --nv ${PROJECT_ROOT}/apptainer/images/qa-generation.sif \
python /work/scripts/qa_generation_three_stage_v3.py
