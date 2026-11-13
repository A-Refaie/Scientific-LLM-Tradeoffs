#!/bin/bash
#SBATCH --job-name=qa_generate_v4
#SBATCH --output=logs/qa_generate_v4_%A_%a.out
#SBATCH --error=logs/qa_generate_v4_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4-00:00:00
#SBATCH --gres=gpu:2
#SBATCH --array=0-9


# Release copy. Original comments were removed; cluster-specific paths are replaced by
# ${PROJECT_ROOT}; mail and partition directives were removed. Before submitting, export
# PROJECT_ROOT (your project directory on the cluster) and add the #SBATCH --partition
# (and, if your cluster needs it, --account) line for your site. See REPRODUCE.md.
: "${PROJECT_ROOT:?export PROJECT_ROOT before submitting}"
set -euo pipefail
set -x

mkdir -p ${PROJECT_ROOT}/logs
mkdir -p ${PROJECT_ROOT}/data/Synthetic_data_v2_v4/output/chunks
mkdir -p ${PROJECT_ROOT}/data/Synthetic_data_v2_v4/generated
mkdir -p ${PROJECT_ROOT}/data/Synthetic_data_v2_v4/cleaned
mkdir -p ${PROJECT_ROOT}/data/Synthetic_data_v2_v4/final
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

export SDK_CONFIG=/work/scripts/synthetic_data_kit_config_v4.yaml
export COMBINE_CONFIG=/work/scripts/synthetic_data_kit_config_v4.yaml
export OUTPUT_ROOT=/work/data/Synthetic_data_v2_v4
export STAGE=generate
export NUM_PAIRS_PER_CHUNK=10

export NUM_BLOCKS=10
export BLOCK_INDEX=${SLURM_ARRAY_TASK_ID}

export API_PORT=$((8000 + SLURM_ARRAY_TASK_ID))
export API_HOST=127.0.0.1
export MODEL_NAME=unsloth/Phi-4-mini-instruct
export CHUNKER_MODEL_NAME=unsloth/Phi-4-mini-instruct
export TENSOR_PARALLEL_SIZE=2
export GLOBAL_MAX_SEQ_LEN=128000
export CHUNKER_MAX_SEQ_LENGTH=64000
export CHUNK_MAX_GENERATION_TOKENS=10000
export CHUNK_OVERLAP=64
export MAX_MODEL_LEN=64000
export MAX_NUM_SEQS=8
export MAX_NUM_BATCHED_TOKENS=128000
export GPU_MEMORY_UTILIZATION=0.85
export VLLM_LOG_DIR=${PROJECT_ROOT}/logs
export KILL_STALE_VLLM=0

cd ${PROJECT_ROOT}

apptainer exec --nv ${PROJECT_ROOT}/apptainer/images/qa-generation.sif \
python /work/scripts/qa_generation_three_stage_v2.py
