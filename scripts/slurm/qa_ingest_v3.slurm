#!/bin/bash
#SBATCH --job-name=qa_ingest_v3
#SBATCH --output=logs/qa_ingest_v3_%j.out
#SBATCH --error=logs/qa_ingest_v3_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00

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

export SDK_CONFIG=/work/scripts/vllm_server_config.yaml
export COMBINE_CONFIG=/work/scripts/vllm_server_config.yaml
export OUTPUT_ROOT=/work/data/Synthetic_data_v3
export STAGE=ingest

cd ${PROJECT_ROOT}

apptainer exec ${PROJECT_ROOT}/apptainer/images/qa-generation.sif \
python /work/scripts/qa_generation_three_stage_v3.py
