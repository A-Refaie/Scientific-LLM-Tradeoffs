#!/bin/bash
#SBATCH --job-name=qa_pair_judge
#SBATCH --output=logs/qa_pair_judge_%A_%a.out
#SBATCH --error=logs/qa_pair_judge_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --gres=gpu:ada:1
#SBATCH --array=0-11


# Release copy. Original comments were removed; cluster-specific paths are replaced by
# ${PROJECT_ROOT}; mail and partition directives were removed. Before submitting, export
# PROJECT_ROOT (your project directory on the cluster) and add the #SBATCH --partition
# (and, if your cluster needs it, --account) line for your site. See REPRODUCE.md.
: "${PROJECT_ROOT:?export PROJECT_ROOT before submitting}"
set -euo pipefail

JUDGE_MODELS=(deepseek mistral gptoss)
SNAPSHOTS=(FT_ready_v2_6758248 FT_ready_v2_6766915 FT_ready_v2_6775865 FT_ready_v2_6787267)

N_SNAPSHOTS=${#SNAPSHOTS[@]}
JUDGE_IDX=$(( SLURM_ARRAY_TASK_ID / N_SNAPSHOTS ))
SNAP_IDX=$(( SLURM_ARRAY_TASK_ID % N_SNAPSHOTS ))
JUDGE_MODEL=${JUDGE_MODELS[$JUDGE_IDX]}
SNAPSHOT=${SNAPSHOTS[$SNAP_IDX]}

echo "Array task ${SLURM_ARRAY_TASK_ID}: judge_model=${JUDGE_MODEL} snapshot=${SNAPSHOT}"

mkdir -p ${PROJECT_ROOT}/logs
mkdir -p ${PROJECT_ROOT}/hf_cache
mkdir -p ${PROJECT_ROOT}/hf_home

export TMPDIR="/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "${TMPDIR}"

export APPTAINER_BINDPATH=${PROJECT_ROOT}/scripts:/work/scripts,\
${PROJECT_ROOT}/data/qa_pair_judge_inputs:/work/qa_pair_judge_inputs,\
${PROJECT_ROOT}/hf_cache:/work/hf_cache,\
${PROJECT_ROOT}/hf_home:/work/hf_home,\
${PROJECT_ROOT}/qa_pair_judge_results:/work/qa_pair_judge_results,\
"${TMPDIR}":/work/tmp

CONTAINER_IMAGE=${CONTAINER_IMAGE:-${PROJECT_ROOT}/apptainer/images/qa-generation.sif}

REPLICATES=${REPLICATES:-3}
MAX_PAIRS_PER_CALL=${MAX_PAIRS_PER_CALL:-8}
MAX_CHUNK_WORDS=${MAX_CHUNK_WORDS:-6000}
CONCURRENCY=${CONCURRENCY:-8}
MAX_CHUNK_BATCHES=${MAX_CHUNK_BATCHES:-}
SAMPLE_SEED=${SAMPLE_SEED:-42}
NUM_SHARDS=${NUM_SHARDS:-1}
SHARD_INDEX=${SHARD_INDEX:-0}
PORT=${PORT:-$((8020 + SLURM_ARRAY_TASK_ID))}

MAX_CHUNK_BATCHES_ARG=""
if [ -n "${MAX_CHUNK_BATCHES}" ]; then
    MAX_CHUNK_BATCHES_ARG="--max_chunk_batches ${MAX_CHUNK_BATCHES} --sample_seed ${SAMPLE_SEED}"
fi

mkdir -p ${PROJECT_ROOT}/qa_pair_judge_results

apptainer exec --nv \
    --env HF_HOME=/work/hf_home \
    --env HF_HUB_CACHE=/work/hf_cache \
    --env TRANSFORMERS_CACHE=/work/hf_cache \
    --env XDG_CACHE_HOME=/work/hf_home \
    --env TMPDIR=/work/tmp \
    "${CONTAINER_IMAGE}" \
    python /work/scripts/qa_pair_judge_hpc.py \
    --raw_output_dir "/work/qa_pair_judge_inputs/${SNAPSHOT}/output" \
    --articles_manifest "/work/qa_pair_judge_inputs/${SNAPSHOT}/articles_manifest.jsonl" \
    --snapshot_name "${SNAPSHOT}" \
    --judge_model "${JUDGE_MODEL}" \
    --replicates "${REPLICATES}" \
    --max_pairs_per_call "${MAX_PAIRS_PER_CALL}" \
    --max_chunk_words "${MAX_CHUNK_WORDS}" \
    --concurrency "${CONCURRENCY}" \
    --num_shards "${NUM_SHARDS}" \
    --shard_index "${SHARD_INDEX}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --out_dir /work/qa_pair_judge_results \
    --log_dir ${PROJECT_ROOT}/logs \
    ${MAX_CHUNK_BATCHES_ARG}
