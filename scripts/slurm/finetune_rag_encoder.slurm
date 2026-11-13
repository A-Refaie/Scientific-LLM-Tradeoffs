#!/bin/bash
#SBATCH --job-name=e2_encoder_ft
#SBATCH --output=logs/e2_encoder_ft_%j.out
#SBATCH --error=logs/e2_encoder_ft_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=8:00:00


# Release copy. Original comments were removed; cluster-specific paths are replaced by
# ${PROJECT_ROOT}; mail and partition directives were removed. Before submitting, export
# PROJECT_ROOT (your project directory on the cluster) and add the #SBATCH --partition
# (and, if your cluster needs it, --account) line for your site. See REPRODUCE.md.
: "${PROJECT_ROOT:?export PROJECT_ROOT before submitting}"
set -euo pipefail

mkdir -p ${PROJECT_ROOT}/logs
mkdir -p ${PROJECT_ROOT}/data/rag_encoder_pairs
mkdir -p ${PROJECT_ROOT}/data/rag_encoder_finetuned_v1
mkdir -p ${PROJECT_ROOT}/data/rag_index_v4_finetuned

export APPTAINER_BINDPATH=${PROJECT_ROOT}/scripts:/work/scripts,\
${PROJECT_ROOT}/data:/work/data,\
${PROJECT_ROOT}/hf_cache:/work/hf_cache,\
${PROJECT_ROOT}/hf_home:/work/hf_home,\
${PROJECT_ROOT}/tmp:/work/tmp

export HF_HOME=/work/hf_home
export HF_HUB_CACHE=/work/hf_cache
export TRANSFORMERS_CACHE=/work/hf_cache
export XDG_CACHE_HOME=/work/hf_home
export TMPDIR="/tmp/${SLURM_JOB_ID}"
mkdir -p "${TMPDIR}"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1

CONTAINER_IMAGE=${CONTAINER_IMAGE:-${PROJECT_ROOT}/apptainer/images/qa-generation.sif}

echo "=== Step 1: build (question, positive_passage) supervision pairs ==="
apptainer exec "${CONTAINER_IMAGE}" python /work/scripts/build_rag_encoder_pairs.py \
  --qa_file /work/data/FT_ready_v2_v4/qa_train.jsonl \
  --chunk_meta /work/data/rag_index_v4/chunk_meta.jsonl \
  --output_file /work/data/rag_encoder_pairs/train_pairs.jsonl

apptainer exec "${CONTAINER_IMAGE}" python /work/scripts/build_rag_encoder_pairs.py \
  --qa_file /work/data/FT_ready_v2_v4/qa_val.jsonl \
  --chunk_meta /work/data/rag_index_v4/chunk_meta.jsonl \
  --output_file /work/data/rag_encoder_pairs/val_pairs.jsonl

echo "=== Step 2: contrastive fine-tune ==="
apptainer exec "${CONTAINER_IMAGE}" python /work/scripts/finetune_rag_encoder.py \
  --train_pairs /work/data/rag_encoder_pairs/train_pairs.jsonl \
  --output_dir /work/data/rag_encoder_finetuned_v1 \
  --epochs 3 \
  --batch_size 64 \
  --lr 2e-5

echo "=== Step 3: rebuild passage index with the fine-tuned encoder ==="
apptainer exec "${CONTAINER_IMAGE}" python /work/scripts/build_rag_index.py \
  --chunks_dir /work/data/Synthetic_data_v2_v4/output/chunks \
  --output_dir /work/data/rag_index_v4_finetuned \
  --embed_model /work/data/rag_encoder_finetuned_v1/final \
  --batch_size 128 \
  --max_length 256 \
  --passage_words 200 \
  --passage_overlap 40

echo "=== Step 4: recall@k check against the held-out benchmark set ==="
apptainer exec "${CONTAINER_IMAGE}" python /work/scripts/check_recall_e2.py \
  --rag_index_dir /work/data/rag_index_v4_finetuned \
  --benchmark_file /work/data/FT_ready_v2_v4/qa_benchmark.jsonl
