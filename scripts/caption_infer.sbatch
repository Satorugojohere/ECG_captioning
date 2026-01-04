#!/bin/bash
# SLURM batch script for caption inference (Transformer/LSTM) on GPU nodes
# NOTE: Do NOT set --mem for GPU jobs on this cluster. Pass partition/GPU at submit time.

#SBATCH --job-name=ecg-captions
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --output=/home/hpc/iwi5/iwi5358h/ECG_project/logs/%x_%j.out
#SBATCH --error=/home/hpc/iwi5/iwi5358h/ECG_project/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=aashu.a.chawda@fau.de

set -euo pipefail

WORK_DIR=/home/hpc/iwi5/iwi5358h/ECG_project
PYTHON=/home/hpc/iwi5/iwi5358h/miniconda3/envs/ecg/bin/python

mkdir -p "${WORK_DIR}/logs"
cd "${WORK_DIR}"

echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}" 
${PYTHON} -V || true
nvidia-smi || true

# Run captioning (caption.py auto-selects best checkpoints when configured as 'auto')
srun --mpi=none ${PYTHON} caption.py
