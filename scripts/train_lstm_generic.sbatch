#!/bin/bash
# Generic SBATCH for LSTM training: request a generic GPU so scheduler can pick an available GPU type.
# Override partition with: sbatch --partition=rtx3080 scripts/train_lstm_generic.sbatch

#SBATCH --job-name=ecg-lstm-gpu
#SBATCH --gres=gpu:1             # generic GPU request
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/hpc/iwi5/iwi5358h/ECG_project/logs/%x_%j.out
#SBATCH --error=/home/hpc/iwi5/iwi5358h/ECG_project/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=aashu.a.chawda@fau.de

WORK_DIR=/home/hpc/iwi5/iwi5358h/ECG_project
mkdir -p "${WORK_DIR}/logs"

PYTHON_BIN=/home/hpc/iwi5/iwi5358h/miniconda3/envs/ecg/bin/python
TRAIN_SCRIPT=/home/hpc/iwi5/iwi5358h/ECG_project/train_lstm_decoder.py

cd "${WORK_DIR}"

echo "SLURM_JOB_ID=$SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "Using python: ${PYTHON_BIN}"
${PYTHON_BIN} -V || true
nvidia-smi || true

srun --mpi=none ${PYTHON_BIN} ${TRAIN_SCRIPT}
