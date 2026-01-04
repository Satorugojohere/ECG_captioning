#!/bin/bash
# SBATCH script to create translated PTB-XL dataset (GPU-accelerated if CUDA available)

#SBATCH --job-name=create_ptbxl_inputs_gpu
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --time=04:00:00
#SBATCH --output=/home/hpc/iwi5/iwi5358h/ECG_project/logs/%x_%j.out
#SBATCH --error=/home/hpc/iwi5/iwi5358h/ECG_project/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=aashu.a.chawda@fau.de

# Notes:
# - Attempts to use GPU for translation if CUDA PyTorch available; falls back to CPU otherwise.
# - Uses configs/config_create_input_files_en.ini (translate + abbreviation → data_h5_en/)

set -euo pipefail

WORK_DIR=/home/hpc/iwi5/iwi5358h/ECG_project
PYTHON=/home/hpc/iwi5/iwi5358h/miniconda3/envs/ecg/bin/python

mkdir -p "${WORK_DIR}/logs"
cd "${WORK_DIR}"

echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "Using python: ${PYTHON}"
${PYTHON} -V
nvidia-smi || true

# Report CUDA availability
${PYTHON} - <<'PY'
import torch
print('[INFO] torch version:', getattr(torch, '__version__', 'unknown'))
print('[INFO] CUDA available:', torch.cuda.is_available())
print('[INFO] CUDA version:', getattr(torch.version, 'cuda', None))
if torch.cuda.is_available():
    print('[INFO] GPU name:', torch.cuda.get_device_name(0))
else:
    print('[WARN] CUDA not available: translation will run on CPU.')
PY

# Config to use (translated + abbr-expanded)
CONFIG_FILE="configs/config_create_input_files_en.ini"
if [ ! -f "${CONFIG_FILE}" ]; then
  echo "[ERROR] Config not found: ${CONFIG_FILE}" >&2
  exit 1
fi

# Extract ecg_folder and output_folder from config
ECG_FOLDER=$(awk -F'=' '/^ecg_folder/ {gsub(/[ \r\t]/, "", $2); print $2}' "${CONFIG_FILE}")
OUTPUT_FOLDER=$(awk -F'=' '/^output_folder/ {gsub(/[ \r\t]/, "", $2); print $2}' "${CONFIG_FILE}")

if [ -z "${ECG_FOLDER}" ] || [ -z "${OUTPUT_FOLDER}" ]; then
  echo "[ERROR] Failed to parse ecg_folder or output_folder from ${CONFIG_FILE}" >&2
  exit 2
fi

# Basic path checks
if [ ! -f "${ECG_FOLDER}/ptbxl_database.csv" ]; then
  echo "[ERROR] Could not find ptbxl_database.csv under ${ECG_FOLDER}" >&2
  echo "        Please verify ecg_folder in ${CONFIG_FILE}" >&2
  exit 3
fi
if [ -d "${OUTPUT_FOLDER}" ] && [ "$(ls -A "${OUTPUT_FOLDER}" 2>/dev/null | wc -l)" -gt 0 ]; then
  echo "[ERROR] Output folder exists and is not empty: ${OUTPUT_FOLDER}" >&2
  echo "        Choose a fresh folder to avoid HDF5 dataset creation errors." >&2
  exit 4
fi

# Pre-warm EasyNMT weights, prefer GPU if available
${PYTHON} - <<'PY'
import torch
from EasyNMT import EasyNMT
use_cuda = torch.cuda.is_available()
print('[INFO] Pre-warming EasyNMT opus-mt model... (cuda:', use_cuda, ')')
model = EasyNMT('opus-mt')
# EasyNMT auto-selects device if possible; this call downloads weights on first use
_ = model.translate('Sinusrhythmus und Vorhofflimmern.', target_lang='en', source_lang='de')
print('[INFO] Translation model ready.')
PY

# Run dataset creation with explicit config (use srun for proper job step)
srun --mpi=none ${PYTHON} create_input_files.py --config "${CONFIG_FILE}"

# List results
if [ -d "${OUTPUT_FOLDER}" ]; then
  echo "[INFO] Created files in ${OUTPUT_FOLDER}:";
  ls -lh "${OUTPUT_FOLDER}" | head -20
fi

echo "[INFO] Job finished at $(date)"
