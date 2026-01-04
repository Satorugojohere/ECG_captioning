#!/bin/bash
# SBATCH script to create translated PTB-XL dataset (CPU-only)

#SBATCH --job-name=create_ptbxl_inputs
#SBATCH --partition=a100            # GPU partition required by cluster policy
#SBATCH --gres=gpu:a100:1           # Strict GRES requirement (request 1 GPU)
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --time=02:00:00             # Reduced time (adjust if needed)
#SBATCH --output=/home/hpc/iwi5/iwi5358h/ECG_project/logs/%x_%j.out
#SBATCH --error=/home/hpc/iwi5/iwi5358h/ECG_project/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=aashu.a.chawda@fau.de

# Notes:
# - No GPUs requested (pure CPU data prep). Add partition if needed: #SBATCH --partition=<cpu-partition>
# - Uses configs/config_create_input_files_en.ini (translate + abbreviation → data_h5_en/)

set -euo pipefail
set -x  # debug: echo commands
# IMPORTANT: Removed --mem because cluster disallows --mem on GPU jobs.

WORK_DIR=/home/hpc/iwi5/iwi5358h/ECG_project
PYTHON=/home/hpc/iwi5/iwi5358h/miniconda3/envs/ecg/bin/python

mkdir -p "${WORK_DIR}/logs"
cd "${WORK_DIR}"

echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "Host: $(hostname)"
echo "Using python: ${PYTHON}"
${PYTHON} -V
export PYTHONUNBUFFERED=1
export TRANSFORMERS_OFFLINE=0
export HF_HUB_DISABLE_SYMLINKS_WARNING=1

# Config to use (translated + abbr-expanded)
CONFIG_FILE="configs/config_create_input_files_en.ini"
if [ ! -f "${CONFIG_FILE}" ]; then
  echo "[ERROR] Config not found: ${CONFIG_FILE}" >&2
  exit 1
fi

echo "[INFO] Found config file ${CONFIG_FILE}"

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


echo "[INFO] Translation enabled? $(awk -F'=' '/^translate_comments/ {gsub(/[ \r\t]/,"",$2); print $2}' ${CONFIG_FILE})" || true
echo "[INFO] Abbreviation replacement enabled? $(awk -F'=' '/^replace_abbr_text/ {gsub(/[ \r\t]/,"",$2); print $2}' ${CONFIG_FILE})" || true

TRAIN_SCRIPT=/home/hpc/iwi5/iwi5358h/ECG_project/create_input_files.py
echo "[INFO] Starting dataset creation at $(date)" 
${PYTHON} -u ${TRAIN_SCRIPT} --config "${CONFIG_FILE}" || { echo "[ERROR] create_input_files.py failed" >&2; exit 10; }
echo "[INFO] Finished dataset creation at $(date)"

# List results
if [ -d "${OUTPUT_FOLDER}" ]; then
  echo "[INFO] Created files in ${OUTPUT_FOLDER}:";
  ls -lh "${OUTPUT_FOLDER}" | head -20
fi

echo "[INFO] Job finished at $(date)"
