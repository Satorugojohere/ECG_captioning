#!/bin/bash
# SBATCH script to run train_transformer_decoder.py on the `a100` partition
# Copy of train_lstm_a100.sbatch but points to the Transformer training script.

#SBATCH --job-name=ecg-transformer-train
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1                # request 1 GPU (change to 2 if you need 2 GPUs)
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8                # adjust to match DataLoader num_workers + overhead
#SBATCH --time=1-00:00:00                # D-HH:MM:SS
#SBATCH --output=/home/hpc/iwi5/iwi5358h/ECG_project/logs/%x_%j.out
#SBATCH --error=/home/hpc/iwi5/iwi5358h/ECG_project/logs/%x_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=aashu.a.chawda@fau.de

# Project working directory (where configs/ and train_* scripts live)
WORK_DIR=/home/hpc/iwi5/iwi5358h/ECG_project

# Create logs directory inside the project (safe to run multiple times)
mkdir -p "${WORK_DIR}/logs"

# Full path to Python in your conda env (edit if different)
PYTHON_BIN=/home/hpc/iwi5/iwi5358h/miniconda3/envs/ecg/bin/python
# Full path to the transformer training script
TRAIN_SCRIPT=/home/hpc/iwi5/iwi5358h/ECG_project/train_transformer_decoder.py

# Move to the project directory so relative paths (configs/, data/) resolve correctly
cd "${WORK_DIR}"

# Print quick diagnostics
echo "SLURM_JOB_ID=$SLURM_JOB_ID"
echo "Running on host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "Using python: ${PYTHON_BIN}"
${PYTHON_BIN} -V

# Optional: small GPU check
nvidia-smi || true
${PYTHON_BIN} - <<'PY'
import torch
print('torch version:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
print('cuda device count:', torch.cuda.device_count())
if torch.cuda.is_available():
    print('current device:', torch.cuda.current_device())
PY

# Finally run the training script. Adjust the python args as needed (e.g. add --config, --epochs).
# Use srun to ensure proper allocation/launching under SLURM
srun --mpi=none ${PYTHON_BIN} ${TRAIN_SCRIPT}

# End of script
