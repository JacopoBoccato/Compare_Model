#!/bin/bash
#SBATCH -A qwy@v100
#SBATCH --job-name=fader_gaussian
#SBATCH --partition=gpu_p2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=fader_%j.out
#SBATCH --error=fader_%j.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-/home/jboccato/Projects/Compare_Model}}"
DEFAULT_FADER_REPO="$(dirname "${REPO_ROOT}")/FaderNetworks"
FADER_REPO="${FADER_REPO:-${DEFAULT_FADER_REPO}}"
DATA_NPZ="${DATA_NPZ:-${REPO_ROOT}/artifacts/generated_data.npz}"
OUTROOT="${OUTROOT:-${REPO_ROOT}/artifacts/faders}"
SIGMA="${SIGMA:-0.5}"
N_PER_CLASS="${N_PER_CLASS:-10000}"
SEED="${SEED:-123}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-64}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

mkdir -p "${REPO_ROOT}/logs" "${OUTROOT}"
cd "${REPO_ROOT}"

module purge
module load cuda/12.0.0 || true

export FADER_REPO

echo "Hostname = ${HOSTNAME}"
echo "REPO_ROOT = ${REPO_ROOT}"
echo "FADER_REPO = ${FADER_REPO}"
echo "DATA_NPZ = ${DATA_NPZ}"
echo "OUTROOT = ${OUTROOT}"
nvidia-smi || true

encoder_configs=("256,128" "512,256,128")
decoder_configs=("128" "256,128")
discriminator_configs=("128,64" "256,128,64")

for enc in "${encoder_configs[@]}"; do
  for dec in "${decoder_configs[@]}"; do
    for dis in "${discriminator_configs[@]}"; do
      echo "=== Fader run enc=${enc} dec=${dec} dis=${dis} ==="
      "${PYTHON_BIN}" faders/train_fader.py \
        --npz "${DATA_NPZ}" \
        --sigma "${SIGMA}" \
        --n_per_class "${N_PER_CLASS}" \
        --seed "${SEED}" \
        --encoder "${enc}" \
        --decoder "${dec}" \
        --dis "${dis}" \
        --epochs "${EPOCHS}" \
        --batch_size "${BATCH_SIZE}" \
        --outroot "${OUTROOT}"
    done
  done
done
