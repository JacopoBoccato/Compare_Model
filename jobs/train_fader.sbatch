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
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/artifacts/data}"
DATA_NPZ="${DATA_NPZ:-}"
OUTROOT="${OUTROOT:-${REPO_ROOT}/artifacts/faders}"
SIGMA="${SIGMA:-}"
N_PER_CLASS="${N_PER_CLASS:-10000}"
SEED="${SEED:-123}"
EPOCHS="${EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-64}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
FADER1_ENCODER="${FADER1_ENCODER:-256,128}"
FADER1_DECODER="${FADER1_DECODER:-128}"
FADER1_DIS="${FADER1_DIS:-128,64}"
FADER2_ENCODER="${FADER2_ENCODER:-512,256,128}"
FADER2_DECODER="${FADER2_DECODER:-256,128}"
FADER2_DIS="${FADER2_DIS:-256,128,64}"

mkdir -p "${REPO_ROOT}/logs" "${OUTROOT}"
cd "${REPO_ROOT}"

module purge
module load cuda/12.0.0 || true

export FADER_REPO

echo "Hostname = ${HOSTNAME}"
echo "REPO_ROOT = ${REPO_ROOT}"
echo "FADER_REPO = ${FADER_REPO}"
echo "DATA_DIR = ${DATA_DIR}"
echo "DATA_NPZ = ${DATA_NPZ}"
echo "OUTROOT = ${OUTROOT}"
echo "FADER1 = enc:${FADER1_ENCODER} dec:${FADER1_DECODER} dis:${FADER1_DIS}"
echo "FADER2 = enc:${FADER2_ENCODER} dec:${FADER2_DECODER} dis:${FADER2_DIS}"
nvidia-smi || true

cmd=(
  "${PYTHON_BIN}" faders/train_fader.py
  --data_dir "${DATA_DIR}"
  --n_per_class "${N_PER_CLASS}"
  --seed "${SEED}"
  --encoder1 "${FADER1_ENCODER}"
  --decoder1 "${FADER1_DECODER}"
  --dis1 "${FADER1_DIS}"
  --encoder2 "${FADER2_ENCODER}"
  --decoder2 "${FADER2_DECODER}"
  --dis2 "${FADER2_DIS}"
  --epochs "${EPOCHS}"
  --batch_size "${BATCH_SIZE}"
  --outroot "${OUTROOT}"
)

if [[ -n "${DATA_NPZ}" ]]; then
  cmd+=(--npz "${DATA_NPZ}")
fi

if [[ -n "${SIGMA}" ]]; then
  cmd+=(--sigma "${SIGMA}")
fi

"${cmd[@]}"
