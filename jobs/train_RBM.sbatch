#!/bin/bash
#SBATCH -A qwy@v100
#SBATCH --job-name=rbm_gaussian
#SBATCH --partition=gpu_p2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4
#SBATCH --time=24:00:00
#SBATCH --output=rbm_%j.out
#SBATCH --error=rbm_%j.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/jboccato/Projects/Compare_Model}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/artifacts/data}"
DATA_NPZ="${DATA_NPZ:-}"
RBM_OUTDIR="${RBM_OUTDIR:-${REPO_ROOT}/artifacts/rbms}"
SIGMA="${SIGMA:-}"
N_PER_CLASS="${N_PER_CLASS:-10000}"
SEED="${SEED:-123}"
RBM_HIDDEN_UNITS="${RBM_HIDDEN_UNITS:-100}"
HIDDEN_START="${HIDDEN_START:-2}"

mkdir -p "${REPO_ROOT}/logs" "${RBM_OUTDIR}"
cd "${REPO_ROOT}"

module purge
module load cuda/12.0.0

export PATH="/lustre/fswork/projects/rech/qwy/urv52bu/julia_envs/julia/bin:$PATH"
export JULIA_DEPOT_PATH="/lustre/fswork/projects/rech/qwy/urv52bu/julia_envs/depot"
export JULIA_NUM_THREADS=$SLURM_CPUS_PER_TASK
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export JULIA_CUDA_USE_BINARYBUILDER=false
export JULIA_CUDA_SYSTEM=true

echo "Hostname = $HOSTNAME"
echo "REPO_ROOT = ${REPO_ROOT}"
echo "DATA_DIR = ${DATA_DIR}"
echo "DATA_NPZ = ${DATA_NPZ}"
echo "RBM_OUTDIR = ${RBM_OUTDIR}"
echo "RBM_HIDDEN_UNITS = ${RBM_HIDDEN_UNITS}"
nvidia-smi

export DATA_DIR DATA_NPZ RBM_OUTDIR SIGMA N_PER_CLASS SEED RBM_HIDDEN_UNITS HIDDEN_START

julia --project="/lustre/fswork/projects/rech/qwy/urv52bu/julia_envs/my_project" rbms/train_RBM.jl
