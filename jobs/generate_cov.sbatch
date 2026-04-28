#!/bin/bash
#SBATCH --job-name=generate_cov
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --output=generate_cov_%j.out
#SBATCH --error=generate_cov_%j.err

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-/home/jboccato/Projects/Compare_Model}"
DIM="${DIM:-10}"
OUT="${OUT:-${REPO_ROOT}/artifacts/generated_data}"

mkdir -p "${REPO_ROOT}/logs" "$(dirname "${OUT}")"
cd "${REPO_ROOT}"

python3 generate_cov.py "${DIM}" --out "${OUT}" --format npz
