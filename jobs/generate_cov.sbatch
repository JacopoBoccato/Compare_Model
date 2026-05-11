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
SIGMAS="${SIGMAS:-${SIGMA:-0.5}}"
LAMBDA_MP="${LAMBDA_MP:-0.5}"
SIGMA_MP="${SIGMA_MP:-1.0}"
S_IDX_SETS="${S_IDX_SETS:-${S_IDX:-0}}"
G_IDX_SETS="${G_IDX_SETS:-${G_IDX:-1}}"
SEED="${SEED:-}"
OUTDIR="${OUTDIR:-${REPO_ROOT}/artifacts/data}"
OUT_PREFIX="${OUT_PREFIX:-cov}"

mkdir -p "${REPO_ROOT}/logs" "${OUTDIR}"
cd "${REPO_ROOT}"

echo "REPO_ROOT = ${REPO_ROOT}"
echo "DIM = ${DIM}"
echo "SIGMAS = ${SIGMAS}"
echo "LAMBDA_MP = ${LAMBDA_MP}"
echo "SIGMA_MP = ${SIGMA_MP}"
echo "S_IDX_SETS = ${S_IDX_SETS}"
echo "G_IDX_SETS = ${G_IDX_SETS}"
echo "SEED = ${SEED}"
echo "OUTDIR = ${OUTDIR}"
echo "OUT_PREFIX = ${OUT_PREFIX}"

split_scalar_list() {
  local raw="$1"
  raw="${raw//,/ }"
  printf '%s\n' ${raw}
}

split_set_list() {
  local raw="$1"
  raw="${raw//;/ }"
  printf '%s\n' ${raw}
}

idx_args() {
  local raw="$1"
  raw="${raw//,/ }"
  printf '%s\n' ${raw}
}

idx_tag() {
  local raw="$1"
  raw="${raw//,/x}"
  raw="${raw// /x}"
  printf '%s' "${raw}"
}

for sigma in $(split_scalar_list "${SIGMAS}"); do
  for s_idx_set in $(split_set_list "${S_IDX_SETS}"); do
    for g_idx_set in $(split_set_list "${G_IDX_SETS}"); do
      if [[ "${s_idx_set}" == "${g_idx_set}" ]]; then
        echo "Skipping identical s/g index set: ${s_idx_set}"
        continue
      fi

      s_tag="$(idx_tag "${s_idx_set}")"
      g_tag="$(idx_tag "${g_idx_set}")"
      out="${OUTDIR}/${OUT_PREFIX}_n${DIM}_sigma${sigma}_lambda${LAMBDA_MP}_s${s_tag}_g${g_tag}${SEED:+_seed${SEED}}"

      mapfile -t s_idx_args < <(idx_args "${s_idx_set}")
      mapfile -t g_idx_args < <(idx_args "${g_idx_set}")

      echo "=== Generating sigma=${sigma} s_idx=${s_idx_set} g_idx=${g_idx_set} ==="
      echo "OUT = ${out}"

      cmd=(
        python3 generate_cov.py "${DIM}"
        --sigma "${sigma}"
        --lambda-mp "${LAMBDA_MP}"
        --sigma-mp "${SIGMA_MP}"
        --s-idx "${s_idx_args[@]}"
        --g-idx "${g_idx_args[@]}"
        --out "${out}"
        --format npz
      )

      if [[ -n "${SEED}" ]]; then
        cmd+=(--seed "${SEED}")
      fi

      "${cmd[@]}"
    done
  done
done
