#!/usr/bin/env bash
# Sequential overnight runner for Exp 3 (fixed-ansatz QSVM) followed by Exp 2 (classical SVM).
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

N_JOBS="${N_JOBS:-4}"
export N_JOBS

mkdir -p logs
STAMP="$(date +%Y%m%d_%H%M%S)"
MASTER_LOG="logs/overnight_exp03_exp02_${STAMP}.log"

run_stage() {
  local label="$1"
  local script_path="$2"
  local stage_log="logs/${label}_${STAMP}.log"
  local start_ts end_ts rc

  echo "============================================================" | tee -a "$MASTER_LOG"
  echo "[$(date '+%F %T')] START ${label} (N_JOBS=${N_JOBS})" | tee -a "$MASTER_LOG"
  echo "============================================================" | tee -a "$MASTER_LOG"

  start_ts="$(date +%s)"
  N_JOBS="${N_JOBS}" "${script_path}" 2>&1 | tee "$stage_log" | tee -a "$MASTER_LOG"
  rc="${PIPESTATUS[0]}"
  end_ts="$(date +%s)"

  echo "[$(date '+%F %T')] END ${label} | exit_code=${rc} | elapsed=$((end_ts - start_ts))s" | tee -a "$MASTER_LOG"
  return "$rc"
}

echo "Overnight queue started at $(date '+%F %T') | branch=$(git branch --show-current) | N_JOBS=${N_JOBS}" | tee -a "$MASTER_LOG"

run_stage "exp03_standard_qsvm" "./scripts/exp03_standard_qsvm.sh"
RC_EXP03=$?

run_stage "exp02_classical_svm" "./scripts/exp02_classical_svm.sh"
RC_EXP02=$?

echo "============================================================" | tee -a "$MASTER_LOG"
echo "[$(date '+%F %T')] OVERNIGHT SUMMARY: exp03_rc=${RC_EXP03} | exp02_rc=${RC_EXP02}" | tee -a "$MASTER_LOG"
echo "============================================================" | tee -a "$MASTER_LOG"

if [[ "$RC_EXP03" -ne 0 || "$RC_EXP02" -ne 0 ]]; then
  exit 1
fi
