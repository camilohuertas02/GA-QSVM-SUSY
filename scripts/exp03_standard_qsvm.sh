#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATASET_DIR="${DATASET_DIR:-results/exp01_eda_susy/datasets}"
N_JOBS="${N_JOBS:-auto}"
WANDB_ENTITY="${WANDB_ENTITY:-isabeln-universidaddistrital}"
WANDB_PROJECT="${WANDB_PROJECT:-GA-QSVM-SUSY}"
WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-exp03-standard-qsvm}"
WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_MODE

CMD=(
  uv run --no-sync python -m ga_qsvm.cli.standard_qsvm
  --dataset-dir "$DATASET_DIR"
  --n-jobs "$N_JOBS"
  --wandb-entity "$WANDB_ENTITY"
  --wandb-project "$WANDB_PROJECT"
  --wandb-group "$WANDB_RUN_GROUP"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR:-results/exp03_standard_qsvm_dry_run}"
  CMD+=(--dry-run --output-dir "$OUTPUT_DIR")
else
  OUTPUT_DIR="${OUTPUT_DIR:-results/exp03_standard_qsvm}"
  CMD+=(--output-dir "$OUTPUT_DIR")
fi

if [[ "${NO_WANDB:-0}" == "1" || "${WANDB_MODE}" == "disabled" ]]; then
  CMD+=(--no-wandb)
fi

CMD+=("$@")

echo "[exp03_standard_qsvm.sh] Running: ${CMD[*]}"
"${CMD[@]}"
