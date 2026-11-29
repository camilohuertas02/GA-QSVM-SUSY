#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATASET_DIR="${DATASET_DIR:-results/exp01_eda_susy/datasets}"
SEED="${SEED:-42}"
N_JOBS="${N_JOBS:-auto}"
CACHE_SIZE_MB="${CACHE_SIZE_MB:-auto}"
WANDB_ENTITY="${WANDB_ENTITY:-isabeln-universidaddistrital}"
WANDB_PROJECT="${WANDB_PROJECT:-GA-QSVM-SUSY}"
WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-exp02-classical-svm}"

if [[ -n "${WANDB_MODE:-}" ]]; then
  export WANDB_MODE
fi

CMD=(
  uv run python -m ga_qsvm.cli.classical_svm
  --dataset-dir "$DATASET_DIR"
  --seed "$SEED"
  --n-jobs "$N_JOBS"
  --cache-size-mb "$CACHE_SIZE_MB"
  --wandb-entity "$WANDB_ENTITY"
  --wandb-project "$WANDB_PROJECT"
  --wandb-group "$WANDB_RUN_GROUP"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR:-results/exp02_classical_svm_dry_run}"
  CMD+=(--dry-run --output-dir "$OUTPUT_DIR")
else
  OUTPUT_DIR="${OUTPUT_DIR:-results/exp02_classical_svm}"
  CMD+=(--output-dir "$OUTPUT_DIR")
fi

if [[ "${NO_WANDB:-0}" == "1" ]]; then
  CMD+=(--no-wandb)
fi

CMD+=("$@")

echo "[exp02_classical_svm.sh] Running: ${CMD[*]}"
"${CMD[@]}"
