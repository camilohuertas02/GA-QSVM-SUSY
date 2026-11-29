#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

INPUT_FILE="${INPUT_FILE:-data/susy/SUSY.csv.gz}"
SEED="${SEED:-42}"
CHUNK_SIZE="${CHUNK_SIZE:-250000}"
WANDB_ENTITY="${WANDB_ENTITY:-isabeln-universidaddistrital}"
WANDB_PROJECT="${WANDB_PROJECT:-GA-QSVM-SUSY}"
WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-exp01-eda-susy}"

CMD=(
  uv run python -m ga_qsvm.cli.susy_eda
  --input "$INPUT_FILE"
  --seed "$SEED"
  --chunk-size "$CHUNK_SIZE"
  --wandb-entity "$WANDB_ENTITY"
  --wandb-project "$WANDB_PROJECT"
  --wandb-group "$WANDB_RUN_GROUP"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR:-results/exp01_eda_susy_dry_run}"
  CMD+=(--dry-run --output-dir "$OUTPUT_DIR")
else
  OUTPUT_DIR="${OUTPUT_DIR:-results/exp01_eda_susy}"
  CMD+=(--output-dir "$OUTPUT_DIR")
fi

if [[ "${NO_WANDB:-0}" == "1" ]]; then
  CMD+=(--no-wandb)
fi

CMD+=("$@")

echo "[exp01_susy_eda.sh] Running: ${CMD[*]}"
"${CMD[@]}"
