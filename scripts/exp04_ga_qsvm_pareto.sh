#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATASET_DIR="${DATASET_DIR:-results/exp01_eda_susy/datasets}"
ENCODER="${ENCODER:-quantile_uniform_0_pi}"
N_JOBS="${N_JOBS:-auto}"
WANDB_ENTITY="${WANDB_ENTITY:-isabeln-universidaddistrital}"
WANDB_PROJECT="${WANDB_PROJECT:-GA-QSVM-SUSY}"
WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-exp04-ga-qsvm-pareto}"
WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_MODE

CPU_COUNT="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)"
echo "[exp04_ga_qsvm_pareto.sh] Hardware banner: host=$(hostname), cpus=${CPU_COUNT}, N_JOBS=${N_JOBS}, DRY_RUN=${DRY_RUN:-0}, ENCODER=${ENCODER}, WANDB_MODE=${WANDB_MODE}"

CMD=(
  uv run --no-sync python -m ga_qsvm.cli.ga_qsvm_pareto
  --dataset-dir "$DATASET_DIR"
  --encoder "$ENCODER"
  --n-jobs "$N_JOBS"
  --wandb-entity "$WANDB_ENTITY"
  --wandb-project "$WANDB_PROJECT"
  --wandb-group "$WANDB_RUN_GROUP"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR:-results/exp04_ga_qsvm_pareto_dry_run}"
  CMD+=(--dry-run --output-dir "$OUTPUT_DIR")
else
  OUTPUT_DIR="${OUTPUT_DIR:-results/exp04_ga_qsvm_pareto}"
  CMD+=(--output-dir "$OUTPUT_DIR")
fi

if [[ "${NO_WANDB:-0}" == "1" || "${WANDB_MODE}" == "disabled" ]]; then
  CMD+=(--no-wandb)
fi

CMD+=("$@")

echo "[exp04_ga_qsvm_pareto.sh] Running: ${CMD[*]}"
"${CMD[@]}"
