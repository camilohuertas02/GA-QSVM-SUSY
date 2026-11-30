#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATASET_DIR="${DATASET_DIR:-results/exp01_eda_susy/datasets}"
ENCODER="${ENCODER:-quantile_uniform_0_pi}"
N_JOBS="${N_JOBS:-auto}"
DM_BATCH_SIZE="${DM_BATCH_SIZE:-32}"
EXP04_DIR="${EXP04_DIR:-}"
WANDB_ENTITY="${WANDB_ENTITY:-isabeln-universidaddistrital}"
WANDB_PROJECT="${WANDB_PROJECT:-GA-QSVM-SUSY}"
WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-exp05-nisq-noise}"
WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_MODE

# Cap BLAS/OpenMP threads before Python/NumPy loads to avoid fork contention in worker pools
if [[ "${N_JOBS}" != "1" ]]; then
  export OMP_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1
fi

CPU_COUNT="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)"
MEM_AVAIL_GB="$(awk '/MemAvailable:/ {printf "%.1f", $2/1048576}' /proc/meminfo 2>/dev/null || echo unknown)"
echo "[exp05_nisq_noise.sh] Hardware banner: host=$(hostname), cpus=${CPU_COUNT}, mem_avail_gb=${MEM_AVAIL_GB}, N_JOBS=${N_JOBS}, DM_BATCH_SIZE=${DM_BATCH_SIZE}, DRY_RUN=${DRY_RUN:-0}, ENCODER=${ENCODER}, EXP04_DIR=${EXP04_DIR:-auto}, WANDB_MODE=${WANDB_MODE}"

CMD=(
  uv run --no-sync python -m ga_qsvm.cli.nisq_noise
  --dataset-dir "$DATASET_DIR"
  --encoder "$ENCODER"
  --dm-batch-size "$DM_BATCH_SIZE"
  --n-jobs "$N_JOBS"
  --wandb-entity "$WANDB_ENTITY"
  --wandb-project "$WANDB_PROJECT"
  --wandb-group "$WANDB_RUN_GROUP"
)

if [[ -n "${EXP04_DIR}" ]]; then
  CMD+=(--exp04-dir "$EXP04_DIR")
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR:-results/exp05_nisq_noise_dry_run}"
  CMD+=(--dry-run --output-dir "$OUTPUT_DIR")
else
  OUTPUT_DIR="${OUTPUT_DIR:-results/exp05_nisq_noise}"
  CMD+=(--output-dir "$OUTPUT_DIR")
fi

if [[ "${NO_WANDB:-0}" == "1" || "${WANDB_MODE}" == "disabled" ]]; then
  CMD+=(--no-wandb)
fi

CMD+=("$@")

echo "[exp05_nisq_noise.sh] Running: ${CMD[*]}"
"${CMD[@]}"
