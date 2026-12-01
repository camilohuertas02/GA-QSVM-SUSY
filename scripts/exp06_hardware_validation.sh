#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

STAGE="${STAGE:-offline}"
RUN_QPU="${RUN_QPU:-0}"
QPU_PART="${QPU_PART:-all}"
QPU_MODELS="${QPU_MODELS:-}"
FORCE_QPU="${FORCE_QPU:-0}"
BACKEND="${BACKEND:-ibm_fez}"
MAX_QPU_SECONDS="${MAX_QPU_SECONDS:-360}"
DATASET_DIR="${DATASET_DIR:-results/exp01_eda_susy/datasets}"
ENCODER="${ENCODER:-quantile_uniform_0_pi}"
N_JOBS="${N_JOBS:-auto}"
EXP04_DIR="${EXP04_DIR:-}"
EXP05_DIR="${EXP05_DIR:-}"
WANDB_ENTITY="${WANDB_ENTITY:-isabeln-universidaddistrital}"
WANDB_PROJECT="${WANDB_PROJECT:-GA-QSVM-SUSY}"
WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-exp06-hardware-validation}"
WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_MODE

# Cap BLAS/OpenMP threads before Python/NumPy loads to avoid oversubscription
if [[ "${N_JOBS}" != "1" ]]; then
  export OMP_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1
fi

CPU_COUNT="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 1)"
MEM_AVAIL_GB="$(awk '/MemAvailable:/ {printf "%.1f", $2/1048576}' /proc/meminfo 2>/dev/null || echo unknown)"
echo "[exp06_hardware_validation.sh] Hardware banner: host=$(hostname), cpus=${CPU_COUNT}, mem_avail_gb=${MEM_AVAIL_GB}, N_JOBS=${N_JOBS}, STAGE=${STAGE}, BACKEND=${BACKEND}, QPU_PART=${QPU_PART}, RUN_QPU=${RUN_QPU}, MAX_QPU_SECONDS=${MAX_QPU_SECONDS}, DRY_RUN=${DRY_RUN:-0}, WANDB_MODE=${WANDB_MODE}"

CMD=(
  uv run --no-sync python -m ga_qsvm.cli.hardware_validation
  --stage "$STAGE"
  --backend "$BACKEND"
  --qpu-part "$QPU_PART"
  --max-qpu-seconds "$MAX_QPU_SECONDS"
  --dataset-dir "$DATASET_DIR"
  --encoder "$ENCODER"
  --n-jobs "$N_JOBS"
  --wandb-entity "$WANDB_ENTITY"
  --wandb-project "$WANDB_PROJECT"
  --wandb-group "$WANDB_RUN_GROUP"
)

if [[ "${RUN_QPU}" == "1" ]]; then
  CMD+=(--run-qpu)
fi

if [[ "${FORCE_QPU}" == "1" ]]; then
  CMD+=(--force-qpu)
fi

if [[ -n "${QPU_MODELS}" ]]; then
  CMD+=(--qpu-models "$QPU_MODELS")
fi

if [[ -n "${EXP04_DIR}" ]]; then
  CMD+=(--exp04-dir "$EXP04_DIR")
fi

if [[ -n "${EXP05_DIR}" ]]; then
  CMD+=(--exp05-dir "$EXP05_DIR")
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR:-results/exp06_hardware_validation_dry_run}"
  CMD+=(--dry-run --output-dir "$OUTPUT_DIR")
else
  OUTPUT_DIR="${OUTPUT_DIR:-results/exp06_hardware_validation}"
  CMD+=(--output-dir "$OUTPUT_DIR")
fi

if [[ "${NO_WANDB:-0}" == "1" || "${WANDB_MODE}" == "disabled" ]]; then
  CMD+=(--no-wandb)
fi

CMD+=("$@")

echo "[exp06_hardware_validation.sh] Running: ${CMD[*]}"
"${CMD[@]}"
