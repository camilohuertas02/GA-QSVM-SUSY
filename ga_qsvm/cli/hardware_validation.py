from __future__ import annotations

import argparse
import os
from typing import Sequence

from ga_qsvm.experiments.ga_qsvm_pareto import DEFAULT_ENCODER
from ga_qsvm.experiments.hardware_validation import (
    DEFAULT_BACKEND_NAME,
    DEFAULT_DRY_RUN_OUTPUT_DIR,
    DEFAULT_MAX_QPU_SECONDS,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_WANDB_GROUP,
    EXPERIMENT_NAME,
    VALID_QPU_PARTS,
    VALID_STAGES,
    run_hardware_validation_experiment,
)
from ga_qsvm.experiments.nisq_noise import (
    DEFAULT_EXP04_ARTIFACT,
    DEFAULT_EXP04_CACHE_DIR,
)
from ga_qsvm.experiments.standard_qsvm import (
    ANGULAR_ENCODERS,
    DEFAULT_DATASET_ARTIFACT,
    DEFAULT_DATASET_DIR,
    DEFAULT_FALLBACK_CACHE_DIR,
    DEFAULT_WANDB_ENTITY,
    DEFAULT_WANDB_PROJECT,
)


def _env_or_default(var_name: str, default: str) -> str:
    return os.environ.get(var_name, "").strip() or default


def _parse_qpu_models(raw_models: Sequence[str] | None) -> list[str] | None:
    if not raw_models:
        return None
    parsed: list[str] = []
    for item in raw_models:
        for tok in str(item).split(","):
            clean = tok.strip()
            if clean:
                parsed.append(clean)
    return parsed or None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 6 (exp06-hardware-validation): Heavy-hex transpilation audit, "
            "finite-shot ablation, calibrated Eagle r3 vs. Heron FakeBackend benchmark, "
            "and opt-in real IBM QPU (ibm_fez) validation on 8-qubit SUSY."
        )
    )
    parser.add_argument(
        "--stage",
        default="offline",
        choices=list(VALID_STAGES),
        help="Execution stage: offline, qpu-preflight, qpu-submit, analyze, or all (default: offline).",
    )
    parser.add_argument(
        "--backend",
        default=DEFAULT_BACKEND_NAME,
        help=f"Target IBM Quantum backend name for live snapshot/QPU execution (default: {DEFAULT_BACKEND_NAME}).",
    )
    parser.add_argument(
        "--run-qpu",
        action="store_true",
        default=False,
        help="Explicitly authorize live IBM QPU job submission (required for --stage qpu-submit).",
    )
    parser.add_argument(
        "--max-qpu-seconds",
        type=float,
        default=DEFAULT_MAX_QPU_SECONDS,
        help=f"Strict upper bound on estimated QPU execution seconds (default: {DEFAULT_MAX_QPU_SECONDS:.0f}).",
    )
    parser.add_argument(
        "--qpu-part",
        default="all",
        choices=list(VALID_QPU_PARTS),
        help="Subgroup 4 QPU workload slice: pqk, fqk, or all (default: all).",
    )
    parser.add_argument(
        "--qpu-models",
        nargs="*",
        default=None,
        help="Optional subset of model IDs for QPU preflight/submission (space or comma separated).",
    )
    parser.add_argument(
        "--force-qpu",
        action="store_true",
        default=False,
        help="Re-submit QPU jobs even if persisted raw outputs already exist in qpu_raw/.",
    )
    parser.add_argument(
        "--dataset-dir",
        default=DEFAULT_DATASET_DIR,
        help=f"Local directory containing dataset_manifest.json and SUSY CSV splits (default: {DEFAULT_DATASET_DIR}).",
    )
    parser.add_argument(
        "--fallback-cache-dir",
        default=DEFAULT_FALLBACK_CACHE_DIR,
        help=f"Relative cache directory for W&B dataset artifact fallback (default: {DEFAULT_FALLBACK_CACHE_DIR}).",
    )
    parser.add_argument(
        "--wandb-artifact",
        default=DEFAULT_DATASET_ARTIFACT,
        help=f"W&B dataset artifact reference (default: {DEFAULT_DATASET_ARTIFACT}).",
    )
    parser.add_argument(
        "--exp04-dir",
        default=None,
        help="Optional directory containing Exp 4 pareto_circuits_manifest.json and frozen_circuits/*.qpy.",
    )
    parser.add_argument(
        "--exp04-cache-dir",
        default=DEFAULT_EXP04_CACHE_DIR,
        help=f"Relative cache directory for W&B Exp 4 artifact fallback (default: {DEFAULT_EXP04_CACHE_DIR}).",
    )
    parser.add_argument(
        "--exp04-wandb-artifact",
        default=DEFAULT_EXP04_ARTIFACT,
        help=f"W&B Exp 4 results artifact reference (default: {DEFAULT_EXP04_ARTIFACT}).",
    )
    parser.add_argument(
        "--exp05-dir",
        default=None,
        help="Optional directory containing Exp 5 CPTP reference results for multi-regime comparison.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            f"Output directory for tables/, figures/, qpu_raw/, and exp06_summary.json "
            f"(default: {DEFAULT_OUTPUT_DIR}, or {DEFAULT_DRY_RUN_OUTPUT_DIR} with --dry-run)."
        ),
    )
    parser.add_argument(
        "--encoder",
        default=DEFAULT_ENCODER,
        choices=list(ANGULAR_ENCODERS),
        help=f"Leak-free angular encoder applied to 8 SUSY observables (default: {DEFAULT_ENCODER}).",
    )
    parser.add_argument(
        "--n-jobs",
        default="auto",
        help="Worker count ('auto' or positive integer; safely bounded by CPU and RAM).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Fast local validation mode (compact splits, 2 seeds, 4 representative circuits, zero IBM network).",
    )
    parser.add_argument(
        "--wandb-entity",
        default=_env_or_default("WANDB_ENTITY", DEFAULT_WANDB_ENTITY),
        help=f"W&B entity (default: WANDB_ENTITY or {DEFAULT_WANDB_ENTITY}).",
    )
    parser.add_argument(
        "--wandb-project",
        default=_env_or_default("WANDB_PROJECT", DEFAULT_WANDB_PROJECT),
        help=f"W&B project name (default: WANDB_PROJECT or {DEFAULT_WANDB_PROJECT}).",
    )
    parser.add_argument(
        "--wandb-group",
        default=_env_or_default("WANDB_RUN_GROUP", DEFAULT_WANDB_GROUP),
        help=f"W&B run group (default: WANDB_RUN_GROUP or {DEFAULT_WANDB_GROUP}).",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        default=False,
        help="Disable Weights & Biases logging and artifact upload.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = DEFAULT_DRY_RUN_OUTPUT_DIR if args.dry_run else DEFAULT_OUTPUT_DIR

    result = run_hardware_validation_experiment(
        stage=args.stage,
        backend_name=args.backend,
        run_qpu=args.run_qpu,
        max_qpu_seconds=args.max_qpu_seconds,
        qpu_part=args.qpu_part,
        qpu_models=_parse_qpu_models(args.qpu_models),
        force_qpu=args.force_qpu,
        dataset_dir=args.dataset_dir,
        fallback_cache_dir=args.fallback_cache_dir,
        wandb_artifact=args.wandb_artifact,
        exp04_dir=args.exp04_dir,
        exp04_cache_dir=args.exp04_cache_dir,
        exp04_wandb_artifact=args.exp04_wandb_artifact,
        exp05_dir=args.exp05_dir,
        output_dir=output_dir,
        encoder=args.encoder,
        n_jobs=args.n_jobs,
        dry_run=args.dry_run,
        enable_wandb=not args.no_wandb,
        wandb_entity=args.wandb_entity,
        wandb_project=args.wandb_project,
        wandb_group=args.wandb_group,
    )
    summary = result["summary"]
    print(
        f"[{EXPERIMENT_NAME}] Completed stage={summary['stage']} "
        f"({'dry-run' if args.dry_run else 'full'}) in {summary['elapsed_total_s']:.2f}s | "
        f"backend={summary['backend_target']} | "
        f"qpu_status={summary['qpu_highlights'].get('status')} | "
        f"qpu_seconds={summary['qpu_usage_seconds']:.2f}"
    )
    print(f"[{EXPERIMENT_NAME}] Output directory: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
