from __future__ import annotations

import argparse
import os
from typing import Sequence

from ga_qsvm.experiments.standard_qsvm import (
    DEFAULT_DATASET_ARTIFACT,
    DEFAULT_DATASET_DIR,
    DEFAULT_FALLBACK_CACHE_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_WANDB_ENTITY,
    DEFAULT_WANDB_GROUP,
    DEFAULT_WANDB_PROJECT,
    EXPERIMENT_NAME,
    run_standard_qsvm_experiment,
)


def _env_or_default(var_name: str, default: str) -> str:
    return os.environ.get(var_name, "").strip() or default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 3 (exp03-standard-qsvm): Fixed-ansatz FQK & PQK baselines "
            "on 8-qubit raw kinematic SUSY features."
        )
    )
    parser.add_argument(
        "--dataset-dir",
        default=DEFAULT_DATASET_DIR,
        help=(
            "Local directory containing dataset_manifest.json and the 4 SUSY CSV splits "
            f"(default: {DEFAULT_DATASET_DIR})."
        ),
    )
    parser.add_argument(
        "--fallback-cache-dir",
        default=DEFAULT_FALLBACK_CACHE_DIR,
        help=(
            "Relative local cache directory for automatic W&B dataset artifact fallback "
            f"(default: {DEFAULT_FALLBACK_CACHE_DIR})."
        ),
    )
    parser.add_argument(
        "--wandb-artifact",
        default=DEFAULT_DATASET_ARTIFACT,
        help=f"W&B dataset artifact fallback reference (default: {DEFAULT_DATASET_ARTIFACT}).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Output directory for tables/, figures/, gram_matrices/, and exp03_summary.json "
            f"(default: {DEFAULT_OUTPUT_DIR}, or results/exp03_standard_qsvm_dry_run with --dry-run)."
        ),
    )
    parser.add_argument(
        "--n-jobs",
        default=None,
        help=(
            "Worker count ('auto' or positive integer; falls back to N_JOBS / "
            "GA_QSVM_MAX_WORKERS env vars, then 'auto')."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Fast validation mode (reduced budgets exercising all 4 subgroups, 6 ansatze, "
            "5 tables, 5 figures, and exp03_summary.json)."
        ),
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
        help="Disable Weights & Biases logging and artifact upload.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            "results/exp03_standard_qsvm_dry_run" if args.dry_run else DEFAULT_OUTPUT_DIR
        )

    result = run_standard_qsvm_experiment(
        dataset_dir=args.dataset_dir,
        output_dir=output_dir,
        fallback_cache_dir=args.fallback_cache_dir,
        wandb_artifact=args.wandb_artifact,
        n_jobs=args.n_jobs,
        dry_run=args.dry_run,
        enable_wandb=not args.no_wandb,
        wandb_entity=args.wandb_entity,
        wandb_project=args.wandb_project,
        wandb_group=args.wandb_group,
    )
    summary = result["summary"]
    top = summary["top_models"]
    print(
        f"[{EXPERIMENT_NAME}] Completed ({'dry-run' if args.dry_run else 'full'}) in "
        f"{summary['elapsed_total_s']:.2f}s | "
        f"encoder={summary['winning_angular_encoder']} | "
        f"best_fqk={top['best_fqk']['ansatz']}(r={top['best_fqk']['reps']}) "
        f"AUC={top['best_fqk']['roc_auc_mean']:.4f} | "
        f"best_pqk={top['best_pqk']['ansatz']}(r={top['best_pqk']['reps']}) "
        f"AUC={top['best_pqk']['roc_auc_mean']:.4f} | "
        f"rbf AUC={top['classical_rbf']['roc_auc_mean']:.4f}"
    )
    print(f"[{EXPERIMENT_NAME}] Output directory: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
