from __future__ import annotations

import argparse
import os
from typing import Sequence

from ga_qsvm.experiments.ga_qsvm_pareto import (
    DEFAULT_ENCODER,
    DEFAULT_INIT_CNOT,
    DEFAULT_INIT_DEPTH,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_PROB_MUTATE,
    DEFAULT_WANDB_GROUP,
    EXPERIMENT_NAME,
    run_ga_qsvm_pareto_experiment,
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Experiment 4 (exp04-ga-qsvm-pareto): Single-objective vs. 2D/3D multi-objective "
            "Pareto GA-QSVM feature-map evolution on 8-qubit raw kinematic SUSY observables."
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
            "Output directory for tables/, figures/, frozen_circuits/, gram_matrices/, "
            f"manifests, and exp04_summary.json (default: {DEFAULT_OUTPUT_DIR}, "
            "or results/exp04_ga_qsvm_pareto_dry_run with --dry-run)."
        ),
    )
    parser.add_argument(
        "--encoder",
        default=DEFAULT_ENCODER,
        choices=list(ANGULAR_ENCODERS),
        help=f"Leak-free angular encoder applied to 8 SUSY observables (default: {DEFAULT_ENCODER}).",
    )
    parser.add_argument(
        "--population-size",
        type=int,
        default=None,
        help="GA population size (divisible by 4; default: 40 in full mode, 8 in --dry-run).",
    )
    parser.add_argument(
        "--num-generations",
        type=int,
        default=None,
        help="Number of GA generations with early stopping disabled (default: 200 full, 4 dry-run).",
    )
    parser.add_argument(
        "--init-depth",
        type=int,
        default=DEFAULT_INIT_DEPTH,
        help=f"Initial circuit depth parameter for qoop generator (default: {DEFAULT_INIT_DEPTH}).",
    )
    parser.add_argument(
        "--init-cnot",
        type=int,
        default=DEFAULT_INIT_CNOT,
        help=f"Initial CNOT count for qoop generator (default: {DEFAULT_INIT_CNOT}).",
    )
    parser.add_argument(
        "--prob-mutate",
        type=float,
        default=DEFAULT_PROB_MUTATE,
        help=f"Per-gate bitflip mutation probability (default: {DEFAULT_PROB_MUTATE}).",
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
            "Fast validation mode (population_size=8, num_generations=4, 2 seeds, reduced "
            "splits and bootstrap B=50 exercising all 4 subgroups, 5 tables, 5 figures, and QPY exports)."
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
            "results/exp04_ga_qsvm_pareto_dry_run" if args.dry_run else DEFAULT_OUTPUT_DIR
        )

    result = run_ga_qsvm_pareto_experiment(
        dataset_dir=args.dataset_dir,
        output_dir=output_dir,
        fallback_cache_dir=args.fallback_cache_dir,
        wandb_artifact=args.wandb_artifact,
        encoder=args.encoder,
        population_size=args.population_size,
        num_generations=args.num_generations,
        init_depth=args.init_depth,
        init_cnot=args.init_cnot,
        prob_mutate=args.prob_mutate,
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
        f"encoder={summary['encoder']} | "
        f"best_pqk={top['best_evolved_pqk']['model_id']} "
        f"AUC={top['best_evolved_pqk']['roc_auc_mean']:.4f} "
        f"(d={top['best_evolved_pqk']['transpiled_depth']}, cx={top['best_evolved_pqk']['transpiled_n_cx']}) | "
        f"best_fqk={top['best_evolved_fqk']['model_id']} "
        f"AUC={top['best_evolved_fqk']['roc_auc_mean']:.4f} | "
        f"rbf AUC={top['classical_rbf']['roc_auc_mean']:.4f}"
    )
    print(f"[{EXPERIMENT_NAME}] Output directory: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
