from __future__ import annotations

import argparse
import os
from typing import Sequence

from ga_qsvm.experiments.ga_qsvm_pareto import (
    DEFAULT_ENCODER,
    DEFAULT_INIT_CNOT,
    DEFAULT_INIT_DEPTH,
    DEFAULT_PROB_MUTATE,
)
from ga_qsvm.experiments.nisq_noise import (
    DEFAULT_DM_BATCH_SIZE,
    DEFAULT_DRY_RUN_OUTPUT_DIR,
    DEFAULT_EXP04_ARTIFACT,
    DEFAULT_EXP04_CACHE_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_WANDB_GROUP,
    EXPERIMENT_NAME,
    run_nisq_noise_experiment,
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
            "Experiment 5 (exp05-nisq-noise): Exact CPTP physical NISQ noise stress tests "
            "(depolarizing, T1/T2 thermal relaxation, coherent rotation errors, readout bridge) "
            "and Noise-Aware GA ablation on 8-qubit SUSY."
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
        "--exp04-dir",
        default=None,
        help=(
            "Optional directory containing Experiment 4 pareto_circuits_manifest.json and "
            "frozen_circuits/*.qpy (auto-resolves local Exp 4 or W&B artifact when omitted)."
        ),
    )
    parser.add_argument(
        "--exp04-cache-dir",
        default=DEFAULT_EXP04_CACHE_DIR,
        help=(
            "Relative local cache directory for automatic W&B Exp 4 artifact fallback "
            f"(default: {DEFAULT_EXP04_CACHE_DIR})."
        ),
    )
    parser.add_argument(
        "--exp04-wandb-artifact",
        default=DEFAULT_EXP04_ARTIFACT,
        help=f"W&B Exp 4 results artifact reference (default: {DEFAULT_EXP04_ARTIFACT}).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=(
            "Output directory for tables/, figures/, frozen_noise_aware_circuits/, and "
            f"exp05_summary.json (default: {DEFAULT_OUTPUT_DIR}, or "
            f"{DEFAULT_DRY_RUN_OUTPUT_DIR} with --dry-run)."
        ),
    )
    parser.add_argument(
        "--encoder",
        default=DEFAULT_ENCODER,
        choices=list(ANGULAR_ENCODERS),
        help=f"Leak-free angular encoder applied to 8 SUSY observables (default: {DEFAULT_ENCODER}).",
    )
    parser.add_argument(
        "--dm-batch-size",
        type=int,
        default=DEFAULT_DM_BATCH_SIZE,
        help=f"Memory-safe mini-batch size for 8-qubit density-matrix streaming (default: {DEFAULT_DM_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--na-population-size",
        type=int,
        default=None,
        help="Noise-Aware GA population size (divisible by 4; default: 24 full, 8 dry-run).",
    )
    parser.add_argument(
        "--na-num-generations",
        type=int,
        default=None,
        help="Noise-Aware GA generation count with early stopping disabled (default: 100 full, 3 dry-run).",
    )
    parser.add_argument(
        "--init-depth",
        type=int,
        default=DEFAULT_INIT_DEPTH,
        help=f"Initial circuit depth hint for qoop generator (default: {DEFAULT_INIT_DEPTH}).",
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
        help=f"Per-gate bitflip mutation probability for Noise-Aware GA (default: {DEFAULT_PROB_MUTATE}).",
    )
    parser.add_argument(
        "--n-jobs",
        default=None,
        help=(
            "Worker count ('auto' or positive integer; falls back to N_JOBS / "
            "GA_QSVM_MAX_WORKERS env vars, capped by CPU and available RAM)."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Fast validation mode (N_train=40, N_test=80, 2 seeds, 2-fold CV, 3 noise grid levels, "
            "Noise-Aware GA pop=8 gens=3) exercising all 4 subgroups, 5 tables, 5 figures, and QPY exports."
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
        output_dir = DEFAULT_DRY_RUN_OUTPUT_DIR if args.dry_run else DEFAULT_OUTPUT_DIR

    result = run_nisq_noise_experiment(
        dataset_dir=args.dataset_dir,
        fallback_cache_dir=args.fallback_cache_dir,
        wandb_artifact=args.wandb_artifact,
        exp04_dir=args.exp04_dir,
        exp04_cache_dir=args.exp04_cache_dir,
        exp04_wandb_artifact=args.exp04_wandb_artifact,
        output_dir=output_dir,
        encoder=args.encoder,
        dm_batch_size=args.dm_batch_size,
        na_population_size=args.na_population_size,
        na_num_generations=args.na_num_generations,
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
    hl = summary["highlights"]
    pqk_str = (
        f"{hl['most_resilient_pqk']['model_id']} (AURC={hl['most_resilient_pqk']['AURC_auc']:.4f})"
        if hl.get("most_resilient_pqk") is not None
        else "n/a"
    )
    fqk_str = (
        f"{hl['most_resilient_fqk']['model_id']} (AURC={hl['most_resilient_fqk']['AURC_auc']:.4f})"
        if hl.get("most_resilient_fqk") is not None
        else "n/a"
    )
    print(
        f"[{EXPERIMENT_NAME}] Completed ({'dry-run' if args.dry_run else 'full'}) in "
        f"{summary['elapsed_total_s']:.2f}s | "
        f"encoder={summary['encoder']} | "
        f"top_pqk={pqk_str} | top_fqk={fqk_str} | "
        f"rbf_auc={hl['classical_rbf_roc_auc_mean']:.4f} | "
        f"crossovers={hl['n_overtake_crossovers_detected']}"
    )
    print(f"[{EXPERIMENT_NAME}] Output directory: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
