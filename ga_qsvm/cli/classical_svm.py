from __future__ import annotations

import argparse
import os

from ga_qsvm.experiments.classical_svm import (
    DEFAULT_DATASET_ARTIFACT,
    DEFAULT_DATASET_DIR,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_WANDB_ENTITY,
    DEFAULT_WANDB_GROUP,
    DEFAULT_WANDB_PROJECT,
    run_classical_svm_benchmark,
)


def _env_or_default(var_name: str, default: str) -> str:
    return os.environ.get(var_name, "").strip() or default


def _default_n_jobs() -> str:
    return (
        os.environ.get("N_JOBS", "").strip()
        or os.environ.get("GA_QSVM_MAX_WORKERS", "").strip()
        or "auto"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Experiment 2 (exp02-classical-svm): Exhaustive classical SVM benchmark on SUSY."
    )
    parser.add_argument(
        "--dataset-dir",
        default=DEFAULT_DATASET_DIR,
        help=f"Relative directory with exp01 CSV splits and dataset_manifest.json (default: {DEFAULT_DATASET_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Relative output directory for tables/, figures/ and exp02_summary.json (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master deterministic seed (default: 42).",
    )
    parser.add_argument(
        "--n-jobs",
        default=_default_n_jobs(),
        help="Number of parallel workers ('auto' or positive integer; respects N_JOBS / GA_QSVM_MAX_WORKERS).",
    )
    parser.add_argument(
        "--cache-size-mb",
        default="auto",
        help="Per-worker libsvm cache size in MB ('auto' or positive integer; default: auto).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast end-to-end validation mode with reduced sample sizes and hyperparameter grids.",
    )
    parser.add_argument(
        "--wandb-entity",
        default=_env_or_default("WANDB_ENTITY", DEFAULT_WANDB_ENTITY),
        help=f"W&B entity (default: WANDB_ENTITY or {DEFAULT_WANDB_ENTITY}).",
    )
    parser.add_argument(
        "--wandb-project",
        default=_env_or_default("WANDB_PROJECT", DEFAULT_WANDB_PROJECT),
        help=f"W&B project (default: WANDB_PROJECT or {DEFAULT_WANDB_PROJECT}).",
    )
    parser.add_argument(
        "--wandb-group",
        default=_env_or_default("WANDB_RUN_GROUP", DEFAULT_WANDB_GROUP),
        help=f"W&B run group (default: WANDB_RUN_GROUP or {DEFAULT_WANDB_GROUP}).",
    )
    parser.add_argument(
        "--dataset-artifact",
        default=DEFAULT_DATASET_ARTIFACT,
        help=f"W&B dataset artifact fallback if local splits are absent (default: {DEFAULT_DATASET_ARTIFACT}).",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Weights & Biases logging and artifact upload.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    result = run_classical_svm_benchmark(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        n_jobs=args.n_jobs,
        cache_size_mb=args.cache_size_mb,
        dry_run=args.dry_run,
        enable_wandb=not args.no_wandb,
        wandb_entity=args.wandb_entity,
        wandb_project=args.wandb_project,
        wandb_group=args.wandb_group,
        dataset_artifact=args.dataset_artifact,
    )
    summary = result["summary"]
    hw = summary["hardware"]
    best_scaler = summary["subgroup1_scaler_ablation"]["best_scaler"]
    rbf_low8 = summary["subgroup3_feature_comparison"]["rbf_low_level_8"]
    rbf_all18 = summary["subgroup3_feature_comparison"]["rbf_all_18"]
    print(
        f"[exp02-classical-svm] Completed ({'dry-run' if args.dry_run else 'full'}) | "
        f"CPUs={hw['cpu_count']} n_jobs={hw['n_jobs_effective']} cache={hw['cache_size_mb']}MB | "
        f"best_scaler={best_scaler}"
    )
    print(
        f"[exp02-classical-svm] Holdout RBF (8 raw): ROC-AUC={rbf_low8['roc_auc']:.4f}, "
        f"Acc={rbf_low8['accuracy']:.4f}, Brier={rbf_low8['brier_score']:.4f} | "
        f"RBF (18 all): ROC-AUC={rbf_all18['roc_auc']:.4f}, "
        f"Acc={rbf_all18['accuracy']:.4f}, Brier={rbf_all18['brier_score']:.4f}"
    )
    print(f"[exp02-classical-svm] Output directory: {summary['paths']['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
