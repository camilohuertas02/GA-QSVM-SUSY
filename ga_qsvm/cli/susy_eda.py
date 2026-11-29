from __future__ import annotations

import argparse
import os

from ga_qsvm.experiments.susy_eda import run_susy_eda

DEFAULT_WANDB_ENTITY = "isabeln-universidaddistrital"


def _env_or_default(var_name: str, default: str) -> str:
    return os.environ.get(var_name, "").strip() or default


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Experiment 1 (exp01-eda-susy): Reproducible EDA and benchmark dataset generation for SUSY."
    )
    parser.add_argument(
        "--input",
        default="data/susy/SUSY.csv.gz",
        help="Path to raw headerless SUSY.csv.gz (default: data/susy/SUSY.csv.gz).",
    )
    parser.add_argument(
        "--output-dir",
        default="results/exp01_eda_susy",
        help="Output directory for tables/, figures/, datasets/ and eda_summary.json.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed (default: 42).")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=250_000,
        help="CSV streaming chunk size in rows (default: 250000).",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional cap on rows read from input (useful for quick tests).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fast validation mode (~20,000 rows, scaled split sizes, W&B dry-run tag).",
    )
    parser.add_argument(
        "--wandb-project",
        default=_env_or_default("WANDB_PROJECT", "GA-QSVM-SUSY"),
        help="W&B project name (default: WANDB_PROJECT or GA-QSVM-SUSY).",
    )
    parser.add_argument(
        "--wandb-group",
        default=_env_or_default("WANDB_RUN_GROUP", "exp01-eda-susy"),
        help="W&B run group (default: WANDB_RUN_GROUP or exp01-eda-susy).",
    )
    parser.add_argument(
        "--wandb-job-type",
        default="full-eda",
        help="W&B job type (default: full-eda).",
    )
    parser.add_argument(
        "--wandb-entity",
        default=_env_or_default("WANDB_ENTITY", DEFAULT_WANDB_ENTITY),
        help=f"W&B entity (default: WANDB_ENTITY or {DEFAULT_WANDB_ENTITY}).",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Weights & Biases logging and artifact upload.",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    job_type = "dry-run-eda" if args.dry_run and args.wandb_job_type == "full-eda" else args.wandb_job_type
    result = run_susy_eda(
        input_path=args.input,
        output_dir=args.output_dir,
        seed=args.seed,
        chunk_size=args.chunk_size,
        max_rows=args.max_rows,
        dry_run=args.dry_run,
        enable_wandb=not args.no_wandb,
        wandb_project=args.wandb_project,
        wandb_group=args.wandb_group,
        wandb_job_type=job_type,
        wandb_entity=args.wandb_entity,
    )
    summary = result["summary"]
    pop = summary["population"]
    print(
        f"[exp01-eda-susy] Completed ({'dry-run' if args.dry_run else 'full'}): "
        f"N={pop['total_rows']:,} (signal={pop['signal_pct']:.2f}%, bg={pop['background_pct']:.2f}%)"
    )
    print(f"[exp01-eda-susy] Output directory: {result['output_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
