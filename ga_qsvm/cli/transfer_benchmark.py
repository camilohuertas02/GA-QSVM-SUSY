import argparse

from ga_qsvm.experiments.transfer_benchmark import run_transfer_benchmark


def build_parser():
    parser = argparse.ArgumentParser(description="Run frozen transfer benchmarks for Figure 7.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--preprocess", choices=["legacy", "paper"], default="legacy")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--n-features", type=int, default=7)
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-group")
    parser.add_argument("--wandb-name")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    run_transfer_benchmark(
        manifest=args.manifest,
        seeds=args.seeds,
        test_size=args.test_size,
        preprocess=args.preprocess,
        output_dir=args.output_dir,
        n_features=args.n_features,
        wandb_config=(
            {
                "project": args.wandb_project,
                "name": args.wandb_name,
                "group": args.wandb_group,
                "job_type": "transfer-benchmark",
                "config": {
                    "manifest": args.manifest,
                    "seeds": args.seeds,
                    "test_size": args.test_size,
                    "preprocess": args.preprocess,
                    "output_dir": args.output_dir,
                    "n_features": args.n_features,
                },
            }
            if args.wandb_project
            else None
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
