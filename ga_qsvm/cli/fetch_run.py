from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Any, Callable

DEFAULT_WANDB_ENTITY = "isabeln-universidaddistrital"


def _default_entity() -> str:
    return os.environ.get("WANDB_ENTITY", "").strip() or DEFAULT_WANDB_ENTITY


def _sanitize_dir_name(name: str) -> str:
    sanitized = re.sub(r"[^a-zA-Z0-9_.-]+", "_", name).strip("_.")
    return sanitized or "artifact"


def resolve_run_path(
    *,
    run_path: str | None = None,
    entity: str | None = None,
    project: str | None = None,
    run_id: str | None = None,
) -> str:
    resolved_entity = (entity or "").strip() or _default_entity()
    if run_path:
        parts = [part for part in run_path.strip().split("/") if part]
        if len(parts) == 3:
            return "/".join(parts)
        if len(parts) == 2:
            return f"{resolved_entity}/{parts[0]}/{parts[1]}"
        raise ValueError(
            f"Invalid --run-path '{run_path}'. Expected '<entity>/<project>/<run_id>' or '<project>/<run_id>'."
        )
    if project and run_id:
        return f"{resolved_entity}/{project.strip()}/{run_id.strip()}"
    raise ValueError("Provide either --run-path, both --project and --run-id, or --artifact.")


def resolve_artifact_ref(*, artifact: str, entity: str | None = None) -> str:
    resolved_entity = (entity or "").strip() or _default_entity()
    parts = [part for part in artifact.strip().split("/") if part]
    if len(parts) == 3:
        return "/".join(parts)
    if len(parts) == 2:
        return f"{resolved_entity}/{parts[0]}/{parts[1]}"
    raise ValueError(
        f"Invalid --artifact '{artifact}'. Expected '<entity>/<project>/<artifact_name>:<version>' "
        "or '<project>/<artifact_name>:<version>'."
    )


def _list_downloaded_files(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    return sorted(
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file()
    )


def fetch_from_wandb(
    *,
    run_path: str | None = None,
    entity: str | None = None,
    project: str | None = None,
    run_id: str | None = None,
    artifact: str | None = None,
    artifact_type: str | None = None,
    output_dir: str | Path = "results/downloaded",
    api_factory: Callable[[], Any] | None = None,
) -> list[dict[str, Any]]:
    if artifact and (run_path or project or run_id):
        raise ValueError("Use either --artifact OR --run-path/--project+--run-id, not both.")

    if api_factory is None:
        import wandb

        api = wandb.Api()
    else:
        api = api_factory()

    base_output = Path(output_dir)
    downloaded: list[dict[str, Any]] = []

    if artifact:
        ref = resolve_artifact_ref(artifact=artifact, entity=entity)
        art = api.artifact(ref)
        art_name = getattr(art, "name", ref.split("/")[-1])
        target_dir = base_output / _sanitize_dir_name(art_name)
        target_dir.mkdir(parents=True, exist_ok=True)
        resolved_dir = Path(art.download(root=str(target_dir)))
        files = _list_downloaded_files(resolved_dir)
        downloaded.append(
            {
                "name": art_name,
                "type": getattr(art, "type", ""),
                "dir": resolved_dir,
                "files": files,
                "has_pareto_history": (resolved_dir / "pareto_history.json").is_file(),
            }
        )
        return downloaded

    full_run_path = resolve_run_path(
        run_path=run_path,
        entity=entity,
        project=project,
        run_id=run_id,
    )
    run = api.run(full_run_path)
    artifacts = list(run.logged_artifacts())
    if artifact_type:
        artifacts = [art for art in artifacts if getattr(art, "type", None) == artifact_type]

    run_folder = _sanitize_dir_name(getattr(run, "id", full_run_path.split("/")[-1]))
    for idx, art in enumerate(artifacts):
        art_name = getattr(art, "name", f"artifact_{idx}")
        if len(artifacts) == 1:
            target_dir = base_output / run_folder
        else:
            target_dir = base_output / run_folder / _sanitize_dir_name(art_name)
        target_dir.mkdir(parents=True, exist_ok=True)
        resolved_dir = Path(art.download(root=str(target_dir)))
        files = _list_downloaded_files(resolved_dir)
        downloaded.append(
            {
                "name": art_name,
                "type": getattr(art, "type", ""),
                "dir": resolved_dir,
                "files": files,
                "has_pareto_history": (resolved_dir / "pareto_history.json").is_file(),
            }
        )
    return downloaded


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download GA-QSVM run or benchmark artifacts from Weights & Biases."
    )
    parser.add_argument(
        "--run-path",
        help="Full W&B run path '<entity>/<project>/<run_id>' (or '<project>/<run_id>').",
    )
    parser.add_argument(
        "--entity",
        default=_default_entity(),
        help=f"W&B entity (default: {DEFAULT_WANDB_ENTITY} or WANDB_ENTITY env var).",
    )
    parser.add_argument("--project", help="W&B project name (used with --run-id).")
    parser.add_argument("--run-id", help="W&B run ID (used with --project).")
    parser.add_argument(
        "--artifact",
        help="Direct artifact reference '<entity>/<project>/<artifact_name>:<version>'.",
    )
    parser.add_argument(
        "--artifact-type",
        help="Optional artifact type filter when downloading from a run (e.g. ga-qsvm-run).",
    )
    parser.add_argument(
        "--output-dir",
        default="results/downloaded",
        help="Destination directory for downloaded artifacts (default: results/downloaded).",
    )
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        results = fetch_from_wandb(
            run_path=args.run_path,
            entity=args.entity,
            project=args.project,
            run_id=args.run_id,
            artifact=args.artifact,
            artifact_type=args.artifact_type,
            output_dir=args.output_dir,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if not results:
        print("No artifacts found for the requested W&B run.")
        return 0

    for item in results:
        print(f"Downloaded artifact: {item['name']} (type={item['type']})")
        print(f"  Directory: {item['dir']}")
        if item["files"]:
            for rel_file in item["files"]:
                print(f"  - {rel_file}")
        if item["has_pareto_history"]:
            print(
                f"  Pareto analysis: uv run python -m ga_qsvm.experiments.pareto_analysis --dir {item['dir']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
