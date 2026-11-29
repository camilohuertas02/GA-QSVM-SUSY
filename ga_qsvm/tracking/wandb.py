from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterable

DEFAULT_TRAIN_ARTIFACT_FILES = (
    "best_circuit.qpy",
    "metadata.json",
    "funcs.json",
    "pareto_history.json",
)
DEFAULT_BENCHMARK_ARTIFACT_FILES = (
    "per_seed_results.csv",
    "summary.csv",
)


def _env_value(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def _is_wandb_disabled() -> bool:
    return os.environ.get("WANDB_MODE", "").strip().lower() == "disabled"


def _sanitize_artifact_name(name: str) -> str:
    sanitized = re.sub(r"[^a-zA-Z0-9_.-]+", "-", name).strip("-.")
    return sanitized or "ga-qsvm-artifact"


def build_train_wandb_config(
    dataset_name: str,
    params: dict[str, Any],
    machine_id: int,
    index: int,
    opt_mode: int | None = None,
) -> dict[str, Any]:
    kernel = params.get("kernel", "pqk")
    project = _env_value("WANDB_PROJECT") or (
        f"GA-QSVM-{dataset_name}-{kernel}-N{params['num_qubits']}-D{params['depth']}-C{params['num_circuit']}"
    )
    name = (
        f"n{params['num_qubits']}-c{params['num_cnot']}-D{params['depth']}"
        f"-C{params['num_circuit']}-g{params['num_generation']}"
        f"-p{round(params['prob_mutate'], 5)}-id{machine_id}"
    )
    config: dict[str, Any] = {**params, "dataset": dataset_name, "i": index}
    if opt_mode is not None:
        name = f"{name}-m{opt_mode}"
        config["opt_mode"] = opt_mode

    wandb_config: dict[str, Any] = {
        "project": project,
        "name": name,
        "config": config,
    }
    entity = _env_value("WANDB_ENTITY")
    if entity is not None:
        wandb_config["entity"] = entity
    group = _env_value("WANDB_RUN_GROUP")
    if group is not None:
        wandb_config["group"] = group
    return wandb_config


def _resolve_wandb_and_run(wandb_module: Any = None, run: Any = None) -> tuple[Any, Any] | tuple[None, None]:
    if _is_wandb_disabled():
        return None, None
    wb = wandb_module
    if wb is None:
        try:
            import wandb as wb  # type: ignore[no-redef]
        except Exception:
            return None, None
    active_run = run if run is not None else getattr(wb, "run", None)
    if active_run is None:
        return None, None
    if getattr(wb, "Artifact", None) is None:
        return None, None
    log_fn = getattr(active_run, "log_artifact", None) or getattr(wb, "log_artifact", None)
    if log_fn is None:
        return None, None
    return wb, active_run


def _log_files_artifact(
    *,
    artifact_name: str,
    artifact_type: str,
    files: Iterable[Path],
    metadata: dict[str, Any] | None = None,
    wandb_module: Any = None,
    run: Any = None,
) -> Any:
    wb, active_run = _resolve_wandb_and_run(wandb_module=wandb_module, run=run)
    if wb is None or active_run is None:
        return None

    unique_files: list[Path] = []
    seen_resolved: set[Path] = set()
    for file_path in files:
        path = Path(file_path)
        if not path.is_file():
            continue
        resolved = path.resolve()
        if resolved in seen_resolved:
            continue
        seen_resolved.add(resolved)
        unique_files.append(path)

    if not unique_files:
        return None

    artifact = wb.Artifact(
        name=_sanitize_artifact_name(artifact_name),
        type=artifact_type,
        metadata=metadata or {},
    )
    used_names: set[str] = set()
    for path in unique_files:
        entry_name = path.name
        if entry_name in used_names:
            entry_name = f"{path.parent.name}_{path.name}"
        used_names.add(entry_name)
        artifact.add_file(str(path), name=entry_name)

    log_fn = getattr(active_run, "log_artifact", None) or getattr(wb, "log_artifact", None)
    log_fn(artifact)
    return artifact


def log_train_run_artifact(
    run_dir: str | Path,
    *,
    artifact_name: str | None = None,
    metadata: dict[str, Any] | None = None,
    include_all_circuits: bool = False,
    wandb_module: Any = None,
    run: Any = None,
) -> Any:
    """Upload key GA-QSVM training outputs to W&B as an artifact (type='ga-qsvm-run')."""
    directory = Path(run_dir)
    if not directory.is_dir():
        return None

    if include_all_circuits:
        candidate_files = sorted(path for path in directory.iterdir() if path.is_file())
    else:
        candidate_files = [directory / filename for filename in DEFAULT_TRAIN_ARTIFACT_FILES]

    wb, active_run = _resolve_wandb_and_run(wandb_module=wandb_module, run=run)
    if wb is None or active_run is None:
        return None

    default_name = getattr(active_run, "name", None) or directory.name
    return _log_files_artifact(
        artifact_name=artifact_name or f"{default_name}-run",
        artifact_type="ga-qsvm-run",
        files=candidate_files,
        metadata=metadata,
        wandb_module=wb,
        run=active_run,
    )


def log_benchmark_artifact(
    output_dir: str | Path,
    *,
    manifest: str | Path | None = None,
    artifact_name: str | None = None,
    extra_files: Iterable[str | Path] | None = None,
    metadata: dict[str, Any] | None = None,
    wandb_module: Any = None,
    run: Any = None,
) -> Any:
    """Upload benchmark CSV summaries and manifests to W&B as an artifact (type='ga-qsvm-benchmark')."""
    directory = Path(output_dir)
    candidate_files: list[Path] = [directory / filename for filename in DEFAULT_BENCHMARK_ARTIFACT_FILES]
    if manifest is not None:
        candidate_files.append(Path(manifest))
    if extra_files is not None:
        candidate_files.extend(Path(path) for path in extra_files)

    wb, active_run = _resolve_wandb_and_run(wandb_module=wandb_module, run=run)
    if wb is None or active_run is None:
        return None

    default_name = getattr(active_run, "name", None) or directory.name
    return _log_files_artifact(
        artifact_name=artifact_name or f"{default_name}-benchmark",
        artifact_type="ga-qsvm-benchmark",
        files=candidate_files,
        metadata=metadata,
        wandb_module=wb,
        run=active_run,
    )
