from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from scipy.stats import binomtest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, RobustScaler, StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.utils.validation import check_array, check_is_fitted

from ga_qsvm.datasets.susy import (
    SUSY_ALL_FEATURES,
    SUSY_COLUMNS,
    SUSY_LOW_LEVEL_FEATURES,
    SUSY_TARGET_COLUMN,
    compute_file_sha256,
)

DEFAULT_WANDB_ENTITY = "isabeln-universidaddistrital"
DEFAULT_WANDB_PROJECT = "GA-QSVM-SUSY"
DEFAULT_WANDB_GROUP = "exp02-classical-svm"
DEFAULT_DATASET_ARTIFACT = "susy-benchmark-datasets:latest"
DEFAULT_RESULTS_ARTIFACT = "exp02-svm-results"
DEFAULT_DATASET_DIR = "results/exp01_eda_susy/datasets"
DEFAULT_OUTPUT_DIR = "results/exp02_classical_svm"

REQUIRED_DATASET_FILES: tuple[str, ...] = (
    "susy_test_holdout_10k_stratified.csv",
    "susy_dev_50k_stratified.csv",
    "susy_quantum_pool_5k_balanced.csv",
    "susy_quantum_pool_2k_balanced.csv",
)

MANIFEST_FILENAME = "dataset_manifest.json"
DEFAULT_FALLBACK_RAM_MB = 8192.0
MAX_ITER_SAFEGUARD_GRID = 150_000
MAX_ITER_SAFEGUARD_FINAL = 500_000
MAX_ITER_SAFEGUARD_GRID_DRY_RUN = 15_000
MAX_ITER_SAFEGUARD_FINAL_DRY_RUN = 50_000
SAFE_MAX_ITER = MAX_ITER_SAFEGUARD_GRID

BG_COLOR = "#1f77b4"
SIG_COLOR = "#d62728"
KERNEL_COLORS: dict[str, str] = {
    "rbf": "#1f77b4",
    "poly": "#2ca02c",
    "sigmoid": "#9467bd",
    "linear": "#d62728",
}
KERNEL_DISPLAY_NAMES: dict[str, str] = {
    "rbf": "RBF",
    "poly": "Poly",
    "sigmoid": "Sigmoid",
    "linear": "Linear",
}
SCALER_DISPLAY_NAMES: dict[str, str] = {
    "standard": "StandardScaler",
    "minmax_2pi": r"MinMax$(0, 2\pi)$",
    "robust": "RobustScaler",
    "p01_p99_minmax_2pi": r"P01--P99 Clip + MinMax$(0, 2\pi)$",
    "quantile_normal": "Quantile (Normal)",
    "quantile_uniform": "Quantile (Uniform)",
}
SCALER_PLAIN_NAMES: dict[str, str] = {
    "standard": "StandardScaler",
    "minmax_2pi": "MinMaxScaler((0, 2pi))",
    "robust": "RobustScaler",
    "p01_p99_minmax_2pi": "P01-P99 Clip + MinMax((0, 2pi))",
    "quantile_normal": "QuantileTransformer(normal)",
    "quantile_uniform": "QuantileTransformer(uniform)",
}


# ---------------------------------------------------------------------------
# Custom leak-free preprocessor
# ---------------------------------------------------------------------------


class PercentileClipMinMaxScaler(BaseEstimator, TransformerMixin):
    """Clip each feature to [P_low, P_high] fitted strictly on X_train, then scale to feature_range."""

    def __init__(
        self,
        low_percentile: float = 1.0,
        high_percentile: float = 99.0,
        feature_range: tuple[float, float] = (0.0, 2.0 * math.pi),
    ) -> None:
        self.low_percentile = low_percentile
        self.high_percentile = high_percentile
        self.feature_range = feature_range

    def fit(self, X: Any, y: Any = None) -> PercentileClipMinMaxScaler:
        if not (0.0 <= self.low_percentile < self.high_percentile <= 100.0):
            raise ValueError(
                f"Invalid percentile range: ({self.low_percentile}, {self.high_percentile})."
            )
        low_r, high_r = self.feature_range
        if not (low_r < high_r):
            raise ValueError(f"feature_range must satisfy min < max, got {self.feature_range}.")

        X_arr = check_array(X, dtype=np.float64, ensure_2d=True)
        self.n_features_in_ = int(X_arr.shape[1])
        self.lower_bounds_ = np.percentile(X_arr, self.low_percentile, axis=0)
        self.upper_bounds_ = np.percentile(X_arr, self.high_percentile, axis=0)
        span = self.upper_bounds_ - self.lower_bounds_
        safe_span = np.where(span > 0.0, span, 1.0)
        self.scale_ = np.where(span > 0.0, (high_r - low_r) / safe_span, 0.0)
        return self

    def transform(self, X: Any) -> np.ndarray:
        check_is_fitted(self, ["lower_bounds_", "upper_bounds_", "scale_"])
        X_arr = check_array(X, dtype=np.float64, ensure_2d=True)
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X_arr.shape[1]} features, but PercentileClipMinMaxScaler "
                f"is expecting {self.n_features_in_} features."
            )
        low_r, high_r = self.feature_range
        clipped = np.clip(X_arr, self.lower_bounds_, self.upper_bounds_)
        scaled = low_r + (clipped - self.lower_bounds_) * self.scale_
        return np.clip(scaled, low_r, high_r)


# ---------------------------------------------------------------------------
# Portable paths & LaTeX/CSV serialization helpers
# ---------------------------------------------------------------------------


def _to_portable_path(path: str | Path, *, reference_dir: Path | None = None) -> str:
    """Return a portable POSIX relative path, never an absolute machine path."""
    raw = Path(path)
    if not raw.is_absolute():
        return raw.as_posix()
    cwd = Path.cwd().resolve()
    resolved = raw.resolve()
    try:
        return resolved.relative_to(cwd).as_posix()
    except ValueError:
        pass
    if reference_dir is not None:
        ref = reference_dir.resolve()
        try:
            return resolved.relative_to(ref).as_posix()
        except ValueError:
            rel = Path(os.path.relpath(resolved, start=ref)).as_posix()
            if not rel.startswith("/"):
                return rel
    return raw.name


def _escape_latex(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _format_latex_cell(value: Any) -> str:
    if value is None:
        return "--"
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            return "--"
        if fval != 0.0 and abs(fval) < 1e-4:
            return f"{fval:.2e}"
        return f"{fval:.4f}"
    return _escape_latex(str(value))


def _write_table_csv_and_tex(
    df: pd.DataFrame,
    csv_path: Path,
    tex_path: Path,
    *,
    caption: str,
    label: str,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    col_align = ["r" if pd.api.types.is_numeric_dtype(df[col]) else "l" for col in df.columns]
    align_spec = "".join(col_align)
    header = " & ".join(_escape_latex(col) for col in df.columns) + r" \\"
    body_lines = [
        " & ".join(_format_latex_cell(val) for val in row) + r" \\"
        for row in df.itertuples(index=False, name=None)
    ]

    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{_escape_latex(caption)}}}",
        rf"\label{{{label}}}",
        rf"\begin{{tabular}}{{{align_spec}}}",
        r"\toprule",
        header,
        r"\midrule",
        *body_lines,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    tex_path.write_text("\n".join(tex_lines), encoding="utf-8")


def _json_sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, Path):
        return _to_portable_path(obj)
    return obj


# ---------------------------------------------------------------------------
# Hardware configuration & safe parallelism
# ---------------------------------------------------------------------------


def _cpu_reserve(cpu_count: int) -> int:
    if cpu_count >= 64:
        return 8
    if cpu_count >= 16:
        return 4
    if cpu_count >= 8:
        return 2
    return 1


def resolve_safe_n_jobs(
    requested: str | int | None = "auto",
    cpu_count: int | None = None,
) -> int:
    """Resolve effective worker count while preserving OS/AnyDesk headroom."""
    detected = max(1, int(cpu_count) if cpu_count is not None else int(os.cpu_count() or 1))
    reserve = _cpu_reserve(detected)
    max_safe = max(1, detected - reserve)

    req_value: str | int | None = requested
    if req_value is None or (isinstance(req_value, str) and not req_value.strip()):
        env_req = os.environ.get("N_JOBS", "").strip() or os.environ.get("GA_QSVM_MAX_WORKERS", "").strip()
        req_value = env_req or "auto"

    if isinstance(req_value, str) and req_value.strip().lower() == "auto":
        if detected >= 32:
            return min(max_safe, max(1, detected // 2))
        return max_safe

    try:
        req_int = int(req_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid n_jobs value '{requested}': expected 'auto' or positive integer.") from exc

    if req_int < 1:
        raise ValueError(f"n_jobs must be >= 1 or 'auto', got {req_int}.")

    if req_int > max_safe:
        msg = (
            f"[exp02] WARNING: requested n_jobs exceeds safe headroom; capping workers | "
            f"CPUs detectados: {detected} | Solicitados: {req_int} | Efectivos: {max_safe}"
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        print(msg, file=sys.stderr)
        return max_safe

    return req_int


def detect_total_ram_mb() -> float:
    """Portably detect total system RAM in MB without requiring psutil."""
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            for line in meminfo.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        kb = float(parts[1])
                        if kb > 0:
                            return kb / 1024.0
        except OSError:
            pass

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if isinstance(page_size, int) and isinstance(phys_pages, int) and page_size > 0 and phys_pages > 0:
            return float(page_size * phys_pages) / (1024.0 * 1024.0)
    except (AttributeError, ValueError, OSError):
        pass

    return DEFAULT_FALLBACK_RAM_MB


def resolve_cache_size_mb(
    requested: str | int | float | None = "auto",
    *,
    n_jobs_effective: int,
    total_ram_mb: float | None = None,
) -> int:
    """Compute dynamic per-worker libsvm cache budget in MB."""
    ram_mb = float(total_ram_mb) if total_ram_mb is not None else detect_total_ram_mb()
    if requested is None or (isinstance(requested, str) and requested.strip().lower() in ("", "auto")):
        budget = int(0.35 * ram_mb / max(1, int(n_jobs_effective)))
        return min(1500, max(200, budget))

    try:
        val = int(float(requested))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid cache_size_mb '{requested}': expected 'auto' or positive number.") from exc
    if val < 1:
        raise ValueError(f"cache_size_mb must be >= 1, got {val}.")
    return val


def configure_blas_threads(n_jobs_effective: int) -> None:
    """Prevent BLAS/OpenMP oversubscription when running parallel workers."""
    if n_jobs_effective > 1:
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[var] = "1"


def resolve_hardware_config(
    *,
    n_jobs: str | int | None = "auto",
    cache_size_mb: str | int | float | None = "auto",
    cpu_count: int | None = None,
    total_ram_mb: float | None = None,
) -> dict[str, Any]:
    detected_cpus = max(1, int(cpu_count) if cpu_count is not None else int(os.cpu_count() or 1))
    req_raw = n_jobs
    if req_raw is None or (isinstance(req_raw, str) and not req_raw.strip()):
        req_raw = os.environ.get("N_JOBS", "").strip() or os.environ.get("GA_QSVM_MAX_WORKERS", "").strip() or "auto"
    n_jobs_effective = resolve_safe_n_jobs(req_raw, cpu_count=detected_cpus)
    ram_mb = float(total_ram_mb) if total_ram_mb is not None else detect_total_ram_mb()
    cache_mb = resolve_cache_size_mb(cache_size_mb, n_jobs_effective=n_jobs_effective, total_ram_mb=ram_mb)
    configure_blas_threads(n_jobs_effective)

    return {
        "cpu_count": detected_cpus,
        "n_jobs_requested": str(req_raw),
        "n_jobs_effective": int(n_jobs_effective),
        "ram_gb": round(ram_mb / 1024.0, 2),
        "cache_size_mb": int(cache_mb),
    }


# ---------------------------------------------------------------------------
# Dataset resolution, W&B Artifact fallback download, and SHA-256 verification
# ---------------------------------------------------------------------------


def _dataset_files_complete(dataset_dir: Path) -> bool:
    manifest = dataset_dir / MANIFEST_FILENAME
    if not manifest.is_file():
        return False
    return all((dataset_dir / fname).is_file() for fname in REQUIRED_DATASET_FILES)


def _download_datasets_from_wandb(
    dataset_dir: Path,
    *,
    wandb_entity: str,
    wandb_project: str,
    artifact_ref: str = DEFAULT_DATASET_ARTIFACT,
    wandb_module: Any = None,
) -> None:
    if os.environ.get("WANDB_MODE", "").strip().lower() == "disabled":
        raise FileNotFoundError(
            f"Official SUSY datasets not found in '{dataset_dir}' and WANDB_MODE=disabled prevents download."
        )

    wb = wandb_module
    if wb is None:
        try:
            import wandb as wb  # type: ignore[no-redef]
        except Exception as exc:
            raise FileNotFoundError(
                f"Official SUSY datasets missing in '{dataset_dir}' and wandb is unavailable: {exc}"
            ) from exc

    full_ref = artifact_ref if "/" in artifact_ref else f"{wandb_entity}/{wandb_project}/{artifact_ref}"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    api = wb.Api()
    artifact = api.artifact(full_ref)
    downloaded_root = Path(artifact.download(root=str(dataset_dir)))

    # exp01 artifact may store files under a nested datasets/ subdirectory
    nested_dir = downloaded_root / "datasets"
    if nested_dir.is_dir():
        for name in (MANIFEST_FILENAME, *REQUIRED_DATASET_FILES):
            src = nested_dir / name
            dst = dataset_dir / name
            if src.is_file() and not dst.is_file():
                shutil.copy2(src, dst)


def verify_dataset_manifest(dataset_dir: str | Path) -> dict[str, Any]:
    """Verify SHA-256 digests of all 4 required SUSY CSV splits against dataset_manifest.json."""
    root = Path(dataset_dir)
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("datasets", [])
    by_filename = {entry["filename"]: entry for entry in entries if "filename" in entry}

    verified: dict[str, dict[str, Any]] = {}
    for filename in REQUIRED_DATASET_FILES:
        if filename not in by_filename:
            raise ValueError(f"Required dataset '{filename}' is missing from {MANIFEST_FILENAME}.")
        csv_path = root / filename
        if not csv_path.is_file():
            raise FileNotFoundError(f"Required dataset CSV not found: {csv_path}")
        expected_sha = str(by_filename[filename]["sha256"]).strip().lower()
        actual_sha = compute_file_sha256(csv_path).lower()
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 verification failed for '{filename}': "
                f"expected {expected_sha}, got {actual_sha}."
            )
        verified[filename] = {
            "id": by_filename[filename].get("id", filename),
            "filename": filename,
            "sha256": actual_sha,
            "num_rows": int(by_filename[filename].get("num_rows", 0)),
        }

    return {
        "manifest": manifest,
        "verified_files": verified,
    }


def resolve_and_load_datasets(
    dataset_dir: str | Path,
    *,
    wandb_entity: str = DEFAULT_WANDB_ENTITY,
    wandb_project: str = DEFAULT_WANDB_PROJECT,
    dataset_artifact: str = DEFAULT_DATASET_ARTIFACT,
    wandb_module: Any = None,
) -> dict[str, Any]:
    """Locate (or fetch from W&B), verify SHA-256, and load the canonical SUSY benchmark splits."""
    root = Path(dataset_dir)
    if not _dataset_files_complete(root):
        _download_datasets_from_wandb(
            root,
            wandb_entity=wandb_entity,
            wandb_project=wandb_project,
            artifact_ref=dataset_artifact,
            wandb_module=wandb_module,
        )

    verification = verify_dataset_manifest(root)

    frames: dict[str, pd.DataFrame] = {}
    key_map = {
        "holdout_10k": "susy_test_holdout_10k_stratified.csv",
        "dev_50k": "susy_dev_50k_stratified.csv",
        "quantum_5k": "susy_quantum_pool_5k_balanced.csv",
        "quantum_2k": "susy_quantum_pool_2k_balanced.csv",
    }
    for key, filename in key_map.items():
        df = pd.read_csv(root / filename)
        missing_cols = [c for c in SUSY_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Dataset '{filename}' missing canonical SUSY columns: {missing_cols}")
        df[SUSY_TARGET_COLUMN] = np.rint(df[SUSY_TARGET_COLUMN].to_numpy(dtype=np.float64)).astype(np.int8)
        frames[key] = df

    return {
        "frames": frames,
        "manifest": verification["manifest"],
        "verified_files": verification["verified_files"],
    }


# ---------------------------------------------------------------------------
# Pipelines, evaluation metrics, support vector counting, statistical tests
# ---------------------------------------------------------------------------


def build_scaler(scaler_key: str, *, seed: int = 42, n_quantiles: int = 1000) -> BaseEstimator:
    if scaler_key == "standard":
        return StandardScaler()
    if scaler_key == "minmax_2pi":
        return MinMaxScaler(feature_range=(0.0, 2.0 * math.pi))
    if scaler_key == "robust":
        return RobustScaler()
    if scaler_key == "p01_p99_minmax_2pi":
        return PercentileClipMinMaxScaler(
            low_percentile=1.0,
            high_percentile=99.0,
            feature_range=(0.0, 2.0 * math.pi),
        )
    if scaler_key == "quantile_normal":
        return QuantileTransformer(
            n_quantiles=n_quantiles,
            output_distribution="normal",
            random_state=seed,
        )
    if scaler_key == "quantile_uniform":
        return QuantileTransformer(
            n_quantiles=n_quantiles,
            output_distribution="uniform",
            random_state=seed,
        )
    raise ValueError(f"Unknown scaler_key: {scaler_key}")


def build_svm_estimator(
    kernel: str,
    params: dict[str, Any],
    *,
    cache_size_mb: int,
    seed: int = 42,
    max_iter: int = SAFE_MAX_ITER,
) -> BaseEstimator:
    class_weight = params.get("class_weight", None)
    C = float(params["C"])
    if kernel == "linear":
        return LinearSVC(
            C=C,
            dual="auto",
            class_weight=class_weight,
            max_iter=max_iter,
            random_state=seed,
        )
    if kernel == "rbf":
        return SVC(
            kernel="rbf",
            C=C,
            gamma=params["gamma"],
            class_weight=class_weight,
            probability=False,
            cache_size=cache_size_mb,
            random_state=seed,
        )
    if kernel == "poly":
        return SVC(
            kernel="poly",
            C=C,
            degree=int(params["degree"]),
            gamma=params["gamma"],
            coef0=float(params["coef0"]),
            class_weight=class_weight,
            probability=False,
            max_iter=max_iter,
            cache_size=cache_size_mb,
            random_state=seed,
        )
    if kernel == "sigmoid":
        return SVC(
            kernel="sigmoid",
            C=C,
            gamma=params["gamma"],
            coef0=float(params["coef0"]),
            class_weight=class_weight,
            probability=False,
            max_iter=max_iter,
            cache_size=cache_size_mb,
            random_state=seed,
        )
    raise ValueError(f"Unsupported kernel: {kernel}")


def build_svm_pipeline(
    scaler_key: str,
    kernel: str,
    params: dict[str, Any],
    *,
    cache_size_mb: int,
    seed: int = 42,
    n_quantiles: int = 1000,
    max_iter: int = SAFE_MAX_ITER,
) -> Pipeline:
    scaler = build_scaler(scaler_key, seed=seed, n_quantiles=n_quantiles)
    clf = build_svm_estimator(
        kernel,
        params,
        cache_size_mb=cache_size_mb,
        seed=seed,
        max_iter=max_iter,
    )
    return Pipeline([("scaler", scaler), ("svm", clf)])


def _count_support_vectors(pipeline: Pipeline, X_train: np.ndarray, y_train: np.ndarray) -> tuple[int, float]:
    clf = pipeline.named_steps["svm"]
    n_train = len(y_train)
    if n_train == 0:
        return 0, 0.0
    if isinstance(clf, SVC):
        n_sv = int(np.sum(clf.n_support_))
        return n_sv, float(n_sv / n_train)
    if isinstance(clf, LinearSVC):
        y_signed = np.where(y_train == 1, 1.0, -1.0)
        margins = y_signed * pipeline.decision_function(X_train)
        n_sv = int(np.sum(margins <= 1.0 + 1e-3))
        return n_sv, float(n_sv / n_train)
    return 0, 0.0


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    *,
    brier_score: float = math.nan,
    n_support_vectors: int = 0,
    support_vector_ratio: float = math.nan,
    fit_time_s: float = math.nan,
    predict_time_s: float = math.nan,
) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score) if brier_score is not None else math.nan,
        "n_support_vectors": int(n_support_vectors),
        "support_vector_ratio": float(support_vector_ratio),
        "fit_time_s": float(fit_time_s),
        "predict_time_s": float(predict_time_s),
    }


def _fit_and_score_single(
    pipeline: Pipeline,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    force_single_thread: bool = False,
) -> dict[str, Any]:
    if force_single_thread:
        configure_blas_threads(2)

    hit_max_iter = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_time_s = time.perf_counter() - t0
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            hit_max_iter = True

    clf = pipeline.named_steps["svm"]
    if isinstance(clf, SVC) and int(getattr(clf, "fit_status_", 0)) != 0:
        hit_max_iter = True
    elif isinstance(clf, LinearSVC):
        n_iter = getattr(clf, "n_iter_", 0)
        max_iter = getattr(clf, "max_iter", SAFE_MAX_ITER)
        if max_iter > 0 and int(np.max(n_iter)) >= int(max_iter):
            hit_max_iter = True

    t1 = time.perf_counter()
    scores = pipeline.decision_function(X_eval)
    y_pred = (scores >= 0.0).astype(np.int8)
    predict_time_s = time.perf_counter() - t1

    n_sv, sv_ratio = _count_support_vectors(pipeline, X_train, y_train)
    metrics = _compute_classification_metrics(
        y_eval,
        y_pred,
        scores,
        brier_score=math.nan,
        n_support_vectors=n_sv,
        support_vector_ratio=sv_ratio,
        fit_time_s=fit_time_s,
        predict_time_s=predict_time_s,
    )
    metrics["hit_max_iter"] = bool(hit_max_iter)
    return metrics


def _bootstrap_metric_cis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    acc_vals: list[float] = []
    bacc_vals: list[float] = []
    roc_vals: list[float] = []
    pr_vals: list[float] = []
    f1_vals: list[float] = []

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        if np.all(yb == yb[0]):
            continue
        ypb = y_pred[idx]
        sb = scores[idx]
        acc_vals.append(float(accuracy_score(yb, ypb)))
        bacc_vals.append(float(balanced_accuracy_score(yb, ypb)))
        roc_vals.append(float(roc_auc_score(yb, sb)))
        pr_vals.append(float(average_precision_score(yb, sb)))
        f1_vals.append(float(f1_score(yb, ypb, zero_division=0)))

    def _ci(vals: list[float]) -> tuple[float, float]:
        if not vals:
            return (math.nan, math.nan)
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return (float(lo), float(hi))

    return {
        "accuracy": _ci(acc_vals),
        "balanced_accuracy": _ci(bacc_vals),
        "roc_auc": _ci(roc_vals),
        "pr_auc": _ci(pr_vals),
        "f1": _ci(f1_vals),
    }


def exact_mcnemar_test(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
) -> dict[str, Any]:
    """Exact two-sided paired McNemar test on holdout predictions."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    n11 = int(np.sum(correct_a & correct_b))
    n10 = int(np.sum(correct_a & ~correct_b))
    n01 = int(np.sum(~correct_a & correct_b))
    n00 = int(np.sum(~correct_a & ~correct_b))
    discordant = n10 + n01
    if discordant == 0:
        p_value = 1.0
        chi2_cc = 0.0
    else:
        p_value = float(binomtest(min(n10, n01), n=discordant, p=0.5, alternative="two-sided").pvalue)
        chi2_cc = float(((abs(n10 - n01) - 1.0) ** 2) / discordant) if abs(n10 - n01) >= 1 else 0.0

    acc_a = float(np.mean(correct_a))
    acc_b = float(np.mean(correct_b))
    return {
        "acc_a": acc_a,
        "acc_b": acc_b,
        "acc_diff_b_minus_a": acc_b - acc_a,
        "n11_both_correct": n11,
        "n10_a_only": n10,
        "n01_b_only": n01,
        "n00_both_wrong": n00,
        "discordant": discordant,
        "chi2_cc": chi2_cc,
        "p_value_exact": p_value,
        "significant_0_05": bool(p_value < 0.05),
    }


def _stratified_subsample(
    df: pd.DataFrame,
    n_samples: int,
    *,
    seed: int,
) -> pd.DataFrame:
    if n_samples >= len(df):
        return df.reset_index(drop=True)
    idx_all = np.arange(len(df))
    y = df[SUSY_TARGET_COLUMN].to_numpy(dtype=np.int8)
    idx_sub, _ = train_test_split(
        idx_all,
        train_size=int(n_samples),
        stratify=y,
        random_state=seed,
    )
    return df.iloc[np.sort(idx_sub)].reset_index(drop=True)


def _extract_xy(df: pd.DataFrame, feature_cols: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    X = df[list(feature_cols)].to_numpy(dtype=np.float64, copy=True)
    y = df[SUSY_TARGET_COLUMN].to_numpy(dtype=np.int8, copy=True)
    return X, y


# ---------------------------------------------------------------------------
# Subgroup 1: Scaler Ablation (parallelized)
# ---------------------------------------------------------------------------


def _run_subgroup1_scaler_ablation(
    X_tune: np.ndarray,
    y_tune: np.ndarray,
    *,
    cv_splits: int,
    seed: int,
    n_jobs_effective: int,
    cache_size_mb: int,
) -> dict[str, Any]:
    scaler_keys = (
        "standard",
        "minmax_2pi",
        "robust",
        "p01_p99_minmax_2pi",
        "quantile_normal",
        "quantile_uniform",
    )
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(X_tune, y_tune))
    min_fold_train = min(len(tr) for tr, _ in folds)
    n_quantiles = min(1000, max(10, min_fold_train))

    tasks = [(skey, fold_idx, tr, va) for skey in scaler_keys for fold_idx, (tr, va) in enumerate(folds)]

    def _eval_task(skey: str, fold_idx: int, tr: np.ndarray, va: np.ndarray) -> dict[str, Any]:
        pipe = build_svm_pipeline(
            skey,
            "rbf",
            {"C": 1.0, "gamma": "scale", "class_weight": None},
            cache_size_mb=cache_size_mb,
            seed=seed,
            n_quantiles=n_quantiles,
        )
        m = _fit_and_score_single(
            pipe,
            X_tune[tr],
            y_tune[tr],
            X_tune[va],
            y_tune[va],
            force_single_thread=(n_jobs_effective > 1),
        )
        return {"scaler": skey, "fold": fold_idx, **m}

    fold_records = Parallel(n_jobs=n_jobs_effective)(
        delayed(_eval_task)(skey, fold_idx, tr, va) for skey, fold_idx, tr, va in tasks
    )
    fold_df = pd.DataFrame(fold_records)

    rows: list[dict[str, Any]] = []
    metric_cols = (
        "roc_auc",
        "pr_auc",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "precision",
        "recall",
        "n_support_vectors",
        "support_vector_ratio",
        "fit_time_s",
        "predict_time_s",
    )
    for skey in scaler_keys:
        sub = fold_df[fold_df["scaler"] == skey]
        row: dict[str, Any] = {
            "scaler_key": skey,
            "scaler_name": SCALER_PLAIN_NAMES[skey],
        }
        for col in metric_cols:
            row[f"{col}_mean"] = float(sub[col].mean())
            row[f"{col}_std"] = float(sub[col].std(ddof=1)) if len(sub) > 1 else math.nan
        row["brier_score_mean"] = math.nan
        rows.append(row)

    table_01 = pd.DataFrame(rows).sort_values("roc_auc_mean", ascending=False).reset_index(drop=True)
    best_by_roc = str(table_01.iloc[0]["scaler_key"])
    best_by_acc = str(table_01.sort_values("accuracy_mean", ascending=False).iloc[0]["scaler_key"])

    return {
        "table_01": table_01,
        "fold_df": fold_df,
        "best_scaler": best_by_roc,
        "best_scaler_by_accuracy": best_by_acc,
        "best_differs_by_accuracy": bool(best_by_roc != best_by_acc),
    }


# ---------------------------------------------------------------------------
# Subgroup 2: Kernel Grid Search + RBF Local Refinement + class_weight Ablation
# ---------------------------------------------------------------------------


def _evaluate_param_grid_cv(
    *,
    scaler_key: str,
    kernel: str,
    param_list: list[dict[str, Any]],
    X_tune: np.ndarray,
    y_tune: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    n_jobs_effective: int,
    cache_size_mb: int,
    max_iter: int = SAFE_MAX_ITER,
) -> pd.DataFrame:
    min_fold_train = min(len(tr) for tr, _ in folds)
    n_quantiles = min(1000, max(10, min_fold_train))
    tasks = [
        (cfg_idx, params, fold_idx, tr, va)
        for cfg_idx, params in enumerate(param_list)
        for fold_idx, (tr, va) in enumerate(folds)
    ]

    def _eval_one(
        cfg_idx: int,
        params: dict[str, Any],
        fold_idx: int,
        tr: np.ndarray,
        va: np.ndarray,
    ) -> dict[str, Any]:
        pipe = build_svm_pipeline(
            scaler_key,
            kernel,
            params,
            cache_size_mb=cache_size_mb,
            seed=seed,
            n_quantiles=n_quantiles,
            max_iter=max_iter,
        )
        m = _fit_and_score_single(
            pipe,
            X_tune[tr],
            y_tune[tr],
            X_tune[va],
            y_tune[va],
            force_single_thread=(n_jobs_effective > 1),
        )
        return {"cfg_idx": cfg_idx, "fold": fold_idx, **m}

    fold_records = Parallel(n_jobs=n_jobs_effective)(
        delayed(_eval_one)(cfg_idx, params, fold_idx, tr, va)
        for cfg_idx, params, fold_idx, tr, va in tasks
    )
    fold_df = pd.DataFrame(fold_records)

    metric_cols = (
        "roc_auc",
        "pr_auc",
        "accuracy",
        "balanced_accuracy",
        "f1",
        "precision",
        "recall",
        "n_support_vectors",
        "support_vector_ratio",
        "fit_time_s",
        "predict_time_s",
    )
    agg_rows: list[dict[str, Any]] = []
    for cfg_idx, params in enumerate(param_list):
        sub = fold_df[fold_df["cfg_idx"] == cfg_idx]
        row: dict[str, Any] = {
            "kernel": kernel,
            "C": float(params["C"]),
            "gamma": params.get("gamma", None),
            "degree": params.get("degree", None),
            "coef0": params.get("coef0", None),
            "class_weight": "balanced" if params.get("class_weight") == "balanced" else "none",
            "hit_max_iter": bool(sub["hit_max_iter"].any()),
            "hit_max_iter_folds": int(sub["hit_max_iter"].sum()),
        }
        for col in metric_cols:
            row[f"{col}_mean"] = float(sub[col].mean())
            row[f"{col}_std"] = float(sub[col].std(ddof=1)) if len(sub) > 1 else math.nan
        row["brier_score_mean"] = math.nan
        agg_rows.append(row)

    return pd.DataFrame(agg_rows)


def _row_to_params(row: pd.Series, kernel: str) -> dict[str, Any]:
    cw = None if str(row["class_weight"]) == "none" else str(row["class_weight"])
    params: dict[str, Any] = {"C": float(row["C"]), "class_weight": cw}
    if kernel in ("rbf", "poly", "sigmoid"):
        g = row["gamma"]
        if isinstance(g, str) and g in ("scale", "auto"):
            params["gamma"] = g
        else:
            params["gamma"] = float(g)
    if kernel == "poly":
        params["degree"] = int(row["degree"])
    if kernel in ("poly", "sigmoid"):
        params["coef0"] = float(row["coef0"])
    return params


def _format_params_str(kernel: str, params: dict[str, Any]) -> str:
    parts = [f"C={params['C']:g}"]
    if "gamma" in params and params["gamma"] is not None:
        g = params["gamma"]
        parts.append(f"gamma={g}" if isinstance(g, str) else f"gamma={g:.4g}")
    if "degree" in params and params["degree"] is not None:
        parts.append(f"deg={int(params['degree'])}")
    if "coef0" in params and params["coef0"] is not None:
        parts.append(f"coef0={float(params['coef0']):g}")
    cw = params.get("class_weight")
    parts.append(f"cw={cw if cw else 'none'}")
    return ", ".join(parts)


def build_kernel_grids(*, dry_run: bool = False) -> dict[str, Any]:
    """Return canonical hyperparameter search grids for Subgroup 2 and 18D RBF tuning."""
    if dry_run:
        return {
            "linear": [{"C": c, "class_weight": None} for c in (0.1, 1.0, 10.0)],
            "poly": [
                {"C": c, "degree": deg, "coef0": c0, "gamma": g, "class_weight": None}
                for deg in (2, 3)
                for c0 in (0.0, 1.0)
                for c in (0.001, 0.01, 0.1, 1.0)
                for g in ("scale",)
            ],
            "rbf_coarse": [
                {"C": c, "gamma": g, "class_weight": None}
                for c in (0.1, 1.0, 10.0)
                for g in ("scale", 0.05, 0.5)
            ],
            "sigmoid": [
                {"C": c, "gamma": g, "coef0": c0, "class_weight": None}
                for c in (0.1, 1.0)
                for g in ("scale", 0.01)
                for c0 in (0.0, 1.0)
            ],
            "refine_n": 3,
        }

    return {
        "linear": [{"C": c, "class_weight": None} for c in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)],
        "poly": [
            {"C": c, "degree": deg, "coef0": c0, "gamma": g, "class_weight": None}
            for deg in (2, 3, 4)
            for c0 in (0.0, 1.0)
            for c in (0.001, 0.01, 0.1, 1.0, 10.0)
            for g in ("scale", 0.01, 0.1)
        ],
        "rbf_coarse": [
            {"C": c, "gamma": g, "class_weight": None}
            for c in (0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0)
            for g in ("scale", "auto", 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0)
        ],
        "sigmoid": [
            {"C": c, "gamma": g, "coef0": c0, "class_weight": None}
            for c in (0.1, 1.0, 10.0, 100.0)
            for g in ("scale", 1e-3, 1e-2, 0.1)
            for c0 in (-1.0, 0.0, 1.0)
        ],
        "refine_n": 5,
    }


def _run_rbf_2d_grid_search(
    X_tune: np.ndarray,
    y_tune: np.ndarray,
    *,
    scaler_key: str,
    folds: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
    dry_run: bool,
    n_jobs_effective: int,
    cache_size_mb: int,
    class_weight: str | None = None,
    max_iter: int = MAX_ITER_SAFEGUARD_GRID,
) -> dict[str, Any]:
    """Run 2D (C, gamma) coarse grid + local logarithmic refinement for RBF SVM."""
    configure_blas_threads(n_jobs_effective)
    grids = build_kernel_grids(dry_run=dry_run)
    rbf_coarse_grid = [{**cfg, "class_weight": class_weight} for cfg in grids["rbf_coarse"]]
    refine_n = int(grids["refine_n"])

    rbf_coarse_df = _evaluate_param_grid_cv(
        scaler_key=scaler_key,
        kernel="rbf",
        param_list=rbf_coarse_grid,
        X_tune=X_tune,
        y_tune=y_tune,
        folds=folds,
        seed=seed,
        n_jobs_effective=n_jobs_effective,
        cache_size_mb=cache_size_mb,
        max_iter=max_iter,
    )

    best_coarse_row = rbf_coarse_df.sort_values("roc_auc_mean", ascending=False).iloc[0]
    c_center = float(best_coarse_row["C"])
    g_raw = best_coarse_row["gamma"]
    scaler_for_gamma = build_scaler(scaler_key, seed=seed, n_quantiles=min(1000, len(X_tune)))
    X_scaled_ref = scaler_for_gamma.fit_transform(X_tune)
    n_feat = X_scaled_ref.shape[1]
    x_var = float(np.var(X_scaled_ref))
    gamma_scale_num = 1.0 / (n_feat * x_var) if x_var > 0 else 1.0 / n_feat
    gamma_auto_num = 1.0 / n_feat
    if isinstance(g_raw, str) and g_raw == "scale":
        g_center = gamma_scale_num
    elif isinstance(g_raw, str) and g_raw == "auto":
        g_center = gamma_auto_num
    else:
        g_center = float(g_raw)

    c_factors = np.geomspace(1.0 / 3.0, 3.0, refine_n)
    g_factors = np.geomspace(1.0 / 3.0, 3.0, refine_n)
    c_refined_vals = [float(c_center * f) for f in c_factors]
    g_refined_vals = [float(g_center * f) for f in g_factors]
    rbf_refined_grid = [
        {"C": c, "gamma": g, "class_weight": class_weight}
        for c in c_refined_vals
        for g in g_refined_vals
    ]
    rbf_refined_df = _evaluate_param_grid_cv(
        scaler_key=scaler_key,
        kernel="rbf",
        param_list=rbf_refined_grid,
        X_tune=X_tune,
        y_tune=y_tune,
        folds=folds,
        seed=seed,
        n_jobs_effective=n_jobs_effective,
        cache_size_mb=cache_size_mb,
        max_iter=max_iter,
    )

    best_ref_row = rbf_refined_df.sort_values("roc_auc_mean", ascending=False).iloc[0]
    c_opt_ref = float(best_ref_row["C"])
    g_opt_ref = float(best_ref_row["gamma"])
    c_is_interior = min(c_refined_vals) < c_opt_ref < max(c_refined_vals)
    g_is_interior = min(g_refined_vals) < g_opt_ref < max(g_refined_vals)
    optimum_is_interior = bool(c_is_interior and g_is_interior)

    rbf_all_df = pd.concat(
        [
            rbf_coarse_df.assign(grid_stage="coarse"),
            rbf_refined_df.assign(grid_stage="refined"),
        ],
        ignore_index=True,
    )
    best_overall_row = rbf_all_df.sort_values("roc_auc_mean", ascending=False).iloc[0]
    best_params = _row_to_params(best_overall_row, "rbf")
    max_iter_hits = {
        "any_combo_hit_max_iter": bool(rbf_all_df["hit_max_iter"].any()),
        "num_combos_hit_max_iter": int(rbf_all_df["hit_max_iter"].sum()),
        "total_combos_evaluated": int(len(rbf_all_df)),
    }

    return {
        "rbf_grid_coarse": rbf_coarse_df,
        "rbf_grid_refined": rbf_refined_df,
        "rbf_all_df": rbf_all_df,
        "best_params": best_params,
        "best_roc_auc": float(best_overall_row["roc_auc_mean"]),
        "coarse_center": {"C": c_center, "gamma_raw": g_raw, "gamma_numeric": g_center},
        "optimum_is_interior": optimum_is_interior,
        "max_iter_hits": max_iter_hits,
        "gamma_scale_numeric": gamma_scale_num,
        "gamma_auto_numeric": gamma_auto_num,
    }


def _run_subgroup2_kernel_grid_search(
    X_tune: np.ndarray,
    y_tune: np.ndarray,
    *,
    best_scaler: str,
    cv_splits: int,
    seed: int,
    dry_run: bool,
    n_jobs_effective: int,
    cache_size_mb: int,
    max_iter_grid: int = MAX_ITER_SAFEGUARD_GRID,
) -> dict[str, Any]:
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
    folds = list(skf.split(X_tune, y_tune))

    grids = build_kernel_grids(dry_run=dry_run)
    linear_grid = grids["linear"]
    poly_grid = grids["poly"]
    sigmoid_grid = grids["sigmoid"]

    linear_df = _evaluate_param_grid_cv(
        scaler_key=best_scaler,
        kernel="linear",
        param_list=linear_grid,
        X_tune=X_tune,
        y_tune=y_tune,
        folds=folds,
        seed=seed,
        n_jobs_effective=n_jobs_effective,
        cache_size_mb=cache_size_mb,
        max_iter=max_iter_grid,
    )
    poly_df = _evaluate_param_grid_cv(
        scaler_key=best_scaler,
        kernel="poly",
        param_list=poly_grid,
        X_tune=X_tune,
        y_tune=y_tune,
        folds=folds,
        seed=seed,
        n_jobs_effective=n_jobs_effective,
        cache_size_mb=cache_size_mb,
        max_iter=max_iter_grid,
    )
    rbf_2d = _run_rbf_2d_grid_search(
        X_tune,
        y_tune,
        scaler_key=best_scaler,
        folds=folds,
        seed=seed,
        dry_run=dry_run,
        n_jobs_effective=n_jobs_effective,
        cache_size_mb=cache_size_mb,
        class_weight=None,
        max_iter=max_iter_grid,
    )
    rbf_coarse_df = rbf_2d["rbf_grid_coarse"]
    rbf_refined_df = rbf_2d["rbf_grid_refined"]
    rbf_all_df = rbf_2d["rbf_all_df"]
    rbf_optimum_is_interior = rbf_2d["optimum_is_interior"]

    sigmoid_df = _evaluate_param_grid_cv(
        scaler_key=best_scaler,
        kernel="sigmoid",
        param_list=sigmoid_grid,
        X_tune=X_tune,
        y_tune=y_tune,
        folds=folds,
        seed=seed,
        n_jobs_effective=n_jobs_effective,
        cache_size_mb=cache_size_mb,
        max_iter=max_iter_grid,
    )

    kernel_dfs = {
        "linear": linear_df,
        "poly": poly_df,
        "rbf": rbf_all_df,
        "sigmoid": sigmoid_df,
    }

    # Ablate class_weight ("none" vs "balanced") on the best ROC-AUC config of each kernel
    summary_rows: list[dict[str, Any]] = []
    best_params_by_kernel: dict[str, dict[str, Any]] = {}
    best_by_accuracy_by_kernel: dict[str, dict[str, Any]] = {}
    max_iter_hits_by_kernel: dict[str, dict[str, Any]] = {}

    for kernel in ("rbf", "poly", "sigmoid", "linear"):
        kdf = kernel_dfs[kernel]
        max_iter_hits_by_kernel[kernel] = {
            "any_combo_hit_max_iter": bool(kdf["hit_max_iter"].any()),
            "num_combos_hit_max_iter": int(kdf["hit_max_iter"].sum()),
            "total_combos_evaluated": int(len(kdf)),
        }

        best_roc_none_row = kdf.sort_values("roc_auc_mean", ascending=False).iloc[0]
        best_acc_none_row = kdf.sort_values("accuracy_mean", ascending=False).iloc[0]

        params_none = _row_to_params(best_roc_none_row, kernel)
        params_balanced = {**params_none, "class_weight": "balanced"}
        cw_bal_df = _evaluate_param_grid_cv(
            scaler_key=best_scaler,
            kernel=kernel,
            param_list=[params_balanced],
            X_tune=X_tune,
            y_tune=y_tune,
            folds=folds,
            seed=seed,
            n_jobs_effective=n_jobs_effective,
            cache_size_mb=cache_size_mb,
            max_iter=max_iter_grid,
        )
        best_roc_bal_row = cw_bal_df.iloc[0]

        if float(best_roc_bal_row["roc_auc_mean"]) > float(best_roc_none_row["roc_auc_mean"]):
            selected_params = params_balanced
            selected_cw = "balanced"
        else:
            selected_params = params_none
            selected_cw = "none"

        best_params_by_kernel[kernel] = selected_params
        acc_params = _row_to_params(best_acc_none_row, kernel)
        best_by_accuracy_by_kernel[kernel] = {
            "params": acc_params,
            "accuracy_mean": float(best_acc_none_row["accuracy_mean"]),
            "roc_auc_mean": float(best_acc_none_row["roc_auc_mean"]),
            "differs_from_roc_auc_best": bool(acc_params != params_none),
        }

        for cw_label, row_obj, params_obj in (
            ("none", best_roc_none_row, params_none),
            ("balanced", best_roc_bal_row, params_balanced),
        ):
            summary_rows.append(
                {
                    "kernel": kernel,
                    "class_weight": cw_label,
                    "selected_for_stage3": bool(cw_label == selected_cw),
                    "best_params": _format_params_str(kernel, params_obj),
                    "roc_auc_mean": float(row_obj["roc_auc_mean"]),
                    "roc_auc_std": float(row_obj["roc_auc_std"]),
                    "pr_auc_mean": float(row_obj["pr_auc_mean"]),
                    "accuracy_mean": float(row_obj["accuracy_mean"]),
                    "accuracy_std": float(row_obj["accuracy_std"]),
                    "balanced_accuracy_mean": float(row_obj["balanced_accuracy_mean"]),
                    "f1_mean": float(row_obj["f1_mean"]),
                    "precision_mean": float(row_obj["precision_mean"]),
                    "recall_mean": float(row_obj["recall_mean"]),
                    "n_support_vectors_mean": float(row_obj["n_support_vectors_mean"]),
                    "support_vector_ratio_mean": float(row_obj["support_vector_ratio_mean"]),
                    "fit_time_s_mean": float(row_obj["fit_time_s_mean"]),
                    "predict_time_s_mean": float(row_obj["predict_time_s_mean"]),
                    "hit_max_iter": bool(row_obj["hit_max_iter"]),
                }
            )

    table_02 = pd.DataFrame(summary_rows)
    return {
        "table_02": table_02,
        "rbf_grid_coarse": rbf_coarse_df,
        "rbf_grid_refined": rbf_refined_df,
        "best_params_by_kernel": best_params_by_kernel,
        "best_by_accuracy_by_kernel": best_by_accuracy_by_kernel,
        "max_iter_hits_by_kernel": max_iter_hits_by_kernel,
        "rbf_coarse_center": rbf_2d["coarse_center"],
        "rbf_optimum_is_interior": rbf_optimum_is_interior,
        "gamma_scale_numeric": rbf_2d["gamma_scale_numeric"],
        "gamma_auto_numeric": rbf_2d["gamma_auto_numeric"],
    }


# ---------------------------------------------------------------------------
# Subgroup 3: Feature Set Comparison (8 raw vs 18 complete on 50k -> holdout_10k)
# Executed SEQUENTIALLY to avoid cache contention on fit_time_s / predict_time_s
# ---------------------------------------------------------------------------


def _run_subgroup3_feature_set_comparison(
    dev_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    tune_df: pd.DataFrame,
    *,
    best_scaler: str,
    best_params_by_kernel: dict[str, dict[str, Any]],
    cv_splits: int,
    seed: int,
    dry_run: bool,
    n_jobs_effective: int,
    cache_size_mb: int,
    max_iter_grid: int = MAX_ITER_SAFEGUARD_GRID,
    max_iter_final: int = MAX_ITER_SAFEGUARD_FINAL,
) -> dict[str, Any]:
    feature_sets: dict[str, tuple[str, ...]] = {
        "low_level_8": SUSY_LOW_LEVEL_FEATURES,
        "all_18": SUSY_ALL_FEATURES,
    }
    n_bootstrap = 100 if dry_run else 1000
    cal_cv = 3 if dry_run else 5

    # Sequential execution: keep BLAS single-threaded for clean, reproducible timing
    configure_blas_threads(2)

    rows: list[dict[str, Any]] = []
    predictions_store: dict[tuple[str, str], dict[str, Any]] = {}
    rbf_scale_check_results: dict[str, Any] = {}
    effective_params_50k: dict[tuple[str, str], dict[str, Any]] = {}
    rbf_18d: dict[str, Any] | None = None

    for feat_key, feat_cols in feature_sets.items():
        X_dev, y_dev = _extract_xy(dev_df, feat_cols)
        X_hold, y_hold = _extract_xy(holdout_df, feat_cols)
        n_quantiles = min(1000, max(10, len(X_dev)))

        if feat_key == "all_18":
            # Dedicated 2D (C, gamma) stratified CV tuning in 18D before 50k C scale check
            X_tune_all18, y_tune_all18 = _extract_xy(tune_df, SUSY_ALL_FEATURES)
            skf_18 = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=seed)
            folds_18 = list(skf_18.split(X_tune_all18, y_tune_all18))
            rbf_18d = _run_rbf_2d_grid_search(
                X_tune_all18,
                y_tune_all18,
                scaler_key=best_scaler,
                folds=folds_18,
                seed=seed,
                dry_run=dry_run,
                n_jobs_effective=n_jobs_effective,
                cache_size_mb=cache_size_mb,
                class_weight=best_params_by_kernel["rbf"].get("class_weight", None),
                max_iter=max_iter_grid,
            )
            rbf_base_params = dict(rbf_18d["best_params"])
            # Restore single-threaded BLAS guard for sequential 50k timing
            configure_blas_threads(2)
        else:
            rbf_base_params = dict(best_params_by_kernel["rbf"])

        # Scale check for RBF on full dev_50k using internal stratified 80/20 split
        c_star = float(rbf_base_params["C"])
        c_multipliers = (0.25, 1.0, 2.0, 5.0)
        X_tr_80, X_va_20, y_tr_80, y_va_20 = train_test_split(
            X_dev,
            y_dev,
            test_size=0.2,
            stratify=y_dev,
            random_state=seed,
        )
        scale_candidates: list[dict[str, Any]] = []
        best_c_50k = c_star
        best_c_50k_auc = -1.0
        for mult in c_multipliers:
            cand_c = float(c_star * mult)
            cand_params = {**rbf_base_params, "C": cand_c}
            cand_pipe = build_svm_pipeline(
                best_scaler,
                "rbf",
                cand_params,
                cache_size_mb=cache_size_mb,
                seed=seed,
                n_quantiles=min(1000, max(10, len(X_tr_80))),
                max_iter=max_iter_final,
            )
            cand_metrics = _fit_and_score_single(cand_pipe, X_tr_80, y_tr_80, X_va_20, y_va_20)
            scale_candidates.append(
                {
                    "multiplier": mult,
                    "C": cand_c,
                    "val_roc_auc": cand_metrics["roc_auc"],
                    "val_accuracy": cand_metrics["accuracy"],
                    "fit_time_s": cand_metrics["fit_time_s"],
                }
            )
            if cand_metrics["roc_auc"] > best_c_50k_auc:
                best_c_50k_auc = cand_metrics["roc_auc"]
                best_c_50k = cand_c

        rbf_scale_check_results[feat_key] = {
            "c_star_from_10k": c_star,
            "gamma_used": rbf_base_params["gamma"],
            "c_opt_on_50k": best_c_50k,
            "c_shifted": bool(not math.isclose(best_c_50k, c_star, rel_tol=1e-9)),
            "candidates": scale_candidates,
        }

        for kernel in ("rbf", "poly", "sigmoid", "linear"):
            if kernel == "rbf":
                params = {**rbf_base_params, "C": best_c_50k}
            else:
                params = dict(best_params_by_kernel[kernel])
            effective_params_50k[(feat_key, kernel)] = params

            pipe = build_svm_pipeline(
                best_scaler,
                kernel,
                params,
                cache_size_mb=cache_size_mb,
                seed=seed,
                n_quantiles=n_quantiles,
                max_iter=max_iter_final,
            )

            hit_max_iter = False
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                t0 = time.perf_counter()
                pipe.fit(X_dev, y_dev)
                fit_time_s = time.perf_counter() - t0
                if any(issubclass(w.category, ConvergenceWarning) for w in caught):
                    hit_max_iter = True

            clf = pipe.named_steps["svm"]
            if isinstance(clf, SVC) and int(getattr(clf, "fit_status_", 0)) != 0:
                hit_max_iter = True
            elif isinstance(clf, LinearSVC):
                n_iter = getattr(clf, "n_iter_", 0)
                if int(np.max(n_iter)) >= int(getattr(clf, "max_iter", max_iter_final)):
                    hit_max_iter = True

            t1 = time.perf_counter()
            scores = pipe.decision_function(X_hold)
            y_pred = (scores >= 0.0).astype(np.int8)
            predict_time_s = time.perf_counter() - t1

            n_sv, sv_ratio = _count_support_vectors(pipe, X_dev, y_dev)

            # Leak-free probability calibration strictly on dev_50k
            cal_n_quantiles = min(1000, max(10, int(len(X_dev) * (cal_cv - 1) / cal_cv)))
            cal_base_pipe = build_svm_pipeline(
                best_scaler,
                kernel,
                params,
                cache_size_mb=cache_size_mb,
                seed=seed,
                n_quantiles=cal_n_quantiles,
                max_iter=max_iter_final,
            )
            cal_estimator = CalibratedClassifierCV(
                estimator=cal_base_pipe,
                method="sigmoid",
                cv=cal_cv,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                cal_estimator.fit(X_dev, y_dev)
            y_prob = cal_estimator.predict_proba(X_hold)[:, 1]
            brier = float(brier_score_loss(y_hold, y_prob))

            metrics = _compute_classification_metrics(
                y_hold,
                y_pred,
                scores,
                brier_score=brier,
                n_support_vectors=n_sv,
                support_vector_ratio=sv_ratio,
                fit_time_s=fit_time_s,
                predict_time_s=predict_time_s,
            )
            cis = _bootstrap_metric_cis(y_hold, y_pred, scores, n_bootstrap=n_bootstrap, seed=seed)

            row = {
                "feature_set": feat_key,
                "num_features": len(feat_cols),
                "kernel": kernel,
                "params": _format_params_str(kernel, params),
                "accuracy": metrics["accuracy"],
                "accuracy_ci_low": cis["accuracy"][0],
                "accuracy_ci_high": cis["accuracy"][1],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "balanced_accuracy_ci_low": cis["balanced_accuracy"][0],
                "balanced_accuracy_ci_high": cis["balanced_accuracy"][1],
                "roc_auc": metrics["roc_auc"],
                "roc_auc_ci_low": cis["roc_auc"][0],
                "roc_auc_ci_high": cis["roc_auc"][1],
                "pr_auc": metrics["pr_auc"],
                "pr_auc_ci_low": cis["pr_auc"][0],
                "pr_auc_ci_high": cis["pr_auc"][1],
                "f1": metrics["f1"],
                "f1_ci_low": cis["f1"][0],
                "f1_ci_high": cis["f1"][1],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "brier_score": metrics["brier_score"],
                "n_support_vectors": metrics["n_support_vectors"],
                "support_vector_ratio": metrics["support_vector_ratio"],
                "fit_time_s": metrics["fit_time_s"],
                "predict_time_s": metrics["predict_time_s"],
                "hit_max_iter": bool(hit_max_iter),
            }
            rows.append(row)
            predictions_store[(feat_key, kernel)] = {
                "y_true": y_hold,
                "y_pred": y_pred,
                "scores": scores,
                "y_prob": y_prob,
                "metrics": metrics,
                "params": params,
                "hit_max_iter": bool(hit_max_iter),
            }

    table_03 = pd.DataFrame(rows)

    # Exact paired McNemar tests:
    # (1) 8 raw vs 18 complete per kernel (4 tests)
    # (2) RBF vs each other kernel in low_level_8 (3 tests)
    # (3) RBF vs each other kernel in all_18 (3 tests)
    mcnemar_rows: list[dict[str, Any]] = []
    y_hold_ref = holdout_df[SUSY_TARGET_COLUMN].to_numpy(dtype=np.int8)

    for kernel in ("rbf", "poly", "sigmoid", "linear"):
        res = exact_mcnemar_test(
            y_hold_ref,
            predictions_store[("low_level_8", kernel)]["y_pred"],
            predictions_store[("all_18", kernel)]["y_pred"],
        )
        mcnemar_rows.append(
            {
                "comparison_group": "feature_set_8_vs_18",
                "model_a": f"{kernel}_low_level_8",
                "model_b": f"{kernel}_all_18",
                **res,
            }
        )

    for feat_key in ("low_level_8", "all_18"):
        for other_kernel in ("poly", "sigmoid", "linear"):
            res = exact_mcnemar_test(
                y_hold_ref,
                predictions_store[(feat_key, other_kernel)]["y_pred"],
                predictions_store[(feat_key, "rbf")]["y_pred"],
            )
            mcnemar_rows.append(
                {
                    "comparison_group": f"rbf_vs_other_{feat_key}",
                    "model_a": f"{other_kernel}_{feat_key}",
                    "model_b": f"rbf_{feat_key}",
                    **res,
                }
            )

    table_04 = pd.DataFrame(mcnemar_rows)

    assert rbf_18d is not None
    return {
        "table_03": table_03,
        "table_04": table_04,
        "predictions": predictions_store,
        "rbf_scale_check": rbf_scale_check_results,
        "effective_params_50k": {f"{k[0]}__{k[1]}": v for k, v in effective_params_50k.items()},
        "rbf_grid_all18_coarse": rbf_18d["rbf_grid_coarse"],
        "rbf_grid_all18_refined": rbf_18d["rbf_grid_refined"],
        "rbf_all_18_tuning": {
            "best_params": rbf_18d["best_params"],
            "best_roc_auc": float(rbf_18d["best_roc_auc"]),
            "coarse_center": rbf_18d["coarse_center"],
            "optimum_is_interior": bool(rbf_18d["optimum_is_interior"]),
            "max_iter_hits": rbf_18d["max_iter_hits"],
        },
    }


# ---------------------------------------------------------------------------
# Subgroup 4: Learning Curve (Quantum-Comparable vs Asymptotic, parallelized)
# ---------------------------------------------------------------------------


def _run_subgroup4_learning_curve(
    dev_df: pd.DataFrame,
    quantum_5k_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    *,
    best_scaler: str,
    best_params_by_kernel: dict[str, dict[str, Any]],
    subgroup3_low8_records: dict[str, dict[str, Any]] | None = None,
    seed: int,
    dry_run: bool,
    n_jobs_effective: int,
    cache_size_mb: int,
    max_iter_final: int = MAX_ITER_SAFEGUARD_FINAL,
) -> dict[str, Any]:
    feat_cols = SUSY_LOW_LEVEL_FEATURES
    X_hold, y_hold = _extract_xy(holdout_df, feat_cols)

    if dry_run:
        q_max = min(len(quantum_5k_df), len(dev_df))
        quantum_sizes = sorted({min(n, q_max) for n in (40, 80, 160) if n <= q_max}) or [q_max]
        quantum_seeds = (seed, seed + 1)
        dev_max = len(dev_df)
        asymp_sizes = sorted({min(n, dev_max) for n in (240, dev_max) if n <= dev_max})
        asymp_seeds_multi = (seed, seed + 1)
    else:
        quantum_sizes = [100, 200, 400, 800, 1000, 2000]
        quantum_seeds = (seed, seed + 1, seed + 2, seed + 3, seed + 4)
        asymp_sizes = [5000, 10000, 20000, 50000]
        asymp_seeds_multi = (seed, seed + 1, seed + 2)

    tasks: list[dict[str, Any]] = []
    for kernel in ("rbf", "linear"):
        # Quantum-comparable regime: balanced pool & stratified pool
        for pool_name in ("balanced", "stratified"):
            for n_train in quantum_sizes:
                for s in quantum_seeds:
                    tasks.append(
                        {
                            "kernel": kernel,
                            "pool": pool_name,
                            "regime": "quantum_comparable",
                            "n_train": int(n_train),
                            "seed": int(s),
                        }
                    )
        # Classical asymptotic regime: stratified pool only
        for n_train in asymp_sizes:
            seeds_for_n = (seed,) if n_train >= len(dev_df) else asymp_seeds_multi
            for s in seeds_for_n:
                tasks.append(
                    {
                        "kernel": kernel,
                        "pool": "stratified",
                        "regime": "classical_asymptotic",
                        "n_train": int(n_train),
                        "seed": int(s),
                    }
                )

    full_dev_n = int(len(dev_df))
    parallel_tasks: list[dict[str, Any]] = []
    reused_records: list[dict[str, Any]] = []
    for task in tasks:
        if (
            subgroup3_low8_records is not None
            and task["pool"] == "stratified"
            and task["n_train"] == full_dev_n
            and task["kernel"] in subgroup3_low8_records
        ):
            sg3_rec = subgroup3_low8_records[task["kernel"]]
            reused_records.append(
                {
                    **task,
                    "actual_n_train": full_dev_n,
                    **sg3_rec["metrics"],
                    "hit_max_iter": bool(sg3_rec.get("hit_max_iter", False)),
                }
            )
        else:
            parallel_tasks.append(task)

    def _eval_lc_task(task: dict[str, Any]) -> dict[str, Any]:
        src_df = quantum_5k_df if task["pool"] == "balanced" else dev_df
        sub_df = _stratified_subsample(src_df, task["n_train"], seed=task["seed"])
        X_tr, y_tr = _extract_xy(sub_df, feat_cols)
        n_quantiles = min(1000, max(10, len(X_tr)))
        pipe = build_svm_pipeline(
            best_scaler,
            task["kernel"],
            best_params_by_kernel[task["kernel"]],
            cache_size_mb=cache_size_mb,
            seed=task["seed"],
            n_quantiles=n_quantiles,
            max_iter=max_iter_final,
        )
        m = _fit_and_score_single(
            pipe,
            X_tr,
            y_tr,
            X_hold,
            y_hold,
            force_single_thread=(n_jobs_effective > 1),
        )
        return {
            **task,
            "actual_n_train": int(len(X_tr)),
            **m,
        }

    parallel_records = (
        Parallel(n_jobs=n_jobs_effective)(delayed(_eval_lc_task)(t) for t in parallel_tasks)
        if parallel_tasks
        else []
    )
    per_seed_records = parallel_records + reused_records
    per_seed_df = (
        pd.DataFrame(per_seed_records)
        .sort_values(["kernel", "pool", "n_train", "seed"])
        .reset_index(drop=True)
    )

    metric_cols = (
        "accuracy",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc",
        "f1",
        "precision",
        "recall",
        "n_support_vectors",
        "support_vector_ratio",
        "fit_time_s",
        "predict_time_s",
    )
    agg_rows: list[dict[str, Any]] = []
    grouped = per_seed_df.groupby(["kernel", "pool", "regime", "n_train"], sort=True)
    for (kernel, pool, regime, n_train), grp in grouped:
        n_runs = int(len(grp))
        row: dict[str, Any] = {
            "kernel": str(kernel),
            "pool": str(pool),
            "regime": str(regime),
            "n_train": int(n_train),
            "n_seeds": n_runs,
        }
        for col in metric_cols:
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_std"] = float(grp[col].std(ddof=1)) if n_runs > 1 else math.nan
        agg_rows.append(row)

    table_05 = pd.DataFrame(agg_rows).sort_values(["kernel", "pool", "n_train"]).reset_index(drop=True)
    return {
        "table_05": table_05,
        "per_seed_df": per_seed_df,
    }


# ---------------------------------------------------------------------------
# 5 Publication-Quality Figures (following docs/PLOTTING_STYLE.md)
# ---------------------------------------------------------------------------


def _save_fig_pdf_and_png(fig: plt.Figure, figures_dir: Path, stem: str) -> dict[str, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / f"{stem}.pdf"
    png_path = figures_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"pdf": pdf_path, "png": png_path}


def _style_legend(ax: plt.Axes, **kwargs: Any) -> Any:
    defaults = {
        "frameon": True,
        "fancybox": False,
        "facecolor": "white",
        "edgecolor": "#cccccc",
        "framealpha": 0.95,
    }
    defaults.update(kwargs)
    leg = ax.legend(**defaults)
    if leg is not None:
        leg.get_frame().set_linewidth(0.8)
    return leg


def _plot_fig01_scaler_ablation(
    table_01: pd.DataFrame,
    figures_dir: Path,
    *,
    best_scaler: str,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    df = table_01.sort_values("roc_auc_mean", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df))
    labels = [SCALER_DISPLAY_NAMES.get(k, k) for k in df["scaler_key"]]

    fig, axes = plt.subplots(1, 2, figsize=(17, 6.8), sharey=True)
    fontsize = 18

    panels = [
        (axes[0], "roc_auc_mean", "roc_auc_std", "CV ROC-AUC", 1.0),
        (axes[1], "accuracy_mean", "accuracy_std", "CV Accuracy (%)", 100.0),
    ]
    for ax, mean_col, std_col, xlabel, scale in panels:
        means = df[mean_col].to_numpy(dtype=np.float64) * scale
        stds = df[std_col].fillna(0.0).to_numpy(dtype=np.float64) * scale
        ax.grid(axis="both", linestyle="--", alpha=0.7)
        for idx, row in df.iterrows():
            is_best = row["scaler_key"] == best_scaler
            color = SIG_COLOR if is_best else BG_COLOR
            marker = "D" if is_best else "o"
            ms = 11 if is_best else 9
            ax.errorbar(
                means[idx],
                y_pos[idx],
                xerr=stds[idx],
                fmt=marker,
                color=color,
                ecolor=color,
                elinewidth=2.2,
                capsize=5,
                markersize=ms,
                label="Selected Best" if (is_best and ax is axes[0]) else None,
            )
            ax.annotate(
                f"{means[idx]:.4f}" if scale == 1.0 else f"{means[idx]:.2f}%",
                xy=(means[idx] + stds[idx], y_pos[idx]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=12,
                color="#222222",
            )
        ax.set_xlabel(xlabel, fontsize=fontsize)
        ax.tick_params(axis="both", labelsize=14)
        xmin = float(np.min(means - stds))
        xmax = float(np.max(means + stds))
        pad = max((xmax - xmin) * 0.25, 0.005 * scale)
        ax.set_xlim(xmin - pad * 0.4, xmax + pad * 1.4)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=14)
    axes[0].set_title("(a) ROC-AUC (5-Fold CV)", fontsize=fontsize + 1, pad=10)
    axes[1].set_title("(b) Accuracy (5-Fold CV)", fontsize=fontsize + 1, pad=10)
    _style_legend(axes[0], loc="lower right", fontsize=13)
    fig.suptitle(
        "Preprocessor Ablation on SUSY (8 Raw Kinematic Features, RBF SVM)",
        fontsize=20,
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig_pdf_and_png(fig, figures_dir, "fig01_scaler_ablation")


def _plot_fig02_rbf_heatmap(
    rbf_coarse_df: pd.DataFrame,
    rbf_refined_df: pd.DataFrame,
    figures_dir: Path,
    *,
    rbf_optimum_is_interior: bool,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(18.5, 7.2))
    fontsize = 18

    # Panel (a): Coarse grid
    coarse = rbf_coarse_df.copy()
    coarse["gamma_str"] = coarse["gamma"].apply(lambda g: g if isinstance(g, str) else f"{float(g):g}")
    gamma_order = list(dict.fromkeys(coarse["gamma_str"].tolist()))
    c_order = sorted(coarse["C"].unique().tolist())
    piv_coarse = coarse.pivot(index="C", columns="gamma_str", values="roc_auc_mean").reindex(
        index=c_order, columns=gamma_order
    )
    sns.heatmap(
        piv_coarse,
        ax=axes[0],
        annot=True,
        fmt=".4f",
        cmap="viridis",
        cbar_kws={"label": "Mean CV ROC-AUC"},
        annot_kws={"fontsize": 10},
    )
    best_c_idx, best_g_idx = np.unravel_index(np.nanargmax(piv_coarse.to_numpy()), piv_coarse.shape)
    axes[0].add_patch(
        plt.Rectangle((best_g_idx, best_c_idx), 1, 1, fill=False, edgecolor="#ff3333", lw=2.8)
    )
    axes[0].set_title("(a) Coarse RBF Grid ($C \\times \\gamma$)", fontsize=fontsize, pad=10)
    axes[0].set_xlabel(r"$\gamma$", fontsize=fontsize)
    axes[0].set_ylabel(r"$C$", fontsize=fontsize)
    axes[0].set_yticklabels([f"{c:g}" for c in c_order], rotation=0, fontsize=13)
    axes[0].tick_params(axis="x", labelsize=12, rotation=25)

    # Panel (b): Refined local logarithmic grid
    refined = rbf_refined_df.copy()
    c_ref_order = sorted(refined["C"].unique().tolist())
    g_ref_order = sorted(refined["gamma"].astype(float).unique().tolist())
    refined["gamma_f"] = refined["gamma"].astype(float)
    piv_ref = refined.pivot(index="C", columns="gamma_f", values="roc_auc_mean").reindex(
        index=c_ref_order, columns=g_ref_order
    )
    sns.heatmap(
        piv_ref,
        ax=axes[1],
        annot=True,
        fmt=".4f",
        cmap="viridis",
        cbar_kws={"label": "Mean CV ROC-AUC"},
        annot_kws={"fontsize": 11},
    )
    best_rc, best_rg = np.unravel_index(np.nanargmax(piv_ref.to_numpy()), piv_ref.shape)
    axes[1].add_patch(
        plt.Rectangle((best_rg, best_rc), 1, 1, fill=False, edgecolor="#ff3333", lw=3.0)
    )
    axes[1].plot(best_rg + 0.5, best_rc + 0.5, marker="*", color="#ff3333", markersize=15)
    interior_label = "Interior Optimum" if rbf_optimum_is_interior else "Boundary Optimum"
    axes[1].set_title(
        f"(b) Local Log Refinement ({interior_label})",
        fontsize=fontsize,
        pad=10,
    )
    axes[1].set_xlabel(r"$\gamma$", fontsize=fontsize)
    axes[1].set_ylabel(r"$C$", fontsize=fontsize)
    axes[1].set_xticklabels([f"{g:.3g}" for g in g_ref_order], rotation=25, fontsize=12)
    axes[1].set_yticklabels([f"{c:.3g}" for c in c_ref_order], rotation=0, fontsize=13)

    fig.suptitle("RBF Kernel Hyperparameter Surface on SUSY (8 Raw Features)", fontsize=20, y=1.02)
    fig.tight_layout()
    return _save_fig_pdf_and_png(fig, figures_dir, "fig02_rbf_heatmap")


def _plot_fig03_roc_pr_kernels(
    predictions_store: dict[tuple[str, str], dict[str, Any]],
    figures_dir: Path,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))
    fontsize = 18

    style_map = {
        "all_18": {"linestyle": "-", "linewidth": 2.5, "suffix": "18 all"},
        "low_level_8": {"linestyle": "--", "linewidth": 2.2, "suffix": "8 raw"},
    }

    y_ref = None
    for kernel in ("rbf", "poly", "sigmoid", "linear"):
        color = KERNEL_COLORS[kernel]
        kname = KERNEL_DISPLAY_NAMES[kernel]
        for feat_key in ("all_18", "low_level_8"):
            entry = predictions_store[(feat_key, kernel)]
            y_true = entry["y_true"]
            y_ref = y_true
            scores = entry["scores"]
            st = style_map[feat_key]

            fpr, tpr, _ = roc_curve(y_true, scores)
            roc_val = entry["metrics"]["roc_auc"]
            axes[0].plot(
                fpr,
                tpr,
                color=color,
                linestyle=st["linestyle"],
                linewidth=st["linewidth"],
                label=f"{kname} ({st['suffix']}, AUC={roc_val:.4f})",
            )

            prec, rec, _ = precision_recall_curve(y_true, scores)
            pr_val = entry["metrics"]["pr_auc"]
            axes[1].plot(
                rec,
                prec,
                color=color,
                linestyle=st["linestyle"],
                linewidth=st["linewidth"],
                label=f"{kname} ({st['suffix']}, AP={pr_val:.4f})",
            )

    axes[0].plot([0, 1], [0, 1], linestyle=":", color="#666666", linewidth=1.6, label="Random (AUC=0.5000)")
    axes[0].set_title("(a) ROC Curves (Holdout 10k)", fontsize=fontsize + 1, pad=10)
    axes[0].set_xlabel("False Positive Rate", fontsize=fontsize)
    axes[0].set_ylabel("True Positive Rate", fontsize=fontsize)
    axes[0].grid(axis="both", linestyle="--", alpha=0.7)
    axes[0].tick_params(labelsize=14)
    _style_legend(axes[0], loc="lower right", fontsize=11.5)

    prevalence = float(np.mean(y_ref)) if y_ref is not None else 0.5
    axes[1].axhline(
        prevalence,
        linestyle=":",
        color="#666666",
        linewidth=1.6,
        label=f"Baseline Prevalence ({prevalence:.3f})",
    )
    axes[1].set_title("(b) Precision--Recall Curves (Holdout 10k)", fontsize=fontsize + 1, pad=10)
    axes[1].set_xlabel("Recall", fontsize=fontsize)
    axes[1].set_ylabel("Precision", fontsize=fontsize)
    axes[1].grid(axis="both", linestyle="--", alpha=0.7)
    axes[1].tick_params(labelsize=14)
    _style_legend(axes[1], loc="lower left", fontsize=11.5)

    fig.suptitle(
        "Classical SVM Kernels on Sealed SUSY Holdout (8 Raw vs. 18 Complete Features)",
        fontsize=20,
        y=1.02,
    )
    fig.tight_layout()
    return _save_fig_pdf_and_png(fig, figures_dir, "fig03_roc_pr_kernels")


def _plot_fig04_learning_curves(
    table_05: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    fig, axes = plt.subplots(2, 2, figsize=(18, 13), sharex=True)
    fontsize = 18

    series_specs = [
        ("rbf", "stratified", "RBF (Stratified Pool)", "#1f77b4", "s", "-"),
        ("rbf", "balanced", "RBF (Balanced 50/50 Pool)", "#17becf", "o", "--"),
        ("linear", "stratified", "Linear (Stratified Pool)", "#d62728", "^", "-"),
        ("linear", "balanced", "Linear (Balanced 50/50 Pool)", "#ff7f0e", "v", "--"),
    ]

    panel_specs = [
        (axes[0, 0], "accuracy", "Test Accuracy (%)", 100.0, False, "(a) Holdout Accuracy vs. $N_{\\mathrm{train}}$"),
        (axes[0, 1], "roc_auc", "Test ROC-AUC", 1.0, False, "(b) Holdout ROC-AUC vs. $N_{\\mathrm{train}}$"),
        (axes[1, 0], "support_vector_ratio", "Support Vector Ratio", 1.0, False, "(c) Support Vector Ratio vs. $N_{\\mathrm{train}}$"),
        (axes[1, 1], "fit_time_s", "Fit Runtime (s)", 1.0, True, "(d) Training Runtime vs. $N_{\\mathrm{train}}$"),
    ]

    x_min = float(table_05["n_train"].min())
    x_max = float(table_05["n_train"].max())
    q_boundary = 2000.0

    for ax, metric, ylabel, scale, log_y, title in panel_specs:
        ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        ax.grid(axis="both", linestyle="--", alpha=0.7)

        if x_min <= q_boundary:
            ax.axvspan(x_min * 0.85, min(q_boundary, x_max * 1.15), color="#e8f1fa", alpha=0.65, zorder=0)
        if x_min < q_boundary < x_max:
            ax.axvline(q_boundary, color="#555555", linestyle=":", linewidth=1.8, zorder=1)

        for kernel, pool, label, color, marker, ls in series_specs:
            sub = table_05[(table_05["kernel"] == kernel) & (table_05["pool"] == pool)].sort_values("n_train")
            if sub.empty:
                continue
            xs = sub["n_train"].to_numpy(dtype=np.float64)
            ys = sub[f"{metric}_mean"].to_numpy(dtype=np.float64) * scale
            stds = sub[f"{metric}_std"].to_numpy(dtype=np.float64) * scale
            n_seeds = sub["n_seeds"].to_numpy(dtype=int)

            ax.plot(
                xs,
                ys,
                label=label,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.5,
                markersize=9,
                zorder=3,
            )
            # Only draw std band where repeated runs exist (no fake variance for n_seeds == 1)
            mask = (n_seeds > 1) & np.isfinite(stds)
            if np.any(mask):
                lo = ys[mask] - stds[mask]
                hi = ys[mask] + stds[mask]
                if log_y:
                    lo = np.maximum(lo, 1e-6)
                ax.fill_between(xs[mask], lo, hi, color=color, alpha=0.18, zorder=2)

        ax.set_title(title, fontsize=fontsize, pad=8)
        ax.set_ylabel(ylabel, fontsize=fontsize)
        ax.tick_params(labelsize=14)
        ax.set_xlim(x_min * 0.85, x_max * 1.18)

    axes[1, 0].set_xlabel(r"Training Set Size $N_{\mathrm{train}}$ (log scale)", fontsize=fontsize)
    axes[1, 1].set_xlabel(r"Training Set Size $N_{\mathrm{train}}$ (log scale)", fontsize=fontsize)
    _style_legend(axes[0, 0], loc="lower right", fontsize=12)

    if x_min < q_boundary < x_max:
        axes[0, 0].text(
            0.03,
            0.93,
            "Shaded: Quantum-Comparable ($N \\leq 2000$)",
            transform=axes[0, 0].transAxes,
            fontsize=12,
            color="#2c4f73",
            bbox={"boxstyle": "square,pad=0.3", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
        )

    fig.suptitle(
        "Classical SVM Learning Curves on SUSY (8 Raw Features, Evaluated on Holdout 10k)",
        fontsize=20,
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig_pdf_and_png(fig, figures_dir, "fig04_learning_curves")


def _plot_fig05_best_rbf_diagnostics(
    predictions_store: dict[tuple[str, str], dict[str, Any]],
    figures_dir: Path,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 12.5))
    fontsize = 17

    configs = [
        ("low_level_8", "Best RBF — 8 Raw Kinematic Features (8-Qubit Baseline)"),
        ("all_18", "Best RBF — 18 Complete Features (Classical Ceiling)"),
    ]

    for row_idx, (feat_key, row_title) in enumerate(configs):
        entry = predictions_store[(feat_key, "rbf")]
        y_true = entry["y_true"]
        y_pred = entry["y_pred"]
        y_prob = entry["y_prob"]
        metrics = entry["metrics"]

        # Left panel: normalized confusion matrix
        cm_norm = confusion_matrix(y_true, y_pred, normalize="true")
        cm_raw = confusion_matrix(y_true, y_pred)
        annot = np.empty_like(cm_norm, dtype=object)
        for i in range(2):
            for j in range(2):
                annot[i, j] = f"{cm_norm[i, j] * 100:.1f}%\n(n={cm_raw[i, j]:,})"

        ax_cm = axes[row_idx, 0]
        sns.heatmap(
            cm_norm * 100.0,
            ax=ax_cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=100.0,
            cbar_kws={"label": "Row Percentage (%)"},
            annot_kws={"fontsize": 13},
            xticklabels=["Background (0)", "Signal (1)"],
            yticklabels=["Background (0)", "Signal (1)"],
        )
        ax_cm.set_title(f"{row_title}\nNormalized Confusion Matrix", fontsize=fontsize - 1, pad=8)
        ax_cm.set_xlabel("Predicted Class", fontsize=fontsize - 1)
        ax_cm.set_ylabel("True Class", fontsize=fontsize - 1)
        ax_cm.tick_params(labelsize=13)

        # Right panel: calibrated probability distribution by class
        ax_prob = axes[row_idx, 1]
        ax_prob.grid(axis="both", linestyle="--", alpha=0.7)
        bins = np.linspace(0.0, 1.0, 31)
        ax_prob.hist(
            y_prob[y_true == 0],
            bins=bins,
            density=True,
            alpha=0.55,
            color=BG_COLOR,
            edgecolor=BG_COLOR,
            linewidth=1.0,
            label="Background (y=0)",
        )
        ax_prob.hist(
            y_prob[y_true == 1],
            bins=bins,
            density=True,
            alpha=0.55,
            color=SIG_COLOR,
            edgecolor=SIG_COLOR,
            linewidth=1.0,
            label="Signal (y=1)",
        )
        ax_prob.axvline(0.5, color="#333333", linestyle="--", linewidth=1.6, label="Threshold = 0.5")
        ax_prob.set_title(
            f"Calibrated Probabilities (ROC-AUC={metrics['roc_auc']:.4f}, Brier={metrics['brier_score']:.4f})",
            fontsize=fontsize - 1,
            pad=8,
        )
        ax_prob.set_xlabel("Calibrated Signal Probability $P(y=1 \\mid x)$", fontsize=fontsize - 1)
        ax_prob.set_ylabel("Density", fontsize=fontsize - 1)
        ax_prob.tick_params(labelsize=13)
        _style_legend(ax_prob, loc="upper center", fontsize=12)

    fig.suptitle(
        "Best RBF SVM Diagnostics on Sealed SUSY Holdout (10k)",
        fontsize=20,
        y=1.01,
    )
    fig.tight_layout()
    return _save_fig_pdf_and_png(fig, figures_dir, "fig05_best_rbf_diagnostics")


# ---------------------------------------------------------------------------
# W&B Logging & Artifact Upload
# ---------------------------------------------------------------------------


def _log_subgroup_runs_to_wandb(
    *,
    output_dir: Path,
    summary: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    figures: dict[str, dict[str, Path]],
    hardware: dict[str, Any],
    seed: int,
    dry_run: bool,
    wandb_entity: str,
    wandb_project: str,
    wandb_group: str,
    wandb_module: Any = None,
) -> dict[str, Any] | None:
    if os.environ.get("WANDB_MODE", "").strip().lower() == "disabled":
        return None

    wb = wandb_module
    if wb is None:
        try:
            import wandb as wb  # type: ignore[no-redef]
        except Exception:
            return None

    tags = ["exp02", "classical-svm", "susy"]
    if dry_run:
        tags.append("dry-run")

    base_config = {
        "experiment": "exp02-classical-svm",
        "seed": seed,
        "dry_run": dry_run,
        **hardware,
    }

    subgroups_spec = [
        {
            "job_type": "scaler-ablation",
            "detail": "6-scalers-low8",
            "metrics": {
                "scaler_ablation/best_roc_auc": summary["subgroup1_scaler_ablation"]["best_roc_auc"],
                "scaler_ablation/best_accuracy": summary["subgroup1_scaler_ablation"]["best_accuracy"],
            },
            "tables": ["table_01_scaler_ablation"],
            "figures": ["fig01_scaler_ablation"],
            "upload_artifact": False,
        },
        {
            "job_type": "kernel-grid-search",
            "detail": "4-kernels-low8",
            "metrics": {
                "kernel_grid/rbf_best_roc_auc": summary["subgroup2_kernel_grid"]["best_roc_auc_by_kernel"]["rbf"],
                "kernel_grid/poly_best_roc_auc": summary["subgroup2_kernel_grid"]["best_roc_auc_by_kernel"]["poly"],
                "kernel_grid/sigmoid_best_roc_auc": summary["subgroup2_kernel_grid"]["best_roc_auc_by_kernel"]["sigmoid"],
                "kernel_grid/linear_best_roc_auc": summary["subgroup2_kernel_grid"]["best_roc_auc_by_kernel"]["linear"],
                "kernel_grid/rbf_optimum_is_interior": int(summary["subgroup2_kernel_grid"]["rbf_optimum_is_interior"]),
            },
            "tables": ["table_02_kernel_grid_summary"],
            "figures": ["fig02_rbf_heatmap"],
            "upload_artifact": False,
        },
        {
            "job_type": "feature-set-comparison",
            "detail": "low8-vs-all18-50k",
            "metrics": {
                "holdout/rbf_low8_roc_auc": summary["subgroup3_feature_comparison"]["rbf_low_level_8"]["roc_auc"],
                "holdout/rbf_low8_accuracy": summary["subgroup3_feature_comparison"]["rbf_low_level_8"]["accuracy"],
                "holdout/rbf_low8_brier": summary["subgroup3_feature_comparison"]["rbf_low_level_8"]["brier_score"],
                "holdout/rbf_all18_roc_auc": summary["subgroup3_feature_comparison"]["rbf_all_18"]["roc_auc"],
                "holdout/rbf_all18_accuracy": summary["subgroup3_feature_comparison"]["rbf_all_18"]["accuracy"],
                "holdout/rbf_all18_brier": summary["subgroup3_feature_comparison"]["rbf_all_18"]["brier_score"],
                "holdout/rbf_all18_tuning_best_roc_auc": summary["subgroup3_feature_comparison"]["rbf_all_18_tuning"]["best_roc_auc"],
                "holdout/rbf_all18_optimum_is_interior": int(summary["subgroup3_feature_comparison"]["rbf_all_18_tuning"]["optimum_is_interior"]),
            },
            "tables": ["table_03_feature_set_comparison", "table_04_mcnemar_tests"],
            "figures": ["fig03_roc_pr_kernels", "fig05_best_rbf_diagnostics"],
            "upload_artifact": False,
        },
        {
            "job_type": "learning-curve",
            "detail": "rbf-vs-linear-low8",
            "metrics": {
                "learning_curve/num_configs": int(len(tables["table_05_learning_curve"])),
                "learning_curve/rbf_max_roc_auc": float(
                    tables["table_05_learning_curve"]
                    .loc[tables["table_05_learning_curve"]["kernel"] == "rbf", "roc_auc_mean"]
                    .max()
                ),
                "learning_curve/linear_max_roc_auc": float(
                    tables["table_05_learning_curve"]
                    .loc[tables["table_05_learning_curve"]["kernel"] == "linear", "roc_auc_mean"]
                    .max()
                ),
            },
            "tables": ["table_05_learning_curve"],
            "figures": ["fig04_learning_curves"],
            "upload_artifact": True,
        },
    ]

    logged_runs: list[str] = []
    artifact_uploaded = False

    for spec in subgroups_spec:
        run_name = f"exp02__{spec['job_type']}__{spec['detail']}__seed{seed}"
        run = wb.init(
            entity=wandb_entity,
            project=wandb_project,
            group=wandb_group,
            job_type=spec["job_type"],
            name=run_name,
            tags=tags,
            config={**base_config, "subgroup": spec["job_type"]},
            reinit=True,
        )
        try:
            payload: dict[str, Any] = dict(spec["metrics"])
            for tname in spec["tables"]:
                df = tables[tname]
                payload[f"tables/{tname}"] = wb.Table(
                    columns=list(df.columns),
                    data=df.where(pd.notnull(df), None).values.tolist(),
                )
            for fname in spec["figures"]:
                png_path = figures[fname]["png"]
                if png_path.is_file():
                    payload[f"figures/{fname}"] = wb.Image(str(png_path))
            wb.log(payload)

            if spec["upload_artifact"] and getattr(wb, "Artifact", None) is not None:
                art = wb.Artifact(
                    name=DEFAULT_RESULTS_ARTIFACT,
                    type="experiment-results",
                    metadata={
                        "experiment": "exp02-classical-svm",
                        "seed": seed,
                        "dry_run": dry_run,
                        "best_scaler": summary["subgroup1_scaler_ablation"]["best_scaler"],
                    },
                )
                art.add_dir(str(output_dir / "tables"), name="tables")
                art.add_dir(str(output_dir / "figures"), name="figures")
                art.add_file(str(output_dir / "exp02_summary.json"), name="exp02_summary.json")
                log_art_fn = getattr(run, "log_artifact", None) or getattr(wb, "log_artifact", None)
                if log_art_fn is not None:
                    log_art_fn(art)
                    artifact_uploaded = True
            logged_runs.append(run_name)
        finally:
            wb.finish()

    return {
        "runs": logged_runs,
        "artifact_uploaded": artifact_uploaded,
        "artifact_name": DEFAULT_RESULTS_ARTIFACT if artifact_uploaded else None,
    }


# ---------------------------------------------------------------------------
# Main Experiment Orchestrator
# ---------------------------------------------------------------------------


def run_classical_svm_benchmark(
    *,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seed: int = 42,
    n_jobs: str | int | None = "auto",
    cache_size_mb: str | int | float | None = "auto",
    dry_run: bool = False,
    enable_wandb: bool = True,
    wandb_entity: str = DEFAULT_WANDB_ENTITY,
    wandb_project: str = DEFAULT_WANDB_PROJECT,
    wandb_group: str = DEFAULT_WANDB_GROUP,
    dataset_artifact: str = DEFAULT_DATASET_ARTIFACT,
    wandb_module: Any = None,
) -> dict[str, Any]:
    """Run Experiment 2 (exp02-classical-svm): exhaustive classical SVM benchmark on SUSY."""
    t_start = time.perf_counter()

    hardware = resolve_hardware_config(n_jobs=n_jobs, cache_size_mb=cache_size_mb)
    n_jobs_eff = hardware["n_jobs_effective"]
    cache_mb = hardware["cache_size_mb"]

    out_root = Path(output_dir)
    tables_dir = out_root / "tables"
    figures_dir = out_root / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Resolve, SHA-256 verify, and load datasets (zero holdout leakage)
    ds_bundle = resolve_and_load_datasets(
        dataset_dir,
        wandb_entity=wandb_entity,
        wandb_project=wandb_project,
        dataset_artifact=dataset_artifact,
        wandb_module=wandb_module,
    )
    dev_full_df = ds_bundle["frames"]["dev_50k"]
    holdout_full_df = ds_bundle["frames"]["holdout_10k"]
    quantum_5k_full_df = ds_bundle["frames"]["quantum_5k"]

    # Apply fast caps ONLY in --dry-run mode
    if dry_run:
        dev_df = _stratified_subsample(dev_full_df, min(400, len(dev_full_df)), seed=seed)
        holdout_df = _stratified_subsample(holdout_full_df, min(250, len(holdout_full_df)), seed=seed)
        quantum_5k_df = _stratified_subsample(quantum_5k_full_df, min(240, len(quantum_5k_full_df)), seed=seed)
        n_tune = min(240, len(dev_df))
        cv_splits = 3
        max_iter_grid = MAX_ITER_SAFEGUARD_GRID_DRY_RUN
        max_iter_final = MAX_ITER_SAFEGUARD_FINAL_DRY_RUN
    else:
        dev_df = dev_full_df
        holdout_df = holdout_full_df
        quantum_5k_df = quantum_5k_full_df
        n_tune = min(10_000, len(dev_df))
        cv_splits = 5
        max_iter_grid = MAX_ITER_SAFEGUARD_GRID
        max_iter_final = MAX_ITER_SAFEGUARD_FINAL

    tune_df = _stratified_subsample(dev_df, n_tune, seed=seed)
    X_tune_low8, y_tune = _extract_xy(tune_df, SUSY_LOW_LEVEL_FEATURES)

    # 2. Subgroup 1: Scaler ablation (8 raw features, N_tune, 5-fold CV)
    sg1 = _run_subgroup1_scaler_ablation(
        X_tune_low8,
        y_tune,
        cv_splits=cv_splits,
        seed=seed,
        n_jobs_effective=n_jobs_eff,
        cache_size_mb=cache_mb,
    )
    table_01 = sg1["table_01"]
    best_scaler = sg1["best_scaler"]
    _write_table_csv_and_tex(
        table_01,
        tables_dir / "table_01_scaler_ablation.csv",
        tables_dir / "table_01_scaler_ablation.tex",
        caption="Preprocessor ablation on SUSY (8 raw kinematic features, RBF SVM, stratified CV).",
        label="tab:exp02_scaler_ablation",
    )

    # 3. Subgroup 2: Kernel grid search + RBF local log refinement + class_weight ablation
    sg2 = _run_subgroup2_kernel_grid_search(
        X_tune_low8,
        y_tune,
        best_scaler=best_scaler,
        cv_splits=cv_splits,
        seed=seed,
        dry_run=dry_run,
        n_jobs_effective=n_jobs_eff,
        cache_size_mb=cache_mb,
        max_iter_grid=max_iter_grid,
    )
    table_02 = sg2["table_02"]
    _write_table_csv_and_tex(
        table_02,
        tables_dir / "table_02_kernel_grid_summary.csv",
        tables_dir / "table_02_kernel_grid_summary.tex",
        caption="Kernel hyperparameter tuning summary and class-weight ablation on SUSY (8 raw features, CV).",
        label="tab:exp02_kernel_grid_summary",
    )
    sg2["rbf_grid_coarse"].to_csv(tables_dir / "rbf_grid_coarse.csv", index=False)
    sg2["rbf_grid_refined"].to_csv(tables_dir / "rbf_grid_refined.csv", index=False)

    # 4. Subgroup 3: Feature set comparison (8 raw vs 18 complete on 50k -> holdout_10k, SEQUENTIAL)
    sg3 = _run_subgroup3_feature_set_comparison(
        dev_df,
        holdout_df,
        tune_df,
        best_scaler=best_scaler,
        best_params_by_kernel=sg2["best_params_by_kernel"],
        cv_splits=cv_splits,
        seed=seed,
        dry_run=dry_run,
        n_jobs_effective=n_jobs_eff,
        cache_size_mb=cache_mb,
        max_iter_grid=max_iter_grid,
        max_iter_final=max_iter_final,
    )
    table_03 = sg3["table_03"]
    table_04 = sg3["table_04"]
    _write_table_csv_and_tex(
        table_03,
        tables_dir / "table_03_feature_set_comparison.csv",
        tables_dir / "table_03_feature_set_comparison.tex",
        caption="Final classical SVM performance on sealed SUSY holdout (10k) with 95% bootstrap CIs (8 raw vs. 18 complete features).",
        label="tab:exp02_feature_set_comparison",
    )
    _write_table_csv_and_tex(
        table_04,
        tables_dir / "table_04_mcnemar_tests.csv",
        tables_dir / "table_04_mcnemar_tests.tex",
        caption="Exact paired McNemar tests on sealed SUSY holdout (10k): 8 vs. 18 features and RBF vs. alternative kernels.",
        label="tab:exp02_mcnemar_tests",
    )
    sg3["rbf_grid_all18_coarse"].to_csv(tables_dir / "rbf_grid_all18_coarse.csv", index=False)
    sg3["rbf_grid_all18_refined"].to_csv(tables_dir / "rbf_grid_all18_refined.csv", index=False)

    # 5. Subgroup 4: Learning curves (RBF vs Linear on 8 raw features, parallelized)
    lc_params_by_kernel = {
        "rbf": dict(sg3["effective_params_50k"]["low_level_8__rbf"]),
        "linear": dict(sg3["effective_params_50k"]["low_level_8__linear"]),
    }
    sg3_low8_records = {
        kernel: sg3["predictions"][("low_level_8", kernel)]
        for kernel in ("rbf", "linear")
    }
    sg4 = _run_subgroup4_learning_curve(
        dev_df,
        quantum_5k_df,
        holdout_df,
        best_scaler=best_scaler,
        best_params_by_kernel=lc_params_by_kernel,
        subgroup3_low8_records=sg3_low8_records,
        seed=seed,
        dry_run=dry_run,
        n_jobs_effective=n_jobs_eff,
        cache_size_mb=cache_mb,
        max_iter_final=max_iter_final,
    )
    table_05 = sg4["table_05"]
    _write_table_csv_and_tex(
        table_05,
        tables_dir / "table_05_learning_curve.csv",
        tables_dir / "table_05_learning_curve.tex",
        caption="Classical SVM learning curves (RBF vs. Linear, 8 raw features) across quantum-comparable and asymptotic regimes.",
        label="tab:exp02_learning_curve",
    )
    sg4["per_seed_df"].to_csv(tables_dir / "learning_curve_per_seed.csv", index=False)

    # 6. Generate 5 publication-quality figures (PDF + 300 DPI PNG)
    figures = {
        "fig01_scaler_ablation": _plot_fig01_scaler_ablation(
            table_01, figures_dir, best_scaler=best_scaler
        ),
        "fig02_rbf_heatmap": _plot_fig02_rbf_heatmap(
            sg2["rbf_grid_coarse"],
            sg2["rbf_grid_refined"],
            figures_dir,
            rbf_optimum_is_interior=sg2["rbf_optimum_is_interior"],
        ),
        "fig03_roc_pr_kernels": _plot_fig03_roc_pr_kernels(sg3["predictions"], figures_dir),
        "fig04_learning_curves": _plot_fig04_learning_curves(table_05, figures_dir),
        "fig05_best_rbf_diagnostics": _plot_fig05_best_rbf_diagnostics(sg3["predictions"], figures_dir),
    }

    # 7. Assemble strictly portable exp02_summary.json (no absolute paths)
    sg3_summary_models: dict[str, Any] = {}
    for row in table_03.to_dict(orient="records"):
        key = f"{row['kernel']}_{row['feature_set']}"
        sg3_summary_models[key] = row

    best_roc_by_kernel: dict[str, float] = {}
    for kernel in ("rbf", "poly", "sigmoid", "linear"):
        sub_k = table_02[(table_02["kernel"] == kernel) & (table_02["selected_for_stage3"])]
        best_roc_by_kernel[kernel] = float(sub_k.iloc[0]["roc_auc_mean"])

    total_runtime_s = time.perf_counter() - t_start

    summary: dict[str, Any] = _json_sanitize(
        {
            "experiment": "exp02-classical-svm",
            "seed": seed,
            "dry_run": dry_run,
            "protocol": {
                "n_tune": int(n_tune),
                "cv_splits": int(cv_splits),
                "dev_rows_used": int(len(dev_df)),
                "holdout_rows_used": int(len(holdout_df)),
                "quantum_5k_rows_used": int(len(quantum_5k_df)),
                "max_iter_safeguard_grid": int(max_iter_grid),
                "max_iter_safeguard_final": int(max_iter_final),
                "calibration_method": "sigmoid",
                "bootstrap_resamples": 100 if dry_run else 1000,
                "subgroup3_execution_mode": "sequential",
            },
            "hardware": hardware,
            "paths": {
                "dataset_dir": _to_portable_path(dataset_dir, reference_dir=out_root),
                "output_dir": _to_portable_path(out_root),
                "summary_file": "exp02_summary.json",
                "tables": {
                    "table_01_scaler_ablation": {
                        "csv": "tables/table_01_scaler_ablation.csv",
                        "tex": "tables/table_01_scaler_ablation.tex",
                    },
                    "table_02_kernel_grid_summary": {
                        "csv": "tables/table_02_kernel_grid_summary.csv",
                        "tex": "tables/table_02_kernel_grid_summary.tex",
                    },
                    "rbf_grid_coarse": {"csv": "tables/rbf_grid_coarse.csv"},
                    "rbf_grid_refined": {"csv": "tables/rbf_grid_refined.csv"},
                    "rbf_grid_all18_coarse": {"csv": "tables/rbf_grid_all18_coarse.csv"},
                    "rbf_grid_all18_refined": {"csv": "tables/rbf_grid_all18_refined.csv"},
                    "table_03_feature_set_comparison": {
                        "csv": "tables/table_03_feature_set_comparison.csv",
                        "tex": "tables/table_03_feature_set_comparison.tex",
                    },
                    "table_04_mcnemar_tests": {
                        "csv": "tables/table_04_mcnemar_tests.csv",
                        "tex": "tables/table_04_mcnemar_tests.tex",
                    },
                    "table_05_learning_curve": {
                        "csv": "tables/table_05_learning_curve.csv",
                        "tex": "tables/table_05_learning_curve.tex",
                    },
                    "learning_curve_per_seed": {"csv": "tables/learning_curve_per_seed.csv"},
                },
                "figures": {
                    key: {fmt: f"figures/{p.name}" for fmt, p in paths.items()}
                    for key, paths in figures.items()
                },
            },
            "verified_datasets": ds_bundle["verified_files"],
            "subgroup1_scaler_ablation": {
                "best_scaler": best_scaler,
                "best_scaler_by_accuracy": sg1["best_scaler_by_accuracy"],
                "best_differs_by_accuracy": sg1["best_differs_by_accuracy"],
                "best_roc_auc": float(table_01.iloc[0]["roc_auc_mean"]),
                "best_accuracy": float(table_01.iloc[0]["accuracy_mean"]),
            },
            "subgroup2_kernel_grid": {
                "best_params_by_kernel": sg2["best_params_by_kernel"],
                "best_roc_auc_by_kernel": best_roc_by_kernel,
                "best_by_accuracy_by_kernel": sg2["best_by_accuracy_by_kernel"],
                "max_iter_hits_by_kernel": sg2["max_iter_hits_by_kernel"],
                "rbf_coarse_center": sg2["rbf_coarse_center"],
                "rbf_optimum_is_interior": sg2["rbf_optimum_is_interior"],
            },
            "subgroup3_feature_comparison": {
                **sg3_summary_models,
                "rbf_all_18_tuning": sg3["rbf_all_18_tuning"],
                "rbf_50k_scale_check": sg3["rbf_scale_check"],
                "effective_params_50k": sg3["effective_params_50k"],
            },
            "subgroup4_learning_curve": {
                "num_aggregated_points": int(len(table_05)),
                "num_total_runs": int(len(sg4["per_seed_df"])),
                "params_used": lc_params_by_kernel,
                "reused_full_dev_from_subgroup3": True,
            },
            "total_runtime_s": round(total_runtime_s, 3),
        }
    )

    summary_path = out_root / "exp02_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    tables_dict = {
        "table_01_scaler_ablation": table_01,
        "table_02_kernel_grid_summary": table_02,
        "table_03_feature_set_comparison": table_03,
        "table_04_mcnemar_tests": table_04,
        "table_05_learning_curve": table_05,
    }

    wandb_result = None
    if enable_wandb:
        wandb_result = _log_subgroup_runs_to_wandb(
            output_dir=out_root,
            summary=summary,
            tables=tables_dict,
            figures=figures,
            hardware=hardware,
            seed=seed,
            dry_run=dry_run,
            wandb_entity=wandb_entity,
            wandb_project=wandb_project,
            wandb_group=wandb_group,
            wandb_module=wandb_module,
        )

    return {
        "output_dir": out_root,
        "summary": summary,
        "tables": tables_dict,
        "figures": figures,
        "wandb": wandb_result,
    }
