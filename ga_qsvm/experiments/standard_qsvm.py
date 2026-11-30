from __future__ import annotations

import json
import math
import os
import platform
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sympy as sp
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.circuit.library import (
    EfficientSU2,
    PauliFeatureMap,
    TwoLocal,
    ZFeatureMap,
    ZZFeatureMap,
)
from scipy.spatial.distance import cdist
from scipy.stats import binomtest
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, QuantileTransformer, RobustScaler
from sklearn.svm import SVC

from ga_qsvm.datasets.susy import (
    SUSY_LOW_LEVEL_FEATURES,
    SUSY_TARGET_COLUMN,
    compute_file_sha256,
)

EXPERIMENT_NAME = "exp03-standard-qsvm"
DEFAULT_WANDB_ENTITY = "isabeln-universidaddistrital"
DEFAULT_WANDB_PROJECT = "GA-QSVM-SUSY"
DEFAULT_WANDB_GROUP = "exp03-standard-qsvm"
DEFAULT_DATASET_DIR = "results/exp01_eda_susy/datasets"
DEFAULT_FALLBACK_CACHE_DIR = "results/downloaded/susy_benchmark_datasets"
DEFAULT_DATASET_ARTIFACT = (
    "isabeln-universidaddistrital/GA-QSVM-SUSY/susy-benchmark-datasets:latest"
)
DEFAULT_OUTPUT_DIR = "results/exp03_standard_qsvm"

REQUIRED_SPLIT_FILES: dict[str, str] = {
    "holdout_10k": "susy_test_holdout_10k_stratified.csv",
    "dev_50k": "susy_dev_50k_stratified.csv",
    "quantum_5k": "susy_quantum_pool_5k_balanced.csv",
    "quantum_2k": "susy_quantum_pool_2k_balanced.csv",
}

ANSATZ_FAMILIES: tuple[str, ...] = (
    "z_feature_map",
    "zz_linear",
    "zz_full",
    "pauli_zy_zz_linear",
    "efficient_su2_linear",
    "two_local_ryrz_cx",
)

ANSATZ_DISPLAY_NAMES: dict[str, str] = {
    "z_feature_map": "Z Feature Map",
    "zz_linear": "ZZ (Linear)",
    "zz_full": "ZZ (Full)",
    "pauli_zy_zz_linear": "Pauli (Z, Y, ZZ)",
    "efficient_su2_linear": "EfficientSU2 (Linear)",
    "two_local_ryrz_cx": "TwoLocal (RY, RZ, CX)",
}

ANGULAR_ENCODERS: tuple[str, ...] = (
    "minmax_0_2pi",
    "minmax_0_pi",
    "clip_p01_p99_minmax_0_2pi",
    "clip_p01_p99_minmax_0_pi",
    "quantile_uniform_0_2pi",
    "quantile_uniform_0_pi",
)

ANGULAR_ENCODER_META: dict[str, dict[str, str]] = {
    "minmax_0_2pi": {"family": "MinMax", "range_label": "[0, 2pi]"},
    "minmax_0_pi": {"family": "MinMax", "range_label": "[0, pi]"},
    "clip_p01_p99_minmax_0_2pi": {"family": "Clip P01-P99", "range_label": "[0, 2pi]"},
    "clip_p01_p99_minmax_0_pi": {"family": "Clip P01-P99", "range_label": "[0, pi]"},
    "quantile_uniform_0_2pi": {"family": "Quantile Uniform", "range_label": "[0, 2pi]"},
    "quantile_uniform_0_pi": {"family": "Quantile Uniform", "range_label": "[0, pi]"},
}

# Colorblind-safe Okabe-Ito palette
OKABE_ITO: dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "bluish_green": "#009E73",
    "vermilion": "#D55E00",
    "reddish_purple": "#CC79A7",
    "sky_blue": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#222222",
    "gray": "#666666",
}

ANSATZ_COLORS: dict[str, str] = {
    "z_feature_map": OKABE_ITO["blue"],
    "zz_linear": OKABE_ITO["orange"],
    "zz_full": OKABE_ITO["vermilion"],
    "pauli_zy_zz_linear": OKABE_ITO["bluish_green"],
    "efficient_su2_linear": OKABE_ITO["reddish_purple"],
    "two_local_ryrz_cx": OKABE_ITO["sky_blue"],
}

MODEL_MARKERS: dict[str, str] = {
    "FQK": "^",
    "PQK": "v",
    "RBF": "s",
}

EVAL_METRIC_COLUMNS: tuple[str, ...] = (
    "accuracy",
    "balanced_accuracy",
    "roc_auc",
    "pr_auc",
    "f1",
    "precision",
    "recall",
    "brier_score",
    "n_support_vectors",
    "support_vector_ratio",
    "statevector_time_s",
    "kernel_time_s",
    "fit_time_s",
    "predict_time_s",
)


# ---------------------------------------------------------------------------
# Portable Path & Serialization Utilities
# ---------------------------------------------------------------------------


def to_portable_path(path: str | Path, *, base: str | Path | None = None) -> str:
    """Convert any filesystem path to a portable relative POSIX path (never absolute)."""
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix()
    if base is not None:
        try:
            return p.resolve().relative_to(Path(base).resolve()).as_posix()
        except ValueError:
            pass
    try:
        return p.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return p.name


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


def write_table_csv_and_tex(
    df: pd.DataFrame,
    csv_path: Path,
    tex_path: Path,
    *,
    caption: str,
    label: str,
    display_columns: Sequence[str] | None = None,
) -> None:
    """Save a DataFrame as CSV and publication-ready LaTeX booktabs table."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    tex_df = df[list(display_columns)] if display_columns is not None else df
    col_spec = []
    for col in tex_df.columns:
        dtype = tex_df[col].dtype
        col_spec.append("r" if np.issubdtype(dtype, np.number) else "l")
    header_cells = [_escape_latex(col.replace("_", " ").title()) for col in tex_df.columns]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{_escape_latex(caption)}}}",
        f"\\label{{{label}}}",
        r"\resizebox{\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{''.join(col_spec)}}}",
        r"\toprule",
        " & ".join(header_cells) + r" \\",
        r"\midrule",
    ]
    for _, row in tex_df.iterrows():
        cells = [_format_latex_cell(row[col]) for col in tex_df.columns]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ]
    )
    tex_path.write_text("\n".join(lines), encoding="utf-8")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return to_portable_path(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    return obj


# ---------------------------------------------------------------------------
# Safe Parallelism & Hardware Metadata
# ---------------------------------------------------------------------------


def _read_proc_meminfo_gb() -> tuple[float | None, float | None]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return None, None
    total_kb: int | None = None
    avail_kb: int | None = None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
    except Exception:
        return None, None
    total_gb = round(total_kb / (1024.0 * 1024.0), 2) if total_kb is not None else None
    avail_gb = round(avail_kb / (1024.0 * 1024.0), 2) if avail_kb is not None else None
    return total_gb, avail_gb


def resolve_safe_n_jobs(
    requested: str | int | None = None,
    *,
    cpu_count: int | None = None,
) -> dict[str, Any]:
    """Resolve safe worker count reserving OS/AnyDesk cores and guarding BLAS threads."""
    detected_cpus = int(cpu_count if cpu_count is not None else (os.cpu_count() or 1))
    detected_cpus = max(1, detected_cpus)

    if detected_cpus >= 64:
        reserved_cores = 8
        auto_workers = max(1, min(detected_cpus // 2, detected_cpus - reserved_cores))
    elif detected_cpus >= 16:
        reserved_cores = 4
        auto_workers = max(1, detected_cpus - reserved_cores)
    elif detected_cpus >= 8:
        reserved_cores = 2
        auto_workers = max(1, detected_cpus - reserved_cores)
    else:
        reserved_cores = 1
        auto_workers = max(1, detected_cpus - reserved_cores)

    max_safe_workers = max(1, detected_cpus - reserved_cores)

    req_source = "explicit"
    raw_req: str | int
    if requested is None or str(requested).strip() == "":
        env_n_jobs = os.environ.get("N_JOBS", "").strip()
        env_max_workers = os.environ.get("GA_QSVM_MAX_WORKERS", "").strip()
        if env_n_jobs:
            raw_req = env_n_jobs
            req_source = "env:N_JOBS"
        elif env_max_workers:
            raw_req = env_max_workers
            req_source = "env:GA_QSVM_MAX_WORKERS"
        else:
            raw_req = "auto"
            req_source = "default:auto"
    else:
        raw_req = requested

    if isinstance(raw_req, str) and raw_req.strip().lower() == "auto":
        effective = auto_workers
        requested_label = "auto"
    else:
        try:
            req_int = int(raw_req)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid n_jobs value {raw_req!r}; expected 'auto' or an integer."
            ) from exc
        if req_int == -1:
            effective = max_safe_workers
        elif req_int <= 0:
            effective = auto_workers
        else:
            effective = max(1, min(req_int, max_safe_workers))
        requested_label = str(req_int)

    mem_total_gb, mem_avail_gb = _read_proc_meminfo_gb()
    blas_capped = effective > 1

    return {
        "detected_cpus": detected_cpus,
        "reserved_cores": reserved_cores,
        "max_safe_workers": max_safe_workers,
        "auto_workers": auto_workers,
        "requested_n_jobs": requested_label,
        "request_source": req_source,
        "n_jobs_effective": effective,
        "blas_threads_capped_to_1": blas_capped,
        "mem_total_gb": mem_total_gb,
        "mem_available_gb": mem_avail_gb,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
    }


def _configure_worker_blas_threads() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _log_hardware_banner(hw: dict[str, Any]) -> None:
    mem_str = (
        f"{hw['mem_available_gb']:.1f} GB available / {hw['mem_total_gb']:.1f} GB total"
        if hw["mem_total_gb"] is not None and hw["mem_available_gb"] is not None
        else "unknown"
    )
    print(
        f"[{EXPERIMENT_NAME}] Hardware configuration: "
        f"detected_cpus={hw['detected_cpus']}, reserved_cores={hw['reserved_cores']}, "
        f"requested_n_jobs={hw['requested_n_jobs']} ({hw['request_source']}), "
        f"n_jobs_effective={hw['n_jobs_effective']}, "
        f"blas_capped={hw['blas_threads_capped_to_1']}, memory={mem_str}"
    )


# ---------------------------------------------------------------------------
# Leak-Free Angular Scalers
# ---------------------------------------------------------------------------


class PercentileClipMinMaxScaler(TransformerMixin, BaseEstimator):
    """Leak-free percentile clipping followed by linear min-max scaling to an angular interval."""

    def __init__(
        self,
        lower_pct: float = 1.0,
        upper_pct: float = 99.0,
        feature_range: tuple[float, float] = (0.0, 2.0 * math.pi),
    ) -> None:
        self.lower_pct = lower_pct
        self.upper_pct = upper_pct
        self.feature_range = feature_range

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "PercentileClipMinMaxScaler":
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}")
        if not (0.0 <= self.lower_pct < self.upper_pct <= 100.0):
            raise ValueError(
                f"Invalid percentile bounds: lower_pct={self.lower_pct}, upper_pct={self.upper_pct}"
            )
        self.n_features_in_ = arr.shape[1]
        self.lower_bounds_ = np.percentile(arr, self.lower_pct, axis=0)
        self.upper_bounds_ = np.percentile(arr, self.upper_pct, axis=0)
        self.span_ = self.upper_bounds_ - self.lower_bounds_
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "lower_bounds_"):
            raise RuntimeError("PercentileClipMinMaxScaler must be fitted before transform().")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected 2D array with {self.n_features_in_} features, got shape {arr.shape}"
            )
        clipped = np.clip(arr, self.lower_bounds_, self.upper_bounds_)
        low, high = float(self.feature_range[0]), float(self.feature_range[1])
        safe_span = np.where(self.span_ > 1e-12, self.span_, 1.0)
        unit = np.where(self.span_ > 1e-12, (clipped - self.lower_bounds_) / safe_span, 0.0)
        scaled = low + unit * (high - low)
        return np.clip(scaled, low, high)


class QuantileUniformAngularScaler(TransformerMixin, BaseEstimator):
    """Leak-free empirical quantile uniform mapping scaled into [0, upper]."""

    def __init__(
        self,
        upper: float = 2.0 * math.pi,
        n_quantiles: int = 1000,
        random_state: int = 42,
    ) -> None:
        self.upper = upper
        self.n_quantiles = n_quantiles
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "QuantileUniformAngularScaler":
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {arr.shape}")
        self.n_features_in_ = arr.shape[1]
        eff_q = max(2, min(int(self.n_quantiles), arr.shape[0]))
        self.transformer_ = QuantileTransformer(
            n_quantiles=eff_q,
            output_distribution="uniform",
            subsample=100_000,
            random_state=self.random_state,
        )
        self.transformer_.fit(arr)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "transformer_"):
            raise RuntimeError("QuantileUniformAngularScaler must be fitted before transform().")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected 2D array with {self.n_features_in_} features, got shape {arr.shape}"
            )
        unit = self.transformer_.transform(arr)
        return np.clip(unit * float(self.upper), 0.0, float(self.upper))


def make_angular_scaler(name: str, *, seed: int = 42) -> TransformerMixin:
    """Instantiate one of the 6 angular encoding scalers for the 3x2 ablation."""
    if name == "minmax_0_2pi":
        return MinMaxScaler(feature_range=(0.0, 2.0 * math.pi))
    if name == "minmax_0_pi":
        return MinMaxScaler(feature_range=(0.0, math.pi))
    if name == "clip_p01_p99_minmax_0_2pi":
        return PercentileClipMinMaxScaler(
            lower_pct=1.0, upper_pct=99.0, feature_range=(0.0, 2.0 * math.pi)
        )
    if name == "clip_p01_p99_minmax_0_pi":
        return PercentileClipMinMaxScaler(
            lower_pct=1.0, upper_pct=99.0, feature_range=(0.0, math.pi)
        )
    if name == "quantile_uniform_0_2pi":
        return QuantileUniformAngularScaler(upper=2.0 * math.pi, random_state=seed)
    if name == "quantile_uniform_0_pi":
        return QuantileUniformAngularScaler(upper=math.pi, random_state=seed)
    raise ValueError(f"Unsupported angular encoder: {name!r}. Valid: {ANGULAR_ENCODERS}")


# ---------------------------------------------------------------------------
# Dataset Resolution & SHA-256 Integrity Verification
# ---------------------------------------------------------------------------


def _locate_manifest_dir(root: Path) -> Path | None:
    if (root / "dataset_manifest.json").is_file():
        return root
    nested = root / "datasets"
    if (nested / "dataset_manifest.json").is_file():
        return nested
    return None


def resolve_and_verify_datasets(
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    *,
    fallback_cache_dir: str | Path = DEFAULT_FALLBACK_CACHE_DIR,
    wandb_artifact: str = DEFAULT_DATASET_ARTIFACT,
    api_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Resolve local or W&B-cached SUSY splits and fail fast on any SHA-256 mismatch."""
    local_candidate = _locate_manifest_dir(Path(dataset_dir))
    source_mode = "local"
    resolved_dir: Path | None = local_candidate

    if resolved_dir is None:
        source_mode = "wandb_fallback"
        cache_root = Path(fallback_cache_dir)
        cached = _locate_manifest_dir(cache_root)
        if cached is not None:
            resolved_dir = cached
        else:
            cache_root.mkdir(parents=True, exist_ok=True)
            if api_factory is None:
                import wandb

                api = wandb.Api()
            else:
                api = api_factory()
            art = api.artifact(wandb_artifact)
            downloaded_path = Path(art.download(root=str(cache_root)))
            resolved_dir = _locate_manifest_dir(downloaded_path) or _locate_manifest_dir(cache_root)
            if resolved_dir is None:
                raise FileNotFoundError(
                    f"Downloaded W&B artifact '{wandb_artifact}' into '{to_portable_path(cache_root)}', "
                    "but 'dataset_manifest.json' was not found."
                )

    manifest_path = resolved_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries_by_filename: dict[str, dict[str, Any]] = {
        str(item["filename"]): item for item in manifest.get("datasets", [])
    }

    verified_checksums: dict[str, str] = {}
    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    usecols = [SUSY_TARGET_COLUMN, *SUSY_LOW_LEVEL_FEATURES]

    for split_id, filename in REQUIRED_SPLIT_FILES.items():
        if filename not in entries_by_filename:
            raise ValueError(
                f"Required split '{filename}' is missing from dataset_manifest.json."
            )
        expected_sha = str(entries_by_filename[filename]["sha256"]).strip().lower()
        csv_path = resolved_dir / filename
        if not csv_path.is_file():
            raise FileNotFoundError(f"Required SUSY split file not found: {csv_path}")
        actual_sha = compute_file_sha256(csv_path).lower()
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 checksum mismatch for '{filename}': "
                f"expected {expected_sha}, computed {actual_sha}."
            )
        verified_checksums[filename] = actual_sha

        df = pd.read_csv(csv_path, usecols=usecols)
        X = df[list(SUSY_LOW_LEVEL_FEATURES)].to_numpy(dtype=np.float64, copy=True)
        y = df[SUSY_TARGET_COLUMN].to_numpy(dtype=np.int64, copy=True)
        splits[split_id] = (X, y)

    return {
        "dataset_dir": resolved_dir,
        "dataset_dir_portable": to_portable_path(resolved_dir),
        "source_mode": source_mode,
        "manifest": manifest,
        "verified_sha256": verified_checksums,
        "all_checksums_verified": True,
        "splits": splits,
    }


def sample_stratified(
    X: np.ndarray,
    y: np.ndarray,
    n_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically draw a stratified subsample preserving class proportions."""
    total = len(y)
    if n_samples >= total:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(total)
        return X[perm].copy(), y[perm].copy()
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n_samples, random_state=seed)
    train_idx, _ = next(splitter.split(X, y))
    return X[train_idx].copy(), y[train_idx].copy()


# ---------------------------------------------------------------------------
# Fixed-Ansatz Feature Map Builders & Exact O(N) Vectorized Statevector Engine
# ---------------------------------------------------------------------------


def build_feature_map_circuit(
    ansatz_name: str,
    reps: int,
    *,
    num_qubits: int = 8,
) -> QuantumCircuit:
    """Build one of the 6 fixed-ansatz Qiskit feature map circuits with ParameterVector('x', 8)."""
    if reps < 1:
        raise ValueError(f"reps must be >= 1, got {reps}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PendingDeprecationWarning)
        if ansatz_name == "z_feature_map":
            circuit = ZFeatureMap(feature_dimension=num_qubits, reps=reps)
        elif ansatz_name == "zz_linear":
            circuit = ZZFeatureMap(feature_dimension=num_qubits, reps=reps, entanglement="linear")
        elif ansatz_name == "zz_full":
            circuit = ZZFeatureMap(feature_dimension=num_qubits, reps=reps, entanglement="full")
        elif ansatz_name == "pauli_zy_zz_linear":
            circuit = PauliFeatureMap(
                feature_dimension=num_qubits,
                paulis=["Z", "Y", "ZZ"],
                reps=reps,
                entanglement="linear",
            )
        elif ansatz_name == "efficient_su2_linear":
            raw = EfficientSU2(num_qubits=num_qubits, reps=reps, entanglement="linear")
            x_vec = ParameterVector("x", num_qubits)
            circuit = raw.assign_parameters(
                {p: x_vec[i % num_qubits] for i, p in enumerate(raw.parameters)},
                inplace=False,
            )
        elif ansatz_name == "two_local_ryrz_cx":
            raw = TwoLocal(
                num_qubits=num_qubits,
                rotation_blocks=["ry", "rz"],
                entanglement_blocks="cx",
                entanglement="linear",
                reps=reps,
            )
            x_vec = ParameterVector("x", num_qubits)
            circuit = raw.assign_parameters(
                {p: x_vec[i % num_qubits] for i, p in enumerate(raw.parameters)},
                inplace=False,
            )
        else:
            raise ValueError(
                f"Unsupported ansatz family {ansatz_name!r}. Valid: {ANSATZ_FAMILIES}"
            )
    return circuit


def compute_circuit_complexity(circuit: QuantumCircuit) -> dict[str, int]:
    """Compute raw depth and transpiled hardware gate/depth metrics."""
    decomposed = circuit.decompose()
    raw_depth = int(decomposed.depth())
    t1 = transpile(
        circuit,
        basis_gates=["rx", "ry", "rz", "cx"],
        optimization_level=1,
    )
    ops = t1.count_ops()
    n_cx = int(ops.get("cx", 0))
    n_1q_gates = int(
        sum(int(count) for name, count in ops.items() if name in {"rx", "ry", "rz"})
    )
    n_gates_total = int(n_1q_gates + n_cx)
    return {
        "raw_depth": raw_depth,
        "transpiled_depth": int(t1.depth()),
        "n_gates_total": n_gates_total,
        "n_1q_gates": n_1q_gates,
        "n_cx": n_cx,
        "n_params": int(circuit.num_parameters),
    }


@dataclass(frozen=True)
class _CompiledGate:
    name: str
    slices: tuple[tuple[Any, ...], tuple[Any, ...]]
    angle_kind: str  # "none", "const", "col", "func"
    angle_payload: Any


def _parameter_index(param: Any) -> int:
    name = getattr(param, "name", str(param))
    if "[" in name and name.endswith("]"):
        return int(name.split("[", 1)[1][:-1])
    raise ValueError(f"Expected ParameterVectorElement named 'x[k]', got {name!r}")


def resolve_circuit_parameter_indices(
    circuit: QuantumCircuit,
    *,
    num_features: int | None = None,
) -> dict[Any, int]:
    """Deterministically map circuit parameters to feature column indices [0..num_features-1].

    Preserves explicit vector indices for single ParameterVector circuits (e.g. 'x[0]'..'x[7]')
    and falls back to Qiskit's canonical `list(circuit.parameters)` ordering for arbitrary
    GA-evolved parameter names (matching `FidelityQuantumKernel` and `squlearn.QiskitEncodingCircuit`).
    """
    n_feat = int(num_features if num_features is not None else circuit.num_qubits)
    params_list = list(circuit.parameters)
    if not params_list:
        return {}

    parsed: dict[Any, int] = {}
    vec_names: set[str] = set()
    all_vector_like = True
    for param in params_list:
        name = getattr(param, "name", str(param))
        if "[" in name and name.endswith("]"):
            prefix, rest = name.split("[", 1)
            try:
                idx = int(rest[:-1])
            except ValueError:
                all_vector_like = False
                break
            if 0 <= idx < n_feat:
                vec_names.add(prefix)
                parsed[param] = idx
            else:
                all_vector_like = False
                break
        else:
            all_vector_like = False
            break

    if (
        all_vector_like
        and len(vec_names) == 1
        and len(set(parsed.values())) == len(params_list)
    ):
        return parsed

    if len(params_list) > n_feat:
        raise ValueError(
            f"Circuit has {len(params_list)} parameters, exceeding num_features={n_feat}."
        )
    return {param: idx for idx, param in enumerate(params_list)}


_ELEMENTARY_VECTORIZED_GATES: frozenset[str] = frozenset(
    {"rx", "ry", "rz", "p", "h", "cx", "barrier"}
)


class VectorizedStatevectorEngine:
    """Exact O(N) vectorized NumPy statevector simulator for parameterized Qiskit circuits."""

    def __init__(
        self,
        circuit: QuantumCircuit,
        *,
        batch_size: int = 512,
    ) -> None:
        self.num_qubits = int(circuit.num_qubits)
        self.batch_size = max(1, int(batch_size))
        if all(inst.operation.name in _ELEMENTARY_VECTORIZED_GATES for inst in circuit.data):
            transpiled = circuit
        else:
            transpiled = transpile(
                circuit,
                basis_gates=["rx", "ry", "rz", "p", "h", "cx"],
                optimization_level=0,
            )
        self.global_phase = float(transpiled.global_phase)
        self._compiled_gates = self._compile_circuit(transpiled)
        # Precompute 1-RDM slices for fast Pauli expectations
        n = self.num_qubits
        self._qubit_slices: list[tuple[tuple[Any, ...], tuple[Any, ...]]] = []
        for q in range(n):
            ax = n - q
            s0 = tuple(0 if i == ax else slice(None) for i in range(n + 1))
            s1 = tuple(1 if i == ax else slice(None) for i in range(n + 1))
            self._qubit_slices.append((s0, s1))

    def _compile_circuit(self, transpiled: QuantumCircuit) -> list[_CompiledGate]:
        n = self.num_qubits
        syms = [sp.Symbol(f"x_{k}") for k in range(n)]
        param_to_idx: dict[Any, int] = resolve_circuit_parameter_indices(
            transpiled, num_features=n
        )
        compiled: list[_CompiledGate] = []

        for inst in transpiled.data:
            name = inst.operation.name
            if name == "barrier":
                continue
            qubit_indices = [transpiled.find_bit(q).index for q in inst.qubits]
            if name == "cx":
                ac = n - qubit_indices[0]
                at = n - qubit_indices[1]
                sc0 = tuple(
                    1 if i == ac else (0 if i == at else slice(None)) for i in range(n + 1)
                )
                sc1 = tuple(
                    1 if i == ac else (1 if i == at else slice(None)) for i in range(n + 1)
                )
                compiled.append(_CompiledGate("cx", (sc0, sc1), "none", None))
                continue

            if name not in {"h", "rx", "ry", "rz", "p"}:
                raise ValueError(f"Unsupported elementary gate in compiled circuit: {name!r}")

            ax = n - qubit_indices[0]
            s0 = tuple(0 if i == ax else slice(None) for i in range(n + 1))
            s1 = tuple(1 if i == ax else slice(None) for i in range(n + 1))

            if name == "h":
                compiled.append(_CompiledGate("h", (s0, s1), "none", None))
                continue

            expr = inst.operation.params[0]
            expr_params = getattr(expr, "parameters", None)
            if not expr_params:
                compiled.append(_CompiledGate(name, (s0, s1), "const", float(expr)))
            elif expr in param_to_idx:
                compiled.append(_CompiledGate(name, (s0, s1), "col", param_to_idx[expr]))
            else:
                subs_map = {
                    p._symbol_expr: syms[param_to_idx[p]] for p in expr_params
                }
                sym_expr = expr.sympify().subs(subs_map)
                used_indices = sorted({param_to_idx[p] for p in expr_params})
                used_syms = [syms[k] for k in used_indices]
                fn = sp.lambdify(used_syms, sym_expr, modules="numpy")
                compiled.append(_CompiledGate(name, (s0, s1), "func", (used_indices, fn)))

        return compiled

    def simulate_statevectors(self, X: np.ndarray) -> np.ndarray:
        """Compute exact complex128 statevectors of shape (N, 2**n) in bounded memory chunks."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.num_qubits:
            raise ValueError(
                f"Expected input X of shape (N, {self.num_qubits}), got {arr.shape}"
            )
        n_samples = arr.shape[0]
        n = self.num_qubits
        dim = 1 << n
        out = np.empty((n_samples, dim), dtype=np.complex128)
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        phase_factor = (
            np.exp(1j * self.global_phase) if abs(self.global_phase) > 1e-15 else None
        )

        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            xb = arr[start:end]
            m = end - start
            state = np.zeros((m, dim), dtype=np.complex128)
            state[:, 0] = 1.0
            state = state.reshape((m,) + (2,) * n)
            bshape = (m,) + (1,) * (n - 1)

            for gate in self._compiled_gates:
                s0, s1 = gate.slices
                gname = gate.name
                if gname == "h":
                    a0 = state[s0].copy()
                    a1 = state[s1]
                    state[s0] = (a0 + a1) * inv_sqrt2
                    state[s1] = (a0 - a1) * inv_sqrt2
                    continue
                if gname == "cx":
                    tmp = state[s0].copy()
                    state[s0] = state[s1]
                    state[s1] = tmp
                    continue

                if gate.angle_kind == "const":
                    theta = gate.angle_payload
                elif gate.angle_kind == "col":
                    theta = xb[:, gate.angle_payload].reshape(bshape)
                else:
                    used_idx, fn = gate.angle_payload
                    theta = np.asarray(
                        fn(*[xb[:, k] for k in used_idx]), dtype=np.float64
                    ).reshape(bshape)

                if gname == "p":
                    state[s1] *= np.exp(1j * theta)
                elif gname == "rz":
                    half = 0.5 * theta
                    ep = np.exp(1j * half)
                    state[s0] *= np.conj(ep)
                    state[s1] *= ep
                elif gname == "rx":
                    half = 0.5 * theta
                    c = np.cos(half)
                    s = -1j * np.sin(half)
                    a0 = state[s0].copy()
                    a1 = state[s1]
                    state[s0] = c * a0 + s * a1
                    state[s1] = s * a0 + c * a1
                elif gname == "ry":
                    half = 0.5 * theta
                    c = np.cos(half)
                    s = np.sin(half)
                    a0 = state[s0].copy()
                    a1 = state[s1]
                    state[s0] = c * a0 - s * a1
                    state[s1] = s * a0 + c * a1

            flat = state.reshape(m, dim)
            if phase_factor is not None:
                flat *= phase_factor
            out[start:end] = flat

        return out

    def statevectors_to_1rdm_pauli(self, psi: np.ndarray) -> np.ndarray:
        """Compute exact single-qubit (<X_k>, <Y_k>, <Z_k>) expectations of shape (N, 3*n)."""
        n = self.num_qubits
        m = psi.shape[0]
        state = psi.reshape((m,) + (2,) * n)
        sum_axes = tuple(range(1, n))
        bloch = np.empty((m, 3 * n), dtype=np.float64)
        for q, (s0, s1) in enumerate(self._qubit_slices):
            a0 = state[s0]
            a1 = state[s1]
            cross = np.sum(np.conj(a0) * a1, axis=sum_axes)
            p0 = np.sum(a0.real * a0.real + a0.imag * a0.imag, axis=sum_axes)
            p1 = np.sum(a1.real * a1.real + a1.imag * a1.imag, axis=sum_axes)
            bloch[:, 3 * q] = 2.0 * cross.real
            bloch[:, 3 * q + 1] = 2.0 * cross.imag
            bloch[:, 3 * q + 2] = p0 - p1
        return bloch


_ENGINE_CACHE: dict[tuple[str, int, int], VectorizedStatevectorEngine] = {}


def get_statevector_engine(
    ansatz_name: str,
    reps: int,
    *,
    num_qubits: int = 8,
    batch_size: int = 512,
) -> VectorizedStatevectorEngine:
    """Return a cached compiled vectorized statevector engine for (ansatz_name, reps)."""
    key = (ansatz_name, int(reps), int(num_qubits))
    engine = _ENGINE_CACHE.get(key)
    if engine is None:
        circuit = build_feature_map_circuit(ansatz_name, reps=reps, num_qubits=num_qubits)
        engine = VectorizedStatevectorEngine(circuit, batch_size=batch_size)
        _ENGINE_CACHE[key] = engine
    return engine


def compute_fqk_kernel(psi_a: np.ndarray, psi_b: np.ndarray) -> np.ndarray:
    """Exact Fidelity Quantum Kernel K_fqk(A, B) = |<psi_A | psi_B>|^2 clamped to [0, 1]."""
    gram = np.abs(psi_a @ psi_b.conj().T) ** 2
    return np.clip(gram.astype(np.float64, copy=False), 0.0, 1.0)


def resolve_pqk_gamma(gamma: str | float, R_train: np.ndarray) -> float:
    """Resolve 'scale' or numeric gamma matching scikit-learn / squlearn Gaussian PQK."""
    if isinstance(gamma, str):
        if gamma.strip().lower() == "scale":
            var = float(np.var(R_train))
            n_feat = int(R_train.shape[1])
            return 1.0 / (n_feat * var) if var > 1e-15 else 1.0 / max(1, n_feat)
        raise ValueError(f"Unsupported gamma string: {gamma!r}")
    return float(gamma)


def compute_pqk_kernel(
    R_a: np.ndarray,
    R_b: np.ndarray,
    *,
    gamma: float,
) -> np.ndarray:
    """Exact Gaussian Projected Quantum Kernel K_pqk(A, B) = exp(-gamma * ||R_A - R_B||_2^2)."""
    sq_dists = cdist(R_a, R_b, metric="sqeuclidean")
    return np.exp(-float(gamma) * sq_dists)


# ---------------------------------------------------------------------------
# Leak-Free Quantum Calibration Classifier & Evaluation Helpers
# ---------------------------------------------------------------------------


class _StatevectorFQKClassifier(ClassifierMixin, BaseEstimator):
    """Lightweight scikit-learn estimator over real+imag statevectors for CalibratedClassifierCV."""

    def __init__(self, C: float = 1.0) -> None:
        self.C = C

    @staticmethod
    def _to_complex(X: np.ndarray) -> np.ndarray:
        half = X.shape[1] // 2
        return X[:, :half] + 1j * X[:, half:]

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_StatevectorFQKClassifier":
        psi = self._to_complex(np.asarray(X, dtype=np.float64))
        self.psi_train_ = psi
        K = compute_fqk_kernel(psi, psi)
        self.svc_ = SVC(kernel="precomputed", C=float(self.C))
        self.svc_.fit(K, y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        psi = self._to_complex(np.asarray(X, dtype=np.float64))
        K = compute_fqk_kernel(psi, self.psi_train_)
        return self.svc_.decision_function(K)

    def predict(self, X: np.ndarray) -> np.ndarray:
        psi = self._to_complex(np.asarray(X, dtype=np.float64))
        K = compute_fqk_kernel(psi, self.psi_train_)
        return self.svc_.predict(K)


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    decision_scores: np.ndarray,
    probs_calibrated: np.ndarray,
    *,
    n_support_vectors: int,
    n_train: int,
    statevector_time_s: float,
    kernel_time_s: float,
    fit_time_s: float,
    predict_time_s: float,
) -> dict[str, float | int]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, decision_scores)),
        "pr_auc": float(average_precision_score(y_true, decision_scores)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, probs_calibrated)),
        "n_support_vectors": int(n_support_vectors),
        "support_vector_ratio": float(n_support_vectors / max(1, n_train)),
        "statevector_time_s": float(statevector_time_s),
        "kernel_time_s": float(kernel_time_s),
        "fit_time_s": float(fit_time_s),
        "predict_time_s": float(predict_time_s),
    }


def evaluate_quantum_pair_on_split(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    *,
    ansatz_name: str,
    reps: int,
    encoder_name: str,
    seed: int,
    c_grid: Sequence[float],
    pqk_gamma_grid: Sequence[str | float],
    cv_folds: int = 5,
    kernels: Sequence[str] = ("fqk", "pqk"),
    return_predictions: bool = False,
) -> dict[str, dict[str, Any]]:
    """Leak-free CV tuning, refit, calibration, and holdout evaluation for FQK and/or PQK.

    Sharing the statevector simulation per CV fold and final train/test pass makes evaluating
    both FQK and PQK together nearly twice as fast with zero data leakage.
    """
    engine = get_statevector_engine(ansatz_name, reps=reps, num_qubits=X_train_raw.shape[1])
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    run_fqk = "fqk" in kernels
    run_pqk = "pqk" in kernels

    fqk_cv_scores: dict[float, list[float]] = {float(c): [] for c in c_grid}
    pqk_cv_scores: dict[tuple[float, str | float], list[float]] = {
        (float(c), g): [] for c in c_grid for g in pqk_gamma_grid
    }

    for tr_idx, va_idx in skf.split(X_train_raw, y_train):
        scaler_fold = make_angular_scaler(encoder_name, seed=seed)
        X_tr_ang = scaler_fold.fit_transform(X_train_raw[tr_idx])
        X_va_ang = scaler_fold.transform(X_train_raw[va_idx])
        y_tr_fold = y_train[tr_idx]
        y_va_fold = y_train[va_idx]

        psi_tr_fold = engine.simulate_statevectors(X_tr_ang)
        psi_va_fold = engine.simulate_statevectors(X_va_ang)

        if run_fqk:
            K_tr_f = compute_fqk_kernel(psi_tr_fold, psi_tr_fold)
            K_va_f = compute_fqk_kernel(psi_va_fold, psi_tr_fold)
            for c_val in c_grid:
                svc = SVC(kernel="precomputed", C=float(c_val))
                svc.fit(K_tr_f, y_tr_fold)
                scores = svc.decision_function(K_va_f)
                fqk_cv_scores[float(c_val)].append(float(roc_auc_score(y_va_fold, scores)))

        if run_pqk:
            R_tr_f = engine.statevectors_to_1rdm_pauli(psi_tr_fold)
            R_va_f = engine.statevectors_to_1rdm_pauli(psi_va_fold)
            D2_tr_f = cdist(R_tr_f, R_tr_f, metric="sqeuclidean")
            D2_va_f = cdist(R_va_f, R_tr_f, metric="sqeuclidean")
            for g_spec in pqk_gamma_grid:
                g_num = resolve_pqk_gamma(g_spec, R_tr_f)
                K_tr_p = np.exp(-g_num * D2_tr_f)
                K_va_p = np.exp(-g_num * D2_va_f)
                for c_val in c_grid:
                    svc = SVC(kernel="precomputed", C=float(c_val))
                    svc.fit(K_tr_p, y_tr_fold)
                    scores = svc.decision_function(K_va_p)
                    pqk_cv_scores[(float(c_val), g_spec)].append(
                        float(roc_auc_score(y_va_fold, scores))
                    )

    # Fit angular scaler strictly on full training split and simulate train/test statevectors
    scaler_full = make_angular_scaler(encoder_name, seed=seed)
    X_train_ang = scaler_full.fit_transform(X_train_raw)
    X_test_ang = scaler_full.transform(X_test_raw)

    t0_sv = time.perf_counter()
    psi_train = engine.simulate_statevectors(X_train_ang)
    psi_test = engine.simulate_statevectors(X_test_ang)
    sv_time = time.perf_counter() - t0_sv

    cal_cv = min(5, max(2, int(np.min(np.bincount(y_train)))))
    results: dict[str, dict[str, Any]] = {}

    if run_fqk:
        best_c_fqk = max(
            fqk_cv_scores.keys(),
            key=lambda c_val: float(np.mean(fqk_cv_scores[c_val])),
        )
        best_cv_fqk = float(np.mean(fqk_cv_scores[best_c_fqk]))

        t0_k = time.perf_counter()
        K_train_fqk = compute_fqk_kernel(psi_train, psi_train)
        K_test_fqk = compute_fqk_kernel(psi_test, psi_train)
        k_time_fqk = time.perf_counter() - t0_k

        t0_fit = time.perf_counter()
        svc_fqk = SVC(kernel="precomputed", C=best_c_fqk)
        svc_fqk.fit(K_train_fqk, y_train)
        fit_time_fqk = time.perf_counter() - t0_fit

        t0_pred = time.perf_counter()
        dec_fqk = svc_fqk.decision_function(K_test_fqk)
        pred_fqk = svc_fqk.predict(K_test_fqk)
        pred_time_fqk = time.perf_counter() - t0_pred

        # Leak-free 5-fold sigmoid calibration strictly on training split
        psi_tr_ri = np.hstack([psi_train.real, psi_train.imag])
        psi_te_ri = np.hstack([psi_test.real, psi_test.imag])
        cal_fqk = CalibratedClassifierCV(
            _StatevectorFQKClassifier(C=best_c_fqk),
            method="sigmoid",
            cv=cal_cv,
        )
        cal_fqk.fit(psi_tr_ri, y_train)
        probs_fqk = cal_fqk.predict_proba(psi_te_ri)[:, 1]

        metrics_fqk = _compute_classification_metrics(
            y_test,
            pred_fqk,
            dec_fqk,
            probs_fqk,
            n_support_vectors=int(np.sum(svc_fqk.n_support_)),
            n_train=len(y_train),
            statevector_time_s=sv_time,
            kernel_time_s=k_time_fqk,
            fit_time_s=fit_time_fqk,
            predict_time_s=pred_time_fqk,
        )
        metrics_fqk.update(
            {
                "cv_roc_auc": best_cv_fqk,
                "best_C": float(best_c_fqk),
                "best_gamma": "none",
                "best_gamma_numeric": math.nan,
            }
        )
        if return_predictions:
            metrics_fqk["y_pred"] = pred_fqk
            metrics_fqk["decision_scores"] = dec_fqk
        results["fqk"] = metrics_fqk

    if run_pqk:
        best_c_pqk, best_g_spec = max(
            pqk_cv_scores.keys(),
            key=lambda key: float(np.mean(pqk_cv_scores[key])),
        )
        best_cv_pqk = float(np.mean(pqk_cv_scores[(best_c_pqk, best_g_spec)]))

        t0_k = time.perf_counter()
        R_train = engine.statevectors_to_1rdm_pauli(psi_train)
        R_test = engine.statevectors_to_1rdm_pauli(psi_test)
        best_g_num = resolve_pqk_gamma(best_g_spec, R_train)
        K_train_pqk = compute_pqk_kernel(R_train, R_train, gamma=best_g_num)
        K_test_pqk = compute_pqk_kernel(R_test, R_train, gamma=best_g_num)
        k_time_pqk = time.perf_counter() - t0_k

        t0_fit = time.perf_counter()
        svc_pqk = SVC(kernel="precomputed", C=best_c_pqk)
        svc_pqk.fit(K_train_pqk, y_train)
        fit_time_pqk = time.perf_counter() - t0_fit

        t0_pred = time.perf_counter()
        dec_pqk = svc_pqk.decision_function(K_test_pqk)
        pred_pqk = svc_pqk.predict(K_test_pqk)
        pred_time_pqk = time.perf_counter() - t0_pred

        # Leak-free 5-fold sigmoid calibration directly on PQK Bloch vectors
        cal_pqk = CalibratedClassifierCV(
            SVC(kernel="rbf", C=best_c_pqk, gamma=best_g_num),
            method="sigmoid",
            cv=cal_cv,
        )
        cal_pqk.fit(R_train, y_train)
        probs_pqk = cal_pqk.predict_proba(R_test)[:, 1]

        metrics_pqk = _compute_classification_metrics(
            y_test,
            pred_pqk,
            dec_pqk,
            probs_pqk,
            n_support_vectors=int(np.sum(svc_pqk.n_support_)),
            n_train=len(y_train),
            statevector_time_s=sv_time,
            kernel_time_s=k_time_pqk,
            fit_time_s=fit_time_pqk,
            predict_time_s=pred_time_pqk,
        )
        metrics_pqk.update(
            {
                "cv_roc_auc": best_cv_pqk,
                "best_C": float(best_c_pqk),
                "best_gamma": str(best_g_spec),
                "best_gamma_numeric": float(best_g_num),
            }
        )
        if return_predictions:
            metrics_pqk["y_pred"] = pred_pqk
            metrics_pqk["decision_scores"] = dec_pqk
        results["pqk"] = metrics_pqk

    return results


def evaluate_classical_rbf_on_split(
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    *,
    seed: int,
    c_grid: Sequence[float],
    gamma_grid: Sequence[str | float],
    cv_folds: int = 5,
    return_predictions: bool = False,
) -> dict[str, Any]:
    """Leak-free RobustScaler + RBF SVC control evaluated on the exact same train/test splits."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    cv_scores: dict[tuple[float, str | float], list[float]] = {
        (float(c), g): [] for c in c_grid for g in gamma_grid
    }
    for tr_idx, va_idx in skf.split(X_train_raw, y_train):
        scaler = RobustScaler()
        X_tr_s = scaler.fit_transform(X_train_raw[tr_idx])
        X_va_s = scaler.transform(X_train_raw[va_idx])
        y_tr_f, y_va_f = y_train[tr_idx], y_train[va_idx]
        for g_spec in gamma_grid:
            for c_val in c_grid:
                svc = SVC(kernel="rbf", C=float(c_val), gamma=g_spec)
                svc.fit(X_tr_s, y_tr_f)
                scores = svc.decision_function(X_va_s)
                cv_scores[(float(c_val), g_spec)].append(
                    float(roc_auc_score(y_va_f, scores))
                )

    best_c, best_g = max(cv_scores.keys(), key=lambda key: float(np.mean(cv_scores[key])))
    best_cv_auc = float(np.mean(cv_scores[(best_c, best_g)]))

    pipe = Pipeline(
        [
            ("scaler", RobustScaler()),
            ("svc", SVC(kernel="rbf", C=best_c, gamma=best_g)),
        ]
    )
    t0_fit = time.perf_counter()
    pipe.fit(X_train_raw, y_train)
    fit_time = time.perf_counter() - t0_fit

    t0_pred = time.perf_counter()
    dec = pipe.decision_function(X_test_raw)
    pred = pipe.predict(X_test_raw)
    pred_time = time.perf_counter() - t0_pred

    cal_cv = min(5, max(2, int(np.min(np.bincount(y_train)))))
    cal_pipe = CalibratedClassifierCV(
        Pipeline(
            [
                ("scaler", RobustScaler()),
                ("svc", SVC(kernel="rbf", C=best_c, gamma=best_g)),
            ]
        ),
        method="sigmoid",
        cv=cal_cv,
    )
    cal_pipe.fit(X_train_raw, y_train)
    probs = cal_pipe.predict_proba(X_test_raw)[:, 1]

    svc_step: SVC = pipe.named_steps["svc"]
    gamma_num = float(svc_step._gamma)
    metrics = _compute_classification_metrics(
        y_test,
        pred,
        dec,
        probs,
        n_support_vectors=int(np.sum(svc_step.n_support_)),
        n_train=len(y_train),
        statevector_time_s=0.0,
        kernel_time_s=0.0,
        fit_time_s=fit_time,
        predict_time_s=pred_time,
    )
    metrics.update(
        {
            "cv_roc_auc": best_cv_auc,
            "best_C": float(best_c),
            "best_gamma": str(best_g),
            "best_gamma_numeric": gamma_num,
        }
    )
    if return_predictions:
        metrics["y_pred"] = pred
        metrics["decision_scores"] = dec
    return metrics


# ---------------------------------------------------------------------------
# Parallel Worker Functions (Top-Level Picklable)
# ---------------------------------------------------------------------------


def _ablation_worker(task: dict[str, Any]) -> list[dict[str, Any]]:
    _configure_worker_blas_threads()
    res = evaluate_quantum_pair_on_split(
        task["X_train"],
        task["y_train"],
        task["X_test"],
        task["y_test"],
        ansatz_name=task["ansatz"],
        reps=task["reps"],
        encoder_name=task["encoder"],
        seed=task["seed"],
        c_grid=task["c_grid"],
        pqk_gamma_grid=task["pqk_gamma_grid"],
        cv_folds=task["cv_folds"],
    )
    rows: list[dict[str, Any]] = []
    meta = ANGULAR_ENCODER_META[task["encoder"]]
    for kernel_name, metrics in res.items():
        rows.append(
            {
                "encoder": task["encoder"],
                "scaler_family": meta["family"],
                "angular_range": meta["range_label"],
                "ansatz": task["ansatz"],
                "reps": task["reps"],
                "kernel": kernel_name,
                "seed": task["seed"],
                **metrics,
            }
        )
    return rows


def _benchmark_worker(task: dict[str, Any]) -> list[dict[str, Any]]:
    _configure_worker_blas_threads()
    res = evaluate_quantum_pair_on_split(
        task["X_train"],
        task["y_train"],
        task["X_test"],
        task["y_test"],
        ansatz_name=task["ansatz"],
        reps=task["reps"],
        encoder_name=task["encoder"],
        seed=task["seed"],
        c_grid=task["c_grid"],
        pqk_gamma_grid=task["pqk_gamma_grid"],
        cv_folds=task["cv_folds"],
    )
    rows: list[dict[str, Any]] = []
    for kernel_name, metrics in res.items():
        rows.append(
            {
                "model_type": "quantum",
                "ansatz": task["ansatz"],
                "reps": task["reps"],
                "kernel": kernel_name,
                "encoder": task["encoder"],
                "seed": task["seed"],
                **task["complexity"],
                **metrics,
            }
        )
    return rows


def _lc_worker(task: dict[str, Any]) -> dict[str, Any]:
    _configure_worker_blas_threads()
    if task["model_id"] == "classical_rbf":
        metrics = evaluate_classical_rbf_on_split(
            task["X_train"],
            task["y_train"],
            task["X_test"],
            task["y_test"],
            seed=task["seed"],
            c_grid=task["c_grid"],
            gamma_grid=task["rbf_gamma_grid"],
            cv_folds=task["cv_folds"],
            return_predictions=task["return_predictions"],
        )
    else:
        pair = evaluate_quantum_pair_on_split(
            task["X_train"],
            task["y_train"],
            task["X_test"],
            task["y_test"],
            ansatz_name=task["ansatz"],
            reps=task["reps"],
            encoder_name=task["encoder"],
            seed=task["seed"],
            c_grid=task["c_grid"],
            pqk_gamma_grid=task["pqk_gamma_grid"],
            cv_folds=task["cv_folds"],
            kernels=(task["kernel"],),
            return_predictions=task["return_predictions"],
        )
        metrics = pair[task["kernel"]]

    row = {
        "model_id": task["model_id"],
        "model_label": task["model_label"],
        "ansatz": task["ansatz"],
        "reps": task["reps"],
        "kernel": task["kernel"],
        "n_train": task["n_train"],
        "seed": task["seed"],
        **metrics,
    }
    return row


def _run_tasks(
    worker_fn: Callable[[dict[str, Any]], Any],
    tasks: list[dict[str, Any]],
    n_jobs: int,
) -> list[Any]:
    if n_jobs <= 1 or len(tasks) <= 1:
        return [worker_fn(task) for task in tasks]
    results: list[Any] = [None] * len(tasks)
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        future_to_idx = {pool.submit(worker_fn, task): idx for idx, task in enumerate(tasks)}
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            results[idx] = future.result()
    return results


# ---------------------------------------------------------------------------
# Kernel Geometry & Spectral Diagnostics + Statistical Tests
# ---------------------------------------------------------------------------


def compute_kernel_geometry_metrics(K: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Compute concentration, class-separation, spectral rank, and centered KTA metrics."""
    K_sym = 0.5 * (K + K.T)
    n = K_sym.shape[0]
    eye = np.eye(n, dtype=bool)
    off = K_sym[~eye]

    same_mask = (y[:, None] == y[None, :]) & (~eye)
    diff_mask = y[:, None] != y[None, :]
    within_mean = float(np.mean(K_sym[same_mask]))
    between_mean = float(np.mean(K_sym[diff_mask]))

    eigvals = np.linalg.eigvalsh(K_sym)
    pos = np.sort(eigvals[eigvals > 1e-12])[::-1]
    if pos.size > 0 and float(np.sum(pos)) > 0.0:
        probs = pos / float(np.sum(pos))
        entropy = float(-np.sum(probs * np.log(probs)))
        eff_rank = float(math.exp(entropy))
        top5_energy = float(np.sum(pos[:5]) / np.sum(pos))
    else:
        eff_rank = 0.0
        top5_energy = 0.0

    y_pm = np.where(y == 1, 1.0, -1.0)
    Y_K = np.outer(y_pm, y_pm)
    K_c = K_sym - K_sym.mean(axis=0, keepdims=True) - K_sym.mean(axis=1, keepdims=True) + K_sym.mean()
    Y_c = Y_K - Y_K.mean(axis=0, keepdims=True) - Y_K.mean(axis=1, keepdims=True) + Y_K.mean()
    denom = float(np.linalg.norm(K_c, "fro") * np.linalg.norm(Y_c, "fro"))
    ckta = float(np.sum(K_c * Y_c) / denom) if denom > 1e-15 else 0.0

    return {
        "off_diag_mean": float(np.mean(off)),
        "off_diag_std": float(np.std(off)),
        "off_diag_var": float(np.var(off)),
        "within_class_mean": within_mean,
        "between_class_mean": between_mean,
        "class_separation_gap": float(within_mean - between_mean),
        "effective_rank": eff_rank,
        "top5_eigenvalue_energy": top5_energy,
        "centered_kta": ckta,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute 95% nonparametric bootstrap confidence intervals for accuracy and ROC-AUC."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs = np.empty(n_bootstrap, dtype=np.float64)
    aucs = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        accs[b] = accuracy_score(yt, y_pred[idx])
        if np.unique(yt).size < 2:
            aucs[b] = math.nan
        else:
            aucs[b] = roc_auc_score(yt, scores[idx])
    valid_aucs = aucs[np.isfinite(aucs)]
    return {
        "accuracy_point": float(accuracy_score(y_true, y_pred)),
        "accuracy_ci_low": float(np.percentile(accs, 2.5)),
        "accuracy_ci_high": float(np.percentile(accs, 97.5)),
        "roc_auc_point": float(roc_auc_score(y_true, scores)),
        "roc_auc_ci_low": float(np.percentile(valid_aucs, 2.5)),
        "roc_auc_ci_high": float(np.percentile(valid_aucs, 97.5)),
    }


def exact_mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> dict[str, float | int]:
    """Exact two-sided paired McNemar binomial test comparing classifier A vs B."""
    correct_a = y_pred_a == y_true
    correct_b = y_pred_b == y_true
    n10 = int(np.sum(correct_a & (~correct_b)))
    n01 = int(np.sum((~correct_a) & correct_b))
    discordant = n10 + n01
    if discordant == 0:
        pvalue = 1.0
    else:
        pvalue = float(
            binomtest(min(n10, n01), n=discordant, p=0.5, alternative="two-sided").pvalue
        )
    acc_a = float(np.mean(correct_a))
    acc_b = float(np.mean(correct_b))
    return {
        "n10_a_correct_b_wrong": n10,
        "n01_a_wrong_b_correct": n01,
        "discordant_pairs": discordant,
        "accuracy_a": acc_a,
        "accuracy_b": acc_b,
        "accuracy_diff_a_minus_b": float(acc_a - acc_b),
        "p_value": pvalue,
    }


def compute_pareto_frontier_mask(
    complexity: np.ndarray,
    performance: np.ndarray,
) -> np.ndarray:
    """Boolean mask of non-dominated points (minimize complexity, maximize performance)."""
    n = len(complexity)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if (
                complexity[j] <= complexity[i]
                and performance[j] >= performance[i]
                and (complexity[j] < complexity[i] or performance[j] > performance[i])
            ):
                is_pareto[i] = False
                break
    return is_pareto


# ---------------------------------------------------------------------------
# Subgroup Implementations
# ---------------------------------------------------------------------------


def _run_subgroup1_angular_ablation(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    n_train: int,
    seeds: Sequence[int],
    c_grid: Sequence[float],
    pqk_gamma_grid: Sequence[str | float],
    cv_folds: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    rep_ansatze = ("z_feature_map", "zz_linear")
    tasks: list[dict[str, Any]] = []
    for seed in seeds:
        X_tr, y_tr = sample_stratified(X_pool, y_pool, n_train, seed=seed)
        for encoder in ANGULAR_ENCODERS:
            for ansatz in rep_ansatze:
                tasks.append(
                    {
                        "X_train": X_tr,
                        "y_train": y_tr,
                        "X_test": X_test,
                        "y_test": y_test,
                        "encoder": encoder,
                        "ansatz": ansatz,
                        "reps": 1,
                        "seed": int(seed),
                        "c_grid": list(c_grid),
                        "pqk_gamma_grid": list(pqk_gamma_grid),
                        "cv_folds": cv_folds,
                    }
                )

    nested_rows = _run_tasks(_ablation_worker, tasks, n_jobs=n_jobs)
    per_seed_rows = [row for batch in nested_rows for row in batch]
    per_seed_df = pd.DataFrame(per_seed_rows)

    summary_df = (
        per_seed_df.groupby(
            ["encoder", "scaler_family", "angular_range", "ansatz", "reps", "kernel"],
            as_index=False,
        )
        .agg(
            cv_roc_auc_mean=("cv_roc_auc", "mean"),
            cv_roc_auc_std=("cv_roc_auc", "std"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            pr_auc_mean=("pr_auc", "mean"),
            f1_mean=("f1", "mean"),
            brier_score_mean=("brier_score", "mean"),
            support_vector_ratio_mean=("support_vector_ratio", "mean"),
        )
        .fillna(0.0)
    )

    # Select winning angular encoder strictly by highest mean 5-fold CV ROC-AUC (zero test leakage)
    encoder_cv_means = (
        per_seed_df.groupby("encoder", as_index=False)["cv_roc_auc"]
        .mean()
        .sort_values("cv_roc_auc", ascending=False)
    )
    winning_encoder = str(encoder_cv_means.iloc[0]["encoder"])
    summary_df["is_winning_encoder"] = summary_df["encoder"] == winning_encoder
    summary_df = summary_df.sort_values(
        ["cv_roc_auc_mean", "roc_auc_mean"], ascending=[False, False]
    ).reset_index(drop=True)

    return summary_df, per_seed_df, winning_encoder


def _run_subgroup2_ansatz_benchmark(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    winning_encoder: str,
    reps_list: Sequence[int],
    n_train: int,
    seeds: Sequence[int],
    c_grid: Sequence[float],
    pqk_gamma_grid: Sequence[str | float],
    rbf_gamma_grid: Sequence[str | float],
    cv_folds: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, int], dict[str, int]]]:
    complexity_map: dict[tuple[str, int], dict[str, int]] = {}
    for ansatz in ANSATZ_FAMILIES:
        for reps in reps_list:
            circ = build_feature_map_circuit(ansatz, reps=int(reps), num_qubits=X_pool.shape[1])
            complexity_map[(ansatz, int(reps))] = compute_circuit_complexity(circ)

    split_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {
        int(seed): sample_stratified(X_pool, y_pool, n_train, seed=int(seed)) for seed in seeds
    }

    tasks: list[dict[str, Any]] = []
    for ansatz in ANSATZ_FAMILIES:
        for reps in reps_list:
            comp = complexity_map[(ansatz, int(reps))]
            for seed in seeds:
                X_tr, y_tr = split_cache[int(seed)]
                tasks.append(
                    {
                        "X_train": X_tr,
                        "y_train": y_tr,
                        "X_test": X_test,
                        "y_test": y_test,
                        "ansatz": ansatz,
                        "reps": int(reps),
                        "encoder": winning_encoder,
                        "seed": int(seed),
                        "c_grid": list(c_grid),
                        "pqk_gamma_grid": list(pqk_gamma_grid),
                        "cv_folds": cv_folds,
                        "complexity": comp,
                    }
                )

    nested_rows = _run_tasks(_benchmark_worker, tasks, n_jobs=n_jobs)
    per_seed_rows = [row for batch in nested_rows for row in batch]

    # Classical RBF SVM control on the exact same 5 splits
    for seed in seeds:
        X_tr, y_tr = split_cache[int(seed)]
        rbf_metrics = evaluate_classical_rbf_on_split(
            X_tr,
            y_tr,
            X_test,
            y_test,
            seed=int(seed),
            c_grid=c_grid,
            gamma_grid=rbf_gamma_grid,
            cv_folds=cv_folds,
        )
        per_seed_rows.append(
            {
                "model_type": "classical",
                "ansatz": "classical_rbf",
                "reps": 0,
                "kernel": "rbf",
                "encoder": "robust_scaler",
                "seed": int(seed),
                "raw_depth": 0,
                "transpiled_depth": 0,
                "n_gates_total": 0,
                "n_1q_gates": 0,
                "n_cx": 0,
                "n_params": 0,
                **rbf_metrics,
            }
        )

    per_seed_df = pd.DataFrame(per_seed_rows)

    summary_df = (
        per_seed_df.groupby(
            [
                "model_type",
                "ansatz",
                "reps",
                "kernel",
                "encoder",
                "raw_depth",
                "transpiled_depth",
                "n_gates_total",
                "n_1q_gates",
                "n_cx",
                "n_params",
            ],
            as_index=False,
        )
        .agg(
            cv_roc_auc_mean=("cv_roc_auc", "mean"),
            cv_roc_auc_std=("cv_roc_auc", "std"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            f1_mean=("f1", "mean"),
            precision_mean=("precision", "mean"),
            recall_mean=("recall", "mean"),
            brier_score_mean=("brier_score", "mean"),
            n_support_vectors_mean=("n_support_vectors", "mean"),
            support_vector_ratio_mean=("support_vector_ratio", "mean"),
            statevector_time_s_mean=("statevector_time_s", "mean"),
            kernel_time_s_mean=("kernel_time_s", "mean"),
            fit_time_s_mean=("fit_time_s", "mean"),
            predict_time_s_mean=("predict_time_s", "mean"),
            median_best_gamma=("best_gamma_numeric", "median"),
        )
        .fillna({"cv_roc_auc_std": 0.0, "accuracy_std": 0.0, "roc_auc_std": 0.0})
        .sort_values(["roc_auc_mean", "cv_roc_auc_mean"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return summary_df, per_seed_df, complexity_map


def _run_subgroup3_kernel_diagnostics(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    *,
    winning_encoder: str,
    reps_list: Sequence[int],
    n_diag: int,
    seed: int,
    benchmark_summary_df: pd.DataFrame,
    complexity_map: dict[tuple[str, int], dict[str, int]],
    gram_dir: Path,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[str]]:
    rng = np.random.default_rng(seed)
    n_per_class = n_diag // 2
    bg_idx = np.where(y_pool == 0)[0]
    sig_idx = np.where(y_pool == 1)[0]
    chosen_bg = rng.choice(bg_idx, size=min(n_per_class, bg_idx.size), replace=False)
    chosen_sig = rng.choice(sig_idx, size=min(n_per_class, sig_idx.size), replace=False)
    ordered_idx = np.concatenate([chosen_bg, chosen_sig])
    X_diag_raw = X_pool[ordered_idx]
    y_diag = y_pool[ordered_idx]

    scaler = make_angular_scaler(winning_encoder, seed=seed)
    X_diag_ang = scaler.fit_transform(X_diag_raw)

    # Lookup median best gamma from Subgroup 2 for each PQK configuration
    pqk_gamma_lookup: dict[tuple[str, int], float] = {}
    pqk_rows = benchmark_summary_df[benchmark_summary_df["kernel"] == "pqk"]
    for _, row in pqk_rows.iterrows():
        gval = row["median_best_gamma"]
        if pd.notna(gval) and math.isfinite(float(gval)):
            pqk_gamma_lookup[(str(row["ansatz"]), int(row["reps"]))] = float(gval)

    max_rep = max(int(r) for r in reps_list)
    rep_configs = {
        ("z_feature_map", 1),
        ("zz_linear", 1),
        ("zz_linear", max_rep),
        ("zz_full", max_rep),
        ("efficient_su2_linear", max_rep),
    }

    gram_dir.mkdir(parents=True, exist_ok=True)
    saved_grams: dict[str, np.ndarray] = {}
    saved_gram_files: list[str] = []
    diag_rows: list[dict[str, Any]] = []

    for ansatz in ANSATZ_FAMILIES:
        for reps in reps_list:
            rep_int = int(reps)
            engine = get_statevector_engine(ansatz, reps=rep_int, num_qubits=X_pool.shape[1])
            psi = engine.simulate_statevectors(X_diag_ang)
            R = engine.statevectors_to_1rdm_pauli(psi)
            comp = complexity_map[(ansatz, rep_int)]

            # FQK
            K_fqk = compute_fqk_kernel(psi, psi)
            m_fqk = compute_kernel_geometry_metrics(K_fqk, y_diag)
            diag_rows.append(
                {
                    "ansatz": ansatz,
                    "reps": rep_int,
                    "kernel": "fqk",
                    "pqk_gamma": math.nan,
                    **comp,
                    **m_fqk,
                }
            )

            # PQK
            gamma_val = pqk_gamma_lookup.get(
                (ansatz, rep_int), resolve_pqk_gamma("scale", R)
            )
            K_pqk = compute_pqk_kernel(R, R, gamma=gamma_val)
            m_pqk = compute_kernel_geometry_metrics(K_pqk, y_diag)
            diag_rows.append(
                {
                    "ansatz": ansatz,
                    "reps": rep_int,
                    "kernel": "pqk",
                    "pqk_gamma": float(gamma_val),
                    **comp,
                    **m_pqk,
                }
            )

            if (ansatz, rep_int) in rep_configs:
                for kname, K_mat in (("fqk", K_fqk), ("pqk", K_pqk)):
                    key = f"{ansatz}_reps{rep_int}_{kname}"
                    saved_grams[key] = K_mat
                    npz_path = gram_dir / f"gram_{key}.npz"
                    np.savez_compressed(npz_path, K=K_mat, y=y_diag)
                    saved_gram_files.append(f"gram_matrices/{npz_path.name}")

    diag_df = pd.DataFrame(diag_rows).sort_values(
        ["kernel", "ansatz", "reps"]
    ).reset_index(drop=True)
    return diag_df, saved_grams, saved_gram_files


def _run_subgroup4_learning_curve_and_stats(
    X_pool_bal: np.ndarray,
    y_pool_bal: np.ndarray,
    X_dev_strat: np.ndarray,
    y_dev_strat: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    winning_encoder: str,
    best_fqk_cfg: tuple[str, int],
    best_pqk_cfg: tuple[str, int],
    lc_sizes: Sequence[int],
    n_train_balance: int,
    seeds: Sequence[int],
    c_grid: Sequence[float],
    pqk_gamma_grid: Sequence[str | float],
    rbf_gamma_grid: Sequence[str | float],
    cv_folds: int,
    bootstrap_B: int,
    n_jobs: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    models = [
        {
            "model_id": "best_fqk",
            "model_label": f"Best FQK ({ANSATZ_DISPLAY_NAMES[best_fqk_cfg[0]]}, reps={best_fqk_cfg[1]})",
            "ansatz": best_fqk_cfg[0],
            "reps": best_fqk_cfg[1],
            "kernel": "fqk",
        },
        {
            "model_id": "best_pqk",
            "model_label": f"Best PQK ({ANSATZ_DISPLAY_NAMES[best_pqk_cfg[0]]}, reps={best_pqk_cfg[1]})",
            "ansatz": best_pqk_cfg[0],
            "reps": best_pqk_cfg[1],
            "kernel": "pqk",
        },
        {
            "model_id": "canonical_zz_fqk",
            "model_label": "Canonical ZZ-Linear FQK (reps=1)",
            "ansatz": "zz_linear",
            "reps": 1,
            "kernel": "fqk",
        },
        {
            "model_id": "canonical_zz_pqk",
            "model_label": "Canonical ZZ-Linear PQK (reps=1)",
            "ansatz": "zz_linear",
            "reps": 1,
            "kernel": "pqk",
        },
        {
            "model_id": "classical_rbf",
            "model_label": "Classical RBF SVM",
            "ansatz": "classical_rbf",
            "reps": 0,
            "kernel": "rbf",
        },
    ]

    max_n = max(int(n) for n in lc_sizes)
    tasks: list[dict[str, Any]] = []
    for n_tr in lc_sizes:
        n_tr_int = int(n_tr)
        for seed in seeds:
            X_tr, y_tr = sample_stratified(X_pool_bal, y_pool_bal, n_tr_int, seed=int(seed))
            for m in models:
                need_preds = n_tr_int == max_n and m["model_id"] in {
                    "best_pqk",
                    "best_fqk",
                    "classical_rbf",
                }
                tasks.append(
                    {
                        **m,
                        "X_train": X_tr,
                        "y_train": y_tr,
                        "X_test": X_test,
                        "y_test": y_test,
                        "encoder": winning_encoder,
                        "n_train": n_tr_int,
                        "seed": int(seed),
                        "c_grid": list(c_grid),
                        "pqk_gamma_grid": list(pqk_gamma_grid),
                        "rbf_gamma_grid": list(rbf_gamma_grid),
                        "cv_folds": cv_folds,
                        "return_predictions": need_preds,
                    }
                )

    raw_lc_rows = _run_tasks(_lc_worker, tasks, n_jobs=n_jobs)

    # Extract predictions at max_n for bootstrap CIs and paired McNemar tests
    max_n_preds: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    lc_clean_rows: list[dict[str, Any]] = []
    for row in raw_lc_rows:
        y_pred = row.pop("y_pred", None)
        dec_scores = row.pop("decision_scores", None)
        if y_pred is not None and dec_scores is not None:
            max_n_preds[(str(row["model_id"]), int(row["seed"]))] = (y_pred, dec_scores)
        row["total_time_s"] = (
            float(row["statevector_time_s"])
            + float(row["kernel_time_s"])
            + float(row["fit_time_s"])
            + float(row["predict_time_s"])
        )
        lc_clean_rows.append(row)

    lc_per_seed_df = pd.DataFrame(lc_clean_rows)

    # Clean single-worker sequential reference timings for unbiased benchmark comparison
    ref_seed = int(seeds[0])
    X_ref_tr, y_ref_tr = sample_stratified(X_pool_bal, y_pool_bal, max_n, seed=ref_seed)
    single_worker_timings: dict[str, dict[str, float]] = {}
    for m in models:
        res_seq = _lc_worker(
            {
                **m,
                "X_train": X_ref_tr,
                "y_train": y_ref_tr,
                "X_test": X_test,
                "y_test": y_test,
                "encoder": winning_encoder,
                "n_train": max_n,
                "seed": ref_seed,
                "c_grid": list(c_grid),
                "pqk_gamma_grid": list(pqk_gamma_grid),
                "rbf_gamma_grid": list(rbf_gamma_grid),
                "cv_folds": cv_folds,
                "return_predictions": False,
            }
        )
        single_worker_timings[m["model_id"]] = {
            "n_train": max_n,
            "seed": ref_seed,
            "statevector_time_s": float(res_seq["statevector_time_s"]),
            "kernel_time_s": float(res_seq["kernel_time_s"]),
            "fit_time_s": float(res_seq["fit_time_s"]),
            "predict_time_s": float(res_seq["predict_time_s"]),
            "total_time_s": float(
                res_seq["statevector_time_s"]
                + res_seq["kernel_time_s"]
                + res_seq["fit_time_s"]
                + res_seq["predict_time_s"]
            ),
        }

    lc_summary_df = (
        lc_per_seed_df.groupby(
            ["model_id", "model_label", "ansatz", "reps", "kernel", "n_train"],
            as_index=False,
        )
        .agg(
            cv_roc_auc_mean=("cv_roc_auc", "mean"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            pr_auc_mean=("pr_auc", "mean"),
            f1_mean=("f1", "mean"),
            brier_score_mean=("brier_score", "mean"),
            n_support_vectors_mean=("n_support_vectors", "mean"),
            support_vector_ratio_mean=("support_vector_ratio", "mean"),
            support_vector_ratio_std=("support_vector_ratio", "std"),
            statevector_time_s_mean=("statevector_time_s", "mean"),
            kernel_time_s_mean=("kernel_time_s", "mean"),
            fit_time_s_mean=("fit_time_s", "mean"),
            predict_time_s_mean=("predict_time_s", "mean"),
            total_time_s_mean=("total_time_s", "mean"),
            total_time_s_std=("total_time_s", "std"),
        )
        .fillna(0.0)
        .sort_values(["model_id", "n_train"])
        .reset_index(drop=True)
    )

    # Sampling-balance ablation at n_train_balance: 50/50 balanced vs natural stratified dev_50k
    balance_models = [m for m in models if m["model_id"] in {"best_fqk", "best_pqk", "classical_rbf"}]
    balance_tasks: list[dict[str, Any]] = []
    for source_name, (X_src, y_src) in (
        ("balanced_50_50", (X_pool_bal, y_pool_bal)),
        ("natural_stratified", (X_dev_strat, y_dev_strat)),
    ):
        for seed in seeds:
            X_tr, y_tr = sample_stratified(X_src, y_src, n_train_balance, seed=int(seed))
            for m in balance_models:
                balance_tasks.append(
                    {
                        **m,
                        "X_train": X_tr,
                        "y_train": y_tr,
                        "X_test": X_test,
                        "y_test": y_test,
                        "encoder": winning_encoder,
                        "n_train": n_train_balance,
                        "seed": int(seed),
                        "c_grid": list(c_grid),
                        "pqk_gamma_grid": list(pqk_gamma_grid),
                        "rbf_gamma_grid": list(rbf_gamma_grid),
                        "cv_folds": cv_folds,
                        "return_predictions": False,
                        "_sampling_regime": source_name,
                    }
                )

    balance_raw = _run_tasks(_lc_worker, balance_tasks, n_jobs=n_jobs)
    for row, task in zip(balance_raw, balance_tasks):
        row["sampling_regime"] = task["_sampling_regime"]
    balance_df = pd.DataFrame(balance_raw)

    # Build combined Table 05: Bootstrap CIs, Exact McNemar tests, and Balance Ablation
    table05_rows: list[dict[str, Any]] = []
    bootstrap_summary: dict[str, Any] = {}
    seed0 = int(seeds[0])

    for mid in ("best_pqk", "best_fqk", "classical_rbf"):
        yp0, sc0 = max_n_preds[(mid, seed0)]
        ci0 = bootstrap_ci(y_test, yp0, sc0, n_bootstrap=bootstrap_B, seed=seed0 + 9001)
        # Aggregated across seeds (mean decision scores + majority/mean accuracy bootstrap)
        all_scores = np.mean([max_n_preds[(mid, int(s))][1] for s in seeds], axis=0)
        all_preds = (all_scores >= 0.0).astype(np.int64)
        ci_agg = bootstrap_ci(y_test, all_preds, all_scores, n_bootstrap=bootstrap_B, seed=seed0 + 9101)
        bootstrap_summary[mid] = {"seed_primary": ci0, "aggregated_seeds": ci_agg}

        table05_rows.append(
            {
                "analysis_type": "bootstrap_ci_seed_primary",
                "comparison_or_model": mid,
                "context": f"N={max_n}, seed={seed0}, B={bootstrap_B}",
                "metric_a": ci0["roc_auc_point"],
                "metric_b": ci0["accuracy_point"],
                "ci_low_or_diff": ci0["roc_auc_ci_low"],
                "ci_high_or_n10": ci0["roc_auc_ci_high"],
                "p_value_or_n01": math.nan,
                "notes": (
                    f"Acc 95% CI [{ci0['accuracy_ci_low']:.4f}, {ci0['accuracy_ci_high']:.4f}]"
                ),
            }
        )
        table05_rows.append(
            {
                "analysis_type": "bootstrap_ci_aggregated",
                "comparison_or_model": mid,
                "context": f"N={max_n}, {len(seeds)} seeds ensemble, B={bootstrap_B}",
                "metric_a": ci_agg["roc_auc_point"],
                "metric_b": ci_agg["accuracy_point"],
                "ci_low_or_diff": ci_agg["roc_auc_ci_low"],
                "ci_high_or_n10": ci_agg["roc_auc_ci_high"],
                "p_value_or_n01": math.nan,
                "notes": (
                    f"Acc 95% CI [{ci_agg['accuracy_ci_low']:.4f}, {ci_agg['accuracy_ci_high']:.4f}]"
                ),
            }
        )

    mcnemar_summary: dict[str, Any] = {}
    for model_a, model_b in (
        ("best_pqk", "best_fqk"),
        ("best_pqk", "classical_rbf"),
        ("best_fqk", "classical_rbf"),
    ):
        comp_key = f"{model_a}_vs_{model_b}"
        yp_a0, _ = max_n_preds[(model_a, seed0)]
        yp_b0, _ = max_n_preds[(model_b, seed0)]
        mc0 = exact_mcnemar_test(y_test, yp_a0, yp_b0)

        # Aggregated across seeds via stacked holdout predictions
        y_true_stack = np.concatenate([y_test for _ in seeds])
        yp_a_stack = np.concatenate([max_n_preds[(model_a, int(s))][0] for s in seeds])
        yp_b_stack = np.concatenate([max_n_preds[(model_b, int(s))][0] for s in seeds])
        mc_agg = exact_mcnemar_test(y_true_stack, yp_a_stack, yp_b_stack)
        mcnemar_summary[comp_key] = {"seed_primary": mc0, "aggregated_seeds": mc_agg}

        table05_rows.append(
            {
                "analysis_type": "mcnemar_seed_primary",
                "comparison_or_model": comp_key,
                "context": f"N={max_n}, seed={seed0}",
                "metric_a": mc0["accuracy_a"],
                "metric_b": mc0["accuracy_b"],
                "ci_low_or_diff": mc0["accuracy_diff_a_minus_b"],
                "ci_high_or_n10": float(mc0["n10_a_correct_b_wrong"]),
                "p_value_or_n01": mc0["p_value"],
                "notes": f"n01={mc0['n01_a_wrong_b_correct']}, discordant={mc0['discordant_pairs']}",
            }
        )
        table05_rows.append(
            {
                "analysis_type": "mcnemar_aggregated",
                "comparison_or_model": comp_key,
                "context": f"N={max_n}, {len(seeds)} seeds pooled",
                "metric_a": mc_agg["accuracy_a"],
                "metric_b": mc_agg["accuracy_b"],
                "ci_low_or_diff": mc_agg["accuracy_diff_a_minus_b"],
                "ci_high_or_n10": float(mc_agg["n10_a_correct_b_wrong"]),
                "p_value_or_n01": mc_agg["p_value"],
                "notes": f"n01={mc_agg['n01_a_wrong_b_correct']}, discordant={mc_agg['discordant_pairs']}",
            }
        )

    bal_grouped = (
        balance_df.groupby(["model_id", "sampling_regime"], as_index=False)
        .agg(
            roc_auc_mean=("roc_auc", "mean"),
            roc_auc_std=("roc_auc", "std"),
            accuracy_mean=("accuracy", "mean"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            brier_score_mean=("brier_score", "mean"),
        )
        .fillna(0.0)
    )
    balance_summary: dict[str, dict[str, Any]] = {}
    for _, row in bal_grouped.iterrows():
        mid = str(row["model_id"])
        reg = str(row["sampling_regime"])
        balance_summary.setdefault(mid, {})[reg] = {
            "roc_auc_mean": float(row["roc_auc_mean"]),
            "roc_auc_std": float(row["roc_auc_std"]),
            "accuracy_mean": float(row["accuracy_mean"]),
            "balanced_accuracy_mean": float(row["balanced_accuracy_mean"]),
            "brier_score_mean": float(row["brier_score_mean"]),
        }
        table05_rows.append(
            {
                "analysis_type": "sampling_balance_ablation",
                "comparison_or_model": f"{mid}__{reg}",
                "context": f"N={n_train_balance}, {len(seeds)} seeds",
                "metric_a": float(row["roc_auc_mean"]),
                "metric_b": float(row["accuracy_mean"]),
                "ci_low_or_diff": float(row["balanced_accuracy_mean"]),
                "ci_high_or_n10": float(row["brier_score_mean"]),
                "p_value_or_n01": float(row["roc_auc_std"]),
                "notes": "metric_a=ROC-AUC, metric_b=Acc, col6=BalAcc, col7=Brier, col8=AUC_std",
            }
        )

    table05_df = pd.DataFrame(table05_rows)
    stats_payload = {
        "bootstrap_ci": bootstrap_summary,
        "mcnemar_tests": mcnemar_summary,
        "sampling_balance_ablation": balance_summary,
        "single_worker_reference_timings": single_worker_timings,
    }
    return lc_summary_df, lc_per_seed_df, table05_df, stats_payload


# ---------------------------------------------------------------------------
# Publication-Quality Figures (PDF + 300 DPI PNG, Okabe-Ito, PLOTTING_STYLE.md)
# ---------------------------------------------------------------------------


def _style_boxed_legend(ax: plt.Axes, **kwargs: Any) -> Any:
    defaults = {
        "frameon": True,
        "fancybox": False,
        "facecolor": "white",
        "edgecolor": "#CCCCCC",
        "framealpha": 0.95,
    }
    defaults.update(kwargs)
    legend = ax.legend(**defaults)
    if legend is not None:
        legend.get_frame().set_linewidth(0.8)
    return legend


def _save_fig_pdf_png(fig: plt.Figure, figures_dir: Path, stem: str) -> dict[str, Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / f"{stem}.pdf"
    png_path = figures_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"pdf": pdf_path, "png": png_path}


def _plot_fig01_angular_encoding_ablation(
    ablation_summary: pd.DataFrame,
    winning_encoder: str,
    figures_dir: Path,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5), sharex=True)
    families = ["MinMax", "Clip P01-P99", "Quantile Uniform"]
    x_pos = np.arange(len(families))

    series_spec = [
        ("fqk", "[0, 2pi]", "FQK [0, 2pi]", OKABE_ITO["blue"], "^", "-"),
        ("fqk", "[0, pi]", "FQK [0, pi]", OKABE_ITO["sky_blue"], "^", "--"),
        ("pqk", "[0, 2pi]", "PQK [0, 2pi]", OKABE_ITO["vermilion"], "v", "-"),
        ("pqk", "[0, pi]", "PQK [0, pi]", OKABE_ITO["orange"], "v", "--"),
    ]
    ansatze = [("z_feature_map", "Z Feature Map (reps=1)"), ("zz_linear", "ZZ-Linear (reps=1)")]
    metrics = [
        ("roc_auc_mean", "roc_auc_std", "Holdout ROC-AUC", 1.0),
        ("accuracy_mean", "accuracy_std", "Holdout Accuracy (%)", 100.0),
    ]

    for row_idx, (m_col, s_col, y_label, scale) in enumerate(metrics):
        for col_idx, (ansatz_key, ansatz_title) in enumerate(ansatze):
            ax = axes[row_idx, col_idx]
            sub_a = ablation_summary[ablation_summary["ansatz"] == ansatz_key]
            for k_name, rng_lbl, lbl, color, marker, ls in series_spec:
                ys = []
                es = []
                for fam in families:
                    hit = sub_a[
                        (sub_a["scaler_family"] == fam)
                        & (sub_a["angular_range"] == rng_lbl)
                        & (sub_a["kernel"] == k_name)
                    ]
                    if len(hit) > 0:
                        ys.append(float(hit.iloc[0][m_col]) * scale)
                        es.append(float(hit.iloc[0][s_col]) * scale)
                    else:
                        ys.append(math.nan)
                        es.append(0.0)
                ax.errorbar(
                    x_pos,
                    ys,
                    yerr=es,
                    label=lbl,
                    color=color,
                    marker=marker,
                    linestyle=ls,
                    linewidth=2.3,
                    markersize=9.5,
                    capsize=4,
                )

            win_meta = ANGULAR_ENCODER_META[winning_encoder]
            win_x = families.index(win_meta["family"])
            ax.axvspan(win_x - 0.18, win_x + 0.18, color=OKABE_ITO["bluish_green"], alpha=0.10)
            ax.grid(axis="both", linestyle="--", alpha=0.7)
            if row_idx == 0:
                ax.set_title(ansatz_title, fontsize=15, pad=10)
            if col_idx == 0:
                ax.set_ylabel(y_label, fontsize=14)
            ax.set_xticks(x_pos)
            ax.set_xticklabels(families, fontsize=12)
            ax.tick_params(axis="both", labelsize=12)
            if row_idx == 0 and col_idx == 1:
                _style_boxed_legend(ax, loc="best", fontsize=10.5)

    fig.suptitle(
        f"Angular Encoding 3x2 Ablation on 8-Qubit SUSY (CV-Selected Encoder: {winning_encoder})",
        fontsize=17,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    return _save_fig_pdf_png(fig, figures_dir, "fig01_angular_encoding_ablation")


def _plot_fig02_ansatz_benchmark_fqk_vs_pqk(
    benchmark_summary: pd.DataFrame,
    reps_list: Sequence[int],
    figures_dir: Path,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10.5), sharex=True, sharey=True)
    rbf_row = benchmark_summary[benchmark_summary["ansatz"] == "classical_rbf"]
    rbf_mean = float(rbf_row.iloc[0]["roc_auc_mean"]) if len(rbf_row) > 0 else math.nan
    rbf_std = float(rbf_row.iloc[0]["roc_auc_std"]) if len(rbf_row) > 0 else 0.0

    reps_arr = np.array(sorted(int(r) for r in reps_list))
    x_min, x_max = float(reps_arr.min()) - 0.25, float(reps_arr.max()) + 0.25

    for idx, ansatz in enumerate(ANSATZ_FAMILIES):
        ax = axes[idx // 3, idx % 3]
        sub = benchmark_summary[benchmark_summary["ansatz"] == ansatz]

        if math.isfinite(rbf_mean):
            ax.axhspan(
                rbf_mean - rbf_std,
                rbf_mean + rbf_std,
                color=OKABE_ITO["gray"],
                alpha=0.18,
            )
            ax.axhline(
                rbf_mean,
                color=OKABE_ITO["black"],
                linestyle=":",
                linewidth=2.0,
                label=f"Classical RBF ({rbf_mean:.3f})",
            )

        for k_name, lbl, color, marker, ls in (
            ("fqk", "FQK", OKABE_ITO["blue"], MODEL_MARKERS["FQK"], "-"),
            ("pqk", "PQK", OKABE_ITO["vermilion"], MODEL_MARKERS["PQK"], "--"),
        ):
            sub_k = sub[sub["kernel"] == k_name].sort_values("reps")
            if len(sub_k) == 0:
                continue
            ax.errorbar(
                sub_k["reps"].to_numpy(),
                sub_k["roc_auc_mean"].to_numpy(),
                yerr=sub_k["roc_auc_std"].to_numpy(),
                label=lbl,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.4,
                markersize=10,
                capsize=4,
            )

        ax.set_title(ANSATZ_DISPLAY_NAMES[ansatz], fontsize=15, pad=8)
        ax.set_xlim(x_min, x_max)
        ax.set_xticks(reps_arr)
        ax.grid(axis="both", linestyle="--", alpha=0.7)
        ax.tick_params(axis="both", labelsize=12)
        if idx // 3 == 1:
            ax.set_xlabel("Circuit Repetitions (reps)", fontsize=13)
        if idx % 3 == 0:
            ax.set_ylabel("Holdout ROC-AUC", fontsize=13)
        if idx == 2:
            _style_boxed_legend(ax, loc="best", fontsize=10.5)

    fig.suptitle(
        "Fixed-Ansatz Quantum Kernel Benchmark on 8-Qubit SUSY: FQK vs. PQK Across Circuit Depth",
        fontsize=17,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    return _save_fig_pdf_png(fig, figures_dir, "fig02_ansatz_benchmark_fqk_vs_pqk")


def _plot_fig03_kernel_concentration_diagnostics(
    diag_df: pd.DataFrame,
    saved_grams: dict[str, np.ndarray],
    reps_list: Sequence[int],
    figures_dir: Path,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    max_rep = max(int(r) for r in reps_list)
    rep_specs = [
        ("z_feature_map", 1, "Z (r=1)"),
        ("zz_linear", 1, "ZZ-Lin (r=1)"),
        ("zz_linear", max_rep, f"ZZ-Lin (r={max_rep})"),
        ("zz_full", max_rep, f"ZZ-Full (r={max_rep})"),
        ("efficient_su2_linear", max_rep, f"EffSU2 (r={max_rep})"),
    ]

    fig = plt.figure(figsize=(20, 13.5))
    outer = gridspec.GridSpec(2, 1, height_ratios=[1.25, 1.0], hspace=0.32)

    top_gs = gridspec.GridSpecFromSubplotSpec(
        2, 6, subplot_spec=outer[0], width_ratios=[1, 1, 1, 1, 1, 0.08], wspace=0.18, hspace=0.25
    )
    im_ref = None
    for row_idx, k_name in enumerate(("fqk", "pqk")):
        for col_idx, (ansatz, rep_val, short_title) in enumerate(rep_specs):
            ax = fig.add_subplot(top_gs[row_idx, col_idx])
            key = f"{ansatz}_reps{rep_val}_{k_name}"
            K_mat = saved_grams[key]
            im_ref = ax.imshow(
                K_mat,
                cmap="viridis",
                vmin=0.0,
                vmax=1.0,
                aspect="equal",
                interpolation="nearest",
            )
            half = K_mat.shape[0] / 2.0
            ax.axhline(half - 0.5, color="white", linestyle="--", linewidth=0.9, alpha=0.85)
            ax.axvline(half - 0.5, color="white", linestyle="--", linewidth=0.9, alpha=0.85)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(short_title, fontsize=13, pad=6)
            if col_idx == 0:
                ax.set_ylabel(f"{k_name.upper()} Gram Matrix\n(BG | Signal)", fontsize=12)

    cax = fig.add_subplot(top_gs[:, 5])
    if im_ref is not None:
        cbar = fig.colorbar(im_ref, cax=cax)
        cbar.set_label("Kernel Similarity $K(x_i, x_j)$", fontsize=12)
        cbar.ax.tick_params(labelsize=11)

    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], wspace=0.26)
    ax_var = fig.add_subplot(bot_gs[0, 0])
    ax_ckta = fig.add_subplot(bot_gs[0, 1])

    for k_name, color, marker, ls in (
        ("fqk", OKABE_ITO["blue"], MODEL_MARKERS["FQK"], "-"),
        ("pqk", OKABE_ITO["vermilion"], MODEL_MARKERS["PQK"], "--"),
    ):
        sub_k = diag_df[diag_df["kernel"] == k_name].copy()
        # Plot per-ansatz trajectories vs n_cx
        for ansatz in ANSATZ_FAMILIES:
            sub_a = sub_k[sub_k["ansatz"] == ansatz].sort_values("n_cx")
            if len(sub_a) == 0:
                continue
            y_var = np.maximum(sub_a["off_diag_var"].to_numpy(), 1e-12)
            ax_var.plot(
                sub_a["n_cx"].to_numpy(),
                y_var,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=1.8,
                markersize=8.5,
                alpha=0.85,
                label=k_name.upper() if ansatz == ANSATZ_FAMILIES[0] else None,
            )
            ax_ckta.scatter(
                sub_a["effective_rank"].to_numpy(),
                sub_a["centered_kta"].to_numpy(),
                color=color,
                marker=marker,
                s=95,
                alpha=0.85,
                edgecolors="white",
                linewidths=0.6,
                label=k_name.upper() if ansatz == ANSATZ_FAMILIES[0] else None,
            )

    ax_var.set_yscale("log")
    ax_var.set_xlabel("CNOT Gate Count ($n_{\\mathrm{CX}}$)", fontsize=13)
    ax_var.set_ylabel("Off-Diagonal Kernel Variance $\\mathrm{Var}(K_{ij})$", fontsize=13)
    ax_var.set_title("Kernel Concentration vs. Entangling Gate Count", fontsize=14, pad=8)
    ax_var.grid(axis="both", linestyle="--", alpha=0.7)
    ax_var.tick_params(axis="both", labelsize=12)
    _style_boxed_legend(ax_var, loc="best", fontsize=11)

    ax_ckta.set_xlabel("Effective Spectral Rank $\\exp(H(\\lambda))$", fontsize=13)
    ax_ckta.set_ylabel("Centered Kernel-Target Alignment (cKTA)", fontsize=13)
    ax_ckta.set_title("Spectral Expressivity vs. Label Alignment (FQK vs. PQK)", fontsize=14, pad=8)
    ax_ckta.grid(axis="both", linestyle="--", alpha=0.7)
    ax_ckta.tick_params(axis="both", labelsize=12)
    _style_boxed_legend(ax_ckta, loc="best", fontsize=11)

    fig.suptitle(
        "Quantum Kernel Geometry & Concentration Diagnostics on 8-Qubit SUSY",
        fontsize=17,
        y=0.98,
    )
    return _save_fig_pdf_png(fig, figures_dir, "fig03_kernel_concentration_diagnostics")


def _plot_fig04_performance_vs_circuit_complexity(
    benchmark_summary: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.2), sharey=True)
    q_df = benchmark_summary[benchmark_summary["model_type"] == "quantum"].copy()
    rbf_row = benchmark_summary[benchmark_summary["ansatz"] == "classical_rbf"]
    rbf_auc = float(rbf_row.iloc[0]["roc_auc_mean"]) if len(rbf_row) > 0 else math.nan

    panels = [
        ("transpiled_depth", "Transpiled Circuit Depth (Basis: RX, RY, RZ, CX)"),
        ("n_cx", "Two-Qubit Entangling Gate Count ($n_{\\mathrm{CX}}$)"),
    ]

    for ax, (x_col, x_label) in zip(axes, panels):
        if math.isfinite(rbf_auc):
            ax.axhline(
                rbf_auc,
                color=OKABE_ITO["black"],
                linestyle=":",
                linewidth=2.0,
                label=f"Classical RBF ({rbf_auc:.3f})",
            )

        for ansatz in ANSATZ_FAMILIES:
            color = ANSATZ_COLORS[ansatz]
            for k_name, marker in (("fqk", MODEL_MARKERS["FQK"]), ("pqk", MODEL_MARKERS["PQK"])):
                sub = q_df[(q_df["ansatz"] == ansatz) & (q_df["kernel"] == k_name)]
                if len(sub) == 0:
                    continue
                ax.scatter(
                    sub[x_col].to_numpy(),
                    sub["roc_auc_mean"].to_numpy(),
                    color=color,
                    marker=marker,
                    s=110,
                    alpha=0.90,
                    edgecolors="white",
                    linewidths=0.7,
                )

        # Static Pareto frontier across all fixed-ansatz quantum models
        x_vals = q_df[x_col].to_numpy(dtype=np.float64)
        y_vals = q_df["roc_auc_mean"].to_numpy(dtype=np.float64)
        p_mask = compute_pareto_frontier_mask(x_vals, y_vals)
        p_df = q_df[p_mask].sort_values(x_col)
        ax.plot(
            p_df[x_col].to_numpy(),
            p_df["roc_auc_mean"].to_numpy(),
            color=OKABE_ITO["black"],
            linestyle="-",
            linewidth=2.2,
            zorder=4,
            label="Static Fixed-Ansatz Pareto Frontier",
        )
        ax.scatter(
            p_df[x_col].to_numpy(),
            p_df["roc_auc_mean"].to_numpy(),
            facecolors="none",
            edgecolors=OKABE_ITO["black"],
            s=220,
            linewidths=2.0,
            zorder=5,
        )

        ax.set_xlabel(x_label, fontsize=13)
        ax.grid(axis="both", linestyle="--", alpha=0.7)
        ax.tick_params(axis="both", labelsize=12)

    axes[0].set_ylabel("Holdout ROC-AUC", fontsize=14)
    axes[0].set_title("Performance vs. Transpiled Circuit Depth", fontsize=15, pad=8)
    axes[1].set_title("Performance vs. CNOT Entanglement Count", fontsize=15, pad=8)

    # Clean unified legend outside right or inside lower right
    legend_handles = []
    for ansatz in ANSATZ_FAMILIES:
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="o",
                color="w",
                label=ANSATZ_DISPLAY_NAMES[ansatz],
                markerfacecolor=ANSATZ_COLORS[ansatz],
                markersize=9,
            )
        )
    legend_handles.extend(
        [
            plt.Line2D([0], [0], marker="^", color="w", label="FQK (triangle up)", markerfacecolor="#444444", markersize=9),
            plt.Line2D([0], [0], marker="v", color="w", label="PQK (triangle down)", markerfacecolor="#444444", markersize=9),
            plt.Line2D([0], [0], color=OKABE_ITO["black"], linewidth=2.2, label="Static Pareto Frontier"),
        ]
    )
    if math.isfinite(rbf_auc):
        legend_handles.append(
            plt.Line2D([0], [0], color=OKABE_ITO["black"], linestyle=":", linewidth=2.0, label=f"Classical RBF ({rbf_auc:.3f})")
        )

    leg = fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=5,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="#CCCCCC",
        fontsize=10.5,
        bbox_to_anchor=(0.5, -0.02),
    )
    leg.get_frame().set_linewidth(0.8)

    fig.suptitle(
        "Fixed-Ansatz Performance vs. Circuit Complexity (Static Pareto Baseline for GA-QSVM)",
        fontsize=17,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.94])
    return _save_fig_pdf_png(fig, figures_dir, "fig04_performance_vs_circuit_complexity")


def _plot_fig05_quantum_learning_curves(
    lc_summary: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, Path]:
    sns.set_theme(style="white")
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5), sharex=True)

    style_map = {
        "best_pqk": (OKABE_ITO["vermilion"], MODEL_MARKERS["PQK"], "-"),
        "best_fqk": (OKABE_ITO["blue"], MODEL_MARKERS["FQK"], "-"),
        "canonical_zz_pqk": (OKABE_ITO["orange"], MODEL_MARKERS["PQK"], "--"),
        "canonical_zz_fqk": (OKABE_ITO["sky_blue"], MODEL_MARKERS["FQK"], "--"),
        "classical_rbf": (OKABE_ITO["black"], MODEL_MARKERS["RBF"], ":"),
    }

    panels = [
        (axes[0, 0], "roc_auc_mean", "roc_auc_std", "Holdout ROC-AUC", "ROC-AUC Scaling", 1.0, False),
        (axes[0, 1], "accuracy_mean", "accuracy_std", "Holdout Accuracy (%)", "Accuracy Scaling", 100.0, False),
        (
            axes[1, 0],
            "support_vector_ratio_mean",
            "support_vector_ratio_std",
            "Support Vector Ratio",
            "Support Vector Density",
            1.0,
            False,
        ),
        (
            axes[1, 1],
            "total_time_s_mean",
            "total_time_s_std",
            "Total Runtime (s)",
            "Runtime Scaling (Log Scale)",
            1.0,
            True,
        ),
    ]

    model_order = ["best_pqk", "best_fqk", "canonical_zz_pqk", "canonical_zz_fqk", "classical_rbf"]
    for ax, y_col, std_col, ylabel, title, scale, use_log in panels:
        for mid in model_order:
            sub = lc_summary[lc_summary["model_id"] == mid].sort_values("n_train")
            if len(sub) == 0:
                continue
            color, marker, ls = style_map[mid]
            xs = sub["n_train"].to_numpy()
            ys = sub[y_col].to_numpy() * scale
            es = sub[std_col].to_numpy() * scale
            label = str(sub.iloc[0]["model_label"])
            if use_log:
                ys = np.maximum(ys, 1e-4)
                ax.plot(
                    xs,
                    ys,
                    label=label,
                    color=color,
                    marker=marker,
                    linestyle=ls,
                    linewidth=2.4,
                    markersize=9.5,
                )
            else:
                ax.plot(
                    xs,
                    ys,
                    label=label,
                    color=color,
                    marker=marker,
                    linestyle=ls,
                    linewidth=2.4,
                    markersize=9.5,
                )
                ax.fill_between(xs, ys - es, ys + es, color=color, alpha=0.16)
        if use_log:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=15, pad=8)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.grid(axis="both", linestyle="--", alpha=0.7)
        ax.tick_params(axis="both", labelsize=12)

    axes[1, 0].set_xlabel("Training Sample Size ($N_{\\mathrm{train}}$)", fontsize=13)
    axes[1, 1].set_xlabel("Training Sample Size ($N_{\\mathrm{train}}$)", fontsize=13)
    _style_boxed_legend(axes[0, 0], loc="lower right", fontsize=9.8)

    fig.suptitle(
        "Quantum vs. Classical Learning Curves on Sealed 8-Qubit SUSY Holdout",
        fontsize=17,
        y=0.98,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    return _save_fig_pdf_png(fig, figures_dir, "fig05_quantum_learning_curves")


# ---------------------------------------------------------------------------
# W&B Logging (4 Subgroups + Final Summary Artifact Run)
# ---------------------------------------------------------------------------


def _is_wandb_enabled(enable_wandb: bool) -> bool:
    if not enable_wandb:
        return False
    return os.environ.get("WANDB_MODE", "").strip().lower() != "disabled"


def _log_subgroup_wandb_run(
    *,
    wb: Any,
    entity: str,
    project: str,
    group: str,
    job_type: str,
    detail: str,
    seed: int,
    config: dict[str, Any],
    scalars: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    images: dict[str, Path],
    dry_run: bool,
) -> None:
    run_name = f"exp03__{job_type}__{detail}__seed{seed}"
    tags = ["exp03", job_type, "dry-run" if dry_run else "full"]
    run = wb.init(
        entity=entity,
        project=project,
        group=group,
        job_type=job_type,
        name=run_name,
        config=_json_safe(config),
        tags=tags,
        reinit=True,
    )
    try:
        payload: dict[str, Any] = _json_safe(scalars)
        if getattr(wb, "Table", None) is not None:
            for t_name, df in tables.items():
                payload[f"tables/{t_name}"] = wb.Table(
                    columns=list(df.columns),
                    data=df.astype(object).where(pd.notna(df), None).values.tolist(),
                )
        if getattr(wb, "Image", None) is not None:
            for i_name, img_path in images.items():
                if img_path.is_file():
                    payload[f"figures/{i_name}"] = wb.Image(str(img_path))
        wb.log(payload)
    finally:
        wb.finish()


def _log_all_wandb_runs(
    *,
    enable_wandb: bool,
    wandb_entity: str,
    wandb_project: str,
    wandb_group: str,
    seed: int,
    dry_run: bool,
    hardware: dict[str, Any],
    output_dir: Path,
    summary: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    figures: dict[str, dict[str, Path]],
    wandb_module: Any = None,
) -> dict[str, Any]:
    if not _is_wandb_enabled(enable_wandb):
        return {"logged": False, "reason": "disabled"}

    wb = wandb_module
    if wb is None:
        import wandb as wb  # type: ignore[no-redef]

    base_cfg = {
        "experiment": EXPERIMENT_NAME,
        "dry_run": dry_run,
        "seed": seed,
        "hardware": hardware,
    }

    _log_subgroup_wandb_run(
        wb=wb,
        entity=wandb_entity,
        project=wandb_project,
        group=wandb_group,
        job_type="angular-encoding-ablation",
        detail="3x2-factorial",
        seed=seed,
        config=base_cfg,
        scalars={
            "ablation/winning_encoder": summary["winning_angular_encoder"],
            "ablation/best_cv_roc_auc": summary["subgroups"]["angular_encoding_ablation"][
                "winning_encoder_mean_cv_roc_auc"
            ],
        },
        tables={"angular_encoding_ablation": tables["table_01"]},
        images={"fig01_angular_encoding_ablation": figures["fig01"]["png"]},
        dry_run=dry_run,
    )

    _log_subgroup_wandb_run(
        wb=wb,
        entity=wandb_entity,
        project=wandb_project,
        group=wandb_group,
        job_type="ansatz-benchmark",
        detail="6-ansatze-fqk-pqk",
        seed=seed,
        config={**base_cfg, "winning_encoder": summary["winning_angular_encoder"]},
        scalars={
            "benchmark/best_fqk_roc_auc": summary["top_models"]["best_fqk"]["roc_auc_mean"],
            "benchmark/best_pqk_roc_auc": summary["top_models"]["best_pqk"]["roc_auc_mean"],
            "benchmark/classical_rbf_roc_auc": summary["top_models"]["classical_rbf"][
                "roc_auc_mean"
            ],
        },
        tables={"ansatz_benchmark_summary": tables["table_02"]},
        images={
            "fig02_ansatz_benchmark_fqk_vs_pqk": figures["fig02"]["png"],
            "fig04_performance_vs_circuit_complexity": figures["fig04"]["png"],
        },
        dry_run=dry_run,
    )

    _log_subgroup_wandb_run(
        wb=wb,
        entity=wandb_entity,
        project=wandb_project,
        group=wandb_group,
        job_type="kernel-geometry-diagnostics",
        detail="gram-spectrum-ckta",
        seed=seed,
        config={**base_cfg, "winning_encoder": summary["winning_angular_encoder"]},
        scalars=summary["kernel_concentration_highlights"],
        tables={"kernel_geometry_diagnostics": tables["table_03"]},
        images={"fig03_kernel_concentration_diagnostics": figures["fig03"]["png"]},
        dry_run=dry_run,
    )

    _log_subgroup_wandb_run(
        wb=wb,
        entity=wandb_entity,
        project=wandb_project,
        group=wandb_group,
        job_type="quantum-learning-curve",
        detail="scaling-and-mcnemar",
        seed=seed,
        config={**base_cfg, "winning_encoder": summary["winning_angular_encoder"]},
        scalars={
            "mcnemar/best_pqk_vs_best_fqk_p": summary["statistical_tests"]["mcnemar_tests"][
                "best_pqk_vs_best_fqk"
            ]["seed_primary"]["p_value"],
            "mcnemar/best_pqk_vs_classical_rbf_p": summary["statistical_tests"]["mcnemar_tests"][
                "best_pqk_vs_classical_rbf"
            ]["seed_primary"]["p_value"],
            "mcnemar/best_fqk_vs_classical_rbf_p": summary["statistical_tests"]["mcnemar_tests"][
                "best_fqk_vs_classical_rbf"
            ]["seed_primary"]["p_value"],
        },
        tables={
            "learning_curve_summary": tables["table_04"],
            "statistical_tests_and_balance": tables["table_05"],
        },
        images={"fig05_quantum_learning_curves": figures["fig05"]["png"]},
        dry_run=dry_run,
    )

    # Final summary run uploading W&B Artifact exp03-qsvm-results
    run = wb.init(
        entity=wandb_entity,
        project=wandb_project,
        group=wandb_group,
        job_type="experiment-summary",
        name=f"exp03__summary__results-artifact__seed{seed}",
        config=_json_safe(base_cfg),
        tags=["exp03", "summary", "dry-run" if dry_run else "full"],
        reinit=True,
    )
    try:
        wb.log(
            _json_safe(
                {
                    "summary/best_fqk_roc_auc": summary["top_models"]["best_fqk"]["roc_auc_mean"],
                    "summary/best_pqk_roc_auc": summary["top_models"]["best_pqk"]["roc_auc_mean"],
                    "summary/classical_rbf_roc_auc": summary["top_models"]["classical_rbf"][
                        "roc_auc_mean"
                    ],
                }
            )
        )
        log_fn = getattr(run, "log_artifact", None) or getattr(wb, "log_artifact", None)
        if getattr(wb, "Artifact", None) is not None and log_fn is not None:
            art = wb.Artifact(
                name="exp03-qsvm-results",
                type="experiment-results",
                metadata={
                    "experiment": EXPERIMENT_NAME,
                    "dry_run": dry_run,
                    "winning_angular_encoder": summary["winning_angular_encoder"],
                },
            )
            for subdir in ("tables", "figures", "gram_matrices"):
                sub_path = output_dir / subdir
                if sub_path.is_dir():
                    if hasattr(art, "add_dir"):
                        art.add_dir(str(sub_path), name=subdir)
                    else:
                        for f in sorted(sub_path.glob("*")):
                            if f.is_file():
                                art.add_file(str(f), name=f"{subdir}/{f.name}")
            summary_file = output_dir / "exp03_summary.json"
            if summary_file.is_file():
                art.add_file(str(summary_file), name="exp03_summary.json")
            log_fn(art)
    finally:
        wb.finish()

    return {"logged": True, "artifact_name": "exp03-qsvm-results"}


# ---------------------------------------------------------------------------
# Main Experiment 3 Orchestrator
# ---------------------------------------------------------------------------


def run_standard_qsvm_experiment(
    *,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    fallback_cache_dir: str | Path = DEFAULT_FALLBACK_CACHE_DIR,
    wandb_artifact: str = DEFAULT_DATASET_ARTIFACT,
    n_jobs: str | int | None = None,
    dry_run: bool = False,
    enable_wandb: bool = True,
    wandb_entity: str = DEFAULT_WANDB_ENTITY,
    wandb_project: str = DEFAULT_WANDB_PROJECT,
    wandb_group: str = DEFAULT_WANDB_GROUP,
    api_factory: Callable[[], Any] | None = None,
    wandb_module: Any = None,
) -> dict[str, Any]:
    """Execute Experiment 3 (exp03-standard-qsvm): Fixed-ansatz FQK & PQK baselines on 8-qubit SUSY."""
    t0_total = time.perf_counter()

    hardware = resolve_safe_n_jobs(n_jobs)
    if hardware["blas_threads_capped_to_1"]:
        _configure_worker_blas_threads()
    _log_hardware_banner(hardware)
    eff_jobs = int(hardware["n_jobs_effective"])

    out_root = Path(output_dir)
    tables_dir = out_root / "tables"
    figures_dir = out_root / "figures"
    gram_dir = out_root / "gram_matrices"
    for directory in (tables_dir, figures_dir, gram_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # Resolve & verify all 4 SUSY splits via SHA-256
    dataset_bundle = resolve_and_verify_datasets(
        dataset_dir=dataset_dir,
        fallback_cache_dir=fallback_cache_dir,
        wandb_artifact=wandb_artifact,
        api_factory=api_factory,
    )
    X_holdout_full, y_holdout_full = dataset_bundle["splits"]["holdout_10k"]
    X_dev_50k, y_dev_50k = dataset_bundle["splits"]["dev_50k"]
    X_pool_5k, y_pool_5k = dataset_bundle["splits"]["quantum_5k"]

    # Configure budgets for full vs dry-run mode
    if dry_run:
        n_train_ablation = 60
        seeds_ablation = [42, 43]
        n_train_bench = 60
        seeds_bench = [42, 43]
        reps_list = [1, 2]
        cv_folds = 2
        n_diag = 40
        lc_sizes = [40, 80]
        seeds_lc = [42, 43]
        n_train_balance = 60
        bootstrap_B = 100
        c_grid = [0.1, 1.0, 10.0]
        pqk_gamma_grid: list[str | float] = ["scale", 0.1, 0.5]
        rbf_gamma_grid: list[str | float] = ["scale", 0.1, 0.5]
        X_test, y_test = sample_stratified(X_holdout_full, y_holdout_full, 120, seed=42)
    else:
        n_train_ablation = 1000
        seeds_ablation = [42, 43, 44]
        n_train_bench = 1000
        seeds_bench = [42, 43, 44, 45, 46]
        reps_list = [1, 2, 3]
        cv_folds = 5
        n_diag = 400
        lc_sizes = [100, 200, 400, 800, 1000, 2000]
        seeds_lc = [42, 43, 44, 45, 46]
        n_train_balance = 1000
        bootstrap_B = 1000
        c_grid = [0.1, 1.0, 10.0, 100.0]
        pqk_gamma_grid = ["scale", 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
        rbf_gamma_grid = ["scale", 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
        X_test, y_test = X_holdout_full, y_holdout_full

    # Subgroup 1: 3x2 Angular Encoding Ablation
    print(f"[{EXPERIMENT_NAME}] Running Subgroup 1: angular-encoding-ablation ...")
    table_01, ablation_per_seed, winning_encoder = _run_subgroup1_angular_ablation(
        X_pool_5k,
        y_pool_5k,
        X_test,
        y_test,
        n_train=n_train_ablation,
        seeds=seeds_ablation,
        c_grid=c_grid,
        pqk_gamma_grid=pqk_gamma_grid,
        cv_folds=cv_folds,
        n_jobs=eff_jobs,
    )
    write_table_csv_and_tex(
        table_01,
        tables_dir / "table_01_angular_encoding_ablation.csv",
        tables_dir / "table_01_angular_encoding_ablation.tex",
        caption=(
            f"3x2 angular encoding ablation on 8-qubit SUSY (N_train={n_train_ablation}, "
            f"{len(seeds_ablation)} seeds; CV-selected encoder: {winning_encoder})."
        ),
        label="tab:exp03_angular_encoding_ablation",
        display_columns=[
            "encoder",
            "ansatz",
            "kernel",
            "cv_roc_auc_mean",
            "roc_auc_mean",
            "accuracy_mean",
            "brier_score_mean",
            "is_winning_encoder",
        ],
    )

    # Subgroup 2: Fixed-Ansatz Matrix Benchmark (6 ansatze x reps x {FQK, PQK} + RBF control)
    print(
        f"[{EXPERIMENT_NAME}] Running Subgroup 2: ansatz-benchmark "
        f"(locked encoder={winning_encoder}) ..."
    )
    table_02, bench_per_seed, complexity_map = _run_subgroup2_ansatz_benchmark(
        X_pool_5k,
        y_pool_5k,
        X_test,
        y_test,
        winning_encoder=winning_encoder,
        reps_list=reps_list,
        n_train=n_train_bench,
        seeds=seeds_bench,
        c_grid=c_grid,
        pqk_gamma_grid=pqk_gamma_grid,
        rbf_gamma_grid=rbf_gamma_grid,
        cv_folds=cv_folds,
        n_jobs=eff_jobs,
    )
    bench_per_seed.to_csv(tables_dir / "table_02_ansatz_benchmark_per_seed.csv", index=False)
    write_table_csv_and_tex(
        table_02,
        tables_dir / "table_02_ansatz_benchmark_summary.csv",
        tables_dir / "table_02_ansatz_benchmark_summary.tex",
        caption=(
            f"Fixed-ansatz QSVM benchmark on 8-qubit SUSY (N_train={n_train_bench}, "
            f"{len(seeds_bench)} seeds, encoder={winning_encoder}) vs. Classical RBF SVM."
        ),
        label="tab:exp03_ansatz_benchmark",
        display_columns=[
            "ansatz",
            "reps",
            "kernel",
            "transpiled_depth",
            "n_cx",
            "cv_roc_auc_mean",
            "roc_auc_mean",
            "accuracy_mean",
            "brier_score_mean",
            "support_vector_ratio_mean",
        ],
    )

    # Identify Best FQK and Best PQK strictly by Subgroup 2 CV ROC-AUC (zero test leakage)
    fqk_bench = table_02[table_02["kernel"] == "fqk"].sort_values("cv_roc_auc_mean", ascending=False)
    pqk_bench = table_02[table_02["kernel"] == "pqk"].sort_values("cv_roc_auc_mean", ascending=False)
    rbf_bench = table_02[table_02["kernel"] == "rbf"]

    best_fqk_row = fqk_bench.iloc[0]
    best_pqk_row = pqk_bench.iloc[0]
    rbf_ref_row = rbf_bench.iloc[0]
    best_fqk_cfg = (str(best_fqk_row["ansatz"]), int(best_fqk_row["reps"]))
    best_pqk_cfg = (str(best_pqk_row["ansatz"]), int(best_pqk_row["reps"]))

    # Subgroup 3: Kernel Geometry & Concentration Diagnostics
    print(f"[{EXPERIMENT_NAME}] Running Subgroup 3: kernel-geometry-diagnostics ...")
    table_03, saved_grams, saved_gram_files = _run_subgroup3_kernel_diagnostics(
        X_pool_5k,
        y_pool_5k,
        winning_encoder=winning_encoder,
        reps_list=reps_list,
        n_diag=n_diag,
        seed=42,
        benchmark_summary_df=table_02,
        complexity_map=complexity_map,
        gram_dir=gram_dir,
    )
    write_table_csv_and_tex(
        table_03,
        tables_dir / "table_03_kernel_geometry_diagnostics.csv",
        tables_dir / "table_03_kernel_geometry_diagnostics.tex",
        caption=(
            f"Exact quantum kernel geometry and spectral diagnostics on N_diag={n_diag} "
            f"class-ordered 8-qubit SUSY events."
        ),
        label="tab:exp03_kernel_geometry",
        display_columns=[
            "ansatz",
            "reps",
            "kernel",
            "transpiled_depth",
            "n_cx",
            "off_diag_var",
            "class_separation_gap",
            "effective_rank",
            "centered_kta",
        ],
    )

    # Subgroup 4: Quantum Learning Curves, Balance Ablation & Statistical Rigor
    print(f"[{EXPERIMENT_NAME}] Running Subgroup 4: quantum-learning-curve ...")
    table_04, lc_per_seed, table_05, stats_payload = _run_subgroup4_learning_curve_and_stats(
        X_pool_5k,
        y_pool_5k,
        X_dev_50k,
        y_dev_50k,
        X_test,
        y_test,
        winning_encoder=winning_encoder,
        best_fqk_cfg=best_fqk_cfg,
        best_pqk_cfg=best_pqk_cfg,
        lc_sizes=lc_sizes,
        n_train_balance=n_train_balance,
        seeds=seeds_lc,
        c_grid=c_grid,
        pqk_gamma_grid=pqk_gamma_grid,
        rbf_gamma_grid=rbf_gamma_grid,
        cv_folds=cv_folds,
        bootstrap_B=bootstrap_B,
        n_jobs=eff_jobs,
    )
    lc_per_seed.to_csv(tables_dir / "table_04_learning_curve_per_seed.csv", index=False)
    write_table_csv_and_tex(
        table_04,
        tables_dir / "table_04_learning_curve_summary.csv",
        tables_dir / "table_04_learning_curve_summary.tex",
        caption="Quantum vs. Classical RBF SVM learning curve summary on sealed 8-qubit SUSY holdout.",
        label="tab:exp03_learning_curve",
        display_columns=[
            "model_id",
            "n_train",
            "roc_auc_mean",
            "accuracy_mean",
            "brier_score_mean",
            "support_vector_ratio_mean",
            "total_time_s_mean",
        ],
    )
    write_table_csv_and_tex(
        table_05,
        tables_dir / "table_05_statistical_tests_and_balance.csv",
        tables_dir / "table_05_statistical_tests_and_balance.tex",
        caption=(
            "95% bootstrap confidence intervals, exact paired McNemar tests, and sampling-balance "
            "ablation on sealed 8-qubit SUSY holdout."
        ),
        label="tab:exp03_stats_and_balance",
        display_columns=[
            "analysis_type",
            "comparison_or_model",
            "context",
            "metric_a",
            "metric_b",
            "ci_low_or_diff",
            "ci_high_or_n10",
            "p_value_or_n01",
        ],
    )

    # Generate all 5 publication-quality figures (PDF + 300 DPI PNG)
    print(f"[{EXPERIMENT_NAME}] Generating 5 publication figures (PDF + 300 DPI PNG) ...")
    figures = {
        "fig01": _plot_fig01_angular_encoding_ablation(table_01, winning_encoder, figures_dir),
        "fig02": _plot_fig02_ansatz_benchmark_fqk_vs_pqk(table_02, reps_list, figures_dir),
        "fig03": _plot_fig03_kernel_concentration_diagnostics(
            table_03, saved_grams, reps_list, figures_dir
        ),
        "fig04": _plot_fig04_performance_vs_circuit_complexity(table_02, figures_dir),
        "fig05": _plot_fig05_quantum_learning_curves(table_04, figures_dir),
    }

    # Kernel concentration summary highlights
    fqk_diag = table_03[table_03["kernel"] == "fqk"]
    pqk_diag = table_03[table_03["kernel"] == "pqk"]
    concentration_highlights = {
        "fqk_min_off_diag_var": float(fqk_diag["off_diag_var"].min()),
        "fqk_max_off_diag_var": float(fqk_diag["off_diag_var"].max()),
        "pqk_min_off_diag_var": float(pqk_diag["off_diag_var"].min()),
        "pqk_max_off_diag_var": float(pqk_diag["off_diag_var"].max()),
        "fqk_mean_centered_kta": float(fqk_diag["centered_kta"].mean()),
        "pqk_mean_centered_kta": float(pqk_diag["centered_kta"].mean()),
        "fqk_mean_effective_rank": float(fqk_diag["effective_rank"].mean()),
        "pqk_mean_effective_rank": float(pqk_diag["effective_rank"].mean()),
    }

    winning_cv_auc = float(
        ablation_per_seed[ablation_per_seed["encoder"] == winning_encoder]["cv_roc_auc"].mean()
    )

    elapsed_total = time.perf_counter() - t0_total
    summary: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "dry_run": dry_run,
        "elapsed_total_s": float(elapsed_total),
        "output_dir": to_portable_path(out_root),
        "hardware": hardware,
        "dataset_integrity": {
            "source_mode": dataset_bundle["source_mode"],
            "dataset_dir": dataset_bundle["dataset_dir_portable"],
            "all_checksums_verified": dataset_bundle["all_checksums_verified"],
            "verified_sha256": dataset_bundle["verified_sha256"],
            "features_used": list(SUSY_LOW_LEVEL_FEATURES),
            "n_qubits": len(SUSY_LOW_LEVEL_FEATURES),
            "n_holdout_evaluated": int(len(y_test)),
        },
        "winning_angular_encoder": winning_encoder,
        "subgroups": {
            "angular_encoding_ablation": {
                "n_train": n_train_ablation,
                "seeds": list(seeds_ablation),
                "winning_encoder": winning_encoder,
                "winning_encoder_mean_cv_roc_auc": winning_cv_auc,
            },
            "ansatz_benchmark": {
                "n_train": n_train_bench,
                "seeds": list(seeds_bench),
                "reps_list": list(reps_list),
                "n_quantum_configs": int(len(ANSATZ_FAMILIES) * len(reps_list) * 2),
            },
            "kernel_geometry_diagnostics": {
                "n_diag": n_diag,
                "saved_gram_matrices": saved_gram_files,
            },
            "quantum_learning_curve": {
                "lc_sizes": list(lc_sizes),
                "seeds": list(seeds_lc),
                "n_train_balance": n_train_balance,
                "bootstrap_B": bootstrap_B,
            },
        },
        "top_models": {
            "best_fqk": {
                "ansatz": best_fqk_cfg[0],
                "reps": best_fqk_cfg[1],
                "cv_roc_auc_mean": float(best_fqk_row["cv_roc_auc_mean"]),
                "roc_auc_mean": float(best_fqk_row["roc_auc_mean"]),
                "accuracy_mean": float(best_fqk_row["accuracy_mean"]),
                "brier_score_mean": float(best_fqk_row["brier_score_mean"]),
                "transpiled_depth": int(best_fqk_row["transpiled_depth"]),
                "n_cx": int(best_fqk_row["n_cx"]),
            },
            "best_pqk": {
                "ansatz": best_pqk_cfg[0],
                "reps": best_pqk_cfg[1],
                "cv_roc_auc_mean": float(best_pqk_row["cv_roc_auc_mean"]),
                "roc_auc_mean": float(best_pqk_row["roc_auc_mean"]),
                "accuracy_mean": float(best_pqk_row["accuracy_mean"]),
                "brier_score_mean": float(best_pqk_row["brier_score_mean"]),
                "transpiled_depth": int(best_pqk_row["transpiled_depth"]),
                "n_cx": int(best_pqk_row["n_cx"]),
            },
            "classical_rbf": {
                "cv_roc_auc_mean": float(rbf_ref_row["cv_roc_auc_mean"]),
                "roc_auc_mean": float(rbf_ref_row["roc_auc_mean"]),
                "accuracy_mean": float(rbf_ref_row["accuracy_mean"]),
                "brier_score_mean": float(rbf_ref_row["brier_score_mean"]),
            },
        },
        "kernel_concentration_highlights": concentration_highlights,
        "statistical_tests": {
            "bootstrap_ci": stats_payload["bootstrap_ci"],
            "mcnemar_tests": stats_payload["mcnemar_tests"],
            "sampling_balance_ablation": stats_payload["sampling_balance_ablation"],
        },
        "single_worker_reference_timings": stats_payload["single_worker_reference_timings"],
        "artifacts": {
            "tables": {
                "table_01_csv": "tables/table_01_angular_encoding_ablation.csv",
                "table_01_tex": "tables/table_01_angular_encoding_ablation.tex",
                "table_02_summary_csv": "tables/table_02_ansatz_benchmark_summary.csv",
                "table_02_summary_tex": "tables/table_02_ansatz_benchmark_summary.tex",
                "table_02_per_seed_csv": "tables/table_02_ansatz_benchmark_per_seed.csv",
                "table_03_csv": "tables/table_03_kernel_geometry_diagnostics.csv",
                "table_03_tex": "tables/table_03_kernel_geometry_diagnostics.tex",
                "table_04_summary_csv": "tables/table_04_learning_curve_summary.csv",
                "table_04_summary_tex": "tables/table_04_learning_curve_summary.tex",
                "table_04_per_seed_csv": "tables/table_04_learning_curve_per_seed.csv",
                "table_05_csv": "tables/table_05_statistical_tests_and_balance.csv",
                "table_05_tex": "tables/table_05_statistical_tests_and_balance.tex",
            },
            "figures": {
                "fig01_pdf": "figures/fig01_angular_encoding_ablation.pdf",
                "fig01_png": "figures/fig01_angular_encoding_ablation.png",
                "fig02_pdf": "figures/fig02_ansatz_benchmark_fqk_vs_pqk.pdf",
                "fig02_png": "figures/fig02_ansatz_benchmark_fqk_vs_pqk.png",
                "fig03_pdf": "figures/fig03_kernel_concentration_diagnostics.pdf",
                "fig03_png": "figures/fig03_kernel_concentration_diagnostics.png",
                "fig04_pdf": "figures/fig04_performance_vs_circuit_complexity.pdf",
                "fig04_png": "figures/fig04_performance_vs_circuit_complexity.png",
                "fig05_pdf": "figures/fig05_quantum_learning_curves.pdf",
                "fig05_png": "figures/fig05_quantum_learning_curves.png",
            },
            "gram_matrices": saved_gram_files,
            "summary_json": "exp03_summary.json",
        },
    }

    summary_path = out_root / "exp03_summary.json"
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8")

    wandb_status = _log_all_wandb_runs(
        enable_wandb=enable_wandb,
        wandb_entity=wandb_entity,
        wandb_project=wandb_project,
        wandb_group=wandb_group,
        seed=42,
        dry_run=dry_run,
        hardware=hardware,
        output_dir=out_root,
        summary=summary,
        tables={
            "table_01": table_01,
            "table_02": table_02,
            "table_03": table_03,
            "table_04": table_04,
            "table_05": table_05,
        },
        figures=figures,
        wandb_module=wandb_module,
    )

    return {
        "summary": summary,
        "output_dir": to_portable_path(out_root),
        "wandb": wandb_status,
    }
