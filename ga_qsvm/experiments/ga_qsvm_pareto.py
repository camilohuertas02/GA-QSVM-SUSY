from __future__ import annotations

import contextlib
import io
import json
import math
import os
import random
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from qiskit import QuantumCircuit, qpy
from qiskit.circuit import ParameterVector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from scipy.spatial.distance import cdist
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.svm import SVC

from ga_qsvm.datasets.susy import SUSY_LOW_LEVEL_FEATURES
from ga_qsvm.experiments.standard_qsvm import (
    ANGULAR_ENCODERS,
    DEFAULT_DATASET_ARTIFACT,
    DEFAULT_DATASET_DIR,
    DEFAULT_FALLBACK_CACHE_DIR,
    DEFAULT_WANDB_ENTITY,
    DEFAULT_WANDB_PROJECT,
    EVAL_METRIC_COLUMNS,
    OKABE_ITO,
    VectorizedStatevectorEngine,
    _StatevectorFQKClassifier,
    _compute_classification_metrics,
    _configure_worker_blas_threads,
    _json_safe,
    _run_tasks,
    bootstrap_ci,
    compute_fqk_kernel,
    compute_kernel_geometry_metrics,
    compute_pqk_kernel,
    evaluate_classical_rbf_on_split,
    exact_mcnemar_test,
    make_angular_scaler,
    resolve_and_verify_datasets,
    resolve_circuit_parameter_indices,
    resolve_pqk_gamma,
    resolve_safe_n_jobs,
    sample_stratified,
    write_table_csv_and_tex,
)
from qoop.backend import constant as qoop_constant
from qoop.backend import utilities as qoop_utilities
from qoop.evolution import crossover as qoop_crossover
from qoop.evolution import divider as qoop_divider
from qoop.evolution import generator as qoop_generator
from qoop.evolution import mutate as qoop_mutate
from qoop.evolution import normalizer as qoop_normalizer
from qoop.evolution.environment_synthesis import MetadataSynthesis

EXPERIMENT_NAME = "exp04-ga-qsvm-pareto"
DEFAULT_WANDB_GROUP = "exp04-ga-qsvm-pareto"
DEFAULT_WANDB_ARTIFACT_NAME = "exp04-ga-qsvm-results"
DEFAULT_OUTPUT_DIR = "results/exp04_ga_qsvm_pareto"
DEFAULT_ENCODER = "quantile_uniform_0_pi"

NUM_QUBITS = 8
DEFAULT_POPULATION_SIZE = 40
DEFAULT_NUM_GENERATIONS = 200
DEFAULT_INIT_DEPTH = 25
DEFAULT_INIT_CNOT = 16
DEFAULT_PROB_MUTATE = 0.1
DEFAULT_GA_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
DEFAULT_KERNELS: tuple[str, ...] = ("fqk", "pqk")
DEFAULT_OPT_MODES: tuple[int, ...] = (0, 1, 2)

OPT_MODE_NAMES: dict[int, str] = {
    0: "single_obj",
    1: "pareto_2d",
    2: "pareto_3d",
}

MODE_DISPLAY_NAMES: dict[str, str] = {
    "single_obj": "Single-Obj GA",
    "pareto_2d": "Pareto-2D GA",
    "pareto_3d": "Pareto-3D GA",
    "random_search": "Random Search",
}

MODE_COLORS: dict[str, str] = {
    "single_obj": OKABE_ITO["vermilion"],
    "pareto_2d": OKABE_ITO["blue"],
    "pareto_3d": OKABE_ITO["bluish_green"],
    "random_search": OKABE_ITO["gray"],
}

MODE_MARKERS: dict[str, str] = {
    "single_obj": "s",
    "pareto_2d": "o",
    "pareto_3d": "D",
    "random_search": "^",
}

REPRESENTATIVE_ROLES: tuple[str, ...] = (
    "single_obj_best",
    "random_best",
    "pareto2d_shallow",
    "pareto2d_knee",
    "pareto2d_max_perf",
    "pareto3d_shallow",
    "pareto3d_knee",
    "pareto3d_min_cx",
    "pareto3d_max_perf",
)

ROLE_DISPLAY_NAMES: dict[str, str] = {
    "single_obj_best": "Single-Obj Best",
    "random_best": "Random Best",
    "pareto2d_shallow": "Pareto-2D Shallow",
    "pareto2d_knee": "Pareto-2D Knee",
    "pareto2d_max_perf": "Pareto-2D Max-Perf",
    "pareto3d_shallow": "Pareto-3D Shallow",
    "pareto3d_knee": "Pareto-3D Knee",
    "pareto3d_min_cx": "Pareto-3D Min-CX",
    "pareto3d_max_perf": "Pareto-3D Max-Perf",
}

# Fixed shared hypervolume reference box across all modes and baselines
HV_REF_BOUNDS: dict[str, float] = {
    "auc_min": 0.5,
    "auc_max": 1.0,
    "depth_min": 0.0,
    "depth_max": 60.0,
    "cx_min": 0.0,
    "cx_max": 60.0,
}

SUSY_SHORT_LABELS: dict[str, str] = {
    "lepton_1_pT": "lep1 pT",
    "lepton_1_eta": "lep1 eta",
    "lepton_1_phi": "lep1 phi",
    "lepton_2_pT": "lep2 pT",
    "lepton_2_eta": "lep2 eta",
    "lepton_2_phi": "lep2 phi",
    "missing_energy_magnitude": "MET mag",
    "missing_energy_phi": "MET phi",
}

NATIVE_BASIS_GATES: tuple[str, ...] = ("rx", "ry", "rz", "cx")
TRANSPILER_SEED = 42
TRANSPILER_OPT_LEVEL = 1

REPO_ROOT = Path(__file__).resolve().parents[2]
_PROCESS_TRANSPILER_PM: Any = None


# ---------------------------------------------------------------------------
# Portable Path & Serialization Utilities
# ---------------------------------------------------------------------------


def to_repo_relative_path(
    path: str | Path,
    *,
    fallback_base: str | Path | None = None,
) -> str:
    """Serialize any path strictly as a relative POSIX path (zero absolute paths)."""
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix()
    resolved = p.resolve()
    candidates = [REPO_ROOT.resolve(), Path.cwd().resolve()]
    if fallback_base is not None:
        candidates.append(Path(fallback_base).resolve())
    for base in candidates:
        try:
            return resolved.relative_to(base).as_posix()
        except ValueError:
            continue
    return resolved.name


def _log_hardware_banner_exp04(hw: dict[str, Any]) -> None:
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


@contextlib.contextmanager
def _single_threaded_timing_context() -> Iterator[None]:
    """Enforce single-threaded BLAS/OpenMP execution during sequential timing measurements."""
    _configure_worker_blas_threads()
    try:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=1):
            yield
    except Exception:
        yield


def _get_transpiler_pass_manager() -> Any:
    """Return a cached preset pass manager equivalent to transpile(..., opt=1, seed=42)."""
    global _PROCESS_TRANSPILER_PM
    if _PROCESS_TRANSPILER_PM is None:
        _PROCESS_TRANSPILER_PM = generate_preset_pass_manager(
            optimization_level=TRANSPILER_OPT_LEVEL,
            basis_gates=list(NATIVE_BASIS_GATES),
            seed_transpiler=TRANSPILER_SEED,
        )
    return _PROCESS_TRANSPILER_PM


def circuit_to_qpy_bytes(circuit: QuantumCircuit) -> bytes:
    """Serialize a QuantumCircuit to in-memory QPY bytes for process-safe transport."""
    buf = io.BytesIO()
    qpy.dump(circuit, buf)
    return buf.getvalue()


def circuit_from_qpy_bytes(payload: bytes) -> QuantumCircuit:
    """Deserialize a QuantumCircuit from in-memory QPY bytes."""
    buf = io.BytesIO(payload)
    loaded = qpy.load(buf)
    if not loaded:
        raise ValueError("Empty QPY payload.")
    return loaded[0]


def save_circuit_qpy(circuit: QuantumCircuit, path: str | Path) -> Path:
    """Persist a Qiskit QuantumCircuit in QPY binary format."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        qpy.dump(circuit, handle)
    return target


def load_circuit_qpy(path: str | Path) -> QuantumCircuit:
    """Reload a Qiskit QuantumCircuit from a QPY binary file."""
    target = Path(path)
    with target.open("rb") as handle:
        circuits = qpy.load(handle)
    if not circuits:
        raise ValueError(f"No circuit found in QPY file: {target.name}")
    return circuits[0]


# ---------------------------------------------------------------------------
# Circuit Canonicalization, Signature, Transpilation & Anatomy
# ---------------------------------------------------------------------------


def canonicalize_ga_circuit(
    qc: QuantumCircuit,
    *,
    num_qubits: int = NUM_QUBITS,
) -> QuantumCircuit:
    """Guarantee exact `num_qubits` distinct boundable parameters after qoop operators.

    Reuses `qoop.evolution.normalizer.by_num_rotation_gate` and `qoop.backend.utilities.compose_circuit`
    while safeguarding against parameter name collisions or degenerate gate counts.
    """
    rotation_names = {"rx", "ry", "rz"}
    norm_fn = qoop_normalizer.by_num_rotation_gate(num_qubits)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        work = qc.copy()
        work = norm_fn(work)

        # Rebuild cleanly so every rotation gate gets a unique parameter and exact count == num_qubits
        rot_indices = [
            idx for idx, inst in enumerate(work.data) if inst.operation.name in rotation_names
        ]
        if len(rot_indices) > num_qubits:
            div_fn = qoop_divider.by_num_rotation_gate(num_qubits)
            work, _ = div_fn(work)
            rot_indices = [
                idx for idx, inst in enumerate(work.data) if inst.operation.name in rotation_names
            ]

        if len(rot_indices) < num_qubits:
            # Append missing rotation gates on qubits with fewest existing rotations
            q_counts = [0] * num_qubits
            for idx in rot_indices:
                q_idx = work.find_bit(work.data[idx].qubits[0]).index
                q_counts[q_idx] += 1
            missing = num_qubits - len(rot_indices)
            extra_params = ParameterVector("eta_fix", missing)
            for m_i in range(missing):
                target_q = int(np.argmin(q_counts))
                work.rx(extra_params[m_i], target_q)
                q_counts[target_q] += 1

        # Re-assign clean unique ParameterVector("theta", num_qubits) via qoop compose_circuit
        # First ensure unique temporary parameters so len(work.parameters) == num_qubits
        rebuilt = QuantumCircuit(num_qubits)
        tmp_vec = ParameterVector("tmp_p", num_qubits)
        p_cursor = 0
        for inst in work.data:
            op = inst.operation
            q_idxs = [work.find_bit(q).index for q in inst.qubits]
            if op.name in rotation_names:
                if p_cursor >= num_qubits:
                    continue
                new_op = op.copy()
                new_op.params = [tmp_vec[p_cursor]]
                p_cursor += 1
                rebuilt.append(new_op, q_idxs)
            else:
                rebuilt.append(op.copy(), q_idxs)

        composed = qoop_utilities.compose_circuit([rebuilt])

    if composed.num_parameters != num_qubits:
        raise RuntimeError(
            f"Canonicalized circuit has {composed.num_parameters} parameters, expected {num_qubits}."
        )
    return composed


def circuit_canonical_signature(qc: QuantumCircuit) -> tuple[tuple[str, tuple[int, ...], int | None], ...]:
    """Build an exact structural signature (gate names, qubit indices, bound feature indices)."""
    param_to_idx = resolve_circuit_parameter_indices(qc, num_features=qc.num_qubits)
    sig: list[tuple[str, tuple[int, ...], int | None]] = []
    for inst in qc.data:
        name = inst.operation.name
        if name == "barrier":
            continue
        q_idxs = tuple(qc.find_bit(q).index for q in inst.qubits)
        if inst.operation.params:
            expr = inst.operation.params[0]
            if expr in param_to_idx:
                p_idx: int | None = int(param_to_idx[expr])
            else:
                p_idx = None
        else:
            p_idx = None
        sig.append((name, q_idxs, p_idx))
    return tuple(sig)


def transpile_and_measure_circuit(qc: QuantumCircuit) -> dict[str, int]:
    """Transpile to native ['rx', 'ry', 'rz', 'cx'] (opt=1, seed=42) and collect complexity metrics."""
    raw_ops = qc.count_ops()
    raw_depth = int(qc.depth())
    n_gates = int(len(qc.data))

    pm = _get_transpiler_pass_manager()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        t_circ = pm.run(qc)
    t_ops = t_circ.count_ops()

    native_rx = int(t_ops.get("rx", 0))
    native_ry = int(t_ops.get("ry", 0))
    native_rz = int(t_ops.get("rz", 0))
    native_cx = int(t_ops.get("cx", 0))
    native_1q = native_rx + native_ry + native_rz
    return {
        "raw_depth": raw_depth,
        "n_gates": n_gates,
        "raw_h": int(raw_ops.get("h", 0)),
        "raw_rx": int(raw_ops.get("rx", 0)),
        "raw_ry": int(raw_ops.get("ry", 0)),
        "raw_rz": int(raw_ops.get("rz", 0)),
        "raw_cx": int(raw_ops.get("cx", 0)),
        "transpiled_depth": int(t_circ.depth()),
        "transpiled_n_cx": native_cx,
        "native_rx": native_rx,
        "native_ry": native_ry,
        "native_rz": native_rz,
        "native_1q_gates": native_1q,
        "native_total_gates": native_1q + native_cx,
    }


def compute_circuit_anatomy(
    qc: QuantumCircuit,
    *,
    feature_names: Sequence[str] = SUSY_LOW_LEVEL_FEATURES,
) -> dict[str, Any]:
    """Compute raw/native gate counts and per-qubit (SUSY observable) gate participation."""
    metrics = transpile_and_measure_circuit(qc)
    n_q = int(qc.num_qubits)
    names = list(feature_names[:n_q])

    pm = _get_transpiler_pass_manager()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        t_circ = pm.run(qc)

    raw_rot_per_q = [0] * n_q
    raw_h_per_q = [0] * n_q
    raw_cx_per_q = [0] * n_q
    for inst in qc.data:
        gname = inst.operation.name
        q_idxs = [qc.find_bit(q).index for q in inst.qubits]
        if gname in {"rx", "ry", "rz"}:
            raw_rot_per_q[q_idxs[0]] += 1
        elif gname == "h":
            raw_h_per_q[q_idxs[0]] += 1
        elif gname == "cx":
            raw_cx_per_q[q_idxs[0]] += 1
            raw_cx_per_q[q_idxs[1]] += 1

    native_rot_per_q = [0] * n_q
    native_cx_per_q = [0] * n_q
    for inst in t_circ.data:
        gname = inst.operation.name
        q_idxs = [t_circ.find_bit(q).index for q in inst.qubits]
        if gname in {"rx", "ry", "rz"}:
            native_rot_per_q[q_idxs[0]] += 1
        elif gname == "cx":
            native_cx_per_q[q_idxs[0]] += 1
            native_cx_per_q[q_idxs[1]] += 1

    per_feature: dict[str, dict[str, int]] = {}
    for q in range(n_q):
        fname = names[q] if q < len(names) else f"qubit_{q}"
        per_feature[fname] = {
            "qubit_index": q,
            "raw_rotations": raw_rot_per_q[q],
            "raw_h": raw_h_per_q[q],
            "raw_cx_participation": raw_cx_per_q[q],
            "native_rotations": native_rot_per_q[q],
            "native_cx_participation": native_cx_per_q[q],
            "native_total_participation": native_rot_per_q[q] + native_cx_per_q[q],
        }

    return {
        **metrics,
        "per_feature": per_feature,
    }


# ---------------------------------------------------------------------------
# Exact Multi-Objective NSGA-II, External Archive & Exact 2D/3D Hypervolume
# ---------------------------------------------------------------------------


def fast_non_dominated_sort(objectives_min: np.ndarray) -> list[list[int]]:
    """Exact NSGA-II fast non-dominated sorting for arbitrary dimensionality (all minimized)."""
    arr = np.asarray(objectives_min, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D objective matrix (N, M), got shape {arr.shape}")
    n = arr.shape[0]
    if n == 0:
        return []

    dominated_sets: list[list[int]] = [[] for _ in range(n)]
    domination_counts = np.zeros(n, dtype=np.int64)
    fronts: list[list[int]] = [[]]

    for p in range(n):
        obj_p = arr[p]
        for q in range(n):
            if p == q:
                continue
            obj_q = arr[q]
            if np.all(obj_p <= obj_q) and np.any(obj_p < obj_q):
                dominated_sets[p].append(q)
            elif np.all(obj_q <= obj_p) and np.any(obj_q < obj_p):
                domination_counts[p] += 1
        if domination_counts[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: list[int] = []
        for p in fronts[i]:
            for q in dominated_sets[p]:
                domination_counts[q] -= 1
                if domination_counts[q] == 0:
                    next_front.append(q)
        if next_front:
            fronts.append(next_front)
        i += 1
    return fronts


def compute_crowding_distance(
    front_indices: Sequence[int],
    objectives_min: np.ndarray,
) -> dict[int, float]:
    """Exact NSGA-II crowding distance over a single Pareto front (all minimized)."""
    indices = list(front_indices)
    k = len(indices)
    if k == 0:
        return {}
    if k <= 2:
        return {idx: math.inf for idx in indices}

    arr = np.asarray(objectives_min, dtype=np.float64)
    n_obj = arr.shape[1]
    distances: dict[int, float] = {idx: 0.0 for idx in indices}

    for m in range(n_obj):
        ordered = sorted(indices, key=lambda idx: (float(arr[idx, m]), idx))
        min_val = float(arr[ordered[0], m])
        max_val = float(arr[ordered[-1], m])
        distances[ordered[0]] = math.inf
        distances[ordered[-1]] = math.inf
        span = max_val - min_val
        if span <= 1e-15:
            continue
        for pos in range(1, k - 1):
            idx = ordered[pos]
            if math.isinf(distances[idx]):
                continue
            prev_val = float(arr[ordered[pos - 1], m])
            next_val = float(arr[ordered[pos + 1], m])
            distances[idx] += (next_val - prev_val) / span

    return distances


@dataclass(frozen=True)
class CircuitEvalRecord:
    val_roc_auc: float
    val_accuracy: float
    transpiled_depth: int
    transpiled_n_cx: int
    raw_depth: int
    n_gates: int
    native_1q_gates: int
    signature: tuple[tuple[str, tuple[int, ...], int | None], ...]


def select_next_parents(
    evaluations: Sequence[CircuitEvalRecord],
    *,
    opt_mode: int,
    num_select: int,
) -> list[int]:
    """Select parent indices via elitist single-obj (0), 2D NSGA-II (1), or 3D NSGA-II (2)."""
    n = len(evaluations)
    if num_select <= 0 or n == 0:
        return []
    k = min(num_select, n)

    if opt_mode == 0:
        ranked = sorted(
            range(n),
            key=lambda i: (
                -evaluations[i].val_roc_auc,
                -evaluations[i].val_accuracy,
                evaluations[i].transpiled_depth,
                evaluations[i].transpiled_n_cx,
                i,
            ),
        )
        return ranked[:k]

    if opt_mode == 1:
        obj_min = np.array(
            [[-e.val_roc_auc, float(e.transpiled_depth)] for e in evaluations],
            dtype=np.float64,
        )
    elif opt_mode == 2:
        obj_min = np.array(
            [
                [-e.val_roc_auc, float(e.transpiled_depth), float(e.transpiled_n_cx)]
                for e in evaluations
            ],
            dtype=np.float64,
        )
    else:
        raise ValueError(f"Unsupported opt_mode={opt_mode!r}; expected 0, 1, or 2.")

    fronts = fast_non_dominated_sort(obj_min)
    selected: list[int] = []
    for front in fronts:
        if len(selected) + len(front) <= k:
            # Sort deterministically inside full accepted front
            crowd = compute_crowding_distance(front, obj_min)
            ordered = sorted(
                front,
                key=lambda i: (
                    -crowd[i],
                    -evaluations[i].val_roc_auc,
                    evaluations[i].transpiled_depth,
                    evaluations[i].transpiled_n_cx,
                    i,
                ),
            )
            selected.extend(ordered)
        else:
            remaining = k - len(selected)
            crowd = compute_crowding_distance(front, obj_min)
            ordered = sorted(
                front,
                key=lambda i: (
                    -crowd[i],
                    -evaluations[i].val_roc_auc,
                    evaluations[i].transpiled_depth,
                    evaluations[i].transpiled_n_cx,
                    i,
                ),
            )
            selected.extend(ordered[:remaining])
            break
    return selected


def normalize_objectives_for_hv(
    val_roc_auc: float,
    transpiled_depth: float,
    transpiled_n_cx: float,
) -> tuple[float, float, float]:
    """Map (val_roc_auc ↑, transpiled_depth ↓, transpiled_n_cx ↓) to [0, 1]^3 maximization box."""
    u_auc = (float(val_roc_auc) - HV_REF_BOUNDS["auc_min"]) / (
        HV_REF_BOUNDS["auc_max"] - HV_REF_BOUNDS["auc_min"]
    )
    u_depth = (HV_REF_BOUNDS["depth_max"] - float(transpiled_depth)) / (
        HV_REF_BOUNDS["depth_max"] - HV_REF_BOUNDS["depth_min"]
    )
    u_cx = (HV_REF_BOUNDS["cx_max"] - float(transpiled_n_cx)) / (
        HV_REF_BOUNDS["cx_max"] - HV_REF_BOUNDS["cx_min"]
    )
    return (
        float(min(1.0, max(0.0, u_auc))),
        float(min(1.0, max(0.0, u_depth))),
        float(min(1.0, max(0.0, u_cx))),
    )


def _hv_2d_unit_box(points_u1_u2: Sequence[tuple[float, float]]) -> float:
    """Exact 2D hypervolume of maximization points in [0, 1]^2 relative to origin (0, 0)."""
    valid = [(u1, u2) for u1, u2 in points_u1_u2 if u1 > 0.0 and u2 > 0.0]
    if not valid:
        return 0.0
    valid.sort(key=lambda pt: (pt[0], pt[1]), reverse=True)
    hv = 0.0
    max_u2 = 0.0
    for u1, u2 in valid:
        if u2 > max_u2:
            hv += u1 * (u2 - max_u2)
            max_u2 = u2
    return float(hv)


def compute_hypervolume_2d(points_auc_depth: Sequence[tuple[float, float]]) -> float:
    """Exact normalized 2D hypervolume over (val_roc_auc ↑, transpiled_depth ↓) in [0, 1]."""
    norm_pts = [
        normalize_objectives_for_hv(auc, depth, 0.0)[:2] for auc, depth in points_auc_depth
    ]
    return _hv_2d_unit_box(norm_pts)


def compute_hypervolume_3d(points_auc_depth_cx: Sequence[tuple[float, float, float]]) -> float:
    """Exact normalized 3D hypervolume over (val_roc_auc ↑, transpiled_depth ↓, transpiled_n_cx ↓)."""
    norm_pts = [
        normalize_objectives_for_hv(auc, depth, cx) for auc, depth, cx in points_auc_depth_cx
    ]
    valid = [(u1, u2, u3) for u1, u2, u3 in norm_pts if u1 > 0.0 and u2 > 0.0 and u3 > 0.0]
    if not valid:
        return 0.0

    # Exact dimension-sweep along the third axis u3
    z_levels = sorted({pt[2] for pt in valid})
    hv = 0.0
    prev_z = 0.0
    for z in z_levels:
        slab_height = z - prev_z
        if slab_height > 0.0:
            active_2d = [(u1, u2) for u1, u2, u3 in valid if u3 >= z]
            hv += slab_height * _hv_2d_unit_box(active_2d)
        prev_z = z
    return float(hv)


@dataclass
class ArchiveEntry:
    circuit: QuantumCircuit
    record: CircuitEvalRecord
    discovered_gen: int
    source_seed: int


class ParetoArchive:
    """External non-dominated archive preserving optimal circuits across generations.

    - `mode == "single_obj"` (opt_mode=0): elite archive preserving maximum `val_roc_auc`.
    - `mode == "pareto_2d"` (opt_mode=1): exact 2D non-dominated archive `(val_roc_auc ↑, transpiled_depth ↓)`.
    - `mode == "pareto_3d"` (opt_mode=2) and `"random_search"`: exact 3D non-dominated archive
      `(val_roc_auc ↑, transpiled_depth ↓, transpiled_n_cx ↓)`.
    """

    def __init__(self, mode: str) -> None:
        if mode not in {"single_obj", "pareto_2d", "pareto_3d", "random_search"}:
            raise ValueError(f"Unsupported archive mode: {mode!r}")
        self.mode = mode
        self.entries: list[ArchiveEntry] = []
        self._signatures: set[tuple[Any, ...]] = set()

    def update(
        self,
        circuit: QuantumCircuit,
        record: CircuitEvalRecord,
        *,
        generation: int,
        source_seed: int,
    ) -> bool:
        """Insert candidate if non-dominated (or improves elite in single_obj). Returns True if added."""
        if record.signature in self._signatures:
            return False

        if self.mode == "single_obj":
            if not self.entries:
                self.entries = [
                    ArchiveEntry(circuit.copy(), record, generation, source_seed)
                ]
                self._signatures = {record.signature}
                return True
            best = self.entries[0].record
            cand_key = (
                record.val_roc_auc,
                record.val_accuracy,
                -record.transpiled_depth,
                -record.transpiled_n_cx,
            )
            best_key = (
                best.val_roc_auc,
                best.val_accuracy,
                -best.transpiled_depth,
                -best.transpiled_n_cx,
            )
            if cand_key > best_key:
                self.entries = [
                    ArchiveEntry(circuit.copy(), record, generation, source_seed)
                ]
                self._signatures = {record.signature}
                return True
            return False

        cand_obj = self._obj_tuple(record)
        survivors: list[ArchiveEntry] = []
        for entry in self.entries:
            ex_obj = self._obj_tuple(entry.record)
            if self._dominates(ex_obj, cand_obj):
                return False
            # At identical objective coordinates, retain better tie-breaker (lower CNOT / higher acc)
            if ex_obj == cand_obj:
                if self._tie_key(entry.record) >= self._tie_key(record):
                    return False
                continue
            if not self._dominates(cand_obj, ex_obj):
                survivors.append(entry)

        survivors.append(ArchiveEntry(circuit.copy(), record, generation, source_seed))
        self.entries = survivors
        self._signatures = {e.record.signature for e in self.entries}
        return True

    def _obj_tuple(self, rec: CircuitEvalRecord) -> tuple[float, ...]:
        if self.mode == "pareto_2d":
            return (-rec.val_roc_auc, float(rec.transpiled_depth))
        return (-rec.val_roc_auc, float(rec.transpiled_depth), float(rec.transpiled_n_cx))

    @staticmethod
    def _tie_key(rec: CircuitEvalRecord) -> tuple[float, float, int]:
        return (rec.val_roc_auc, rec.val_accuracy, -rec.transpiled_n_cx)

    @staticmethod
    def _dominates(obj_a: tuple[float, ...], obj_b: tuple[float, ...]) -> bool:
        return all(a <= b for a, b in zip(obj_a, obj_b)) and any(
            a < b for a, b in zip(obj_a, obj_b)
        )

    def hypervolume_2d(self) -> float:
        return compute_hypervolume_2d(
            [(e.record.val_roc_auc, float(e.record.transpiled_depth)) for e in self.entries]
        )

    def hypervolume_3d(self) -> float:
        return compute_hypervolume_3d(
            [
                (
                    e.record.val_roc_auc,
                    float(e.record.transpiled_depth),
                    float(e.record.transpiled_n_cx),
                )
                for e in self.entries
            ]
        )

    def best_entry(self) -> ArchiveEntry:
        if not self.entries:
            raise RuntimeError("Archive is empty.")
        return max(
            self.entries,
            key=lambda e: (
                e.record.val_roc_auc,
                e.record.val_accuracy,
                -e.record.transpiled_depth,
                -e.record.transpiled_n_cx,
            ),
        )


def filter_non_dominated_entries(
    entries: Sequence[ArchiveEntry],
    *,
    dim: int,
) -> list[ArchiveEntry]:
    """Filter a pooled list of ArchiveEntry objects to unique non-dominated solutions (2D or 3D)."""
    mode = "pareto_2d" if dim == 2 else "pareto_3d"
    arch = ParetoArchive(mode=mode)
    for entry in entries:
        arch.update(
            entry.circuit,
            entry.record,
            generation=entry.discovered_gen,
            source_seed=entry.source_seed,
        )
    return sorted(
        arch.entries,
        key=lambda e: (
            -e.record.val_roc_auc,
            e.record.transpiled_depth,
            e.record.transpiled_n_cx,
        ),
    )


def select_pareto_knee(entries: Sequence[ArchiveEntry], *, dim: int) -> ArchiveEntry:
    """Select the Pareto knee point closest to the front utopia in normalized coordinates."""
    if not entries:
        raise ValueError("Cannot select knee from empty Pareto front.")
    if len(entries) == 1:
        return entries[0]

    aucs = np.array([e.record.val_roc_auc for e in entries], dtype=np.float64)
    depths = np.array([float(e.record.transpiled_depth) for e in entries], dtype=np.float64)
    cxs = np.array([float(e.record.transpiled_n_cx) for e in entries], dtype=np.float64)

    def _norm_max(arr: np.ndarray) -> np.ndarray:
        span = float(np.max(arr) - np.min(arr))
        return (arr - float(np.min(arr))) / span if span > 1e-12 else np.ones_like(arr)

    def _norm_min(arr: np.ndarray) -> np.ndarray:
        span = float(np.max(arr) - np.min(arr))
        return (float(np.max(arr)) - arr) / span if span > 1e-12 else np.ones_like(arr)

    u_auc = _norm_max(aucs)
    u_depth = _norm_min(depths)
    if dim == 2:
        dist2 = (1.0 - u_auc) ** 2 + (1.0 - u_depth) ** 2
    else:
        u_cx = _norm_min(cxs)
        dist2 = (1.0 - u_auc) ** 2 + (1.0 - u_depth) ** 2 + (1.0 - u_cx) ** 2

    best_idx = min(
        range(len(entries)),
        key=lambda i: (
            float(dist2[i]),
            -entries[i].record.val_roc_auc,
            entries[i].record.transpiled_depth,
            entries[i].record.transpiled_n_cx,
        ),
    )
    return entries[best_idx]


# ---------------------------------------------------------------------------
# Leak-Free Internal GA Splits & Circuit Evaluation
# ---------------------------------------------------------------------------


def draw_ga_internal_split(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    *,
    n_train: int,
    n_val: int,
    seed: int,
    encoder_name: str = DEFAULT_ENCODER,
) -> dict[str, Any]:
    """Draw strictly disjoint stratified GA-train / GA-val split and fit scaler ONLY on GA-train."""
    if n_train + n_val > len(y_pool):
        raise ValueError(
            f"Requested GA split (n_train={n_train} + n_val={n_val}) exceeds pool size {len(y_pool)}."
        )
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=int(n_train),
        test_size=int(n_val),
        random_state=int(seed),
    )
    train_idx, val_idx = next(splitter.split(X_pool, y_pool))
    X_tr_raw = X_pool[train_idx].copy()
    y_tr = y_pool[train_idx].copy()
    X_va_raw = X_pool[val_idx].copy()
    y_va = y_pool[val_idx].copy()

    scaler = make_angular_scaler(encoder_name, seed=int(seed))
    X_tr_ang = scaler.fit_transform(X_tr_raw)
    X_va_ang = scaler.transform(X_va_raw)
    return {
        "X_tr_ang": X_tr_ang,
        "y_tr": y_tr,
        "X_va_ang": X_va_ang,
        "y_va": y_va,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "scaler": scaler,
    }


def evaluate_ga_circuit(
    qc: QuantumCircuit,
    X_tr_ang: np.ndarray,
    y_tr: np.ndarray,
    X_va_ang: np.ndarray,
    y_va: np.ndarray,
    *,
    kernel: str,
    pqk_gamma: float = 1.0,
    c_value: float = 1.0,
    cache: dict[tuple[Any, ...], CircuitEvalRecord] | None = None,
) -> tuple[CircuitEvalRecord, bool]:
    """Evaluate a GA candidate circuit on (GA-train, GA-val) with optional exact signature cache."""
    sig = circuit_canonical_signature(qc)
    if cache is not None and sig in cache:
        return cache[sig], True

    engine = VectorizedStatevectorEngine(qc, batch_size=512)
    psi_tr = engine.simulate_statevectors(X_tr_ang)
    psi_va = engine.simulate_statevectors(X_va_ang)

    if kernel == "fqk":
        K_tr = compute_fqk_kernel(psi_tr, psi_tr)
        K_va = compute_fqk_kernel(psi_va, psi_tr)
    elif kernel == "pqk":
        R_tr = engine.statevectors_to_1rdm_pauli(psi_tr)
        R_va = engine.statevectors_to_1rdm_pauli(psi_va)
        K_tr = compute_pqk_kernel(R_tr, R_tr, gamma=float(pqk_gamma))
        K_va = compute_pqk_kernel(R_va, R_tr, gamma=float(pqk_gamma))
    else:
        raise ValueError(f"Unsupported kernel {kernel!r}; expected 'fqk' or 'pqk'.")

    svc = SVC(kernel="precomputed", C=float(c_value))
    svc.fit(K_tr, y_tr)
    scores = svc.decision_function(K_va)
    preds = svc.predict(K_va)
    val_auc = float(roc_auc_score(y_va, scores))
    val_acc = float(accuracy_score(y_va, preds))

    cx_stats = transpile_and_measure_circuit(qc)
    rec = CircuitEvalRecord(
        val_roc_auc=val_auc,
        val_accuracy=val_acc,
        transpiled_depth=int(cx_stats["transpiled_depth"]),
        transpiled_n_cx=int(cx_stats["transpiled_n_cx"]),
        raw_depth=int(cx_stats["raw_depth"]),
        n_gates=int(cx_stats["n_gates"]),
        native_1q_gates=int(cx_stats["native_1q_gates"]),
        signature=sig,
    )
    if cache is not None:
        cache[sig] = rec
    return rec, False


def _evaluate_ga_circuit_both_kernels_timed(
    qc: QuantumCircuit,
    X_tr_ang: np.ndarray,
    y_tr: np.ndarray,
    X_va_ang: np.ndarray,
    y_va: np.ndarray,
    *,
    pqk_gamma: float = 1.0,
    c_value: float = 1.0,
    cache_fqk: dict[tuple[Any, ...], CircuitEvalRecord] | None = None,
    cache_pqk: dict[tuple[Any, ...], CircuitEvalRecord] | None = None,
) -> tuple[CircuitEvalRecord, CircuitEvalRecord, dict[str, Any]]:
    """Evaluate a circuit for both FQK and PQK with per-stage timing breakdown."""
    t0_shared = time.perf_counter()
    sig = circuit_canonical_signature(qc)
    hit_f = cache_fqk is not None and sig in cache_fqk
    hit_p = cache_pqk is not None and sig in cache_pqk
    if hit_f and hit_p:
        shared_s = time.perf_counter() - t0_shared
        return (
            cache_fqk[sig],  # type: ignore[index]
            cache_pqk[sig],  # type: ignore[index]
            {
                "shared_s": float(shared_s),
                "fqk_s": 0.0,
                "pqk_s": 0.0,
                "hit_f": True,
                "hit_p": True,
            },
        )

    engine = VectorizedStatevectorEngine(qc, batch_size=512)
    psi_tr = engine.simulate_statevectors(X_tr_ang)
    psi_va = engine.simulate_statevectors(X_va_ang)
    cx_stats = transpile_and_measure_circuit(qc)
    shared_s = time.perf_counter() - t0_shared

    # FQK
    t0_f = time.perf_counter()
    if hit_f:
        rec_f = cache_fqk[sig]  # type: ignore[index]
    else:
        K_tr_f = compute_fqk_kernel(psi_tr, psi_tr)
        K_va_f = compute_fqk_kernel(psi_va, psi_tr)
        svc_f = SVC(kernel="precomputed", C=float(c_value))
        svc_f.fit(K_tr_f, y_tr)
        rec_f = CircuitEvalRecord(
            val_roc_auc=float(roc_auc_score(y_va, svc_f.decision_function(K_va_f))),
            val_accuracy=float(accuracy_score(y_va, svc_f.predict(K_va_f))),
            transpiled_depth=int(cx_stats["transpiled_depth"]),
            transpiled_n_cx=int(cx_stats["transpiled_n_cx"]),
            raw_depth=int(cx_stats["raw_depth"]),
            n_gates=int(cx_stats["n_gates"]),
            native_1q_gates=int(cx_stats["native_1q_gates"]),
            signature=sig,
        )
        if cache_fqk is not None:
            cache_fqk[sig] = rec_f
    fqk_s = time.perf_counter() - t0_f

    # PQK
    t0_p = time.perf_counter()
    if hit_p:
        rec_p = cache_pqk[sig]  # type: ignore[index]
    else:
        R_tr = engine.statevectors_to_1rdm_pauli(psi_tr)
        R_va = engine.statevectors_to_1rdm_pauli(psi_va)
        K_tr_p = compute_pqk_kernel(R_tr, R_tr, gamma=float(pqk_gamma))
        K_va_p = compute_pqk_kernel(R_va, R_tr, gamma=float(pqk_gamma))
        svc_p = SVC(kernel="precomputed", C=float(c_value))
        svc_p.fit(K_tr_p, y_tr)
        rec_p = CircuitEvalRecord(
            val_roc_auc=float(roc_auc_score(y_va, svc_p.decision_function(K_va_p))),
            val_accuracy=float(accuracy_score(y_va, svc_p.predict(K_va_p))),
            transpiled_depth=int(cx_stats["transpiled_depth"]),
            transpiled_n_cx=int(cx_stats["transpiled_n_cx"]),
            raw_depth=int(cx_stats["raw_depth"]),
            n_gates=int(cx_stats["n_gates"]),
            native_1q_gates=int(cx_stats["native_1q_gates"]),
            signature=sig,
        )
        if cache_pqk is not None:
            cache_pqk[sig] = rec_p
    pqk_s = time.perf_counter() - t0_p

    return (
        rec_f,
        rec_p,
        {
            "shared_s": float(shared_s),
            "fqk_s": float(fqk_s),
            "pqk_s": float(pqk_s),
            "hit_f": bool(hit_f),
            "hit_p": bool(hit_p),
        },
    )


def evaluate_ga_circuit_both_kernels(
    qc: QuantumCircuit,
    X_tr_ang: np.ndarray,
    y_tr: np.ndarray,
    X_va_ang: np.ndarray,
    y_va: np.ndarray,
    *,
    pqk_gamma: float = 1.0,
    c_value: float = 1.0,
    cache_fqk: dict[tuple[Any, ...], CircuitEvalRecord] | None = None,
    cache_pqk: dict[tuple[Any, ...], CircuitEvalRecord] | None = None,
) -> tuple[CircuitEvalRecord, CircuitEvalRecord]:
    """Evaluate a circuit for both FQK and PQK sharing exact statevectors and transpilation."""
    rec_f, rec_p, _ = _evaluate_ga_circuit_both_kernels_timed(
        qc,
        X_tr_ang,
        y_tr,
        X_va_ang,
        y_va,
        pqk_gamma=pqk_gamma,
        c_value=c_value,
        cache_fqk=cache_fqk,
        cache_pqk=cache_pqk,
    )
    return rec_f, rec_p


# ---------------------------------------------------------------------------
# Single-Run Deterministic GA Engine & Matched Random Search
# ---------------------------------------------------------------------------


def _snapshot_generation_indices(num_generations: int) -> list[int]:
    """Select up to 4 key 1-based generation indices for Pareto front evolution plotting."""
    if num_generations <= 4:
        return list(range(1, num_generations + 1))
    candidates = [
        1,
        max(2, num_generations // 4),
        max(3, (2 * num_generations) // 3),
        num_generations,
    ]
    return sorted(set(candidates))


def run_single_ga_evolution(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    *,
    kernel: str,
    opt_mode: int,
    seed: int,
    encoder_name: str = DEFAULT_ENCODER,
    num_qubits: int = NUM_QUBITS,
    population_size: int = DEFAULT_POPULATION_SIZE,
    num_generations: int = DEFAULT_NUM_GENERATIONS,
    init_depth: int = DEFAULT_INIT_DEPTH,
    init_cnot: int = DEFAULT_INIT_CNOT,
    prob_mutate: float = DEFAULT_PROB_MUTATE,
    n_ga_train: int = 400,
    n_ga_val: int = 200,
    pqk_gamma: float = 1.0,
) -> dict[str, Any]:
    """Run one deterministic GA-QSVM evolution (early stopping DISABLED)."""
    if population_size < 4 or population_size % 4 != 0:
        raise ValueError(
            f"population_size must be >= 4 and divisible by 4, got {population_size}."
        )
    if num_generations < 1:
        raise ValueError(f"num_generations must be >= 1, got {num_generations}.")
    if opt_mode not in OPT_MODE_NAMES:
        raise ValueError(f"Unsupported opt_mode={opt_mode!r}; valid: {tuple(OPT_MODE_NAMES)}")

    t0 = time.perf_counter()
    mode_name = OPT_MODE_NAMES[opt_mode]
    split = draw_ga_internal_split(
        X_pool,
        y_pool,
        n_train=n_ga_train,
        n_val=n_ga_val,
        seed=seed,
        encoder_name=encoder_name,
    )
    X_tr_ang, y_tr = split["X_tr_ang"], split["y_tr"]
    X_va_ang, y_va = split["X_va_ang"], split["y_va"]

    # Deterministic seeding shared across modes for the same seed so gen-1 initial population is identical
    run_rng_seed = int(seed) * 1000
    random.seed(run_rng_seed)
    np.random.seed(run_rng_seed)

    meta = MetadataSynthesis(
        num_qubits=num_qubits,
        depth=init_depth,
        num_cnot=init_cnot,
        num_circuit=population_size,
        num_generation=num_generations,
        prob_mutate=prob_mutate,
    )
    norm_fn = qoop_normalizer.by_num_rotation_gate(num_qubits)
    mut_fn = qoop_mutate.bitflip_mutate_with_normalizer(
        qoop_constant.operations_with_rotations,
        norm_fn,
        prob_mutate=prob_mutate,
    )

    population: list[QuantumCircuit] = [
        canonicalize_ga_circuit(
            qoop_generator.by_num_rotations_and_cnot(meta),
            num_qubits=num_qubits,
        )
        for _ in range(population_size)
    ]

    cache: dict[tuple[Any, ...], CircuitEvalRecord] = {}
    archive = ParetoArchive(mode=mode_name)
    history_rows: list[dict[str, Any]] = []
    snapshot_gens = set(_snapshot_generation_indices(num_generations))
    population_snapshots: dict[int, list[tuple[float, int, int]]] = {}
    cache_hits = 0
    cache_misses = 0

    for gen in range(1, num_generations + 1):
        t_gen0 = time.perf_counter()
        evals: list[CircuitEvalRecord] = []
        for qc in population:
            rec, was_hit = evaluate_ga_circuit(
                qc,
                X_tr_ang,
                y_tr,
                X_va_ang,
                y_va,
                kernel=kernel,
                pqk_gamma=pqk_gamma,
                c_value=1.0,
                cache=cache,
            )
            if was_hit:
                cache_hits += 1
            else:
                cache_misses += 1
            evals.append(rec)
            archive.update(qc, rec, generation=gen, source_seed=seed)

        aucs = [e.val_roc_auc for e in evals]
        accs = [e.val_accuracy for e in evals]
        t_depths = [e.transpiled_depth for e in evals]
        r_depths = [e.raw_depth for e in evals]
        t_cxs = [e.transpiled_n_cx for e in evals]
        elite = archive.best_entry().record

        if gen in snapshot_gens:
            population_snapshots[gen] = [
                (e.val_roc_auc, e.transpiled_depth, e.transpiled_n_cx) for e in evals
            ]

        if gen < num_generations:
            half = population_size // 2
            parent_indices = select_next_parents(evals, opt_mode=opt_mode, num_select=half)
            surviving_parents = [population[idx].copy() for idx in parent_indices]

            # Shuffle mating order for recombination diversity while preserving surviving elites
            mating_order = list(range(half))
            random.shuffle(mating_order)
            offspring: list[QuantumCircuit] = []
            for pair_i in range(0, half, 2):
                p1 = surviving_parents[mating_order[pair_i]]
                p2 = surviving_parents[mating_order[pair_i + 1]]
                cut_k = random.randint(1, max(1, num_qubits - 1))
                cx_fn = qoop_crossover.onepoint(
                    qoop_divider.by_num_rotation_gate(cut_k),
                    norm_fn,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    child1, child2 = cx_fn(p1.copy(), p2.copy())
                    child1 = mut_fn(child1.copy())
                    child2 = mut_fn(child2.copy())
                offspring.append(canonicalize_ga_circuit(child1, num_qubits=num_qubits))
                offspring.append(canonicalize_ga_circuit(child2, num_qubits=num_qubits))

            population = surviving_parents + offspring

        gen_time_s = time.perf_counter() - t_gen0
        total_evals_so_far = cache_hits + cache_misses
        hit_rate_so_far = (
            float(cache_hits / total_evals_so_far) if total_evals_so_far > 0 else 0.0
        )
        history_rows.append(
            {
                "kernel": kernel,
                "opt_mode": int(opt_mode),
                "mode_name": mode_name,
                "seed": int(seed),
                "generation": int(gen),
                "evaluations": int(gen * population_size),
                "best_val_roc_auc": float(elite.val_roc_auc),
                "pop_best_val_roc_auc": float(np.max(aucs)),
                "mean_val_roc_auc": float(np.mean(aucs)),
                "best_val_accuracy": float(elite.val_accuracy),
                "pop_best_val_accuracy": float(np.max(accs)),
                "hypervolume_2d": float(archive.hypervolume_2d()),
                "hypervolume_3d": float(archive.hypervolume_3d()),
                "archive_size": int(len(archive.entries)),
                "mean_transpiled_depth": float(np.mean(t_depths)),
                "min_transpiled_depth": int(np.min(t_depths)),
                "elite_transpiled_depth": int(elite.transpiled_depth),
                "mean_raw_depth": float(np.mean(r_depths)),
                "mean_transpiled_n_cx": float(np.mean(t_cxs)),
                "elite_transpiled_n_cx": int(elite.transpiled_n_cx),
                "cache_hits": int(cache_hits),
                "cache_misses": int(cache_misses),
                "n_unique_evaluated": int(len(cache)),
                "cache_hit_rate": hit_rate_so_far,
                "generation_time_s": float(gen_time_s),
            }
        )

    elapsed_s = time.perf_counter() - t0
    evolution_time_s = float(elapsed_s)
    mean_generation_time_s = float(evolution_time_s / num_generations)
    total_evals = cache_hits + cache_misses
    n_unique_evaluated = int(len(cache))
    cache_hit_rate = float(cache_hits / total_evals) if total_evals > 0 else 0.0
    for row in history_rows:
        row["evolution_time_s"] = evolution_time_s
        row["mean_generation_time_s"] = mean_generation_time_s

    serialized_archive = [
        {
            "qpy_bytes": circuit_to_qpy_bytes(e.circuit),
            "val_roc_auc": float(e.record.val_roc_auc),
            "val_accuracy": float(e.record.val_accuracy),
            "transpiled_depth": int(e.record.transpiled_depth),
            "transpiled_n_cx": int(e.record.transpiled_n_cx),
            "raw_depth": int(e.record.raw_depth),
            "n_gates": int(e.record.n_gates),
            "native_1q_gates": int(e.record.native_1q_gates),
            "discovered_gen": int(e.discovered_gen),
            "source_seed": int(e.source_seed),
        }
        for e in archive.entries
    ]
    return {
        "kernel": kernel,
        "opt_mode": int(opt_mode),
        "mode_name": mode_name,
        "seed": int(seed),
        "elapsed_s": evolution_time_s,
        "evolution_time_s": evolution_time_s,
        "mean_generation_time_s": mean_generation_time_s,
        "cache_hits": int(cache_hits),
        "cache_misses": int(cache_misses),
        "n_unique_evaluated": n_unique_evaluated,
        "cache_hit_rate": cache_hit_rate,
        "history_rows": history_rows,
        "population_snapshots": population_snapshots,
        "archive": serialized_archive,
    }


def run_single_random_search(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    *,
    seed: int,
    encoder_name: str = DEFAULT_ENCODER,
    num_qubits: int = NUM_QUBITS,
    population_size: int = DEFAULT_POPULATION_SIZE,
    num_generations: int = DEFAULT_NUM_GENERATIONS,
    init_depth: int = DEFAULT_INIT_DEPTH,
    init_cnot: int = DEFAULT_INIT_CNOT,
    n_ga_train: int = 400,
    n_ga_val: int = 200,
    pqk_gamma: float = 1.0,
) -> dict[str, Any]:
    """Matched-budget random search ablation (population_size * num_generations) for both kernels."""
    t0 = time.perf_counter()
    t0_split = time.perf_counter()
    split = draw_ga_internal_split(
        X_pool,
        y_pool,
        n_train=n_ga_train,
        n_val=n_ga_val,
        seed=seed,
        encoder_name=encoder_name,
    )
    split_time_s = time.perf_counter() - t0_split
    X_tr_ang, y_tr = split["X_tr_ang"], split["y_tr"]
    X_va_ang, y_va = split["X_va_ang"], split["y_va"]

    run_rng_seed = int(seed) * 1000
    random.seed(run_rng_seed)
    np.random.seed(run_rng_seed)

    meta = MetadataSynthesis(
        num_qubits=num_qubits,
        depth=init_depth,
        num_cnot=init_cnot,
        num_circuit=population_size,
        num_generation=num_generations,
        prob_mutate=DEFAULT_PROB_MUTATE,
    )

    cache_f: dict[tuple[Any, ...], CircuitEvalRecord] = {}
    cache_p: dict[tuple[Any, ...], CircuitEvalRecord] = {}
    arch_f = ParetoArchive(mode="random_search")
    arch_p = ParetoArchive(mode="random_search")

    gen_overhead_total_s = 0.0
    shared_eval_total_s = 0.0
    fqk_eval_total_s = 0.0
    pqk_eval_total_s = 0.0
    hits_f = 0
    misses_f = 0
    hits_p = 0
    misses_p = 0

    history_rows: list[dict[str, Any]] = []
    for gen in range(1, num_generations + 1):
        gen_circuit_s = 0.0
        gen_shared_s = 0.0
        gen_fqk_s = 0.0
        gen_pqk_s = 0.0
        batch_f: list[CircuitEvalRecord] = []
        batch_p: list[CircuitEvalRecord] = []
        for _ in range(population_size):
            t_c0 = time.perf_counter()
            qc = canonicalize_ga_circuit(
                qoop_generator.by_num_rotations_and_cnot(meta),
                num_qubits=num_qubits,
            )
            gen_circuit_s += time.perf_counter() - t_c0

            rec_f, rec_p, tinfo = _evaluate_ga_circuit_both_kernels_timed(
                qc,
                X_tr_ang,
                y_tr,
                X_va_ang,
                y_va,
                pqk_gamma=pqk_gamma,
                c_value=1.0,
                cache_fqk=cache_f,
                cache_pqk=cache_p,
            )
            gen_shared_s += tinfo["shared_s"]
            gen_fqk_s += tinfo["fqk_s"]
            gen_pqk_s += tinfo["pqk_s"]
            if tinfo["hit_f"]:
                hits_f += 1
            else:
                misses_f += 1
            if tinfo["hit_p"]:
                hits_p += 1
            else:
                misses_p += 1

            batch_f.append(rec_f)
            batch_p.append(rec_p)

            t_af0 = time.perf_counter()
            arch_f.update(qc, rec_f, generation=gen, source_seed=seed)
            gen_fqk_s += time.perf_counter() - t_af0

            t_ap0 = time.perf_counter()
            arch_p.update(qc, rec_p, generation=gen, source_seed=seed)
            gen_pqk_s += time.perf_counter() - t_ap0

        gen_overhead_total_s += gen_circuit_s
        shared_eval_total_s += gen_shared_s
        fqk_eval_total_s += gen_fqk_s
        pqk_eval_total_s += gen_pqk_s

        evals_so_far = int(gen * population_size)
        for kname, batch_recs, arch, k_hits, k_misses, k_cache, k_gen_s in (
            (
                "fqk",
                batch_f,
                arch_f,
                hits_f,
                misses_f,
                cache_f,
                gen_circuit_s + gen_shared_s + gen_fqk_s,
            ),
            (
                "pqk",
                batch_p,
                arch_p,
                hits_p,
                misses_p,
                cache_p,
                gen_circuit_s + gen_shared_s + gen_pqk_s,
            ),
        ):
            aucs = [e.val_roc_auc for e in batch_recs]
            accs = [e.val_accuracy for e in batch_recs]
            t_depths = [e.transpiled_depth for e in batch_recs]
            r_depths = [e.raw_depth for e in batch_recs]
            t_cxs = [e.transpiled_n_cx for e in batch_recs]
            elite = arch.best_entry().record
            k_hit_rate = float(k_hits / evals_so_far) if evals_so_far > 0 else 0.0
            history_rows.append(
                {
                    "kernel": kname,
                    "opt_mode": -1,
                    "mode_name": "random_search",
                    "seed": int(seed),
                    "generation": int(gen),
                    "evaluations": evals_so_far,
                    "best_val_roc_auc": float(elite.val_roc_auc),
                    "pop_best_val_roc_auc": float(np.max(aucs)),
                    "mean_val_roc_auc": float(np.mean(aucs)),
                    "best_val_accuracy": float(elite.val_accuracy),
                    "pop_best_val_accuracy": float(np.max(accs)),
                    "hypervolume_2d": float(arch.hypervolume_2d()),
                    "hypervolume_3d": float(arch.hypervolume_3d()),
                    "archive_size": int(len(arch.entries)),
                    "mean_transpiled_depth": float(np.mean(t_depths)),
                    "min_transpiled_depth": int(np.min(t_depths)),
                    "elite_transpiled_depth": int(elite.transpiled_depth),
                    "mean_raw_depth": float(np.mean(r_depths)),
                    "mean_transpiled_n_cx": float(np.mean(t_cxs)),
                    "elite_transpiled_n_cx": int(elite.transpiled_n_cx),
                    "cache_hits": int(k_hits),
                    "cache_misses": int(k_misses),
                    "n_unique_evaluated": int(len(k_cache)),
                    "cache_hit_rate": k_hit_rate,
                    "generation_time_s": float(k_gen_s),
                }
            )

    worker_elapsed_s = float(time.perf_counter() - t0)
    fqk_evolution_time_s = float(
        split_time_s + gen_overhead_total_s + shared_eval_total_s + fqk_eval_total_s
    )
    pqk_evolution_time_s = float(
        split_time_s + gen_overhead_total_s + shared_eval_total_s + pqk_eval_total_s
    )
    evo_time_by_kernel = {
        "fqk": fqk_evolution_time_s,
        "pqk": pqk_evolution_time_s,
    }
    mean_gen_time_by_kernel = {
        "fqk": float(fqk_evolution_time_s / num_generations),
        "pqk": float(pqk_evolution_time_s / num_generations),
    }
    for row in history_rows:
        k = str(row["kernel"])
        row["evolution_time_s"] = evo_time_by_kernel[k]
        row["mean_generation_time_s"] = mean_gen_time_by_kernel[k]

    total_evals = int(num_generations * population_size)
    cache_stats_by_kernel = {
        "fqk": {
            "cache_hits": int(hits_f),
            "cache_misses": int(misses_f),
            "n_unique_evaluated": int(len(cache_f)),
            "cache_hit_rate": float(hits_f / total_evals) if total_evals > 0 else 0.0,
        },
        "pqk": {
            "cache_hits": int(hits_p),
            "cache_misses": int(misses_p),
            "n_unique_evaluated": int(len(cache_p)),
            "cache_hit_rate": float(hits_p / total_evals) if total_evals > 0 else 0.0,
        },
    }

    def _serialize(arch: ParetoArchive) -> list[dict[str, Any]]:
        return [
            {
                "qpy_bytes": circuit_to_qpy_bytes(e.circuit),
                "val_roc_auc": float(e.record.val_roc_auc),
                "val_accuracy": float(e.record.val_accuracy),
                "transpiled_depth": int(e.record.transpiled_depth),
                "transpiled_n_cx": int(e.record.transpiled_n_cx),
                "raw_depth": int(e.record.raw_depth),
                "n_gates": int(e.record.n_gates),
                "native_1q_gates": int(e.record.native_1q_gates),
                "discovered_gen": int(e.discovered_gen),
                "source_seed": int(e.source_seed),
            }
            for e in arch.entries
        ]

    return {
        "seed": int(seed),
        "elapsed_s": worker_elapsed_s,
        "evolution_time_s_by_kernel": evo_time_by_kernel,
        "mean_generation_time_s_by_kernel": mean_gen_time_by_kernel,
        "cache_stats_by_kernel": cache_stats_by_kernel,
        "history_rows": history_rows,
        "archives": {
            "fqk": _serialize(arch_f),
            "pqk": _serialize(arch_p),
        },
    }


# ---------------------------------------------------------------------------
# Fair Holdout Evaluator for Frozen Arbitrary Circuits
# ---------------------------------------------------------------------------


def evaluate_frozen_circuit_on_split(
    circuit: QuantumCircuit,
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    *,
    kernel: str,
    encoder_name: str,
    seed: int,
    c_grid: Sequence[float],
    pqk_gamma_grid: Sequence[str | float],
    cv_folds: int = 5,
    return_predictions: bool = False,
) -> dict[str, Any]:
    """Leak-free internal CV tuning, refit, sigmoid calibration, and holdout evaluation."""
    engine = VectorizedStatevectorEngine(circuit, batch_size=512)
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=int(seed))

    if kernel == "fqk":
        cv_scores_f: dict[float, list[float]] = {float(c): [] for c in c_grid}
        for tr_idx, va_idx in skf.split(X_train_raw, y_train):
            scaler_fold = make_angular_scaler(encoder_name, seed=int(seed))
            X_tr_ang = scaler_fold.fit_transform(X_train_raw[tr_idx])
            X_va_ang = scaler_fold.transform(X_train_raw[va_idx])
            psi_tr_f = engine.simulate_statevectors(X_tr_ang)
            psi_va_f = engine.simulate_statevectors(X_va_ang)
            K_tr_f = compute_fqk_kernel(psi_tr_f, psi_tr_f)
            K_va_f = compute_fqk_kernel(psi_va_f, psi_tr_f)
            for c_val in c_grid:
                svc = SVC(kernel="precomputed", C=float(c_val))
                svc.fit(K_tr_f, y_train[tr_idx])
                cv_scores_f[float(c_val)].append(
                    float(roc_auc_score(y_train[va_idx], svc.decision_function(K_va_f)))
                )

        best_c = max(cv_scores_f.keys(), key=lambda c_val: float(np.mean(cv_scores_f[c_val])))
        best_cv = float(np.mean(cv_scores_f[best_c]))

        scaler_full = make_angular_scaler(encoder_name, seed=int(seed))
        X_train_ang = scaler_full.fit_transform(X_train_raw)
        X_test_ang = scaler_full.transform(X_test_raw)

        t0_sv = time.perf_counter()
        psi_train = engine.simulate_statevectors(X_train_ang)
        psi_test = engine.simulate_statevectors(X_test_ang)
        sv_time = time.perf_counter() - t0_sv

        t0_k = time.perf_counter()
        K_train = compute_fqk_kernel(psi_train, psi_train)
        K_test = compute_fqk_kernel(psi_test, psi_train)
        k_time = time.perf_counter() - t0_k

        t0_fit = time.perf_counter()
        svc_final = SVC(kernel="precomputed", C=best_c)
        svc_final.fit(K_train, y_train)
        fit_time = time.perf_counter() - t0_fit

        t0_pred = time.perf_counter()
        dec = svc_final.decision_function(K_test)
        pred = svc_final.predict(K_test)
        pred_time = time.perf_counter() - t0_pred

        cal_cv = min(5, max(2, int(np.min(np.bincount(y_train)))))
        psi_tr_ri = np.hstack([psi_train.real, psi_train.imag])
        psi_te_ri = np.hstack([psi_test.real, psi_test.imag])
        cal = CalibratedClassifierCV(
            _StatevectorFQKClassifier(C=best_c),
            method="sigmoid",
            cv=cal_cv,
        )
        cal.fit(psi_tr_ri, y_train)
        probs = cal.predict_proba(psi_te_ri)[:, 1]

        metrics = _compute_classification_metrics(
            y_test,
            pred,
            dec,
            probs,
            n_support_vectors=int(np.sum(svc_final.n_support_)),
            n_train=len(y_train),
            statevector_time_s=sv_time,
            kernel_time_s=k_time,
            fit_time_s=fit_time,
            predict_time_s=pred_time,
        )
        metrics.update(
            {
                "cv_roc_auc": best_cv,
                "best_C": float(best_c),
                "best_gamma": "none",
                "best_gamma_numeric": math.nan,
            }
        )
        if return_predictions:
            metrics["y_pred"] = pred
            metrics["decision_scores"] = dec
        return metrics

    if kernel == "pqk":
        cv_scores_p: dict[tuple[float, str | float], list[float]] = {
            (float(c), g): [] for c in c_grid for g in pqk_gamma_grid
        }
        for tr_idx, va_idx in skf.split(X_train_raw, y_train):
            scaler_fold = make_angular_scaler(encoder_name, seed=int(seed))
            X_tr_ang = scaler_fold.fit_transform(X_train_raw[tr_idx])
            X_va_ang = scaler_fold.transform(X_train_raw[va_idx])
            psi_tr_f = engine.simulate_statevectors(X_tr_ang)
            psi_va_f = engine.simulate_statevectors(X_va_ang)
            R_tr_f = engine.statevectors_to_1rdm_pauli(psi_tr_f)
            R_va_f = engine.statevectors_to_1rdm_pauli(psi_va_f)
            D2_tr_f = cdist(R_tr_f, R_tr_f, metric="sqeuclidean")
            D2_va_f = cdist(R_va_f, R_tr_f, metric="sqeuclidean")
            for g_spec in pqk_gamma_grid:
                g_num = resolve_pqk_gamma(g_spec, R_tr_f)
                K_tr_p = np.exp(-g_num * D2_tr_f)
                K_va_p = np.exp(-g_num * D2_va_f)
                for c_val in c_grid:
                    svc = SVC(kernel="precomputed", C=float(c_val))
                    svc.fit(K_tr_p, y_train[tr_idx])
                    cv_scores_p[(float(c_val), g_spec)].append(
                        float(roc_auc_score(y_train[va_idx], svc.decision_function(K_va_p)))
                    )

        best_c, best_g_spec = max(
            cv_scores_p.keys(),
            key=lambda key: float(np.mean(cv_scores_p[key])),
        )
        best_cv = float(np.mean(cv_scores_p[(best_c, best_g_spec)]))

        scaler_full = make_angular_scaler(encoder_name, seed=int(seed))
        X_train_ang = scaler_full.fit_transform(X_train_raw)
        X_test_ang = scaler_full.transform(X_test_raw)

        t0_sv = time.perf_counter()
        psi_train = engine.simulate_statevectors(X_train_ang)
        psi_test = engine.simulate_statevectors(X_test_ang)
        sv_time = time.perf_counter() - t0_sv

        t0_k = time.perf_counter()
        R_train = engine.statevectors_to_1rdm_pauli(psi_train)
        R_test = engine.statevectors_to_1rdm_pauli(psi_test)
        best_g_num = resolve_pqk_gamma(best_g_spec, R_train)
        K_train = compute_pqk_kernel(R_train, R_train, gamma=best_g_num)
        K_test = compute_pqk_kernel(R_test, R_train, gamma=best_g_num)
        k_time = time.perf_counter() - t0_k

        t0_fit = time.perf_counter()
        svc_final = SVC(kernel="precomputed", C=best_c)
        svc_final.fit(K_train, y_train)
        fit_time = time.perf_counter() - t0_fit

        t0_pred = time.perf_counter()
        dec = svc_final.decision_function(K_test)
        pred = svc_final.predict(K_test)
        pred_time = time.perf_counter() - t0_pred

        cal_cv = min(5, max(2, int(np.min(np.bincount(y_train)))))
        cal = CalibratedClassifierCV(
            SVC(kernel="rbf", C=best_c, gamma=best_g_num),
            method="sigmoid",
            cv=cal_cv,
        )
        cal.fit(R_train, y_train)
        probs = cal.predict_proba(R_test)[:, 1]

        metrics = _compute_classification_metrics(
            y_test,
            pred,
            dec,
            probs,
            n_support_vectors=int(np.sum(svc_final.n_support_)),
            n_train=len(y_train),
            statevector_time_s=sv_time,
            kernel_time_s=k_time,
            fit_time_s=fit_time,
            predict_time_s=pred_time,
        )
        metrics.update(
            {
                "cv_roc_auc": best_cv,
                "best_C": float(best_c),
                "best_gamma": str(best_g_spec),
                "best_gamma_numeric": float(best_g_num),
            }
        )
        if return_predictions:
            metrics["y_pred"] = pred
            metrics["decision_scores"] = dec
        return metrics

    raise ValueError(f"Unsupported kernel {kernel!r}; expected 'fqk' or 'pqk'.")


def _measure_sequential_online_timings(
    *,
    model_type: str,
    kernel: str,
    circuit: QuantumCircuit | None,
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    encoder_name: str,
    seed: int,
    best_c: float,
    best_gamma: str | float,
) -> dict[str, float]:
    """Measure clean contention-free single-threaded online train/inference timings.

    Times the exact final refit and prediction stages (excluding CV grid search and
    probability calibration) sequentially with BLAS/OpenMP capped to 1 thread.
    """
    with _single_threaded_timing_context():
        if model_type == "classical":
            gamma_str = str(best_gamma)
            gamma_param: str | float = (
                gamma_str if gamma_str in {"scale", "auto"} else float(gamma_str)
            )
            pipe = Pipeline(
                [
                    ("scaler", RobustScaler()),
                    ("svc", SVC(kernel="rbf", C=float(best_c), gamma=gamma_param)),
                ]
            )
            t0_fit = time.perf_counter()
            pipe.fit(X_train_raw, y_train)
            fit_time = time.perf_counter() - t0_fit

            t0_pred = time.perf_counter()
            _ = pipe.decision_function(X_test_raw)
            _ = pipe.predict(X_test_raw)
            pred_time = time.perf_counter() - t0_pred

            sv_time = 0.0
            k_time = 0.0
        else:
            if circuit is None:
                raise ValueError("circuit must be provided for quantum timing measurement.")
            engine = VectorizedStatevectorEngine(circuit, batch_size=512)
            scaler_full = make_angular_scaler(encoder_name, seed=int(seed))
            X_train_ang = scaler_full.fit_transform(X_train_raw)
            X_test_ang = scaler_full.transform(X_test_raw)

            t0_sv = time.perf_counter()
            psi_train = engine.simulate_statevectors(X_train_ang)
            psi_test = engine.simulate_statevectors(X_test_ang)
            sv_time = time.perf_counter() - t0_sv

            if kernel == "fqk":
                t0_k = time.perf_counter()
                K_train = compute_fqk_kernel(psi_train, psi_train)
                K_test = compute_fqk_kernel(psi_test, psi_train)
                k_time = time.perf_counter() - t0_k
            elif kernel == "pqk":
                gamma_str = str(best_gamma)
                gamma_spec: str | float = (
                    gamma_str if gamma_str in {"scale", "auto"} else float(gamma_str)
                )
                t0_k = time.perf_counter()
                R_train = engine.statevectors_to_1rdm_pauli(psi_train)
                R_test = engine.statevectors_to_1rdm_pauli(psi_test)
                best_g_num = resolve_pqk_gamma(gamma_spec, R_train)
                K_train = compute_pqk_kernel(R_train, R_train, gamma=best_g_num)
                K_test = compute_pqk_kernel(R_test, R_train, gamma=best_g_num)
                k_time = time.perf_counter() - t0_k
            else:
                raise ValueError(f"Unsupported kernel {kernel!r}; expected 'fqk' or 'pqk'.")

            t0_fit = time.perf_counter()
            svc_final = SVC(kernel="precomputed", C=float(best_c))
            svc_final.fit(K_train, y_train)
            fit_time = time.perf_counter() - t0_fit

            t0_pred = time.perf_counter()
            _ = svc_final.decision_function(K_test)
            _ = svc_final.predict(K_test)
            pred_time = time.perf_counter() - t0_pred

        total_online = float(sv_time + k_time + fit_time + pred_time)
        return {
            "statevector_time_s": float(sv_time),
            "kernel_time_s": float(k_time),
            "fit_time_s": float(fit_time),
            "predict_time_s": float(pred_time),
            "total_online_time_s": total_online,
        }


# ---------------------------------------------------------------------------
# Top-Level Picklable Workers for Safe Parallelism
# ---------------------------------------------------------------------------


def _ga_evolution_worker(task: dict[str, Any]) -> dict[str, Any]:
    with _single_threaded_timing_context():
        return run_single_ga_evolution(
            task["X_pool"],
            task["y_pool"],
            kernel=task["kernel"],
            opt_mode=task["opt_mode"],
            seed=task["seed"],
            encoder_name=task["encoder_name"],
            num_qubits=task["num_qubits"],
            population_size=task["population_size"],
            num_generations=task["num_generations"],
            init_depth=task["init_depth"],
            init_cnot=task["init_cnot"],
            prob_mutate=task["prob_mutate"],
            n_ga_train=task["n_ga_train"],
            n_ga_val=task["n_ga_val"],
            pqk_gamma=task["pqk_gamma"],
        )


def _random_search_worker(task: dict[str, Any]) -> dict[str, Any]:
    with _single_threaded_timing_context():
        return run_single_random_search(
            task["X_pool"],
            task["y_pool"],
            seed=task["seed"],
            encoder_name=task["encoder_name"],
            num_qubits=task["num_qubits"],
            population_size=task["population_size"],
            num_generations=task["num_generations"],
            init_depth=task["init_depth"],
            init_cnot=task["init_cnot"],
            n_ga_train=task["n_ga_train"],
            n_ga_val=task["n_ga_val"],
            pqk_gamma=task["pqk_gamma"],
        )


def _holdout_eval_worker(task: dict[str, Any]) -> dict[str, Any]:
    with _single_threaded_timing_context():
        if task["model_type"] == "classical":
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
            circuit = circuit_from_qpy_bytes(task["qpy_bytes"])
            metrics = evaluate_frozen_circuit_on_split(
                circuit,
                task["X_train"],
                task["y_train"],
                task["X_test"],
                task["y_test"],
                kernel=task["kernel"],
                encoder_name=task["encoder_name"],
                seed=task["seed"],
                c_grid=task["c_grid"],
                pqk_gamma_grid=task["pqk_gamma_grid"],
                cv_folds=task["cv_folds"],
                return_predictions=task["return_predictions"],
            )
    return {
        "eval_key": task["eval_key"],
        "seed": int(task["seed"]),
        "n_train": int(task["n_train"]),
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# Archive Reconstruction, Representative Selection & QPY Export
# ---------------------------------------------------------------------------


def _deserialize_archive_entries(raw_items: Sequence[dict[str, Any]]) -> list[ArchiveEntry]:
    entries: list[ArchiveEntry] = []
    for item in raw_items:
        qc = circuit_from_qpy_bytes(item["qpy_bytes"])
        sig = circuit_canonical_signature(qc)
        rec = CircuitEvalRecord(
            val_roc_auc=float(item["val_roc_auc"]),
            val_accuracy=float(item["val_accuracy"]),
            transpiled_depth=int(item["transpiled_depth"]),
            transpiled_n_cx=int(item["transpiled_n_cx"]),
            raw_depth=int(item["raw_depth"]),
            n_gates=int(item["n_gates"]),
            native_1q_gates=int(item["native_1q_gates"]),
            signature=sig,
        )
        entries.append(
            ArchiveEntry(
                circuit=qc,
                record=rec,
                discovered_gen=int(item["discovered_gen"]),
                source_seed=int(item["source_seed"]),
            )
        )
    return entries


def _select_and_export_pareto_circuits(
    ga_results: Sequence[dict[str, Any]],
    random_results: Sequence[dict[str, Any]],
    *,
    frozen_dir: Path,
    out_root: Path,
    kernels: Sequence[str] = DEFAULT_KERNELS,
) -> dict[str, Any]:
    """Pool final archives, select tagged representatives & full 2D/3D fronts, export QPY + manifest."""
    frozen_dir.mkdir(parents=True, exist_ok=True)
    representatives: dict[str, dict[str, Any]] = {}
    catalog_rows: list[dict[str, Any]] = []
    manifest_front_entries: list[dict[str, Any]] = []

    for kernel in kernels:
        mode0_entries: list[ArchiveEntry] = []
        mode1_entries: list[ArchiveEntry] = []
        mode2_entries: list[ArchiveEntry] = []
        for res in ga_results:
            if res["kernel"] != kernel:
                continue
            deser = _deserialize_archive_entries(res["archive"])
            if res["opt_mode"] == 0:
                mode0_entries.extend(deser)
            elif res["opt_mode"] == 1:
                mode1_entries.extend(deser)
            elif res["opt_mode"] == 2:
                mode2_entries.extend(deser)

        rand_entries: list[ArchiveEntry] = []
        for rres in random_results:
            rand_entries.extend(_deserialize_archive_entries(rres["archives"][kernel]))

        front_2d = filter_non_dominated_entries(mode1_entries, dim=2)
        front_3d = filter_non_dominated_entries(mode2_entries, dim=3)

        def _best_perf(pool: Sequence[ArchiveEntry]) -> ArchiveEntry:
            return max(
                pool,
                key=lambda e: (
                    e.record.val_roc_auc,
                    e.record.val_accuracy,
                    -e.record.transpiled_depth,
                    -e.record.transpiled_n_cx,
                ),
            )

        def _shallowest(pool: Sequence[ArchiveEntry]) -> ArchiveEntry:
            # Prefer non-degenerate circuits with val_roc_auc > 0.5 when available
            valid = [e for e in pool if e.record.val_roc_auc > 0.5] or list(pool)
            return min(
                valid,
                key=lambda e: (
                    e.record.transpiled_depth,
                    e.record.transpiled_n_cx,
                    -e.record.val_roc_auc,
                ),
            )

        def _min_cx(pool: Sequence[ArchiveEntry]) -> ArchiveEntry:
            valid = [e for e in pool if e.record.val_roc_auc > 0.5] or list(pool)
            return min(
                valid,
                key=lambda e: (
                    e.record.transpiled_n_cx,
                    e.record.transpiled_depth,
                    -e.record.val_roc_auc,
                ),
            )

        role_to_entry: dict[str, tuple[ArchiveEntry, str]] = {
            "single_obj_best": (_best_perf(mode0_entries), "single_obj"),
            "random_best": (_best_perf(rand_entries), "random_search"),
            "pareto2d_shallow": (_shallowest(front_2d), "pareto_2d"),
            "pareto2d_knee": (select_pareto_knee(front_2d, dim=2), "pareto_2d"),
            "pareto2d_max_perf": (_best_perf(front_2d), "pareto_2d"),
            "pareto3d_shallow": (_shallowest(front_3d), "pareto_3d"),
            "pareto3d_knee": (select_pareto_knee(front_3d, dim=3), "pareto_3d"),
            "pareto3d_min_cx": (_min_cx(front_3d), "pareto_3d"),
            "pareto3d_max_perf": (_best_perf(front_3d), "pareto_3d"),
        }

        # Map canonical signature -> assigned representative tags for catalog annotation
        sig_to_tags: dict[tuple[Any, ...], list[str]] = {}
        for role, (entry, source_mode) in role_to_entry.items():
            model_id = f"ga_{kernel}_{role}"
            qpy_file = frozen_dir / f"{model_id}.qpy"
            save_circuit_qpy(entry.circuit, qpy_file)
            rel_qpy = to_repo_relative_path(qpy_file, fallback_base=out_root)
            sig_to_tags.setdefault(entry.record.signature, []).append(role)
            representatives[model_id] = {
                "model_id": model_id,
                "kernel": kernel,
                "role": role,
                "source_mode": source_mode,
                "source_seed": int(entry.source_seed),
                "discovered_gen": int(entry.discovered_gen),
                "qpy_path": rel_qpy,
                "circuit": entry.circuit,
                "record": entry.record,
                "val_roc_auc": float(entry.record.val_roc_auc),
                "val_accuracy": float(entry.record.val_accuracy),
                "transpiled_depth": int(entry.record.transpiled_depth),
                "transpiled_n_cx": int(entry.record.transpiled_n_cx),
                "raw_depth": int(entry.record.raw_depth),
                "n_gates": int(entry.record.n_gates),
                "native_1q_gates": int(entry.record.native_1q_gates),
            }

        # Export all unique non-dominated circuits from final pooled 2D & 3D Pareto fronts
        exported_front_sigs: dict[tuple[Any, ...], str] = {}
        for front_label, front_list in (("pareto_2d", front_2d), ("pareto_3d", front_3d)):
            for idx, entry in enumerate(front_list, start=1):
                sig = entry.record.signature
                tags = list(sig_to_tags.get(sig, []))
                if sig in exported_front_sigs:
                    rel_qpy = exported_front_sigs[sig]
                elif tags:
                    rel_qpy = representatives[f"ga_{kernel}_{tags[0]}"]["qpy_path"]
                    exported_front_sigs[sig] = rel_qpy
                else:
                    member_id = f"ga_{kernel}_{front_label}_member_{idx:02d}"
                    qpy_file = frozen_dir / f"{member_id}.qpy"
                    save_circuit_qpy(entry.circuit, qpy_file)
                    rel_qpy = to_repo_relative_path(qpy_file, fallback_base=out_root)
                    exported_front_sigs[sig] = rel_qpy

                row = {
                    "kernel": kernel,
                    "front_type": front_label,
                    "front_rank_index": int(idx),
                    "tags": ",".join(tags) if tags else "pareto_member",
                    "source_seed": int(entry.source_seed),
                    "discovered_gen": int(entry.discovered_gen),
                    "val_roc_auc": float(entry.record.val_roc_auc),
                    "val_accuracy": float(entry.record.val_accuracy),
                    "transpiled_depth": int(entry.record.transpiled_depth),
                    "transpiled_n_cx": int(entry.record.transpiled_n_cx),
                    "raw_depth": int(entry.record.raw_depth),
                    "n_gates": int(entry.record.n_gates),
                    "native_1q_gates": int(entry.record.native_1q_gates),
                    "qpy_path": rel_qpy,
                }
                catalog_rows.append(row)
                manifest_front_entries.append(
                    {
                        **row,
                        "tags_list": tags if tags else ["pareto_member"],
                    }
                )

    manifest_payload = {
        "experiment": EXPERIMENT_NAME,
        "num_qubits": NUM_QUBITS,
        "transpiler_basis": list(NATIVE_BASIS_GATES),
        "transpiler_optimization_level": TRANSPILER_OPT_LEVEL,
        "transpiler_seed": TRANSPILER_SEED,
        "hypervolume_reference_box": HV_REF_BOUNDS,
        "representatives": {
            model_id: {
                k: v for k, v in info.items() if k not in {"circuit", "record"}
            }
            for model_id, info in representatives.items()
        },
        "pareto_front_catalog": manifest_front_entries,
    }
    manifest_path = out_root / "pareto_circuits_manifest.json"
    manifest_path.write_text(
        json.dumps(_json_safe(manifest_payload), indent=2) + "\n",
        encoding="utf-8",
    )

    catalog_df = pd.DataFrame(catalog_rows)
    return {
        "representatives": representatives,
        "catalog_df": catalog_df,
        "manifest": manifest_payload,
        "manifest_path": to_repo_relative_path(manifest_path, fallback_base=out_root),
    }


# ---------------------------------------------------------------------------
# Subgroups 1–4 Execution Helpers
# ---------------------------------------------------------------------------


def _build_evolution_runs_per_seed_df(history_df: pd.DataFrame) -> pd.DataFrame:
    """Build per-run/per-seed evolution summary table (one row per kernel, mode, seed)."""
    max_gen = int(history_df["generation"].max())
    final_df = history_df[history_df["generation"] == max_gen].copy()
    mode_order = {"single_obj": 0, "pareto_2d": 1, "pareto_3d": 2, "random_search": 3}
    final_df["_sort_k"] = final_df["kernel"].map(lambda k: 0 if k == "fqk" else 1)
    final_df["_sort_m"] = final_df["mode_name"].map(lambda m: mode_order.get(str(m), 99))
    cols = [
        "kernel",
        "opt_mode",
        "mode_name",
        "seed",
        "generation",
        "evaluations",
        "best_val_roc_auc",
        "best_val_accuracy",
        "hypervolume_2d",
        "hypervolume_3d",
        "archive_size",
        "elite_transpiled_depth",
        "mean_transpiled_depth",
        "min_transpiled_depth",
        "elite_transpiled_n_cx",
        "mean_transpiled_n_cx",
        "cache_hits",
        "cache_misses",
        "n_unique_evaluated",
        "cache_hit_rate",
        "evolution_time_s",
        "mean_generation_time_s",
    ]
    return (
        final_df.sort_values(["_sort_k", "_sort_m", "seed"])[cols]
        .rename(columns={"generation": "num_generations", "evaluations": "total_evaluations"})
        .reset_index(drop=True)
    )


def _build_table01_mode_ablation(history_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize final-generation evolution metrics across seeds for opt_mode 0/1/2 and random_search."""
    max_gen = int(history_df["generation"].max())
    final_df = history_df[history_df["generation"] == max_gen].copy()
    mode_order = {"single_obj": 0, "pareto_2d": 1, "pareto_3d": 2, "random_search": 3}

    rows: list[dict[str, Any]] = []
    for (kernel, mode_name), grp in final_df.groupby(["kernel", "mode_name"], sort=False):
        rows.append(
            {
                "kernel": str(kernel),
                "mode_name": str(mode_name),
                "opt_mode": int(grp["opt_mode"].iloc[0]),
                "n_seeds": int(len(grp)),
                "final_generation": max_gen,
                "best_val_roc_auc_mean": float(grp["best_val_roc_auc"].mean()),
                "best_val_roc_auc_std": float(grp["best_val_roc_auc"].std(ddof=1))
                if len(grp) > 1
                else 0.0,
                "best_val_accuracy_mean": float(grp["best_val_accuracy"].mean()),
                "best_val_accuracy_std": float(grp["best_val_accuracy"].std(ddof=1))
                if len(grp) > 1
                else 0.0,
                "hypervolume_2d_mean": float(grp["hypervolume_2d"].mean()),
                "hypervolume_2d_std": float(grp["hypervolume_2d"].std(ddof=1))
                if len(grp) > 1
                else 0.0,
                "hypervolume_3d_mean": float(grp["hypervolume_3d"].mean()),
                "hypervolume_3d_std": float(grp["hypervolume_3d"].std(ddof=1))
                if len(grp) > 1
                else 0.0,
                "archive_size_mean": float(grp["archive_size"].mean()),
                "elite_transpiled_depth_mean": float(grp["elite_transpiled_depth"].mean()),
                "elite_transpiled_depth_std": float(grp["elite_transpiled_depth"].std(ddof=1))
                if len(grp) > 1
                else 0.0,
                "mean_transpiled_depth_mean": float(grp["mean_transpiled_depth"].mean()),
                "min_transpiled_depth_mean": float(grp["min_transpiled_depth"].mean()),
                "elite_transpiled_n_cx_mean": float(grp["elite_transpiled_n_cx"].mean()),
                "elite_transpiled_n_cx_std": float(grp["elite_transpiled_n_cx"].std(ddof=1))
                if len(grp) > 1
                else 0.0,
                "mean_transpiled_n_cx_mean": float(grp["mean_transpiled_n_cx"].mean()),
                "n_unique_evaluated_mean": float(grp["n_unique_evaluated"].mean()),
                "cache_hit_rate_mean": float(grp["cache_hit_rate"].mean()),
                "evolution_time_s_mean": float(grp["evolution_time_s"].mean()),
                "evolution_time_s_std": float(grp["evolution_time_s"].std(ddof=1))
                if len(grp) > 1
                else 0.0,
                "mean_generation_time_s_mean": float(grp["mean_generation_time_s"].mean()),
                "mean_generation_time_s_std": float(grp["mean_generation_time_s"].std(ddof=1))
                if len(grp) > 1
                else 0.0,
                "_sort_k": 0 if kernel == "fqk" else 1,
                "_sort_m": mode_order.get(str(mode_name), 99),
            }
        )
    df = pd.DataFrame(rows).sort_values(["_sort_k", "_sort_m"]).drop(columns=["_sort_k", "_sort_m"])
    return df.reset_index(drop=True)


def _run_subgroup3_holdout_benchmark(
    representatives: dict[str, dict[str, Any]],
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    encoder_name: str,
    n_train: int,
    seeds: Sequence[int],
    c_grid: Sequence[float],
    pqk_gamma_grid: Sequence[str | float],
    rbf_gamma_grid: Sequence[str | float],
    cv_folds: int,
    bootstrap_B: int,
    n_jobs: int,
) -> dict[str, Any]:
    """Retrain all representative evolved circuits + Classical RBF control on sealed holdout_10k."""
    # Deduplicate quantum evaluations by (kernel, canonical_signature) to avoid redundant work
    unique_eval_specs: dict[str, dict[str, Any]] = {}
    model_to_eval_key: dict[str, str] = {}
    sig_key_map: dict[tuple[str, tuple[Any, ...]], str] = {}

    for model_id, info in representatives.items():
        kernel = info["kernel"]
        sig = info["record"].signature
        pair_key = (kernel, sig)
        if pair_key not in sig_key_map:
            eval_key = f"q__{len(sig_key_map):02d}__{model_id}"
            sig_key_map[pair_key] = eval_key
            unique_eval_specs[eval_key] = {
                "model_type": "quantum",
                "kernel": kernel,
                "circuit": info["circuit"],
                "qpy_bytes": circuit_to_qpy_bytes(info["circuit"]),
            }
        model_to_eval_key[model_id] = sig_key_map[pair_key]

    unique_eval_specs["classical_rbf"] = {
        "model_type": "classical",
        "kernel": "rbf",
        "circuit": None,
        "qpy_bytes": None,
    }
    model_to_eval_key["classical_rbf"] = "classical_rbf"

    ref_seed = int(seeds[0])
    tasks: list[dict[str, Any]] = []
    for seed in seeds:
        X_tr, y_tr = sample_stratified(X_pool, y_pool, n_train, seed=int(seed))
        for eval_key, spec in unique_eval_specs.items():
            tasks.append(
                {
                    "eval_key": eval_key,
                    "model_type": spec["model_type"],
                    "kernel": spec["kernel"],
                    "qpy_bytes": spec["qpy_bytes"],
                    "X_train": X_tr,
                    "y_train": y_tr,
                    "X_test": X_test,
                    "y_test": y_test,
                    "encoder_name": encoder_name,
                    "seed": int(seed),
                    "n_train": int(n_train),
                    "c_grid": list(c_grid),
                    "pqk_gamma_grid": list(pqk_gamma_grid),
                    "rbf_gamma_grid": list(rbf_gamma_grid),
                    "cv_folds": int(cv_folds),
                    "return_predictions": int(seed) == ref_seed,
                }
            )

    if n_jobs <= 1 or len(tasks) <= 1:
        with _single_threaded_timing_context():
            raw_outputs = _run_tasks(_holdout_eval_worker, tasks, n_jobs=1)
    else:
        raw_outputs = _run_tasks(_holdout_eval_worker, tasks, n_jobs=n_jobs)

    by_key_seed: dict[tuple[str, int], dict[str, Any]] = {
        (item["eval_key"], int(item["seed"])): item["metrics"] for item in raw_outputs
    }

    # Replace parallel-worker timings with clean contention-free sequential timings when n_jobs > 1
    if n_jobs > 1 and len(tasks) > 1:
        for task in tasks:
            eval_key = str(task["eval_key"])
            seed_i = int(task["seed"])
            m = by_key_seed[(eval_key, seed_i)]
            seq_t = _measure_sequential_online_timings(
                model_type=str(task["model_type"]),
                kernel=str(task["kernel"]),
                circuit=unique_eval_specs[eval_key]["circuit"],
                X_train_raw=task["X_train"],
                y_train=task["y_train"],
                X_test_raw=X_test,
                encoder_name=encoder_name,
                seed=seed_i,
                best_c=float(m["best_C"]),
                best_gamma=m["best_gamma"],
            )
            m.update(seq_t)
    else:
        for m in by_key_seed.values():
            m["total_online_time_s"] = float(
                float(m["statevector_time_s"])
                + float(m["kernel_time_s"])
                + float(m["fit_time_s"])
                + float(m["predict_time_s"])
            )

    # Build per-seed table across all representative models + Classical RBF
    per_seed_rows: list[dict[str, Any]] = []
    ref_preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    ordered_model_ids = list(representatives.keys()) + ["classical_rbf"]
    for model_id in ordered_model_ids:
        eval_key = model_to_eval_key[model_id]
        is_classical = model_id == "classical_rbf"
        info = None if is_classical else representatives[model_id]
        for seed in seeds:
            m = by_key_seed[(eval_key, int(seed))]
            if int(seed) == ref_seed:
                ref_preds[model_id] = (m["y_pred"], m["decision_scores"])
            clean_m = {k: v for k, v in m.items() if k not in {"y_pred", "decision_scores"}}
            val_auc = math.nan if is_classical else float(info["val_roc_auc"])
            gen_gap = (
                math.nan if is_classical else float(val_auc - float(clean_m["roc_auc"]))
            )
            per_seed_rows.append(
                {
                    "model_id": model_id,
                    "model_type": "classical" if is_classical else "quantum",
                    "kernel": "rbf" if is_classical else str(info["kernel"]),
                    "role": "classical_rbf" if is_classical else str(info["role"]),
                    "source_mode": "classical" if is_classical else str(info["source_mode"]),
                    "transpiled_depth": 0 if is_classical else int(info["transpiled_depth"]),
                    "transpiled_n_cx": 0 if is_classical else int(info["transpiled_n_cx"]),
                    "raw_depth": 0 if is_classical else int(info["raw_depth"]),
                    "n_gates": 0 if is_classical else int(info["n_gates"]),
                    "ga_val_roc_auc": val_auc,
                    "generalization_gap": gen_gap,
                    "n_train": int(n_train),
                    "seed": int(seed),
                    **clean_m,
                }
            )

    per_seed_df = pd.DataFrame(per_seed_rows)

    # Bootstrap 95% CIs on reference seed predictions for every model
    boot_cis: dict[str, dict[str, float]] = {}
    for model_id, (y_pred, dec_scores) in ref_preds.items():
        boot_cis[model_id] = bootstrap_ci(
            y_test,
            y_pred,
            dec_scores,
            n_bootstrap=bootstrap_B,
            seed=42,
        )

    # Paired McNemar tests: each evolved representative vs Classical RBF and vs single_obj_best
    mcnemar_rows: list[dict[str, Any]] = []
    rbf_pred = ref_preds["classical_rbf"][0]
    for model_id, info in representatives.items():
        pred_m = ref_preds[model_id][0]
        vs_rbf = exact_mcnemar_test(y_test, pred_m, rbf_pred)
        mcnemar_rows.append(
            {
                "model_a": model_id,
                "model_b": "classical_rbf",
                "comparison_type": "vs_classical_rbf",
                "kernel": info["kernel"],
                "role": info["role"],
                **vs_rbf,
            }
        )
        single_id = f"ga_{info['kernel']}_single_obj_best"
        if model_id != single_id and single_id in ref_preds:
            vs_single = exact_mcnemar_test(y_test, pred_m, ref_preds[single_id][0])
            mcnemar_rows.append(
                {
                    "model_a": model_id,
                    "model_b": single_id,
                    "comparison_type": "vs_single_obj_best",
                    "kernel": info["kernel"],
                    "role": info["role"],
                    **vs_single,
                }
            )
    mcnemar_df = pd.DataFrame(mcnemar_rows)

    # Aggregate summary table (table03_holdout_benchmark_comparison)
    summary_rows: list[dict[str, Any]] = []
    vs_rbf_lookup = {
        row["model_a"]: float(row["p_value"])
        for row in mcnemar_rows
        if row["comparison_type"] == "vs_classical_rbf"
    }
    vs_single_lookup = {
        row["model_a"]: float(row["p_value"])
        for row in mcnemar_rows
        if row["comparison_type"] == "vs_single_obj_best"
    }

    single_worker_timings: dict[str, dict[str, float]] = {}
    for model_id in ordered_model_ids:
        grp = per_seed_df[per_seed_df["model_id"] == model_id]
        ci = boot_cis[model_id]
        row: dict[str, Any] = {
            "model_id": model_id,
            "model_type": str(grp["model_type"].iloc[0]),
            "kernel": str(grp["kernel"].iloc[0]),
            "role": str(grp["role"].iloc[0]),
            "source_mode": str(grp["source_mode"].iloc[0]),
            "transpiled_depth": int(grp["transpiled_depth"].iloc[0]),
            "transpiled_n_cx": int(grp["transpiled_n_cx"].iloc[0]),
            "ga_val_roc_auc": float(grp["ga_val_roc_auc"].iloc[0]),
            "generalization_gap_mean": float(grp["generalization_gap"].mean()),
            "n_seeds": int(len(grp)),
            "cv_roc_auc_mean": float(grp["cv_roc_auc"].mean()),
        }
        for col in (*EVAL_METRIC_COLUMNS, "total_online_time_s"):
            row[f"{col}_mean"] = float(grp[col].mean())
            row[f"{col}_std"] = float(grp[col].std(ddof=1)) if len(grp) > 1 else 0.0
        row.update(
            {
                "roc_auc_ci_low": float(ci["roc_auc_ci_low"]),
                "roc_auc_ci_high": float(ci["roc_auc_ci_high"]),
                "accuracy_ci_low": float(ci["accuracy_ci_low"]),
                "accuracy_ci_high": float(ci["accuracy_ci_high"]),
                "mcnemar_p_vs_rbf": vs_rbf_lookup.get(model_id, math.nan),
                "mcnemar_p_vs_single_obj": vs_single_lookup.get(model_id, math.nan),
            }
        )
        summary_rows.append(row)

        ref_rows = grp[grp["seed"] == ref_seed]
        ref_r = ref_rows.iloc[0] if not ref_rows.empty else grp.iloc[0]
        single_worker_timings[model_id] = {
            "statevector_time_s": float(ref_r["statevector_time_s"]),
            "kernel_time_s": float(ref_r["kernel_time_s"]),
            "fit_time_s": float(ref_r["fit_time_s"]),
            "predict_time_s": float(ref_r["predict_time_s"]),
            "total_online_time_s": float(ref_r["total_online_time_s"]),
            "total_time_s": float(ref_r["total_online_time_s"]),
            "statevector_time_s_mean": float(row["statevector_time_s_mean"]),
            "kernel_time_s_mean": float(row["kernel_time_s_mean"]),
            "fit_time_s_mean": float(row["fit_time_s_mean"]),
            "predict_time_s_mean": float(row["predict_time_s_mean"]),
            "total_online_time_s_mean": float(row["total_online_time_s_mean"]),
            "total_online_time_s_std": float(row["total_online_time_s_std"]),
        }

    summary_df = pd.DataFrame(summary_rows)
    return {
        "summary_df": summary_df,
        "per_seed_df": per_seed_df,
        "mcnemar_df": mcnemar_df,
        "bootstrap_ci": boot_cis,
        "single_worker_timings": single_worker_timings,
    }


def _run_subgroup4_anatomy_geometry_and_lc(
    representatives: dict[str, dict[str, Any]],
    holdout_summary_df: pd.DataFrame,
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    encoder_name: str,
    n_diag: int,
    lc_sizes: Sequence[int],
    seeds_lc: Sequence[int],
    c_grid: Sequence[float],
    pqk_gamma_grid: Sequence[str | float],
    rbf_gamma_grid: Sequence[str | float],
    cv_folds: int,
    gram_dir: Path,
    out_root: Path,
    n_jobs: int,
) -> dict[str, Any]:
    """Audit kernel geometry, circuit anatomy, and learning curves for evolved circuits."""
    gram_dir.mkdir(parents=True, exist_ok=True)

    # 1. Kernel Geometry & Circuit Anatomy on class-sorted N_diag samples
    X_diag_raw, y_diag_raw = sample_stratified(X_pool, y_pool, n_diag, seed=42)
    sort_order = np.argsort(y_diag_raw, kind="mergesort")
    X_diag_sorted = X_diag_raw[sort_order]
    y_diag_sorted = y_diag_raw[sort_order]
    scaler_diag = make_angular_scaler(encoder_name, seed=42)
    X_diag_ang = scaler_diag.fit_transform(X_diag_sorted)

    holdout_lookup = {
        str(r["model_id"]): r for _, r in holdout_summary_df.iterrows()
    }

    geom_anatomy_rows: list[dict[str, Any]] = []
    per_feature_anatomy: dict[str, dict[str, dict[str, int]]] = {}
    saved_gram_files: list[str] = []

    for model_id, info in representatives.items():
        qc = info["circuit"]
        kernel = info["kernel"]
        engine = VectorizedStatevectorEngine(qc, batch_size=512)
        psi = engine.simulate_statevectors(X_diag_ang)
        if kernel == "fqk":
            K = compute_fqk_kernel(psi, psi)
        else:
            R = engine.statevectors_to_1rdm_pauli(psi)
            g_num = resolve_pqk_gamma("scale", R)
            K = compute_pqk_kernel(R, R, gamma=g_num)

        geom = compute_kernel_geometry_metrics(K, y_diag_sorted)
        anatomy = compute_circuit_anatomy(qc, feature_names=SUSY_LOW_LEVEL_FEATURES)
        per_feature_anatomy[model_id] = anatomy["per_feature"]

        gram_file = gram_dir / f"gram_{model_id}.npz"
        np.savez_compressed(
            gram_file,
            K=K.astype(np.float32),
            y=y_diag_sorted.astype(np.int8),
            model_id=model_id,
            kernel=kernel,
            role=info["role"],
        )
        saved_gram_files.append(to_repo_relative_path(gram_file, fallback_base=out_root))

        h_row = holdout_lookup.get(model_id)
        geom_anatomy_rows.append(
            {
                "model_id": model_id,
                "kernel": kernel,
                "role": info["role"],
                "source_mode": info["source_mode"],
                "raw_depth": int(anatomy["raw_depth"]),
                "transpiled_depth": int(anatomy["transpiled_depth"]),
                "n_gates": int(anatomy["n_gates"]),
                "raw_h": int(anatomy["raw_h"]),
                "raw_rx": int(anatomy["raw_rx"]),
                "raw_ry": int(anatomy["raw_ry"]),
                "raw_rz": int(anatomy["raw_rz"]),
                "raw_cx": int(anatomy["raw_cx"]),
                "native_rx": int(anatomy["native_rx"]),
                "native_ry": int(anatomy["native_ry"]),
                "native_rz": int(anatomy["native_rz"]),
                "transpiled_n_cx": int(anatomy["transpiled_n_cx"]),
                "native_1q_gates": int(anatomy["native_1q_gates"]),
                "off_diag_mean": float(geom["off_diag_mean"]),
                "off_diag_std": float(geom["off_diag_std"]),
                "off_diag_var": float(geom["off_diag_var"]),
                "class_separation_gap": float(geom["class_separation_gap"]),
                "effective_rank": float(geom["effective_rank"]),
                "top5_eigenvalue_energy": float(geom["top5_eigenvalue_energy"]),
                "centered_kta": float(geom["centered_kta"]),
                "holdout_roc_auc_mean": float(h_row["roc_auc_mean"])
                if h_row is not None
                else math.nan,
            }
        )

    table04_df = pd.DataFrame(geom_anatomy_rows)

    # 2. Evolved Learning Curves on holdout_10k
    lc_specs: list[tuple[str, str, str, str, QuantumCircuit | None, bytes | None]] = [
        (
            "ga_pqk_pareto3d_knee",
            "GA-PQK (Pareto-3D Knee)",
            "quantum",
            "pqk",
            representatives["ga_pqk_pareto3d_knee"]["circuit"],
            circuit_to_qpy_bytes(representatives["ga_pqk_pareto3d_knee"]["circuit"]),
        ),
        (
            "ga_pqk_pareto2d_knee",
            "GA-PQK (Pareto-2D Knee)",
            "quantum",
            "pqk",
            representatives["ga_pqk_pareto2d_knee"]["circuit"],
            circuit_to_qpy_bytes(representatives["ga_pqk_pareto2d_knee"]["circuit"]),
        ),
        (
            "ga_pqk_single_obj",
            "GA-PQK (Single-Obj)",
            "quantum",
            "pqk",
            representatives["ga_pqk_single_obj_best"]["circuit"],
            circuit_to_qpy_bytes(representatives["ga_pqk_single_obj_best"]["circuit"]),
        ),
        (
            "ga_fqk_pareto3d_knee",
            "GA-FQK (Pareto-3D Knee)",
            "quantum",
            "fqk",
            representatives["ga_fqk_pareto3d_knee"]["circuit"],
            circuit_to_qpy_bytes(representatives["ga_fqk_pareto3d_knee"]["circuit"]),
        ),
        (
            "ga_fqk_single_obj",
            "GA-FQK (Single-Obj)",
            "quantum",
            "fqk",
            representatives["ga_fqk_single_obj_best"]["circuit"],
            circuit_to_qpy_bytes(representatives["ga_fqk_single_obj_best"]["circuit"]),
        ),
        (
            "classical_rbf",
            "Classical RBF SVM",
            "classical",
            "rbf",
            None,
            None,
        ),
    ]
    label_lookup = {spec[0]: spec[1] for spec in lc_specs}
    kernel_lookup = {spec[0]: spec[3] for spec in lc_specs}
    circuit_lookup = {spec[0]: spec[4] for spec in lc_specs}

    lc_tasks: list[dict[str, Any]] = []
    for n_tr in lc_sizes:
        for seed in seeds_lc:
            X_tr, y_tr = sample_stratified(X_pool, y_pool, int(n_tr), seed=int(seed))
            for mid, _label, mtype, kernel, _circ, qbytes in lc_specs:
                lc_tasks.append(
                    {
                        "eval_key": mid,
                        "model_type": mtype,
                        "kernel": kernel,
                        "qpy_bytes": qbytes,
                        "X_train": X_tr,
                        "y_train": y_tr,
                        "X_test": X_test,
                        "y_test": y_test,
                        "encoder_name": encoder_name,
                        "seed": int(seed),
                        "n_train": int(n_tr),
                        "c_grid": list(c_grid),
                        "pqk_gamma_grid": list(pqk_gamma_grid),
                        "rbf_gamma_grid": list(rbf_gamma_grid),
                        "cv_folds": int(cv_folds),
                        "return_predictions": False,
                    }
                )

    if n_jobs <= 1 or len(lc_tasks) <= 1:
        with _single_threaded_timing_context():
            lc_raw = _run_tasks(_holdout_eval_worker, lc_tasks, n_jobs=1)
    else:
        lc_raw = _run_tasks(_holdout_eval_worker, lc_tasks, n_jobs=n_jobs)

    # Replace parallel-worker timings with clean contention-free sequential timings when n_jobs > 1
    if n_jobs > 1 and len(lc_tasks) > 1:
        for task, item in zip(lc_tasks, lc_raw):
            mid = str(item["eval_key"])
            m = item["metrics"]
            seq_t = _measure_sequential_online_timings(
                model_type=str(task["model_type"]),
                kernel=str(task["kernel"]),
                circuit=circuit_lookup[mid],
                X_train_raw=task["X_train"],
                y_train=task["y_train"],
                X_test_raw=X_test,
                encoder_name=encoder_name,
                seed=int(task["seed"]),
                best_c=float(m["best_C"]),
                best_gamma=m["best_gamma"],
            )
            m.update(seq_t)

    lc_per_seed_rows: list[dict[str, Any]] = []
    for item in lc_raw:
        mid = str(item["eval_key"])
        m = item["metrics"]
        total_online_time = float(
            float(m["statevector_time_s"])
            + float(m["kernel_time_s"])
            + float(m["fit_time_s"])
            + float(m["predict_time_s"])
        )
        m["total_online_time_s"] = total_online_time
        lc_per_seed_rows.append(
            {
                "model_id": mid,
                "model_label": label_lookup[mid],
                "kernel": kernel_lookup[mid],
                "n_train": int(item["n_train"]),
                "seed": int(item["seed"]),
                "total_time_s": total_online_time,
                **m,
            }
        )
    lc_per_seed_df = pd.DataFrame(lc_per_seed_rows)

    lc_summary_rows: list[dict[str, Any]] = []
    order_map = {spec[0]: idx for idx, spec in enumerate(lc_specs)}
    for (mid, n_tr), grp in lc_per_seed_df.groupby(["model_id", "n_train"], sort=False):
        has_std = len(grp) > 1
        lc_summary_rows.append(
            {
                "model_id": str(mid),
                "model_label": label_lookup[str(mid)],
                "kernel": kernel_lookup[str(mid)],
                "n_train": int(n_tr),
                "n_seeds": int(len(grp)),
                "roc_auc_mean": float(grp["roc_auc"].mean()),
                "roc_auc_std": float(grp["roc_auc"].std(ddof=1)) if has_std else 0.0,
                "accuracy_mean": float(grp["accuracy"].mean()),
                "accuracy_std": float(grp["accuracy"].std(ddof=1)) if has_std else 0.0,
                "balanced_accuracy_mean": float(grp["balanced_accuracy"].mean()),
                "pr_auc_mean": float(grp["pr_auc"].mean()),
                "f1_mean": float(grp["f1"].mean()),
                "brier_score_mean": float(grp["brier_score"].mean()),
                "support_vector_ratio_mean": float(grp["support_vector_ratio"].mean()),
                "statevector_time_s_mean": float(grp["statevector_time_s"].mean()),
                "statevector_time_s_std": float(grp["statevector_time_s"].std(ddof=1))
                if has_std
                else 0.0,
                "kernel_time_s_mean": float(grp["kernel_time_s"].mean()),
                "kernel_time_s_std": float(grp["kernel_time_s"].std(ddof=1))
                if has_std
                else 0.0,
                "fit_time_s_mean": float(grp["fit_time_s"].mean()),
                "fit_time_s_std": float(grp["fit_time_s"].std(ddof=1)) if has_std else 0.0,
                "predict_time_s_mean": float(grp["predict_time_s"].mean()),
                "predict_time_s_std": float(grp["predict_time_s"].std(ddof=1))
                if has_std
                else 0.0,
                "total_online_time_s_mean": float(grp["total_online_time_s"].mean()),
                "total_online_time_s_std": float(grp["total_online_time_s"].std(ddof=1))
                if has_std
                else 0.0,
                "total_time_s_mean": float(grp["total_online_time_s"].mean()),
                "total_time_s_std": float(grp["total_online_time_s"].std(ddof=1))
                if has_std
                else 0.0,
                "_ord": order_map[str(mid)],
            }
        )
    table05_df = (
        pd.DataFrame(lc_summary_rows)
        .sort_values(["_ord", "n_train"])
        .drop(columns=["_ord"])
        .reset_index(drop=True)
    )

    return {
        "table04_df": table04_df,
        "per_feature_anatomy": per_feature_anatomy,
        "saved_gram_files": saved_gram_files,
        "table05_df": table05_df,
        "lc_per_seed_df": lc_per_seed_df,
    }


# ---------------------------------------------------------------------------
# Publication-Quality Figures (PDF + 300 DPI PNG, Okabe-Ito, PLOTTING_STYLE.md)
# ---------------------------------------------------------------------------


def _save_fig_pdf_and_png(fig: plt.Figure, figures_dir: Path, stem: str) -> dict[str, str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / f"{stem}.pdf"
    png_path = figures_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {
        "pdf": f"figures/{stem}.pdf",
        "png": f"figures/{stem}.png",
    }


def _style_boxed_legend(ax: plt.Axes, **kwargs: Any) -> Any:
    defaults: dict[str, Any] = {
        "frameon": True,
        "fancybox": False,
        "facecolor": "white",
        "edgecolor": "#CCCCCC",
        "framealpha": 0.95,
    }
    defaults.update(kwargs)
    leg = ax.legend(**defaults)
    if leg is not None:
        leg.get_frame().set_linewidth(0.8)
    return leg


def _plot_fig01_pareto_front_evolution(
    ga_results: Sequence[dict[str, Any]],
    catalog_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, str]:
    """Fig 01: 2D projections (ROC-AUC vs transpiled_depth colored by CNOT, and ROC-AUC vs CNOT)."""
    sns.set_theme(style="white")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11))

    # Gather pooled final snapshots for representative seed (first seed) + pooled fronts
    kernels = ("fqk", "pqk")
    first_seed = min(int(r["seed"]) for r in ga_results)
    all_cxs = [
        pt[2]
        for r in ga_results
        for pts in r["population_snapshots"].values()
        for pt in pts
    ]
    cx_vmax = max(1, int(max(all_cxs)) if all_cxs else 30)

    for row_idx, kernel in enumerate(kernels):
        ax_depth = axes[row_idx, 0]
        ax_cx = axes[row_idx, 1]

        # Plot early vs final population snapshots for opt_mode 0, 1, 2 on reference seed
        for opt_mode in (0, 1, 2):
            mname = OPT_MODE_NAMES[opt_mode]
            matches = [
                r
                for r in ga_results
                if r["kernel"] == kernel
                and r["opt_mode"] == opt_mode
                and int(r["seed"]) == first_seed
            ]
            if not matches:
                continue
            snaps = matches[0]["population_snapshots"]
            gen_keys = sorted(snaps.keys())
            first_g, last_g = gen_keys[0], gen_keys[-1]

            if opt_mode == 2:
                pts_init = snaps[first_g]
                ax_depth.scatter(
                    [p[1] for p in pts_init],
                    [p[0] for p in pts_init],
                    color="#BBBBBB",
                    marker="x",
                    s=45,
                    alpha=0.55,
                    label=f"Gen {first_g} Initial Pop." if row_idx == 0 else None,
                    zorder=1,
                )
                ax_cx.scatter(
                    [p[2] for p in pts_init],
                    [p[0] for p in pts_init],
                    color="#BBBBBB",
                    marker="x",
                    s=45,
                    alpha=0.55,
                    label=f"Gen {first_g} Initial Pop." if row_idx == 0 else None,
                    zorder=1,
                )

            pts_final = snaps[last_g]
            xs_d = [p[1] for p in pts_final]
            ys_a = [p[0] for p in pts_final]
            xs_c = [p[2] for p in pts_final]

            if opt_mode == 2:
                sc = ax_depth.scatter(
                    xs_d,
                    ys_a,
                    c=xs_c,
                    cmap="viridis_r",
                    vmin=0,
                    vmax=cx_vmax,
                    marker=MODE_MARKERS[mname],
                    s=70,
                    edgecolors=OKABE_ITO["black"],
                    linewidths=0.6,
                    alpha=0.9,
                    label=f"Gen {last_g} {MODE_DISPLAY_NAMES[mname]} (color=CX)",
                    zorder=4,
                )
                if row_idx == 0:
                    cbar = fig.colorbar(sc, ax=ax_depth, pad=0.02)
                    cbar.set_label("Transpiled CNOT Count", fontsize=12)
                else:
                    cbar = fig.colorbar(sc, ax=ax_depth, pad=0.02)
                    cbar.set_label("Transpiled CNOT Count", fontsize=12)
            else:
                ax_depth.scatter(
                    xs_d,
                    ys_a,
                    color=MODE_COLORS[mname],
                    marker=MODE_MARKERS[mname],
                    s=60,
                    alpha=0.75,
                    label=f"Gen {last_g} {MODE_DISPLAY_NAMES[mname]}",
                    zorder=3,
                )

            ax_cx.scatter(
                xs_c,
                ys_a,
                color=MODE_COLORS[mname],
                marker=MODE_MARKERS[mname],
                s=65,
                alpha=0.8,
                label=f"Gen {last_g} {MODE_DISPLAY_NAMES[mname]}",
                zorder=3 if opt_mode != 2 else 4,
            )

        # Overlay pooled non-dominated Pareto fronts from catalog
        for front_label, color, ls in (
            ("pareto_2d", MODE_COLORS["pareto_2d"], "--"),
            ("pareto_3d", MODE_COLORS["pareto_3d"], "-"),
        ):
            sub = catalog_df[
                (catalog_df["kernel"] == kernel) & (catalog_df["front_type"] == front_label)
            ]
            if sub.empty:
                continue
            # Depth projection non-dominated envelope
            sub_d = sub.sort_values(["transpiled_depth", "val_roc_auc"], ascending=[True, False])
            env_d_x, env_d_y = [], []
            best_y = -1.0
            for _, rr in sub_d.iterrows():
                if float(rr["val_roc_auc"]) > best_y:
                    env_d_x.append(float(rr["transpiled_depth"]))
                    env_d_y.append(float(rr["val_roc_auc"]))
                    best_y = float(rr["val_roc_auc"])
            ax_depth.plot(
                env_d_x,
                env_d_y,
                color=color,
                linestyle=ls,
                linewidth=2.4,
                label=f"Pooled {front_label.upper()} Front",
                zorder=5,
            )

            sub_c = sub.sort_values(["transpiled_n_cx", "val_roc_auc"], ascending=[True, False])
            env_c_x, env_c_y = [], []
            best_y = -1.0
            for _, rr in sub_c.iterrows():
                if float(rr["val_roc_auc"]) > best_y:
                    env_c_x.append(float(rr["transpiled_n_cx"]))
                    env_c_y.append(float(rr["val_roc_auc"]))
                    best_y = float(rr["val_roc_auc"])
            ax_cx.plot(
                env_c_x,
                env_c_y,
                color=color,
                linestyle=ls,
                linewidth=2.4,
                label=f"Pooled {front_label.upper()} Front",
                zorder=5,
            )

        ax_depth.set_title(f"{kernel.upper()} — ROC-AUC vs. Transpiled Depth", fontsize=15)
        ax_depth.set_xlabel("Transpiled Circuit Depth (Minimize)", fontsize=13)
        ax_depth.set_ylabel("Validation ROC-AUC (Maximize)", fontsize=13)
        ax_depth.grid(axis="both", linestyle="--", alpha=0.7)
        _style_boxed_legend(ax_depth, loc="lower right", fontsize=9)

        ax_cx.set_title(f"{kernel.upper()} — ROC-AUC vs. Transpiled CNOT Count", fontsize=15)
        ax_cx.set_xlabel("Transpiled CNOT Count (Minimize)", fontsize=13)
        ax_cx.set_ylabel("Validation ROC-AUC (Maximize)", fontsize=13)
        ax_cx.grid(axis="both", linestyle="--", alpha=0.7)
        _style_boxed_legend(ax_cx, loc="lower right", fontsize=9)

    fig.suptitle(
        "Experiment 4: Evolutionary Pareto Front Projections on 8-Qubit SUSY",
        fontsize=18,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save_fig_pdf_and_png(fig, figures_dir, "fig01_pareto_front_evolution")


def _plot_fig02_convergence_and_hypervolume(
    history_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, str]:
    """Fig 02: Multi-seed mean ± std convergence for AUC, depth, CNOT, and 2D/3D Hypervolume."""
    sns.set_theme(style="whitegrid")
    metrics_spec = [
        ("best_val_roc_auc", "Best Validation ROC-AUC"),
        ("mean_transpiled_depth", "Mean Transpiled Depth"),
        ("mean_transpiled_n_cx", "Mean Transpiled CNOTs"),
        ("hypervolume_2d", "Normalized 2D Hypervolume"),
        ("hypervolume_3d", "Normalized 3D Hypervolume"),
    ]
    fig, axes = plt.subplots(2, 5, figsize=(24, 9), sharex=True)
    modes = ("single_obj", "pareto_2d", "pareto_3d", "random_search")
    dashes = {
        "single_obj": "-",
        "pareto_2d": "--",
        "pareto_3d": "-",
        "random_search": ":",
    }

    for r_idx, kernel in enumerate(("fqk", "pqk")):
        k_df = history_df[history_df["kernel"] == kernel]
        for c_idx, (col, ylabel) in enumerate(metrics_spec):
            ax = axes[r_idx, c_idx]
            for mode in modes:
                m_df = k_df[k_df["mode_name"] == mode]
                if m_df.empty:
                    continue
                grouped = m_df.groupby("generation")[col]
                gens = np.array(sorted(m_df["generation"].unique()), dtype=np.int64)
                means = grouped.mean().reindex(gens).to_numpy(dtype=np.float64)
                n_seeds = int(m_df["seed"].nunique())
                ax.plot(
                    gens,
                    means,
                    linestyle=dashes[mode],
                    linewidth=2.4,
                    color=MODE_COLORS[mode],
                    label=MODE_DISPLAY_NAMES[mode],
                )
                if n_seeds > 1:
                    stds = grouped.std(ddof=1).reindex(gens).fillna(0.0).to_numpy(dtype=np.float64)
                    ax.fill_between(
                        gens,
                        means - stds,
                        means + stds,
                        color=MODE_COLORS[mode],
                        alpha=0.18,
                    )
            if r_idx == 0:
                ax.set_title(ylabel, fontsize=14)
            if c_idx == 0:
                ax.set_ylabel(f"{kernel.upper()}\n{ylabel}", fontsize=12)
            if r_idx == 1:
                ax.set_xlabel("Generation", fontsize=13)
            ax.grid(axis="both", linestyle="--", alpha=0.7)
            if r_idx == 0 and c_idx == 4:
                _style_boxed_legend(ax, loc="lower right", fontsize=9)

    fig.suptitle(
        "Experiment 4: Multi-Seed Evolutionary Convergence & Hypervolume (GA Modes vs. Random Search)",
        fontsize=18,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return _save_fig_pdf_and_png(fig, figures_dir, "fig02_convergence_and_hypervolume")


def _plot_fig03_holdout_benchmark_comparison(
    holdout_summary_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, str]:
    """Fig 03: Holdout_10k ROC-AUC & Accuracy with 95% bootstrap CIs and generalization gaps."""
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(18, 8), sharey=True)

    focus_roles = [
        "pareto3d_knee",
        "pareto3d_max_perf",
        "pareto3d_min_cx",
        "pareto2d_knee",
        "pareto2d_max_perf",
        "single_obj_best",
        "random_best",
    ]
    selected_ids = (
        [f"ga_pqk_{r}" for r in focus_roles]
        + [f"ga_fqk_{r}" for r in focus_roles]
        + ["classical_rbf"]
    )
    sub = holdout_summary_df[holdout_summary_df["model_id"].isin(selected_ids)].copy()
    sub["_ord"] = sub["model_id"].map({m: i for i, m in enumerate(selected_ids)})
    sub = sub.sort_values("_ord").reset_index(drop=True)

    y_pos = np.arange(len(sub))
    labels = []
    colors = []
    markers = []
    for _, row in sub.iterrows():
        if row["model_id"] == "classical_rbf":
            labels.append("Classical RBF SVM")
            colors.append(OKABE_ITO["black"])
            markers.append("s")
        else:
            k_lbl = str(row["kernel"]).upper()
            r_lbl = ROLE_DISPLAY_NAMES.get(str(row["role"]), str(row["role"]))
            labels.append(f"GA-{k_lbl}: {r_lbl} (d={int(row['transpiled_depth'])}, cx={int(row['transpiled_n_cx'])})")
            colors.append(MODE_COLORS.get(str(row["source_mode"]), OKABE_ITO["blue"]))
            markers.append("D" if row["kernel"] == "pqk" else "o")

    rbf_row = sub[sub["model_id"] == "classical_rbf"].iloc[0]

    for ax, metric_col, low_col, high_col, title_str in (
        (
            axes[0],
            "roc_auc_mean",
            "roc_auc_ci_low",
            "roc_auc_ci_high",
            "Sealed Holdout ROC-AUC (95% Bootstrap CI)",
        ),
        (
            axes[1],
            "accuracy_mean",
            "accuracy_ci_low",
            "accuracy_ci_high",
            "Sealed Holdout Accuracy (95% Bootstrap CI)",
        ),
    ):
        ax.axvline(
            float(rbf_row[metric_col]),
            color=OKABE_ITO["black"],
            linestyle="--",
            linewidth=1.6,
            alpha=0.7,
            label="Classical RBF Reference",
        )
        for idx, row in sub.iterrows():
            val = float(row[metric_col])
            lo = max(0.0, val - float(row[low_col]))
            hi = max(0.0, float(row[high_col]) - val)
            ax.errorbar(
                val,
                y_pos[idx],
                xerr=[[lo], [hi]],
                fmt=markers[idx],
                color=colors[idx],
                markersize=9,
                capsize=4,
                linewidth=2.0,
            )
            if metric_col == "roc_auc_mean" and math.isfinite(float(row["generalization_gap_mean"])):
                gap = float(row["generalization_gap_mean"])
                ax.annotate(
                    f"gap={gap:+.3f}",
                    xy=(val + hi + 0.004, y_pos[idx]),
                    va="center",
                    fontsize=8.5,
                    color="#444444",
                )
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=10)
        ax.invert_yaxis()
        if metric_col == "roc_auc_mean":
            x_lo, x_hi = ax.get_xlim()
            ax.set_xlim(x_lo, x_hi + 0.14 * (x_hi - x_lo))
        ax.set_title(title_str, fontsize=15)
        ax.set_xlabel(
            "Holdout ROC-AUC" if "roc_auc" in metric_col else "Holdout Accuracy",
            fontsize=13,
        )
        ax.grid(axis="both", linestyle="--", alpha=0.7)
        _style_boxed_legend(ax, loc="lower left", fontsize=10)

    fig.suptitle(
        "Experiment 4: Frozen Evolved Circuits vs. Random Search & Classical RBF on Sealed SUSY Holdout",
        fontsize=17,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return _save_fig_pdf_and_png(fig, figures_dir, "fig03_holdout_benchmark_comparison")


def _plot_fig04_kernel_geometry_and_anatomy(
    table04_df: pd.DataFrame,
    per_feature_anatomy: dict[str, dict[str, dict[str, int]]],
    figures_dir: Path,
) -> dict[str, str]:
    """Fig 04: Kernel geometry (Var(K), cKTA, effective rank) & per-feature SUSY gate heatmap."""
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 3, figsize=(22, 7))

    # Panel A: Var(K) vs Centered KTA colored by kernel & shaped by source mode
    ax0 = axes[0]
    for _, row in table04_df.iterrows():
        color = OKABE_ITO["blue"] if row["kernel"] == "fqk" else OKABE_ITO["vermilion"]
        marker = MODE_MARKERS.get(str(row["source_mode"]), "o")
        ax0.scatter(
            float(row["off_diag_var"]),
            float(row["centered_kta"]),
            color=color,
            marker=marker,
            s=110,
            edgecolors=OKABE_ITO["black"],
            linewidths=0.6,
            alpha=0.9,
        )
    # Proxy legend for Panel A
    for lbl, col in (("GA-FQK", OKABE_ITO["blue"]), ("GA-PQK", OKABE_ITO["vermilion"])):
        ax0.scatter([], [], color=col, marker="o", s=90, label=lbl)
    for m_key in ("single_obj", "pareto_2d", "pareto_3d", "random_search"):
        ax0.scatter(
            [],
            [],
            color="#666666",
            marker=MODE_MARKERS[m_key],
            s=80,
            label=MODE_DISPLAY_NAMES[m_key],
        )
    ax0.set_title("Kernel Variance vs. Centered KTA", fontsize=15)
    ax0.set_xlabel("Off-Diagonal Kernel Variance Var(K)", fontsize=13)
    ax0.set_ylabel("Centered Kernel-Target Alignment (cKTA)", fontsize=13)
    ax0.grid(axis="both", linestyle="--", alpha=0.7)
    _style_boxed_legend(ax0, loc="best", fontsize=9.5)

    # Panel B: Effective Rank vs Holdout ROC-AUC
    ax1 = axes[1]
    for _, row in table04_df.iterrows():
        color = OKABE_ITO["blue"] if row["kernel"] == "fqk" else OKABE_ITO["vermilion"]
        marker = MODE_MARKERS.get(str(row["source_mode"]), "o")
        ax1.scatter(
            float(row["effective_rank"]),
            float(row["holdout_roc_auc_mean"]),
            color=color,
            marker=marker,
            s=110,
            edgecolors=OKABE_ITO["black"],
            linewidths=0.6,
            alpha=0.9,
        )
    ax1.set_title("Spectral Effective Rank vs. Holdout AUC", fontsize=15)
    ax1.set_xlabel("Effective Rank exp(H(lambda))", fontsize=13)
    ax1.set_ylabel("Holdout ROC-AUC", fontsize=13)
    ax1.grid(axis="both", linestyle="--", alpha=0.7)

    # Panel C: Per-feature SUSY gate allocation heatmap (native rotations + CNOT participation)
    ax2 = axes[2]
    key_models = [
        m
        for m in (
            "ga_pqk_pareto3d_knee",
            "ga_pqk_pareto2d_knee",
            "ga_pqk_single_obj_best",
            "ga_fqk_pareto3d_knee",
            "ga_fqk_pareto2d_knee",
            "ga_fqk_single_obj_best",
        )
        if m in per_feature_anatomy
    ]
    mat = np.zeros((len(key_models), len(SUSY_LOW_LEVEL_FEATURES)), dtype=np.float64)
    annots = np.empty((len(key_models), len(SUSY_LOW_LEVEL_FEATURES)), dtype=object)
    for r_i, mid in enumerate(key_models):
        for c_i, feat in enumerate(SUSY_LOW_LEVEL_FEATURES):
            f_info = per_feature_anatomy[mid][feat]
            rot_c = int(f_info["native_rotations"])
            cx_c = int(f_info["native_cx_participation"])
            mat[r_i, c_i] = rot_c + cx_c
            annots[r_i, c_i] = f"{rot_c}/{cx_c}"

    row_labels = [
        m.replace("ga_", "GA-").replace("_", " ").replace("best", "").strip().upper()
        for m in key_models
    ]
    col_labels = [SUSY_SHORT_LABELS[f] for f in SUSY_LOW_LEVEL_FEATURES]
    sns.heatmap(
        mat,
        ax=ax2,
        cmap="viridis",
        annot=annots,
        fmt="",
        cbar_kws={"label": "Native Rot + CX Participation"},
        xticklabels=col_labels,
        yticklabels=row_labels,
        linewidths=0.5,
        linecolor="white",
    )
    ax2.set_title("Per-Feature SUSY Allocation (Rot / CX)", fontsize=15)
    ax2.set_xlabel("SUSY Kinematic Observable (Qubits 0–7)", fontsize=13)
    ax2.tick_params(axis="x", rotation=35)

    fig.suptitle(
        "Experiment 4: Evolved Quantum Kernel Geometry & Circuit Anatomy on 8-Qubit SUSY",
        fontsize=18,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig_pdf_and_png(fig, figures_dir, "fig04_evolved_kernel_geometry_and_anatomy")


def _plot_fig05_evolved_learning_curves(
    table05_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, str]:
    """Fig 05: Learning curves (N_train sweep) on holdout_10k vs Classical RBF control."""
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharex=True)

    style_map: dict[str, tuple[str, str, str]] = {
        "ga_pqk_pareto3d_knee": (OKABE_ITO["bluish_green"], "D", "-"),
        "ga_pqk_pareto2d_knee": (OKABE_ITO["blue"], "o", "--"),
        "ga_pqk_single_obj": (OKABE_ITO["vermilion"], "^", "-."),
        "ga_fqk_pareto3d_knee": (OKABE_ITO["reddish_purple"], "v", "-"),
        "ga_fqk_single_obj": (OKABE_ITO["orange"], "P", ":"),
        "classical_rbf": (OKABE_ITO["black"], "s", "--"),
    }

    for ax, mean_col, std_col, ylabel, title in (
        (axes[0], "roc_auc_mean", "roc_auc_std", "Holdout ROC-AUC", "Holdout ROC-AUC vs. Training Size"),
        (axes[1], "accuracy_mean", "accuracy_std", "Holdout Accuracy", "Holdout Accuracy vs. Training Size"),
    ):
        for mid, (color, marker, ls) in style_map.items():
            sub = table05_df[table05_df["model_id"] == mid].sort_values("n_train")
            if sub.empty:
                continue
            xs = sub["n_train"].to_numpy(dtype=np.float64)
            ys = sub[mean_col].to_numpy(dtype=np.float64)
            stds = sub[std_col].to_numpy(dtype=np.float64)
            n_seeds = int(sub["n_seeds"].iloc[0])
            label = str(sub["model_label"].iloc[0])
            ax.plot(
                xs,
                ys,
                color=color,
                marker=marker,
                linestyle=ls,
                linewidth=2.5,
                markersize=9,
                label=label,
            )
            if n_seeds > 1:
                ax.fill_between(xs, ys - stds, ys + stds, color=color, alpha=0.16)

        ax.set_xscale("log")
        xticks = sorted(table05_df["n_train"].unique())
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(int(x)) for x in xticks], fontsize=12)
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel("Training Sample Size (N_train)", fontsize=14)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.set_title(title, fontsize=16)
        ax.grid(axis="both", linestyle="--", alpha=0.7)
        _style_boxed_legend(ax, loc="lower right", fontsize=10)

    fig.suptitle(
        "Experiment 4: Evolved GA-QSVM vs. Classical RBF SVM Learning Curves on Sealed SUSY Holdout",
        fontsize=17,
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig_pdf_and_png(fig, figures_dir, "fig05_evolved_learning_curves")


# ---------------------------------------------------------------------------
# W&B Structured Logging & Artifact Upload
# ---------------------------------------------------------------------------


def _log_exp04_wandb(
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
    figures: dict[str, dict[str, str]],
    wandb_module: Any = None,
) -> dict[str, Any]:
    """Log the 4 subgroup runs and summary artifact under exp04-ga-qsvm-pareto."""
    wandb_mode = os.environ.get("WANDB_MODE", "").strip().lower()
    if not enable_wandb or wandb_mode == "disabled":
        return {"logged": False, "reason": "disabled"}

    if wandb_module is None:
        import wandb as wb
    else:
        wb = wandb_module

    base_cfg = {
        "experiment": EXPERIMENT_NAME,
        "dry_run": dry_run,
        "encoder": summary["encoder"],
        "num_qubits": NUM_QUBITS,
        "hardware": hardware,
    }

    def _df_to_table(df: pd.DataFrame) -> Any:
        if getattr(wb, "Table", None) is None:
            return None
        safe_df = df.head(500).copy()
        rows = [[_json_safe(val) for val in rec] for rec in safe_df.to_numpy().tolist()]
        return wb.Table(columns=list(safe_df.columns), data=rows)

    def _img(rel_png: str) -> Any:
        if getattr(wb, "Image", None) is None:
            return None
        p = output_dir / rel_png
        return wb.Image(str(p)) if p.is_file() else None

    timings = summary["timings"]
    offline_t = timings["offline_search"]
    online_t = timings["online_evaluation"]
    by_km = offline_t["by_kernel_mode"]

    ga_evo_means = [
        by_km[k][m]["evolution_time_s_mean"]
        for k in DEFAULT_KERNELS
        for m in ("single_obj", "pareto_2d", "pareto_3d")
        if k in by_km and m in by_km[k]
    ]
    ga_gen_means = [
        by_km[k][m]["mean_generation_time_s_mean"]
        for k in DEFAULT_KERNELS
        for m in ("single_obj", "pareto_2d", "pareto_3d")
        if k in by_km and m in by_km[k]
    ]
    rand_evo_means = [
        by_km[k]["random_search"]["evolution_time_s_mean"]
        for k in DEFAULT_KERNELS
        if k in by_km and "random_search" in by_km[k]
    ]
    rand_gen_means = [
        by_km[k]["random_search"]["mean_generation_time_s_mean"]
        for k in DEFAULT_KERNELS
        if k in by_km and "random_search" in by_km[k]
    ]

    sg1_timing_payload: dict[str, Any] = {
        "evolution_time_s": float(np.mean(ga_evo_means)) if ga_evo_means else 0.0,
        "mean_generation_time_s": float(np.mean(ga_gen_means)) if ga_gen_means else 0.0,
        "ga_subgroup_wall_time_s": offline_t["ga_subgroup_wall_time_s"],
        "ga_cpu_equiv_time_s": offline_t["ga_cpu_equiv_time_s"],
        "n_jobs_effective": timings["hardware"]["n_jobs_effective"],
    }
    for k in DEFAULT_KERNELS:
        for m in ("single_obj", "pareto_2d", "pareto_3d"):
            if k in by_km and m in by_km[k]:
                sg1_timing_payload[f"{k}_{m}_evolution_time_s_mean"] = by_km[k][m][
                    "evolution_time_s_mean"
                ]
                sg1_timing_payload[f"{k}_{m}_mean_generation_time_s_mean"] = by_km[k][m][
                    "mean_generation_time_s_mean"
                ]

    sg2_timing_payload: dict[str, Any] = {
        "evolution_time_s": float(np.mean(rand_evo_means)) if rand_evo_means else 0.0,
        "mean_generation_time_s": float(np.mean(rand_gen_means)) if rand_gen_means else 0.0,
        "random_subgroup_wall_time_s": offline_t["random_subgroup_wall_time_s"],
        "random_cpu_equiv_time_s": offline_t["random_cpu_equiv_time_s"],
        "n_jobs_effective": timings["hardware"]["n_jobs_effective"],
    }
    for k in DEFAULT_KERNELS:
        if k in by_km and "random_search" in by_km[k]:
            sg2_timing_payload[f"{k}_random_search_evolution_time_s_mean"] = by_km[k][
                "random_search"
            ]["evolution_time_s_mean"]
            sg2_timing_payload[f"{k}_random_search_mean_generation_time_s_mean"] = by_km[k][
                "random_search"
            ]["mean_generation_time_s_mean"]

    subgroup_payloads = [
        (
            "evolution-single-vs-pareto",
            "ga-modes-0-1-2",
            {
                "table01_mode_ablation": _df_to_table(tables["table01"]),
                "fig01_pareto_front_evolution": _img(figures["fig01"]["png"]),
                "fig02_convergence_and_hypervolume": _img(figures["fig02"]["png"]),
                "pqk_pareto3d_hv3d_mean": summary["evolution_highlights"]["pqk_pareto3d_hv3d_mean"],
                "fqk_pareto3d_hv3d_mean": summary["evolution_highlights"]["fqk_pareto3d_hv3d_mean"],
                **sg1_timing_payload,
            },
        ),
        (
            "random-search-ablation",
            "matched-budget",
            {
                "pqk_random_hv3d_mean": summary["evolution_highlights"]["pqk_random_hv3d_mean"],
                "fqk_random_hv3d_mean": summary["evolution_highlights"]["fqk_random_hv3d_mean"],
                **sg2_timing_payload,
            },
        ),
        (
            "frozen-pareto-holdout-eval",
            "holdout-10k-benchmark",
            {
                "table02_pareto_front_catalog": _df_to_table(tables["table02"]),
                "table03_holdout_benchmark": _df_to_table(tables["table03"]),
                "fig03_holdout_benchmark": _img(figures["fig03"]["png"]),
                "best_evolved_pqk_holdout_auc": summary["top_models"]["best_evolved_pqk"][
                    "roc_auc_mean"
                ],
                "best_evolved_fqk_holdout_auc": summary["top_models"]["best_evolved_fqk"][
                    "roc_auc_mean"
                ],
                "classical_rbf_holdout_auc": summary["top_models"]["classical_rbf"][
                    "roc_auc_mean"
                ],
                "holdout_subgroup_wall_time_s": online_t["holdout_subgroup_wall_time_s"],
            },
        ),
        (
            "evolved-circuit-anatomy-and-geometry",
            "anatomy-geometry-lc",
            {
                "table04_kernel_geometry_and_anatomy": _df_to_table(tables["table04"]),
                "table05_evolved_learning_curves": _df_to_table(tables["table05"]),
                "fig04_kernel_geometry_and_anatomy": _img(figures["fig04"]["png"]),
                "fig05_evolved_learning_curves": _img(figures["fig05"]["png"]),
                "anatomy_and_learning_curve_wall_time_s": online_t[
                    "anatomy_and_learning_curve_wall_time_s"
                ],
            },
        ),
    ]

    for job_type, detail, payload in subgroup_payloads:
        sg_run = wb.init(
            entity=wandb_entity,
            project=wandb_project,
            group=wandb_group,
            job_type=job_type,
            name=f"exp04__{job_type}__{detail}__seed{seed}",
            config=_json_safe(base_cfg),
            tags=["exp04", job_type, "dry-run" if dry_run else "full"],
            reinit=True,
        )
        try:
            wb.log({k: v for k, v in payload.items() if v is not None})
            run_summary = getattr(sg_run, "summary", None)
            if run_summary is not None:
                for skey in ("evolution_time_s", "mean_generation_time_s"):
                    if skey in payload and payload[skey] is not None:
                        run_summary[skey] = _json_safe(payload[skey])
        finally:
            wb.finish()

    # Final summary run + artifact upload
    run = wb.init(
        entity=wandb_entity,
        project=wandb_project,
        group=wandb_group,
        job_type="experiment-summary",
        name=f"exp04__summary__results-artifact__seed{seed}",
        config=_json_safe(base_cfg),
        tags=["exp04", "summary", "dry-run" if dry_run else "full"],
        reinit=True,
    )
    try:
        summary_log_payload = _json_safe(
            {
                "summary/best_evolved_pqk_roc_auc": summary["top_models"]["best_evolved_pqk"][
                    "roc_auc_mean"
                ],
                "summary/best_evolved_fqk_roc_auc": summary["top_models"]["best_evolved_fqk"][
                    "roc_auc_mean"
                ],
                "summary/classical_rbf_roc_auc": summary["top_models"]["classical_rbf"][
                    "roc_auc_mean"
                ],
                "summary/evolution_time_s": sg1_timing_payload["evolution_time_s"],
                "summary/mean_generation_time_s": sg1_timing_payload["mean_generation_time_s"],
                "summary/total_offline_wall_time_s": offline_t["total_offline_wall_time_s"],
                "summary/total_offline_cpu_equiv_time_s": offline_t[
                    "total_offline_cpu_equiv_time_s"
                ],
                "summary/holdout_subgroup_wall_time_s": online_t["holdout_subgroup_wall_time_s"],
                "summary/anatomy_and_learning_curve_wall_time_s": online_t[
                    "anatomy_and_learning_curve_wall_time_s"
                ],
                "summary/total_pipeline_wall_time_s": timings["total_pipeline_wall_time_s"],
                "summary/n_jobs_effective": timings["hardware"]["n_jobs_effective"],
            }
        )
        wb.log(summary_log_payload)
        run_summary = getattr(run, "summary", None)
        if run_summary is not None:
            run_summary["evolution_time_s"] = sg1_timing_payload["evolution_time_s"]
            run_summary["mean_generation_time_s"] = sg1_timing_payload["mean_generation_time_s"]
            run_summary["total_offline_wall_time_s"] = offline_t["total_offline_wall_time_s"]
            run_summary["total_offline_cpu_equiv_time_s"] = offline_t[
                "total_offline_cpu_equiv_time_s"
            ]
            run_summary["total_pipeline_wall_time_s"] = timings["total_pipeline_wall_time_s"]
        log_fn = getattr(run, "log_artifact", None) or getattr(wb, "log_artifact", None)
        if getattr(wb, "Artifact", None) is not None and log_fn is not None:
            art = wb.Artifact(
                name=DEFAULT_WANDB_ARTIFACT_NAME,
                type="experiment-results",
                metadata={
                    "experiment": EXPERIMENT_NAME,
                    "dry_run": dry_run,
                    "encoder": summary["encoder"],
                },
            )
            for subdir in ("tables", "figures", "frozen_circuits", "gram_matrices"):
                sub_path = output_dir / subdir
                if sub_path.is_dir():
                    if hasattr(art, "add_dir"):
                        art.add_dir(str(sub_path), name=subdir)
                    else:
                        for f in sorted(sub_path.glob("*")):
                            if f.is_file():
                                art.add_file(str(f), name=f"{subdir}/{f.name}")
            for fname in ("exp04_summary.json", "pareto_circuits_manifest.json"):
                fpath = output_dir / fname
                if fpath.is_file():
                    art.add_file(str(fpath), name=fname)
            log_fn(art)
    finally:
        wb.finish()

    return {"logged": True, "artifact_name": DEFAULT_WANDB_ARTIFACT_NAME}


# ---------------------------------------------------------------------------
# Main Experiment 4 Orchestrator
# ---------------------------------------------------------------------------


def run_ga_qsvm_pareto_experiment(
    *,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    fallback_cache_dir: str | Path = DEFAULT_FALLBACK_CACHE_DIR,
    wandb_artifact: str = DEFAULT_DATASET_ARTIFACT,
    encoder: str = DEFAULT_ENCODER,
    population_size: int | None = None,
    num_generations: int | None = None,
    init_depth: int = DEFAULT_INIT_DEPTH,
    init_cnot: int = DEFAULT_INIT_CNOT,
    prob_mutate: float = DEFAULT_PROB_MUTATE,
    n_jobs: str | int | None = None,
    dry_run: bool = False,
    enable_wandb: bool = True,
    wandb_entity: str = DEFAULT_WANDB_ENTITY,
    wandb_project: str = DEFAULT_WANDB_PROJECT,
    wandb_group: str = DEFAULT_WANDB_GROUP,
    api_factory: Callable[[], Any] | None = None,
    wandb_module: Any = None,
) -> dict[str, Any]:
    """Execute Experiment 4 (exp04-ga-qsvm-pareto): Single-Obj vs 2D/3D Pareto GA-QSVM on SUSY."""
    t0_total = time.perf_counter()

    if encoder not in ANGULAR_ENCODERS:
        raise ValueError(f"Unsupported encoder {encoder!r}. Valid: {ANGULAR_ENCODERS}")

    hardware = resolve_safe_n_jobs(n_jobs)
    if hardware["blas_threads_capped_to_1"]:
        _configure_worker_blas_threads()
    _log_hardware_banner_exp04(hardware)
    eff_jobs = int(hardware["n_jobs_effective"])

    out_root = Path(output_dir)
    tables_dir = out_root / "tables"
    figures_dir = out_root / "figures"
    frozen_dir = out_root / "frozen_circuits"
    gram_dir = out_root / "gram_matrices"
    for directory in (tables_dir, figures_dir, frozen_dir, gram_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # Resolve & verify all 4 SUSY splits via SHA-256
    dataset_bundle = resolve_and_verify_datasets(
        dataset_dir=dataset_dir,
        fallback_cache_dir=fallback_cache_dir,
        wandb_artifact=wandb_artifact,
        api_factory=api_factory,
    )
    X_holdout_full, y_holdout_full = dataset_bundle["splits"]["holdout_10k"]
    X_pool_5k, y_pool_5k = dataset_bundle["splits"]["quantum_5k"]

    # Configure production vs fast dry-run budgets
    if dry_run:
        pop_size = int(population_size if population_size is not None else 8)
        n_gens = int(num_generations if num_generations is not None else 4)
        ga_seeds = [42, 43]
        n_ga_train = 60
        n_ga_val = 40
        n_train_holdout = 60
        seeds_holdout = [42, 43]
        cv_folds = 2
        n_diag = 40
        lc_sizes = [40, 80]
        seeds_lc = [42, 43]
        bootstrap_B = 50
        c_grid = [0.1, 1.0, 10.0]
        pqk_gamma_grid: list[str | float] = ["scale", 0.1, 0.5]
        rbf_gamma_grid: list[str | float] = ["scale", 0.1, 0.5]
        X_test, y_test = sample_stratified(X_holdout_full, y_holdout_full, 120, seed=42)
    else:
        pop_size = int(population_size if population_size is not None else DEFAULT_POPULATION_SIZE)
        n_gens = int(num_generations if num_generations is not None else DEFAULT_NUM_GENERATIONS)
        ga_seeds = list(DEFAULT_GA_SEEDS)
        n_ga_train = 400
        n_ga_val = 200
        n_train_holdout = 1000
        seeds_holdout = list(DEFAULT_GA_SEEDS)
        cv_folds = 5
        n_diag = 400
        lc_sizes = [100, 200, 400, 800, 1000, 2000]
        seeds_lc = list(DEFAULT_GA_SEEDS)
        bootstrap_B = 1000
        c_grid = [0.1, 1.0, 10.0, 100.0]
        pqk_gamma_grid = ["scale", 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
        rbf_gamma_grid = ["scale", 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
        X_test, y_test = X_holdout_full, y_holdout_full

    if pop_size < 4 or pop_size % 4 != 0:
        raise ValueError(f"population_size must be >= 4 and divisible by 4, got {pop_size}.")

    # Subgroup 1: Evolution Single-Objective vs 2D/3D Pareto Front
    print(
        f"[{EXPERIMENT_NAME}] Running Subgroup 1: evolution-single-vs-pareto "
        f"(pop={pop_size}, gens={n_gens}, seeds={len(ga_seeds)}, encoder={encoder}) ..."
    )
    t0_sg1 = time.perf_counter()
    ga_tasks: list[dict[str, Any]] = []
    for kernel in DEFAULT_KERNELS:
        for opt_mode in DEFAULT_OPT_MODES:
            for seed in ga_seeds:
                ga_tasks.append(
                    {
                        "X_pool": X_pool_5k,
                        "y_pool": y_pool_5k,
                        "kernel": kernel,
                        "opt_mode": int(opt_mode),
                        "seed": int(seed),
                        "encoder_name": encoder,
                        "num_qubits": NUM_QUBITS,
                        "population_size": pop_size,
                        "num_generations": n_gens,
                        "init_depth": int(init_depth),
                        "init_cnot": int(init_cnot),
                        "prob_mutate": float(prob_mutate),
                        "n_ga_train": int(n_ga_train),
                        "n_ga_val": int(n_ga_val),
                        "pqk_gamma": 1.0,
                    }
                )
    ga_results = _run_tasks(_ga_evolution_worker, ga_tasks, n_jobs=eff_jobs)
    ga_subgroup_wall_time_s = float(time.perf_counter() - t0_sg1)

    # Subgroup 2: Matched-Budget Random Search Ablation
    print(
        f"[{EXPERIMENT_NAME}] Running Subgroup 2: random-search-ablation "
        f"(budget={pop_size * n_gens} circuits/seed, seeds={len(ga_seeds)}) ..."
    )
    t0_sg2 = time.perf_counter()
    rand_tasks: list[dict[str, Any]] = [
        {
            "X_pool": X_pool_5k,
            "y_pool": y_pool_5k,
            "seed": int(seed),
            "encoder_name": encoder,
            "num_qubits": NUM_QUBITS,
            "population_size": pop_size,
            "num_generations": n_gens,
            "init_depth": int(init_depth),
            "init_cnot": int(init_cnot),
            "n_ga_train": int(n_ga_train),
            "n_ga_val": int(n_ga_val),
            "pqk_gamma": 1.0,
        }
        for seed in ga_seeds
    ]
    random_results = _run_tasks(_random_search_worker, rand_tasks, n_jobs=eff_jobs)
    random_subgroup_wall_time_s = float(time.perf_counter() - t0_sg2)
    total_offline_wall_time_s = float(ga_subgroup_wall_time_s + random_subgroup_wall_time_s)
    ga_cpu_equiv_time_s = float(sum(float(r["evolution_time_s"]) for r in ga_results))
    random_cpu_equiv_time_s = float(sum(float(r["elapsed_s"]) for r in random_results))
    total_offline_cpu_equiv_time_s = float(ga_cpu_equiv_time_s + random_cpu_equiv_time_s)

    all_history_rows = [row for r in ga_results for row in r["history_rows"]] + [
        row for r in random_results for row in r["history_rows"]
    ]
    history_df = pd.DataFrame(all_history_rows)
    history_df.to_csv(tables_dir / "evolution_generation_history.csv", index=False)

    evolution_runs_df = _build_evolution_runs_per_seed_df(history_df)
    evolution_runs_df.to_csv(tables_dir / "evolution_runs_per_seed.csv", index=False)

    table01_df = _build_table01_mode_ablation(history_df)
    write_table_csv_and_tex(
        table01_df,
        tables_dir / "table01_evolution_mode_ablation.csv",
        tables_dir / "table01_evolution_mode_ablation.tex",
        caption=(
            f"Single-objective vs. 2D/3D Pareto GA-QSVM and matched-budget random search ablation "
            f"(pop={pop_size}, gens={n_gens}, {len(ga_seeds)} seeds, encoder={encoder})."
        ),
        label="tab:exp04_evolution_mode_ablation",
        display_columns=[
            "kernel",
            "mode_name",
            "best_val_roc_auc_mean",
            "hypervolume_2d_mean",
            "hypervolume_3d_mean",
            "archive_size_mean",
            "elite_transpiled_depth_mean",
            "elite_transpiled_n_cx_mean",
            "evolution_time_s_mean",
            "evolution_time_s_std",
            "mean_generation_time_s_mean",
        ],
    )

    # Subgroup 3: Frozen Pareto Circuit Export & Sealed Holdout Evaluation
    print(f"[{EXPERIMENT_NAME}] Running Subgroup 3: frozen-pareto-holdout-eval ...")
    t0_sg3 = time.perf_counter()
    export_bundle = _select_and_export_pareto_circuits(
        ga_results,
        random_results,
        frozen_dir=frozen_dir,
        out_root=out_root,
        kernels=DEFAULT_KERNELS,
    )
    representatives = export_bundle["representatives"]
    table02_df = export_bundle["catalog_df"]
    write_table_csv_and_tex(
        table02_df,
        tables_dir / "table02_pareto_front_catalog.csv",
        tables_dir / "table02_pareto_front_catalog.tex",
        caption="Catalog of non-dominated circuits on pooled final 2D and 3D Pareto fronts.",
        label="tab:exp04_pareto_front_catalog",
        display_columns=[
            "kernel",
            "front_type",
            "tags",
            "val_roc_auc",
            "val_accuracy",
            "transpiled_depth",
            "transpiled_n_cx",
            "raw_depth",
            "n_gates",
        ],
    )

    holdout_bundle = _run_subgroup3_holdout_benchmark(
        representatives,
        X_pool_5k,
        y_pool_5k,
        X_test,
        y_test,
        encoder_name=encoder,
        n_train=n_train_holdout,
        seeds=seeds_holdout,
        c_grid=c_grid,
        pqk_gamma_grid=pqk_gamma_grid,
        rbf_gamma_grid=rbf_gamma_grid,
        cv_folds=cv_folds,
        bootstrap_B=bootstrap_B,
        n_jobs=eff_jobs,
    )
    holdout_subgroup_wall_time_s = float(time.perf_counter() - t0_sg3)
    table03_df = holdout_bundle["summary_df"]
    holdout_bundle["per_seed_df"].to_csv(
        tables_dir / "holdout_benchmark_per_seed.csv", index=False
    )
    holdout_bundle["mcnemar_df"].to_csv(
        tables_dir / "statistical_tests_mcnemar_and_bootstrap.csv", index=False
    )
    write_table_csv_and_tex(
        table03_df,
        tables_dir / "table03_holdout_benchmark_comparison.csv",
        tables_dir / "table03_holdout_benchmark_comparison.tex",
        caption=(
            f"Fair holdout evaluation of frozen GA-evolved circuits vs. random search and Classical "
            f"RBF SVM on sealed SUSY holdout (N_train={n_train_holdout}, {len(seeds_holdout)} seeds)."
        ),
        label="tab:exp04_holdout_benchmark_comparison",
        display_columns=[
            "model_id",
            "kernel",
            "transpiled_depth",
            "transpiled_n_cx",
            "roc_auc_mean",
            "accuracy_mean",
            "brier_score_mean",
            "generalization_gap_mean",
            "mcnemar_p_vs_rbf",
            "statevector_time_s_mean",
            "kernel_time_s_mean",
            "fit_time_s_mean",
            "predict_time_s_mean",
            "total_online_time_s_mean",
        ],
    )

    # Subgroup 4: Evolved Circuit Anatomy, Kernel Geometry & Learning Curves
    print(f"[{EXPERIMENT_NAME}] Running Subgroup 4: evolved-circuit-anatomy-and-geometry ...")
    t0_sg4 = time.perf_counter()
    sg4_bundle = _run_subgroup4_anatomy_geometry_and_lc(
        representatives,
        table03_df,
        X_pool_5k,
        y_pool_5k,
        X_test,
        y_test,
        encoder_name=encoder,
        n_diag=n_diag,
        lc_sizes=lc_sizes,
        seeds_lc=seeds_lc,
        c_grid=c_grid,
        pqk_gamma_grid=pqk_gamma_grid,
        rbf_gamma_grid=rbf_gamma_grid,
        cv_folds=cv_folds,
        gram_dir=gram_dir,
        out_root=out_root,
        n_jobs=eff_jobs,
    )
    sg4_wall_time_s = float(time.perf_counter() - t0_sg4)
    table04_df = sg4_bundle["table04_df"]
    table05_df = sg4_bundle["table05_df"]
    sg4_bundle["lc_per_seed_df"].to_csv(
        tables_dir / "evolved_learning_curves_per_seed.csv", index=False
    )
    write_table_csv_and_tex(
        table04_df,
        tables_dir / "table04_kernel_geometry_and_anatomy.csv",
        tables_dir / "table04_kernel_geometry_and_anatomy.tex",
        caption=(
            f"Kernel geometry diagnostics (N_diag={n_diag}) and native gate anatomy of "
            "representative GA-evolved circuits."
        ),
        label="tab:exp04_kernel_geometry_and_anatomy",
        display_columns=[
            "model_id",
            "transpiled_depth",
            "transpiled_n_cx",
            "native_1q_gates",
            "off_diag_var",
            "effective_rank",
            "centered_kta",
            "holdout_roc_auc_mean",
        ],
    )
    write_table_csv_and_tex(
        table05_df,
        tables_dir / "table05_evolved_learning_curves.csv",
        tables_dir / "table05_evolved_learning_curves.tex",
        caption="Evolved GA-QSVM vs. Classical RBF SVM learning curves on sealed SUSY holdout.",
        label="tab:exp04_evolved_learning_curves",
        display_columns=[
            "model_id",
            "n_train",
            "roc_auc_mean",
            "accuracy_mean",
            "brier_score_mean",
            "support_vector_ratio_mean",
            "statevector_time_s_mean",
            "kernel_time_s_mean",
            "fit_time_s_mean",
            "predict_time_s_mean",
            "total_online_time_s_mean",
            "total_online_time_s_std",
        ],
    )

    # Generate all 5 publication-quality figures (PDF + 300 DPI PNG)
    print(f"[{EXPERIMENT_NAME}] Generating 5 publication figures (PDF + 300 DPI PNG) ...")
    figures = {
        "fig01": _plot_fig01_pareto_front_evolution(ga_results, table02_df, figures_dir),
        "fig02": _plot_fig02_convergence_and_hypervolume(history_df, figures_dir),
        "fig03": _plot_fig03_holdout_benchmark_comparison(table03_df, figures_dir),
        "fig04": _plot_fig04_kernel_geometry_and_anatomy(
            table04_df, sg4_bundle["per_feature_anatomy"], figures_dir
        ),
        "fig05": _plot_fig05_evolved_learning_curves(table05_df, figures_dir),
    }

    # Build top-model highlights & evolution highlights
    def _mode_metric(kernel: str, mode_name: str, col: str) -> float:
        sub = table01_df[(table01_df["kernel"] == kernel) & (table01_df["mode_name"] == mode_name)]
        return float(sub[col].iloc[0]) if not sub.empty else math.nan

    pqk_rows = table03_df[table03_df["kernel"] == "pqk"].sort_values("roc_auc_mean", ascending=False)
    fqk_rows = table03_df[table03_df["kernel"] == "fqk"].sort_values("roc_auc_mean", ascending=False)
    rbf_row = table03_df[table03_df["model_id"] == "classical_rbf"].iloc[0]
    best_pqk = pqk_rows.iloc[0]
    best_fqk = fqk_rows.iloc[0]

    evolution_highlights = {
        "pqk_single_obj_auc_mean": _mode_metric("pqk", "single_obj", "best_val_roc_auc_mean"),
        "pqk_pareto2d_hv2d_mean": _mode_metric("pqk", "pareto_2d", "hypervolume_2d_mean"),
        "pqk_pareto3d_hv3d_mean": _mode_metric("pqk", "pareto_3d", "hypervolume_3d_mean"),
        "pqk_random_hv3d_mean": _mode_metric("pqk", "random_search", "hypervolume_3d_mean"),
        "fqk_single_obj_auc_mean": _mode_metric("fqk", "single_obj", "best_val_roc_auc_mean"),
        "fqk_pareto2d_hv2d_mean": _mode_metric("fqk", "pareto_2d", "hypervolume_2d_mean"),
        "fqk_pareto3d_hv3d_mean": _mode_metric("fqk", "pareto_3d", "hypervolume_3d_mean"),
        "fqk_random_hv3d_mean": _mode_metric("fqk", "random_search", "hypervolume_3d_mean"),
        "total_ga_cache_hits": int(sum(r["cache_hits"] for r in ga_results)),
        "total_ga_cache_misses": int(sum(r["cache_misses"] for r in ga_results)),
    }

    offline_by_kernel_mode: dict[str, dict[str, dict[str, Any]]] = {}
    for kernel in DEFAULT_KERNELS:
        offline_by_kernel_mode[kernel] = {}
        for mode_name in ("single_obj", "pareto_2d", "pareto_3d", "random_search"):
            sub = table01_df[
                (table01_df["kernel"] == kernel) & (table01_df["mode_name"] == mode_name)
            ]
            if sub.empty:
                continue
            r0 = sub.iloc[0]
            offline_by_kernel_mode[kernel][mode_name] = {
                "n_seeds": int(r0["n_seeds"]),
                "evolution_time_s_mean": float(r0["evolution_time_s_mean"]),
                "evolution_time_s_std": float(r0["evolution_time_s_std"]),
                "mean_generation_time_s_mean": float(r0["mean_generation_time_s_mean"]),
                "mean_generation_time_s_std": float(r0["mean_generation_time_s_std"]),
                "n_unique_evaluated_mean": float(r0["n_unique_evaluated_mean"]),
                "cache_hit_rate_mean": float(r0["cache_hit_rate_mean"]),
            }

    online_representative_timings: dict[str, dict[str, Any]] = {}
    for _, row in table03_df.iterrows():
        mid = str(row["model_id"])
        online_representative_timings[mid] = {
            "kernel": str(row["kernel"]),
            "role": str(row["role"]),
            "n_train": int(n_train_holdout),
            "statevector_time_s_mean": float(row["statevector_time_s_mean"]),
            "statevector_time_s_std": float(row["statevector_time_s_std"]),
            "kernel_time_s_mean": float(row["kernel_time_s_mean"]),
            "kernel_time_s_std": float(row["kernel_time_s_std"]),
            "fit_time_s_mean": float(row["fit_time_s_mean"]),
            "fit_time_s_std": float(row["fit_time_s_std"]),
            "predict_time_s_mean": float(row["predict_time_s_mean"]),
            "predict_time_s_std": float(row["predict_time_s_std"]),
            "total_online_time_s": float(row["total_online_time_s_mean"]),
            "total_online_time_s_mean": float(row["total_online_time_s_mean"]),
            "total_online_time_s_std": float(row["total_online_time_s_std"]),
        }

    elapsed_total = float(time.perf_counter() - t0_total)
    timings_block: dict[str, Any] = {
        "hardware": {
            "detected_cpus": int(hardware["detected_cpus"]),
            "requested_n_jobs": hardware["requested_n_jobs"],
            "n_jobs_effective": int(eff_jobs),
        },
        "offline_search": {
            "ga_subgroup_wall_time_s": ga_subgroup_wall_time_s,
            "random_subgroup_wall_time_s": random_subgroup_wall_time_s,
            "total_offline_wall_time_s": total_offline_wall_time_s,
            "total_offline_cpu_equiv_time_s": total_offline_cpu_equiv_time_s,
            "total_offline_cpu_equiv_ceiling_s": float(total_offline_wall_time_s * eff_jobs),
            "ga_cpu_equiv_time_s": ga_cpu_equiv_time_s,
            "random_cpu_equiv_time_s": random_cpu_equiv_time_s,
            "by_kernel_mode": offline_by_kernel_mode,
        },
        "online_evaluation": {
            "holdout_subgroup_wall_time_s": holdout_subgroup_wall_time_s,
            "anatomy_and_learning_curve_wall_time_s": sg4_wall_time_s,
            "n_train_reference": int(n_train_holdout),
            "representative_models": online_representative_timings,
        },
        "total_pipeline_wall_time_s": elapsed_total,
    }

    summary: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "dry_run": bool(dry_run),
        "elapsed_total_s": elapsed_total,
        "output_dir": to_repo_relative_path(out_root, fallback_base=out_root),
        "encoder": encoder,
        "hardware": hardware,
        "timings": timings_block,
        "ga_config": {
            "num_qubits": NUM_QUBITS,
            "population_size": pop_size,
            "num_generations": n_gens,
            "early_stopping_enabled": False,
            "init_depth": int(init_depth),
            "init_cnot": int(init_cnot),
            "prob_mutate": float(prob_mutate),
            "ga_seeds": list(ga_seeds),
            "kernels": list(DEFAULT_KERNELS),
            "opt_modes": list(DEFAULT_OPT_MODES),
            "n_ga_train": int(n_ga_train),
            "n_ga_val": int(n_ga_val),
            "hypervolume_reference_box": HV_REF_BOUNDS,
        },
        "dataset_integrity": {
            "source_mode": dataset_bundle["source_mode"],
            "dataset_dir": to_repo_relative_path(
                dataset_bundle["dataset_dir"], fallback_base=out_root
            ),
            "all_checksums_verified": bool(dataset_bundle["all_checksums_verified"]),
            "verified_sha256": dataset_bundle["verified_sha256"],
            "features_used": list(SUSY_LOW_LEVEL_FEATURES),
            "n_qubits": len(SUSY_LOW_LEVEL_FEATURES),
            "n_holdout_evaluated": int(len(y_test)),
        },
        "evolution_highlights": evolution_highlights,
        "top_models": {
            "best_evolved_pqk": {
                "model_id": str(best_pqk["model_id"]),
                "role": str(best_pqk["role"]),
                "roc_auc_mean": float(best_pqk["roc_auc_mean"]),
                "accuracy_mean": float(best_pqk["accuracy_mean"]),
                "brier_score_mean": float(best_pqk["brier_score_mean"]),
                "generalization_gap_mean": float(best_pqk["generalization_gap_mean"]),
                "transpiled_depth": int(best_pqk["transpiled_depth"]),
                "transpiled_n_cx": int(best_pqk["transpiled_n_cx"]),
            },
            "best_evolved_fqk": {
                "model_id": str(best_fqk["model_id"]),
                "role": str(best_fqk["role"]),
                "roc_auc_mean": float(best_fqk["roc_auc_mean"]),
                "accuracy_mean": float(best_fqk["accuracy_mean"]),
                "brier_score_mean": float(best_fqk["brier_score_mean"]),
                "generalization_gap_mean": float(best_fqk["generalization_gap_mean"]),
                "transpiled_depth": int(best_fqk["transpiled_depth"]),
                "transpiled_n_cx": int(best_fqk["transpiled_n_cx"]),
            },
            "classical_rbf": {
                "model_id": "classical_rbf",
                "roc_auc_mean": float(rbf_row["roc_auc_mean"]),
                "accuracy_mean": float(rbf_row["accuracy_mean"]),
                "brier_score_mean": float(rbf_row["brier_score_mean"]),
            },
        },
        "statistical_tests": {
            "bootstrap_B": int(bootstrap_B),
            "bootstrap_ci": holdout_bundle["bootstrap_ci"],
            "mcnemar_tests": holdout_bundle["mcnemar_df"].to_dict(orient="records"),
        },
        "single_worker_reference_timings": holdout_bundle["single_worker_timings"],
        "per_feature_anatomy": sg4_bundle["per_feature_anatomy"],
        "artifacts": {
            "tables": {
                "table01_csv": "tables/table01_evolution_mode_ablation.csv",
                "table01_tex": "tables/table01_evolution_mode_ablation.tex",
                "table02_csv": "tables/table02_pareto_front_catalog.csv",
                "table02_tex": "tables/table02_pareto_front_catalog.tex",
                "table03_csv": "tables/table03_holdout_benchmark_comparison.csv",
                "table03_tex": "tables/table03_holdout_benchmark_comparison.tex",
                "table04_csv": "tables/table04_kernel_geometry_and_anatomy.csv",
                "table04_tex": "tables/table04_kernel_geometry_and_anatomy.tex",
                "table05_csv": "tables/table05_evolved_learning_curves.csv",
                "table05_tex": "tables/table05_evolved_learning_curves.tex",
                "evolution_generation_history_csv": "tables/evolution_generation_history.csv",
                "evolution_runs_per_seed_csv": "tables/evolution_runs_per_seed.csv",
                "holdout_benchmark_per_seed_csv": "tables/holdout_benchmark_per_seed.csv",
                "evolved_learning_curves_per_seed_csv": "tables/evolved_learning_curves_per_seed.csv",
                "statistical_tests_csv": "tables/statistical_tests_mcnemar_and_bootstrap.csv",
            },
            "figures": {
                "fig01_pdf": figures["fig01"]["pdf"],
                "fig01_png": figures["fig01"]["png"],
                "fig02_pdf": figures["fig02"]["pdf"],
                "fig02_png": figures["fig02"]["png"],
                "fig03_pdf": figures["fig03"]["pdf"],
                "fig03_png": figures["fig03"]["png"],
                "fig04_pdf": figures["fig04"]["pdf"],
                "fig04_png": figures["fig04"]["png"],
                "fig05_pdf": figures["fig05"]["pdf"],
                "fig05_png": figures["fig05"]["png"],
            },
            "pareto_circuits_manifest": export_bundle["manifest_path"],
            "frozen_circuits": sorted(
                to_repo_relative_path(p, fallback_base=out_root)
                for p in frozen_dir.glob("*.qpy")
            ),
            "gram_matrices": sorted(sg4_bundle["saved_gram_files"]),
            "summary_json": "exp04_summary.json",
        },
    }

    summary_path = out_root / "exp04_summary.json"
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8")

    wandb_status = _log_exp04_wandb(
        enable_wandb=enable_wandb,
        wandb_entity=wandb_entity,
        wandb_project=wandb_project,
        wandb_group=wandb_group,
        seed=int(ga_seeds[0]),
        dry_run=dry_run,
        hardware=hardware,
        output_dir=out_root,
        summary=summary,
        tables={
            "table01": table01_df,
            "table02": table02_df,
            "table03": table03_df,
            "table04": table04_df,
            "table05": table05_df,
        },
        figures=figures,
        wandb_module=wandb_module,
    )

    return {
        "summary": summary,
        "output_dir": to_repo_relative_path(out_root, fallback_base=out_root),
        "wandb": wandb_status,
    }
