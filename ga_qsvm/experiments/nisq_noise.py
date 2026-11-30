from __future__ import annotations

import contextlib
import json
import math
import os
import pickle
import random
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sympy as sp
from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from ga_qsvm.datasets.susy import SUSY_LOW_LEVEL_FEATURES
from ga_qsvm.experiments.ga_qsvm_pareto import (
    DEFAULT_ENCODER,
    DEFAULT_INIT_CNOT,
    DEFAULT_INIT_DEPTH,
    DEFAULT_KERNELS,
    DEFAULT_PROB_MUTATE,
    HV_REF_BOUNDS,
    NATIVE_BASIS_GATES,
    NUM_QUBITS,
    TRANSPILER_OPT_LEVEL,
    TRANSPILER_SEED,
    ArchiveEntry,
    CircuitEvalRecord,
    ParetoArchive,
    _get_transpiler_pass_manager,
    canonicalize_ga_circuit,
    circuit_canonical_signature,
    circuit_from_qpy_bytes,
    circuit_to_qpy_bytes,
    compute_hypervolume_2d,
    compute_hypervolume_3d,
    draw_ga_internal_split,
    filter_non_dominated_entries,
    load_circuit_qpy,
    save_circuit_qpy,
    select_next_parents,
    select_pareto_knee,
    to_repo_relative_path,
    transpile_and_measure_circuit,
)
from ga_qsvm.experiments.standard_qsvm import (
    ANGULAR_ENCODERS,
    DEFAULT_DATASET_ARTIFACT,
    DEFAULT_DATASET_DIR,
    DEFAULT_FALLBACK_CACHE_DIR,
    DEFAULT_WANDB_ENTITY,
    DEFAULT_WANDB_PROJECT,
    OKABE_ITO,
    VectorizedStatevectorEngine,
    _CompiledGate,
    _compute_classification_metrics,
    _configure_worker_blas_threads,
    _json_safe,
    _run_tasks,
    bootstrap_ci,
    build_feature_map_circuit,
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
from qoop.evolution import crossover as qoop_crossover
from qoop.evolution import divider as qoop_divider
from qoop.evolution import generator as qoop_generator
from qoop.evolution import mutate as qoop_mutate
from qoop.evolution import normalizer as qoop_normalizer
from qoop.evolution.environment_synthesis import MetadataSynthesis

# ---------------------------------------------------------------------------
# Constants & Experimental Taxonomy
# ---------------------------------------------------------------------------

EXPERIMENT_NAME = "exp05-nisq-noise"
DEFAULT_WANDB_GROUP = "exp05-nisq-noise"
DEFAULT_WANDB_ARTIFACT_NAME = "exp05-noise-curves"
DEFAULT_EXP04_ARTIFACT = (
    "isabeln-universidaddistrital/GA-QSVM-SUSY/exp04-ga-qsvm-results:latest"
)
DEFAULT_EXP04_DIR = "results/exp04_ga_qsvm_pareto"
DEFAULT_EXP04_DRY_RUN_DIR = "results/exp04_ga_qsvm_pareto_dry_run"
DEFAULT_EXP04_CACHE_DIR = "results/downloaded/exp04_ga_qsvm_results"
DEFAULT_OUTPUT_DIR = "results/exp05_nisq_noise"
DEFAULT_DRY_RUN_OUTPUT_DIR = "results/exp05_nisq_noise_dry_run"

DEFAULT_DM_BATCH_SIZE = 32
DEFAULT_T_1Q_S = 50e-9
DEFAULT_T_2Q_S = 300e-9

DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
DEFAULT_NA_GA_POPULATION_SIZE = 24
DEFAULT_NA_GA_GENERATIONS = 100

# Frozen Exp 4 roles evaluated in Subgroups 1-3
EXP05_EVOLVED_ROLES: tuple[str, ...] = (
    "single_obj_best",
    "pareto2d_shallow",
    "pareto2d_knee",
    "pareto3d_shallow",
    "pareto3d_knee",
    "pareto3d_min_cx",
    "pareto3d_max_perf",
)

# Fixed-ansatz Exp 3 baselines evaluated in Subgroups 1-3
EXP05_FIXED_BASELINES: tuple[tuple[str, int, str], ...] = (
    ("z_feature_map", 1, "Z-Map (r=1)"),
    ("zz_linear", 1, "ZZ-Lin (r=1)"),
    ("zz_linear", 3, "ZZ-Lin (r=3)"),
    ("efficient_su2_linear", 2, "EffSU2 (r=2)"),
)

# Full production noise grids
FULL_DEPOL_P2Q_GRID: tuple[float, ...] = (0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.10)
FULL_THERMAL_GRID: tuple[tuple[float | None, float | None], ...] = (
    (None, None),
    (400.0, 300.0),
    (200.0, 150.0),
    (100.0, 80.0),
    (50.0, 40.0),
    (20.0, 15.0),
    (10.0, 8.0),
)
FULL_COHERENT_REL_GRID: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
FULL_COHERENT_ADD_GRID: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
FULL_COMBINED_LAMBDA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
FULL_READOUT_EPS_GRID: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50)

# Fast dry-run noise grids (3 levels per channel)
DRY_DEPOL_P2Q_GRID: tuple[float, ...] = (0.0, 0.01, 0.05)
DRY_THERMAL_GRID: tuple[tuple[float | None, float | None], ...] = (
    (None, None),
    (100.0, 80.0),
    (20.0, 15.0),
)
DRY_COHERENT_REL_GRID: tuple[float, ...] = (0.0, 0.05, 0.20)
DRY_COHERENT_ADD_GRID: tuple[float, ...] = (0.0, 0.05, 0.20)
DRY_COMBINED_LAMBDA_GRID: tuple[float, ...] = (0.0, 1.0, 2.0)
DRY_READOUT_EPS_GRID: tuple[float, ...] = (0.0, 0.10, 0.30)

# Visual encoding (Okabe-Ito colorblind-safe)
FAMILY_COLORS: dict[str, str] = {
    "evolved_single": OKABE_ITO["vermilion"],
    "evolved_pareto2d": OKABE_ITO["blue"],
    "evolved_pareto3d": OKABE_ITO["bluish_green"],
    "fixed_baseline": OKABE_ITO["orange"],
    "noise_aware_single": OKABE_ITO["reddish_purple"],
    "noise_aware_pareto3d": OKABE_ITO["sky_blue"],
    "classical_control": OKABE_ITO["black"],
}

ROLE_SHORT_LABELS: dict[str, str] = {
    "single_obj_best": "Single-Obj Best",
    "pareto2d_shallow": "Pareto-2D Shallow",
    "pareto2d_knee": "Pareto-2D Knee",
    "pareto3d_shallow": "Pareto-3D Shallow",
    "pareto3d_knee": "Pareto-3D Knee",
    "pareto3d_min_cx": "Pareto-3D Min-CX",
    "pareto3d_max_perf": "Pareto-3D Max-Perf",
    "noise_aware_single": "Noise-Aware Single",
    "noise_aware_pareto3d": "Noise-Aware Pareto-3D",
    "z_feature_map_r1": "Z-Map (r=1)",
    "zz_linear_r1": "ZZ-Lin (r=1)",
    "zz_linear_r3": "ZZ-Lin (r=3)",
    "efficient_su2_linear_r2": "EffSU2 (r=2)",
    "classical_rbf": "Classical RBF SVM",
}


# ---------------------------------------------------------------------------
# Safe Memory-Aware Hardware Configuration
# ---------------------------------------------------------------------------


def resolve_memory_aware_n_jobs(
    requested: str | int | None = None,
    *,
    cpu_count: int | None = None,
    mem_available_gb: float | None = None,
    per_worker_ram_gb: float = 1.25,
    dm_batch_size: int = DEFAULT_DM_BATCH_SIZE,
) -> dict[str, Any]:
    """Combine CPU-safe worker resolution with a RAM-aware cap for density-matrix workers."""
    if per_worker_ram_gb <= 0.0:
        raise ValueError(f"per_worker_ram_gb must be > 0, got {per_worker_ram_gb}.")
    if dm_batch_size < 1:
        raise ValueError(f"dm_batch_size must be >= 1, got {dm_batch_size}.")

    hw = resolve_safe_n_jobs(requested, cpu_count=cpu_count)
    avail_gb = (
        float(mem_available_gb)
        if mem_available_gb is not None
        else hw.get("mem_available_gb")
    )

    if avail_gb is not None and math.isfinite(avail_gb) and avail_gb > 0.0:
        # Reserve OS / desktop / AnyDesk memory headroom
        os_reserve_gb = min(2.0, 0.25 * avail_gb) if avail_gb > 2.0 else 0.35 * avail_gb
        usable_gb = max(0.25, avail_gb - os_reserve_gb)
        mem_max_workers = max(1, int(math.floor(usable_gb / float(per_worker_ram_gb))))
        cpu_capped = int(hw["n_jobs_effective"])
        effective = max(1, min(cpu_capped, mem_max_workers))
    else:
        mem_max_workers = int(hw["max_safe_workers"])
        effective = int(hw["n_jobs_effective"])

    hw["mem_available_gb"] = round(avail_gb, 2) if avail_gb is not None else None
    hw["per_worker_ram_gb"] = float(per_worker_ram_gb)
    hw["mem_max_workers"] = int(mem_max_workers)
    hw["dm_batch_size"] = int(dm_batch_size)
    hw["n_jobs_effective"] = int(effective)
    hw["blas_threads_capped_to_1"] = bool(effective > 1)
    return hw


def _log_hardware_banner_exp05(hw: dict[str, Any]) -> None:
    mem_str = (
        f"{hw['mem_available_gb']:.1f} GB available / {hw['mem_total_gb']:.1f} GB total"
        if hw.get("mem_total_gb") is not None and hw.get("mem_available_gb") is not None
        else (
            f"{hw['mem_available_gb']:.1f} GB available"
            if hw.get("mem_available_gb") is not None
            else "unknown"
        )
    )
    print(
        f"[{EXPERIMENT_NAME}] Hardware configuration: "
        f"detected_cpus={hw['detected_cpus']}, reserved_cores={hw['reserved_cores']}, "
        f"requested_n_jobs={hw['requested_n_jobs']} ({hw['request_source']}), "
        f"mem_max_workers={hw['mem_max_workers']}, n_jobs_effective={hw['n_jobs_effective']}, "
        f"dm_batch_size={hw['dm_batch_size']}, blas_capped={hw['blas_threads_capped_to_1']}, "
        f"memory={mem_str}"
    )


# ---------------------------------------------------------------------------
# Physical NISQ Noise Model Configuration & Circuit Compilation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NoiseChannelConfig:
    """Exact physical NISQ noise parameters matching Qiskit quantum_info conventions."""

    p_1q: float = 0.0
    p_2q: float = 0.0
    t1_us: float | None = None
    t2_us: float | None = None
    t_1q_s: float = DEFAULT_T_1Q_S
    t_2q_s: float = DEFAULT_T_2Q_S
    delta_rel: float = 0.0
    delta_add: float = 0.0
    readout_eps: float = 0.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.p_1q <= 1.0):
            raise ValueError(f"p_1q must lie in [0, 1], got {self.p_1q}.")
        if not (0.0 <= self.p_2q <= 1.0):
            raise ValueError(f"p_2q must lie in [0, 1], got {self.p_2q}.")
        if not (0.0 <= self.readout_eps <= 0.5):
            raise ValueError(f"readout_eps must lie in [0, 0.5], got {self.readout_eps}.")
        if self.t_1q_s < 0.0 or self.t_2q_s < 0.0:
            raise ValueError("Gate durations t_1q_s and t_2q_s must be non-negative.")

        t1_finite = self.t1_us is not None and math.isfinite(self.t1_us)
        t2_finite = self.t2_us is not None and math.isfinite(self.t2_us)
        if t1_finite or t2_finite:
            if not (t1_finite and t2_finite):
                raise ValueError(
                    "Both t1_us and t2_us must be finite when thermal relaxation is enabled."
                )
            assert self.t1_us is not None and self.t2_us is not None
            if self.t1_us <= 0.0 or self.t2_us <= 0.0:
                raise ValueError(
                    f"Thermal relaxation times must be positive, got T1={self.t1_us}, T2={self.t2_us}."
                )
            if self.t2_us > 2.0 * self.t1_us + 1e-12:
                raise ValueError(
                    f"Physical constraint T2 <= 2*T1 violated: T1={self.t1_us} us, T2={self.t2_us} us."
                )

    @property
    def has_thermal_noise(self) -> bool:
        return self.t1_us is not None and math.isfinite(self.t1_us)

    @property
    def has_incoherent_noise(self) -> bool:
        return (self.p_1q > 0.0) or (self.p_2q > 0.0) or self.has_thermal_noise

    @property
    def is_pure_state_fast_path(self) -> bool:
        return not self.has_incoherent_noise

    @property
    def is_ideal(self) -> bool:
        return (
            (not self.has_incoherent_noise)
            and self.delta_rel == 0.0
            and self.delta_add == 0.0
            and self.readout_eps == 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "p_1q": float(self.p_1q),
            "p_2q": float(self.p_2q),
            "t1_us": float(self.t1_us) if self.has_thermal_noise else None,
            "t2_us": float(self.t2_us) if self.has_thermal_noise else None,
            "t_1q_s": float(self.t_1q_s),
            "t_2q_s": float(self.t_2q_s),
            "delta_rel": float(self.delta_rel),
            "delta_add": float(self.delta_add),
            "readout_eps": float(self.readout_eps),
        }


def make_combined_nisq_config(lam: float) -> NoiseChannelConfig:
    """Construct the combined physical NISQ noise channel scaled by intensity lambda."""
    lam_f = float(lam)
    if lam_f < 0.0:
        raise ValueError(f"Combined NISQ intensity lambda must be >= 0, got {lam_f}.")
    if lam_f == 0.0:
        return NoiseChannelConfig()
    p_2q = min(0.75, 0.01 * lam_f)
    p_1q = 0.1 * p_2q
    t1_us = 100.0 / lam_f
    t2_us = 80.0 / lam_f
    delta_rel = 0.05 * lam_f
    return NoiseChannelConfig(
        p_1q=p_1q,
        p_2q=p_2q,
        t1_us=t1_us,
        t2_us=t2_us,
        t_1q_s=DEFAULT_T_1Q_S,
        t_2q_s=DEFAULT_T_2Q_S,
        delta_rel=delta_rel,
        delta_add=0.0,
        readout_eps=0.0,
    )


def transpile_for_nisq(circuit: QuantumCircuit) -> QuantumCircuit:
    """Deterministically transpile a circuit to native ['rx', 'ry', 'rz', 'cx'] (opt=1, seed=42)."""
    pm = _get_transpiler_pass_manager()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        tqc = pm.run(circuit)
    # Global phase (which may be a symbolic ParameterExpression after P -> RZ decomposition)
    # cancels identically in density matrices, FQK overlaps, and PQK Pauli expectations.
    tqc.global_phase = 0.0
    return tqc


def apply_coherent_error_to_circuit(
    transpiled_circuit: QuantumCircuit,
    *,
    delta_rel: float = 0.0,
    delta_add: float = 0.0,
) -> QuantumCircuit:
    """Transform every native single-qubit rotation angle via theta -> (1 + delta_rel)*theta + delta_add."""
    if delta_rel == 0.0 and delta_add == 0.0:
        return transpiled_circuit
    scale = 1.0 + float(delta_rel)
    shift = float(delta_add)
    perturbed = QuantumCircuit(transpiled_circuit.num_qubits, name=transpiled_circuit.name)
    perturbed.global_phase = 0.0
    for inst in transpiled_circuit.data:
        op = inst.operation
        q_idxs = [transpiled_circuit.find_bit(q).index for q in inst.qubits]
        if op.name in {"rx", "ry", "rz"}:
            new_op = op.copy()
            theta = op.params[0]
            new_op.params = [scale * theta + shift]
            perturbed.append(new_op, q_idxs)
        else:
            perturbed.append(op.copy(), q_idxs)
    return perturbed


def measure_circuit_structure(circuit: QuantumCircuit) -> dict[str, int]:
    """Return consistent structural complexity metrics including n_rotations."""
    stats = transpile_and_measure_circuit(circuit)
    return {
        "raw_depth": int(stats["raw_depth"]),
        "transpiled_depth": int(stats["transpiled_depth"]),
        "transpiled_n_cx": int(stats["transpiled_n_cx"]),
        "n_rotations": int(stats["native_1q_gates"]),
        "n_gates": int(stats["n_gates"]),
        "native_1q_gates": int(stats["native_1q_gates"]),
        "native_total_gates": int(stats["native_total_gates"]),
    }


@dataclass(frozen=True)
class _CompiledAngleOp:
    name: str  # "rx", "ry", "rz"
    qubit: int
    angle_kind: str  # "const", "col", "func"
    angle_payload: Any


@dataclass(frozen=True)
class _CompiledDep2Spec:
    idx00: np.ndarray
    idx01: np.ndarray
    idx10: np.ndarray
    idx11: np.ndarray
    is_adjacent: bool = False
    l_b: int = 1
    r_a: int = 1


@dataclass(frozen=True)
class _CompiledLayer:
    layer_idx: int
    t_layer_s: float
    rz_ops: tuple[_CompiledAngleOp, ...]
    rz_sign_mat: np.ndarray | None
    nondiag_hi_ops: tuple[_CompiledAngleOp, ...]
    nondiag_lo_ops: tuple[_CompiledAngleOp, ...]
    all_1q_qubits: tuple[int, ...]
    cx_pairs: tuple[tuple[int, int], ...]
    cx_perm: np.ndarray | None
    dep2_specs: tuple[_CompiledDep2Spec, ...]
    # Forward semigroup-merged thermal durations per active qubit in this layer
    merged_thermal_dt: dict[int, float]
    # Precomputed off-diagonal damping matrix E_offdiag_layer of shape (D, D) or None
    offdiag_mask: np.ndarray | None
    # Precomputed per-qubit diagonal (00, 11) mixing params (q, c10, c01, has_dep1)
    diag_hi_specs: tuple[tuple[int, float, float, bool], ...]
    diag_lo_specs: tuple[tuple[int, float, float, bool], ...]


def _compile_angle_expr(
    expr: Any,
    param_to_idx: dict[Any, int],
    syms: list[sp.Symbol],
) -> tuple[str, Any]:
    expr_params = getattr(expr, "parameters", None)
    if not expr_params:
        return "const", float(expr)
    if expr in param_to_idx:
        return "col", int(param_to_idx[expr])
    subs_map = {p._symbol_expr: syms[param_to_idx[p]] for p in expr_params}
    sym_expr = expr.sympify().subs(subs_map)
    used_indices = sorted({param_to_idx[p] for p in expr_params})
    used_syms = [syms[k] for k in used_indices]
    fn = sp.lambdify(used_syms, sym_expr, modules="numpy")
    return "func", (used_indices, fn)


def _eval_angle_vector(
    op: _CompiledAngleOp,
    X_batch: np.ndarray,
    *,
    delta_rel: float,
    delta_add: float,
) -> np.ndarray:
    m = X_batch.shape[0]
    if op.angle_kind == "const":
        val = (1.0 + delta_rel) * float(op.angle_payload) + delta_add
        return np.full(m, val, dtype=np.float64)
    if op.angle_kind == "col":
        raw = X_batch[:, int(op.angle_payload)]
        return (1.0 + delta_rel) * raw + delta_add
    used_idx, fn = op.angle_payload
    raw = np.asarray(fn(*[X_batch[:, k] for k in used_idx]), dtype=np.float64)
    if raw.ndim == 0:
        raw = np.full(m, float(raw), dtype=np.float64)
    return (1.0 + delta_rel) * raw + delta_add


def _gate_matrix_2x2(name: str, theta: float) -> np.ndarray:
    half = 0.5 * theta
    c = math.cos(half)
    s = math.sin(half)
    if name == "rx":
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)
    if name == "ry":
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if name == "rz":
        ep = complex(c, s)
        return np.array([[ep.conjugate(), 0.0], [0.0, ep]], dtype=np.complex128)
    raise ValueError(f"Unsupported native 1q gate: {name!r}")


@dataclass(frozen=True)
class _RawCompiledLayer:
    layer_idx: int
    has_cx: bool
    rz_ops: tuple[_CompiledAngleOp, ...]
    rz_sign_mat: np.ndarray | None
    nondiag_hi_ops: tuple[_CompiledAngleOp, ...]
    nondiag_lo_ops: tuple[_CompiledAngleOp, ...]
    all_1q_qubits: tuple[int, ...]
    cx_pairs: tuple[tuple[int, int], ...]
    cx_perm: np.ndarray | None
    touched_qubits: tuple[int, ...]


_PROCESS_BASE_SV_CACHE: dict[tuple[Any, ...], VectorizedStatevectorEngine] = {}
_PROCESS_RAW_LAYERS_CACHE: dict[tuple[Any, ...], list[_RawCompiledLayer]] = {}


def _circuit_cache_key(tqc: QuantumCircuit) -> tuple[Any, ...]:
    """Fast structural+expression key for process-local compiled circuit caching."""
    items: list[tuple[str, tuple[int, ...], str]] = []
    for inst in tqc.data:
        name = inst.operation.name
        if name == "barrier":
            continue
        q_idxs = tuple(tqc.find_bit(q).index for q in inst.qubits)
        p_str = str(inst.operation.params[0]) if inst.operation.params else ""
        items.append((name, q_idxs, p_str))
    return (int(tqc.num_qubits), tuple(items))


def _build_perturbed_sv_engine(
    tqc: QuantumCircuit,
    *,
    delta_rel: float,
    delta_add: float,
) -> VectorizedStatevectorEngine:
    """Return a VectorizedStatevectorEngine with exact perturbed rotation angles (zero SymPy re-parse)."""
    key = _circuit_cache_key(tqc)
    base = _PROCESS_BASE_SV_CACHE.get(key)
    if base is None:
        base = VectorizedStatevectorEngine(tqc, batch_size=512)
        _PROCESS_BASE_SV_CACHE[key] = base
    if delta_rel == 0.0 and delta_add == 0.0:
        return base

    scale = 1.0 + float(delta_rel)
    shift = float(delta_add)
    perturbed_gates: list[_CompiledGate] = []
    for gate in base._compiled_gates:
        if gate.name not in {"rx", "ry", "rz"}:
            perturbed_gates.append(gate)
            continue
        if gate.angle_kind == "const":
            perturbed_gates.append(
                _CompiledGate(
                    gate.name,
                    gate.slices,
                    "const",
                    scale * float(gate.angle_payload) + shift,
                )
            )
        elif gate.angle_kind == "col":
            col_idx = int(gate.angle_payload)
            perturbed_gates.append(
                _CompiledGate(
                    gate.name,
                    gate.slices,
                    "func",
                    ([col_idx], lambda x_col, s=scale, b=shift: s * x_col + b),
                )
            )
        else:
            used_idx, old_fn = gate.angle_payload
            perturbed_gates.append(
                _CompiledGate(
                    gate.name,
                    gate.slices,
                    "func",
                    (
                        used_idx,
                        lambda *args, f=old_fn, s=scale, b=shift: s * np.asarray(f(*args), dtype=np.float64) + b,
                    ),
                )
            )

    clone_eng = object.__new__(VectorizedStatevectorEngine)
    clone_eng.num_qubits = base.num_qubits
    clone_eng.batch_size = base.batch_size
    clone_eng.global_phase = base.global_phase
    clone_eng._compiled_gates = perturbed_gates
    clone_eng._qubit_slices = base._qubit_slices
    return clone_eng


def _get_or_compile_raw_layers(tqc: QuantumCircuit) -> list[_RawCompiledLayer]:
    """Compile DAG layers & symbolic angle functions once per unique circuit per process."""
    key = _circuit_cache_key(tqc)
    cached = _PROCESS_RAW_LAYERS_CACHE.get(key)
    if cached is not None:
        return cached

    n = int(tqc.num_qubits)
    dim = 1 << n
    n_lo = n // 2
    syms = [sp.Symbol(f"x_{k}") for k in range(n)]
    param_to_idx = resolve_circuit_parameter_indices(tqc, num_features=n)
    arange_d = np.arange(dim, dtype=np.int64)

    dag = circuit_to_dag(tqc)
    raw_layers: list[_RawCompiledLayer] = []
    l_cursor = 0
    for layer_dict in dag.layers():
        nodes = [nd for nd in layer_dict["graph"].op_nodes() if nd.op.name != "barrier"]
        if not nodes:
            continue
        rz_ops: list[_CompiledAngleOp] = []
        nondiag_hi: list[_CompiledAngleOp] = []
        nondiag_lo: list[_CompiledAngleOp] = []
        all_1q_qs: list[int] = []
        cx_pairs: list[tuple[int, int]] = []
        touched: set[int] = set()

        for nd in nodes:
            name = nd.op.name
            q_idxs = [tqc.find_bit(qb).index for qb in nd.qargs]
            touched.update(int(q) for q in q_idxs)
            if name == "cx":
                cx_pairs.append((int(q_idxs[0]), int(q_idxs[1])))
            elif name in {"rx", "ry", "rz"}:
                q = int(q_idxs[0])
                all_1q_qs.append(q)
                akind, apayload = _compile_angle_expr(nd.op.params[0], param_to_idx, syms)
                cop = _CompiledAngleOp(name, q, akind, apayload)
                if name == "rz":
                    rz_ops.append(cop)
                elif q >= n_lo:
                    nondiag_hi.append(cop)
                else:
                    nondiag_lo.append(cop)
            else:
                raise ValueError(f"Unexpected non-native gate after transpilation: {name!r}")

        cx_perm: np.ndarray | None = None
        if cx_pairs:
            perm = np.arange(dim, dtype=np.int64)
            for ctrl, targ in cx_pairs:
                mask = (perm & (1 << ctrl)) != 0
                perm[mask] ^= 1 << targ
            cx_perm = perm

        rz_sign_mat: np.ndarray | None = None
        if rz_ops:
            rz_sign_mat = np.empty((len(rz_ops), dim), dtype=np.float64)
            for r_i, op in enumerate(rz_ops):
                bit_one = ((arange_d >> op.qubit) & 1) != 0
                rz_sign_mat[r_i] = np.where(bit_one, 0.5, -0.5)

        raw_layers.append(
            _RawCompiledLayer(
                layer_idx=l_cursor,
                has_cx=bool(cx_pairs),
                rz_ops=tuple(rz_ops),
                rz_sign_mat=rz_sign_mat,
                nondiag_hi_ops=tuple(nondiag_hi),
                nondiag_lo_ops=tuple(nondiag_lo),
                all_1q_qubits=tuple(all_1q_qs),
                cx_pairs=tuple(cx_pairs),
                cx_perm=cx_perm,
                touched_qubits=tuple(sorted(touched)),
            )
        )
        l_cursor += 1

    _PROCESS_RAW_LAYERS_CACHE[key] = raw_layers
    return raw_layers


# ---------------------------------------------------------------------------
# Exact Batched CPTP Density-Matrix & Coherent-Noise Simulation Engine
# ---------------------------------------------------------------------------


class ExactNISQDensityMatrixEngine:
    """Exact deterministic CPTP density-matrix & coherent-noise simulator for n <= 8 qubits.

    Features:
    - Transpiles to native ['rx', 'ry', 'rz', 'cx'] (opt=1, seed=42) and partitions via dag.layers().
    - Pure-state fast path dispatching directly to `VectorizedStatevectorEngine` when incoherent noise is zero.
    - Exact Markovian semigroup idle-decoherence merging (zero approximation, matches naive per-layer
      Qiskit Kraus/SuperOp evolution to machine precision ~1e-15).
    - Nibble-swap high-stride BLAS matmul for 1q gates and T1/dep1 diagonal updates.
    - Memory-bounded streaming extraction of exact Bloch vectors (PQK) and packed Hermitian real
      vectors (FQK Hilbert-Schmidt overlap & state purity), plus O(N) adjoint compute-uncompute FQK.
    """

    def __init__(
        self,
        circuit: QuantumCircuit,
        noise_config: NoiseChannelConfig | None = None,
        *,
        batch_size: int = DEFAULT_DM_BATCH_SIZE,
        already_transpiled: bool = False,
    ) -> None:
        self.noise_config = noise_config or NoiseChannelConfig()
        self.num_qubits = int(circuit.num_qubits)
        self.dim = 1 << self.num_qubits
        self.batch_size = max(1, int(batch_size))
        self.n_lo = self.num_qubits // 2
        self.n_hi = self.num_qubits - self.n_lo
        self.d_lo = 1 << self.n_lo
        self.d_hi = 1 << self.n_hi

        self.transpiled_circuit = (
            circuit if already_transpiled else transpile_for_nisq(circuit)
        )
        # Ensure global_phase is numeric (0.0) so VectorizedStatevectorEngine fast path never sees symbolic phase
        if getattr(self.transpiled_circuit.global_phase, "parameters", None):
            self.transpiled_circuit = self.transpiled_circuit.copy()
            self.transpiled_circuit.global_phase = 0.0
        self.global_phase = float(self.transpiled_circuit.global_phase)

        # Precompute qubit index helpers for fast Bloch extraction and Hermitian packing
        arange_d = np.arange(self.dim, dtype=np.int64)
        self._bloch_idx0: list[np.ndarray] = []
        self._bloch_idx1: list[np.ndarray] = []
        for q in range(self.num_qubits):
            bit = 1 << q
            i0 = arange_d[(arange_d & bit) == 0]
            self._bloch_idx0.append(i0)
            self._bloch_idx1.append(i0 | bit)
        self._triu_r, self._triu_c = np.triu_indices(self.dim, k=1)
        self._sqrt2 = math.sqrt(2.0)

        # Pure-state fast path when incoherent channels are absent (zero SymPy re-compilation!)
        self._sv_engine: VectorizedStatevectorEngine | None = None
        if self.noise_config.is_pure_state_fast_path:
            self._sv_engine = _build_perturbed_sv_engine(
                self.transpiled_circuit,
                delta_rel=self.noise_config.delta_rel,
                delta_add=self.noise_config.delta_add,
            )
            self.layers = []
            self.total_duration_s = 0.0
        else:
            self.layers = self._compile_layers(self.transpiled_circuit)
            self.total_duration_s = float(sum(layer.t_layer_s for layer in self.layers))

    def _compile_layers(self, tqc: QuantumCircuit) -> list[_CompiledLayer]:
        n = self.num_qubits
        dim = self.dim
        cfg = self.noise_config
        raw_layers = _get_or_compile_raw_layers(tqc)

        layer_dts: list[float] = [
            cfg.t_2q_s if rl.has_cx else cfg.t_1q_s for rl in raw_layers
        ]

        # Exact semigroup idle-decoherence merging for forward evolution from |0...0><0...0|
        merged_thermal: list[dict[int, float]] = [{} for _ in raw_layers]
        if cfg.has_thermal_noise and raw_layers:
            for q in range(n):
                touch_layers = [
                    l_idx for l_idx, rl in enumerate(raw_layers) if q in rl.touched_qubits
                ]
                for pos, l_start in enumerate(touch_layers):
                    l_end = (
                        touch_layers[pos + 1]
                        if pos + 1 < len(touch_layers)
                        else len(raw_layers)
                    )
                    merged_thermal[l_start][q] = float(sum(layer_dts[l_start:l_end]))

        arange_d = np.arange(dim, dtype=np.int64)
        xor_bits = arange_d[:, None] ^ arange_d[None, :]
        t1_s = float(cfg.t1_us) * 1e-6 if cfg.has_thermal_noise else math.inf
        t2_s = float(cfg.t2_us) * 1e-6 if cfg.has_thermal_noise else math.inf

        compiled: list[_CompiledLayer] = []
        for l_idx, rl in enumerate(raw_layers):
            dep2_specs: list[_CompiledDep2Spec] = []
            if rl.cx_pairs and cfg.p_2q > 0.0:
                for ctrl, targ in rl.cx_pairs:
                    qa, qb = min(ctrl, targ), max(ctrl, targ)
                    ba, bb = 1 << qa, 1 << qb
                    i00 = arange_d[((arange_d & ba) == 0) & ((arange_d & bb) == 0)]
                    is_adj = qb == qa + 1
                    dep2_specs.append(
                        _CompiledDep2Spec(
                            idx00=i00,
                            idx01=i00 | ba,
                            idx10=i00 | bb,
                            idx11=i00 | ba | bb,
                            is_adjacent=is_adj,
                            l_b=(1 << (n - 2 - qa)) if is_adj else 1,
                            r_a=(1 << qa) if is_adj else 1,
                        )
                    )

            # Build fused off-diagonal damping mask and diagonal (00, 11) mixing specs
            one_q_set = set(rl.all_1q_qubits)
            th_map = merged_thermal[l_idx]
            offdiag_mask: np.ndarray | None = None
            diag_hi_specs: list[tuple[int, float, float, bool]] = []
            diag_lo_specs: list[tuple[int, float, float, bool]] = []

            if cfg.has_incoherent_noise:
                has_any_offdiag = False
                mask_mat = np.ones((dim, dim), dtype=np.float64)
                for q in range(n):
                    p1_q = cfg.p_1q if q in one_q_set else 0.0
                    dt_q = th_map.get(q, 0.0)
                    if p1_q == 0.0 and dt_q == 0.0:
                        continue
                    e1 = math.exp(-dt_q / t1_s) if dt_q > 0.0 else 1.0
                    e2 = math.exp(-dt_q / t2_s) if dt_q > 0.0 else 1.0
                    f_off = (1.0 - p1_q) * e2
                    if f_off < 1.0:
                        has_any_offdiag = True
                        bit_diff = ((xor_bits >> q) & 1) != 0
                        mask_mat[bit_diff] *= f_off
                    c10 = 0.5 * p1_q * e1
                    c01 = 1.0 - (1.0 - 0.5 * p1_q) * e1
                    if c10 > 0.0 or c01 > 0.0:
                        spec = (q, float(c10), float(c01), p1_q > 0.0)
                        if q >= self.n_lo:
                            diag_hi_specs.append(spec)
                        else:
                            diag_lo_specs.append(spec)
                if has_any_offdiag:
                    offdiag_mask = mask_mat

            compiled.append(
                _CompiledLayer(
                    layer_idx=l_idx,
                    t_layer_s=float(layer_dts[l_idx]),
                    rz_ops=rl.rz_ops,
                    rz_sign_mat=rl.rz_sign_mat,
                    nondiag_hi_ops=rl.nondiag_hi_ops,
                    nondiag_lo_ops=rl.nondiag_lo_ops,
                    all_1q_qubits=rl.all_1q_qubits,
                    cx_pairs=rl.cx_pairs,
                    cx_perm=rl.cx_perm,
                    dep2_specs=tuple(dep2_specs),
                    merged_thermal_dt=th_map,
                    offdiag_mask=offdiag_mask,
                    diag_hi_specs=tuple(diag_hi_specs),
                    diag_lo_specs=tuple(diag_lo_specs),
                )
            )
        return compiled

    def _apply_1q_row_in_hi_slot(
        self,
        rho: np.ndarray,
        buf: np.ndarray,
        U: np.ndarray,
        slot_q: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = self.num_qubits
        dim = self.dim
        lr = 1 << (n - 1 - slot_q)
        rr = (1 << slot_q) * dim
        np.matmul(U, rho.reshape(lr, 2, rr), out=buf.reshape(lr, 2, rr))
        return buf, rho

    def _apply_diag_1q_mix_in_hi_slot(
        self,
        rho: np.ndarray,
        slot_q: int,
        c10: float,
        c01: float,
        has_dep1: bool,
    ) -> None:
        n = self.num_qubits
        lr = 1 << (n - 1 - slot_q)
        rc = 1 << slot_q
        vq = rho.reshape(lr, 2, rc, lr, 2, rc)
        r00 = vq[:, 0, :, :, 0, :]
        r11 = vq[:, 1, :, :, 1, :]
        if has_dep1:
            delta = c01 * r11 - c10 * r00
            r00 += delta
            r11 -= delta
        else:
            r00 += c01 * r11
            r11 *= 1.0 - c01

    def _apply_layer0_pure(
        self,
        layer: _CompiledLayer,
        angles_rz: list[tuple[int, float]],
        angles_hi: list[tuple[str, int, float]],
        angles_lo: list[tuple[str, int, float]],
        rho_out: np.ndarray,
    ) -> None:
        """Fast exact Layer-0 unitary application on pure |0...0> statevector before forming rho."""
        n = self.num_qubits
        dim = self.dim
        psi = np.zeros(dim, dtype=np.complex128)
        psi[0] = 1.0
        if angles_rz:
            # On |0...0>, rz(theta)|0> = exp(-i*theta/2)|0> (global phase cancels in |psi><psi|)
            pass
        if angles_hi or angles_lo:
            state = psi.reshape((2,) * n)
            for name, q, th in (*angles_hi, *angles_lo):
                ax = n - 1 - q
                s0 = tuple(0 if i == ax else slice(None) for i in range(n))
                s1 = tuple(1 if i == ax else slice(None) for i in range(n))
                half = 0.5 * th
                c = math.cos(half)
                s = math.sin(half)
                a0 = state[s0].copy()
                a1 = state[s1]
                if name == "rx":
                    state[s0] = c * a0 - 1j * s * a1
                    state[s1] = -1j * s * a0 + c * a1
                else:  # ry
                    state[s0] = c * a0 - s * a1
                    state[s1] = s * a0 + c * a1
        if layer.cx_perm is not None:
            psi = psi[layer.cx_perm]
        np.outer(psi, psi.conj(), out=rho_out)

    def _simulate_single_mixed(
        self,
        sample_idx: int,
        layer_angles: list[
            tuple[
                list[tuple[int, np.ndarray]],
                list[tuple[str, int, np.ndarray]],
                list[tuple[str, int, np.ndarray]],
            ]
        ],
        rho: np.ndarray,
        buf: np.ndarray,
        arange_d: np.ndarray,
    ) -> np.ndarray:
        """Evolve one sample's (D, D) density matrix in-place through all compiled layers."""
        cfg = self.noise_config
        n = self.num_qubits
        dim = self.dim
        d_hi, d_lo = self.d_hi, self.d_lo
        can_nibble_swap = (self.n_hi == self.n_lo) and (n >= 2)

        if not self.layers:
            rho.fill(0.0)
            rho[0, 0] = 1.0
            return rho

        for l_idx, layer in enumerate(self.layers):
            rz_arrs, hi_arrs, lo_arrs = layer_angles[l_idx]

            if l_idx == 0:
                angles_rz0 = [(q, float(arr[sample_idx])) for q, arr in rz_arrs]
                angles_hi0 = [(nm, q, float(arr[sample_idx])) for nm, q, arr in hi_arrs]
                angles_lo0 = [(nm, q, float(arr[sample_idx])) for nm, q, arr in lo_arrs]
                self._apply_layer0_pure(layer, angles_rz0, angles_hi0, angles_lo0, rho)
            else:
                # 1a. Diagonal RZ gates via precomputed sign matrix
                if rz_arrs and layer.rz_sign_mat is not None:
                    thetas = np.fromiter(
                        (float(arr[sample_idx]) for _, arr in rz_arrs),
                        dtype=np.float64,
                        count=len(rz_arrs),
                    )
                    phase_angle = thetas @ layer.rz_sign_mat
                    phases = np.exp(1j * phase_angle)
                    rho *= phases[:, None]
                    rho *= phases.conj()[None, :]

                # 1b. Non-diagonal 1q gates (RX/RY) using fast high-stride BLAS matmul + transpose
                if hi_arrs or lo_arrs:
                    u_hi_list = [
                        (q, _gate_matrix_2x2(nm, float(arr[sample_idx])))
                        for nm, q, arr in hi_arrs
                    ]
                    u_lo_list = [
                        (q, _gate_matrix_2x2(nm, float(arr[sample_idx])))
                        for nm, q, arr in lo_arrs
                    ]

                    # Row pass
                    for q, U in u_hi_list:
                        rho, buf = self._apply_1q_row_in_hi_slot(rho, buf, U, q)
                    if u_lo_list:
                        if can_nibble_swap:
                            np.copyto(
                                buf.reshape(d_lo, d_hi, dim),
                                rho.reshape(d_hi, d_lo, dim).transpose(1, 0, 2),
                            )
                            rho, buf = buf, rho
                            for q, U in u_lo_list:
                                rho, buf = self._apply_1q_row_in_hi_slot(
                                    rho, buf, U, q + self.n_lo
                                )
                            np.copyto(
                                buf.reshape(d_hi, d_lo, dim),
                                rho.reshape(d_lo, d_hi, dim).transpose(1, 0, 2),
                            )
                            rho, buf = buf, rho
                        else:
                            for q, U in u_lo_list:
                                rho, buf = self._apply_1q_row_in_hi_slot(rho, buf, U, q)

                    # Transpose to turn col pass into high-stride row pass
                    np.copyto(buf, rho.T)
                    rho, buf = buf, rho

                    for q, U in u_hi_list:
                        rho, buf = self._apply_1q_row_in_hi_slot(rho, buf, U.conj(), q)
                    if u_lo_list:
                        if can_nibble_swap:
                            np.copyto(
                                buf.reshape(d_lo, d_hi, dim),
                                rho.reshape(d_hi, d_lo, dim).transpose(1, 0, 2),
                            )
                            rho, buf = buf, rho
                            for q, U in u_lo_list:
                                rho, buf = self._apply_1q_row_in_hi_slot(
                                    rho, buf, U.conj(), q + self.n_lo
                                )
                            np.copyto(
                                buf.reshape(d_hi, d_lo, dim),
                                rho.reshape(d_lo, d_hi, dim).transpose(1, 0, 2),
                            )
                            rho, buf = buf, rho
                        else:
                            for q, U in u_lo_list:
                                rho, buf = self._apply_1q_row_in_hi_slot(
                                    rho, buf, U.conj(), q
                                )

                    np.copyto(buf, rho.T)
                    rho, buf = buf, rho

                # 1c. CX gates via exact basis permutation
                if layer.cx_perm is not None:
                    perm = layer.cx_perm
                    np.take(rho, perm, axis=0, out=buf)
                    np.take(buf, perm, axis=1, out=rho)

            # 2. 2-qubit depolarizing channel after CX gates
            if layer.dep2_specs:
                p2 = cfg.p_2q
                keep2 = 1.0 - p2
                scale2 = 0.25 * p2
                for spec in layer.dep2_specs:
                    if spec.is_adjacent:
                        v = rho.reshape(spec.l_b, 4, spec.r_a, spec.l_b, 4, spec.r_a)
                        tr2 = (
                            v[:, 0, :, :, 0, :]
                            + v[:, 1, :, :, 1, :]
                            + v[:, 2, :, :, 2, :]
                            + v[:, 3, :, :, 3, :]
                        )
                        rho *= keep2
                        add = scale2 * tr2
                        v[:, 0, :, :, 0, :] += add
                        v[:, 1, :, :, 1, :] += add
                        v[:, 2, :, :, 2, :] += add
                        v[:, 3, :, :, 3, :] += add
                    else:
                        i00, i01, i10, i11 = spec.idx00, spec.idx01, spec.idx10, spec.idx11
                        tr2 = (
                            rho[i00[:, None], i00]
                            + rho[i01[:, None], i01]
                            + rho[i10[:, None], i10]
                            + rho[i11[:, None], i11]
                        )
                        rho *= keep2
                        add = scale2 * tr2
                        rho[i00[:, None], i00] += add
                        rho[i01[:, None], i01] += add
                        rho[i10[:, None], i10] += add
                        rho[i11[:, None], i11] += add

            # 3. Single-pass off-diagonal damping (fused dep1 + T2)
            if layer.offdiag_mask is not None:
                rho *= layer.offdiag_mask

            # 4. Diagonal (00, 11) mixing (fused dep1 + semigroup-merged T1)
            for q, c10, c01, has_dep1 in layer.diag_hi_specs:
                self._apply_diag_1q_mix_in_hi_slot(rho, q, c10, c01, has_dep1)
            if layer.diag_lo_specs:
                if can_nibble_swap:
                    np.copyto(
                        buf.reshape(d_lo, d_hi, d_lo, d_hi),
                        rho.reshape(d_hi, d_lo, d_hi, d_lo).transpose(1, 0, 3, 2),
                    )
                    rho, buf = buf, rho
                    for q, c10, c01, has_dep1 in layer.diag_lo_specs:
                        self._apply_diag_1q_mix_in_hi_slot(
                            rho, q + self.n_lo, c10, c01, has_dep1
                        )
                    np.copyto(
                        buf.reshape(d_hi, d_lo, d_hi, d_lo),
                        rho.reshape(d_lo, d_hi, d_lo, d_hi).transpose(1, 0, 3, 2),
                    )
                    rho, buf = buf, rho
                else:
                    for q, c10, c01, has_dep1 in layer.diag_lo_specs:
                        self._apply_diag_1q_mix_in_hi_slot(rho, q, c10, c01, has_dep1)

        return rho

    def _precompute_batch_angles(
        self, X_batch: np.ndarray
    ) -> list[
        tuple[
            list[tuple[int, np.ndarray]],
            list[tuple[str, int, np.ndarray]],
            list[tuple[str, int, np.ndarray]],
        ]
    ]:
        cfg = self.noise_config
        out = []
        for layer in self.layers:
            rz_arrs = [
                (
                    op.qubit,
                    _eval_angle_vector(
                        op, X_batch, delta_rel=cfg.delta_rel, delta_add=cfg.delta_add
                    ),
                )
                for op in layer.rz_ops
            ]
            hi_arrs = [
                (
                    op.name,
                    op.qubit,
                    _eval_angle_vector(
                        op, X_batch, delta_rel=cfg.delta_rel, delta_add=cfg.delta_add
                    ),
                )
                for op in layer.nondiag_hi_ops
            ]
            lo_arrs = [
                (
                    op.name,
                    op.qubit,
                    _eval_angle_vector(
                        op, X_batch, delta_rel=cfg.delta_rel, delta_add=cfg.delta_add
                    ),
                )
                for op in layer.nondiag_lo_ops
            ]
            out.append((rz_arrs, hi_arrs, lo_arrs))
        return out

    def simulate_density_matrices(self, X: np.ndarray) -> np.ndarray:
        """Compute exact complex128 density matrices of shape (N, 2**n, 2**n)."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != self.num_qubits:
            raise ValueError(
                f"Expected input X of shape (N, {self.num_qubits}), got {arr.shape}."
            )
        if self._sv_engine is not None:
            psi = self._sv_engine.simulate_statevectors(arr)
            return psi[:, :, None] * psi[:, None, :].conj()

        n_samples = arr.shape[0]
        dim = self.dim
        out = np.empty((n_samples, dim, dim), dtype=np.complex128)
        rho_work = np.empty((dim, dim), dtype=np.complex128)
        buf_work = np.empty((dim, dim), dtype=np.complex128)
        arange_d = np.arange(dim, dtype=np.int64)

        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            xb = arr[start:end]
            layer_angles = self._precompute_batch_angles(xb)
            for local_i in range(end - start):
                rho_final = self._simulate_single_mixed(
                    local_i, layer_angles, rho_work, buf_work, arange_d
                )
                out[start + local_i] = rho_final
                rho_work = rho_final
        return out

    def density_matrix_to_bloch(self, rho: np.ndarray) -> np.ndarray:
        """Extract exact single-qubit (<X_k>, <Y_k>, <Z_k>) expectations of shape (3*n,) from one (D, D) rho."""
        n = self.num_qubits
        diag = np.diagonal(rho).real
        bloch = np.empty(3 * n, dtype=np.float64)
        for q in range(n):
            i0 = self._bloch_idx0[q]
            i1 = self._bloch_idx1[q]
            rho10 = np.sum(rho[i1, i0])
            bloch[3 * q] = 2.0 * float(rho10.real)
            bloch[3 * q + 1] = 2.0 * float(rho10.imag)
            bloch[3 * q + 2] = float(np.sum(diag[i0]) - np.sum(diag[i1]))
        return bloch

    def density_matrices_to_bloch(self, rhos: np.ndarray) -> np.ndarray:
        """Extract exact single-qubit (<X_k>, <Y_k>, <Z_k>) expectations of shape (N, 3*n)."""
        n = self.num_qubits
        m = rhos.shape[0]
        diag = np.diagonal(rhos, axis1=1, axis2=2).real
        bloch = np.empty((m, 3 * n), dtype=np.float64)
        for q in range(n):
            i0 = self._bloch_idx0[q]
            i1 = self._bloch_idx1[q]
            rho10 = np.sum(rhos[:, i1, i0], axis=1)
            bloch[:, 3 * q] = 2.0 * rho10.real
            bloch[:, 3 * q + 1] = 2.0 * rho10.imag
            bloch[:, 3 * q + 2] = np.sum(diag[:, i0], axis=1) - np.sum(diag[:, i1], axis=1)
        return bloch

    def density_matrix_to_packed_real(self, rho: np.ndarray) -> np.ndarray:
        """Pack Hermitian (D, D) rho into a real vector v of length D^2 preserving Tr(A B) = v(A) . v(B)."""
        dim = self.dim
        n_triu = self._triu_r.size
        v = np.empty(dim * dim, dtype=np.float64)
        v[:dim] = np.diagonal(rho).real
        upper = rho[self._triu_r, self._triu_c]
        v[dim : dim + n_triu] = self._sqrt2 * upper.real
        v[dim + n_triu :] = self._sqrt2 * upper.imag
        return v

    def extract_train_state(
        self,
        X_train: np.ndarray,
        *,
        need_fqk: bool = True,
        need_pqk: bool = True,
    ) -> dict[str, Any]:
        """Stream X_train in bounded batches to compute training Gram / Bloch features and purities."""
        arr = np.asarray(X_train, dtype=np.float64)
        n_samples = arr.shape[0]
        if self._sv_engine is not None:
            t0_sv = time.perf_counter()
            psi = self._sv_engine.simulate_statevectors(arr)
            sv_time = time.perf_counter() - t0_sv

            t0_bloch = time.perf_counter()
            R = self._sv_engine.statevectors_to_1rdm_pauli(psi) if need_pqk else None
            bloch_time = (time.perf_counter() - t0_bloch) if need_pqk else 0.0

            t0_fqk = time.perf_counter()
            K_fqk = compute_fqk_kernel(psi, psi) if need_fqk else None
            fqk_k_time = (time.perf_counter() - t0_fqk) if need_fqk else 0.0

            purities = np.ones(n_samples, dtype=np.float64)
            return {
                "is_pure": True,
                "psi_train": psi,
                "V_train": None,
                "R_train": R,
                "K_fqk_train": K_fqk,
                "purities": purities,
                "density_matrix_time_s": 0.0,
                "statevector_time_s": float(sv_time),
                "fqk_kernel_time_s": float(fqk_k_time),
                "pqk_bloch_time_s": float(bloch_time),
            }

        dim = self.dim
        t0_dm = time.perf_counter()
        V_train = (
            np.empty((n_samples, dim * dim), dtype=np.float64) if need_fqk else None
        )
        R_train = (
            np.empty((n_samples, 3 * self.num_qubits), dtype=np.float64)
            if need_pqk
            else None
        )
        purities = np.empty(n_samples, dtype=np.float64)
        rho_work = np.empty((dim, dim), dtype=np.complex128)
        buf_work = np.empty((dim, dim), dtype=np.complex128)
        arange_d = np.arange(dim, dtype=np.int64)

        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            xb = arr[start:end]
            layer_angles = self._precompute_batch_angles(xb)
            for local_i in range(end - start):
                idx = start + local_i
                rho_final = self._simulate_single_mixed(
                    local_i, layer_angles, rho_work, buf_work, arange_d
                )
                rho_work = rho_final
                if R_train is not None:
                    R_train[idx] = self.density_matrix_to_bloch(rho_final)
                if V_train is not None:
                    v = self.density_matrix_to_packed_real(rho_final)
                    V_train[idx] = v
                    purities[idx] = float(np.dot(v, v))
                else:
                    # Exact purity Tr(rho^2) = sum(|rho_ij|^2) for Hermitian rho
                    purities[idx] = float(
                        np.sum(rho_final.real * rho_final.real + rho_final.imag * rho_final.imag)
                    )
        dm_time = time.perf_counter() - t0_dm

        t0_fqk = time.perf_counter()
        K_fqk = (
            np.clip(V_train @ V_train.T, 0.0, 1.0).astype(np.float64, copy=False)
            if V_train is not None
            else None
        )
        fqk_k_time = (time.perf_counter() - t0_fqk) if V_train is not None else 0.0
        return {
            "is_pure": False,
            "psi_train": None,
            "V_train": V_train,
            "R_train": R_train,
            "K_fqk_train": K_fqk,
            "purities": purities,
            "density_matrix_time_s": float(dm_time),
            "statevector_time_s": 0.0,
            "fqk_kernel_time_s": float(fqk_k_time),
            "pqk_bloch_time_s": 0.0,
        }

    def stream_test_state(
        self,
        X_test: np.ndarray,
        train_state: dict[str, Any],
        *,
        need_fqk: bool = True,
        need_pqk: bool = True,
    ) -> dict[str, Any]:
        """Memory-safe streaming evaluation of X_test against cached training representations."""
        arr = np.asarray(X_test, dtype=np.float64)
        n_test = arr.shape[0]
        if self._sv_engine is not None and train_state["is_pure"]:
            t0_sv = time.perf_counter()
            psi_te = self._sv_engine.simulate_statevectors(arr)
            sv_time = time.perf_counter() - t0_sv

            t0_bloch = time.perf_counter()
            R_te = self._sv_engine.statevectors_to_1rdm_pauli(psi_te) if need_pqk else None
            bloch_time = (time.perf_counter() - t0_bloch) if need_pqk else 0.0

            t0_fqk = time.perf_counter()
            K_fqk_te = (
                compute_fqk_kernel(psi_te, train_state["psi_train"])
                if need_fqk
                else None
            )
            fqk_k_time = (time.perf_counter() - t0_fqk) if need_fqk else 0.0
            return {
                "R_test": R_te,
                "K_fqk_test": K_fqk_te,
                "purities": np.ones(n_test, dtype=np.float64),
                "density_matrix_time_s": 0.0,
                "statevector_time_s": float(sv_time),
                "fqk_kernel_time_s": float(fqk_k_time),
                "pqk_bloch_time_s": float(bloch_time),
            }

        t0_dm = time.perf_counter()
        V_train = train_state["V_train"]
        if need_fqk and V_train is None:
            # Handle ideal-train -> noisy-test crossover if train_state was pure
            psi_tr = train_state["psi_train"]
            V_train = np.empty((psi_tr.shape[0], self.dim * self.dim), dtype=np.float64)
            for i in range(psi_tr.shape[0]):
                rho_tr = np.outer(psi_tr[i], psi_tr[i].conj())
                V_train[i] = self.density_matrix_to_packed_real(rho_tr)

        dim = self.dim
        n_train = int(V_train.shape[0]) if V_train is not None else 0
        K_fqk_te = np.empty((n_test, n_train), dtype=np.float64) if need_fqk else None
        R_te = (
            np.empty((n_test, 3 * self.num_qubits), dtype=np.float64)
            if need_pqk
            else None
        )
        purities = np.empty(n_test, dtype=np.float64)
        rho_work = np.empty((dim, dim), dtype=np.complex128)
        buf_work = np.empty((dim, dim), dtype=np.complex128)
        arange_d = np.arange(dim, dtype=np.int64)
        fqk_k_time = 0.0

        for start in range(0, n_test, self.batch_size):
            end = min(start + self.batch_size, n_test)
            m = end - start
            xb = arr[start:end]
            layer_angles = self._precompute_batch_angles(xb)
            v_chunk = np.empty((m, dim * dim), dtype=np.float64) if need_fqk else None
            for local_i in range(m):
                idx = start + local_i
                rho_final = self._simulate_single_mixed(
                    local_i, layer_angles, rho_work, buf_work, arange_d
                )
                rho_work = rho_final
                if R_te is not None:
                    R_te[idx] = self.density_matrix_to_bloch(rho_final)
                if v_chunk is not None:
                    v = self.density_matrix_to_packed_real(rho_final)
                    v_chunk[local_i] = v
                    purities[idx] = float(np.dot(v, v))
                else:
                    purities[idx] = float(
                        np.sum(rho_final.real * rho_final.real + rho_final.imag * rho_final.imag)
                    )
            if K_fqk_te is not None and v_chunk is not None and V_train is not None:
                t0_k_chunk = time.perf_counter()
                K_fqk_te[start:end] = np.clip(v_chunk @ V_train.T, 0.0, 1.0)
                fqk_k_time += time.perf_counter() - t0_k_chunk
            del v_chunk

        dm_time = max(0.0, (time.perf_counter() - t0_dm) - fqk_k_time)
        return {
            "R_test": R_te,
            "K_fqk_test": K_fqk_te,
            "purities": purities,
            "density_matrix_time_s": float(dm_time),
            "statevector_time_s": 0.0,
            "fqk_kernel_time_s": float(fqk_k_time),
            "pqk_bloch_time_s": 0.0,
        }

    def compute_noisy_compute_uncompute_fqk(self, X: np.ndarray) -> np.ndarray:
        """Exact O(N) noisy compute-uncompute kernel Tr(|0^n><0^n| E_{U^dagger(x_j)}(rho(x_i))).

        Uses the exact Hilbert-Schmidt adjoint (Heisenberg picture):
            Tr(|0^n><0^n| E_{U^dagger(x_j)}(rho(x_i))) = Tr(E^dagger_{U^dagger(x_j)}(|0^n><0^n|) rho(x_i)),
        reducing O(N^2) simulations to O(N) while matching explicit pairwise evolution to machine precision.
        """
        arr = np.asarray(X, dtype=np.float64)
        n_samples = arr.shape[0]
        if self._sv_engine is not None:
            psi = self._sv_engine.simulate_statevectors(arr)
            return compute_fqk_kernel(psi, psi)

        # Forward pass: rho(x_i)
        train_state = self.extract_train_state(arr, need_fqk=True, need_pqk=False)
        V_fwd = train_state["V_train"]
        assert V_fwd is not None

        # Adjoint pass on U^dagger(x_j) transpiled to native basis with the same physical noise
        inv_circ = transpile_for_nisq(self.transpiled_circuit.inverse())
        inv_engine = ExactNISQDensityMatrixEngine(
            inv_circ,
            self.noise_config,
            batch_size=self.batch_size,
            already_transpiled=True,
        )
        V_adj = inv_engine._simulate_adjoint_zero_projector_packed(arr)
        K_cu = np.clip(V_fwd @ V_adj.T, 0.0, 1.0)
        return K_cu.astype(np.float64, copy=False)

    def _simulate_adjoint_zero_projector_packed(self, X: np.ndarray) -> np.ndarray:
        """Compute packed real vectors of E^dagger_{U(x)}(|0^n><0^n|) for exact O(N) compute-uncompute."""
        arr = np.asarray(X, dtype=np.float64)
        n_samples = arr.shape[0]
        n = self.num_qubits
        dim = self.dim
        cfg = self.noise_config
        t1_s = float(cfg.t1_us) * 1e-6 if cfg.has_thermal_noise else math.inf
        t2_s = float(cfg.t2_us) * 1e-6 if cfg.has_thermal_noise else math.inf

        arange_d = np.arange(dim, dtype=np.int64)
        xor_bits = arange_d[:, None] ^ arange_d[None, :]
        popcnt = np.zeros((dim, dim), dtype=np.int32)
        for q in range(n):
            popcnt += ((xor_bits >> q) & 1).astype(np.int32)

        V_out = np.empty((n_samples, dim * dim), dtype=np.float64)
        M = np.empty((dim, dim), dtype=np.complex128)
        buf = np.empty((dim, dim), dtype=np.complex128)

        for start in range(0, n_samples, self.batch_size):
            end = min(start + self.batch_size, n_samples)
            xb = arr[start:end]
            layer_angles = self._precompute_batch_angles(xb)
            for local_i in range(end - start):
                M.fill(0.0)
                M[0, 0] = 1.0
                # Adjoint executes layers in REVERSE order: L_1^dag o ... o L_K^dag
                # Within each layer: U^dag o dep1^dag o dep2^dag o thermal^dag
                for l_idx in range(len(self.layers) - 1, -1, -1):
                    layer = self.layers[l_idx]
                    rz_arrs, hi_arrs, lo_arrs = layer_angles[l_idx]

                    # 1. thermal^dagger on ALL n qubits (for duration t_layer_s)
                    if cfg.has_thermal_noise:
                        e1 = math.exp(-layer.t_layer_s / t1_s)
                        e2 = math.exp(-layer.t_layer_s / t2_s)
                        pr = 1.0 - e1
                        M *= e2 ** popcnt
                        for q in range(n):
                            lr = 1 << (n - 1 - q)
                            rc = 1 << q
                            vq = M.reshape(lr, 2, rc, lr, 2, rc)
                            r00 = vq[:, 0, :, :, 0, :]
                            r11 = vq[:, 1, :, :, 1, :]
                            r11 *= e1
                            r11 += pr * r00

                    # 2. dep2^dagger = dep2 (self-adjoint)
                    if layer.dep2_specs:
                        p2 = cfg.p_2q
                        keep2 = 1.0 - p2
                        scale2 = 0.25 * p2
                        for spec in layer.dep2_specs:
                            i00, i01, i10, i11 = (
                                spec.idx00,
                                spec.idx01,
                                spec.idx10,
                                spec.idx11,
                            )
                            tr2 = (
                                M[i00[:, None], i00]
                                + M[i01[:, None], i01]
                                + M[i10[:, None], i10]
                                + M[i11[:, None], i11]
                            )
                            M *= keep2
                            add = scale2 * tr2
                            M[i00[:, None], i00] += add
                            M[i01[:, None], i01] += add
                            M[i10[:, None], i10] += add
                            M[i11[:, None], i11] += add

                    # 3. dep1^dagger = dep1 (self-adjoint) on all 1q active qubits
                    if cfg.p_1q > 0.0 and layer.all_1q_qubits:
                        p1 = cfg.p_1q
                        half_p1 = 0.5 * p1
                        keep1 = 1.0 - p1
                        for q in layer.all_1q_qubits:
                            lr = 1 << (n - 1 - q)
                            rc = 1 << q
                            vq = M.reshape(lr, 2, rc, lr, 2, rc)
                            r00 = vq[:, 0, :, :, 0, :]
                            r11 = vq[:, 1, :, :, 1, :]
                            delta = half_p1 * (r11 - r00)
                            r00 += delta
                            r11 -= delta
                            vq[:, 0, :, :, 1, :] *= keep1
                            vq[:, 1, :, :, 0, :] *= keep1

                    # 4. U^dagger(M) = U^dagger M U (invert angles, CX is self-adjoint)
                    if layer.cx_perm is not None:
                        perm = layer.cx_perm
                        np.take(M, perm, axis=0, out=buf)
                        np.take(buf, perm, axis=1, out=M)

                    if rz_arrs:
                        phase_angle = np.zeros(dim, dtype=np.float64)
                        for q, arr_th in rz_arrs:
                            th = -float(arr_th[local_i])
                            half = 0.5 * th
                            bit_one = ((arange_d >> q) & 1) != 0
                            phase_angle[bit_one] += half
                            phase_angle[~bit_one] -= half
                        phases = np.exp(1j * phase_angle)
                        M *= phases[:, None]
                        M *= phases.conj()[None, :]

                    all_nondiag = [
                        (q, _gate_matrix_2x2(nm, -float(arr_th[local_i])))
                        for nm, q, arr_th in (*hi_arrs, *lo_arrs)
                    ]
                    if all_nondiag:
                        for q, U in all_nondiag:
                            M, buf = self._apply_1q_row_in_hi_slot(M, buf, U, q)
                        np.copyto(buf, M.T)
                        M, buf = buf, M
                        for q, U in all_nondiag:
                            M, buf = self._apply_1q_row_in_hi_slot(M, buf, U.conj(), q)
                        np.copyto(buf, M.T)
                        M, buf = buf, M

                V_out[start + local_i] = self.density_matrix_to_packed_real(M)
        return V_out


# ---------------------------------------------------------------------------
# Readout-Noise Scaling & Bitstring Confusion Matrix Diagnostic
# ---------------------------------------------------------------------------


def apply_readout_noise_pqk(R_ideal: np.ndarray, epsilon: float) -> np.ndarray:
    """Exact noisy Bloch vector under symmetric single-qubit readout bit-flip error epsilon."""
    if not (0.0 <= epsilon <= 0.5):
        raise ValueError(f"epsilon must lie in [0, 0.5], got {epsilon}.")
    return (1.0 - 2.0 * float(epsilon)) * np.asarray(R_ideal, dtype=np.float64)


def apply_readout_noise_fqk(K_ideal: np.ndarray, epsilon: float) -> np.ndarray:
    """Exact SWAP-test readout contraction K_readout = (1 - 2*epsilon) * K_ideal."""
    if not (0.0 <= epsilon <= 0.5):
        raise ValueError(f"epsilon must lie in [0, 0.5], got {epsilon}.")
    return np.clip(
        (1.0 - 2.0 * float(epsilon)) * np.asarray(K_ideal, dtype=np.float64),
        0.0,
        1.0,
    )


def apply_bitstring_readout_confusion(
    probs: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    """Apply exact n-qubit independent symmetric readout confusion matrix M^{otimes n} in O(n 2^n)."""
    if not (0.0 <= epsilon <= 0.5):
        raise ValueError(f"epsilon must lie in [0, 0.5], got {epsilon}.")
    arr = np.asarray(probs, dtype=np.float64).copy()
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    m, dim = arr.shape
    n = int(round(math.log2(dim)))
    if (1 << n) != dim:
        raise ValueError(f"Probability vector length {dim} is not a power of 2.")
    p_stay = 1.0 - float(epsilon)
    p_flip = float(epsilon)
    for q in range(n):
        lr = 1 << (n - 1 - q)
        rc = 1 << q
        view = arr.reshape(m, lr, 2, rc)
        v0 = view[:, :, 0, :].copy()
        v1 = view[:, :, 1, :]
        view[:, :, 0, :] = p_stay * v0 + p_flip * v1
        view[:, :, 1, :] = p_flip * v0 + p_stay * v1
    return arr[0] if is_1d else arr


# ---------------------------------------------------------------------------
# Resilience Metrics, AURC & Crossover Detection
# ---------------------------------------------------------------------------


def compute_resilience_metrics(
    noise_levels: Sequence[float],
    roc_aucs: Sequence[float],
    accuracies: Sequence[float],
    *,
    nominal_idx: int | None = None,
) -> dict[str, float]:
    """Compute degradation deltas, retention indices (R_auc, R_acc), and normalized AURC."""
    eta = np.asarray(noise_levels, dtype=np.float64)
    aucs = np.asarray(roc_aucs, dtype=np.float64)
    accs = np.asarray(accuracies, dtype=np.float64)
    if eta.size == 0 or eta.size != aucs.size or eta.size != accs.size:
        raise ValueError("noise_levels, roc_aucs, and accuracies must have equal non-empty length.")

    order = np.argsort(eta)
    eta = eta[order]
    aucs = aucs[order]
    accs = accs[order]

    auc0 = float(aucs[0])
    acc0 = float(accs[0])
    denom_auc = max(auc0 - 0.5, 1e-6)
    denom_acc = max(acc0, 1e-6)

    r_auc_curve = (aucs - 0.5) / denom_auc
    r_acc_curve = accs / denom_acc

    span = float(eta[-1] - eta[0])
    if span > 1e-15 and eta.size >= 2:
        eta_norm = (eta - eta[0]) / span
        aurc_auc = float(np.trapezoid(r_auc_curve, eta_norm) if hasattr(np, "trapezoid") else np.trapz(r_auc_curve, eta_norm))
        aurc_acc = float(np.trapezoid(r_acc_curve, eta_norm) if hasattr(np, "trapezoid") else np.trapz(r_acc_curve, eta_norm))
        aurc_raw_auc = float(np.trapezoid(aucs, eta_norm) if hasattr(np, "trapezoid") else np.trapz(aucs, eta_norm))
    else:
        aurc_auc = float(r_auc_curve[0])
        aurc_acc = float(r_acc_curve[0])
        aurc_raw_auc = float(aucs[0])

    if nominal_idx is None:
        nom_i = min(len(eta) - 1, max(0, len(eta) // 2))
    else:
        nom_i = max(0, min(len(eta) - 1, int(nominal_idx)))
    sev_i = len(eta) - 1

    return {
        "roc_auc_ideal": auc0,
        "roc_auc_nominal": float(aucs[nom_i]),
        "roc_auc_severe": float(aucs[sev_i]),
        "accuracy_ideal": acc0,
        "accuracy_nominal": float(accs[nom_i]),
        "accuracy_severe": float(accs[sev_i]),
        "delta_roc_auc_nominal": float(aucs[nom_i] - auc0),
        "delta_roc_auc_severe": float(aucs[sev_i] - auc0),
        "delta_accuracy_nominal": float(accs[nom_i] - acc0),
        "delta_accuracy_severe": float(accs[sev_i] - acc0),
        "R_auc_nominal": float(r_auc_curve[nom_i]),
        "R_auc_severe": float(r_auc_curve[sev_i]),
        "R_acc_nominal": float(r_acc_curve[nom_i]),
        "R_acc_severe": float(r_acc_curve[sev_i]),
        "AURC_auc": aurc_auc,
        "AURC_acc": aurc_acc,
        "AURC_raw_auc": aurc_raw_auc,
        "degradation_rate_auc": float(1.0 - aurc_auc),
        "degradation_severe_auc": float(max(0.0, 1.0 - float(r_auc_curve[sev_i]))),
    }


def detect_crossover_intensity(
    intensities: Sequence[float],
    compact_scores: Sequence[float],
    baseline_scores: Sequence[float],
) -> dict[str, Any]:
    """Detect the first noise intensity where a compact circuit overtakes a deeper baseline.

    Returns exact linear-interpolation crossover intensity `lambda_crossover` when
    diff(eta) = compact(eta) - baseline(eta) transitions from <= 0 to > 0, or flags
    `always_ahead` if compact is already strictly better at eta=0.
    """
    eta = np.asarray(intensities, dtype=np.float64)
    c_vals = np.asarray(compact_scores, dtype=np.float64)
    b_vals = np.asarray(baseline_scores, dtype=np.float64)
    if eta.size == 0 or eta.size != c_vals.size or eta.size != b_vals.size:
        raise ValueError("Input sequences must have equal non-empty length.")

    order = np.argsort(eta)
    eta, c_vals, b_vals = eta[order], c_vals[order], b_vals[order]
    diff = c_vals - b_vals

    if float(diff[0]) > 0.0:
        return {
            "crossover_detected": True,
            "crossover_type": "always_ahead",
            "lambda_crossover": float(eta[0]),
            "delta_at_zero": float(diff[0]),
            "delta_at_max": float(diff[-1]),
        }

    for i in range(len(eta) - 1):
        d0 = float(diff[i])
        d1 = float(diff[i + 1])
        if d0 <= 0.0 and d1 > 0.0:
            frac = (-d0) / (d1 - d0) if (d1 - d0) > 1e-15 else 0.0
            lam_cross = float(eta[i] + frac * (eta[i + 1] - eta[i]))
            return {
                "crossover_detected": True,
                "crossover_type": "overtake",
                "lambda_crossover": lam_cross,
                "delta_at_zero": float(diff[0]),
                "delta_at_max": float(diff[-1]),
            }

    return {
        "crossover_detected": False,
        "crossover_type": "no_crossover",
        "lambda_crossover": None,
        "delta_at_zero": float(diff[0]),
        "delta_at_max": float(diff[-1]),
    }


# ---------------------------------------------------------------------------
# Experiment 4 Frozen Circuit Resolution & Unified Circuit Catalog
# ---------------------------------------------------------------------------


@dataclass
class CatalogCircuitEntry:
    model_id: str
    family: str  # evolved_single, evolved_pareto2d, evolved_pareto3d, fixed_baseline, noise_aware_*
    role: str
    kernel: str  # "pqk" or "fqk"
    display_label: str
    circuit: QuantumCircuit
    transpiled_circuit: QuantumCircuit
    signature: tuple[tuple[str, tuple[int, ...], int | None], ...]
    structure: dict[str, int]
    qpy_path_relative: str | None = None


def _role_to_family(role: str) -> str:
    if role == "single_obj_best":
        return "evolved_single"
    if role.startswith("pareto2d"):
        return "evolved_pareto2d"
    if role.startswith("pareto3d"):
        return "evolved_pareto3d"
    if role.startswith("noise_aware_single"):
        return "noise_aware_single"
    if role.startswith("noise_aware_pareto3d"):
        return "noise_aware_pareto3d"
    return "fixed_baseline"


def _locate_exp04_manifest(root: Path) -> Path | None:
    if (root / "pareto_circuits_manifest.json").is_file():
        return root / "pareto_circuits_manifest.json"
    nested = root / "exp04_ga_qsvm_pareto" / "pareto_circuits_manifest.json"
    if nested.is_file():
        return nested
    return None


def _resolve_qpy_file(qpy_rel: str, manifest_dir: Path) -> Path:
    candidates = [
        Path(qpy_rel),
        manifest_dir / qpy_rel,
        manifest_dir / "frozen_circuits" / Path(qpy_rel).name,
        manifest_dir / Path(qpy_rel).name,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Frozen circuit QPY file '{Path(qpy_rel).name}' not found near '{manifest_dir.name}'."
    )


def _generate_fallback_exp04_manifest(
    fallback_dir: Path,
    *,
    out_root: Path,
    num_qubits: int = NUM_QUBITS,
) -> Path:
    """Deterministically generate fallback GA circuits for isolated --dry-run tests."""
    frozen_dir = fallback_dir / "frozen_circuits"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    representatives: dict[str, dict[str, Any]] = {}

    # Vary depth/CNOT across roles so structural resilience trends remain realistic
    role_specs: dict[str, tuple[int, int]] = {
        "single_obj_best": (22, 16),
        "pareto2d_shallow": (8, 4),
        "pareto2d_knee": (12, 8),
        "pareto3d_shallow": (6, 2),
        "pareto3d_knee": (10, 6),
        "pareto3d_min_cx": (8, 2),
        "pareto3d_max_perf": (20, 14),
    }

    for k_idx, kernel in enumerate(DEFAULT_KERNELS):
        for r_idx, role in enumerate(EXP05_EVOLVED_ROLES):
            depth_hint, cnot_hint = role_specs[role]
            seed = 5000 + 100 * k_idx + r_idx
            random.seed(seed)
            np.random.seed(seed)
            meta = MetadataSynthesis(
                num_qubits=num_qubits,
                depth=depth_hint,
                num_cnot=cnot_hint,
                num_circuit=4,
                num_generation=1,
                prob_mutate=DEFAULT_PROB_MUTATE,
            )
            qc = canonicalize_ga_circuit(
                qoop_generator.by_num_rotations_and_cnot(meta),
                num_qubits=num_qubits,
            )
            model_id = f"ga_{kernel}_{role}"
            qpy_file = frozen_dir / f"{model_id}.qpy"
            save_circuit_qpy(qc, qpy_file)
            stats = measure_circuit_structure(qc)
            representatives[model_id] = {
                "model_id": model_id,
                "kernel": kernel,
                "role": role,
                "source_mode": _role_to_family(role),
                "source_seed": 42,
                "discovered_gen": 1,
                "qpy_path": to_repo_relative_path(qpy_file, fallback_base=out_root),
                "val_roc_auc": 0.75,
                "val_accuracy": 0.70,
                **stats,
            }

    manifest = {
        "experiment": "exp04-fallback-dry-run",
        "num_qubits": num_qubits,
        "transpiler_basis": list(NATIVE_BASIS_GATES),
        "transpiler_optimization_level": TRANSPILER_OPT_LEVEL,
        "transpiler_seed": TRANSPILER_SEED,
        "representatives": representatives,
    }
    manifest_path = fallback_dir / "pareto_circuits_manifest.json"
    manifest_path.write_text(json.dumps(_json_safe(manifest), indent=2) + "\n", encoding="utf-8")
    return manifest_path


def resolve_exp04_circuits_manifest(
    *,
    exp04_dir: str | Path | None = None,
    exp04_cache_dir: str | Path = DEFAULT_EXP04_CACHE_DIR,
    exp04_wandb_artifact: str = DEFAULT_EXP04_ARTIFACT,
    out_root: str | Path = DEFAULT_OUTPUT_DIR,
    dry_run: bool = False,
    api_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Resolve Experiment 4 pareto_circuits_manifest.json with W&B / dry-run fallback."""
    out_path = Path(out_root)

    # 1. Explicit --exp04-dir
    if exp04_dir is not None and str(exp04_dir).strip():
        explicit = _locate_exp04_manifest(Path(exp04_dir))
        if explicit is not None:
            return {
                "manifest_path": explicit,
                "manifest_path_relative": to_repo_relative_path(explicit, fallback_base=out_path),
                "source_mode": "explicit_dir",
            }
        if not dry_run:
            raise FileNotFoundError(
                f"pareto_circuits_manifest.json not found in explicit --exp04-dir '{exp04_dir}'."
            )

    # 2. Dry-run mode: prefer local exp04 dry-run dir, else deterministic fallback
    if dry_run:
        local_dry = _locate_exp04_manifest(Path(DEFAULT_EXP04_DRY_RUN_DIR))
        if local_dry is not None:
            return {
                "manifest_path": local_dry,
                "manifest_path_relative": to_repo_relative_path(local_dry, fallback_base=out_path),
                "source_mode": "local_exp04_dry_run",
            }
        fallback_dir = out_path / "fallback_exp04"
        fb_manifest = _generate_fallback_exp04_manifest(fallback_dir, out_root=out_path)
        return {
            "manifest_path": fb_manifest,
            "manifest_path_relative": to_repo_relative_path(fb_manifest, fallback_base=out_path),
            "source_mode": "generated_fallback_dry_run",
        }

    # 3. Production mode: local exp04 dir -> cached download -> W&B Artifact download
    local_prod = _locate_exp04_manifest(Path(DEFAULT_EXP04_DIR))
    if local_prod is not None:
        return {
            "manifest_path": local_prod,
            "manifest_path_relative": to_repo_relative_path(local_prod, fallback_base=out_path),
            "source_mode": "local_exp04",
        }

    cache_root = Path(exp04_cache_dir)
    cached = _locate_exp04_manifest(cache_root)
    if cached is not None:
        return {
            "manifest_path": cached,
            "manifest_path_relative": to_repo_relative_path(cached, fallback_base=out_path),
            "source_mode": "wandb_cached",
        }

    cache_root.mkdir(parents=True, exist_ok=True)
    if api_factory is None:
        import wandb

        api = wandb.Api()
    else:
        api = api_factory()
    art = api.artifact(exp04_wandb_artifact)
    downloaded_dir = Path(art.download(root=str(cache_root)))
    found = _locate_exp04_manifest(downloaded_dir) or _locate_exp04_manifest(cache_root)
    if found is None:
        raise FileNotFoundError(
            f"Downloaded W&B artifact '{exp04_wandb_artifact}' into "
            f"'{to_repo_relative_path(cache_root, fallback_base=out_path)}', "
            "but pareto_circuits_manifest.json was not found."
        )
    return {
        "manifest_path": found,
        "manifest_path_relative": to_repo_relative_path(found, fallback_base=out_path),
        "source_mode": "wandb_artifact",
    }


def build_exp05_circuit_catalog(
    manifest_info: dict[str, Any],
    *,
    out_root: Path,
    num_qubits: int = NUM_QUBITS,
) -> list[CatalogCircuitEntry]:
    """Load frozen Exp 4 circuits (7 roles x 2 kernels) + fixed Exp 3 baselines (4 ansatze x 2 kernels)."""
    manifest_path = Path(manifest_info["manifest_path"])
    manifest_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reps = manifest.get("representatives", {})

    catalog: list[CatalogCircuitEntry] = []

    # 1. Evolved circuits from Exp 4
    for kernel in DEFAULT_KERNELS:
        for role in EXP05_EVOLVED_ROLES:
            model_id = f"ga_{kernel}_{role}"
            entry = reps.get(model_id)
            if entry is None:
                continue
            qpy_path = _resolve_qpy_file(str(entry["qpy_path"]), manifest_dir)
            qc = load_circuit_qpy(qpy_path)
            tqc = transpile_for_nisq(qc)
            sig = circuit_canonical_signature(tqc)
            stats = measure_circuit_structure(qc)
            k_tag = kernel.upper()
            label = f"GA-{k_tag} {ROLE_SHORT_LABELS.get(role, role)}"
            catalog.append(
                CatalogCircuitEntry(
                    model_id=model_id,
                    family=_role_to_family(role),
                    role=role,
                    kernel=kernel,
                    display_label=label,
                    circuit=qc,
                    transpiled_circuit=tqc,
                    signature=sig,
                    structure=stats,
                    qpy_path_relative=to_repo_relative_path(qpy_path, fallback_base=out_root),
                )
            )

    # 2. Fixed-ansatz baselines from Exp 3
    for ansatz_name, reps_val, short_name in EXP05_FIXED_BASELINES:
        qc = build_feature_map_circuit(ansatz_name, reps=reps_val, num_qubits=num_qubits)
        tqc = transpile_for_nisq(qc)
        sig = circuit_canonical_signature(tqc)
        stats = measure_circuit_structure(qc)
        role_id = f"{ansatz_name}_r{reps_val}"
        for kernel in DEFAULT_KERNELS:
            model_id = f"fixed_{kernel}_{role_id}"
            k_tag = kernel.upper()
            catalog.append(
                CatalogCircuitEntry(
                    model_id=model_id,
                    family="fixed_baseline",
                    role=role_id,
                    kernel=kernel,
                    display_label=f"Fixed-{k_tag} {short_name}",
                    circuit=qc,
                    transpiled_circuit=tqc,
                    signature=sig,
                    structure=stats,
                    qpy_path_relative=None,
                )
            )

    return catalog


def deduplicate_catalog_by_signature(
    catalog: Sequence[CatalogCircuitEntry],
) -> list[dict[str, Any]]:
    """Group catalog entries sharing identical transpiled circuits to eliminate redundant simulation."""
    groups: dict[tuple[Any, ...], dict[str, Any]] = {}
    for entry in catalog:
        if entry.signature not in groups:
            groups[entry.signature] = {
                "signature": entry.signature,
                "transpiled_circuit": entry.transpiled_circuit,
                "circuit_bytes": pickle.dumps(entry.transpiled_circuit),
                "structure": entry.structure,
                "entries": [],
                "kernels": set(),
            }
        groups[entry.signature]["entries"].append(entry)
        groups[entry.signature]["kernels"].add(entry.kernel)
    return list(groups.values())


# ---------------------------------------------------------------------------
# Leak-Free Noisy SVM Calibration & Evaluation Helpers
# ---------------------------------------------------------------------------


def _platt_calibrate_precomputed_timed(
    K_train: np.ndarray,
    y_train: np.ndarray,
    K_test: np.ndarray,
    *,
    c_val: float,
    cv_folds: int,
    seed: int,
) -> tuple[np.ndarray, float, float]:
    """Leak-free K-fold Platt sigmoid calibration returning (probs, cal_fit_time_s, cal_pred_time_s)."""
    n_test = K_test.shape[0]
    prior = float(np.mean(y_train))
    min_class = int(np.min(np.bincount(y_train)))
    n_splits = min(max(2, cv_folds), max(2, min_class))
    if min_class < 2:
        return np.full(n_test, prior, dtype=np.float64), 0.0, 0.0

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    probs_accum = np.zeros(n_test, dtype=np.float64)
    n_valid_folds = 0
    cal_fit_time = 0.0
    cal_pred_time = 0.0
    for tr_idx, va_idx in skf.split(np.zeros(len(y_train)), y_train):
        K_tr = K_train[np.ix_(tr_idx, tr_idx)]
        K_va = K_train[np.ix_(va_idx, tr_idx)]
        K_te = K_test[:, tr_idx]
        t0_cf = time.perf_counter()
        svc = SVC(kernel="precomputed", C=float(c_val))
        svc.fit(K_tr, y_train[tr_idx])
        dec_va = svc.decision_function(K_va)
        cal_fit_time += time.perf_counter() - t0_cf

        t0_cp = time.perf_counter()
        dec_te = svc.decision_function(K_te)
        cal_pred_time += time.perf_counter() - t0_cp

        if float(np.std(dec_va)) < 1e-12:
            probs_accum += prior
            n_valid_folds += 1
            continue

        t0_lr_f = time.perf_counter()
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(dec_va[:, None], y_train[va_idx])
        cal_fit_time += time.perf_counter() - t0_lr_f

        t0_lr_p = time.perf_counter()
        probs_accum += lr.predict_proba(dec_te[:, None])[:, 1]
        cal_pred_time += time.perf_counter() - t0_lr_p
        n_valid_folds += 1
    return probs_accum / max(1, n_valid_folds), float(cal_fit_time), float(cal_pred_time)


def _platt_calibrate_precomputed(
    K_train: np.ndarray,
    y_train: np.ndarray,
    K_test: np.ndarray,
    *,
    c_val: float,
    cv_folds: int,
    seed: int,
) -> np.ndarray:
    """Leak-free K-fold Platt sigmoid probability calibration over precomputed Gram matrices."""
    probs, _, _ = _platt_calibrate_precomputed_timed(
        K_train, y_train, K_test, c_val=c_val, cv_folds=cv_folds, seed=seed
    )
    return probs


def _safe_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    if np.unique(y_true).size < 2:
        return 0.5
    if float(np.std(scores)) < 1e-15:
        return 0.5
    return float(roc_auc_score(y_true, scores))


def fit_and_eval_fqk_from_grams(
    K_train: np.ndarray,
    y_train: np.ndarray,
    K_test: np.ndarray,
    y_test: np.ndarray,
    *,
    c_grid: Sequence[float],
    cv_folds: int,
    seed: int,
    fixed_c: float | None = None,
    sim_time_s: float = 0.0,
    density_matrix_time_s: float = 0.0,
    statevector_time_s: float | None = None,
    kernel_time_s: float = 0.0,
    mean_purity: float = 1.0,
    return_predictions: bool = False,
) -> dict[str, Any]:
    """Select C via stratified internal CV (or use fixed_c), refit, calibrate, and score on holdout."""
    if fixed_c is None:
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=int(seed))
        cv_scores: dict[float, list[float]] = {float(c): [] for c in c_grid}
        for tr_idx, va_idx in skf.split(np.zeros(len(y_train)), y_train):
            K_tr_f = K_train[np.ix_(tr_idx, tr_idx)]
            K_va_f = K_train[np.ix_(va_idx, tr_idx)]
            for c_val in c_grid:
                svc = SVC(kernel="precomputed", C=float(c_val))
                svc.fit(K_tr_f, y_train[tr_idx])
                cv_scores[float(c_val)].append(
                    _safe_roc_auc(y_train[va_idx], svc.decision_function(K_va_f))
                )
        best_c = max(cv_scores.keys(), key=lambda cv_c: float(np.mean(cv_scores[cv_c])))
        best_cv = float(np.mean(cv_scores[best_c]))
    else:
        best_c = float(fixed_c)
        best_cv = math.nan

    t0_fit = time.perf_counter()
    svc_final = SVC(kernel="precomputed", C=best_c)
    svc_final.fit(K_train, y_train)
    svc_fit_time = time.perf_counter() - t0_fit

    t0_pred = time.perf_counter()
    dec = svc_final.decision_function(K_test)
    pred = svc_final.predict(K_test)
    svc_pred_time = time.perf_counter() - t0_pred

    probs, cal_fit_time, cal_pred_time = _platt_calibrate_precomputed_timed(
        K_train, y_train, K_test, c_val=best_c, cv_folds=cv_folds, seed=seed
    )
    eff_dm_time = float(density_matrix_time_s)
    eff_sv_time = float(sim_time_s if statevector_time_s is None else statevector_time_s)
    eff_k_time = float(kernel_time_s)
    total_fit_time = float(svc_fit_time + cal_fit_time)
    total_pred_time = float(svc_pred_time + cal_pred_time)
    total_online_time = float(
        eff_dm_time + eff_sv_time + eff_k_time + total_fit_time + total_pred_time
    )

    metrics = _compute_classification_metrics(
        y_test,
        pred,
        dec,
        probs,
        n_support_vectors=int(np.sum(svc_final.n_support_)),
        n_train=len(y_train),
        statevector_time_s=eff_sv_time,
        kernel_time_s=eff_k_time,
        fit_time_s=total_fit_time,
        predict_time_s=total_pred_time,
    )
    metrics["roc_auc"] = _safe_roc_auc(y_test, dec)
    metrics.update(
        {
            "density_matrix_time_s": eff_dm_time,
            "total_online_time_s": total_online_time,
            "cv_roc_auc": best_cv,
            "best_C": float(best_c),
            "best_gamma": "none",
            "best_gamma_numeric": math.nan,
            "mean_purity": float(mean_purity),
        }
    )
    if return_predictions:
        metrics["y_pred"] = pred
        metrics["decision_scores"] = dec
    return metrics


def fit_and_eval_pqk_from_bloch(
    R_train: np.ndarray,
    y_train: np.ndarray,
    R_test: np.ndarray,
    y_test: np.ndarray,
    *,
    c_grid: Sequence[float],
    pqk_gamma_grid: Sequence[str | float],
    cv_folds: int,
    seed: int,
    fixed_c: float | None = None,
    fixed_gamma_numeric: float | None = None,
    sim_time_s: float = 0.0,
    density_matrix_time_s: float = 0.0,
    statevector_time_s: float | None = None,
    bloch_time_s: float = 0.0,
    mean_purity: float = 1.0,
    return_predictions: bool = False,
) -> dict[str, Any]:
    """Select (C, gamma) via stratified internal CV (or use fixed ideal params), refit, calibrate, and score."""
    t0_d2 = time.perf_counter()
    D2_train = cdist(R_train, R_train, metric="sqeuclidean")
    D2_test = cdist(R_test, R_train, metric="sqeuclidean")
    d2_time = time.perf_counter() - t0_d2

    if fixed_c is None or fixed_gamma_numeric is None:
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=int(seed))
        cv_scores: dict[tuple[float, str | float], list[float]] = {
            (float(c), g): [] for c in c_grid for g in pqk_gamma_grid
        }
        for tr_idx, va_idx in skf.split(np.zeros(len(y_train)), y_train):
            R_tr_f = R_train[tr_idx]
            D2_tr_f = D2_train[np.ix_(tr_idx, tr_idx)]
            D2_va_f = D2_train[np.ix_(va_idx, tr_idx)]
            for g_spec in pqk_gamma_grid:
                g_num = resolve_pqk_gamma(g_spec, R_tr_f)
                K_tr_p = np.exp(-g_num * D2_tr_f)
                K_va_p = np.exp(-g_num * D2_va_f)
                for c_val in c_grid:
                    svc = SVC(kernel="precomputed", C=float(c_val))
                    svc.fit(K_tr_p, y_train[tr_idx])
                    cv_scores[(float(c_val), g_spec)].append(
                        _safe_roc_auc(y_train[va_idx], svc.decision_function(K_va_p))
                    )
        best_c, best_g_spec = max(
            cv_scores.keys(), key=lambda key: float(np.mean(cv_scores[key]))
        )
        best_cv = float(np.mean(cv_scores[(best_c, best_g_spec)]))
        best_g_num = resolve_pqk_gamma(best_g_spec, R_train)
    else:
        best_c = float(fixed_c)
        best_g_num = float(fixed_gamma_numeric)
        best_g_spec = f"fixed:{best_g_num:.6g}"
        best_cv = math.nan

    t0_exp = time.perf_counter()
    K_train = np.exp(-best_g_num * D2_train)
    K_test = np.exp(-best_g_num * D2_test)
    k_time = float(bloch_time_s + d2_time + (time.perf_counter() - t0_exp))

    t0_fit = time.perf_counter()
    svc_final = SVC(kernel="precomputed", C=best_c)
    svc_final.fit(K_train, y_train)
    svc_fit_time = time.perf_counter() - t0_fit

    t0_pred = time.perf_counter()
    dec = svc_final.decision_function(K_test)
    pred = svc_final.predict(K_test)
    svc_pred_time = time.perf_counter() - t0_pred

    probs, cal_fit_time, cal_pred_time = _platt_calibrate_precomputed_timed(
        K_train, y_train, K_test, c_val=best_c, cv_folds=cv_folds, seed=seed
    )
    eff_dm_time = float(density_matrix_time_s)
    eff_sv_time = float(sim_time_s if statevector_time_s is None else statevector_time_s)
    total_fit_time = float(svc_fit_time + cal_fit_time)
    total_pred_time = float(svc_pred_time + cal_pred_time)
    total_online_time = float(
        eff_dm_time + eff_sv_time + k_time + total_fit_time + total_pred_time
    )

    metrics = _compute_classification_metrics(
        y_test,
        pred,
        dec,
        probs,
        n_support_vectors=int(np.sum(svc_final.n_support_)),
        n_train=len(y_train),
        statevector_time_s=eff_sv_time,
        kernel_time_s=k_time,
        fit_time_s=total_fit_time,
        predict_time_s=total_pred_time,
    )
    metrics["roc_auc"] = _safe_roc_auc(y_test, dec)
    metrics.update(
        {
            "density_matrix_time_s": eff_dm_time,
            "total_online_time_s": total_online_time,
            "cv_roc_auc": best_cv,
            "best_C": float(best_c),
            "best_gamma": str(best_g_spec),
            "best_gamma_numeric": float(best_g_num),
            "mean_purity": float(mean_purity),
        }
    )
    if return_predictions:
        metrics["y_pred"] = pred
        metrics["decision_scores"] = dec
    return metrics


def evaluate_circuit_under_noise_on_split(
    transpiled_circuit: QuantumCircuit,
    X_train_raw: np.ndarray,
    y_train: np.ndarray,
    X_test_raw: np.ndarray,
    y_test: np.ndarray,
    *,
    train_noise: NoiseChannelConfig,
    test_noise: NoiseChannelConfig | None = None,
    encoder_name: str,
    seed: int,
    kernels: Sequence[str] = ("fqk", "pqk"),
    c_grid: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
    pqk_gamma_grid: Sequence[str | float] = ("scale", 0.01, 0.05, 0.1, 0.25, 0.5, 1.0),
    cv_folds: int = 5,
    dm_batch_size: int = DEFAULT_DM_BATCH_SIZE,
    return_predictions: bool = False,
    return_ideal_artifacts: bool = False,
) -> dict[str, Any]:
    """Leak-free evaluation of a circuit under physical NISQ noise on (X_train_raw, X_test_raw).

    Fits the angular scaler strictly on X_train_raw inside a scikit-learn Pipeline, never touching
    X_test_raw during fitting or CV hyperparameter selection. Shares the exact density-matrix
    simulation across FQK and PQK when both kernels are requested.
    """
    eff_test_noise = test_noise if test_noise is not None else train_noise
    need_fqk = "fqk" in kernels
    need_pqk = "pqk" in kernels

    # Leak-free angular scaler inside sklearn Pipeline fit strictly on training split
    scaler_pipe = Pipeline([("angular_scaler", make_angular_scaler(encoder_name, seed=int(seed)))])
    X_train_ang = scaler_pipe.fit_transform(X_train_raw)
    X_test_ang = scaler_pipe.transform(X_test_raw)

    train_engine = ExactNISQDensityMatrixEngine(
        transpiled_circuit,
        train_noise,
        batch_size=dm_batch_size,
        already_transpiled=True,
    )
    train_state = train_engine.extract_train_state(
        X_train_ang, need_fqk=need_fqk, need_pqk=need_pqk
    )

    if eff_test_noise == train_noise:
        test_engine = train_engine
    else:
        test_engine = ExactNISQDensityMatrixEngine(
            transpiled_circuit,
            eff_test_noise,
            batch_size=dm_batch_size,
            already_transpiled=True,
        )
    test_state = test_engine.stream_test_state(
        X_test_ang, train_state, need_fqk=need_fqk, need_pqk=need_pqk
    )
    dm_time = float(train_state["density_matrix_time_s"] + test_state["density_matrix_time_s"])
    sv_time = float(train_state["statevector_time_s"] + test_state["statevector_time_s"])
    fqk_k_time = float(train_state["fqk_kernel_time_s"] + test_state["fqk_kernel_time_s"])
    pqk_bloch_time = float(train_state["pqk_bloch_time_s"] + test_state["pqk_bloch_time_s"])
    mean_purity = float(
        0.5 * (float(np.mean(train_state["purities"])) + float(np.mean(test_state["purities"])))
    )

    out: dict[str, Any] = {}
    if need_fqk:
        assert train_state["K_fqk_train"] is not None and test_state["K_fqk_test"] is not None
        out["fqk"] = fit_and_eval_fqk_from_grams(
            train_state["K_fqk_train"],
            y_train,
            test_state["K_fqk_test"],
            y_test,
            c_grid=c_grid,
            cv_folds=cv_folds,
            seed=seed,
            density_matrix_time_s=dm_time,
            statevector_time_s=sv_time,
            kernel_time_s=fqk_k_time,
            mean_purity=mean_purity,
            return_predictions=return_predictions,
        )
    if need_pqk:
        assert train_state["R_train"] is not None and test_state["R_test"] is not None
        out["pqk"] = fit_and_eval_pqk_from_bloch(
            train_state["R_train"],
            y_train,
            test_state["R_test"],
            y_test,
            c_grid=c_grid,
            pqk_gamma_grid=pqk_gamma_grid,
            cv_folds=cv_folds,
            seed=seed,
            density_matrix_time_s=dm_time,
            statevector_time_s=sv_time,
            bloch_time_s=pqk_bloch_time,
            mean_purity=mean_purity,
            return_predictions=return_predictions,
        )
    if return_ideal_artifacts:
        out["_artifacts"] = {
            "K_fqk_train": train_state["K_fqk_train"],
            "K_fqk_test": test_state["K_fqk_test"],
            "R_train": train_state["R_train"],
            "R_test": test_state["R_test"],
        }
    return out


# ---------------------------------------------------------------------------
# Noise-Aware GA Evolution Engine (Subgroup 4)
# ---------------------------------------------------------------------------


def evaluate_noise_aware_ga_circuit(
    qc: QuantumCircuit,
    X_tr_ang: np.ndarray,
    y_tr: np.ndarray,
    X_va_ang: np.ndarray,
    y_va: np.ndarray,
    *,
    kernel: str,
    noise_config: NoiseChannelConfig,
    pqk_gamma: float = 1.0,
    c_value: float = 1.0,
    dm_batch_size: int = DEFAULT_DM_BATCH_SIZE,
    cache: dict[tuple[Any, ...], CircuitEvalRecord] | None = None,
) -> tuple[CircuitEvalRecord, bool]:
    """Evaluate a GA candidate circuit directly under physical NISQ noise with signature caching."""
    sig = circuit_canonical_signature(qc)
    if cache is not None and sig in cache:
        return cache[sig], True

    tqc = transpile_for_nisq(qc)
    engine = ExactNISQDensityMatrixEngine(
        tqc, noise_config, batch_size=dm_batch_size, already_transpiled=True
    )
    need_fqk = kernel == "fqk"
    need_pqk = kernel == "pqk"
    tr_state = engine.extract_train_state(X_tr_ang, need_fqk=need_fqk, need_pqk=need_pqk)
    va_state = engine.stream_test_state(
        X_va_ang, tr_state, need_fqk=need_fqk, need_pqk=need_pqk
    )

    if kernel == "fqk":
        K_tr = tr_state["K_fqk_train"]
        K_va = va_state["K_fqk_test"]
        assert K_tr is not None and K_va is not None
    elif kernel == "pqk":
        R_tr = tr_state["R_train"]
        R_va = va_state["R_test"]
        assert R_tr is not None and R_va is not None
        K_tr = compute_pqk_kernel(R_tr, R_tr, gamma=float(pqk_gamma))
        K_va = compute_pqk_kernel(R_va, R_tr, gamma=float(pqk_gamma))
    else:
        raise ValueError(f"Unsupported kernel {kernel!r}; expected 'fqk' or 'pqk'.")

    svc = SVC(kernel="precomputed", C=float(c_value))
    svc.fit(K_tr, y_tr)
    val_auc = _safe_roc_auc(y_va, svc.decision_function(K_va))
    val_acc = float(accuracy_score(y_va, svc.predict(K_va)))

    cx_stats = measure_circuit_structure(qc)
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


def run_single_noise_aware_ga(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    *,
    kernel: str,
    opt_mode: int,
    seed: int,
    noise_config: NoiseChannelConfig,
    encoder_name: str = DEFAULT_ENCODER,
    num_qubits: int = NUM_QUBITS,
    population_size: int = DEFAULT_NA_GA_POPULATION_SIZE,
    num_generations: int = DEFAULT_NA_GA_GENERATIONS,
    init_depth: int = DEFAULT_INIT_DEPTH,
    init_cnot: int = DEFAULT_INIT_CNOT,
    prob_mutate: float = DEFAULT_PROB_MUTATE,
    n_ga_train: int = 400,
    n_ga_val: int = 200,
    pqk_gamma: float = 1.0,
    dm_batch_size: int = DEFAULT_DM_BATCH_SIZE,
    initial_eval_cache: dict[tuple[Any, ...], CircuitEvalRecord] | None = None,
) -> dict[str, Any]:
    """Run one deterministic Noise-Aware GA evolution under nominal NISQ noise (early stopping DISABLED)."""
    if population_size < 4 or population_size % 4 != 0:
        raise ValueError(
            f"population_size must be >= 4 and divisible by 4, got {population_size}."
        )
    if opt_mode not in {0, 2}:
        raise ValueError(f"Noise-aware GA supports opt_mode in {{0, 2}}, got {opt_mode}.")

    t0 = time.perf_counter()
    mode_name = "noise_aware_single" if opt_mode == 0 else "noise_aware_pareto3d"
    archive_mode = "single_obj" if opt_mode == 0 else "pareto_3d"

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

    cache: dict[tuple[Any, ...], CircuitEvalRecord] = (
        dict(initial_eval_cache) if initial_eval_cache is not None else {}
    )
    archive = ParetoArchive(mode=archive_mode)
    history_rows: list[dict[str, Any]] = []
    cache_hits = 0
    cache_misses = 0

    for gen in range(1, num_generations + 1):
        t_gen0 = time.perf_counter()
        evals: list[CircuitEvalRecord] = []
        for qc in population:
            rec, was_hit = evaluate_noise_aware_ga_circuit(
                qc,
                X_tr_ang,
                y_tr,
                X_va_ang,
                y_va,
                kernel=kernel,
                noise_config=noise_config,
                pqk_gamma=pqk_gamma,
                c_value=1.0,
                dm_batch_size=dm_batch_size,
                cache=cache,
            )
            if was_hit:
                cache_hits += 1
            else:
                cache_misses += 1
            evals.append(rec)
            archive.update(qc, rec, generation=gen, source_seed=seed)

        aucs = [e.val_roc_auc for e in evals]
        t_depths = [e.transpiled_depth for e in evals]
        t_cxs = [e.transpiled_n_cx for e in evals]
        elite = archive.best_entry().record
        hv_2d = float(archive.hypervolume_2d())
        hv_3d = float(archive.hypervolume_3d())
        arch_size = int(len(archive.entries))

        if gen < num_generations:
            half = population_size // 2
            parent_indices = select_next_parents(evals, opt_mode=opt_mode, num_select=half)
            surviving_parents = [population[idx].copy() for idx in parent_indices]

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

        gen_time_s = float(time.perf_counter() - t_gen0)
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
                "best_noisy_val_roc_auc": float(elite.val_roc_auc),
                "pop_best_noisy_val_roc_auc": float(np.max(aucs)),
                "mean_noisy_val_roc_auc": float(np.mean(aucs)),
                "mean_transpiled_depth": float(np.mean(t_depths)),
                "min_transpiled_depth": int(np.min(t_depths)),
                "elite_transpiled_depth": int(elite.transpiled_depth),
                "mean_transpiled_n_cx": float(np.mean(t_cxs)),
                "min_transpiled_n_cx": int(np.min(t_cxs)),
                "elite_transpiled_n_cx": int(elite.transpiled_n_cx),
                "hypervolume_2d": hv_2d,
                "hypervolume_3d": hv_3d,
                "archive_size": arch_size,
                "cache_hits": int(cache_hits),
                "cache_misses": int(cache_misses),
                "n_unique_evaluated": int(len(cache)),
                "cache_hit_rate": hit_rate_so_far,
                "generation_time_s": gen_time_s,
                "elapsed_s_cumulative": float(time.perf_counter() - t0),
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
        "archive": serialized_archive,
    }


# ---------------------------------------------------------------------------
# Top-Level Picklable Workers for Parallel Subgroups
# ---------------------------------------------------------------------------


def _cap_blas_threads_runtime() -> None:
    """Enforce single-threaded BLAS both via env vars and runtime threadpoolctl."""
    _configure_worker_blas_threads()
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=1)
    except Exception:
        pass


def _circuit_noise_eval_worker(task: dict[str, Any]) -> dict[str, Any]:
    _cap_blas_threads_runtime()
    tqc = pickle.loads(task["circuit_bytes"])
    res = evaluate_circuit_under_noise_on_split(
        tqc,
        task["X_train"],
        task["y_train"],
        task["X_test"],
        task["y_test"],
        train_noise=task["train_noise"],
        test_noise=task["test_noise"],
        encoder_name=task["encoder_name"],
        seed=int(task["seed"]),
        kernels=tuple(task["kernels"]),
        c_grid=task["c_grid"],
        pqk_gamma_grid=task["pqk_gamma_grid"],
        cv_folds=int(task["cv_folds"]),
        dm_batch_size=int(task["dm_batch_size"]),
        return_predictions=bool(task.get("return_predictions", False)),
        return_ideal_artifacts=bool(task.get("return_ideal_artifacts", False)),
    )
    return {
        "group_idx": int(task["group_idx"]),
        "seed": int(task["seed"]),
        "tag": task["tag"],
        "result": res,
    }


def _classical_rbf_worker(task: dict[str, Any]) -> dict[str, Any]:
    _cap_blas_threads_runtime()
    res = evaluate_classical_rbf_on_split(
        task["X_train"],
        task["y_train"],
        task["X_test"],
        task["y_test"],
        seed=int(task["seed"]),
        c_grid=task["c_grid"],
        gamma_grid=task["rbf_gamma_grid"],
        cv_folds=int(task["cv_folds"]),
        return_predictions=True,
    )
    res["mean_purity"] = 1.0
    res["density_matrix_time_s"] = 0.0
    res["statevector_time_s"] = 0.0
    res["kernel_time_s"] = 0.0
    res["total_online_time_s"] = float(
        res["density_matrix_time_s"]
        + res["statevector_time_s"]
        + res["kernel_time_s"]
        + float(res["fit_time_s"])
        + float(res["predict_time_s"])
    )
    return {"seed": int(task["seed"]), "result": res}


def _diag_geometry_worker(task: dict[str, Any]) -> list[dict[str, Any]]:
    _cap_blas_threads_runtime()
    tqc = pickle.loads(task["circuit_bytes"])
    X_diag_ang = task["X_diag_ang"]
    y_diag = task["y_diag"]
    lam = float(task["lambda_intensity"])
    noise_cfg = make_combined_nisq_config(lam)
    kernels = tuple(task["kernels"])
    need_fqk = "fqk" in kernels
    need_pqk = "pqk" in kernels

    engine = ExactNISQDensityMatrixEngine(
        tqc, noise_cfg, batch_size=int(task["dm_batch_size"]), already_transpiled=True
    )
    state = engine.extract_train_state(X_diag_ang, need_fqk=need_fqk, need_pqk=need_pqk)
    mean_purity = float(np.mean(state["purities"]))

    rows: list[dict[str, Any]] = []
    if need_fqk and state["K_fqk_train"] is not None:
        geom = compute_kernel_geometry_metrics(state["K_fqk_train"], y_diag)
        rows.append(
            {
                "group_idx": int(task["group_idx"]),
                "kernel": "fqk",
                "lambda_intensity": lam,
                "mean_purity": mean_purity,
                **geom,
            }
        )
    if need_pqk and state["R_train"] is not None:
        R = state["R_train"]
        g_scale = resolve_pqk_gamma("scale", R)
        K_pqk = compute_pqk_kernel(R, R, gamma=g_scale)
        geom = compute_kernel_geometry_metrics(K_pqk, y_diag)
        rows.append(
            {
                "group_idx": int(task["group_idx"]),
                "kernel": "pqk",
                "lambda_intensity": lam,
                "mean_purity": mean_purity,
                **geom,
            }
        )
    return rows


def _cu_diag_worker(task: dict[str, Any]) -> dict[str, Any]:
    _cap_blas_threads_runtime()
    tqc = pickle.loads(task["circuit_bytes"])
    X_cu = task["X_cu_ang"]
    y_cu = task["y_cu"]
    lam = float(task["lambda_intensity"])
    noise_cfg = make_combined_nisq_config(lam)

    engine = ExactNISQDensityMatrixEngine(
        tqc, noise_cfg, batch_size=int(task["dm_batch_size"]), already_transpiled=True
    )
    hs_state = engine.extract_train_state(X_cu, need_fqk=True, need_pqk=False)
    K_hs = hs_state["K_fqk_train"]
    assert K_hs is not None
    K_cu = engine.compute_noisy_compute_uncompute_fqk(X_cu)

    g_hs = compute_kernel_geometry_metrics(K_hs, y_cu)
    g_cu = compute_kernel_geometry_metrics(K_cu, y_cu)

    n = K_hs.shape[0]
    triu = np.triu_indices(n, k=1)
    v_hs = K_hs[triu]
    v_cu = K_cu[triu]
    if float(np.std(v_hs)) > 1e-12 and float(np.std(v_cu)) > 1e-12:
        sp_rho, sp_p = spearmanr(v_hs, v_cu)
        pe_r, pe_p = pearsonr(v_hs, v_cu)
    else:
        sp_rho, sp_p, pe_r, pe_p = math.nan, math.nan, math.nan, math.nan

    # Bitstring readout confusion diagnostic at epsilon=0.10 on mean diagonal probability
    rhos_small = engine.simulate_density_matrices(X_cu[: min(4, n)])
    diag_probs = np.real(np.diagonal(rhos_small, axis1=1, axis2=2))
    diag_probs = np.clip(diag_probs, 0.0, 1.0)
    diag_probs /= np.maximum(np.sum(diag_probs, axis=1, keepdims=True), 1e-12)
    noisy_probs_eps10 = apply_bitstring_readout_confusion(diag_probs, epsilon=0.10)
    bitstring_tvd_eps10 = float(
        0.5 * np.mean(np.sum(np.abs(noisy_probs_eps10 - diag_probs), axis=1))
    )

    return {
        "model_id": task["model_id"],
        "lambda_intensity": lam,
        "n_cu_samples": int(n),
        "mean_purity": float(np.mean(hs_state["purities"])),
        "hs_off_diag_mean": float(g_hs["off_diag_mean"]),
        "hs_off_diag_var": float(g_hs["off_diag_var"]),
        "hs_centered_kta": float(g_hs["centered_kta"]),
        "cu_off_diag_mean": float(g_cu["off_diag_mean"]),
        "cu_off_diag_var": float(g_cu["off_diag_var"]),
        "cu_centered_kta": float(g_cu["centered_kta"]),
        "pairwise_spearman_rho": float(sp_rho) if math.isfinite(sp_rho) else math.nan,
        "pairwise_spearman_p": float(sp_p) if math.isfinite(sp_p) else math.nan,
        "pairwise_pearson_r": float(pe_r) if math.isfinite(pe_r) else math.nan,
        "bitstring_readout_tvd_eps10": bitstring_tvd_eps10,
    }


def _noise_aware_ga_worker(task: dict[str, Any]) -> dict[str, Any]:
    _cap_blas_threads_runtime()
    return run_single_noise_aware_ga(
        task["X_pool"],
        task["y_pool"],
        kernel=task["kernel"],
        opt_mode=int(task["opt_mode"]),
        seed=int(task["seed"]),
        noise_config=task["noise_config"],
        encoder_name=task["encoder_name"],
        num_qubits=int(task["num_qubits"]),
        population_size=int(task["population_size"]),
        num_generations=int(task["num_generations"]),
        init_depth=int(task["init_depth"]),
        init_cnot=int(task["init_cnot"]),
        prob_mutate=float(task["prob_mutate"]),
        n_ga_train=int(task["n_ga_train"]),
        n_ga_val=int(task["n_ga_val"]),
        pqk_gamma=float(task["pqk_gamma"]),
        dm_batch_size=int(task["dm_batch_size"]),
    )


def _ideal_ga_timing_worker(task: dict[str, Any]) -> float:
    """Measure matched-budget noiseless statevector GA wall-clock time for cost-ratio reporting."""
    _configure_worker_blas_threads()
    res = run_single_noise_aware_ga(
        task["X_pool"],
        task["y_pool"],
        kernel=task["kernel"],
        opt_mode=int(task["opt_mode"]),
        seed=int(task["seed"]),
        noise_config=NoiseChannelConfig(),  # pure-state fast path!
        encoder_name=task["encoder_name"],
        num_qubits=int(task["num_qubits"]),
        population_size=int(task["population_size"]),
        num_generations=int(task["num_generations"]),
        init_depth=int(task["init_depth"]),
        init_cnot=int(task["init_cnot"]),
        prob_mutate=float(task["prob_mutate"]),
        n_ga_train=int(task["n_ga_train"]),
        n_ga_val=int(task["n_ga_val"]),
        pqk_gamma=float(task["pqk_gamma"]),
        dm_batch_size=int(task["dm_batch_size"]),
    )
    return float(res["elapsed_s"])


# ---------------------------------------------------------------------------
# Aggregation, Subgroups 1-4 Orchestration Helpers
# ---------------------------------------------------------------------------

SUMMARY_METRIC_COLS: tuple[str, ...] = (
    "roc_auc",
    "accuracy",
    "balanced_accuracy",
    "pr_auc",
    "f1",
    "precision",
    "recall",
    "brier_score",
    "support_vector_ratio",
    "mean_purity",
    "density_matrix_time_s",
    "statevector_time_s",
    "kernel_time_s",
    "fit_time_s",
    "predict_time_s",
    "total_online_time_s",
)


def _fanout_group_metrics(
    group: dict[str, Any],
    res_by_kernel: dict[str, Any],
    *,
    seed: int,
    extra_fields: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in group["entries"]:
        m = res_by_kernel.get(entry.kernel)
        if m is None:
            continue
        clean_m = {
            k: v
            for k, v in m.items()
            if k not in {"y_pred", "decision_scores", "_artifacts"}
        }
        rows.append(
            {
                "model_id": entry.model_id,
                "family": entry.family,
                "role": entry.role,
                "kernel": entry.kernel,
                "display_label": entry.display_label,
                "seed": int(seed),
                **entry.structure,
                **extra_fields,
                **clean_m,
            }
        )
    return rows


def _aggregate_sweep_df(
    per_seed_df: pd.DataFrame,
    group_cols: Sequence[str],
) -> pd.DataFrame:
    if per_seed_df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for keys, grp in per_seed_df.groupby(list(group_cols), sort=False, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(group_cols, keys))
        for meta_col in (
            "family",
            "role",
            "kernel",
            "display_label",
            "raw_depth",
            "transpiled_depth",
            "transpiled_n_cx",
            "n_rotations",
            "noise_param_name",
            "noise_level_label",
            "p_2q",
            "p_1q",
            "t1_us",
            "t2_us",
            "delta_rel",
            "delta_add",
        ):
            if meta_col in grp.columns and meta_col not in row:
                row[meta_col] = grp[meta_col].iloc[0]
        row["n_seeds"] = int(grp["seed"].nunique()) if "seed" in grp.columns else len(grp)
        for col in SUMMARY_METRIC_COLS:
            if col in grp.columns:
                vals = grp[col].to_numpy(dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                row[f"{col}_mean"] = float(np.mean(vals)) if vals.size > 0 else math.nan
                row[f"{col}_std"] = (
                    float(np.std(vals, ddof=1))
                    if vals.size > 1
                    else (0.0 if vals.size == 1 else math.nan)
                )
        rows.append(row)
    return pd.DataFrame(rows)


def _format_thermal_label(t1_us: float | None, t2_us: float | None) -> str:
    if t1_us is None or t2_us is None or not math.isfinite(t1_us):
        return "inf/inf"
    return f"{int(round(t1_us))}/{int(round(t2_us))}"


def _thermal_intensity(t1_us: float | None) -> float:
    """Monotone increasing thermal decoherence rate intensity (0 at T1=inf, 1 at T1=100us, 10 at T1=10us)."""
    if t1_us is None or not math.isfinite(t1_us):
        return 0.0
    return float(100.0 / float(t1_us))


def _run_subgroups1_and_2(
    dedup_groups: list[dict[str, Any]],
    splits_by_seed: dict[int, tuple[np.ndarray, np.ndarray]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    encoder_name: str,
    seeds: Sequence[int],
    depol_grid: Sequence[float],
    thermal_grid: Sequence[tuple[float | None, float | None]],
    coherent_rel_grid: Sequence[float],
    coherent_add_grid: Sequence[float],
    combined_lambda_grid: Sequence[float],
    readout_eps_grid: Sequence[float],
    c_grid: Sequence[float],
    pqk_gamma_grid: Sequence[str | float],
    rbf_gamma_grid: Sequence[str | float],
    cv_folds: int,
    bootstrap_B: int,
    dm_batch_size: int,
    n_jobs: int,
) -> dict[str, Any]:
    """Execute Subgroups 1 (mechanistic sweeps) and 2 (combined NISQ + readout bridge + stats)."""
    ideal_cfg = NoiseChannelConfig()

    # 1. Classical RBF control (noise-free reference across all seeds)
    t0_shared = time.perf_counter()
    rbf_tasks = [
        {
            "X_train": splits_by_seed[s][0],
            "y_train": splits_by_seed[s][1],
            "X_test": X_test,
            "y_test": y_test,
            "seed": int(s),
            "c_grid": c_grid,
            "rbf_gamma_grid": rbf_gamma_grid,
            "cv_folds": cv_folds,
        }
        for s in seeds
    ]
    rbf_raw = _run_tasks(_classical_rbf_worker, rbf_tasks, n_jobs=n_jobs)
    rbf_by_seed: dict[int, dict[str, Any]] = {int(r["seed"]): r["result"] for r in rbf_raw}

    # 2. Ideal noiseless baseline for every unique circuit & seed (pure-state fast path!)
    # Reused across p_2q=0, T1/T2=inf, delta=0, lambda=0, and Readout-Noise Bridge!
    ideal_tasks: list[dict[str, Any]] = []
    for g_idx, grp in enumerate(dedup_groups):
        for s in seeds:
            ideal_tasks.append(
                {
                    "group_idx": g_idx,
                    "circuit_bytes": grp["circuit_bytes"],
                    "X_train": splits_by_seed[s][0],
                    "y_train": splits_by_seed[s][1],
                    "X_test": X_test,
                    "y_test": y_test,
                    "train_noise": ideal_cfg,
                    "test_noise": ideal_cfg,
                    "encoder_name": encoder_name,
                    "seed": int(s),
                    "kernels": sorted(grp["kernels"]),
                    "c_grid": c_grid,
                    "pqk_gamma_grid": pqk_gamma_grid,
                    "cv_folds": cv_folds,
                    "dm_batch_size": dm_batch_size,
                    "return_predictions": True,
                    "return_ideal_artifacts": True,
                    "tag": ("ideal", 0.0),
                }
            )
    ideal_results = _run_tasks(_circuit_noise_eval_worker, ideal_tasks, n_jobs=n_jobs)
    ideal_map: dict[tuple[int, int], dict[str, Any]] = {
        (r["group_idx"], r["seed"]): r["result"] for r in ideal_results
    }
    shared_wall_time_s = float(time.perf_counter() - t0_shared)

    # 3. Build all non-zero mechanistic sweep tasks (Subgroup 1) + combined NISQ tasks (Subgroup 2a)
    mech_tasks: list[dict[str, Any]] = []
    combined_tasks: list[dict[str, Any]] = []

    key_stat_lambdas = {
        float(combined_lambda_grid[0]),
        float(combined_lambda_grid[-1]),
    }
    for cand_l in (0.0, 1.0, 2.0, 3.0):
        if any(abs(cand_l - float(x)) < 1e-9 for x in combined_lambda_grid):
            key_stat_lambdas.add(cand_l)

    for g_idx, grp in enumerate(dedup_groups):
        kernels_sorted = sorted(grp["kernels"])
        for s in seeds:
            X_tr, y_tr = splits_by_seed[s]
            base_task = {
                "group_idx": g_idx,
                "circuit_bytes": grp["circuit_bytes"],
                "X_train": X_tr,
                "y_train": y_tr,
                "X_test": X_test,
                "y_test": y_test,
                "encoder_name": encoder_name,
                "seed": int(s),
                "kernels": kernels_sorted,
                "c_grid": c_grid,
                "pqk_gamma_grid": pqk_gamma_grid,
                "cv_folds": cv_folds,
                "dm_batch_size": dm_batch_size,
                "return_predictions": False,
                "return_ideal_artifacts": False,
            }

            # Subgroup 1a: Depolarizing (p_2q > 0)
            for p2 in depol_grid:
                if p2 == 0.0:
                    continue
                cfg = NoiseChannelConfig(p_1q=0.1 * float(p2), p_2q=float(p2))
                mech_tasks.append(
                    {
                        **base_task,
                        "train_noise": cfg,
                        "test_noise": cfg,
                        "tag": ("depolarizing", "noisy_train_noisy_test", float(p2)),
                    }
                )

            # Subgroup 1b: Thermal Relaxation (finite T1, T2)
            for t1_us, t2_us in thermal_grid:
                if t1_us is None or t2_us is None or not math.isfinite(t1_us):
                    continue
                cfg = NoiseChannelConfig(t1_us=float(t1_us), t2_us=float(t2_us))
                mech_tasks.append(
                    {
                        **base_task,
                        "train_noise": cfg,
                        "test_noise": cfg,
                        "tag": ("thermal_relaxation", "noisy_train_noisy_test", (float(t1_us), float(t2_us))),
                    }
                )

            # Subgroup 1c: Coherent multiplicative (pure-state fast path, both regimes)
            for d_rel in coherent_rel_grid:
                if d_rel == 0.0:
                    continue
                cfg = NoiseChannelConfig(delta_rel=float(d_rel))
                mech_tasks.append(
                    {
                        **base_task,
                        "train_noise": cfg,
                        "test_noise": cfg,
                        "tag": ("coherent_multiplicative", "noisy_train_noisy_test", float(d_rel)),
                    }
                )
                mech_tasks.append(
                    {
                        **base_task,
                        "train_noise": ideal_cfg,
                        "test_noise": cfg,
                        "tag": ("coherent_multiplicative", "ideal_train_noisy_test", float(d_rel)),
                    }
                )

            # Subgroup 1c: Coherent additive (pure-state fast path, both regimes)
            for d_add in coherent_add_grid:
                if d_add == 0.0:
                    continue
                cfg = NoiseChannelConfig(delta_add=float(d_add))
                mech_tasks.append(
                    {
                        **base_task,
                        "train_noise": cfg,
                        "test_noise": cfg,
                        "tag": ("coherent_additive", "noisy_train_noisy_test", float(d_add)),
                    }
                )
                mech_tasks.append(
                    {
                        **base_task,
                        "train_noise": ideal_cfg,
                        "test_noise": cfg,
                        "tag": ("coherent_additive", "ideal_train_noisy_test", float(d_add)),
                    }
                )

            # Subgroup 2a: Combined NISQ stress (lambda > 0)
            for lam in combined_lambda_grid:
                if lam == 0.0:
                    continue
                cfg = make_combined_nisq_config(float(lam))
                combined_tasks.append(
                    {
                        **base_task,
                        "train_noise": cfg,
                        "test_noise": cfg,
                        "return_predictions": any(
                            abs(float(lam) - kl) < 1e-9 for kl in key_stat_lambdas
                        ),
                        "tag": ("combined_nisq", float(lam)),
                    }
                )

    print(
        f"[{EXPERIMENT_NAME}] Running Subgroup 1 (mechanistic-noise-sweeps: "
        f"{len(mech_tasks)} tasks) ..."
    )
    t0_sg1 = time.perf_counter()
    mech_results = _run_tasks(_circuit_noise_eval_worker, mech_tasks, n_jobs=n_jobs)
    sg1_sweep_wall_time_s = float(time.perf_counter() - t0_sg1)

    print(
        f"[{EXPERIMENT_NAME}] Running Subgroup 2 (combined-nisq-stress: "
        f"{len(combined_tasks)} tasks + readout bridge) ..."
    )
    t0_sg2 = time.perf_counter()
    combined_results = _run_tasks(_circuit_noise_eval_worker, combined_tasks, n_jobs=n_jobs)
    sg2_sweep_wall_time_s = float(time.perf_counter() - t0_sg2)

    # Assemble Subgroup 1 per-seed rows (including reused ideal endpoints + classical RBF control)
    mech_rows: list[dict[str, Any]] = []
    # Ideal endpoints for all mechanistic channels
    for g_idx, grp in enumerate(dedup_groups):
        for s in seeds:
            ideal_res = ideal_map[(g_idx, int(s))]
            # Depolarizing p_2q=0
            mech_rows.extend(
                _fanout_group_metrics(
                    grp,
                    ideal_res,
                    seed=int(s),
                    extra_fields={
                        "channel": "depolarizing",
                        "regime": "noisy_train_noisy_test",
                        "noise_param_name": "p_2q",
                        "noise_intensity": 0.0,
                        "noise_level_label": "0.0",
                        "p_2q": 0.0,
                        "p_1q": 0.0,
                        "t1_us": math.inf,
                        "t2_us": math.inf,
                        "delta_rel": 0.0,
                        "delta_add": 0.0,
                    },
                )
            )
            # Thermal T1/T2 = inf
            mech_rows.extend(
                _fanout_group_metrics(
                    grp,
                    ideal_res,
                    seed=int(s),
                    extra_fields={
                        "channel": "thermal_relaxation",
                        "regime": "noisy_train_noisy_test",
                        "noise_param_name": "T1_T2_us",
                        "noise_intensity": 0.0,
                        "noise_level_label": "inf/inf",
                        "p_2q": 0.0,
                        "p_1q": 0.0,
                        "t1_us": math.inf,
                        "t2_us": math.inf,
                        "delta_rel": 0.0,
                        "delta_add": 0.0,
                    },
                )
            )
            # Coherent multiplicative & additive at delta=0 for both regimes
            for ch_name, pname in (
                ("coherent_multiplicative", "delta_rel"),
                ("coherent_additive", "delta_add"),
            ):
                for reg in ("noisy_train_noisy_test", "ideal_train_noisy_test"):
                    mech_rows.extend(
                        _fanout_group_metrics(
                            grp,
                            ideal_res,
                            seed=int(s),
                            extra_fields={
                                "channel": ch_name,
                                "regime": reg,
                                "noise_param_name": pname,
                                "noise_intensity": 0.0,
                                "noise_level_label": "0.0",
                                "p_2q": 0.0,
                                "p_1q": 0.0,
                                "t1_us": math.inf,
                                "t2_us": math.inf,
                                "delta_rel": 0.0,
                                "delta_add": 0.0,
                            },
                        )
                    )

    for item in mech_results:
        grp = dedup_groups[item["group_idx"]]
        s = int(item["seed"])
        ch, reg, val = item["tag"]
        if ch == "depolarizing":
            p2 = float(val)
            extra = {
                "channel": ch,
                "regime": reg,
                "noise_param_name": "p_2q",
                "noise_intensity": p2,
                "noise_level_label": f"{p2:g}",
                "p_2q": p2,
                "p_1q": 0.1 * p2,
                "t1_us": math.inf,
                "t2_us": math.inf,
                "delta_rel": 0.0,
                "delta_add": 0.0,
            }
        elif ch == "thermal_relaxation":
            t1_u, t2_u = float(val[0]), float(val[1])
            extra = {
                "channel": ch,
                "regime": reg,
                "noise_param_name": "T1_T2_us",
                "noise_intensity": _thermal_intensity(t1_u),
                "noise_level_label": _format_thermal_label(t1_u, t2_u),
                "p_2q": 0.0,
                "p_1q": 0.0,
                "t1_us": t1_u,
                "t2_us": t2_u,
                "delta_rel": 0.0,
                "delta_add": 0.0,
            }
        elif ch == "coherent_multiplicative":
            dr = float(val)
            extra = {
                "channel": ch,
                "regime": reg,
                "noise_param_name": "delta_rel",
                "noise_intensity": dr,
                "noise_level_label": f"{dr:g}",
                "p_2q": 0.0,
                "p_1q": 0.0,
                "t1_us": math.inf,
                "t2_us": math.inf,
                "delta_rel": dr,
                "delta_add": 0.0,
            }
        else:
            da = float(val)
            extra = {
                "channel": ch,
                "regime": reg,
                "noise_param_name": "delta_add",
                "noise_intensity": da,
                "noise_level_label": f"{da:g}",
                "p_2q": 0.0,
                "p_1q": 0.0,
                "t1_us": math.inf,
                "t2_us": math.inf,
                "delta_rel": 0.0,
                "delta_add": da,
            }
        mech_rows.extend(_fanout_group_metrics(grp, item["result"], seed=s, extra_fields=extra))

    # Add noise-free Classical RBF control row at ideal reference
    for s in seeds:
        rbf_m = {
            k: v for k, v in rbf_by_seed[int(s)].items() if k not in {"y_pred", "decision_scores"}
        }
        mech_rows.append(
            {
                "model_id": "classical_rbf",
                "family": "classical_control",
                "role": "classical_rbf",
                "kernel": "rbf",
                "display_label": "Classical RBF SVM",
                "seed": int(s),
                "raw_depth": 0,
                "transpiled_depth": 0,
                "transpiled_n_cx": 0,
                "n_rotations": 0,
                "n_gates": 0,
                "native_1q_gates": 0,
                "native_total_gates": 0,
                "channel": "classical_control",
                "regime": "noiseless_classical",
                "noise_param_name": "none",
                "noise_intensity": 0.0,
                "noise_level_label": "0.0",
                "p_2q": 0.0,
                "p_1q": 0.0,
                "t1_us": math.inf,
                "t2_us": math.inf,
                "delta_rel": 0.0,
                "delta_add": 0.0,
                **rbf_m,
            }
        )

    mech_per_seed_df = pd.DataFrame(mech_rows)
    table01_df = _aggregate_sweep_df(
        mech_per_seed_df,
        ["channel", "regime", "noise_intensity", "model_id"],
    )

    # Assemble Subgroup 2a (Combined NISQ stress) + store seed0 predictions at key lambdas for CI/McNemar
    combined_rows: list[dict[str, Any]] = []
    # preds_store[(model_id, lam)] = {"y_pred": ..., "decision_scores": ...} from seed[0]
    ref_seed = int(seeds[0])
    preds_store: dict[tuple[str, float], dict[str, np.ndarray]] = {}

    # Seed 0 Classical RBF predictions
    preds_store[("classical_rbf", 0.0)] = {
        "y_pred": rbf_by_seed[ref_seed]["y_pred"],
        "decision_scores": rbf_by_seed[ref_seed]["decision_scores"],
    }

    # lambda = 0.0 from ideal_map
    for g_idx, grp in enumerate(dedup_groups):
        for s in seeds:
            res = ideal_map[(g_idx, int(s))]
            combined_rows.extend(
                _fanout_group_metrics(
                    grp,
                    res,
                    seed=int(s),
                    extra_fields={
                        "lambda_intensity": 0.0,
                        "p_2q": 0.0,
                        "p_1q": 0.0,
                        "t1_us": math.inf,
                        "t2_us": math.inf,
                        "delta_rel": 0.0,
                        "delta_add": 0.0,
                    },
                )
            )
            if int(s) == ref_seed:
                for entry in grp["entries"]:
                    km = res.get(entry.kernel)
                    if km is not None and "y_pred" in km:
                        preds_store[(entry.model_id, 0.0)] = {
                            "y_pred": km["y_pred"],
                            "decision_scores": km["decision_scores"],
                        }

    for item in combined_results:
        grp = dedup_groups[item["group_idx"]]
        s = int(item["seed"])
        _, lam = item["tag"]
        lam_f = float(lam)
        cfg = make_combined_nisq_config(lam_f)
        combined_rows.extend(
            _fanout_group_metrics(
                grp,
                item["result"],
                seed=s,
                extra_fields={
                    "lambda_intensity": lam_f,
                    "p_2q": cfg.p_2q,
                    "p_1q": cfg.p_1q,
                    "t1_us": cfg.t1_us if cfg.t1_us is not None else math.inf,
                    "t2_us": cfg.t2_us if cfg.t2_us is not None else math.inf,
                    "delta_rel": cfg.delta_rel,
                    "delta_add": cfg.delta_add,
                },
            )
        )
        if s == ref_seed:
            for entry in grp["entries"]:
                km = item["result"].get(entry.kernel)
                if km is not None and "y_pred" in km:
                    preds_store[(entry.model_id, lam_f)] = {
                        "y_pred": km["y_pred"],
                        "decision_scores": km["decision_scores"],
                    }

    # Include Classical RBF horizontal reference at every lambda
    for lam in combined_lambda_grid:
        lam_f = float(lam)
        cfg = make_combined_nisq_config(lam_f)
        for s in seeds:
            rbf_m = {
                k: v for k, v in rbf_by_seed[int(s)].items() if k not in {"y_pred", "decision_scores"}
            }
            combined_rows.append(
                {
                    "model_id": "classical_rbf",
                    "family": "classical_control",
                    "role": "classical_rbf",
                    "kernel": "rbf",
                    "display_label": "Classical RBF SVM",
                    "seed": int(s),
                    "raw_depth": 0,
                    "transpiled_depth": 0,
                    "transpiled_n_cx": 0,
                    "n_rotations": 0,
                    "n_gates": 0,
                    "native_1q_gates": 0,
                    "native_total_gates": 0,
                    "lambda_intensity": lam_f,
                    "p_2q": cfg.p_2q,
                    "p_1q": cfg.p_1q,
                    "t1_us": cfg.t1_us if cfg.t1_us is not None else math.inf,
                    "t2_us": cfg.t2_us if cfg.t2_us is not None else math.inf,
                    "delta_rel": cfg.delta_rel,
                    "delta_add": cfg.delta_add,
                    **rbf_m,
                }
            )
        preds_store[("classical_rbf", lam_f)] = preds_store[("classical_rbf", 0.0)]

    combined_per_seed_df = pd.DataFrame(combined_rows)
    table02_df = _aggregate_sweep_df(
        combined_per_seed_df,
        ["lambda_intensity", "model_id"],
    )

    # Bootstrap 95% CIs & paired McNemar tests at key lambda points
    ci_map: dict[tuple[str, float], dict[str, float]] = {}
    mcnemar_rows: list[dict[str, Any]] = []
    for (mid, lam_f), pdict in sorted(preds_store.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        ci_map[(mid, lam_f)] = bootstrap_ci(
            y_test,
            pdict["y_pred"],
            pdict["decision_scores"],
            n_bootstrap=bootstrap_B,
            seed=42,
        )

    # Attach CIs & McNemar p-values onto table02_df
    ci_auc_lo, ci_auc_hi, ci_acc_lo, ci_acc_hi = [], [], [], []
    mcn_vs_single, mcn_vs_rbf = [], []
    for _, row in table02_df.iterrows():
        mid = str(row["model_id"])
        lam_f = float(row["lambda_intensity"])
        kernel = str(row["kernel"])
        ci = ci_map.get((mid, lam_f))
        if ci is not None:
            ci_auc_lo.append(ci["roc_auc_ci_low"])
            ci_auc_hi.append(ci["roc_auc_ci_high"])
            ci_acc_lo.append(ci["accuracy_ci_low"])
            ci_acc_hi.append(ci["accuracy_ci_high"])
        else:
            ci_auc_lo.append(math.nan)
            ci_auc_hi.append(math.nan)
            ci_acc_lo.append(math.nan)
            ci_acc_hi.append(math.nan)

        p_a = preds_store.get((mid, lam_f))
        p_rbf = preds_store.get(("classical_rbf", lam_f))
        single_id = f"ga_{kernel}_single_obj_best" if kernel in {"pqk", "fqk"} else None
        p_single = preds_store.get((single_id, lam_f)) if single_id is not None else None

        if p_a is not None and p_rbf is not None and mid != "classical_rbf":
            mc_r = exact_mcnemar_test(y_test, p_a["y_pred"], p_rbf["y_pred"])
            mcn_vs_rbf.append(float(mc_r["p_value"]))
            mcnemar_rows.append(
                {
                    "lambda_intensity": lam_f,
                    "model_a": mid,
                    "model_b": "classical_rbf",
                    **mc_r,
                }
            )
        else:
            mcn_vs_rbf.append(math.nan)

        if p_a is not None and p_single is not None and mid != single_id:
            mc_s = exact_mcnemar_test(y_test, p_a["y_pred"], p_single["y_pred"])
            mcn_vs_single.append(float(mc_s["p_value"]))
            mcnemar_rows.append(
                {
                    "lambda_intensity": lam_f,
                    "model_a": mid,
                    "model_b": str(single_id),
                    **mc_s,
                }
            )
        else:
            mcn_vs_single.append(math.nan)

    table02_df["roc_auc_ci_low"] = ci_auc_lo
    table02_df["roc_auc_ci_high"] = ci_auc_hi
    table02_df["accuracy_ci_low"] = ci_acc_lo
    table02_df["accuracy_ci_high"] = ci_acc_hi
    table02_df["mcnemar_p_vs_single_obj"] = mcn_vs_single
    table02_df["mcnemar_p_vs_rbf"] = mcn_vs_rbf
    mcnemar_df = pd.DataFrame(mcnemar_rows)

    # Automatic crossover intensity detection
    crossover_rows: list[dict[str, Any]] = []
    compact_roles = (
        "pareto2d_shallow",
        "pareto2d_knee",
        "pareto3d_shallow",
        "pareto3d_knee",
        "pareto3d_min_cx",
    )
    deeper_targets = (
        "single_obj_best",
        "zz_linear_r3",
        "efficient_su2_linear_r2",
    )
    for kernel in DEFAULT_KERNELS:
        k_df = table02_df[table02_df["kernel"] == kernel]
        for c_role in compact_roles:
            c_sub = k_df[k_df["role"] == c_role].sort_values("lambda_intensity")
            if c_sub.empty:
                continue
            for b_role in deeper_targets:
                b_sub = k_df[k_df["role"] == b_role].sort_values("lambda_intensity")
                if b_sub.empty:
                    continue
                merged = pd.merge(
                    c_sub[["lambda_intensity", "roc_auc_mean", "accuracy_mean"]],
                    b_sub[["lambda_intensity", "roc_auc_mean", "accuracy_mean"]],
                    on="lambda_intensity",
                    suffixes=("_compact", "_baseline"),
                ).sort_values("lambda_intensity")
                if merged.empty:
                    continue
                cross_auc = detect_crossover_intensity(
                    merged["lambda_intensity"].to_numpy(),
                    merged["roc_auc_mean_compact"].to_numpy(),
                    merged["roc_auc_mean_baseline"].to_numpy(),
                )
                cross_acc = detect_crossover_intensity(
                    merged["lambda_intensity"].to_numpy(),
                    merged["accuracy_mean_compact"].to_numpy(),
                    merged["accuracy_mean_baseline"].to_numpy(),
                )
                crossover_rows.append(
                    {
                        "kernel": kernel,
                        "compact_model": str(c_sub["model_id"].iloc[0]),
                        "compact_role": c_role,
                        "baseline_model": str(b_sub["model_id"].iloc[0]),
                        "baseline_role": b_role,
                        "roc_auc_crossover_detected": cross_auc["crossover_detected"],
                        "roc_auc_crossover_type": cross_auc["crossover_type"],
                        "roc_auc_lambda_crossover": cross_auc["lambda_crossover"],
                        "roc_auc_delta_at_zero": cross_auc["delta_at_zero"],
                        "roc_auc_delta_at_max": cross_auc["delta_at_max"],
                        "accuracy_crossover_detected": cross_acc["crossover_detected"],
                        "accuracy_lambda_crossover": cross_acc["lambda_crossover"],
                    }
                )
    crossover_df = pd.DataFrame(crossover_rows)

    # Subgroup 2b: Readout-Noise Bridge (Nguyen et al., 2026 comparison, fixed ideal (C*, gamma*))
    t0_ro = time.perf_counter()
    readout_rows: list[dict[str, Any]] = []
    for g_idx, grp in enumerate(dedup_groups):
        for s in seeds:
            _, y_tr = splits_by_seed[int(s)]
            ideal_res = ideal_map[(g_idx, int(s))]
            arts = ideal_res["_artifacts"]
            for eps in readout_eps_grid:
                eps_f = float(eps)
                if eps_f == 0.0:
                    readout_rows.extend(
                        _fanout_group_metrics(
                            grp,
                            ideal_res,
                            seed=int(s),
                            extra_fields={
                                "channel": "readout_bridge",
                                "regime": "fixed_ideal_hyperparams",
                                "noise_param_name": "epsilon",
                                "noise_intensity": 0.0,
                                "noise_level_label": "0.0",
                                "epsilon": 0.0,
                            },
                        )
                    )
                    continue
                per_k_ro: dict[str, Any] = {}
                if "fqk" in grp["kernels"]:
                    c_star = float(ideal_res["fqk"]["best_C"])
                    K_tr_ro = apply_readout_noise_fqk(arts["K_fqk_train"], eps_f)
                    K_te_ro = apply_readout_noise_fqk(arts["K_fqk_test"], eps_f)
                    per_k_ro["fqk"] = fit_and_eval_fqk_from_grams(
                        K_tr_ro,
                        y_tr,
                        K_te_ro,
                        y_test,
                        c_grid=c_grid,
                        cv_folds=cv_folds,
                        seed=int(s),
                        fixed_c=c_star,
                        mean_purity=1.0,
                    )
                if "pqk" in grp["kernels"]:
                    c_star = float(ideal_res["pqk"]["best_C"])
                    g_star = float(ideal_res["pqk"]["best_gamma_numeric"])
                    R_tr_ro = apply_readout_noise_pqk(arts["R_train"], eps_f)
                    R_te_ro = apply_readout_noise_pqk(arts["R_test"], eps_f)
                    per_k_ro["pqk"] = fit_and_eval_pqk_from_bloch(
                        R_tr_ro,
                        y_tr,
                        R_te_ro,
                        y_test,
                        c_grid=c_grid,
                        pqk_gamma_grid=pqk_gamma_grid,
                        cv_folds=cv_folds,
                        seed=int(s),
                        fixed_c=c_star,
                        fixed_gamma_numeric=g_star,
                        mean_purity=1.0,
                    )
                readout_rows.extend(
                    _fanout_group_metrics(
                        grp,
                        per_k_ro,
                        seed=int(s),
                        extra_fields={
                            "channel": "readout_bridge",
                            "regime": "fixed_ideal_hyperparams",
                            "noise_param_name": "epsilon",
                            "noise_intensity": eps_f,
                            "noise_level_label": f"{eps_f:g}",
                            "epsilon": eps_f,
                        },
                    )
                )
    readout_per_seed_df = pd.DataFrame(readout_rows)
    readout_summary_df = _aggregate_sweep_df(
        readout_per_seed_df, ["epsilon", "model_id"]
    )
    readout_wall_time_s = float(time.perf_counter() - t0_ro)

    return {
        "rbf_by_seed": rbf_by_seed,
        "ideal_map": ideal_map,
        "mech_per_seed_df": mech_per_seed_df,
        "table01_df": table01_df,
        "combined_per_seed_df": combined_per_seed_df,
        "table02_df": table02_df,
        "mcnemar_df": mcnemar_df,
        "crossover_df": crossover_df,
        "readout_per_seed_df": readout_per_seed_df,
        "readout_summary_df": readout_summary_df,
        "bootstrap_ci": {
            f"{mid}__lam{lam_f:g}": val for (mid, lam_f), val in ci_map.items()
        },
        "subgroup1_mechanistic_wall_time_s": float(shared_wall_time_s + sg1_sweep_wall_time_s),
        "subgroup2_combined_wall_time_s": float(sg2_sweep_wall_time_s + readout_wall_time_s),
    }


def _run_subgroup3_retention_and_geometry(
    dedup_groups: list[dict[str, Any]],
    table01_df: pd.DataFrame,
    table02_df: pd.DataFrame,
    readout_summary_df: pd.DataFrame,
    X_pool_5k: np.ndarray,
    y_pool_5k: np.ndarray,
    *,
    encoder_name: str,
    combined_lambda_grid: Sequence[float],
    n_diag: int,
    n_cu_diag: int,
    dm_batch_size: int,
    n_jobs: int,
) -> dict[str, Any]:
    """Subgroup 3: Resilience indices, AURC, structural correlations, noisy kernel geometry & CU check."""
    resilience_rows: list[dict[str, Any]] = []

    def _collect_channel_resilience(
        df: pd.DataFrame,
        *,
        channel_key: str,
        x_col: str,
        nominal_val: float | None = None,
    ) -> None:
        q_df = df[df["kernel"].isin(["pqk", "fqk"])]
        for mid, grp in q_df.groupby("model_id", sort=False):
            g_sorted = grp.sort_values(x_col)
            xs = g_sorted[x_col].to_numpy(dtype=np.float64)
            aucs = g_sorted["roc_auc_mean"].to_numpy(dtype=np.float64)
            accs = g_sorted["accuracy_mean"].to_numpy(dtype=np.float64)
            nom_idx: int | None = None
            if nominal_val is not None:
                nom_idx = int(np.argmin(np.abs(xs - float(nominal_val))))
            res = compute_resilience_metrics(xs, aucs, accs, nominal_idx=nom_idx)
            first = g_sorted.iloc[0]
            resilience_rows.append(
                {
                    "channel": channel_key,
                    "model_id": str(mid),
                    "family": str(first["family"]),
                    "role": str(first["role"]),
                    "kernel": str(first["kernel"]),
                    "display_label": str(first["display_label"]),
                    "raw_depth": int(first["raw_depth"]),
                    "transpiled_depth": int(first["transpiled_depth"]),
                    "transpiled_n_cx": int(first["transpiled_n_cx"]),
                    "n_rotations": int(first["n_rotations"]),
                    **res,
                }
            )

    # Mechanistic channels
    _collect_channel_resilience(
        table01_df[table01_df["channel"] == "depolarizing"],
        channel_key="depolarizing",
        x_col="noise_intensity",
        nominal_val=0.01,
    )
    _collect_channel_resilience(
        table01_df[table01_df["channel"] == "thermal_relaxation"],
        channel_key="thermal_relaxation",
        x_col="noise_intensity",
        nominal_val=1.0,
    )
    for ch_base, short_ch in (
        ("coherent_multiplicative", "coherent_rel"),
        ("coherent_additive", "coherent_add"),
    ):
        for reg, reg_tag in (
            ("noisy_train_noisy_test", "noisy_train"),
            ("ideal_train_noisy_test", "ideal_train_drift"),
        ):
            sub = table01_df[
                (table01_df["channel"] == ch_base) & (table01_df["regime"] == reg)
            ]
            if not sub.empty:
                _collect_channel_resilience(
                    sub,
                    channel_key=f"{short_ch}_{reg_tag}",
                    x_col="noise_intensity",
                    nominal_val=0.05,
                )

    # Combined NISQ stress
    _collect_channel_resilience(
        table02_df,
        channel_key="combined_nisq",
        x_col="lambda_intensity",
        nominal_val=1.0,
    )
    # Readout bridge
    if not readout_summary_df.empty:
        _collect_channel_resilience(
            readout_summary_df,
            channel_key="readout_bridge",
            x_col="epsilon",
            nominal_val=0.10,
        )

    table03_df = pd.DataFrame(resilience_rows)

    # Structural correlations (Spearman & Pearson with p-values)
    corr_rows: list[dict[str, Any]] = []
    for channel_key in table03_df["channel"].unique():
        ch_df = table03_df[table03_df["channel"] == channel_key]
        for scope_name, scope_df in (
            ("all_quantum", ch_df),
            ("pqk", ch_df[ch_df["kernel"] == "pqk"]),
            ("fqk", ch_df[ch_df["kernel"] == "fqk"]),
        ):
            if len(scope_df) < 3:
                continue
            for res_col in ("degradation_rate_auc", "AURC_auc", "R_auc_severe"):
                y_v = scope_df[res_col].to_numpy(dtype=np.float64)
                for struct_col in ("transpiled_depth", "transpiled_n_cx", "n_rotations"):
                    x_v = scope_df[struct_col].to_numpy(dtype=np.float64)
                    if float(np.std(x_v)) > 1e-12 and float(np.std(y_v)) > 1e-12:
                        sp_rho, sp_p = spearmanr(x_v, y_v)
                        pe_r, pe_p = pearsonr(x_v, y_v)
                    else:
                        sp_rho, sp_p, pe_r, pe_p = math.nan, math.nan, math.nan, math.nan
                    corr_rows.append(
                        {
                            "channel": channel_key,
                            "scope": scope_name,
                            "resilience_metric": res_col,
                            "structural_metric": struct_col,
                            "n_models": int(len(scope_df)),
                            "spearman_rho": float(sp_rho) if math.isfinite(sp_rho) else math.nan,
                            "spearman_p": float(sp_p) if math.isfinite(sp_p) else math.nan,
                            "pearson_r": float(pe_r) if math.isfinite(pe_r) else math.nan,
                            "pearson_p": float(pe_p) if math.isfinite(pe_p) else math.nan,
                        }
                    )
    corr_df = pd.DataFrame(corr_rows)

    # Class-ordered diagnostic sample (50% background, 50% signal from quantum_pool_5k, seed=42)
    X_diag_raw, y_diag_raw = sample_stratified(X_pool_5k, y_pool_5k, n_diag, seed=42)
    order_cls = np.argsort(y_diag_raw, kind="mergesort")
    X_diag_raw = X_diag_raw[order_cls]
    y_diag = y_diag_raw[order_cls]
    diag_scaler = make_angular_scaler(encoder_name, seed=42)
    X_diag_ang = diag_scaler.fit_transform(X_diag_raw)

    diag_tasks: list[dict[str, Any]] = []
    for g_idx, grp in enumerate(dedup_groups):
        for lam in combined_lambda_grid:
            diag_tasks.append(
                {
                    "group_idx": g_idx,
                    "circuit_bytes": grp["circuit_bytes"],
                    "kernels": sorted(grp["kernels"]),
                    "X_diag_ang": X_diag_ang,
                    "y_diag": y_diag,
                    "lambda_intensity": float(lam),
                    "dm_batch_size": dm_batch_size,
                }
            )
    diag_raw = _run_tasks(_diag_geometry_worker, diag_tasks, n_jobs=n_jobs)
    geom_rows: list[dict[str, Any]] = []
    for batch in diag_raw:
        for item in batch:
            grp = dedup_groups[item["group_idx"]]
            for entry in grp["entries"]:
                if entry.kernel != item["kernel"]:
                    continue
                geom_rows.append(
                    {
                        "model_id": entry.model_id,
                        "family": entry.family,
                        "role": entry.role,
                        "kernel": entry.kernel,
                        "display_label": entry.display_label,
                        **entry.structure,
                        "lambda_intensity": item["lambda_intensity"],
                        "mean_purity": item["mean_purity"],
                        "off_diag_mean": item["off_diag_mean"],
                        "off_diag_std": item["off_diag_std"],
                        "off_diag_var": item["off_diag_var"],
                        "within_class_mean": item["within_class_mean"],
                        "between_class_mean": item["between_class_mean"],
                        "class_separation_gap": item["class_separation_gap"],
                        "effective_rank": item["effective_rank"],
                        "top5_eigenvalue_energy": item["top5_eigenvalue_energy"],
                        "centered_kta": item["centered_kta"],
                    }
                )
    table04_df = pd.DataFrame(geom_rows)

    # FQK Hilbert-Schmidt vs Compute-Uncompute diagnostic on representative subset (N_cu samples)
    X_cu_raw, y_cu_raw = sample_stratified(X_pool_5k, y_pool_5k, n_cu_diag, seed=42)
    X_cu_ang = diag_scaler.transform(X_cu_raw)
    cu_target_roles = {"pareto3d_knee", "single_obj_best", "zz_linear_r1"}
    cu_lambdas = [
        float(lam)
        for lam in combined_lambda_grid
        if lam in (0.0, 1.0, float(combined_lambda_grid[-1]))
    ]
    cu_tasks: list[dict[str, Any]] = []
    seen_cu_ids: set[str] = set()
    for grp in dedup_groups:
        for entry in grp["entries"]:
            if entry.kernel == "fqk" and entry.role in cu_target_roles and entry.model_id not in seen_cu_ids:
                seen_cu_ids.add(entry.model_id)
                for lam in cu_lambdas:
                    cu_tasks.append(
                        {
                            "model_id": entry.model_id,
                            "circuit_bytes": grp["circuit_bytes"],
                            "X_cu_ang": X_cu_ang,
                            "y_cu": y_cu_raw,
                            "lambda_intensity": lam,
                            "dm_batch_size": dm_batch_size,
                        }
                    )
    cu_diag_rows = _run_tasks(_cu_diag_worker, cu_tasks, n_jobs=n_jobs)
    cu_diag_df = pd.DataFrame(cu_diag_rows)

    return {
        "table03_df": table03_df,
        "corr_df": corr_df,
        "table04_df": table04_df,
        "cu_diag_df": cu_diag_df,
    }


# Representative roles evaluated in the contention-free single-threaded online timing pass
CLEAN_BENCHMARK_FULL_ROLES: tuple[str, ...] = (
    "single_obj_best",
    "pareto2d_knee",
    "pareto3d_knee",
    "pareto3d_shallow",
    "z_feature_map_r1",
    "zz_linear_r3",
    "noise_aware_single",
    "noise_aware_pareto3d",
)
CLEAN_BENCHMARK_DRY_ROLES: tuple[str, ...] = (
    "single_obj_best",
    "pareto3d_knee",
    "z_feature_map_r1",
    "noise_aware_pareto3d",
)


def _single_thread_blas_context() -> Any:
    """Return a context manager enforcing single-threaded BLAS/OpenMP without concurrent workers."""
    _configure_worker_blas_threads()
    try:
        from threadpoolctl import threadpool_limits

        return threadpool_limits(limits=1)
    except Exception:
        return contextlib.nullcontext()


def _load_exp04_offline_timings(
    manifest_info: dict[str, Any],
    *,
    exp04_dir: str | Path | None = None,
    out_root: Path,
) -> dict[str, Any]:
    """Load Experiment 4 offline GA timings from exp04_summary.json when available."""
    manifest_path = Path(manifest_info["manifest_path"])
    candidates: list[Path] = [
        manifest_path.parent / "exp04_summary.json",
        manifest_path.parent.parent / "exp04_summary.json",
    ]
    if exp04_dir is not None and str(exp04_dir).strip():
        exp04_root = Path(exp04_dir)
        candidates.append(exp04_root / "exp04_summary.json")
        if exp04_root.is_dir():
            candidates.extend(sorted(exp04_root.rglob("exp04_summary.json")))

    seen: set[Path] = set()
    for cand in candidates:
        if cand in seen or not cand.is_file():
            continue
        seen.add(cand)
        try:
            payload = json.loads(cand.read_text(encoding="utf-8"))
        except Exception:
            continue
        offline = payload.get("timings", {}).get("offline_search", {})
        by_km = offline.get("by_kernel_mode")
        if not isinstance(by_km, dict) or not by_km:
            continue
        ga_cfg = payload.get("ga_config", {}) if isinstance(payload.get("ga_config"), dict) else {}
        pop_val = ga_cfg.get("population_size")
        gen_val = ga_cfg.get("num_generations")
        pop_int = int(pop_val) if isinstance(pop_val, (int, float)) and pop_val > 0 else 40
        gen_int = int(gen_val) if isinstance(gen_val, (int, float)) and gen_val > 0 else 200
        return {
            "available": True,
            "source_relative": to_repo_relative_path(cand, fallback_base=out_root),
            "population_size": pop_int,
            "num_generations": gen_int,
            "total_evals": int(pop_int * gen_int),
            "by_kernel_mode": by_km,
        }

    return {
        "available": False,
        "source_relative": None,
        "population_size": None,
        "num_generations": None,
        "total_evals": None,
        "by_kernel_mode": {},
    }


def _extract_exp04_mode_timing(
    exp04_offline_timings: dict[str, Any],
    kernel: str,
    mode_name: str,
) -> dict[str, Any] | None:
    if not exp04_offline_timings.get("available"):
        return None
    by_km = exp04_offline_timings.get("by_kernel_mode", {})
    k_block = by_km.get(kernel)
    if not isinstance(k_block, dict):
        return None
    m_block = k_block.get(mode_name)
    if not isinstance(m_block, dict):
        return None
    val = m_block.get("evolution_time_s_mean")
    if val is None or not math.isfinite(float(val)) or float(val) <= 0.0:
        return None
    return m_block


def _run_clean_single_thread_online_benchmark(
    catalog: Sequence[CatalogCircuitEntry],
    na_catalog: Sequence[CatalogCircuitEntry],
    splits_by_seed: dict[int, tuple[np.ndarray, np.ndarray]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    encoder_name: str,
    seeds: Sequence[int],
    c_grid: Sequence[float],
    pqk_gamma_grid: Sequence[str | float],
    rbf_gamma_grid: Sequence[str | float],
    cv_folds: int,
    dm_batch_size: int,
    dry_run: bool,
) -> dict[str, Any]:
    """Strictly sequential single-threaded online timing benchmark at lambda in {0.0, 1.0}."""
    t0_clean = time.perf_counter()
    ref_seed = 42 if 42 in splits_by_seed else int(seeds[0])
    X_tr_ref, y_tr_ref = splits_by_seed[ref_seed]
    n_train = int(len(y_tr_ref))
    n_test = int(len(y_test))

    target_roles = set(CLEAN_BENCHMARK_DRY_ROLES if dry_run else CLEAN_BENCHMARK_FULL_ROLES)
    selected_entries = [
        entry for entry in (*catalog, *na_catalog) if entry.role in target_roles
    ]
    dedup_selected = deduplicate_catalog_by_signature(selected_entries)

    print(
        f"[{EXPERIMENT_NAME}] Running contention-free single-threaded online timing pass "
        f"(seed={ref_seed}, N_train={n_train}, N_test={n_test}, "
        f"{len(selected_entries)} roles / {len(dedup_selected)} unique circuits + classical_rbf, "
        f"lambda in {{0.0, 1.0}}) ..."
    )

    rows: list[dict[str, Any]] = []
    benchmark_dict: dict[str, dict[str, dict[str, Any]]] = {
        "lambda_0.0": {},
        "lambda_1.0": {},
    }

    with _single_thread_blas_context():
        # 1. Classical RBF control (noise-independent; measured once strictly single-threaded)
        rbf_res = evaluate_classical_rbf_on_split(
            X_tr_ref,
            y_tr_ref,
            X_test,
            y_test,
            seed=ref_seed,
            c_grid=c_grid,
            gamma_grid=rbf_gamma_grid,
            cv_folds=cv_folds,
            return_predictions=False,
        )
        rbf_dm = 0.0
        rbf_sv = 0.0
        rbf_k = 0.0
        rbf_fit = float(rbf_res["fit_time_s"])
        rbf_pred = float(rbf_res["predict_time_s"])
        rbf_tot = float(rbf_dm + rbf_sv + rbf_k + rbf_fit + rbf_pred)

        for lam in (0.0, 1.0):
            lam_key = f"lambda_{lam:.1f}"
            rbf_entry = {
                "role": "classical_rbf",
                "kernel": "rbf",
                "family": "classical_control",
                "seed": ref_seed,
                "n_train": n_train,
                "n_test": n_test,
                "transpiled_depth": 0,
                "transpiled_n_cx": 0,
                "density_matrix_time_s": rbf_dm,
                "statevector_time_s": rbf_sv,
                "kernel_time_s": rbf_k,
                "fit_time_s": rbf_fit,
                "predict_time_s": rbf_pred,
                "total_online_time_s": rbf_tot,
            }
            benchmark_dict[lam_key]["classical_rbf"] = rbf_entry
            rows.append(
                {
                    "lambda_intensity": float(lam),
                    "lambda_key": lam_key,
                    "model_id": "classical_rbf",
                    "display_label": "Classical RBF SVM",
                    **rbf_entry,
                }
            )

        # 2. Representative quantum circuits deduplicated by canonical signature
        for lam in (0.0, 1.0):
            lam_key = f"lambda_{lam:.1f}"
            noise_cfg = NoiseChannelConfig() if lam == 0.0 else make_combined_nisq_config(lam)
            for grp in dedup_selected:
                res_by_k = evaluate_circuit_under_noise_on_split(
                    grp["transpiled_circuit"],
                    X_tr_ref,
                    y_tr_ref,
                    X_test,
                    y_test,
                    train_noise=noise_cfg,
                    test_noise=noise_cfg,
                    encoder_name=encoder_name,
                    seed=ref_seed,
                    kernels=sorted(grp["kernels"]),
                    c_grid=c_grid,
                    pqk_gamma_grid=pqk_gamma_grid,
                    cv_folds=cv_folds,
                    dm_batch_size=dm_batch_size,
                    return_predictions=False,
                    return_ideal_artifacts=False,
                )
                for entry in grp["entries"]:
                    km = res_by_k.get(entry.kernel)
                    if km is None:
                        continue
                    timing_entry = {
                        "role": entry.role,
                        "kernel": entry.kernel,
                        "family": entry.family,
                        "seed": ref_seed,
                        "n_train": n_train,
                        "n_test": n_test,
                        "transpiled_depth": int(entry.structure["transpiled_depth"]),
                        "transpiled_n_cx": int(entry.structure["transpiled_n_cx"]),
                        "density_matrix_time_s": float(km["density_matrix_time_s"]),
                        "statevector_time_s": float(km["statevector_time_s"]),
                        "kernel_time_s": float(km["kernel_time_s"]),
                        "fit_time_s": float(km["fit_time_s"]),
                        "predict_time_s": float(km["predict_time_s"]),
                        "total_online_time_s": float(km["total_online_time_s"]),
                    }
                    benchmark_dict[lam_key][entry.model_id] = timing_entry
                    rows.append(
                        {
                            "lambda_intensity": float(lam),
                            "lambda_key": lam_key,
                            "model_id": entry.model_id,
                            "display_label": entry.display_label,
                            **timing_entry,
                        }
                    )

    wall_time_s = float(time.perf_counter() - t0_clean)
    return {
        "df": pd.DataFrame(rows),
        "benchmark": benchmark_dict,
        "wall_time_s": wall_time_s,
        "ref_seed": ref_seed,
    }


def _run_subgroup4_noise_aware_ga(
    X_pool_5k: np.ndarray,
    y_pool_5k: np.ndarray,
    splits_by_seed: dict[int, tuple[np.ndarray, np.ndarray]],
    X_test: np.ndarray,
    y_test: np.ndarray,
    table02_df: pd.DataFrame,
    *,
    encoder_name: str,
    na_seeds: Sequence[int],
    holdout_seeds: Sequence[int],
    na_pop_size: int,
    na_num_generations: int,
    init_depth: int,
    init_cnot: int,
    prob_mutate: float,
    n_ga_train: int,
    n_ga_val: int,
    combined_lambda_grid: Sequence[float],
    c_grid: Sequence[float],
    pqk_gamma_grid: Sequence[str | float],
    cv_folds: int,
    dm_batch_size: int,
    frozen_na_dir: Path,
    out_root: Path,
    n_jobs: int,
    exp04_offline_timings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Subgroup 4: Noise-Aware GA evolution under nominal NISQ (lambda=1.0) & cross-regime holdout eval."""
    nominal_noise = make_combined_nisq_config(1.0)
    exp04_timings = exp04_offline_timings or {
        "available": False,
        "source_relative": None,
        "population_size": None,
        "num_generations": None,
        "total_evals": None,
        "by_kernel_mode": {},
    }
    na_total_evals = int(na_pop_size * na_num_generations)
    exp04_total_evals = exp04_timings.get("total_evals")

    print(
        f"[{EXPERIMENT_NAME}] Running Subgroup 4: noise-aware-ga-ablation "
        f"(pop={na_pop_size}, gens={na_num_generations}, seeds={len(na_seeds)}, lambda=1.0) ..."
    )

    na_tasks: list[dict[str, Any]] = []
    for kernel in DEFAULT_KERNELS:
        for opt_mode in (0, 2):
            for s in na_seeds:
                na_tasks.append(
                    {
                        "X_pool": X_pool_5k,
                        "y_pool": y_pool_5k,
                        "kernel": kernel,
                        "opt_mode": int(opt_mode),
                        "seed": int(s),
                        "noise_config": nominal_noise,
                        "encoder_name": encoder_name,
                        "num_qubits": NUM_QUBITS,
                        "population_size": int(na_pop_size),
                        "num_generations": int(na_num_generations),
                        "init_depth": int(init_depth),
                        "init_cnot": int(init_cnot),
                        "prob_mutate": float(prob_mutate),
                        "n_ga_train": int(n_ga_train),
                        "n_ga_val": int(n_ga_val),
                        "pqk_gamma": 1.0,
                        "dm_batch_size": dm_batch_size,
                    }
                )
    t0_na_ga = time.perf_counter()
    na_results = _run_tasks(_noise_aware_ga_worker, na_tasks, n_jobs=n_jobs)
    noise_aware_ga_subgroup_wall_time_s = float(time.perf_counter() - t0_na_ga)
    total_offline_cpu_equiv_time_s = float(
        sum(float(r["evolution_time_s"]) for r in na_results)
    )
    wall_times_n_jobs_ceiling_s = float(noise_aware_ga_subgroup_wall_time_s * int(n_jobs))

    # Measure matched-budget ideal statevector GA timing (1 reference seed per kernel/mode) for local fallback ratio
    ideal_ref_tasks = [
        {
            **na_tasks[0],
            "kernel": kernel,
            "opt_mode": int(opt_mode),
            "seed": int(na_seeds[0]),
        }
        for kernel in DEFAULT_KERNELS
        for opt_mode in (0, 2)
    ]
    ideal_ref_times = _run_tasks(_ideal_ga_timing_worker, ideal_ref_tasks, n_jobs=n_jobs)
    ideal_time_by_key: dict[tuple[str, int], float] = {}
    for t_spec, dt in zip(ideal_ref_tasks, ideal_ref_times):
        ideal_time_by_key[(t_spec["kernel"], int(t_spec["opt_mode"]))] = max(1e-6, float(dt))

    na_history_df = pd.DataFrame(
        [row for r in na_results for row in r["history_rows"]]
    )

    # Raw per-run Noise-Aware GA summary rows (saved to noise_aware_ga_per_seed.csv)
    na_per_seed_rows: list[dict[str, Any]] = []
    for r in na_results:
        k = str(r["kernel"])
        e4_p3d = _extract_exp04_mode_timing(exp04_timings, k, "pareto_3d")
        e4_p2d = _extract_exp04_mode_timing(exp04_timings, k, "pareto_2d")
        e4_p3d_mean = float(e4_p3d["evolution_time_s_mean"]) if e4_p3d is not None else math.nan
        e4_p2d_mean = float(e4_p2d["evolution_time_s_mean"]) if e4_p2d is not None else math.nan
        evo_s = float(r["evolution_time_s"])
        if math.isfinite(e4_p3d_mean) and e4_p3d_mean > 0.0 and exp04_total_evals:
            ratio_run = float(evo_s / e4_p3d_mean)
            ratio_eval = float((evo_s / na_total_evals) / (e4_p3d_mean / float(exp04_total_evals)))
        else:
            ratio_run = math.nan
            ratio_eval = math.nan
        last_hist = r["history_rows"][-1] if r["history_rows"] else {}
        na_per_seed_rows.append(
            {
                "kernel": k,
                "opt_mode": int(r["opt_mode"]),
                "mode_name": str(r["mode_name"]),
                "seed": int(r["seed"]),
                "population_size": int(na_pop_size),
                "num_generations": int(na_num_generations),
                "total_evaluations": int(na_total_evals),
                "evolution_time_s": evo_s,
                "mean_generation_time_s": float(r["mean_generation_time_s"]),
                "n_unique_evaluated": int(r["n_unique_evaluated"]),
                "cache_hits": int(r["cache_hits"]),
                "cache_misses": int(r["cache_misses"]),
                "cache_hit_rate": float(r["cache_hit_rate"]),
                "best_noisy_val_roc_auc": float(last_hist.get("best_noisy_val_roc_auc", math.nan)),
                "archive_size": int(last_hist.get("archive_size", len(r["archive"]))),
                "exp04_ideal_pareto3d_evolution_time_s_mean": e4_p3d_mean,
                "exp04_ideal_pareto2d_evolution_time_s_mean": e4_p2d_mean,
                "compute_cost_ratio_per_run": ratio_run,
                "compute_cost_ratio_per_eval": ratio_eval,
            }
        )
    na_per_seed_df = pd.DataFrame(na_per_seed_rows)

    # Select representative frozen Noise-Aware circuits per (kernel, mode) and save .qpy + manifest
    frozen_na_dir.mkdir(parents=True, exist_ok=True)
    na_catalog: list[CatalogCircuitEntry] = []
    manifest_entries: dict[str, dict[str, Any]] = {}
    evo_stats_by_model: dict[str, dict[str, Any]] = {}
    offline_by_kernel_mode: dict[str, dict[str, dict[str, Any]]] = {}

    for kernel in DEFAULT_KERNELS:
        offline_by_kernel_mode[kernel] = {}
        e4_p3d = _extract_exp04_mode_timing(exp04_timings, kernel, "pareto_3d")
        e4_p2d = _extract_exp04_mode_timing(exp04_timings, kernel, "pareto_2d")
        e4_p3d_mean = float(e4_p3d["evolution_time_s_mean"]) if e4_p3d is not None else math.nan
        e4_p2d_mean = float(e4_p2d["evolution_time_s_mean"]) if e4_p2d is not None else math.nan

        for opt_mode, role_name in ((0, "noise_aware_single"), (2, "noise_aware_pareto3d")):
            matching = [
                r for r in na_results if r["kernel"] == kernel and int(r["opt_mode"]) == opt_mode
            ]
            evo_vals = np.asarray([float(r["evolution_time_s"]) for r in matching], dtype=np.float64)
            gen_vals = np.asarray(
                [float(r["mean_generation_time_s"]) for r in matching], dtype=np.float64
            )
            uniq_vals = np.asarray(
                [float(r["n_unique_evaluated"]) for r in matching], dtype=np.float64
            )
            hit_vals = np.asarray([float(r["cache_hit_rate"]) for r in matching], dtype=np.float64)

            evo_mean = float(np.mean(evo_vals))
            evo_std = float(np.std(evo_vals, ddof=1)) if evo_vals.size > 1 else 0.0
            gen_mean = float(np.mean(gen_vals))
            gen_std = float(np.std(gen_vals, ddof=1)) if gen_vals.size > 1 else 0.0
            uniq_mean = float(np.mean(uniq_vals))
            hit_mean = float(np.mean(hit_vals))

            ideal_wall_s = ideal_time_by_key[(kernel, opt_mode)]
            local_cost_ratio = float(evo_mean / max(1e-6, ideal_wall_s))
            if math.isfinite(e4_p3d_mean) and e4_p3d_mean > 0.0 and exp04_total_evals:
                ratio_per_run = float(evo_mean / e4_p3d_mean)
                ratio_per_eval = float(
                    (evo_mean / float(na_total_evals))
                    / (e4_p3d_mean / float(exp04_total_evals))
                )
            else:
                ratio_per_run = math.nan
                ratio_per_eval = math.nan

            offline_by_kernel_mode[kernel][role_name] = {
                "n_seeds": int(len(matching)),
                "evolution_time_s_mean": evo_mean,
                "evolution_time_s_std": evo_std,
                "mean_generation_time_s_mean": gen_mean,
                "mean_generation_time_s_std": gen_std,
                "n_unique_evaluated_mean": uniq_mean,
                "cache_hit_rate_mean": hit_mean,
                "exp04_ideal_pareto3d_evolution_time_s_mean": (
                    e4_p3d_mean if math.isfinite(e4_p3d_mean) else None
                ),
                "exp04_ideal_pareto2d_evolution_time_s_mean": (
                    e4_p2d_mean if math.isfinite(e4_p2d_mean) else None
                ),
                "compute_cost_ratio_per_run": (
                    ratio_per_run if math.isfinite(ratio_per_run) else None
                ),
                "compute_cost_ratio_per_eval": (
                    ratio_per_eval if math.isfinite(ratio_per_eval) else None
                ),
                "ideal_matched_wall_time_s": float(ideal_wall_s),
                "compute_cost_ratio_vs_ideal": local_cost_ratio,
            }

            pooled: list[ArchiveEntry] = []
            for r in matching:
                for item in r["archive"]:
                    qc = circuit_from_qpy_bytes(item["qpy_bytes"])
                    rec = CircuitEvalRecord(
                        val_roc_auc=float(item["val_roc_auc"]),
                        val_accuracy=float(item["val_accuracy"]),
                        transpiled_depth=int(item["transpiled_depth"]),
                        transpiled_n_cx=int(item["transpiled_n_cx"]),
                        raw_depth=int(item["raw_depth"]),
                        n_gates=int(item["n_gates"]),
                        native_1q_gates=int(item["native_1q_gates"]),
                        signature=circuit_canonical_signature(qc),
                    )
                    pooled.append(
                        ArchiveEntry(
                            circuit=qc,
                            record=rec,
                            discovered_gen=int(item["discovered_gen"]),
                            source_seed=int(item["source_seed"]),
                        )
                    )

            if opt_mode == 0:
                chosen = max(
                    pooled,
                    key=lambda e: (
                        e.record.val_roc_auc,
                        e.record.val_accuracy,
                        -e.record.transpiled_depth,
                        -e.record.transpiled_n_cx,
                    ),
                )
            else:
                nd_front = filter_non_dominated_entries(pooled, dim=3)
                chosen = select_pareto_knee(nd_front, dim=3)

            model_id = f"na_{kernel}_{role_name}"
            qpy_file = frozen_na_dir / f"{model_id}.qpy"
            save_circuit_qpy(chosen.circuit, qpy_file)
            rel_qpy = to_repo_relative_path(qpy_file, fallback_base=out_root)
            tqc = transpile_for_nisq(chosen.circuit)
            stats = measure_circuit_structure(chosen.circuit)
            k_tag = kernel.upper()
            label = f"NA-{k_tag} {ROLE_SHORT_LABELS.get(role_name, role_name)}"

            na_catalog.append(
                CatalogCircuitEntry(
                    model_id=model_id,
                    family=role_name,
                    role=role_name,
                    kernel=kernel,
                    display_label=label,
                    circuit=chosen.circuit,
                    transpiled_circuit=tqc,
                    signature=circuit_canonical_signature(tqc),
                    structure=stats,
                    qpy_path_relative=rel_qpy,
                )
            )
            evo_stats_by_model[model_id] = {
                "evolution_time_s_mean": evo_mean,
                "evolution_time_s_std": evo_std,
                "mean_generation_time_s_mean": gen_mean,
                "n_unique_evaluated_mean": uniq_mean,
                "cache_hit_rate_mean": hit_mean,
                "exp04_ideal_pareto3d_evolution_time_s_mean": e4_p3d_mean,
                "exp04_ideal_pareto2d_evolution_time_s_mean": e4_p2d_mean,
                "compute_cost_ratio_per_run": ratio_per_run,
                "compute_cost_ratio_per_eval": ratio_per_eval,
                "compute_cost_ratio_vs_ideal": local_cost_ratio,
            }
            manifest_entries[model_id] = {
                "model_id": model_id,
                "kernel": kernel,
                "role": role_name,
                "opt_mode": int(opt_mode),
                "source_seed": int(chosen.source_seed),
                "discovered_gen": int(chosen.discovered_gen),
                "noisy_val_roc_auc": float(chosen.record.val_roc_auc),
                "noisy_val_accuracy": float(chosen.record.val_accuracy),
                "mean_evolution_wall_time_s": evo_mean,
                "evolution_time_s_mean": evo_mean,
                "evolution_time_s_std": evo_std,
                "mean_generation_time_s_mean": gen_mean,
                "n_unique_evaluated_mean": uniq_mean,
                "cache_hit_rate_mean": hit_mean,
                "ideal_matched_wall_time_s": ideal_wall_s,
                "compute_cost_ratio_vs_ideal": local_cost_ratio,
                "compute_cost_ratio_per_run": (
                    ratio_per_run if math.isfinite(ratio_per_run) else None
                ),
                "compute_cost_ratio_per_eval": (
                    ratio_per_eval if math.isfinite(ratio_per_eval) else None
                ),
                "qpy_path": rel_qpy,
                **stats,
            }

    manifest_obj = {
        "experiment": EXPERIMENT_NAME,
        "subgroup": "noise-aware-ga-ablation",
        "training_noise_lambda": 1.0,
        "training_noise_config": nominal_noise.to_dict(),
        "ga_budget": {
            "population_size": int(na_pop_size),
            "num_generations": int(na_num_generations),
            "early_stopping_enabled": False,
            "seeds": [int(s) for s in na_seeds],
            "n_ga_train": int(n_ga_train),
            "n_ga_val": int(n_ga_val),
        },
        "circuits": manifest_entries,
    }
    manifest_path = frozen_na_dir / "noise_aware_manifest.json"
    manifest_path.write_text(json.dumps(_json_safe(manifest_obj), indent=2) + "\n", encoding="utf-8")

    # Fair cross-regime holdout evaluation of frozen Noise-Aware circuits across full combined lambda sweep
    t0_na_holdout = time.perf_counter()
    na_dedup = deduplicate_catalog_by_signature(na_catalog)
    na_eval_tasks: list[dict[str, Any]] = []
    for g_idx, grp in enumerate(na_dedup):
        for lam in combined_lambda_grid:
            cfg = make_combined_nisq_config(float(lam))
            for s in holdout_seeds:
                na_eval_tasks.append(
                    {
                        "group_idx": g_idx,
                        "circuit_bytes": grp["circuit_bytes"],
                        "X_train": splits_by_seed[int(s)][0],
                        "y_train": splits_by_seed[int(s)][1],
                        "X_test": X_test,
                        "y_test": y_test,
                        "train_noise": cfg,
                        "test_noise": cfg,
                        "encoder_name": encoder_name,
                        "seed": int(s),
                        "kernels": sorted(grp["kernels"]),
                        "c_grid": c_grid,
                        "pqk_gamma_grid": pqk_gamma_grid,
                        "cv_folds": cv_folds,
                        "dm_batch_size": dm_batch_size,
                        "return_predictions": False,
                        "return_ideal_artifacts": False,
                        "tag": ("na_holdout", float(lam)),
                    }
                )
    na_eval_raw = _run_tasks(_circuit_noise_eval_worker, na_eval_tasks, n_jobs=n_jobs)
    na_holdout_rows: list[dict[str, Any]] = []
    for item in na_eval_raw:
        grp = na_dedup[item["group_idx"]]
        s = int(item["seed"])
        _, lam = item["tag"]
        lam_f = float(lam)
        cfg = make_combined_nisq_config(lam_f)
        na_holdout_rows.extend(
            _fanout_group_metrics(
                grp,
                item["result"],
                seed=s,
                extra_fields={
                    "lambda_intensity": lam_f,
                    "p_2q": cfg.p_2q,
                    "p_1q": cfg.p_1q,
                    "t1_us": cfg.t1_us if cfg.t1_us is not None else math.inf,
                    "t2_us": cfg.t2_us if cfg.t2_us is not None else math.inf,
                    "delta_rel": cfg.delta_rel,
                    "delta_add": cfg.delta_add,
                },
            )
        )
    na_holdout_per_seed_df = pd.DataFrame(na_holdout_rows)
    na_holdout_curve_df = _aggregate_sweep_df(
        na_holdout_per_seed_df, ["lambda_intensity", "model_id"]
    )
    subgroup4_holdout_wall_time_s = float(time.perf_counter() - t0_na_holdout)

    # Build Table 5: Direct cross-regime comparison (Noise-Aware vs Ideal Exp 4 vs Fixed vs Classical RBF)
    compare_roles = {
        "noise_aware_single",
        "noise_aware_pareto3d",
        "single_obj_best",
        "pareto2d_knee",
        "pareto3d_knee",
        "pareto3d_shallow",
        "z_feature_map_r1",
        "zz_linear_r1",
        "zz_linear_r3",
        "efficient_su2_linear_r2",
        "classical_rbf",
    }
    combined_all_curves = pd.concat(
        [
            na_holdout_curve_df,
            table02_df[table02_df["role"].isin(compare_roles)],
        ],
        ignore_index=True,
    )

    exp04_role_to_mode = {
        "single_obj_best": "single_obj",
        "pareto2d_knee": "pareto_2d",
        "pareto3d_knee": "pareto_3d",
        "pareto3d_shallow": "pareto_3d",
    }

    t5_rows: list[dict[str, Any]] = []
    max_lam = float(max(combined_lambda_grid))
    for mid, grp in combined_all_curves.groupby("model_id", sort=False):
        g = grp.sort_values("lambda_intensity")
        first = g.iloc[0]
        xs = g["lambda_intensity"].to_numpy(dtype=np.float64)
        aucs = g["roc_auc_mean"].to_numpy(dtype=np.float64)
        accs = g["accuracy_mean"].to_numpy(dtype=np.float64)
        nom_idx = int(np.argmin(np.abs(xs - 1.0)))
        res = compute_resilience_metrics(xs, aucs, accs, nominal_idx=nom_idx)

        def _val_at(target_lam: float, col: str) -> float:
            idx_m = int(np.argmin(np.abs(xs - target_lam)))
            if abs(xs[idx_m] - target_lam) < 1e-6:
                return float(g[col].iloc[idx_m])
            return math.nan

        role = str(first["role"])
        kernel = str(first["kernel"])
        if str(mid) in evo_stats_by_model:
            st = evo_stats_by_model[str(mid)]
            evo_mean_val = float(st["evolution_time_s_mean"])
            evo_std_val = float(st["evolution_time_s_std"])
            gen_mean_val = float(st["mean_generation_time_s_mean"])
            uniq_mean_val = float(st["n_unique_evaluated_mean"])
            hit_mean_val = float(st["cache_hit_rate_mean"])
            e4_p3d_val = float(st["exp04_ideal_pareto3d_evolution_time_s_mean"])
            e4_p2d_val = float(st["exp04_ideal_pareto2d_evolution_time_s_mean"])
            ratio_run_val = float(st["compute_cost_ratio_per_run"])
            ratio_eval_val = float(st["compute_cost_ratio_per_eval"])
            cost_r_local = float(st["compute_cost_ratio_vs_ideal"])
        elif role in exp04_role_to_mode:
            e4_mode = exp04_role_to_mode[role]
            e4_m = _extract_exp04_mode_timing(exp04_timings, kernel, e4_mode)
            e4_p3d = _extract_exp04_mode_timing(exp04_timings, kernel, "pareto_3d")
            e4_p2d = _extract_exp04_mode_timing(exp04_timings, kernel, "pareto_2d")
            e4_p3d_val = float(e4_p3d["evolution_time_s_mean"]) if e4_p3d is not None else math.nan
            e4_p2d_val = float(e4_p2d["evolution_time_s_mean"]) if e4_p2d is not None else math.nan
            if e4_m is not None:
                evo_mean_val = float(e4_m["evolution_time_s_mean"])
                evo_std_val = float(e4_m.get("evolution_time_s_std", 0.0))
                gen_mean_val = float(
                    e4_m.get(
                        "mean_generation_time_s_mean",
                        evo_mean_val / float(exp04_timings.get("num_generations") or 200),
                    )
                )
                uniq_mean_val = float(e4_m.get("n_unique_evaluated_mean", math.nan))
                hit_mean_val = float(e4_m.get("cache_hit_rate_mean", math.nan))
                if math.isfinite(e4_p3d_val) and e4_p3d_val > 0.0:
                    ratio_run_val = float(evo_mean_val / e4_p3d_val)
                    ratio_eval_val = float(evo_mean_val / e4_p3d_val)
                else:
                    ratio_run_val = math.nan
                    ratio_eval_val = math.nan
            else:
                ref_mode = 0 if role == "single_obj_best" else 2
                evo_mean_val = float(ideal_time_by_key.get((kernel, ref_mode), 0.0))
                evo_std_val = 0.0
                gen_mean_val = float(evo_mean_val / max(1, int(na_num_generations)))
                uniq_mean_val = math.nan
                hit_mean_val = math.nan
                ratio_run_val = math.nan
                ratio_eval_val = math.nan
            cost_r_local = 1.0
        else:
            evo_mean_val = 0.0
            evo_std_val = 0.0
            gen_mean_val = 0.0
            uniq_mean_val = 0.0
            hit_mean_val = 0.0
            e4_p3d_val = math.nan
            e4_p2d_val = math.nan
            ratio_run_val = 0.0
            ratio_eval_val = 0.0
            cost_r_local = 0.0

        t5_rows.append(
            {
                "model_id": str(mid),
                "family": str(first["family"]),
                "role": role,
                "kernel": kernel,
                "display_label": str(first["display_label"]),
                "transpiled_depth": int(first["transpiled_depth"]),
                "transpiled_n_cx": int(first["transpiled_n_cx"]),
                "n_rotations": int(first["n_rotations"]),
                "roc_auc_lam0": _val_at(0.0, "roc_auc_mean"),
                "roc_auc_lam1": _val_at(1.0, "roc_auc_mean"),
                "roc_auc_lam_max": _val_at(max_lam, "roc_auc_mean"),
                "accuracy_lam0": _val_at(0.0, "accuracy_mean"),
                "accuracy_lam1": _val_at(1.0, "accuracy_mean"),
                "accuracy_lam_max": _val_at(max_lam, "accuracy_mean"),
                "R_auc_lam1": float(res["R_auc_nominal"]),
                "AURC_auc": float(res["AURC_auc"]),
                "AURC_acc": float(res["AURC_acc"]),
                "evolution_time_s_mean": evo_mean_val,
                "evolution_time_s_std": evo_std_val,
                "mean_generation_time_s_mean": gen_mean_val,
                "n_unique_evaluated_mean": uniq_mean_val,
                "cache_hit_rate_mean": hit_mean_val,
                "exp04_ideal_pareto3d_evolution_time_s_mean": e4_p3d_val,
                "exp04_ideal_pareto2d_evolution_time_s_mean": e4_p2d_val,
                "compute_cost_ratio_per_run": ratio_run_val,
                "compute_cost_ratio_per_eval": ratio_eval_val,
                "evolution_wall_time_s": evo_mean_val,
                "compute_cost_ratio_vs_ideal": cost_r_local,
            }
        )
    table05_df = pd.DataFrame(t5_rows)

    return {
        "na_catalog": na_catalog,
        "na_history_df": na_history_df,
        "na_per_seed_df": na_per_seed_df,
        "na_holdout_per_seed_df": na_holdout_per_seed_df,
        "na_holdout_curve_df": na_holdout_curve_df,
        "combined_compare_curves_df": combined_all_curves,
        "table05_df": table05_df,
        "manifest_path_relative": to_repo_relative_path(manifest_path, fallback_base=out_root),
        "manifest": manifest_obj,
        "offline_timings": {
            "noise_aware_ga_subgroup_wall_time_s": noise_aware_ga_subgroup_wall_time_s,
            "total_offline_cpu_equiv_time_s": total_offline_cpu_equiv_time_s,
            "wall_times_n_jobs_ceiling_s": wall_times_n_jobs_ceiling_s,
            "exp04_timings_source": exp04_timings.get("source_relative"),
            "exp04_ga_budget_evals": exp04_total_evals,
            "exp05_na_ga_budget_evals": na_total_evals,
            "by_kernel_mode": offline_by_kernel_mode,
        },
        "subgroup4_holdout_wall_time_s": subgroup4_holdout_wall_time_s,
    }


# ---------------------------------------------------------------------------
# Publication-Quality Figures (docs/PLOTTING_STYLE.md + Okabe-Ito)
# ---------------------------------------------------------------------------


def _save_figure_pdf_and_png(
    fig: plt.Figure,
    figures_dir: Path,
    stem: str,
) -> dict[str, str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / f"{stem}.pdf"
    png_path = figures_dir / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight")
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {
        "pdf": f"figures/{stem}.pdf",
        "png": f"figures/{stem}.png",
    }


def _style_axis_paper(ax: plt.Axes, *, fontsize: int = 14) -> None:
    ax.grid(axis="both", linestyle="--", alpha=0.7)
    ax.tick_params(axis="both", labelsize=max(10, fontsize - 2))


def _style_boxed_legend(ax: plt.Axes, *, loc: str = "best", fontsize: int = 10, ncol: int = 1) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    leg = ax.legend(
        loc=loc,
        fontsize=fontsize,
        ncol=ncol,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="#CCCCCC",
        framealpha=0.95,
    )
    leg.get_frame().set_linewidth(0.8)


def _select_plot_models(df: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    """Return (model_id, label, color, marker) for representative curves in Figs 1-4."""
    specs = [
        ("ga_pqk_pareto3d_knee", "GA-PQK Pareto-3D Knee", OKABE_ITO["bluish_green"], "D"),
        ("ga_pqk_single_obj_best", "GA-PQK Single-Obj Best", OKABE_ITO["vermilion"], "s"),
        ("ga_fqk_pareto3d_knee", "GA-FQK Pareto-3D Knee", OKABE_ITO["blue"], "o"),
        ("ga_fqk_single_obj_best", "GA-FQK Single-Obj Best", OKABE_ITO["reddish_purple"], "^"),
        ("fixed_pqk_zz_linear_r3", "Fixed-PQK ZZ-Lin (r=3)", OKABE_ITO["orange"], "v"),
        ("fixed_fqk_z_feature_map_r1", "Fixed-FQK Z-Map (r=1)", OKABE_ITO["sky_blue"], "P"),
    ]
    present = set(df["model_id"].unique()) if not df.empty else set()
    return [sp_item for sp_item in specs if sp_item[0] in present]


def _plot_fig01_mechanistic_noise_curves(
    table01_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, str]:
    """Fig 01: Multi-panel mechanistic noise curves (Depol, Thermal T1/T2, Coherent Rel & Add)."""
    sns.set_theme(style="white")
    fig, axes = plt.subplots(2, 4, figsize=(23, 10), sharey="row")
    models = _select_plot_models(table01_df)

    rbf_sub = table01_df[table01_df["model_id"] == "classical_rbf"]
    rbf_auc = float(rbf_sub["roc_auc_mean"].iloc[0]) if not rbf_sub.empty else math.nan
    rbf_acc = float(rbf_sub["accuracy_mean"].iloc[0]) if not rbf_sub.empty else math.nan

    channel_panels = [
        ("depolarizing", "Depolarizing Gate Noise", "2-Qubit Depolarizing Rate $p_{2q}$", False),
        ("thermal_relaxation", "Thermal Relaxation ($T_1/T_2$)", "Normalized Thermal Rate $100\\,\\mu\\mathrm{s}/T_1$", False),
        ("coherent_multiplicative", "Coherent Pulse Gain Error", "Relative Rotation Error $\\delta_{\\mathrm{rel}}$", True),
        ("coherent_additive", "Coherent Rotation Bias", "Additive Bias $\\delta_{\\mathrm{add}}$ (rad)", True),
    ]

    for row_idx, (metric_prefix, y_label) in enumerate(
        [("roc_auc", "Holdout ROC-AUC"), ("accuracy", "Holdout Accuracy")]
    ):
        mean_col = f"{metric_prefix}_mean"
        std_col = f"{metric_prefix}_std"
        rbf_ref = rbf_auc if metric_prefix == "roc_auc" else rbf_acc

        for col_idx, (ch_key, title, x_label, show_drift) in enumerate(channel_panels):
            ax = axes[row_idx, col_idx]
            ch_df = table01_df[table01_df["channel"] == ch_key]

            for mid, label, color, marker in models:
                sub_noisy = ch_df[
                    (ch_df["model_id"] == mid) & (ch_df["regime"] == "noisy_train_noisy_test")
                ].sort_values("noise_intensity")
                if not sub_noisy.empty:
                    xs = sub_noisy["noise_intensity"].to_numpy(dtype=np.float64)
                    ys = sub_noisy[mean_col].to_numpy(dtype=np.float64)
                    stds = sub_noisy[std_col].to_numpy(dtype=np.float64)
                    ax.plot(
                        xs,
                        ys,
                        linestyle="-",
                        linewidth=2.3,
                        marker=marker,
                        markersize=7.5,
                        color=color,
                        label=label if (row_idx == 0 and col_idx == 0) else None,
                    )
                    if int(sub_noisy["n_seeds"].max()) > 1:
                        ax.fill_between(xs, ys - stds, ys + stds, color=color, alpha=0.14)

                if show_drift:
                    sub_drift = ch_df[
                        (ch_df["model_id"] == mid) & (ch_df["regime"] == "ideal_train_noisy_test")
                    ].sort_values("noise_intensity")
                    if not sub_drift.empty:
                        xs_d = sub_drift["noise_intensity"].to_numpy(dtype=np.float64)
                        ys_d = sub_drift[mean_col].to_numpy(dtype=np.float64)
                        ax.plot(
                            xs_d,
                            ys_d,
                            linestyle="--",
                            linewidth=1.7,
                            marker=marker,
                            markersize=5.5,
                            alpha=0.8,
                            color=color,
                        )

            if math.isfinite(rbf_ref):
                ax.axhline(
                    rbf_ref,
                    color=OKABE_ITO["black"],
                    linestyle=":",
                    linewidth=2.0,
                    label="Classical RBF SVM (Noise-Free)" if (row_idx == 0 and col_idx == 0) else None,
                )

            if row_idx == 0:
                ax.set_title(title, fontsize=15, fontweight="bold", pad=10)
            if row_idx == 1:
                ax.set_xlabel(x_label, fontsize=13)
            if col_idx == 0:
                ax.set_ylabel(y_label, fontsize=14, fontweight="bold")
            if show_drift and row_idx == 0:
                ax.text(
                    0.03,
                    0.05,
                    "Solid: Noisy-Train\nDashed: Ideal-Train -> Drift",
                    transform=ax.transAxes,
                    fontsize=9.5,
                    bbox=dict(facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
                )
            _style_axis_paper(ax, fontsize=13)
            ax.set_ylim(0.45, 1.0)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=min(4, len(handles)),
            fontsize=11.5,
            frameon=True,
            fancybox=False,
            facecolor="white",
            edgecolor="#CCCCCC",
        )
    fig.suptitle(
        "Experiment 5: Mechanistic Physical NISQ Noise Stress Sweeps on 8-Qubit SUSY",
        fontsize=17,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.05, 1.0, 0.96])
    return _save_figure_pdf_and_png(fig, figures_dir, "fig01_mechanistic_noise_curves")


def _plot_fig02_combined_nisq_crossover(
    table02_df: pd.DataFrame,
    readout_summary_df: pd.DataFrame,
    crossover_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, str]:
    """Fig 02: Combined NISQ stress (lambda) with crossover annotation + Readout-Noise bridge (epsilon)."""
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.5), sharey=True)

    rbf_sub = table02_df[table02_df["model_id"] == "classical_rbf"]
    rbf_auc = float(rbf_sub["roc_auc_mean"].iloc[0]) if not rbf_sub.empty else math.nan

    role_palette = [
        ("pareto3d_knee", "Pareto-3D Knee", OKABE_ITO["bluish_green"], "D", "-"),
        ("pareto3d_shallow", "Pareto-3D Shallow", OKABE_ITO["sky_blue"], "o", "-"),
        ("pareto2d_knee", "Pareto-2D Knee", OKABE_ITO["blue"], "P", "-."),
        ("single_obj_best", "Single-Obj Best", OKABE_ITO["vermilion"], "s", "-"),
        ("zz_linear_r3", "Fixed ZZ-Lin (r=3)", OKABE_ITO["orange"], "^", "--"),
        ("efficient_su2_linear_r2", "Fixed EffSU2 (r=2)", OKABE_ITO["reddish_purple"], "v", "--"),
    ]

    for p_idx, (kernel, panel_title) in enumerate(
        [("pqk", "Combined NISQ Stress: PQK"), ("fqk", "Combined NISQ Stress: FQK")]
    ):
        ax = axes[p_idx]
        k_df = table02_df[table02_df["kernel"] == kernel]
        for role, label, color, marker, ls in role_palette:
            sub = k_df[k_df["role"] == role].sort_values("lambda_intensity")
            if sub.empty:
                continue
            xs = sub["lambda_intensity"].to_numpy(dtype=np.float64)
            ys = sub["roc_auc_mean"].to_numpy(dtype=np.float64)
            stds = sub["roc_auc_std"].to_numpy(dtype=np.float64)
            depth_val = int(sub["transpiled_depth"].iloc[0])
            cx_val = int(sub["transpiled_n_cx"].iloc[0])
            ax.plot(
                xs,
                ys,
                linestyle=ls,
                linewidth=2.4,
                marker=marker,
                markersize=8,
                color=color,
                label=f"{label} (d={depth_val}, cx={cx_val})",
            )
            if int(sub["n_seeds"].max()) > 1:
                ax.fill_between(xs, ys - stds, ys + stds, color=color, alpha=0.14)

        if math.isfinite(rbf_auc):
            ax.axhline(
                rbf_auc,
                color=OKABE_ITO["black"],
                linestyle=":",
                linewidth=2.0,
                label="Classical RBF SVM (Noise-Free)",
            )

        # Annotate first detected Pareto vs Single-Obj/Fixed crossover intensity
        if not crossover_df.empty:
            c_hits = crossover_df[
                (crossover_df["kernel"] == kernel)
                & (crossover_df["roc_auc_crossover_detected"] == True)  # noqa: E712
                & (crossover_df["roc_auc_crossover_type"] == "overtake")
            ].dropna(subset=["roc_auc_lambda_crossover"])
            if not c_hits.empty:
                lam_c = float(c_hits["roc_auc_lambda_crossover"].min())
                max_x = float(k_df["lambda_intensity"].max()) if not k_df.empty else 3.0
                ax.axvline(lam_c, color=OKABE_ITO["gray"], linestyle="-.", linewidth=1.6)
                ax.axvspan(lam_c, max_x, color=OKABE_ITO["bluish_green"], alpha=0.07)
                ax.text(
                    lam_c + 0.04 * max(1.0, max_x),
                    0.50,
                    f"Crossover\n$\\lambda^* \\approx {lam_c:.2f}$",
                    fontsize=10.5,
                    fontweight="bold",
                    color=OKABE_ITO["black"],
                    bbox=dict(facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
                )

        ax.set_title(panel_title, fontsize=15, fontweight="bold", pad=10)
        ax.set_xlabel("Combined NISQ Noise Intensity $\\lambda$", fontsize=13.5)
        if p_idx == 0:
            ax.set_ylabel("Holdout ROC-AUC", fontsize=14, fontweight="bold")
        ax.set_ylim(0.45, 1.0)
        _style_axis_paper(ax, fontsize=13)
        _style_boxed_legend(ax, loc="lower left", fontsize=9.2)

    # Panel C: Readout-Noise Bridge (Nguyen et al., 2026 comparison)
    ax_ro = axes[2]
    ro_models = _select_plot_models(readout_summary_df)
    for mid, label, color, marker in ro_models:
        sub = readout_summary_df[readout_summary_df["model_id"] == mid].sort_values("epsilon")
        if sub.empty:
            continue
        xs = sub["epsilon"].to_numpy(dtype=np.float64)
        ys = sub["roc_auc_mean"].to_numpy(dtype=np.float64)
        stds = sub["roc_auc_std"].to_numpy(dtype=np.float64)
        ax_ro.plot(
            xs,
            ys,
            linestyle="-",
            linewidth=2.4,
            marker=marker,
            markersize=8,
            color=color,
            label=label,
        )
        if int(sub["n_seeds"].max()) > 1:
            ax_ro.fill_between(xs, ys - stds, ys + stds, color=color, alpha=0.14)
    if math.isfinite(rbf_auc):
        ax_ro.axhline(
            rbf_auc,
            color=OKABE_ITO["black"],
            linestyle=":",
            linewidth=2.0,
            label="Classical RBF SVM",
        )
    ax_ro.set_title("Readout-Noise Bridge (Fixed Ideal $C^*, \\gamma^*$)", fontsize=15, fontweight="bold", pad=10)
    ax_ro.set_xlabel("Symmetric Readout Error $\\epsilon$", fontsize=13.5)
    _style_axis_paper(ax_ro, fontsize=13)
    _style_boxed_legend(ax_ro, loc="lower left", fontsize=9.2)

    fig.suptitle(
        "Experiment 5: Combined NISQ Hardware Resilience, Crossover Regime & Readout Bridge",
        fontsize=17,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_figure_pdf_and_png(fig, figures_dir, "fig02_combined_nisq_crossover")


def _plot_fig03_retention_and_structural_correlation(
    table03_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, str]:
    """Fig 03: AURC / R_auc comparison + degradation vs transpiled depth and CNOT count."""
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 3, figsize=(21, 6.8))

    comb = table03_df[table03_df["channel"] == "combined_nisq"].copy()
    comb = comb.sort_values("AURC_auc", ascending=True)

    # Panel A: Lollipop / dot comparison of AURC (and R_auc at nominal lambda=1)
    ax0 = axes[0]
    y_pos = np.arange(len(comb))
    colors = [
        OKABE_ITO["bluish_green"] if k == "pqk" else OKABE_ITO["blue"]
        for k in comb["kernel"]
    ]
    ax0.hlines(y=y_pos, xmin=0.0, xmax=comb["AURC_auc"].to_numpy(), color=colors, linewidth=2.2, alpha=0.75)
    ax0.scatter(
        comb["AURC_auc"].to_numpy(),
        y_pos,
        c=colors,
        s=75,
        zorder=4,
        label="AURC (ROC-AUC Retention)",
    )
    ax0.scatter(
        comb["R_auc_nominal"].to_numpy(),
        y_pos,
        facecolors="white",
        edgecolors=OKABE_ITO["vermilion"],
        linewidths=1.8,
        marker="D",
        s=55,
        zorder=5,
        label="$R_{\\mathrm{AUC}}(\\lambda=1.0)$",
    )
    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(comb["display_label"].tolist(), fontsize=9.0)
    ax0.set_xlabel("Resilience Score (Higher is Better)", fontsize=13)
    ax0.set_title("Combined NISQ Resilience (AURC & $R_{\\mathrm{AUC}}$)", fontsize=14, fontweight="bold")
    _style_axis_paper(ax0, fontsize=12)
    _style_boxed_legend(ax0, loc="lower right", fontsize=9.5)

    # Panels B & C: Degradation rate vs transpiled_depth and transpiled_n_cx
    for p_idx, (struct_col, x_label, title) in enumerate(
        [
            ("transpiled_depth", "Transpiled Circuit Depth", "Degradation vs. Transpiled Depth"),
            ("transpiled_n_cx", "Transpiled CNOT Count ($N_{\\mathrm{CX}}$)", "Degradation vs. CNOT Count"),
        ],
        start=1,
    ):
        ax = axes[p_idx]
        for kernel, color, marker, k_label in (
            ("pqk", OKABE_ITO["bluish_green"], "D", "PQK Circuits"),
            ("fqk", OKABE_ITO["blue"], "o", "FQK Circuits"),
        ):
            sub = comb[comb["kernel"] == kernel]
            if sub.empty:
                continue
            ax.scatter(
                sub[struct_col].to_numpy(dtype=np.float64),
                sub["degradation_rate_auc"].to_numpy(dtype=np.float64),
                color=color,
                marker=marker,
                s=95,
                alpha=0.9,
                edgecolors="white",
                linewidths=0.8,
                label=k_label,
                zorder=4,
            )

        xs_all = comb[struct_col].to_numpy(dtype=np.float64)
        ys_all = comb["degradation_rate_auc"].to_numpy(dtype=np.float64)
        if xs_all.size >= 2 and float(np.std(xs_all)) > 1e-12:
            slope, intercept = np.polyfit(xs_all, ys_all, 1)
            x_line = np.linspace(float(np.min(xs_all)), float(np.max(xs_all)), 50)
            ax.plot(
                x_line,
                slope * x_line + intercept,
                color=OKABE_ITO["black"],
                linestyle="--",
                linewidth=1.8,
                label="Linear Trend (All)",
            )

        # Annotate Spearman rho and p-value
        c_row = corr_df[
            (corr_df["channel"] == "combined_nisq")
            & (corr_df["scope"] == "all_quantum")
            & (corr_df["resilience_metric"] == "degradation_rate_auc")
            & (corr_df["structural_metric"] == struct_col)
        ]
        if not c_row.empty and math.isfinite(float(c_row["spearman_rho"].iloc[0])):
            rho_v = float(c_row["spearman_rho"].iloc[0])
            p_v = float(c_row["spearman_p"].iloc[0])
            ax.text(
                0.04,
                0.86,
                f"Spearman $\\rho = {rho_v:+.3f}$\n$p = {p_v:.3g}$",
                transform=ax.transAxes,
                fontsize=11,
                bbox=dict(facecolor="white", edgecolor="#CCCCCC", alpha=0.95),
            )

        ax.set_xlabel(x_label, fontsize=13)
        ax.set_ylabel("AUC Degradation Rate ($1 - \\mathrm{AURC}$)", fontsize=13)
        ax.set_title(title, fontsize=14, fontweight="bold")
        _style_axis_paper(ax, fontsize=12)
        _style_boxed_legend(ax, loc="lower right", fontsize=10)

    fig.suptitle(
        "Experiment 5: Quantitative Retention Indices and Structural Complexity Correlations",
        fontsize=17,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return _save_figure_pdf_and_png(fig, figures_dir, "fig03_retention_and_structural_correlation")


def _plot_fig04_noise_induced_kernel_collapse(
    table04_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, str]:
    """Fig 04: Purity, off-diagonal Var(K) (log), effective rank, and cKTA vs combined NISQ lambda."""
    sns.set_theme(style="white")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0), sharex=True)
    models = _select_plot_models(table04_df)

    panels = [
        (axes[0, 0], "mean_purity", "Mean State Purity $\\overline{\\mathrm{Tr}(\\rho^2)}$", "State Purity Decay Under NISQ Noise", False),
        (axes[0, 1], "off_diag_var", "Off-Diagonal Kernel Variance $\\mathrm{Var}(K)$", "Noise-Induced Kernel Concentration (Log Scale)", True),
        (axes[1, 0], "effective_rank", "Effective Spectral Rank", "Kernel Spectral Rank Collapse", False),
        (axes[1, 1], "centered_kta", "Centered Kernel-Target Alignment (cKTA)", "Class-Alignment Degradation Under Noise", False),
    ]

    for p_idx, (ax, col, y_label, title, log_y) in enumerate(panels):
        for mid, label, color, marker in models:
            sub = table04_df[table04_df["model_id"] == mid].sort_values("lambda_intensity")
            if sub.empty:
                continue
            xs = sub["lambda_intensity"].to_numpy(dtype=np.float64)
            ys = sub[col].to_numpy(dtype=np.float64)
            if log_y:
                ys = np.maximum(ys, 1e-12)
            ax.plot(
                xs,
                ys,
                linestyle="-",
                linewidth=2.4,
                marker=marker,
                markersize=8,
                color=color,
                label=label if p_idx == 0 else None,
            )
        if log_y:
            ax.set_yscale("log")
        ax.set_title(title, fontsize=14.5, fontweight="bold", pad=8)
        ax.set_ylabel(y_label, fontsize=13)
        if p_idx >= 2:
            ax.set_xlabel("Combined NISQ Noise Intensity $\\lambda$", fontsize=13)
        _style_axis_paper(ax, fontsize=12)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=3,
            fontsize=11,
            frameon=True,
            fancybox=False,
            facecolor="white",
            edgecolor="#CCCCCC",
        )
    fig.suptitle(
        "Experiment 5: Noise-Induced Quantum State Purity Loss & Kernel Geometry Collapse",
        fontsize=17,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.06, 1.0, 0.96])
    return _save_figure_pdf_and_png(fig, figures_dir, "fig04_noise_induced_kernel_collapse")


def _plot_fig05_noise_aware_ga_vs_pareto(
    na_history_df: pd.DataFrame,
    combined_compare_curves_df: pd.DataFrame,
    table05_df: pd.DataFrame,
    figures_dir: Path,
) -> dict[str, str]:
    """Fig 05: Noise-aware GA depth/CNOT self-regularization, holdout resilience, and compute cost."""
    sns.set_theme(style="white")
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 11.5))

    na_styles = [
        ("pqk", "noise_aware_single", "NA-PQK Single-Obj", OKABE_ITO["vermilion"], "s"),
        ("pqk", "noise_aware_pareto3d", "NA-PQK Pareto-3D", OKABE_ITO["bluish_green"], "D"),
        ("fqk", "noise_aware_single", "NA-FQK Single-Obj", OKABE_ITO["reddish_purple"], "^"),
        ("fqk", "noise_aware_pareto3d", "NA-FQK Pareto-3D", OKABE_ITO["blue"], "o"),
    ]

    # Panels A & B: Mean & elite transpiled depth and CNOT trajectories across generations
    for ax, mean_col, elite_col, y_label, title in (
        (
            axes[0, 0],
            "mean_transpiled_depth",
            "elite_transpiled_depth",
            "Transpiled Circuit Depth",
            "Structural Self-Regularization Under Noise (Depth)",
        ),
        (
            axes[0, 1],
            "mean_transpiled_n_cx",
            "elite_transpiled_n_cx",
            "Transpiled CNOT Count ($N_{\\mathrm{CX}}$)",
            "Structural Self-Regularization Under Noise (CNOTs)",
        ),
    ):
        for kernel, mode_name, label, color, marker in na_styles:
            sub = na_history_df[
                (na_history_df["kernel"] == kernel) & (na_history_df["mode_name"] == mode_name)
            ]
            if sub.empty:
                continue
            grp = sub.groupby("generation", as_index=False).agg(
                m_mean=(mean_col, "mean"),
                m_std=(mean_col, "std"),
                e_mean=(elite_col, "mean"),
                n_seeds=("seed", "nunique"),
            )
            gens = grp["generation"].to_numpy(dtype=np.float64)
            mm = grp["m_mean"].to_numpy(dtype=np.float64)
            ms = np.nan_to_num(grp["m_std"].to_numpy(dtype=np.float64), nan=0.0)
            em = grp["e_mean"].to_numpy(dtype=np.float64)
            ax.plot(
                gens,
                mm,
                linestyle="-",
                linewidth=2.3,
                marker=marker,
                markersize=6.5,
                color=color,
                label=f"{label} (Pop Mean)",
            )
            if int(grp["n_seeds"].max()) > 1:
                ax.fill_between(gens, mm - ms, mm + ms, color=color, alpha=0.14)
            ax.plot(
                gens,
                em,
                linestyle="--",
                linewidth=1.5,
                alpha=0.85,
                color=color,
            )
        ax.set_xlabel("Generation", fontsize=13)
        ax.set_ylabel(y_label, fontsize=13)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.text(
            0.03,
            0.05,
            "Solid: Population Mean | Dashed: Elite",
            transform=ax.transAxes,
            fontsize=9.5,
            bbox=dict(facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
        )
        _style_axis_paper(ax, fontsize=12)
        _style_boxed_legend(ax, loc="upper right", fontsize=9.0)

    # Panel C: Holdout ROC-AUC across lambda comparing Noise-Aware vs Ideal Pareto vs Fixed vs RBF
    ax_c = axes[1, 0]
    compare_plot_specs = [
        ("na_pqk_noise_aware_pareto3d", "NA-PQK Pareto-3D", OKABE_ITO["sky_blue"], "D", "-"),
        ("na_pqk_noise_aware_single", "NA-PQK Single-Obj", OKABE_ITO["reddish_purple"], "s", "-"),
        ("ga_pqk_pareto3d_knee", "Ideal Exp4 PQK Pareto-3D Knee", OKABE_ITO["bluish_green"], "o", "--"),
        ("ga_pqk_single_obj_best", "Ideal Exp4 PQK Single-Obj", OKABE_ITO["vermilion"], "^", "--"),
        ("na_fqk_noise_aware_pareto3d", "NA-FQK Pareto-3D", OKABE_ITO["blue"], "P", "-."),
        ("fixed_pqk_zz_linear_r3", "Fixed-PQK ZZ-Lin (r=3)", OKABE_ITO["orange"], "v", ":"),
    ]
    for mid, label, color, marker, ls in compare_plot_specs:
        sub = combined_compare_curves_df[
            combined_compare_curves_df["model_id"] == mid
        ].sort_values("lambda_intensity")
        if sub.empty:
            continue
        xs = sub["lambda_intensity"].to_numpy(dtype=np.float64)
        ys = sub["roc_auc_mean"].to_numpy(dtype=np.float64)
        ax_c.plot(
            xs,
            ys,
            linestyle=ls,
            linewidth=2.3,
            marker=marker,
            markersize=7.5,
            color=color,
            label=label,
        )
    rbf_sub = combined_compare_curves_df[combined_compare_curves_df["model_id"] == "classical_rbf"]
    if not rbf_sub.empty:
        ax_c.axhline(
            float(rbf_sub["roc_auc_mean"].iloc[0]),
            color=OKABE_ITO["black"],
            linestyle=":",
            linewidth=2.0,
            label="Classical RBF SVM",
        )
    ax_c.set_xlabel("Combined NISQ Noise Intensity $\\lambda$", fontsize=13)
    ax_c.set_ylabel("Holdout ROC-AUC", fontsize=13)
    ax_c.set_title("Holdout Resilience: Noise-Aware GA vs. Ideal Pareto GA", fontsize=14, fontweight="bold")
    ax_c.set_ylim(0.45, 1.0)
    _style_axis_paper(ax_c, fontsize=12)
    _style_boxed_legend(ax_c, loc="lower left", fontsize=8.8)

    # Panel D: Resilience (AURC) vs Wall-Clock/CPU-Equivalent & Per-Evaluation Cost Ratios
    ax_d = axes[1, 1]
    ev_col = (
        "evolution_time_s_mean"
        if "evolution_time_s_mean" in table05_df.columns
        else "evolution_wall_time_s"
    )
    ev_t5 = table05_df[table05_df[ev_col] > 0.0].copy()
    has_exp04_ratios = (
        not ev_t5.empty
        and "compute_cost_ratio_per_run" in ev_t5.columns
        and "compute_cost_ratio_per_eval" in ev_t5.columns
        and ev_t5[ev_t5["family"].isin({"noise_aware_single", "noise_aware_pareto3d"})][
            "compute_cost_ratio_per_eval"
        ]
        .dropna()
        .gt(0.0)
        .any()
    )
    if not ev_t5.empty:
        all_x_vals: list[float] = []
        if has_exp04_ratios:
            for _, row in ev_t5.iterrows():
                r_run = float(row["compute_cost_ratio_per_run"])
                r_eval = float(row["compute_cost_ratio_per_eval"])
                if not (math.isfinite(r_run) and math.isfinite(r_eval) and r_run > 0 and r_eval > 0):
                    continue
                fam = str(row["family"])
                color = FAMILY_COLORS.get(fam, OKABE_ITO["gray"])
                marker = "D" if str(row["kernel"]) == "pqk" else "o"
                y_aurc = float(row["AURC_auc"])
                all_x_vals.extend([r_run, r_eval])
                if abs(r_eval - r_run) > 1e-6:
                    ax_d.plot(
                        [r_run, r_eval],
                        [y_aurc, y_aurc],
                        color=color,
                        linestyle="-",
                        linewidth=1.5,
                        alpha=0.7,
                        zorder=3,
                    )
                    ax_d.scatter(
                        r_run,
                        y_aurc,
                        facecolors="white",
                        edgecolors=color,
                        marker=marker,
                        s=105,
                        linewidths=1.8,
                        zorder=4,
                    )
                ax_d.scatter(
                    r_eval,
                    y_aurc,
                    color=color,
                    marker=marker,
                    s=120,
                    edgecolors="white",
                    linewidths=0.9,
                    zorder=5,
                )
                ax_d.annotate(
                    str(row["display_label"]),
                    (r_eval, y_aurc),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=8.0,
                )
            ax_d.axvline(1.0, color="#666666", linestyle="--", linewidth=1.2, alpha=0.8)
            ax_d.scatter([], [], color="#444444", marker="o", s=80, label="Filled: Per-Eval Cost Ratio")
            ax_d.scatter(
                [],
                [],
                facecolors="white",
                edgecolors="#444444",
                marker="o",
                s=80,
                linewidths=1.6,
                label="Open: Per-Run CPU-Equiv Ratio",
            )
            ax_d.scatter([], [], color="#444444", marker="D", s=70, label="Diamond: PQK | Circle: FQK")
            _style_boxed_legend(ax_d, loc="lower right", fontsize=8.2)
            ax_d.set_xlabel("Cost Ratio vs. Exp 4 Ideal Pareto-3D (Per-Run & Per-Eval)", fontsize=12.5)
        else:
            for _, row in ev_t5.iterrows():
                fam = str(row["family"])
                color = FAMILY_COLORS.get(fam, OKABE_ITO["gray"])
                marker = "D" if str(row["kernel"]) == "pqk" else "o"
                x_cost = max(1e-3, float(row["compute_cost_ratio_vs_ideal"]))
                y_aurc = float(row["AURC_auc"])
                all_x_vals.append(x_cost)
                ax_d.scatter(
                    x_cost,
                    y_aurc,
                    color=color,
                    marker=marker,
                    s=120,
                    edgecolors="white",
                    linewidths=0.9,
                    zorder=4,
                )
                ax_d.annotate(
                    str(row["display_label"]),
                    (x_cost, y_aurc),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=8.2,
                )
            ax_d.axvline(1.0, color="#666666", linestyle="--", linewidth=1.2, alpha=0.8)
            ax_d.text(
                0.03,
                0.05,
                "Matched-budget local ratio (Exp 4 timings unavailable)",
                transform=ax_d.transAxes,
                fontsize=8.5,
                bbox=dict(facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
            )
            ax_d.set_xlabel("Evolution Compute Cost Ratio (vs. Ideal Statevector GA)", fontsize=12.5)
        if all_x_vals and (max(all_x_vals) > 5.0 or min(all_x_vals) < 0.2):
            ax_d.set_xscale("log")
    else:
        ax_d.set_xlabel("Evolution Compute Cost Ratio", fontsize=12.5)
    ax_d.set_ylabel("Combined NISQ Resilience (AURC)", fontsize=13)
    ax_d.set_title("Resilience Gained vs. Evolutionary Compute Cost", fontsize=14, fontweight="bold")
    _style_axis_paper(ax_d, fontsize=12)

    fig.suptitle(
        "Experiment 5: Noise-Aware GA Ablation Under Nominal NISQ Noise ($\\lambda = 1.0$)",
        fontsize=17,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    return _save_figure_pdf_and_png(fig, figures_dir, "fig05_noise_aware_ga_vs_pareto")


# ---------------------------------------------------------------------------
# Weights & Biases Logging (exp05__<subgroup>__<detail>__seed<S>)
# ---------------------------------------------------------------------------


def _log_exp05_wandb(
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
    if not enable_wandb or os.environ.get("WANDB_MODE", "").strip().lower() == "disabled":
        return {"logged": False, "reason": "disabled"}

    if wandb_module is None:
        try:
            import wandb as wb
        except Exception as exc:
            return {"logged": False, "reason": f"import_error:{exc}"}
    else:
        wb = wandb_module

    base_cfg = {
        "experiment": EXPERIMENT_NAME,
        "dry_run": dry_run,
        "encoder": summary["encoder"],
        "hardware": hardware,
        "exp04_source_mode": summary["exp04_source"]["source_mode"],
    }

    subgroup_specs = [
        ("mechanistic-noise-sweeps", "all-channels", "table01", "fig01"),
        ("combined-nisq-stress", "lambda-and-readout", "table02", "fig02"),
        ("noise-kernel-geometry-and-retention", "aurc-and-collapse", "table03", "fig03"),
        ("noise-aware-ga-ablation", "lambda1-evolution", "table05", "fig05"),
    ]

    timings = summary.get("timings", {})
    offline_timings = timings.get("offline_search", {})
    online_timings = timings.get("online_evaluation", {})

    for subgroup, detail, t_key, f_key in subgroup_specs:
        run = wb.init(
            entity=wandb_entity,
            project=wandb_project,
            group=wandb_group,
            job_type=subgroup,
            name=f"exp05__{subgroup}__{detail}__seed{seed}",
            config=_json_safe(base_cfg),
            tags=["exp05", subgroup, "dry-run" if dry_run else "full"],
            reinit=True,
        )
        try:
            payload: dict[str, Any] = {}
            df = tables.get(t_key)
            if df is not None and not df.empty and getattr(wb, "Table", None) is not None:
                payload[f"{subgroup}/{t_key}"] = wb.Table(dataframe=df.head(500))
            fig_entry = figures.get(f_key)
            if fig_entry is not None and getattr(wb, "Image", None) is not None:
                png_path = output_dir / fig_entry["png"]
                if png_path.is_file():
                    payload[f"{subgroup}/{f_key}"] = wb.Image(str(png_path))
            if subgroup == "noise-aware-ga-ablation" and offline_timings:
                na_timing_metrics: dict[str, Any] = {
                    "noise_aware_ga_subgroup_wall_time_s": offline_timings.get(
                        "noise_aware_ga_subgroup_wall_time_s"
                    ),
                    "total_offline_cpu_equiv_time_s": offline_timings.get(
                        "total_offline_cpu_equiv_time_s"
                    ),
                    "wall_times_n_jobs_ceiling_s": offline_timings.get(
                        "wall_times_n_jobs_ceiling_s"
                    ),
                    "n_jobs_effective": timings.get("hardware", {}).get("n_jobs_effective"),
                }
                for k_name, modes_map in offline_timings.get("by_kernel_mode", {}).items():
                    for m_name, m_stats in modes_map.items():
                        prefix = f"{k_name}_{m_name}"
                        for metric_key in (
                            "evolution_time_s_mean",
                            "evolution_time_s_std",
                            "mean_generation_time_s_mean",
                            "cache_hit_rate_mean",
                            "compute_cost_ratio_per_run",
                            "compute_cost_ratio_per_eval",
                        ):
                            val = m_stats.get(metric_key)
                            if val is not None:
                                na_timing_metrics[f"{prefix}_{metric_key}"] = val
                for mk, mv in na_timing_metrics.items():
                    if mv is not None:
                        payload[f"{subgroup}/{mk}"] = mv
                run_summary = getattr(run, "summary", None)
                if run_summary is not None:
                    for mk, mv in na_timing_metrics.items():
                        if mv is not None:
                            run_summary[mk] = mv
            if payload:
                wb.log(_json_safe(payload))
        finally:
            wb.finish()

    # Master summary run + Artifact upload ("exp05-noise-curves")
    run = wb.init(
        entity=wandb_entity,
        project=wandb_project,
        group=wandb_group,
        job_type="experiment-summary",
        name=f"exp05__summary__noise-curves-artifact__seed{seed}",
        config=_json_safe(base_cfg),
        tags=["exp05", "summary", "dry-run" if dry_run else "full"],
        reinit=True,
    )
    try:
        summary_log_payload: dict[str, Any] = {
            "summary/highlights": summary["highlights"],
            "summary/total_pipeline_wall_time_s": timings.get("total_pipeline_wall_time_s"),
            "summary/noise_aware_ga_subgroup_wall_time_s": offline_timings.get(
                "noise_aware_ga_subgroup_wall_time_s"
            ),
            "summary/total_offline_cpu_equiv_time_s": offline_timings.get(
                "total_offline_cpu_equiv_time_s"
            ),
            "summary/clean_single_thread_pass_wall_time_s": online_timings.get(
                "clean_single_thread_pass_wall_time_s"
            ),
        }
        wb.log(_json_safe(summary_log_payload))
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
            for subdir in ("tables", "figures", "frozen_noise_aware_circuits"):
                sub_path = output_dir / subdir
                if sub_path.is_dir():
                    if hasattr(art, "add_dir"):
                        art.add_dir(str(sub_path), name=subdir)
                    else:
                        for f in sorted(sub_path.glob("*")):
                            if f.is_file():
                                art.add_file(str(f), name=f"{subdir}/{f.name}")
            summary_file = output_dir / "exp05_summary.json"
            if summary_file.is_file():
                art.add_file(str(summary_file), name="exp05_summary.json")
            log_fn(art)
    finally:
        wb.finish()

    return {"logged": True, "artifact_name": DEFAULT_WANDB_ARTIFACT_NAME}


# ---------------------------------------------------------------------------
# Main Experiment 5 Orchestrator
# ---------------------------------------------------------------------------


def run_nisq_noise_experiment(
    *,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    fallback_cache_dir: str | Path = DEFAULT_FALLBACK_CACHE_DIR,
    wandb_artifact: str = DEFAULT_DATASET_ARTIFACT,
    exp04_dir: str | Path | None = None,
    exp04_cache_dir: str | Path = DEFAULT_EXP04_CACHE_DIR,
    exp04_wandb_artifact: str = DEFAULT_EXP04_ARTIFACT,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    encoder: str = DEFAULT_ENCODER,
    dm_batch_size: int = DEFAULT_DM_BATCH_SIZE,
    na_population_size: int | None = None,
    na_num_generations: int | None = None,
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
    n_train_override: int | None = None,
    n_test_override: int | None = None,
    seeds_override: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Execute Experiment 5 (exp05-nisq-noise): Physical NISQ Stress Tests & Noise-Aware GA Ablation."""
    t0_total = time.perf_counter()

    if encoder not in ANGULAR_ENCODERS:
        raise ValueError(f"Unsupported encoder {encoder!r}. Valid: {ANGULAR_ENCODERS}")

    per_worker_ram = 0.75 if dry_run else 1.5
    hardware = resolve_memory_aware_n_jobs(
        n_jobs,
        per_worker_ram_gb=per_worker_ram,
        dm_batch_size=int(dm_batch_size),
    )
    if hardware["blas_threads_capped_to_1"]:
        _cap_blas_threads_runtime()
    _log_hardware_banner_exp05(hardware)
    eff_jobs = int(hardware["n_jobs_effective"])

    out_root = Path(output_dir)
    tables_dir = out_root / "tables"
    figures_dir = out_root / "figures"
    frozen_na_dir = out_root / "frozen_noise_aware_circuits"
    for directory in (tables_dir, figures_dir, frozen_na_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # 1. Resolve & SHA-256 verify all 4 SUSY benchmark splits
    dataset_bundle = resolve_and_verify_datasets(
        dataset_dir=dataset_dir,
        fallback_cache_dir=fallback_cache_dir,
        wandb_artifact=wandb_artifact,
        api_factory=api_factory,
    )
    X_holdout_full, y_holdout_full = dataset_bundle["splits"]["holdout_10k"]
    X_pool_5k, y_pool_5k = dataset_bundle["splits"]["quantum_5k"]

    # 2. Resolve Exp 4 frozen circuits + optional Exp 4 offline timings + construct unified catalog
    exp04_manifest_info = resolve_exp04_circuits_manifest(
        exp04_dir=exp04_dir,
        exp04_cache_dir=exp04_cache_dir,
        exp04_wandb_artifact=exp04_wandb_artifact,
        out_root=out_root,
        dry_run=dry_run,
        api_factory=api_factory,
    )
    exp04_offline_timings = _load_exp04_offline_timings(
        exp04_manifest_info,
        exp04_dir=exp04_dir,
        out_root=out_root,
    )
    catalog = build_exp05_circuit_catalog(exp04_manifest_info, out_root=out_root)
    dedup_groups = deduplicate_catalog_by_signature(catalog)
    print(
        f"[{EXPERIMENT_NAME}] Loaded circuit catalog: {len(catalog)} model roles "
        f"deduplicated into {len(dedup_groups)} unique transpiled circuits "
        f"(source={exp04_manifest_info['source_mode']})."
    )

    # 3. Configure production vs fast dry-run budgets
    if dry_run:
        n_train = 40
        seeds = [42, 43]
        cv_folds = 2
        depol_grid = DRY_DEPOL_P2Q_GRID
        thermal_grid = DRY_THERMAL_GRID
        coh_rel_grid = DRY_COHERENT_REL_GRID
        coh_add_grid = DRY_COHERENT_ADD_GRID
        comb_lam_grid = DRY_COMBINED_LAMBDA_GRID
        ro_eps_grid = DRY_READOUT_EPS_GRID
        n_diag = 30
        n_cu_diag = 16
        bootstrap_B = 50
        na_pop = int(na_population_size if na_population_size is not None else 8)
        na_gens = int(na_num_generations if na_num_generations is not None else 3)
        na_seeds = [42, 43]
        n_ga_train = 30
        n_ga_val = 20
        c_grid = [0.1, 1.0, 10.0]
        pqk_gamma_grid: list[str | float] = ["scale", 0.1, 0.5]
        rbf_gamma_grid: list[str | float] = ["scale", 0.1, 0.5]
        X_test, y_test = sample_stratified(X_holdout_full, y_holdout_full, 80, seed=42)
    else:
        n_train = 1000
        seeds = list(DEFAULT_SEEDS)
        cv_folds = 5
        depol_grid = FULL_DEPOL_P2Q_GRID
        thermal_grid = FULL_THERMAL_GRID
        coh_rel_grid = FULL_COHERENT_REL_GRID
        coh_add_grid = FULL_COHERENT_ADD_GRID
        comb_lam_grid = FULL_COMBINED_LAMBDA_GRID
        ro_eps_grid = FULL_READOUT_EPS_GRID
        n_diag = 400
        n_cu_diag = 100
        bootstrap_B = 1000
        na_pop = int(
            na_population_size if na_population_size is not None else DEFAULT_NA_GA_POPULATION_SIZE
        )
        na_gens = int(
            na_num_generations if na_num_generations is not None else DEFAULT_NA_GA_GENERATIONS
        )
        na_seeds = list(DEFAULT_SEEDS)
        n_ga_train = 400
        n_ga_val = 200
        c_grid = [0.1, 1.0, 10.0, 100.0]
        pqk_gamma_grid = ["scale", 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
        rbf_gamma_grid = ["scale", 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]
        X_test, y_test = X_holdout_full, y_holdout_full

    if n_train_override is not None:
        n_train = int(n_train_override)
    if seeds_override is not None:
        seeds = [int(s) for s in seeds_override]
        na_seeds = [int(s) for s in seeds_override]
    if n_test_override is not None:
        X_test, y_test = sample_stratified(
            X_holdout_full, y_holdout_full, int(n_test_override), seed=42
        )

    if na_pop < 4 or na_pop % 4 != 0:
        raise ValueError(f"na_population_size must be >= 4 and divisible by 4, got {na_pop}.")

    # Deterministically sample N_train per seed from quantum_pool_5k (holdout remains strictly sealed)
    splits_by_seed: dict[int, tuple[np.ndarray, np.ndarray]] = {
        int(s): sample_stratified(X_pool_5k, y_pool_5k, n_train, seed=int(s))
        for s in seeds
    }

    # 4. Run Subgroups 1 & 2
    sg12 = _run_subgroups1_and_2(
        dedup_groups,
        splits_by_seed,
        X_test,
        y_test,
        encoder_name=encoder,
        seeds=seeds,
        depol_grid=depol_grid,
        thermal_grid=thermal_grid,
        coherent_rel_grid=coh_rel_grid,
        coherent_add_grid=coh_add_grid,
        combined_lambda_grid=comb_lam_grid,
        readout_eps_grid=ro_eps_grid,
        c_grid=c_grid,
        pqk_gamma_grid=pqk_gamma_grid,
        rbf_gamma_grid=rbf_gamma_grid,
        cv_folds=cv_folds,
        bootstrap_B=bootstrap_B,
        dm_batch_size=int(dm_batch_size),
        n_jobs=eff_jobs,
    )

    table01_df = sg12["table01_df"]
    table02_df = sg12["table02_df"]
    readout_summary_df = sg12["readout_summary_df"]
    crossover_df = sg12["crossover_df"]

    sg12["mech_per_seed_df"].to_csv(tables_dir / "mechanistic_noise_sweeps_per_seed.csv", index=False)
    sg12["combined_per_seed_df"].to_csv(tables_dir / "combined_nisq_per_seed.csv", index=False)
    sg12["mcnemar_df"].to_csv(tables_dir / "combined_nisq_statistical_tests.csv", index=False)
    crossover_df.to_csv(tables_dir / "crossover_intensities.csv", index=False)
    sg12["readout_per_seed_df"].to_csv(tables_dir / "readout_bridge_per_seed.csv", index=False)
    readout_summary_df.to_csv(tables_dir / "readout_bridge_summary.csv", index=False)

    write_table_csv_and_tex(
        table01_df,
        tables_dir / "table01_mechanistic_noise_sweeps.csv",
        tables_dir / "table01_mechanistic_noise_sweeps.tex",
        caption=(
            f"Mechanistic NISQ noise sweeps (depolarizing, T1/T2 thermal relaxation, coherent "
            f"multiplicative/additive rotation errors) on 8-qubit SUSY holdout (N_train={n_train}, "
            f"{len(seeds)} seeds, encoder={encoder})."
        ),
        label="tab:exp05_mechanistic_noise_sweeps",
        display_columns=[
            "channel",
            "regime",
            "noise_level_label",
            "model_id",
            "transpiled_depth",
            "transpiled_n_cx",
            "roc_auc_mean",
            "accuracy_mean",
            "brier_score_mean",
            "mean_purity_mean",
            "total_online_time_s_mean",
        ],
    )
    write_table_csv_and_tex(
        table02_df,
        tables_dir / "table02_combined_nisq_and_crossover.csv",
        tables_dir / "table02_combined_nisq_and_crossover.tex",
        caption=(
            f"Combined physical NISQ stress profile (lambda sweep) with 95% bootstrap CIs and "
            f"paired McNemar tests on sealed SUSY holdout (N_train={n_train}, {len(seeds)} seeds)."
        ),
        label="tab:exp05_combined_nisq_and_crossover",
        display_columns=[
            "lambda_intensity",
            "model_id",
            "transpiled_depth",
            "transpiled_n_cx",
            "roc_auc_mean",
            "accuracy_mean",
            "mean_purity_mean",
            "total_online_time_s_mean",
            "mcnemar_p_vs_single_obj",
            "mcnemar_p_vs_rbf",
        ],
    )

    # 5. Run Subgroup 3: Retention Indices, Structural Correlations & Noisy Kernel Geometry
    print(f"[{EXPERIMENT_NAME}] Running Subgroup 3: noise-kernel-geometry-and-retention ...")
    t0_sg3 = time.perf_counter()
    sg3 = _run_subgroup3_retention_and_geometry(
        dedup_groups,
        table01_df,
        table02_df,
        readout_summary_df,
        X_pool_5k,
        y_pool_5k,
        encoder_name=encoder,
        combined_lambda_grid=comb_lam_grid,
        n_diag=n_diag,
        n_cu_diag=n_cu_diag,
        dm_batch_size=int(dm_batch_size),
        n_jobs=eff_jobs,
    )
    subgroup3_geometry_wall_time_s = float(time.perf_counter() - t0_sg3)
    table03_df = sg3["table03_df"]
    corr_df = sg3["corr_df"]
    table04_df = sg3["table04_df"]
    cu_diag_df = sg3["cu_diag_df"]

    corr_df.to_csv(tables_dir / "structural_correlations.csv", index=False)
    cu_diag_df.to_csv(tables_dir / "fqk_swap_vs_compute_uncompute_diag.csv", index=False)

    write_table_csv_and_tex(
        table03_df,
        tables_dir / "table03_resilience_and_structural_corr.csv",
        tables_dir / "table03_resilience_and_structural_corr.tex",
        caption=(
            "Quantitative resilience metrics (degradation deltas, chance-adjusted R_auc, R_acc, "
            "and normalized AURC) across physical NISQ noise mechanisms."
        ),
        label="tab:exp05_resilience_and_structural_corr",
        display_columns=[
            "channel",
            "model_id",
            "transpiled_depth",
            "transpiled_n_cx",
            "n_rotations",
            "roc_auc_ideal",
            "roc_auc_nominal",
            "R_auc_nominal",
            "AURC_auc",
            "AURC_acc",
        ],
    )
    write_table_csv_and_tex(
        table04_df,
        tables_dir / "table04_noisy_kernel_geometry.csv",
        tables_dir / "table04_noisy_kernel_geometry.tex",
        caption=(
            f"Noise-induced quantum state purity decay and kernel geometry collapse diagnostics "
            f"(N_diag={n_diag}, class-ordered SUSY pool)."
        ),
        label="tab:exp05_noisy_kernel_geometry",
        display_columns=[
            "model_id",
            "kernel",
            "lambda_intensity",
            "transpiled_depth",
            "transpiled_n_cx",
            "mean_purity",
            "off_diag_var",
            "effective_rank",
            "centered_kta",
        ],
    )

    # 6. Run Subgroup 4: Noise-Aware GA Ablation
    sg4 = _run_subgroup4_noise_aware_ga(
        X_pool_5k,
        y_pool_5k,
        splits_by_seed,
        X_test,
        y_test,
        table02_df,
        encoder_name=encoder,
        na_seeds=na_seeds,
        holdout_seeds=seeds,
        na_pop_size=na_pop,
        na_num_generations=na_gens,
        init_depth=int(init_depth),
        init_cnot=int(init_cnot),
        prob_mutate=float(prob_mutate),
        n_ga_train=n_ga_train,
        n_ga_val=n_ga_val,
        combined_lambda_grid=comb_lam_grid,
        c_grid=c_grid,
        pqk_gamma_grid=pqk_gamma_grid,
        cv_folds=cv_folds,
        dm_batch_size=int(dm_batch_size),
        frozen_na_dir=frozen_na_dir,
        out_root=out_root,
        n_jobs=eff_jobs,
        exp04_offline_timings=exp04_offline_timings,
    )
    table05_df = sg4["table05_df"]
    sg4["na_history_df"].to_csv(tables_dir / "noise_aware_ga_history.csv", index=False)
    sg4["na_per_seed_df"].to_csv(tables_dir / "noise_aware_ga_per_seed.csv", index=False)
    sg4["na_holdout_per_seed_df"].to_csv(tables_dir / "noise_aware_holdout_per_seed.csv", index=False)
    sg4["combined_compare_curves_df"].to_csv(
        tables_dir / "noise_aware_holdout_comparison.csv", index=False
    )

    write_table_csv_and_tex(
        table05_df,
        tables_dir / "table05_noise_aware_ga_ablation.csv",
        tables_dir / "table05_noise_aware_ga_ablation.tex",
        caption=(
            f"Noise-Aware GA ablation under nominal NISQ noise (lambda=1.0, pop={na_pop}, "
            f"gens={na_gens}, {len(na_seeds)} seeds) vs. ideal Exp 4 Pareto circuits, fixed "
            f"ansatze, and Classical RBF SVM on sealed SUSY holdout."
        ),
        label="tab:exp05_noise_aware_ga_ablation",
        display_columns=[
            "model_id",
            "kernel",
            "transpiled_depth",
            "transpiled_n_cx",
            "roc_auc_lam0",
            "roc_auc_lam1",
            "AURC_auc",
            "evolution_time_s_mean",
            "mean_generation_time_s_mean",
            "cache_hit_rate_mean",
            "compute_cost_ratio_per_run",
            "compute_cost_ratio_per_eval",
        ],
    )

    # 6b. Dedicated contention-free single-threaded online benchmark pass (lambda in {0.0, 1.0})
    clean_bench = _run_clean_single_thread_online_benchmark(
        catalog,
        sg4["na_catalog"],
        splits_by_seed,
        X_test,
        y_test,
        encoder_name=encoder,
        seeds=seeds,
        c_grid=c_grid,
        pqk_gamma_grid=pqk_gamma_grid,
        rbf_gamma_grid=rbf_gamma_grid,
        cv_folds=cv_folds,
        dm_batch_size=int(dm_batch_size),
        dry_run=dry_run,
    )
    clean_bench["df"].to_csv(
        tables_dir / "online_timing_clean_single_thread.csv", index=False
    )

    # 7. Generate all 5 publication-quality figures (PDF + 300 DPI PNG)
    print(f"[{EXPERIMENT_NAME}] Generating 5 publication figures (PDF + 300 DPI PNG) ...")
    figures = {
        "fig01": _plot_fig01_mechanistic_noise_curves(table01_df, figures_dir),
        "fig02": _plot_fig02_combined_nisq_crossover(
            table02_df, readout_summary_df, crossover_df, figures_dir
        ),
        "fig03": _plot_fig03_retention_and_structural_correlation(
            table03_df, corr_df, figures_dir
        ),
        "fig04": _plot_fig04_noise_induced_kernel_collapse(table04_df, figures_dir),
        "fig05": _plot_fig05_noise_aware_ga_vs_pareto(
            sg4["na_history_df"],
            sg4["combined_compare_curves_df"],
            table05_df,
            figures_dir,
        ),
    }

    # 8. Build highlights & portable summary JSON (ZERO absolute paths)
    comb_res = table03_df[table03_df["channel"] == "combined_nisq"]
    best_res_pqk = (
        comb_res[comb_res["kernel"] == "pqk"].sort_values("AURC_auc", ascending=False).iloc[0]
        if not comb_res[comb_res["kernel"] == "pqk"].empty
        else None
    )
    best_res_fqk = (
        comb_res[comb_res["kernel"] == "fqk"].sort_values("AURC_auc", ascending=False).iloc[0]
        if not comb_res[comb_res["kernel"] == "fqk"].empty
        else None
    )
    rbf_auc_mean = float(
        table02_df[table02_df["model_id"] == "classical_rbf"]["roc_auc_mean"].iloc[0]
    )
    n_crossovers = (
        int(
            crossover_df[
                (crossover_df["roc_auc_crossover_detected"] == True)  # noqa: E712
                & (crossover_df["roc_auc_crossover_type"] == "overtake")
            ].shape[0]
        )
        if not crossover_df.empty
        else 0
    )

    corr_comb_depth = corr_df[
        (corr_df["channel"] == "combined_nisq")
        & (corr_df["scope"] == "all_quantum")
        & (corr_df["resilience_metric"] == "degradation_rate_auc")
        & (corr_df["structural_metric"] == "transpiled_depth")
    ]
    corr_comb_cx = corr_df[
        (corr_df["channel"] == "combined_nisq")
        & (corr_df["scope"] == "all_quantum")
        & (corr_df["resilience_metric"] == "degradation_rate_auc")
        & (corr_df["structural_metric"] == "transpiled_n_cx")
    ]

    elapsed_total = float(time.perf_counter() - t0_total)
    timings_block: dict[str, Any] = {
        "hardware": {
            "detected_cpus": int(hardware["detected_cpus"]),
            "available_ram_gb": hardware.get("mem_available_gb"),
            "requested_n_jobs": hardware["requested_n_jobs"],
            "n_jobs_effective": int(eff_jobs),
            "density_matrix_batch_size": int(hardware["dm_batch_size"]),
        },
        "offline_search": sg4["offline_timings"],
        "online_evaluation": {
            "subgroup1_mechanistic_wall_time_s": float(sg12["subgroup1_mechanistic_wall_time_s"]),
            "subgroup2_combined_wall_time_s": float(sg12["subgroup2_combined_wall_time_s"]),
            "subgroup3_geometry_wall_time_s": float(subgroup3_geometry_wall_time_s),
            "subgroup4_holdout_wall_time_s": float(sg4["subgroup4_holdout_wall_time_s"]),
            "clean_single_thread_pass_wall_time_s": float(clean_bench["wall_time_s"]),
            "sweep_timing_mode": "parallel_workers_blas1",
            "clean_single_thread_benchmark": clean_bench["benchmark"],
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
        "dataset_integrity": {
            "source_mode": dataset_bundle["source_mode"],
            "dataset_dir": to_repo_relative_path(
                dataset_bundle["dataset_dir"], fallback_base=out_root
            ),
            "all_checksums_verified": bool(dataset_bundle["all_checksums_verified"]),
            "verified_sha256": dataset_bundle["verified_sha256"],
            "features_used": list(SUSY_LOW_LEVEL_FEATURES),
            "n_qubits": len(SUSY_LOW_LEVEL_FEATURES),
            "n_train": int(n_train),
            "n_holdout_evaluated": int(len(y_test)),
            "seeds": [int(s) for s in seeds],
        },
        "exp04_source": {
            "source_mode": exp04_manifest_info["source_mode"],
            "manifest_path": exp04_manifest_info["manifest_path_relative"],
            "exp04_timings_source": exp04_offline_timings.get("source_relative"),
            "n_catalog_roles": int(len(catalog)),
            "n_unique_circuits": int(len(dedup_groups)),
        },
        "noise_grids": {
            "depolarizing_p2q": [float(x) for x in depol_grid],
            "thermal_t1_t2_us": [
                [float(a), float(b)] if (a is not None and b is not None) else ["inf", "inf"]
                for a, b in thermal_grid
            ],
            "coherent_rel": [float(x) for x in coh_rel_grid],
            "coherent_add": [float(x) for x in coh_add_grid],
            "combined_lambda": [float(x) for x in comb_lam_grid],
            "readout_epsilon": [float(x) for x in ro_eps_grid],
            "gate_durations_s": {"t_1q_s": DEFAULT_T_1Q_S, "t_2q_s": DEFAULT_T_2Q_S},
        },
        "noise_aware_ga_config": {
            "training_lambda": 1.0,
            "population_size": int(na_pop),
            "num_generations": int(na_gens),
            "early_stopping_enabled": False,
            "seeds": [int(s) for s in na_seeds],
            "n_ga_train": int(n_ga_train),
            "n_ga_val": int(n_ga_val),
            "manifest_path": sg4["manifest_path_relative"],
        },
        "highlights": {
            "classical_rbf_roc_auc_mean": rbf_auc_mean,
            "most_resilient_pqk": (
                {
                    "model_id": str(best_res_pqk["model_id"]),
                    "AURC_auc": float(best_res_pqk["AURC_auc"]),
                    "R_auc_nominal": float(best_res_pqk["R_auc_nominal"]),
                    "transpiled_depth": int(best_res_pqk["transpiled_depth"]),
                    "transpiled_n_cx": int(best_res_pqk["transpiled_n_cx"]),
                }
                if best_res_pqk is not None
                else None
            ),
            "most_resilient_fqk": (
                {
                    "model_id": str(best_res_fqk["model_id"]),
                    "AURC_auc": float(best_res_fqk["AURC_auc"]),
                    "R_auc_nominal": float(best_res_fqk["R_auc_nominal"]),
                    "transpiled_depth": int(best_res_fqk["transpiled_depth"]),
                    "transpiled_n_cx": int(best_res_fqk["transpiled_n_cx"]),
                }
                if best_res_fqk is not None
                else None
            ),
            "n_overtake_crossovers_detected": n_crossovers,
            "combined_depth_spearman_rho": (
                float(corr_comb_depth["spearman_rho"].iloc[0])
                if not corr_comb_depth.empty
                else None
            ),
            "combined_depth_spearman_p": (
                float(corr_comb_depth["spearman_p"].iloc[0])
                if not corr_comb_depth.empty
                else None
            ),
            "combined_cx_spearman_rho": (
                float(corr_comb_cx["spearman_rho"].iloc[0])
                if not corr_comb_cx.empty
                else None
            ),
            "combined_cx_spearman_p": (
                float(corr_comb_cx["spearman_p"].iloc[0])
                if not corr_comb_cx.empty
                else None
            ),
        },
        "crossovers": crossover_df.to_dict(orient="records"),
        "fqk_swap_vs_compute_uncompute": cu_diag_df.to_dict(orient="records"),
        "statistical_tests": {
            "bootstrap_B": int(bootstrap_B),
            "bootstrap_ci": sg12["bootstrap_ci"],
            "mcnemar_tests": sg12["mcnemar_df"].to_dict(orient="records"),
        },
        "artifacts": {
            "tables": {
                "table01_csv": "tables/table01_mechanistic_noise_sweeps.csv",
                "table01_tex": "tables/table01_mechanistic_noise_sweeps.tex",
                "table02_csv": "tables/table02_combined_nisq_and_crossover.csv",
                "table02_tex": "tables/table02_combined_nisq_and_crossover.tex",
                "table03_csv": "tables/table03_resilience_and_structural_corr.csv",
                "table03_tex": "tables/table03_resilience_and_structural_corr.tex",
                "table04_csv": "tables/table04_noisy_kernel_geometry.csv",
                "table04_tex": "tables/table04_noisy_kernel_geometry.tex",
                "table05_csv": "tables/table05_noise_aware_ga_ablation.csv",
                "table05_tex": "tables/table05_noise_aware_ga_ablation.tex",
                "mechanistic_per_seed_csv": "tables/mechanistic_noise_sweeps_per_seed.csv",
                "combined_per_seed_csv": "tables/combined_nisq_per_seed.csv",
                "combined_statistical_tests_csv": "tables/combined_nisq_statistical_tests.csv",
                "crossover_intensities_csv": "tables/crossover_intensities.csv",
                "readout_bridge_summary_csv": "tables/readout_bridge_summary.csv",
                "readout_bridge_per_seed_csv": "tables/readout_bridge_per_seed.csv",
                "structural_correlations_csv": "tables/structural_correlations.csv",
                "fqk_swap_vs_cu_csv": "tables/fqk_swap_vs_compute_uncompute_diag.csv",
                "noise_aware_ga_history_csv": "tables/noise_aware_ga_history.csv",
                "noise_aware_ga_per_seed_csv": "tables/noise_aware_ga_per_seed.csv",
                "noise_aware_holdout_comparison_csv": "tables/noise_aware_holdout_comparison.csv",
                "noise_aware_holdout_per_seed_csv": "tables/noise_aware_holdout_per_seed.csv",
                "online_timing_clean_single_thread_csv": "tables/online_timing_clean_single_thread.csv",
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
            "noise_aware_manifest": sg4["manifest_path_relative"],
            "frozen_noise_aware_circuits": sorted(
                to_repo_relative_path(p, fallback_base=out_root)
                for p in frozen_na_dir.glob("*.qpy")
            ),
            "summary_json": "exp05_summary.json",
        },
    }

    summary_path = out_root / "exp05_summary.json"
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8")

    wandb_status = _log_exp05_wandb(
        enable_wandb=enable_wandb,
        wandb_entity=wandb_entity,
        wandb_project=wandb_project,
        wandb_group=wandb_group,
        seed=int(seeds[0]),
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
