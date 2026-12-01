from __future__ import annotations

import datetime as dt
import json
import logging
import math
import multiprocessing
import os
import pickle
import re
import subprocess
import time
import warnings
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sympy
from dotenv import dotenv_values
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter, ParameterExpression, ParameterVector
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import Kraus, Operator, average_gate_fidelity
from qiskit.transpiler import InstructionProperties, Target
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    depolarizing_error,
    thermal_relaxation_error,
)
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from ga_qsvm.datasets.susy import SUSY_LOW_LEVEL_FEATURES
from ga_qsvm.experiments.ga_qsvm_pareto import (
    DEFAULT_ENCODER,
    NUM_QUBITS,
    REPO_ROOT,
    load_circuit_qpy,
    save_circuit_qpy,
    to_repo_relative_path,
)
from ga_qsvm.experiments.nisq_noise import (
    DEFAULT_EXP04_ARTIFACT,
    DEFAULT_EXP04_CACHE_DIR,
    DEFAULT_EXP04_DIR,
    DEFAULT_EXP04_DRY_RUN_DIR,
    FAMILY_COLORS,
    ROLE_SHORT_LABELS,
    _generate_fallback_exp04_manifest,
    _platt_calibrate_precomputed_timed,
    _resolve_qpy_file,
    _role_to_family,
    _safe_roc_auc,
    fit_and_eval_fqk_from_grams,
    fit_and_eval_pqk_from_bloch,
    measure_circuit_structure,
    resolve_memory_aware_n_jobs,
    transpile_for_nisq,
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
    sample_stratified,
    write_table_csv_and_tex,
)

# Silence noisy Qiskit/Stevedore/Matplotlib debug logs when root logger is configured to DEBUG
if logging.getLogger().level <= logging.DEBUG:
    logging.getLogger().setLevel(logging.WARNING)
for _noisy_logger in (
    "qiskit",
    "qiskit.providers.backend_compat",
    "qiskit_ibm_runtime.fake_provider",
    "qiskit_ibm_runtime.utils.backend_converter",
    "backend_converter.convert_to_target",
    "stevedore",
    "matplotlib",
):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)

# ---------------------------------------------------------------------------
# Constants & Experimental Taxonomy
# ---------------------------------------------------------------------------

EXPERIMENT_NAME = "exp06-hardware-validation"
DEFAULT_WANDB_GROUP = "exp06-hardware-validation"
DEFAULT_WANDB_ARTIFACT_NAME = "exp06-hardware-results"
DEFAULT_OUTPUT_DIR = "results/exp06_hardware_validation"
DEFAULT_DRY_RUN_OUTPUT_DIR = "results/exp06_hardware_validation_dry_run"
DEFAULT_EXP05_DIR = "results/exp05_nisq_noise"
DEFAULT_EXP05_DRY_RUN_DIR = "results/exp05_nisq_noise_dry_run"

DEFAULT_BACKEND_NAME = "ibm_fez"
DEFAULT_MAX_QPU_SECONDS = 360.0
DEFAULT_REP_DELAY_S = 250e-6
QPU_ESTIMATE_OVERHEAD_FACTOR = 1.20
HARDWARE_TRANSPILER_OPT_LEVEL = 3
HARDWARE_TRANSPILER_SEED = 42

DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44, 45, 46)
DRY_SEEDS: tuple[int, ...] = (42, 43)

FULL_SHOT_GRID: tuple[int | None, ...] = (64, 256, 1024, 4096, None)
DRY_SHOT_GRID: tuple[int | None, ...] = (64, 1024, None)

DEFAULT_C_GRID: tuple[float, ...] = (0.1, 1.0, 10.0, 100.0)
DRY_C_GRID: tuple[float, ...] = (0.1, 1.0, 10.0)
DEFAULT_PQK_GAMMA_GRID: tuple[str | float, ...] = ("scale", 0.05, 0.25, 1.0)
DRY_PQK_GAMMA_GRID: tuple[str | float, ...] = ("scale", 0.25)
DEFAULT_CLASSICAL_GAMMA_GRID: tuple[str | float, ...] = ("scale", 0.01, 0.1, 1.0)
DRY_CLASSICAL_GAMMA_GRID: tuple[str | float, ...] = ("scale", 0.1)

VALID_STAGES: tuple[str, ...] = (
    "offline",
    "qpu-preflight",
    "qpu-submit",
    "analyze",
    "all",
)
VALID_QPU_PARTS: tuple[str, ...] = ("pqk", "fqk", "all")

# Canonical 9-circuit complexity ladder (4 PQK + 5 FQK)
EXP06_PQK_SPECS: tuple[dict[str, Any], ...] = (
    {
        "model_id": "ga_pqk_pareto3d_knee",
        "fallback_model_id": "ga_pqk_pareto3d_shallow",
        "source": "exp04",
        "kernel": "pqk",
        "role": "pareto3d_knee",
        "display_label": "GA-PQK Pareto-3D Knee",
    },
    {
        "model_id": "ga_pqk_pareto2d_knee",
        "fallback_model_id": "ga_pqk_pareto2d_shallow",
        "source": "exp04",
        "kernel": "pqk",
        "role": "pareto2d_knee",
        "display_label": "GA-PQK Pareto-2D Knee",
    },
    {
        "model_id": "ga_pqk_single_obj_best",
        "fallback_model_id": None,
        "source": "exp04",
        "kernel": "pqk",
        "role": "single_obj_best",
        "display_label": "GA-PQK Single-Obj Best",
    },
    {
        "model_id": "fixed_pqk_zz_linear_r1",
        "fallback_model_id": None,
        "source": "fixed",
        "ansatz": "zz_linear",
        "reps": 1,
        "kernel": "pqk",
        "role": "zz_linear_r1",
        "display_label": "Fixed-PQK ZZ-Lin (r=1)",
    },
)

EXP06_FQK_SPECS: tuple[dict[str, Any], ...] = (
    {
        "model_id": "ga_fqk_pareto3d_knee",
        "fallback_model_id": "ga_fqk_pareto3d_shallow",
        "source": "exp04",
        "kernel": "fqk",
        "role": "pareto3d_knee",
        "display_label": "GA-FQK Pareto-3D Knee",
    },
    {
        "model_id": "ga_fqk_pareto3d_max_perf",
        "fallback_model_id": "ga_fqk_pareto2d_knee",
        "source": "exp04",
        "kernel": "fqk",
        "role": "pareto3d_max_perf",
        "display_label": "GA-FQK Pareto-3D Max-Perf",
    },
    {
        "model_id": "ga_fqk_single_obj_best",
        "fallback_model_id": None,
        "source": "exp04",
        "kernel": "fqk",
        "role": "single_obj_best",
        "display_label": "GA-FQK Single-Obj Best",
    },
    {
        "model_id": "fixed_fqk_zz_linear_r1",
        "fallback_model_id": None,
        "source": "fixed",
        "ansatz": "zz_linear",
        "reps": 1,
        "kernel": "fqk",
        "role": "zz_linear_r1",
        "display_label": "Fixed-FQK ZZ-Lin (r=1)",
    },
    {
        "model_id": "fixed_fqk_zz_linear_r3",
        "fallback_model_id": None,
        "source": "fixed",
        "ansatz": "zz_linear",
        "reps": 3,
        "kernel": "fqk",
        "role": "zz_linear_r3",
        "display_label": "Fixed-FQK ZZ-Lin (r=3)",
    },
)

DRY_REPRESENTATIVE_MODELS: tuple[str, ...] = (
    "ga_pqk_pareto3d_knee",
    "fixed_pqk_zz_linear_r1",
    "ga_fqk_pareto3d_knee",
    "fixed_fqk_zz_linear_r1",
)

QPU_PART4A_PQK_MODELS: tuple[str, ...] = (
    "ga_pqk_pareto3d_knee",
    "ga_pqk_pareto2d_knee",
    "ga_pqk_single_obj_best",
    "fixed_pqk_zz_linear_r1",
)
QPU_PART4B_FQK_MODELS: tuple[str, ...] = (
    "ga_fqk_pareto3d_knee",
    "ga_fqk_single_obj_best",
    "fixed_fqk_zz_linear_r1",
)

QPU_PART4A_N_TRAIN = 60
QPU_PART4A_N_TEST = 60
QPU_PART4A_SIM_TO_REAL_N_TRAIN = 1000
QPU_PART4A_SHOTS = 512
QPU_PART4B_N_SAMPLES = 16
QPU_PART4B_SHOTS = 1024
QPU_SEED = 42

BACKEND_COLORS: dict[str, str] = {
    "eagle_r3": OKABE_ITO["orange"],
    "heron": OKABE_ITO["blue"],
    "ibm_fez_twin": OKABE_ITO["bluish_green"],
    "ibm_fez_qpu": OKABE_ITO["vermilion"],
    "ideal": OKABE_ITO["black"],
}


@dataclass
class HardwareCatalogEntry:
    model_id: str
    resolved_model_id: str
    family: str
    role: str
    kernel: str
    display_label: str
    circuit: QuantumCircuit
    logical_circuit: QuantumCircuit
    logical_structure: dict[str, int]
    qpy_path_relative: str | None


# ---------------------------------------------------------------------------
# Secure IBM Quantum Credential Loader & Runtime Connection
# ---------------------------------------------------------------------------


def load_ibm_credentials(dotenv_path: str | Path = ".env") -> dict[str, str | None]:
    """Load API_KEY_IBM_Q and CRN_IBM_Q from environment or repo .env without logging them."""
    env_values: dict[str, str | None] = {}
    dot_path = Path(dotenv_path)
    if dot_path.is_file():
        try:
            raw = dotenv_values(str(dot_path))
            env_values = {str(k): (str(v).strip() if v is not None else None) for k, v in raw.items()}
        except Exception:
            env_values = {}

    api_key = os.environ.get("API_KEY_IBM_Q", "").strip() or (env_values.get("API_KEY_IBM_Q") or "").strip()
    crn = os.environ.get("CRN_IBM_Q", "").strip() or (env_values.get("CRN_IBM_Q") or "").strip()
    return {
        "api_key": api_key if api_key else None,
        "crn": crn if crn else None,
    }


def has_ibm_credentials(dotenv_path: str | Path = ".env") -> bool:
    creds = load_ibm_credentials(dotenv_path)
    return bool(creds["api_key"])


def connect_ibm_runtime_service(
    *,
    dotenv_path: str | Path = ".env",
    service_cls: Any = None,
) -> tuple[Any, str]:
    """Initialize QiskitRuntimeService trying ibm_quantum_platform then ibm_cloud fallback."""
    creds = load_ibm_credentials(dotenv_path)
    api_key = creds["api_key"]
    crn = creds["crn"]
    if not api_key:
        raise RuntimeError(
            "IBM Quantum API credential (API_KEY_IBM_Q) is not configured in environment or .env."
        )

    if service_cls is None:
        from qiskit_ibm_runtime import QiskitRuntimeService

        service_cls = QiskitRuntimeService

    kwargs: dict[str, Any] = {"token": api_key}
    if crn:
        kwargs["instance"] = crn

    try:
        svc = service_cls(channel="ibm_quantum_platform", **kwargs)
        return svc, "ibm_quantum_platform"
    except Exception as exc:
        msg = str(exc).lower()
        # Cleanly fall back to ibm_cloud when installed runtime version rejects ibm_quantum_platform
        if (
            isinstance(exc, (ValueError, TypeError))
            or "channel" in msg
            or "ibm_quantum_platform" in msg
            or "unexpected" in msg
        ):
            try:
                svc = service_cls(channel="ibm_cloud", **kwargs)
                return svc, "ibm_cloud"
            except Exception as fallback_exc:
                raise RuntimeError(
                    f"Failed to initialize QiskitRuntimeService on fallback channel 'ibm_cloud': "
                    f"{type(fallback_exc).__name__}"
                ) from None
        raise RuntimeError(
            f"Failed to initialize QiskitRuntimeService on channel 'ibm_quantum_platform': "
            f"{type(exc).__name__}"
        ) from None


# ---------------------------------------------------------------------------
# FakeBackend Resolution & Calibration Snapshot Extraction
# ---------------------------------------------------------------------------


def resolve_fake_backends() -> dict[str, Any]:
    """Resolve real Eagle r3 and Heron FakeBackends from qiskit_ibm_runtime.fake_provider."""
    from qiskit_ibm_runtime import fake_provider

    eagle_cls = getattr(fake_provider, "FakeSherbrooke", None) or getattr(
        fake_provider, "FakeBrisbane", None
    )
    heron_cls = getattr(fake_provider, "FakeFez", None) or getattr(
        fake_provider, "FakeTorino", None
    )
    if eagle_cls is None:
        raise RuntimeError("Neither FakeSherbrooke nor FakeBrisbane is available in qiskit_ibm_runtime.")
    if heron_cls is None:
        raise RuntimeError("Neither FakeFez nor FakeTorino is available in qiskit_ibm_runtime.")

    eagle = eagle_cls()
    heron = heron_cls()
    return {
        "eagle_r3": eagle,
        "heron": heron,
    }


def _infer_processor_family(backend_name: str, basis_gates: Sequence[str]) -> str:
    low = backend_name.lower()
    if "cz" in basis_gates or any(tok in low for tok in ("fez", "torino", "marrakesh", "heron")):
        return "Heron"
    if "ecr" in basis_gates or any(tok in low for tok in ("sherbrooke", "brisbane", "kyoto", "osaka", "eagle")):
        return "Eagle r3"
    return "unknown"


def _infer_native_2q_gate(target: Any, basis_gates: Sequence[str]) -> str:
    ops = set(basis_gates)
    if target is not None and hasattr(target, "operation_names"):
        ops |= set(target.operation_names)
    if "cz" in ops:
        return "cz"
    if "ecr" in ops:
        return "ecr"
    if "cx" in ops:
        return "cx"
    return "cz"


def _extract_rep_delay_s(backend: Any) -> tuple[float, str]:
    for attr in ("rep_delay", "default_rep_delay"):
        val = getattr(backend, attr, None)
        if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
            return float(val), f"backend.{attr}"
    cfg_fn = getattr(backend, "configuration", None)
    if callable(cfg_fn):
        try:
            cfg = cfg_fn()
            for attr in ("default_rep_delay", "rep_delay"):
                val = getattr(cfg, attr, None)
                if isinstance(val, (int, float)) and math.isfinite(val) and val > 0:
                    return float(val), f"configuration.{attr}"
            rng = getattr(cfg, "rep_delay_range", None)
            if isinstance(rng, (list, tuple)) and len(rng) >= 2:
                val = float(rng[1])
                if math.isfinite(val) and val > 0:
                    return min(val, DEFAULT_REP_DELAY_S), "configuration.rep_delay_range"
        except Exception:
            pass
    return float(DEFAULT_REP_DELAY_S), "default_250us"


def _safe_asymmetric_readout(props: Any, target: Any, phys_q: int) -> tuple[float, float, float]:
    """Return (readout_error, p_meas1_prep0, p_meas0_prep1) for physical qubit phys_q."""
    p10: float | None = None
    p01: float | None = None
    ro_err: float | None = None

    if props is not None:
        try:
            v10 = props.qubit_property(phys_q, "prob_meas1_prep0")
            if isinstance(v10, tuple):
                v10 = v10[0]
            if v10 is not None and math.isfinite(float(v10)):
                p10 = float(np.clip(float(v10), 0.0, 0.5))
        except Exception:
            pass
        try:
            v01 = props.qubit_property(phys_q, "prob_meas0_prep1")
            if isinstance(v01, tuple):
                v01 = v01[0]
            if v01 is not None and math.isfinite(float(v01)):
                p01 = float(np.clip(float(v01), 0.0, 0.5))
        except Exception:
            pass
        try:
            re = props.readout_error(phys_q)
            if re is not None and math.isfinite(float(re)):
                ro_err = float(np.clip(float(re), 0.0, 0.5))
        except Exception:
            pass

    if ro_err is None and target is not None and "measure" in target.operation_names:
        m_props = target["measure"].get((phys_q,))
        if m_props is not None and m_props.error is not None and math.isfinite(float(m_props.error)):
            ro_err = float(np.clip(float(m_props.error), 0.0, 0.5))

    if ro_err is None:
        if p10 is not None and p01 is not None:
            ro_err = 0.5 * (p10 + p01)
        else:
            ro_err = 0.015
    if p10 is None:
        p10 = ro_err
    if p01 is None:
        p01 = ro_err
    return float(ro_err), float(p10), float(p01)


def extract_backend_calibration_snapshot(
    backend: Any,
    *,
    source: str = "fake_backend",
) -> dict[str, Any]:
    """Extract credential-free calibration metadata & per-qubit/edge noise summary from a backend."""
    target = getattr(backend, "target", None)
    props_fn = getattr(backend, "properties", None)
    props = None
    if callable(props_fn):
        try:
            props = props_fn()
        except Exception:
            props = None

    backend_name = str(getattr(backend, "name", "unknown"))
    num_qubits = int(getattr(backend, "num_qubits", target.num_qubits if target is not None else 0))
    basis_gates = sorted(
        str(op)
        for op in (
            target.operation_names
            if target is not None and hasattr(target, "operation_names")
            else getattr(backend, "operation_names", [])
        )
    )
    two_q_gate = _infer_native_2q_gate(target, basis_gates)
    proc_family = _infer_processor_family(backend_name, basis_gates)
    dt_s = float(target.dt) if (target is not None and getattr(target, "dt", None)) else None
    rep_delay_s, rep_delay_source = _extract_rep_delay_s(backend)

    pending_jobs: int | None = None
    status_fn = getattr(backend, "status", None)
    if callable(status_fn):
        try:
            st = status_fn()
            pj = getattr(st, "pending_jobs", None)
            if pj is not None:
                pending_jobs = int(pj)
        except Exception:
            pending_jobs = None

    t1_list: list[float] = []
    t2_list: list[float] = []
    err1_list: list[float] = []
    ro_list: list[float] = []
    per_qubit: dict[str, dict[str, Any]] = {}

    for q in range(num_qubits):
        t1_s: float | None = None
        t2_s: float | None = None
        if target is not None and target.qubit_properties and q < len(target.qubit_properties):
            qp = target.qubit_properties[q]
            if qp is not None:
                if getattr(qp, "t1", None) and math.isfinite(float(qp.t1)) and float(qp.t1) > 0:
                    t1_s = float(qp.t1)
                if getattr(qp, "t2", None) and math.isfinite(float(qp.t2)) and float(qp.t2) > 0:
                    t2_s = float(qp.t2)
        if t1_s is None and props is not None:
            try:
                v = props.t1(q)
                if v and math.isfinite(float(v)) and float(v) > 0:
                    t1_s = float(v)
            except Exception:
                pass
        if t2_s is None and props is not None:
            try:
                v = props.t2(q)
                if v and math.isfinite(float(v)) and float(v) > 0:
                    t2_s = float(v)
            except Exception:
                pass
        if t1_s is not None and t2_s is not None:
            t2_s = min(t2_s, 2.0 * t1_s)

        if t1_s is not None:
            t1_list.append(t1_s * 1e6)
        if t2_s is not None:
            t2_list.append(t2_s * 1e6)

        gate1_info: dict[str, dict[str, float | None]] = {}
        for g1 in ("sx", "x", "id", "rz"):
            if target is not None and g1 in target.operation_names:
                ip = target[g1].get((q,))
                if ip is not None:
                    e1 = float(ip.error) if (ip.error is not None and math.isfinite(float(ip.error))) else 0.0
                    d1 = float(ip.duration) if (ip.duration is not None and math.isfinite(float(ip.duration))) else 0.0
                    gate1_info[g1] = {"error": e1, "duration_s": d1}
                    if g1 == "sx" and e1 >= 0.0:
                        err1_list.append(e1)

        ro_err, p10, p01 = _safe_asymmetric_readout(props, target, q)
        ro_list.append(ro_err)
        meas_dur = None
        if target is not None and "measure" in target.operation_names:
            mp = target["measure"].get((q,))
            if mp is not None and mp.duration is not None and math.isfinite(float(mp.duration)):
                meas_dur = float(mp.duration)

        per_qubit[str(q)] = {
            "t1_s": t1_s,
            "t2_s": t2_s,
            "readout_error": ro_err,
            "prob_meas1_prep0": p10,
            "prob_meas0_prep1": p01,
            "measure_duration_s": meas_dur,
            "gates_1q": gate1_info,
        }

    err2_list: list[float] = []
    per_edge_2q: dict[str, dict[str, float]] = {}
    if target is not None and two_q_gate in target.operation_names:
        for qargs in target.qargs_for_operation_name(two_q_gate):
            if len(qargs) != 2:
                continue
            ip = target[two_q_gate].get(qargs)
            if ip is None:
                continue
            e2 = float(ip.error) if (ip.error is not None and math.isfinite(float(ip.error))) else 0.01
            d2 = float(ip.duration) if (ip.duration is not None and math.isfinite(float(ip.duration))) else 100e-9
            err2_list.append(e2)
            per_edge_2q[f"{qargs[0]},{qargs[1]}"] = {"error": e2, "duration_s": d2}

    snapshot = {
        "backend_name": backend_name,
        "processor_family": proc_family,
        "num_qubits": num_qubits,
        "basis_gates": basis_gates,
        "two_qubit_gate": two_q_gate,
        "dt_ns": float(dt_s * 1e9) if dt_s is not None else None,
        "rep_delay_s": float(rep_delay_s),
        "rep_delay_us": float(rep_delay_s * 1e6),
        "rep_delay_source": rep_delay_source,
        "median_t1_us": float(np.median(t1_list)) if t1_list else None,
        "median_t2_us": float(np.median(t2_list)) if t2_list else None,
        "median_1q_error": float(np.median(err1_list)) if err1_list else None,
        "median_2q_error": float(np.median(err2_list)) if err2_list else None,
        "median_readout_error": float(np.median(ro_list)) if ro_list else None,
        "pending_jobs": pending_jobs,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": source,
        "per_qubit_calibration": per_qubit,
        "per_edge_2q_calibration": per_edge_2q,
    }
    return snapshot


def save_calibration_snapshot(snapshot: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(snapshot), indent=2) + "\n", encoding="utf-8")


def fetch_live_ibm_calibration_snapshot(
    *,
    backend_name: str = DEFAULT_BACKEND_NAME,
    output_dir: Path,
    dotenv_path: str | Path = ".env",
    allow_network: bool = True,
    service_factory: Callable[[], Any] | None = None,
) -> tuple[Any | None, dict[str, Any] | None]:
    """Fetch read-only live calibration snapshot of ibm_fez (0 QPU seconds), gracefully skipping if offline."""
    snap_path = output_dir / f"{backend_name}_calibration_snapshot.json"
    if not allow_network:
        if snap_path.is_file():
            try:
                loaded = json.loads(snap_path.read_text(encoding="utf-8"))
                return None, loaded
            except Exception:
                return None, None
        return None, None

    if service_factory is None and not has_ibm_credentials(dotenv_path):
        print(
            f"[{EXPERIMENT_NAME}] IBM credentials not found; skipping live '{backend_name}' snapshot "
            "and relying on calibrated FakeBackends."
        )
        return None, None

    try:
        if service_factory is not None:
            service = service_factory()
            channel_used = "custom_factory"
        else:
            service, channel_used = connect_ibm_runtime_service(dotenv_path=dotenv_path)
        backend = service.backend(backend_name)
        snapshot = extract_backend_calibration_snapshot(
            backend, source=f"live_ibm_runtime:{channel_used}"
        )
        save_calibration_snapshot(snapshot, snap_path)
        print(
            f"[{EXPERIMENT_NAME}] Saved live '{backend_name}' calibration snapshot "
            f"(num_qubits={snapshot['num_qubits']}, median_T2={snapshot['median_t2_us']:.1f} us, "
            f"median_2q_err={snapshot['median_2q_error']:.4f}, pending_jobs={snapshot['pending_jobs']})."
        )
        return backend, snapshot
    except Exception as exc:
        print(
            f"[{EXPERIMENT_NAME}] Live '{backend_name}' calibration snapshot unavailable "
            f"({type(exc).__name__}); falling back to built-in FakeBackends."
        )
        if snap_path.is_file():
            try:
                return None, json.loads(snap_path.read_text(encoding="utf-8"))
            except Exception:
                return None, None
        return None, None


# ---------------------------------------------------------------------------
# Optimal 8-Qubit Patch Selection & Hardware Transpilation
# ---------------------------------------------------------------------------


def _build_coupling_graph_from_backend(backend_or_snapshot: Any) -> tuple[int, str, dict[int, set[int]], dict[tuple[int, int], float], dict[int, dict[str, float]]]:
    """Extract undirected heavy-hex graph, edge 2q errors, and per-qubit quality stats."""
    if isinstance(backend_or_snapshot, dict):
        snap = backend_or_snapshot
    else:
        snap = extract_backend_calibration_snapshot(backend_or_snapshot, source="in_memory")

    n_qubits = int(snap["num_qubits"])
    two_q_gate = str(snap["two_qubit_gate"])
    adj: dict[int, set[int]] = {q: set() for q in range(n_qubits)}
    edge_err: dict[tuple[int, int], float] = {}
    for key, info in snap.get("per_edge_2q_calibration", {}).items():
        u_s, v_s = key.split(",")
        u, v = int(u_s), int(v_s)
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
        e = float(info.get("error", 0.01))
        if not math.isfinite(e) or e <= 0.0 or e >= 0.99:
            e = 0.05
        pair = (min(u, v), max(u, v))
        edge_err[pair] = min(edge_err.get(pair, e), e)

    q_stats: dict[int, dict[str, float]] = {}
    for q_str, qinfo in snap.get("per_qubit_calibration", {}).items():
        q = int(q_str)
        t1_us = float(qinfo["t1_s"]) * 1e6 if qinfo.get("t1_s") else 100.0
        t2_us = float(qinfo["t2_s"]) * 1e6 if qinfo.get("t2_s") else 80.0
        ro = float(qinfo.get("readout_error", 0.02))
        sx_info = qinfo.get("gates_1q", {}).get("sx", {})
        e1 = float(sx_info.get("error", 5e-4))
        q_stats[q] = {
            "t1_us": max(1.0, t1_us),
            "t2_us": max(1.0, t2_us),
            "readout_error": float(np.clip(ro, 0.0, 0.5)),
            "err_1q": float(np.clip(e1, 0.0, 0.5)),
        }
    return n_qubits, two_q_gate, adj, edge_err, q_stats


def _score_connected_patch(
    patch: Sequence[int],
    adj: dict[int, set[int]],
    edge_err: dict[tuple[int, int], float],
    q_stats: dict[int, dict[str, float]],
) -> dict[str, Any]:
    pset = set(patch)
    induced_edges: list[tuple[int, int]] = []
    e2_vals: list[float] = []
    for u in patch:
        for v in adj.get(u, ()):
            if v in pset and u < v:
                induced_edges.append((u, v))
                e2_vals.append(edge_err.get((u, v), 0.02))

    # Check whether the ordered patch forms a linear chain (ideal for zz_linear)
    chain_links = sum(
        1 for i in range(len(patch) - 1) if patch[i + 1] in adj.get(patch[i], ())
    )
    mean_t1 = float(np.mean([q_stats[q]["t1_us"] for q in patch]))
    mean_t2 = float(np.mean([q_stats[q]["t2_us"] for q in patch]))
    mean_ro = float(np.mean([q_stats[q]["readout_error"] for q in patch]))
    mean_e1 = float(np.mean([q_stats[q]["err_1q"] for q in patch]))
    mean_e2 = float(np.mean(e2_vals)) if e2_vals else 0.05

    # Composite calibration penalty (lower is better; strongly rewards linear chain + low 2q/readout error)
    chain_penalty = 0.015 * float((len(patch) - 1) - chain_links)
    score = mean_e2 + 0.5 * mean_ro + 5.0 * mean_e1 + (1.0 / max(10.0, mean_t2)) + chain_penalty
    return {
        "physical_qubits": [int(q) for q in patch],
        "induced_edges": [(int(u), int(v)) for u, v in sorted(induced_edges)],
        "is_linear_chain": bool(chain_links == len(patch) - 1),
        "mean_t1_us": mean_t1,
        "mean_t2_us": mean_t2,
        "mean_1q_error": mean_e1,
        "mean_2q_error": mean_e2,
        "mean_readout_error": mean_ro,
        "patch_score": float(score),
    }


def select_best_8qubit_patch(
    backend_or_snapshot: Any,
    *,
    num_qubits: int = NUM_QUBITS,
) -> dict[str, Any]:
    """Select the lowest-error connected 8-qubit physical patch on the heavy-hex topology."""
    n_total, _two_q, adj, edge_err, q_stats = _build_coupling_graph_from_backend(backend_or_snapshot)
    if n_total < num_qubits:
        raise ValueError(f"Backend has only {n_total} qubits, need {num_qubits}.")

    candidates: list[list[int]] = []
    seen_sets: set[tuple[int, ...]] = set()

    def _node_cost(q: int) -> float:
        st = q_stats.get(q, {"readout_error": 0.05, "err_1q": 0.005, "t2_us": 50.0})
        return st["readout_error"] + 5.0 * st["err_1q"] + 1.0 / max(10.0, st["t2_us"])

    # 1. Greedy best-chain growth from every physical qubit (gives optimal linear chains on heavy-hex)
    for start in range(n_total):
        if not adj.get(start):
            continue
        chain = [start]
        visited = {start}
        while len(chain) < num_qubits:
            tail = chain[-1]
            nbrs = [v for v in adj[tail] if v not in visited]
            if not nbrs:
                break
            best_v = min(
                nbrs,
                key=lambda v: edge_err.get((min(tail, v), max(tail, v)), 0.05) + 0.5 * _node_cost(v),
            )
            chain.append(best_v)
            visited.add(best_v)
        if len(chain) == num_qubits:
            key = tuple(sorted(chain))
            if key not in seen_sets:
                seen_sets.add(key)
                candidates.append(chain)

    # 2. Fallback greedy connected-tree growth if heavy-hex had faulty edges breaking length-8 chains
    if not candidates:
        for start in range(n_total):
            patch = [start]
            visited = {start}
            while len(patch) < num_qubits:
                frontier: list[tuple[float, int]] = []
                for u in patch:
                    for v in adj.get(u, ()):
                        if v not in visited:
                            cost = edge_err.get((min(u, v), max(u, v)), 0.05) + 0.5 * _node_cost(v)
                            frontier.append((cost, v))
                if not frontier:
                    break
                _, best_v = min(frontier, key=lambda item: item[0])
                patch.append(best_v)
                visited.add(best_v)
            if len(patch) == num_qubits:
                key = tuple(sorted(patch))
                if key not in seen_sets:
                    seen_sets.add(key)
                    candidates.append(patch)

    if not candidates:
        # Degenerate graph fallback (e.g., synthetic mock backend)
        candidates.append(list(range(num_qubits)))

    scored = [_score_connected_patch(cand, adj, edge_err, q_stats) for cand in candidates]
    best = min(scored, key=lambda d: (d["patch_score"], d["physical_qubits"]))
    return best


def build_induced_8qubit_target(
    backend_or_snapshot: Any,
    physical_qubits: Sequence[int],
) -> Target:
    """Build an exact 8-qubit Qiskit Target restricted to the selected physical qubits."""
    from qiskit.circuit.library import CXGate, CZGate, ECRGate, IGate, RZGate, SXGate, XGate
    from qiskit.circuit.measure import Measure
    from qiskit.circuit.reset import Reset
    from qiskit.transpiler import QubitProperties

    if isinstance(backend_or_snapshot, dict):
        snap = backend_or_snapshot
        src_target = None
    else:
        snap = extract_backend_calibration_snapshot(backend_or_snapshot, source="in_memory")
        src_target = getattr(backend_or_snapshot, "target", None)

    n = len(physical_qubits)
    phys_to_local = {int(p): i for i, p in enumerate(physical_qubits)}
    dt_s = float(snap["dt_ns"]) * 1e-9 if snap.get("dt_ns") else (src_target.dt if src_target else 4e-9)

    qprops: list[QubitProperties] = []
    for p in physical_qubits:
        qi = snap["per_qubit_calibration"].get(str(p), {})
        t1 = qi.get("t1_s") or 100e-6
        t2 = min(qi.get("t2_s") or 80e-6, 2.0 * t1)
        qprops.append(QubitProperties(t1=float(t1), t2=float(t2)))

    sub_target = Target(num_qubits=n, dt=dt_s, qubit_properties=qprops)

    gate_map_1q = {
        "rz": RZGate(Parameter("theta")),
        "sx": SXGate(),
        "x": XGate(),
        "id": IGate(),
    }
    for gname, gate_obj in gate_map_1q.items():
        if gname not in snap.get("basis_gates", []) and gname not in ("rz", "sx", "x"):
            continue
        props_dict: dict[tuple[int, ...], InstructionProperties] = {}
        for p, loc in phys_to_local.items():
            ginfo = snap["per_qubit_calibration"].get(str(p), {}).get("gates_1q", {}).get(gname, {})
            dur = float(ginfo.get("duration_s", 0.0 if gname == "rz" else 32e-9))
            err = float(ginfo.get("error", 0.0 if gname == "rz" else 3e-4))
            props_dict[(loc,)] = InstructionProperties(duration=dur, error=err)
        sub_target.add_instruction(gate_obj, props_dict)

    two_q = str(snap["two_qubit_gate"])
    two_q_obj = {"cz": CZGate(), "ecr": ECRGate(), "cx": CXGate()}.get(two_q, CZGate())
    two_q_props: dict[tuple[int, ...], InstructionProperties] = {}
    for key, info in snap.get("per_edge_2q_calibration", {}).items():
        u_s, v_s = key.split(",")
        u, v = int(u_s), int(v_s)
        if u in phys_to_local and v in phys_to_local:
            two_q_props[(phys_to_local[u], phys_to_local[v])] = InstructionProperties(
                duration=float(info.get("duration_s", 100e-9)),
                error=float(info.get("error", 0.008)),
            )
    if two_q_props:
        sub_target.add_instruction(two_q_obj, two_q_props)

    meas_props: dict[tuple[int, ...], InstructionProperties] = {}
    reset_props: dict[tuple[int, ...], InstructionProperties] = {}
    for p, loc in phys_to_local.items():
        qi = snap["per_qubit_calibration"].get(str(p), {})
        mdur = float(qi.get("measure_duration_s") or 1.2e-6)
        merr = float(qi.get("readout_error") or 0.015)
        meas_props[(loc,)] = InstructionProperties(duration=mdur, error=merr)
        reset_props[(loc,)] = InstructionProperties(duration=mdur, error=merr)
    sub_target.add_instruction(Measure(), meas_props)
    sub_target.add_instruction(Reset(), reset_props)
    return sub_target


def lift_compact_circuit_to_isa(
    compact_qc: QuantumCircuit,
    *,
    backend_num_qubits: int,
    physical_qubits: Sequence[int],
) -> QuantumCircuit:
    """Embed a compact 8-qubit native circuit onto physical_qubits inside a full-width ISA circuit."""
    isa = QuantumCircuit(int(backend_num_qubits), compact_qc.num_clbits)
    isa.global_phase = compact_qc.global_phase
    for inst in compact_qc.data:
        mapped_q = [isa.qubits[int(physical_qubits[compact_qc.find_bit(q).index])] for q in inst.qubits]
        mapped_c = [isa.clbits[compact_qc.find_bit(c).index] for c in inst.clbits]
        isa.append(inst.operation, mapped_q, mapped_c)
    return isa


def transpile_circuit_for_hardware_patch(
    qc: QuantumCircuit,
    backend_or_snapshot: Any,
    patch_info: dict[str, Any],
    *,
    optimization_level: int = HARDWARE_TRANSPILER_OPT_LEVEL,
    seed_transpiler: int = HARDWARE_TRANSPILER_SEED,
) -> tuple[QuantumCircuit, QuantumCircuit, list[int]]:
    """Transpile qc strictly onto the selected 8-qubit physical patch, returning (isa_qc, compact_qc, active_phys)."""
    physical_qubits = [int(p) for p in patch_info["physical_qubits"]]
    if isinstance(backend_or_snapshot, dict):
        backend_num_qubits = int(backend_or_snapshot["num_qubits"])
        sub_target = build_induced_8qubit_target(backend_or_snapshot, physical_qubits)
        compact_qc = transpile(
            qc,
            target=sub_target,
            optimization_level=int(optimization_level),
            seed_transpiler=int(seed_transpiler),
        )
        isa_qc = lift_compact_circuit_to_isa(
            compact_qc,
            backend_num_qubits=backend_num_qubits,
            physical_qubits=physical_qubits,
        )
        return isa_qc, compact_qc, physical_qubits

    backend = backend_or_snapshot
    backend_num_qubits = int(backend.num_qubits)
    # First try native backend transpilation anchored to the optimal patch
    try:
        tqc = transpile(
            qc,
            backend=backend,
            initial_layout=physical_qubits,
            optimization_level=int(optimization_level),
            seed_transpiler=int(seed_transpiler),
        )
        used = sorted(
            {
                tqc.find_bit(q).index
                for inst in tqc.data
                if inst.operation.name not in ("barrier", "delay")
                for q in inst.qubits
            }
        )
    except Exception:
        tqc = None
        used = []

    if tqc is not None and len(used) <= len(physical_qubits) and set(used).issubset(set(physical_qubits)):
        compact_qc, _, _ = compact_transpiled_circuit_and_noise_model(
            tqc, backend, physical_qubits, include_noise=False
        )
        return tqc, compact_qc, physical_qubits

    # If Sabre routed outside the 8-qubit patch, transpile strictly on the induced 8-qubit Target and lift
    sub_target = build_induced_8qubit_target(backend, physical_qubits)
    compact_qc = transpile(
        qc,
        target=sub_target,
        optimization_level=int(optimization_level),
        seed_transpiler=int(seed_transpiler),
    )
    isa_qc = lift_compact_circuit_to_isa(
        compact_qc,
        backend_num_qubits=backend_num_qubits,
        physical_qubits=physical_qubits,
    )
    return isa_qc, compact_qc, physical_qubits


def estimate_circuit_duration_us(
    compact_qc: QuantumCircuit,
    backend_or_snapshot: Any,
    physical_qubits: Sequence[int],
) -> float:
    """Compute critical-path circuit duration in microseconds using exact backend gate durations."""
    if isinstance(backend_or_snapshot, dict):
        snap = backend_or_snapshot
    else:
        snap = extract_backend_calibration_snapshot(backend_or_snapshot, source="in_memory")

    dt_s = float(snap["dt_ns"]) * 1e-9 if snap.get("dt_ns") else 4e-9
    per_q = snap.get("per_qubit_calibration", {})
    per_e = snap.get("per_edge_2q_calibration", {})
    two_q_name = str(snap.get("two_qubit_gate", "cz"))

    qubit_time_s = [0.0] * compact_qc.num_qubits
    for inst in compact_qc.data:
        name = inst.operation.name
        q_idx = [compact_qc.find_bit(q).index for q in inst.qubits]
        if name == "barrier":
            if q_idx:
                t_sync = max(qubit_time_s[q] for q in q_idx)
                for q in q_idx:
                    qubit_time_s[q] = t_sync
            continue
        if name == "delay":
            q = q_idx[0]
            dur_val = float(inst.operation.duration)
            unit = getattr(inst.operation, "unit", "dt")
            if unit == "dt":
                dur_s = dur_val * dt_s
            elif unit == "ns":
                dur_s = dur_val * 1e-9
            elif unit == "us":
                dur_s = dur_val * 1e-6
            elif unit == "ms":
                dur_s = dur_val * 1e-3
            else:
                dur_s = dur_val
            qubit_time_s[q] += max(0.0, dur_s)
            continue

        if len(q_idx) == 1:
            q = q_idx[0]
            pq = int(physical_qubits[q])
            if name == "measure":
                dur_s = float(per_q.get(str(pq), {}).get("measure_duration_s") or 1.2e-6)
            elif name == "rz":
                dur_s = 0.0
            else:
                ginfo = per_q.get(str(pq), {}).get("gates_1q", {}).get(name, {})
                dur_s = float(ginfo.get("duration_s", 32e-9))
            qubit_time_s[q] += max(0.0, dur_s)
        elif len(q_idx) == 2:
            q0, q1 = q_idx
            p0, p1 = int(physical_qubits[q0]), int(physical_qubits[q1])
            einfo = per_e.get(f"{p0},{p1}") or per_e.get(f"{p1},{p0}") or {}
            default_2q = 533e-9 if two_q_name == "ecr" else 84e-9
            dur_s = float(einfo.get("duration_s", default_2q))
            t_start = max(qubit_time_s[q0], qubit_time_s[q1])
            qubit_time_s[q0] = t_start + max(0.0, dur_s)
            qubit_time_s[q1] = t_start + max(0.0, dur_s)

    return float(max(qubit_time_s) * 1e6) if qubit_time_s else 0.0


# ---------------------------------------------------------------------------
# Critical 8-Qubit Subgraph Compaction for Calibrated Aer Simulation
# ---------------------------------------------------------------------------


def _residual_depol_param(target_error: float, thermal_chan: Any, num_qubits: int) -> float:
    """Compute exact residual depolarizing rate so thermal + depol matches backend gate error."""
    d = float(1 << num_qubits)
    e_target = float(np.clip(target_error, 0.0, (d - 1.0) / d - 1e-9))
    f_target = 1.0 - e_target
    f_th = float(average_gate_fidelity(thermal_chan))
    if f_th <= f_target + 1e-12:
        return 0.0
    denom = d * f_th - 1.0
    if denom <= 1e-12:
        return 0.0
    p_dep = (d * (f_th - f_target)) / denom
    return float(np.clip(p_dep, 0.0, 1.0 - 1e-9))


def compact_transpiled_circuit_and_noise_model(
    transpiled_qc: QuantumCircuit,
    backend_target_or_props: Any,
    active_physical_qubits: Sequence[int],
    *,
    include_noise: bool = True,
) -> tuple[QuantumCircuit, NoiseModel, dict[str, Any]]:
    """Remap a full-chip transpiled circuit onto a compact 8-qubit circuit + exact 8-qubit NoiseModel.

    Never simulates 127- or 156-qubit circuits: extracts per-qubit T1/T2, 1q/2q gate errors,
    and asymmetric 2x2 readout confusion matrices strictly for active_physical_qubits.
    """
    active = [int(p) for p in active_physical_qubits]
    n_active = len(active)
    if n_active == 0:
        raise ValueError("active_physical_qubits must be non-empty.")
    if len(set(active)) != n_active:
        raise ValueError(f"Duplicate indices in active_physical_qubits: {active}")

    phys_to_compact = {p: idx for idx, p in enumerate(active)}
    compact_qc = QuantumCircuit(n_active, transpiled_qc.num_clbits)
    compact_qc.global_phase = transpiled_qc.global_phase

    clbit_to_compact_qubit: dict[int, int] = {}
    for inst in transpiled_qc.data:
        op = inst.operation
        q_indices = [transpiled_qc.find_bit(q).index for q in inst.qubits]
        c_indices = [transpiled_qc.find_bit(c).index for c in inst.clbits]

        if op.name == "delay":
            if q_indices and q_indices[0] in phys_to_compact:
                compact_qc.append(op, [compact_qc.qubits[phys_to_compact[q_indices[0]]]], [])
            continue
        if op.name == "barrier":
            mapped_q = [compact_qc.qubits[phys_to_compact[q]] for q in q_indices if q in phys_to_compact]
            if mapped_q:
                compact_qc.barrier(*mapped_q)
            continue

        for q in q_indices:
            if q not in phys_to_compact:
                raise ValueError(
                    f"Gate '{op.name}' touches physical qubit {q} outside active_physical_qubits={active}."
                )
        mapped_q = [compact_qc.qubits[phys_to_compact[q]] for q in q_indices]
        mapped_c = [compact_qc.clbits[c] for c in c_indices]
        if op.name == "measure" and len(q_indices) == 1 and len(c_indices) == 1:
            clbit_to_compact_qubit[c_indices[0]] = phys_to_compact[q_indices[0]]
        compact_qc.append(op, mapped_q, mapped_c)

    # Default identity clbit mapping if circuit has no measurements
    clbit_order = [clbit_to_compact_qubit.get(c, c) for c in range(n_active)]

    noise_model = NoiseModel()
    readout_matrices = np.repeat(np.eye(2, dtype=np.float64)[None, :, :], n_active, axis=0)
    gate_error_lookup: dict[tuple[str, tuple[int, ...]], Any] = {}
    t1_compact: list[float] = []
    t2_compact: list[float] = []

    if include_noise and backend_target_or_props is not None:
        if isinstance(backend_target_or_props, dict):
            snap = backend_target_or_props
        elif isinstance(backend_target_or_props, Target):
            # Build lightweight snapshot view from Target
            snap = _snapshot_from_target(backend_target_or_props)
        else:
            snap = extract_backend_calibration_snapshot(backend_target_or_props, source="compaction")

        per_q = snap.get("per_qubit_calibration", {})
        per_e = snap.get("per_edge_2q_calibration", {})
        two_q_name = str(snap.get("two_qubit_gate", "cz"))

        # 1. Per-qubit T1/T2, 1q gate errors, and asymmetric 2x2 readout confusion
        for c_q, p_q in enumerate(active):
            qinfo = per_q.get(str(p_q), {})
            t1_s = float(qinfo.get("t1_s") or 100e-6)
            t2_s = min(float(qinfo.get("t2_s") or 80e-6), 2.0 * t1_s)
            t1_compact.append(t1_s)
            t2_compact.append(t2_s)

            for g1 in ("sx", "x", "id"):
                ginfo = qinfo.get("gates_1q", {}).get(g1)
                if ginfo is None:
                    continue
                err = float(ginfo.get("error") or 0.0)
                dur = float(ginfo.get("duration_s") or 32e-9)
                th = thermal_relaxation_error(t1_s, t2_s, max(0.0, dur))
                p_dep = _residual_depol_param(err, th, num_qubits=1)
                qerr = th.compose(depolarizing_error(p_dep, 1)) if p_dep > 0.0 else th
                noise_model.add_quantum_error(qerr, [g1], [c_q])
                gate_error_lookup[(g1, (c_q,))] = qerr

            p10 = float(np.clip(qinfo.get("prob_meas1_prep0", qinfo.get("readout_error", 0.015)), 0.0, 0.5))
            p01 = float(np.clip(qinfo.get("prob_meas0_prep1", qinfo.get("readout_error", 0.015)), 0.0, 0.5))
            ro_mat = np.array([[1.0 - p10, p10], [p01, 1.0 - p01]], dtype=np.float64)
            readout_matrices[c_q] = ro_mat
            noise_model.add_readout_error(ReadoutError(ro_mat), [c_q])

        # 2. Active 2-qubit gate errors on edges inside active_physical_qubits
        for key, einfo in per_e.items():
            u_s, v_s = key.split(",")
            u, v = int(u_s), int(v_s)
            if u not in phys_to_compact or v not in phys_to_compact:
                continue
            cu, cv = phys_to_compact[u], phys_to_compact[v]
            e2 = float(einfo.get("error") or 0.008)
            d2 = float(einfo.get("duration_s") or (533e-9 if two_q_name == "ecr" else 84e-9))
            # Qiskit tensor order for qargs=[cu, cv] is thermal(cv) tensor thermal(cu)
            th_u = thermal_relaxation_error(t1_compact[cu], t2_compact[cu], max(0.0, d2))
            th_v = thermal_relaxation_error(t1_compact[cv], t2_compact[cv], max(0.0, d2))
            th_2q = th_v.tensor(th_u)
            p_dep2 = _residual_depol_param(e2, th_2q, num_qubits=2)
            qerr2 = th_2q.compose(depolarizing_error(p_dep2, 2)) if p_dep2 > 0.0 else th_2q
            noise_model.add_quantum_error(qerr2, [two_q_name], [cu, cv])
            gate_error_lookup[(two_q_name, (cu, cv))] = qerr2

    meta = {
        "active_physical_qubits": active,
        "phys_to_compact": phys_to_compact,
        "clbit_to_compact_qubit": clbit_order,
        "readout_matrices": readout_matrices,
        "gate_error_lookup": gate_error_lookup,
        "include_noise": bool(include_noise),
    }
    return compact_qc, noise_model, meta


def _snapshot_from_target(target: Target) -> dict[str, Any]:
    """Build calibration snapshot dictionary directly from a Qiskit Target."""
    basis = sorted(str(op) for op in target.operation_names)
    two_q = _infer_native_2q_gate(target, basis)
    per_qubit: dict[str, dict[str, Any]] = {}
    for q in range(target.num_qubits):
        t1_s = 100e-6
        t2_s = 80e-6
        if target.qubit_properties and q < len(target.qubit_properties) and target.qubit_properties[q]:
            qp = target.qubit_properties[q]
            if qp.t1:
                t1_s = float(qp.t1)
            if qp.t2:
                t2_s = min(float(qp.t2), 2.0 * t1_s)
        gates_1q: dict[str, dict[str, float]] = {}
        for g1 in ("sx", "x", "id", "rz"):
            if g1 in target.operation_names:
                ip = target[g1].get((q,))
                if ip is not None:
                    gates_1q[g1] = {
                        "error": float(ip.error or 0.0),
                        "duration_s": float(ip.duration or 0.0),
                    }
        ro = 0.015
        mdur = 1.2e-6
        if "measure" in target.operation_names:
            mp = target["measure"].get((q,))
            if mp is not None:
                if mp.error is not None:
                    ro = float(mp.error)
                if mp.duration is not None:
                    mdur = float(mp.duration)
        per_qubit[str(q)] = {
            "t1_s": t1_s,
            "t2_s": t2_s,
            "readout_error": ro,
            "prob_meas1_prep0": ro,
            "prob_meas0_prep1": ro,
            "measure_duration_s": mdur,
            "gates_1q": gates_1q,
        }
    per_edge: dict[str, dict[str, float]] = {}
    if two_q in target.operation_names:
        for qargs in target.qargs_for_operation_name(two_q):
            if len(qargs) == 2:
                ip = target[two_q].get(qargs)
                if ip is not None:
                    per_edge[f"{qargs[0]},{qargs[1]}"] = {
                        "error": float(ip.error or 0.008),
                        "duration_s": float(ip.duration or 100e-9),
                    }
    return {
        "backend_name": "target",
        "num_qubits": int(target.num_qubits),
        "basis_gates": basis,
        "two_qubit_gate": two_q,
        "dt_ns": float(target.dt) * 1e9 if target.dt else None,
        "per_qubit_calibration": per_qubit,
        "per_edge_2q_calibration": per_edge,
    }


# ---------------------------------------------------------------------------
# Exact Probability Extraction, Readout Confusion, Shot Sampling & PSD
# ---------------------------------------------------------------------------


def apply_asymmetric_readout_to_probs(
    probs: np.ndarray,
    readout_matrices: np.ndarray,
) -> np.ndarray:
    """Apply exact tensor product of per-qubit 2x2 readout confusion matrices to (N, 2**n) probs.

    readout_matrices[q] has shape (2, 2) with entry [prep, meas] = P(meas | prep).
    Probabilities use Qiskit little-endian order: qubit q is bit (idx >> q) & 1.
    """
    arr = np.asarray(probs, dtype=np.float64)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    n_samples, dim = arr.shape
    n_qubits = int(round(math.log2(dim)))
    tensor = arr.reshape((n_samples,) + (2,) * n_qubits)
    for q in range(n_qubits):
        # Qiskit little-endian: qubit q sits at axis (n_qubits - q)
        axis = n_qubits - q
        mat = readout_matrices[q]
        tensor = np.tensordot(tensor, mat, axes=([axis], [0]))
        tensor = np.moveaxis(tensor, -1, axis)
    out = np.clip(tensor.reshape(n_samples, dim), 0.0, 1.0)
    row_sums = out.sum(axis=1, keepdims=True)
    out = np.divide(out, np.where(row_sums > 0.0, row_sums, 1.0))
    return out[0] if squeeze else out


def reorder_probs_to_classical_bits(
    probs: np.ndarray,
    clbit_to_compact_qubit: Sequence[int],
) -> np.ndarray:
    """Permute probability tensor from compact physical qubit order to classical register bit order."""
    n_qubits = len(clbit_to_compact_qubit)
    if list(clbit_to_compact_qubit) == list(range(n_qubits)):
        return np.asarray(probs, dtype=np.float64)
    arr = np.asarray(probs, dtype=np.float64)
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    n_samples, dim = arr.shape
    tensor = arr.reshape((n_samples,) + (2,) * n_qubits)
    # Output axis (n_qubits - c) must hold compact qubit clbit_to_compact_qubit[c]
    # Compact qubit q is currently at input axis (n_qubits - q).
    perm = [0] + [n_qubits - int(clbit_to_compact_qubit[c]) for c in range(n_qubits - 1, -1, -1)]
    out = np.transpose(tensor, axes=perm).reshape(n_samples, dim)
    return out[0] if squeeze else out


def _pauli_z_sign_matrix(num_qubits: int = NUM_QUBITS) -> np.ndarray:
    """Return (num_qubits, 2**num_qubits) sign matrix (+1 for bit 0, -1 for bit 1)."""
    dim = 1 << num_qubits
    indices = np.arange(dim, dtype=np.int64)
    signs = np.empty((num_qubits, dim), dtype=np.float64)
    for q in range(num_qubits):
        bits = (indices >> q) & 1
        signs[q] = 1.0 - 2.0 * bits
    return signs


def pauli_expectations_from_probs(probs: np.ndarray, *, num_qubits: int = NUM_QUBITS) -> np.ndarray:
    """Compute exact single-qubit Z-basis expectations from (N, 2**n) probability vectors."""
    arr = np.asarray(probs, dtype=np.float64)
    signs = _pauli_z_sign_matrix(num_qubits)
    if arr.ndim == 1:
        return arr @ signs.T
    return arr @ signs.T


def pauli_expectations_from_bitstring_counts(
    counts: dict[str, int],
    *,
    num_qubits: int = NUM_QUBITS,
) -> np.ndarray:
    """Compute single-qubit expectations from a Qiskit bitstring counts dict (little-endian)."""
    total = float(sum(counts.values()))
    if total <= 0.0:
        return np.zeros(num_qubits, dtype=np.float64)
    exp_vals = np.zeros(num_qubits, dtype=np.float64)
    for bitstr, cnt in counts.items():
        clean = bitstr.replace(" ", "")
        if len(clean) < num_qubits:
            clean = clean.zfill(num_qubits)
        w = float(cnt) / total
        for q in range(num_qubits):
            ch = clean[-(q + 1)]
            exp_vals[q] += w if ch == "0" else -w
    return exp_vals


def p0_from_bitstring_counts(counts: dict[str, int], *, num_qubits: int = NUM_QUBITS) -> float:
    """Compute empirical P(0^n) from a Qiskit bitstring counts dict."""
    total = float(sum(counts.values()))
    if total <= 0.0:
        return 0.0
    zero_key = "0" * num_qubits
    c0 = 0
    for bitstr, cnt in counts.items():
        clean = bitstr.replace(" ", "").zfill(num_qubits)
        if clean[-num_qubits:] == zero_key:
            c0 += int(cnt)
    return float(c0) / total


def sample_pqk_bloch_from_basis_probs(
    probs_x: np.ndarray,
    probs_y: np.ndarray,
    probs_z: np.ndarray,
    *,
    shots: int | None,
    seed: int = 42,
    num_qubits: int = NUM_QUBITS,
) -> np.ndarray:
    """Reconstruct (N, 3*n) Bloch vectors from calibrated X/Y/Z probability vectors at shot budget S."""
    n_samples = probs_z.shape[0]
    signs = _pauli_z_sign_matrix(num_qubits)
    if shots is None:
        ex = probs_x @ signs.T
        ey = probs_y @ signs.T
        ez = probs_z @ signs.T
    else:
        s_int = int(shots)
        if s_int < 1:
            raise ValueError(f"shots must be >= 1 or None, got {shots}.")
        rng = np.random.default_rng(int(seed))
        ex = np.empty((n_samples, num_qubits), dtype=np.float64)
        ey = np.empty((n_samples, num_qubits), dtype=np.float64)
        ez = np.empty((n_samples, num_qubits), dtype=np.float64)
        for basis_probs, target_arr in ((probs_x, ex), (probs_y, ey), (probs_z, ez)):
            for i in range(n_samples):
                p = np.clip(basis_probs[i], 0.0, 1.0)
                ps = float(p.sum())
                p = p / ps if ps > 0.0 else np.full_like(p, 1.0 / len(p))
                counts = rng.multinomial(s_int, p)
                target_arr[i] = (counts / float(s_int)) @ signs.T

    bloch = np.empty((n_samples, 3 * num_qubits), dtype=np.float64)
    for q in range(num_qubits):
        bloch[:, 3 * q] = ex[:, q]
        bloch[:, 3 * q + 1] = ey[:, q]
        bloch[:, 3 * q + 2] = ez[:, q]
    return bloch


def sample_fqk_grams_from_exact_p0(
    K_train_exact: np.ndarray,
    K_test_exact: np.ndarray | None,
    *,
    shots: int | None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Sample finite-shot FQK compute-uncompute Gram matrices via exact binomial shot draws."""
    if shots is None:
        K_tr = 0.5 * (K_train_exact + K_train_exact.T)
        K_te = K_test_exact.copy() if K_test_exact is not None else None
        return K_tr, K_te

    s_int = int(shots)
    rng = np.random.default_rng(int(seed))
    n_tr = K_train_exact.shape[0]
    K_tr = np.empty((n_tr, n_tr), dtype=np.float64)
    iu, ju = np.triu_indices(n_tr)
    p_upper = np.clip(K_train_exact[iu, ju], 0.0, 1.0)
    sampled_upper = rng.binomial(s_int, p_upper) / float(s_int)
    K_tr[iu, ju] = sampled_upper
    K_tr[ju, iu] = sampled_upper

    K_te = None
    if K_test_exact is not None:
        p_te = np.clip(K_test_exact, 0.0, 1.0)
        K_te = rng.binomial(s_int, p_te) / float(s_int)
    return K_tr, K_te


def project_kernel_to_psd(K_raw: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Symmetrize and clip negative eigenvalues of a finite-shot / noisy FQK Gram matrix."""
    K_sym = 0.5 * (np.asarray(K_raw, dtype=np.float64) + np.asarray(K_raw, dtype=np.float64).T)
    eigvals, eigvecs = np.linalg.eigh(K_sym)
    min_eig_before = float(np.min(eigvals))
    clipped = np.maximum(eigvals, 0.0)
    K_psd = (eigvecs * clipped) @ eigvecs.T
    K_psd = 0.5 * (K_psd + K_psd.T)
    fro_diff = float(np.linalg.norm(K_psd - K_sym, ord="fro"))
    fro_raw = float(np.linalg.norm(K_sym, ord="fro"))
    return K_psd, {
        "min_eig_before_psd": min_eig_before,
        "min_eig_after_psd": float(np.min(clipped)),
        "n_negative_eigs": int(np.sum(eigvals < -1e-12)),
        "psd_distortion_fro": fro_diff,
        "psd_distortion_rel": float(fro_diff / max(1e-15, fro_raw)),
    }


# ---------------------------------------------------------------------------
# Calibrated 8-Qubit Aer Simulation (PQK 3-Basis & FQK Compute-Uncompute)
# ---------------------------------------------------------------------------


def _bind_circuit_to_vector(qc: QuantumCircuit, vec: ParameterVector) -> QuantumCircuit:
    """Bind feature-map parameters in canonical order to a fresh ParameterVector."""
    param_to_idx = resolve_circuit_parameter_indices(qc, num_features=len(vec))
    mapping = {p: vec[idx] for p, idx in param_to_idx.items()}
    return qc.assign_parameters(mapping, inplace=False)


def build_pqk_basis_circuits(
    qc: QuantumCircuit,
    *,
    num_qubits: int = NUM_QUBITS,
) -> dict[str, QuantumCircuit]:
    """Build logical Z, X (H), and Y (Sdg+H) basis measurement circuits for PQK."""
    x_vec = ParameterVector("x", num_qubits)
    base = _bind_circuit_to_vector(qc, x_vec)

    out: dict[str, QuantumCircuit] = {}
    for basis in ("Z", "X", "Y"):
        c = QuantumCircuit(num_qubits, num_qubits)
        c.compose(base, inplace=True)
        if basis == "X":
            for q in range(num_qubits):
                c.h(q)
        elif basis == "Y":
            for q in range(num_qubits):
                c.sdg(q)
                c.h(q)
        c.measure(range(num_qubits), range(num_qubits))
        out[basis] = c
    return out


def build_fqk_compute_uncompute_circuit(
    qc: QuantumCircuit,
    *,
    num_qubits: int = NUM_QUBITS,
) -> QuantumCircuit:
    """Build parametric compute-uncompute circuit U(a) | barrier | U^dagger(b) + measure."""
    a_vec = ParameterVector("a", num_qubits)
    b_vec = ParameterVector("b", num_qubits)
    u_a = _bind_circuit_to_vector(qc, a_vec)
    u_b_dag = _bind_circuit_to_vector(qc, b_vec).inverse()

    cu = QuantumCircuit(num_qubits, num_qubits)
    cu.compose(u_a, inplace=True)
    cu.barrier()
    cu.compose(u_b_dag, inplace=True)
    cu.measure(range(num_qubits), range(num_qubits))
    return cu


def _prepare_aer_probability_circuit(compact_qc: QuantumCircuit) -> QuantumCircuit:
    """Replace final measurements with save_probabilities() for exact Aer density-matrix output."""
    sim_qc = QuantumCircuit(compact_qc.num_qubits)
    sim_qc.global_phase = compact_qc.global_phase
    for inst in compact_qc.data:
        if inst.operation.name == "measure":
            continue
        q_idx = [compact_qc.find_bit(q).index for q in inst.qubits]
        sim_qc.append(inst.operation, [sim_qc.qubits[i] for i in q_idx])
    sim_qc.save_probabilities()
    return sim_qc


def _build_parameter_binds_dict(
    qc: QuantumCircuit,
    X: np.ndarray,
    *,
    prefix: str | None = None,
) -> list[dict[Parameter, list[float]]]:
    """Construct Qiskit Aer parameter_binds list for vectorized batch execution."""
    params = list(qc.parameters)
    if not params:
        return []
    if prefix is None:
        param_to_idx = resolve_circuit_parameter_indices(qc, num_features=X.shape[1])
        return [{p: X[:, idx].tolist() for p, idx in param_to_idx.items()}]
    bind: dict[Parameter, list[float]] = {}
    for p in params:
        name = p.name
        if "[" in name and "]" in name:
            idx = int(name.split("[")[1].split("]")[0])
        else:
            digits = "".join(ch for ch in name if ch.isdigit())
            idx = int(digits) if digits else 0
        if name.startswith(prefix):
            bind[p] = X[:, idx].tolist()
    return [bind]


def simulate_compact_circuit_probabilities(
    compact_qc: QuantumCircuit,
    noise_model: NoiseModel,
    meta: dict[str, Any],
    X: np.ndarray,
    *,
    batch_size: int = 128,
) -> np.ndarray:
    """Run exact 8-qubit AerSimulator(method='density_matrix') + asymmetric readout confusion."""
    X_arr = np.asarray(X, dtype=np.float64)
    n_samples = X_arr.shape[0]
    dim = 1 << compact_qc.num_qubits
    sim_qc = _prepare_aer_probability_circuit(compact_qc)
    sim = AerSimulator(
        method="density_matrix",
        noise_model=noise_model if meta.get("include_noise", True) else None,
        max_parallel_threads=1,
    )

    out_probs = np.empty((n_samples, dim), dtype=np.float64)
    has_params = len(sim_qc.parameters) > 0
    if not has_params:
        res = sim.run(sim_qc).result()
        p0 = np.asarray(res.data(0)["probabilities"], dtype=np.float64)
        out_probs[:] = p0[None, :]
    else:
        param_to_idx = resolve_circuit_parameter_indices(sim_qc, num_features=X_arr.shape[1])
        for start in range(0, n_samples, batch_size):
            end = min(start + batch_size, n_samples)
            xb = X_arr[start:end]
            binds = [{p: xb[:, idx].tolist() for p, idx in param_to_idx.items()}]
            res = sim.run(sim_qc, parameter_binds=binds).result()
            for k in range(end - start):
                out_probs[start + k] = np.asarray(res.data(k)["probabilities"], dtype=np.float64)

    if meta.get("include_noise", True):
        out_probs = apply_asymmetric_readout_to_probs(out_probs, meta["readout_matrices"])
    out_probs = reorder_probs_to_classical_bits(out_probs, meta["clbit_to_compact_qubit"])
    return out_probs


def simulate_pqk_exact_basis_probs(
    logical_qc: QuantumCircuit,
    backend_or_snapshot: Any,
    patch_info: dict[str, Any],
    X: np.ndarray,
    *,
    include_noise: bool = True,
    batch_size: int = 128,
) -> tuple[dict[str, np.ndarray], float, float]:
    """Transpile and simulate Z, X, Y basis circuits via 8-qubit compacted AerSimulator."""
    basis_qcs = build_pqk_basis_circuits(logical_qc, num_qubits=NUM_QUBITS)
    t_transpile = 0.0
    t_sim = 0.0
    basis_probs: dict[str, np.ndarray] = {}
    for basis in ("X", "Y", "Z"):
        t0 = time.perf_counter()
        isa_qc, compact_qc, active_phys = transpile_circuit_for_hardware_patch(
            basis_qcs[basis], backend_or_snapshot, patch_info
        )
        c_qc, nm, meta = compact_transpiled_circuit_and_noise_model(
            isa_qc, backend_or_snapshot, active_phys, include_noise=include_noise
        )
        t_transpile += time.perf_counter() - t0

        t1 = time.perf_counter()
        basis_probs[basis] = simulate_compact_circuit_probabilities(
            c_qc, nm, meta, X, batch_size=batch_size
        )
        t_sim += time.perf_counter() - t1

    return basis_probs, float(t_transpile), float(t_sim)


# ---------------------------------------------------------------------------
# Exact O(N) Hilbert-Schmidt Adjoint + Direct O(N^2) Aer FQK Compute-Uncompute
# ---------------------------------------------------------------------------


def _split_compute_uncompute_at_barrier(
    compact_cu: QuantumCircuit,
) -> tuple[QuantumCircuit, QuantumCircuit] | None:
    """Split compacted compute-uncompute circuit into forward(a) and backward(b) halves."""
    n = compact_cu.num_qubits
    barrier_pos = -1
    for i, inst in enumerate(compact_cu.data):
        if inst.operation.name == "barrier":
            barrier_pos = i
            break
    if barrier_pos < 0:
        return None

    fwd = QuantumCircuit(n)
    bwd = QuantumCircuit(n)
    for inst in compact_cu.data[:barrier_pos]:
        if inst.operation.name in ("measure", "barrier"):
            continue
        q_idx = [compact_cu.find_bit(q).index for q in inst.qubits]
        fwd.append(inst.operation, [fwd.qubits[q] for q in q_idx])

    for inst in compact_cu.data[barrier_pos + 1 :]:
        if inst.operation.name in ("measure", "barrier"):
            continue
        q_idx = [compact_cu.find_bit(q).index for q in inst.qubits]
        bwd.append(inst.operation, [bwd.qubits[q] for q in q_idx])

    # Verify clean separation of parameter prefixes a[...] vs b[...]
    fwd_names = {p.name for p in fwd.parameters}
    bwd_names = {p.name for p in bwd.parameters}
    if any(nm.startswith("b[") for nm in fwd_names) or any(nm.startswith("a[") for nm in bwd_names):
        return None
    return fwd, bwd


def _apply_1q_op_adjoint_batch(
    E: np.ndarray,
    U: np.ndarray,
    q: int,
    n_qubits: int,
) -> np.ndarray:
    """Apply U^dagger E U on qubit q for batched Hermitian operators E of shape (M, 2**n, 2**n).

    U has shape (M, 2, 2) or (2, 2). Uses Qiskit little-endian axis convention.
    """
    m = E.shape[0]
    shape = (m,) + (2,) * n_qubits + (2,) * n_qubits
    T = E.reshape(shape)
    row_ax = n_qubits - q
    col_ax = 2 * n_qubits - q

    if U.ndim == 2:
        U_dag = U.conj().T
        T = np.tensordot(U_dag, T, axes=([1], [row_ax]))
        T = np.moveaxis(T, 0, row_ax)
        T = np.tensordot(T, U, axes=([col_ax], [0]))
        T = np.moveaxis(T, -1, col_ax)
        return T.reshape(m, 1 << n_qubits, 1 << n_qubits)

    # Parameterized batch U of shape (M, 2, 2) -> U_dag[m, i, a] * T[m, ..., a, ...] * U[m, b, j]
    # Move (row_ax, col_ax) to the end for fast batched matmul
    T = np.moveaxis(T, [row_ax, col_ax], [-2, -1])
    flat_rest = T.shape[1:-2]
    T_flat = T.reshape(m, -1, 2, 2)
    U_dag = np.conj(np.swapaxes(U, -1, -2))
    out = (U_dag[:, None, :, :] @ T_flat) @ U[:, None, :, :]
    out = out.reshape((m,) + flat_rest + (2, 2))
    out = np.moveaxis(out, [-2, -1], [row_ax, col_ax])
    return out.reshape(m, 1 << n_qubits, 1 << n_qubits)


def _apply_1q_kraus_adjoint_batch(
    E: np.ndarray,
    kraus_ops: Sequence[np.ndarray],
    q: int,
    n_qubits: int,
) -> np.ndarray:
    """Apply sum_k K_k^dagger E K_k on qubit q for batched operators E of shape (M, 2**n, 2**n)."""
    m = E.shape[0]
    dim = 1 << n_qubits
    shape = (m,) + (2,) * n_qubits + (2,) * n_qubits
    T = E.reshape(shape)
    row_ax = n_qubits - q
    col_ax = 2 * n_qubits - q
    T = np.moveaxis(T, [row_ax, col_ax], [-2, -1])
    rest = T.shape[1:-2]
    T_flat = np.ascontiguousarray(T).reshape(-1, 4)
    # Build superoperator matrix S[(i,j), (a,b)] = sum_k K_k^*[a, i] * K_k[b, j]
    K_arr = np.asarray(kraus_ops, dtype=np.complex128)  # (r, 2, 2)
    S = np.einsum("kai,kbj->ijab", np.conj(K_arr), K_arr).reshape(4, 4)
    out = (T_flat @ S.T).reshape((m,) + rest + (2, 2))
    out = np.moveaxis(out, [-2, -1], [row_ax, col_ax])
    return out.reshape(m, dim, dim)


def _apply_2q_op_or_kraus_adjoint_batch(
    E: np.ndarray,
    ops: Sequence[np.ndarray],
    q0: int,
    q1: int,
    n_qubits: int,
) -> np.ndarray:
    """Apply sum_k K_k^dagger E K_k on 2-qubit pair (q0, q1) (Qiskit order: q1 kron q0)."""
    m = E.shape[0]
    dim = 1 << n_qubits
    shape = (m,) + (2,) * n_qubits + (2,) * n_qubits
    T = E.reshape(shape)
    r0, r1 = n_qubits - q0, n_qubits - q1
    c0, c1 = 2 * n_qubits - q0, 2 * n_qubits - q1
    # Qiskit 2-qubit matrix rows/cols index (b_{q1}, b_{q0})
    T = np.moveaxis(T, [r1, r0, c1, c0], [-4, -3, -2, -1])
    rest = T.shape[1:-4]
    T_flat = np.ascontiguousarray(T).reshape(-1, 16)
    K_arr = np.asarray(ops, dtype=np.complex128)  # (r, 4, 4)
    S = np.einsum("kai,kbj->ijab", np.conj(K_arr), K_arr).reshape(16, 16)
    out = (T_flat @ S.T).reshape((m,) + rest + (2, 2, 2, 2))
    out = np.moveaxis(out, [-4, -3, -2, -1], [r1, r0, c1, c0])
    return out.reshape(m, dim, dim)


def _eval_instruction_angles(op: Any, X: np.ndarray, prefix: str) -> np.ndarray:
    """Evaluate single-angle parameter expression of a Qiskit gate on batch X."""
    expr = op.params[0]
    if isinstance(expr, (int, float, np.floating)):
        return np.full(X.shape[0], float(expr), dtype=np.float64)
    if not getattr(expr, "parameters", None):
        return np.full(X.shape[0], float(expr), dtype=np.float64)
    params = list(expr.parameters)
    if len(params) == 1 and str(expr) == params[0].name:
        nm = params[0].name
        idx = int(nm.split("[")[1].split("]")[0]) if "[" in nm else int("".join(c for c in nm if c.isdigit()))
        return X[:, idx].astype(np.float64)
    # General ParameterExpression via sympy
    import sympy as sp

    syms = sp.symbols(f"v0:{X.shape[1]}")
    subs_map = {}
    used = []
    for p in params:
        nm = p.name
        idx = int(nm.split("[")[1].split("]")[0]) if "[" in nm else int("".join(c for c in nm if c.isdigit()))
        subs_map[p._symbol_expr] = syms[idx]
        used.append(idx)
    used = sorted(set(used))
    sym_expr = expr.sympify().subs(subs_map)
    fn = sp.lambdify([syms[k] for k in used], sym_expr, modules="numpy")
    vals = fn(*[X[:, k] for k in used])
    return np.broadcast_to(np.asarray(vals, dtype=np.float64), (X.shape[0],)).copy()


def _compute_backward_adjoint_effects(
    bwd_qc: QuantumCircuit,
    meta: dict[str, Any],
    X_b: np.ndarray,
    *,
    batch_size: int = 32,
) -> np.ndarray:
    """Compute exact M_j = E_bwd(x_j)^dagger(E_meas_0^n) matching AerSimulator to ~1e-14."""
    n_qubits = bwd_qc.num_qubits
    dim = 1 << n_qubits
    n_samples = X_b.shape[0]
    include_noise = bool(meta.get("include_noise", True))
    gate_err_lookup = meta.get("gate_error_lookup", {}) if include_noise else {}

    # Exact diagonal POVM effect for measuring classical bitstring 0^n under asymmetric readout confusion
    # Note: bitstring 0^n is invariant under qubit permutation! Every measured compact qubit must read 0.
    ro_mats = meta["readout_matrices"] if include_noise else np.repeat(np.eye(2)[None, :, :], n_qubits, axis=0)
    E0 = np.array([1.0], dtype=np.complex128)
    for q in range(n_qubits):
        # Qiskit tensor order: q_{n-1} kron ... kron q_0; prep=0 -> P(meas=0|0)=ro[0,0], prep=1 -> P(meas=0|1)=ro[1,0]
        vec_q = np.array([ro_mats[q, 0, 0], ro_mats[q, 1, 0]], dtype=np.complex128)
        E0 = np.kron(vec_q, E0)
    E_meas_0 = np.diag(E0)

    # Pre-cache static Kraus lists and static gate unitaries
    kraus_cache: dict[tuple[str, tuple[int, ...]], list[np.ndarray]] = {}
    for k, qerr in gate_err_lookup.items():
        kraus_cache[k] = [np.asarray(mat, dtype=np.complex128) for mat in Kraus(qerr).data]

    static_u_cache: dict[str, np.ndarray] = {}
    out_M = np.empty((n_samples, dim, dim), dtype=np.complex128)

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        xb = X_b[start:end]
        m = end - start
        E = np.broadcast_to(E_meas_0[None, :, :], (m, dim, dim)).copy()

        for inst in reversed(bwd_qc.data):
            op = inst.operation
            name = op.name
            if name in ("barrier", "delay", "measure"):
                continue
            qargs = tuple(bwd_qc.find_bit(q).index for q in inst.qubits)

            # 1. Adjoint of post-gate noise channel: sum_k K_k^dagger E K_k
            ks = kraus_cache.get((name, qargs))
            if ks is not None:
                if len(qargs) == 1:
                    E = _apply_1q_kraus_adjoint_batch(E, ks, qargs[0], n_qubits)
                elif len(qargs) == 2:
                    E = _apply_2q_op_or_kraus_adjoint_batch(E, ks, qargs[0], qargs[1], n_qubits)

            # 2. Adjoint of ideal gate unitary: U^dagger E U
            if len(qargs) == 1:
                if name == "rz":
                    thetas = _eval_instruction_angles(op, xb, "b")
                    half = 0.5 * thetas
                    U_batch = np.zeros((m, 2, 2), dtype=np.complex128)
                    U_batch[:, 0, 0] = np.exp(-1j * half)
                    U_batch[:, 1, 1] = np.exp(1j * half)
                    E = _apply_1q_op_adjoint_batch(E, U_batch, qargs[0], n_qubits)
                elif name in ("rx", "ry"):
                    thetas = _eval_instruction_angles(op, xb, "b")
                    half = 0.5 * thetas
                    c, s = np.cos(half), np.sin(half)
                    U_batch = np.zeros((m, 2, 2), dtype=np.complex128)
                    if name == "rx":
                        U_batch[:, 0, 0] = c
                        U_batch[:, 0, 1] = -1j * s
                        U_batch[:, 1, 0] = -1j * s
                        U_batch[:, 1, 1] = c
                    else:
                        U_batch[:, 0, 0] = c
                        U_batch[:, 0, 1] = -s
                        U_batch[:, 1, 0] = s
                        U_batch[:, 1, 1] = c
                    E = _apply_1q_op_adjoint_batch(E, U_batch, qargs[0], n_qubits)
                elif name == "id":
                    continue
                else:
                    if name not in static_u_cache:
                        static_u_cache[name] = np.asarray(Operator(op).data, dtype=np.complex128)
                    E = _apply_1q_op_adjoint_batch(E, static_u_cache[name], qargs[0], n_qubits)
            elif len(qargs) == 2:
                if name not in static_u_cache:
                    static_u_cache[name] = np.asarray(Operator(op).data, dtype=np.complex128)
                E = _apply_2q_op_or_kraus_adjoint_batch(
                    E, [static_u_cache[name]], qargs[0], qargs[1], n_qubits
                )
        out_M[start:end] = E
    return out_M


def _simulate_forward_density_matrices(
    fwd_qc: QuantumCircuit,
    noise_model: NoiseModel,
    include_noise: bool,
    X_a: np.ndarray,
    *,
    batch_size: int = 64,
) -> np.ndarray:
    """Compute exact 8-qubit forward density matrices using AerSimulator(method='density_matrix')."""
    n_samples = X_a.shape[0]
    dim = 1 << fwd_qc.num_qubits
    sim_qc = fwd_qc.copy()
    sim_qc.save_density_matrix()
    sim = AerSimulator(
        method="density_matrix",
        noise_model=noise_model if include_noise else None,
        max_parallel_threads=1,
    )
    out_dm = np.empty((n_samples, dim, dim), dtype=np.complex128)
    params = list(sim_qc.parameters)
    if not params:
        dm0 = np.asarray(sim.run(sim_qc).result().data(0)["density_matrix"], dtype=np.complex128)
        out_dm[:] = dm0[None, :, :]
        return out_dm

    p_to_idx: dict[Parameter, int] = {}
    for p in params:
        nm = p.name
        idx = int(nm.split("[")[1].split("]")[0]) if "[" in nm else int("".join(c for c in nm if c.isdigit()))
        p_to_idx[p] = idx

    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        xb = X_a[start:end]
        binds = [{p: xb[:, idx].tolist() for p, idx in p_to_idx.items()}]
        res = sim.run(sim_qc, parameter_binds=binds).result()
        for k in range(end - start):
            out_dm[start + k] = np.asarray(res.data(k)["density_matrix"], dtype=np.complex128)
    return out_dm


def simulate_fqk_compute_uncompute_direct(
    compact_cu: QuantumCircuit,
    noise_model: NoiseModel,
    meta: dict[str, Any],
    X_a: np.ndarray,
    X_b: np.ndarray,
    *,
    symmetric: bool = False,
    batch_size: int = 128,
) -> np.ndarray:
    """Direct O(N^2) AerSimulator(method='density_matrix') compute-uncompute P(0^n) matrix."""
    n_a, n_b = X_a.shape[0], X_b.shape[0]
    sim_qc = _prepare_aer_probability_circuit(compact_cu)
    sim = AerSimulator(
        method="density_matrix",
        noise_model=noise_model if meta.get("include_noise", True) else None,
        max_parallel_threads=1,
    )
    params = list(sim_qc.parameters)
    a_params: dict[Parameter, int] = {}
    b_params: dict[Parameter, int] = {}
    for p in params:
        nm = p.name
        idx = int(nm.split("[")[1].split("]")[0]) if "[" in nm else int("".join(c for c in nm if c.isdigit()))
        if nm.startswith("b["):
            b_params[p] = idx
        else:
            a_params[p] = idx

    pairs: list[tuple[int, int]] = []
    if symmetric:
        for i in range(n_a):
            for j in range(i, n_b):
                pairs.append((i, j))
    else:
        for i in range(n_a):
            for j in range(n_b):
                pairs.append((i, j))

    # Diagonal POVM weight vector for P_noisy(0^n)
    n_qubits = compact_cu.num_qubits
    ro_mats = (
        meta["readout_matrices"]
        if meta.get("include_noise", True)
        else np.repeat(np.eye(2)[None, :, :], n_qubits, axis=0)
    )
    e0_diag = np.array([1.0], dtype=np.float64)
    for q in range(n_qubits):
        e0_diag = np.kron(np.array([ro_mats[q, 0, 0], ro_mats[q, 1, 0]], dtype=np.float64), e0_diag)

    K = np.zeros((n_a, n_b), dtype=np.float64)
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        idx_a = np.array([i for i, _ in chunk], dtype=np.int64)
        idx_b = np.array([j for _, j in chunk], dtype=np.int64)
        bind: dict[Parameter, list[float]] = {}
        for p, k_idx in a_params.items():
            bind[p] = X_a[idx_a, k_idx].tolist()
        for p, k_idx in b_params.items():
            bind[p] = X_b[idx_b, k_idx].tolist()
        res = sim.run(sim_qc, parameter_binds=[bind] if bind else None).result()
        for pos, (i, j) in enumerate(chunk):
            probs = np.asarray(res.data(pos)["probabilities"], dtype=np.float64)
            val = float(np.clip(np.dot(e0_diag, probs), 0.0, 1.0))
            K[i, j] = val
            if symmetric:
                K[j, i] = val
    return K


def simulate_fqk_exact_p0_matrices(
    logical_qc: QuantumCircuit,
    backend_or_snapshot: Any,
    patch_info: dict[str, Any],
    X_train: np.ndarray,
    X_test: np.ndarray | None = None,
    *,
    include_noise: bool = True,
    method: str = "auto",
) -> tuple[np.ndarray, np.ndarray | None, float, float]:
    """Compute exact calibrated Aer compute-uncompute P(0^8) matrices for train and optional test.

    Uses O(N) Aer forward density matrices + exact Kraus Hilbert-Schmidt adjoint (machine-precision
    equivalent to O(N^2) direct AerSimulator) for larger N, or direct AerSimulator for small N.
    """
    cu_logical = build_fqk_compute_uncompute_circuit(logical_qc, num_qubits=NUM_QUBITS)
    t0 = time.perf_counter()
    isa_cu, _compact_cu, active_phys = transpile_circuit_for_hardware_patch(
        cu_logical, backend_or_snapshot, patch_info
    )
    compact_cu, nm, meta = compact_transpiled_circuit_and_noise_model(
        isa_cu, backend_or_snapshot, active_phys, include_noise=include_noise
    )
    t_transpile = time.perf_counter() - t0

    t1 = time.perf_counter()
    split = _split_compute_uncompute_at_barrier(compact_cu)
    use_direct = (method == "direct") or (split is None) or (
        method == "auto" and X_train.shape[0] <= 18 and (X_test is None or X_test.shape[0] <= 18)
    )

    if use_direct:
        K_train = simulate_fqk_compute_uncompute_direct(
            compact_cu, nm, meta, X_train, X_train, symmetric=True
        )
        K_test = (
            simulate_fqk_compute_uncompute_direct(
                compact_cu, nm, meta, X_test, X_train, symmetric=False
            )
            if X_test is not None
            else None
        )
    else:
        assert split is not None
        fwd_qc, bwd_qc = split
        rhos_train = _simulate_forward_density_matrices(fwd_qc, nm, include_noise, X_train)
        M_train = _compute_backward_adjoint_effects(bwd_qc, meta, X_train)
        # Tr(M_j rho_i) = sum_{r,c} M_j[r,c] * rho_i[c,r] = sum(M_j.T * rho_i)
        dim2 = rhos_train.shape[1] * rhos_train.shape[2]
        rho_tr_flat = rhos_train.reshape(X_train.shape[0], dim2)
        M_tr_T_flat = np.swapaxes(M_train, 1, 2).reshape(X_train.shape[0], dim2)
        K_train = np.clip(np.real(rho_tr_flat @ M_tr_T_flat.T), 0.0, 1.0)
        # Mirror upper triangle to match direct hardware compute-uncompute symmetry protocol (i <= j)
        iu, ju = np.triu_indices(K_train.shape[0])
        K_train_sym = np.empty_like(K_train)
        K_train_sym[iu, ju] = K_train[iu, ju]
        K_train_sym[ju, iu] = K_train[iu, ju]
        K_train = K_train_sym

        K_test = None
        if X_test is not None:
            rhos_test = _simulate_forward_density_matrices(fwd_qc, nm, include_noise, X_test)
            rho_te_flat = rhos_test.reshape(X_test.shape[0], dim2)
            K_test = np.clip(np.real(rho_te_flat @ M_tr_T_flat.T), 0.0, 1.0)
    t_sim = time.perf_counter() - t1
    return K_train, K_test, float(t_transpile), float(t_sim)


# ---------------------------------------------------------------------------
# Exp 4 & Exp 5 Locators, Circuit Catalog & Reference Metrics
# ---------------------------------------------------------------------------


def _locate_exp04_manifest_flexible(root: Path) -> Path | None:
    """Locate pareto_circuits_manifest.json directly or inside fetched artifact subdirectories."""
    direct_candidates = [
        root / "pareto_circuits_manifest.json",
        root / "exp04_ga_qsvm_pareto" / "pareto_circuits_manifest.json",
        root / "exp04-ga-qsvm-results_latest" / "pareto_circuits_manifest.json",
    ]
    for cand in direct_candidates:
        if cand.is_file():
            return cand
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "pareto_circuits_manifest.json").is_file():
                return child / "pareto_circuits_manifest.json"
    return None


def _locate_exp05_dir_flexible(root: Path) -> Path | None:
    """Locate Exp 5 directory containing exp05_summary.json directly or under fetched subdir."""
    candidates = [
        root,
        root / "exp05_nisq_noise",
        root / "exp05-noise-curves_latest",
    ]
    for cand in candidates:
        if (cand / "exp05_summary.json").is_file():
            return cand
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child.is_dir() and (child / "exp05_summary.json").is_file():
                return child
    return None


def resolve_exp04_manifest_for_exp06(
    *,
    exp04_dir: str | Path | None = None,
    exp04_cache_dir: str | Path = DEFAULT_EXP04_CACHE_DIR,
    exp04_wandb_artifact: str = DEFAULT_EXP04_ARTIFACT,
    out_root: str | Path = DEFAULT_OUTPUT_DIR,
    dry_run: bool = False,
    api_factory: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Resolve Exp 4 pareto_circuits_manifest.json with local, fetched-artifact, W&B, and dry-run fallback."""
    out_path = Path(out_root)
    if exp04_dir is not None and str(exp04_dir).strip():
        found = _locate_exp04_manifest_flexible(Path(exp04_dir))
        if found is not None:
            return {
                "manifest_path": found,
                "manifest_path_relative": to_repo_relative_path(found, fallback_base=out_path),
                "source_mode": "explicit_dir",
            }
        if not dry_run:
            raise FileNotFoundError(
                f"pareto_circuits_manifest.json not found in --exp04-dir '{exp04_dir}'."
            )

    # Prefer real local Exp 4 circuits if already present on disk (even in dry-run)
    local_prod = _locate_exp04_manifest_flexible(Path(DEFAULT_EXP04_DIR))
    if local_prod is not None:
        return {
            "manifest_path": local_prod,
            "manifest_path_relative": to_repo_relative_path(local_prod, fallback_base=out_path),
            "source_mode": "local_exp04",
        }

    if dry_run:
        local_dry = _locate_exp04_manifest_flexible(Path(DEFAULT_EXP04_DRY_RUN_DIR))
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

    cache_root = Path(exp04_cache_dir)
    cached = _locate_exp04_manifest_flexible(cache_root)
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
    found = _locate_exp04_manifest_flexible(downloaded_dir) or _locate_exp04_manifest_flexible(cache_root)
    if found is None:
        raise FileNotFoundError(
            f"Downloaded W&B artifact '{exp04_wandb_artifact}', but pareto_circuits_manifest.json was not found."
        )
    return {
        "manifest_path": found,
        "manifest_path_relative": to_repo_relative_path(found, fallback_base=out_path),
        "source_mode": "wandb_artifact",
    }


def build_exp06_circuit_catalog(
    manifest_info: dict[str, Any],
    *,
    out_root: Path,
    num_qubits: int = NUM_QUBITS,
) -> list[HardwareCatalogEntry]:
    """Build the canonical 9-circuit Experiment 6 complexity ladder (4 PQK + 5 FQK)."""
    manifest_path = Path(manifest_info["manifest_path"])
    manifest_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reps = manifest.get("representatives", {})

    catalog: list[HardwareCatalogEntry] = []
    for spec in (*EXP06_PQK_SPECS, *EXP06_FQK_SPECS):
        canonical_id = str(spec["model_id"])
        kernel = str(spec["kernel"])
        if spec["source"] == "exp04":
            resolved_id = canonical_id
            entry = reps.get(canonical_id)
            if entry is None and spec.get("fallback_model_id"):
                resolved_id = str(spec["fallback_model_id"])
                entry = reps.get(resolved_id)
            if entry is None:
                raise KeyError(
                    f"Required Exp 4 circuit '{canonical_id}' not found in pareto_circuits_manifest.json."
                )
            qpy_path = _resolve_qpy_file(str(entry["qpy_path"]), manifest_dir)
            qc = load_circuit_qpy(qpy_path)
            logical_tqc = transpile_for_nisq(qc)
            stats = measure_circuit_structure(qc)
            qpy_rel = to_repo_relative_path(qpy_path, fallback_base=out_root)
            role = str(entry.get("role", spec["role"]))
            family = _role_to_family(role)
        else:
            resolved_id = canonical_id
            qc = build_feature_map_circuit(
                str(spec["ansatz"]), reps=int(spec["reps"]), num_qubits=num_qubits
            )
            logical_tqc = transpile_for_nisq(qc)
            stats = measure_circuit_structure(qc)
            qpy_rel = None
            role = str(spec["role"])
            family = "fixed_baseline"

        catalog.append(
            HardwareCatalogEntry(
                model_id=canonical_id,
                resolved_model_id=resolved_id,
                family=family,
                role=role,
                kernel=kernel,
                display_label=str(spec["display_label"]),
                circuit=qc,
                logical_circuit=logical_tqc,
                logical_structure=stats,
                qpy_path_relative=qpy_rel,
            )
        )
    return catalog


def load_reference_metrics_from_exp04_exp05(
    *,
    exp04_manifest_path: Path | None,
    exp05_dir: str | Path | None,
    out_root: Path,
) -> dict[str, Any]:
    """Load optional Exp 4 noiseless and Exp 5 CPTP reference metrics for direct multi-regime comparison."""
    refs: dict[str, Any] = {
        "exp04_noiseless": {},
        "exp05_cptp_lambda1": {},
        "exp05_source_relative": None,
    }
    if exp04_manifest_path is not None:
        t03 = exp04_manifest_path.parent / "tables" / "table03_holdout_benchmark_comparison.csv"
        if t03.is_file():
            try:
                df4 = pd.read_csv(t03)
                for _, row in df4.iterrows():
                    mid = str(row.get("model_id", ""))
                    auc_col = "roc_auc_mean" if "roc_auc_mean" in df4.columns else "holdout_roc_auc_mean"
                    acc_col = "accuracy_mean" if "accuracy_mean" in df4.columns else "holdout_accuracy_mean"
                    if mid and auc_col in df4.columns:
                        refs["exp04_noiseless"][mid] = {
                            "roc_auc_mean": float(row[auc_col]),
                            "accuracy_mean": float(row[acc_col]) if acc_col in df4.columns else math.nan,
                        }
            except Exception:
                pass

    exp05_root: Path | None = None
    if exp05_dir is not None and str(exp05_dir).strip():
        exp05_root = _locate_exp05_dir_flexible(Path(exp05_dir))
    else:
        exp05_root = _locate_exp05_dir_flexible(Path(DEFAULT_EXP05_DIR))

    if exp05_root is not None:
        refs["exp05_source_relative"] = to_repo_relative_path(exp05_root, fallback_base=out_root)
        t02 = exp05_root / "tables" / "table02_combined_nisq_and_crossover.csv"
        if t02.is_file():
            try:
                df5 = pd.read_csv(t02)
                sub = df5[np.isclose(df5["lambda_intensity"].astype(float), 1.0)]
                for _, row in sub.iterrows():
                    mid = str(row.get("model_id", ""))
                    if mid and "roc_auc_mean" in sub.columns:
                        refs["exp05_cptp_lambda1"][mid] = {
                            "roc_auc_mean": float(row["roc_auc_mean"]),
                            "accuracy_mean": float(row.get("accuracy_mean", math.nan)),
                        }
            except Exception:
                pass
    return refs


# ---------------------------------------------------------------------------
# Subgroup 1: Hardware Transpilation Audit (Offline, 0 QPU seconds)
# ---------------------------------------------------------------------------


def run_subgroup1_transpilation_audit(
    catalog: Sequence[HardwareCatalogEntry],
    backends: dict[str, Any],
    patches: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Transpile all 9 circuits (feature map + FQK compute-uncompute) onto Eagle r3, Heron, and live target."""
    rows: list[dict[str, Any]] = []
    for b_key, b_obj in backends.items():
        snap = (
            b_obj
            if isinstance(b_obj, dict)
            else extract_backend_calibration_snapshot(b_obj, source=b_key)
        )
        b_name = str(snap["backend_name"])
        proc_family = str(snap["processor_family"])
        two_q_name = str(snap["two_qubit_gate"])
        patch = patches[b_key]

        for entry in catalog:
            forms: list[tuple[str, QuantumCircuit, int]] = [
                ("feature_map", entry.circuit.copy(), int(entry.logical_structure["transpiled_n_cx"]))
            ]
            if entry.kernel == "fqk":
                cu_qc = build_fqk_compute_uncompute_circuit(entry.circuit, num_qubits=NUM_QUBITS)
                forms.append(
                    ("compute_uncompute", cu_qc, 2 * int(entry.logical_structure["transpiled_n_cx"]))
                )

            for form_name, logical_qc, expected_cx in forms:
                if form_name == "feature_map":
                    logical_qc.measure_all()
                t0 = time.perf_counter()
                isa_qc, compact_qc, active_phys = transpile_circuit_for_hardware_patch(
                    logical_qc, b_obj, patch
                )
                t_transpile = time.perf_counter() - t0
                ops = dict(compact_qc.count_ops())
                n_2q = int(ops.get(two_q_name, 0))
                n_1q = int(sum(int(ops.get(g, 0)) for g in ("rz", "sx", "x", "id")))
                swap_overhead = int(max(0, n_2q - expected_cx))
                dur_us = estimate_circuit_duration_us(compact_qc, snap, active_phys)
                dur_to_t2 = float(dur_us / max(1e-6, float(patch["mean_t2_us"])))

                rows.append(
                    {
                        "backend_key": b_key,
                        "backend_name": b_name,
                        "processor_family": proc_family,
                        "native_2q_gate": two_q_name,
                        "model_id": entry.model_id,
                        "resolved_model_id": entry.resolved_model_id,
                        "display_label": entry.display_label,
                        "kernel": entry.kernel,
                        "family": entry.family,
                        "circuit_form": form_name,
                        "logical_depth": int(entry.logical_structure["transpiled_depth"])
                        * (2 if form_name == "compute_uncompute" else 1),
                        "logical_n_cx": int(expected_cx),
                        "transpiled_depth": int(compact_qc.depth()),
                        "native_2q_count": n_2q,
                        "native_1q_count": n_1q,
                        "routing_swap_overhead": swap_overhead,
                        "selected_physical_qubits": ",".join(str(q) for q in active_phys),
                        "patch_mean_t1_us": float(patch["mean_t1_us"]),
                        "patch_mean_t2_us": float(patch["mean_t2_us"]),
                        "patch_mean_2q_error": float(patch["mean_2q_error"]),
                        "patch_mean_readout_error": float(patch["mean_readout_error"]),
                        "estimated_duration_us": float(dur_us),
                        "duration_to_t2_ratio": dur_to_t2,
                        "transpile_time_s": float(t_transpile),
                    }
                )

    df = pd.DataFrame(rows)
    highlights = _compute_transpilation_highlights(df)
    return df, highlights


def _compute_transpilation_highlights(df: pd.DataFrame) -> dict[str, Any]:
    """Derive Subgroup 1 summary highlights from table01 DataFrame."""
    highlights: dict[str, Any] = {}
    if df is None or df.empty or "circuit_form" not in df.columns:
        return highlights
    fm = df[df["circuit_form"] == "feature_map"]
    for b_key in df["backend_key"].dropna().unique():
        sub = fm[fm["backend_key"] == b_key]
        if sub.empty:
            continue
        shallowest = sub.sort_values(["native_2q_count", "transpiled_depth"]).iloc[0]
        deepest = sub.sort_values(["native_2q_count", "transpiled_depth"], ascending=False).iloc[0]
        highlights[str(b_key)] = {
            "backend_name": str(shallowest["backend_name"]),
            "processor_family": str(shallowest["processor_family"]),
            "patch_physical_qubits": str(shallowest["selected_physical_qubits"]),
            "patch_mean_t2_us": float(shallowest["patch_mean_t2_us"]),
            "shallowest_model": str(shallowest["model_id"]),
            "shallowest_2q": int(shallowest["native_2q_count"]),
            "shallowest_duration_us": float(shallowest["estimated_duration_us"]),
            "deepest_model": str(deepest["model_id"]),
            "deepest_2q": int(deepest["native_2q_count"]),
            "deepest_duration_us": float(deepest["estimated_duration_us"]),
            "max_duration_to_t2_ratio": float(sub["duration_to_t2_ratio"].max()),
        }
    return highlights


# ---------------------------------------------------------------------------
# Kernel Quality Metrics & Parallel Workers for Subgroups 2 & 3
# ---------------------------------------------------------------------------


def _compute_shot_kernel_diagnostics(
    K_shot: np.ndarray,
    K_inf: np.ndarray,
) -> dict[str, float]:
    """Compute off-diagonal variance, shot noise floor RMSE, SNR_shot, and relative Frobenius error."""
    n = K_inf.shape[0]
    off_mask = ~np.eye(n, dtype=bool)
    k_inf_off = K_inf[off_mask]
    k_shot_off = K_shot[off_mask]
    diff_off = k_shot_off - k_inf_off

    off_var = float(np.var(k_shot_off))
    signal_std = float(np.std(k_inf_off))
    rmse = float(np.sqrt(np.mean(diff_off * diff_off)))
    snr = float(signal_std / rmse) if rmse > 1e-15 else math.inf
    fro_rel = float(
        np.linalg.norm(K_shot - K_inf, ord="fro")
        / max(1e-15, float(np.linalg.norm(K_inf, ord="fro")))
    )
    return {
        "off_diag_var": off_var,
        "empirical_shot_noise_floor": rmse,
        "snr_shot": snr,
        "kernel_frobenius_rel_error": fro_rel,
    }


def _fit_and_eval_ideal_to_noisy_pqk(
    R_train_ideal: np.ndarray,
    y_train: np.ndarray,
    R_test_noisy: np.ndarray,
    y_test: np.ndarray,
    *,
    c_grid: Sequence[float],
    pqk_gamma_grid: Sequence[str | float],
    cv_folds: int,
    seed: int,
    return_predictions: bool = False,
) -> dict[str, Any]:
    """Train PQK-SVM strictly on ideal Bloch vectors, evaluate on noisy test Bloch vectors (sim-to-real)."""
    D2_train = cdist(R_train_ideal, R_train_ideal, metric="sqeuclidean")
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=int(seed))
    cv_scores: dict[tuple[float, str | float], list[float]] = {
        (float(c), g): [] for c in c_grid for g in pqk_gamma_grid
    }
    for tr_idx, va_idx in skf.split(np.zeros(len(y_train)), y_train):
        R_tr_f = R_train_ideal[tr_idx]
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
    best_c, best_g_spec = max(cv_scores.keys(), key=lambda key: float(np.mean(cv_scores[key])))
    best_g_num = resolve_pqk_gamma(best_g_spec, R_train_ideal)

    t0_k = time.perf_counter()
    K_train = np.exp(-best_g_num * D2_train)
    K_test = compute_pqk_kernel(R_test_noisy, R_train_ideal, gamma=best_g_num)
    k_time = time.perf_counter() - t0_k

    t0_fit = time.perf_counter()
    svc = SVC(kernel="precomputed", C=best_c)
    svc.fit(K_train, y_train)
    fit_t = time.perf_counter() - t0_fit

    t0_pred = time.perf_counter()
    dec = svc.decision_function(K_test)
    pred = svc.predict(K_test)
    pred_t = time.perf_counter() - t0_pred

    probs, cal_ft, cal_pt = _platt_calibrate_precomputed_timed(
        K_train, y_train, K_test, c_val=best_c, cv_folds=cv_folds, seed=seed
    )
    metrics = _compute_classification_metrics(
        y_test,
        pred,
        dec,
        probs,
        n_support_vectors=int(np.sum(svc.n_support_)),
        n_train=len(y_train),
        statevector_time_s=0.0,
        kernel_time_s=float(k_time),
        fit_time_s=float(fit_t + cal_ft),
        predict_time_s=float(pred_t + cal_pt),
    )
    metrics["roc_auc"] = _safe_roc_auc(y_test, dec)
    metrics["best_C"] = float(best_c)
    metrics["best_gamma_numeric"] = float(best_g_num)
    if return_predictions:
        metrics["y_pred"] = pred
        metrics["decision_scores"] = dec
    return metrics


def _hardware_eval_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable worker executing calibrated 8-qubit Aer simulation for one (model, backend, seed)."""
    _configure_worker_blas_threads()
    model_id = str(task["model_id"])
    display_label = str(task["display_label"])
    family = str(task["family"])
    role = str(task["role"])
    kernel = str(task["kernel"])
    backend_key = str(task["backend_key"])
    backend_snap = task["backend_snapshot"]
    patch_info = task["patch_info"]
    seed = int(task["seed"])
    shot_grid = task["shot_grid"]
    eval_sim_to_real = bool(task["eval_sim_to_real"])
    c_grid = task["c_grid"]
    pqk_gamma_grid = task["pqk_gamma_grid"]
    cv_folds = int(task["cv_folds"])
    encoder = str(task["encoder"])

    qc: QuantumCircuit = pickle.loads(task["circuit_bytes"])
    X_train_raw: np.ndarray = task["X_train_raw"]
    y_train: np.ndarray = task["y_train"]
    X_test_raw: np.ndarray = task["X_test_raw"]
    y_test: np.ndarray = task["y_test"]

    # Leak-free angular scaler fitted strictly on X_train_raw inside Pipeline
    scaler_pipe = Pipeline([("angular_scaler", make_angular_scaler(encoder, seed=seed))])
    X_train_ang = scaler_pipe.fit_transform(X_train_raw)
    X_test_ang = scaler_pipe.transform(X_test_raw)

    # Ideal statevector reference for sim-to-real protocol
    sv_engine = VectorizedStatevectorEngine(transpile_for_nisq(qc))
    psi_train_ideal = sv_engine.simulate_statevectors(X_train_ang)

    shot_rows: list[dict[str, Any]] = []
    benchmark_rows: list[dict[str, Any]] = []
    preds_cache: dict[str, dict[str, Any]] = {}
    geom_row: dict[str, Any] | None = None

    if kernel == "pqk":
        R_train_ideal = sv_engine.statevectors_to_1rdm_pauli(psi_train_ideal)
        X_all = np.vstack([X_train_ang, X_test_ang])
        basis_probs, t_transpile, t_sim = simulate_pqk_exact_basis_probs(
            qc, backend_snap, patch_info, X_all, include_noise=True
        )
        n_tr = len(y_train)
        px_tr, px_te = basis_probs["X"][:n_tr], basis_probs["X"][n_tr:]
        py_tr, py_te = basis_probs["Y"][:n_tr], basis_probs["Y"][n_tr:]
        pz_tr, pz_te = basis_probs["Z"][:n_tr], basis_probs["Z"][n_tr:]

        # Exact S=inf reference Bloch vectors & kernel
        R_tr_inf = sample_pqk_bloch_from_basis_probs(px_tr, py_tr, pz_tr, shots=None, seed=seed)
        R_te_inf = sample_pqk_bloch_from_basis_probs(px_te, py_te, pz_te, shots=None, seed=seed)
        g_inf = resolve_pqk_gamma("scale", R_tr_inf)
        K_tr_inf = compute_pqk_kernel(R_tr_inf, R_tr_inf, gamma=g_inf)

        for s_idx, shots in enumerate(shot_grid):
            shot_seed = seed * 1009 + (0 if shots is None else int(shots)) + s_idx * 17
            R_tr_s = (
                R_tr_inf
                if shots is None
                else sample_pqk_bloch_from_basis_probs(px_tr, py_tr, pz_tr, shots=shots, seed=shot_seed)
            )
            R_te_s = (
                R_te_inf
                if shots is None
                else sample_pqk_bloch_from_basis_probs(
                    px_te, py_te, pz_te, shots=shots, seed=shot_seed + 5003
                )
            )
            K_tr_s = compute_pqk_kernel(R_tr_s, R_tr_s, gamma=g_inf)
            diag = _compute_shot_kernel_diagnostics(K_tr_s, K_tr_inf)

            want_pred = bool(eval_sim_to_real and shots == task.get("benchmark_shots"))
            res_noisy = fit_and_eval_pqk_from_bloch(
                R_tr_s,
                y_train,
                R_te_s,
                y_test,
                c_grid=c_grid,
                pqk_gamma_grid=pqk_gamma_grid,
                cv_folds=cv_folds,
                seed=seed,
                sim_time_s=t_sim,
                return_predictions=want_pred,
            )
            row_common = {
                "backend_key": backend_key,
                "backend_name": str(backend_snap["backend_name"]),
                "processor_family": str(backend_snap["processor_family"]),
                "model_id": model_id,
                "display_label": display_label,
                "family": family,
                "role": role,
                "kernel": kernel,
                "seed": seed,
                "shots": "inf" if shots is None else int(shots),
                "shots_numeric": float("inf") if shots is None else float(shots),
                "n_train": int(len(y_train)),
                "n_test": int(len(y_test)),
                "roc_auc": float(res_noisy["roc_auc"]),
                "accuracy": float(res_noisy["accuracy"]),
                "balanced_accuracy": float(res_noisy["balanced_accuracy"]),
                "f1": float(res_noisy["f1"]),
                "brier_score": float(res_noisy["brier_score"]),
                **diag,
                "min_eig_before_psd": math.nan,
                "psd_distortion_fro": 0.0,
                "transpile_time_s": float(t_transpile),
                "sim_time_s": float(t_sim),
                "kernel_time_s": float(res_noisy["kernel_time_s"]),
                "fit_time_s": float(res_noisy["fit_time_s"]),
                "predict_time_s": float(res_noisy["predict_time_s"]),
            }
            shot_rows.append(row_common)

            if eval_sim_to_real and shots == task.get("benchmark_shots"):
                benchmark_rows.append({**row_common, "protocol": "noisy_train_to_noisy_test"})
                if want_pred:
                    preds_cache["noisy_train_to_noisy_test"] = {
                        "y_pred": res_noisy["y_pred"].tolist(),
                        "decision_scores": res_noisy["decision_scores"].tolist(),
                    }
                res_s2r = _fit_and_eval_ideal_to_noisy_pqk(
                    R_train_ideal,
                    y_train,
                    R_te_s,
                    y_test,
                    c_grid=c_grid,
                    pqk_gamma_grid=pqk_gamma_grid,
                    cv_folds=cv_folds,
                    seed=seed,
                    return_predictions=True,
                )
                benchmark_rows.append(
                    {
                        **row_common,
                        "protocol": "ideal_train_to_noisy_test",
                        "roc_auc": float(res_s2r["roc_auc"]),
                        "accuracy": float(res_s2r["accuracy"]),
                        "balanced_accuracy": float(res_s2r["balanced_accuracy"]),
                        "f1": float(res_s2r["f1"]),
                        "brier_score": float(res_s2r["brier_score"]),
                        "kernel_time_s": float(res_s2r["kernel_time_s"]),
                        "fit_time_s": float(res_s2r["fit_time_s"]),
                        "predict_time_s": float(res_s2r["predict_time_s"]),
                    }
                )
                preds_cache["ideal_train_to_noisy_test"] = {
                    "y_pred": res_s2r["y_pred"].tolist(),
                    "decision_scores": res_s2r["decision_scores"].tolist(),
                }
    else:
        # FQK compute-uncompute
        K_tr_ideal = compute_fqk_kernel(psi_train_ideal, psi_train_ideal)
        K_tr_inf, K_te_inf, t_transpile, t_sim = simulate_fqk_exact_p0_matrices(
            qc, backend_snap, patch_info, X_train_ang, X_test_ang, include_noise=True
        )
        assert K_te_inf is not None

        if task.get("compute_gram_geometry", False):
            g_inf = compute_kernel_geometry_metrics(K_tr_inf, y_train)
            g_id = compute_kernel_geometry_metrics(K_tr_ideal, y_train)
            geom_row = {
                "backend_key": backend_key,
                "model_id": model_id,
                "display_label": display_label,
                "seed": seed,
                "n_samples": int(len(y_train)),
                "ideal_off_diag_var": float(g_id["off_diag_var"]),
                "ideal_centered_kta": float(g_id["centered_kta"]),
                "noisy_inf_off_diag_var": float(g_inf["off_diag_var"]),
                "noisy_inf_centered_kta": float(g_inf["centered_kta"]),
                "noisy_inf_effective_rank": float(g_inf["effective_rank"]),
                "noisy_inf_diag_mean": float(np.mean(np.diag(K_tr_inf))),
            }

        for s_idx, shots in enumerate(shot_grid):
            shot_seed = seed * 1009 + (0 if shots is None else int(shots)) + s_idx * 17
            t0_k = time.perf_counter()
            K_tr_raw, K_te_s = sample_fqk_grams_from_exact_p0(
                K_tr_inf, K_te_inf, shots=shots, seed=shot_seed
            )
            assert K_te_s is not None
            K_tr_psd, psd_info = project_kernel_to_psd(K_tr_raw)
            k_time = time.perf_counter() - t0_k
            diag = _compute_shot_kernel_diagnostics(K_tr_raw, K_tr_inf)

            want_pred = bool(eval_sim_to_real and shots == task.get("benchmark_shots"))
            res_noisy = fit_and_eval_fqk_from_grams(
                K_tr_psd,
                y_train,
                K_te_s,
                y_test,
                c_grid=c_grid,
                cv_folds=cv_folds,
                seed=seed,
                sim_time_s=t_sim,
                kernel_time_s=k_time,
                return_predictions=want_pred,
            )
            row_common = {
                "backend_key": backend_key,
                "backend_name": str(backend_snap["backend_name"]),
                "processor_family": str(backend_snap["processor_family"]),
                "model_id": model_id,
                "display_label": display_label,
                "family": family,
                "role": role,
                "kernel": kernel,
                "seed": seed,
                "shots": "inf" if shots is None else int(shots),
                "shots_numeric": float("inf") if shots is None else float(shots),
                "n_train": int(len(y_train)),
                "n_test": int(len(y_test)),
                "roc_auc": float(res_noisy["roc_auc"]),
                "accuracy": float(res_noisy["accuracy"]),
                "balanced_accuracy": float(res_noisy["balanced_accuracy"]),
                "f1": float(res_noisy["f1"]),
                "brier_score": float(res_noisy["brier_score"]),
                **diag,
                "min_eig_before_psd": float(psd_info["min_eig_before_psd"]),
                "psd_distortion_fro": float(psd_info["psd_distortion_fro"]),
                "transpile_time_s": float(t_transpile),
                "sim_time_s": float(t_sim),
                "kernel_time_s": float(res_noisy["kernel_time_s"]),
                "fit_time_s": float(res_noisy["fit_time_s"]),
                "predict_time_s": float(res_noisy["predict_time_s"]),
            }
            shot_rows.append(row_common)

            if eval_sim_to_real and shots == task.get("benchmark_shots"):
                benchmark_rows.append({**row_common, "protocol": "noisy_train_to_noisy_test"})
                if want_pred:
                    preds_cache["noisy_train_to_noisy_test"] = {
                        "y_pred": res_noisy["y_pred"].tolist(),
                        "decision_scores": res_noisy["decision_scores"].tolist(),
                    }
                # Ideal train Gram -> noisy hardware test Gram (sim-to-real transfer)
                K_tr_id_psd, _ = project_kernel_to_psd(K_tr_ideal)
                res_s2r = fit_and_eval_fqk_from_grams(
                    K_tr_id_psd,
                    y_train,
                    K_te_s,
                    y_test,
                    c_grid=c_grid,
                    cv_folds=cv_folds,
                    seed=seed,
                    sim_time_s=t_sim,
                    kernel_time_s=k_time,
                    return_predictions=True,
                )
                benchmark_rows.append(
                    {
                        **row_common,
                        "protocol": "ideal_train_to_noisy_test",
                        "roc_auc": float(res_s2r["roc_auc"]),
                        "accuracy": float(res_s2r["accuracy"]),
                        "balanced_accuracy": float(res_s2r["balanced_accuracy"]),
                        "f1": float(res_s2r["f1"]),
                        "brier_score": float(res_s2r["brier_score"]),
                        "kernel_time_s": float(res_s2r["kernel_time_s"]),
                        "fit_time_s": float(res_s2r["fit_time_s"]),
                        "predict_time_s": float(res_s2r["predict_time_s"]),
                    }
                )
                preds_cache["ideal_train_to_noisy_test"] = {
                    "y_pred": res_s2r["y_pred"].tolist(),
                    "decision_scores": res_s2r["decision_scores"].tolist(),
                }

    return {
        "backend_key": backend_key,
        "model_id": model_id,
        "seed": seed,
        "shot_rows": shot_rows,
        "benchmark_rows": benchmark_rows,
        "preds_cache": preds_cache,
        "geom_row": geom_row,
    }


def _run_tasks_spawn(
    worker_fn: Callable[[dict[str, Any]], Any],
    tasks: list[dict[str, Any]],
    n_jobs: int,
) -> list[Any]:
    """Fork-safe parallel executor using 'spawn' so Rust/Qiskit/Aer thread pools never deadlock."""
    if n_jobs <= 1 or len(tasks) <= 1:
        return [worker_fn(task) for task in tasks]
    results: list[Any] = [None] * len(tasks)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=int(n_jobs), mp_context=ctx) as pool:
        future_to_idx = {pool.submit(worker_fn, task): idx for idx, task in enumerate(tasks)}
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            results[idx] = future.result()
    return results


def _classical_rbf_hardware_worker(task: dict[str, Any]) -> dict[str, Any]:
    _configure_worker_blas_threads()
    res = evaluate_classical_rbf_on_split(
        task["X_train_raw"],
        task["y_train"],
        task["X_test_raw"],
        task["y_test"],
        seed=int(task["seed"]),
        c_grid=task["c_grid"],
        gamma_grid=task["gamma_grid"],
        cv_folds=int(task["cv_folds"]),
        return_predictions=True,
    )
    return {
        "split_tag": str(task["split_tag"]),
        "seed": int(task["seed"]),
        "metrics": {k: v for k, v in res.items() if k not in ("y_pred", "decision_scores")},
        "y_pred": res["y_pred"].tolist(),
        "decision_scores": res["decision_scores"].tolist(),
    }


# ---------------------------------------------------------------------------
# Subgroups 2 & 3 Combined Efficient Execution (Reusing Heron Probabilities!)
# ---------------------------------------------------------------------------


def run_subgroups2_and_3_offline(
    *,
    catalog: Sequence[HardwareCatalogEntry],
    backend_snapshots: dict[str, dict[str, Any]],
    patches: dict[str, dict[str, Any]],
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_holdout: np.ndarray,
    y_holdout: np.ndarray,
    encoder: str,
    dry_run: bool,
    n_jobs_effective: int,
    ref_metrics: dict[str, Any],
) -> dict[str, Any]:
    """Execute Subgroup 2 (Finite-Shot Ablation on Heron) and Subgroup 3 (Eagle r3 vs Heron)."""
    seeds = DRY_SEEDS if dry_run else DEFAULT_SEEDS
    shot_grid = DRY_SHOT_GRID if dry_run else FULL_SHOT_GRID
    benchmark_shots = 1024 if dry_run else 4096
    c_grid = DRY_C_GRID if dry_run else DEFAULT_C_GRID
    pqk_gamma_grid = DRY_PQK_GAMMA_GRID if dry_run else DEFAULT_PQK_GAMMA_GRID
    classical_gamma_grid = DRY_CLASSICAL_GAMMA_GRID if dry_run else DEFAULT_CLASSICAL_GAMMA_GRID
    cv_folds = 2 if dry_run else 5
    n_boot = 200 if dry_run else 1000

    pqk_n_train, pqk_n_test = (24, 24) if dry_run else (400, 1000)
    fqk_n_train, fqk_n_test = (24, 24) if dry_run else (100, 100)

    active_catalog = (
        [e for e in catalog if e.model_id in DRY_REPRESENTATIVE_MODELS] if dry_run else list(catalog)
    )

    # Pre-draw deterministic stratified splits per seed
    splits_pqk: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    splits_fqk: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for seed in seeds:
        X_tr_p, y_tr_p = sample_stratified(X_pool, y_pool, pqk_n_train, seed=seed)
        X_te_p, y_te_p = sample_stratified(X_holdout, y_holdout, pqk_n_test, seed=seed + 100)
        splits_pqk[seed] = (X_tr_p, y_tr_p, X_te_p, y_te_p)

        X_tr_f, y_tr_f = sample_stratified(X_pool, y_pool, fqk_n_train, seed=seed)
        X_te_f, y_te_f = sample_stratified(X_holdout, y_holdout, fqk_n_test, seed=seed + 100)
        splits_fqk[seed] = (X_tr_f, y_tr_f, X_te_f, y_te_f)

    # Build worker tasks:
    # - On 'heron': run full shot_grid + benchmark_shots (feeds BOTH Subgroup 2 & Subgroup 3 with zero duplicate sim!)
    # - On 'eagle_r3' and optional 'ibm_fez_twin': run benchmark_shots only (feeds Subgroup 3!)
    tasks: list[dict[str, Any]] = []
    for b_key, b_snap in backend_snapshots.items():
        is_heron = b_key == "heron"
        b_shots = shot_grid if is_heron else (benchmark_shots,)
        for entry in active_catalog:
            c_bytes = pickle.dumps(entry.circuit)
            for seed in seeds:
                X_tr, y_tr, X_te, y_te = splits_pqk[seed] if entry.kernel == "pqk" else splits_fqk[seed]
                tasks.append(
                    {
                        "model_id": entry.model_id,
                        "display_label": entry.display_label,
                        "family": entry.family,
                        "role": entry.role,
                        "kernel": entry.kernel,
                        "backend_key": b_key,
                        "backend_snapshot": b_snap,
                        "patch_info": patches[b_key],
                        "seed": seed,
                        "shot_grid": b_shots,
                        "benchmark_shots": benchmark_shots,
                        "eval_sim_to_real": True,
                        "compute_gram_geometry": bool(is_heron and entry.kernel == "fqk" and seed == seeds[0]),
                        "c_grid": c_grid,
                        "pqk_gamma_grid": pqk_gamma_grid,
                        "cv_folds": cv_folds,
                        "encoder": encoder,
                        "circuit_bytes": c_bytes,
                        "X_train_raw": X_tr,
                        "y_train": y_tr,
                        "X_test_raw": X_te,
                        "y_test": y_te,
                    }
                )

    t0_sim = time.perf_counter()
    results = _run_tasks_spawn(
        _hardware_eval_worker,
        tasks,
        n_jobs=n_jobs_effective,
    )
    sim_wall_s = time.perf_counter() - t0_sim

    # Classical RBF control on exact same PQK and FQK splits
    rbf_tasks: list[dict[str, Any]] = []
    for split_tag, split_map in (("pqk_split", splits_pqk), ("fqk_split", splits_fqk)):
        for seed in seeds:
            X_tr, y_tr, X_te, y_te = split_map[seed]
            rbf_tasks.append(
                {
                    "split_tag": split_tag,
                    "seed": seed,
                    "X_train_raw": X_tr,
                    "y_train": y_tr,
                    "X_test_raw": X_te,
                    "y_test": y_te,
                    "c_grid": c_grid,
                    "gamma_grid": classical_gamma_grid,
                    "cv_folds": cv_folds,
                }
            )
    rbf_results = _run_tasks_spawn(
        _classical_rbf_hardware_worker,
        rbf_tasks,
        n_jobs=n_jobs_effective,
    )

    # Collect per-seed rows
    shot_per_seed: list[dict[str, Any]] = []
    bench_per_seed: list[dict[str, Any]] = []
    fqk_geom_rows: list[dict[str, Any]] = []
    pred_store: dict[tuple[str, str, str, int], dict[str, Any]] = {}

    for r in results:
        if r["backend_key"] == "heron":
            shot_per_seed.extend(r["shot_rows"])
        bench_per_seed.extend(r["benchmark_rows"])
        if r["geom_row"] is not None:
            fqk_geom_rows.append(r["geom_row"])
        for proto, pdata in r["preds_cache"].items():
            pred_store[(r["backend_key"], r["model_id"], proto, int(r["seed"]))] = pdata

    # Add Classical RBF rows into benchmark per-seed table
    rbf_preds: dict[tuple[str, int], dict[str, Any]] = {}
    for rr in rbf_results:
        split_tag = rr["split_tag"]
        seed = int(rr["seed"])
        m = rr["metrics"]
        rbf_preds[(split_tag, seed)] = {
            "y_pred": rr["y_pred"],
            "decision_scores": rr["decision_scores"],
        }
        k_match = "pqk" if split_tag == "pqk_split" else "fqk"
        n_tr_val, n_te_val = (pqk_n_train, pqk_n_test) if k_match == "pqk" else (fqk_n_train, fqk_n_test)
        bench_per_seed.append(
            {
                "backend_key": "classical_cpu",
                "backend_name": "classical_cpu",
                "processor_family": "Classical",
                "model_id": f"classical_rbf_{k_match}_split",
                "display_label": f"Classical RBF ({k_match.upper()} split)",
                "family": "classical_control",
                "role": "classical_rbf",
                "kernel": k_match,
                "protocol": "classical_control",
                "seed": seed,
                "shots": "exact",
                "shots_numeric": float("inf"),
                "n_train": n_tr_val,
                "n_test": n_te_val,
                "roc_auc": float(m["roc_auc"]),
                "accuracy": float(m["accuracy"]),
                "balanced_accuracy": float(m["balanced_accuracy"]),
                "f1": float(m["f1"]),
                "brier_score": float(m["brier_score"]),
                "off_diag_var": math.nan,
                "empirical_shot_noise_floor": 0.0,
                "snr_shot": math.inf,
                "kernel_frobenius_rel_error": 0.0,
                "min_eig_before_psd": math.nan,
                "psd_distortion_fro": 0.0,
                "transpile_time_s": 0.0,
                "sim_time_s": 0.0,
                "kernel_time_s": 0.0,
                "fit_time_s": float(m["fit_time_s"]),
                "predict_time_s": float(m["predict_time_s"]),
            }
        )

    df_shot_raw = pd.DataFrame(shot_per_seed)
    df_bench_raw = pd.DataFrame(bench_per_seed)
    df_fqk_geom = pd.DataFrame(fqk_geom_rows)

    # Aggregate Subgroup 2 table (Table 2)
    table02_rows: list[dict[str, Any]] = []
    if not df_shot_raw.empty:
        grp_cols = ["backend_name", "model_id", "display_label", "kernel", "family", "shots", "shots_numeric"]
        for keys, grp in df_shot_raw.groupby(grp_cols, sort=False):
            b_name, mid, dlab, kern, fam, sh_str, sh_num = keys
            snr_vals = grp["snr_shot"].replace([np.inf, -np.inf], np.nan).dropna()
            table02_rows.append(
                {
                    "backend_name": b_name,
                    "model_id": mid,
                    "display_label": dlab,
                    "kernel": kern,
                    "family": fam,
                    "shots": sh_str,
                    "shots_numeric": sh_num,
                    "n_seeds": int(len(grp)),
                    "n_train": int(grp["n_train"].iloc[0]),
                    "n_test": int(grp["n_test"].iloc[0]),
                    "roc_auc_mean": float(grp["roc_auc"].mean()),
                    "roc_auc_std": float(grp["roc_auc"].std(ddof=0)),
                    "accuracy_mean": float(grp["accuracy"].mean()),
                    "accuracy_std": float(grp["accuracy"].std(ddof=0)),
                    "brier_score_mean": float(grp["brier_score"].mean()),
                    "off_diag_var_mean": float(grp["off_diag_var"].mean()),
                    "shot_noise_floor_mean": float(grp["empirical_shot_noise_floor"].mean()),
                    "snr_shot_mean": float(snr_vals.mean()) if not snr_vals.empty else math.inf,
                    "kernel_fro_rel_err_mean": float(grp["kernel_frobenius_rel_error"].mean()),
                    "min_eig_before_psd_mean": float(grp["min_eig_before_psd"].mean())
                    if grp["min_eig_before_psd"].notna().any()
                    else math.nan,
                    "psd_distortion_fro_mean": float(grp["psd_distortion_fro"].mean()),
                }
            )
    df_table02 = pd.DataFrame(table02_rows)
    if not df_table02.empty:
        df_table02 = df_table02.sort_values(["kernel", "model_id", "shots_numeric"]).reset_index(drop=True)

    # Aggregate Subgroup 3 table (Table 3) with 95% bootstrap CIs (seed 42) + Exp4/5 reference merge
    ref_seed = seeds[0]
    table03_rows: list[dict[str, Any]] = []
    if not df_bench_raw.empty:
        grp_cols3 = [
            "backend_key",
            "backend_name",
            "processor_family",
            "model_id",
            "display_label",
            "kernel",
            "family",
            "protocol",
        ]
        for keys, grp in df_bench_raw.groupby(grp_cols3, sort=False):
            b_key, b_name, p_fam, mid, dlab, kern, fam, proto = keys
            # Compute 95% bootstrap CI on seed 42 holdout predictions
            ci_low, ci_high, acc_low, acc_high = math.nan, math.nan, math.nan, math.nan
            y_te_ref = splits_pqk[ref_seed][3] if kern == "pqk" else splits_fqk[ref_seed][3]
            if b_key == "classical_cpu":
                split_tag = "pqk_split" if kern == "pqk" else "fqk_split"
                pinfo = rbf_preds.get((split_tag, ref_seed))
            else:
                pinfo = pred_store.get((b_key, mid, proto, ref_seed))
            if pinfo is not None:
                ci = bootstrap_ci(
                    y_te_ref,
                    np.asarray(pinfo["y_pred"], dtype=np.int64),
                    np.asarray(pinfo["decision_scores"], dtype=np.float64),
                    n_bootstrap=n_boot,
                    seed=ref_seed,
                )
                ci_low, ci_high = ci["roc_auc_ci_low"], ci["roc_auc_ci_high"]
                acc_low, acc_high = ci["accuracy_ci_low"], ci["accuracy_ci_high"]

            exp4_ref = ref_metrics.get("exp04_noiseless", {}).get(mid, {})
            exp5_ref = ref_metrics.get("exp05_cptp_lambda1", {}).get(mid, {})
            table03_rows.append(
                {
                    "backend_key": b_key,
                    "backend_name": b_name,
                    "processor_family": p_fam,
                    "model_id": mid,
                    "display_label": dlab,
                    "kernel": kern,
                    "family": fam,
                    "protocol": proto,
                    "shots": str(grp["shots"].iloc[0]),
                    "n_seeds": int(len(grp)),
                    "roc_auc_mean": float(grp["roc_auc"].mean()),
                    "roc_auc_std": float(grp["roc_auc"].std(ddof=0)),
                    "roc_auc_ci95_low": float(ci_low),
                    "roc_auc_ci95_high": float(ci_high),
                    "accuracy_mean": float(grp["accuracy"].mean()),
                    "accuracy_std": float(grp["accuracy"].std(ddof=0)),
                    "accuracy_ci95_low": float(acc_low),
                    "accuracy_ci95_high": float(acc_high),
                    "brier_score_mean": float(grp["brier_score"].mean()),
                    "exp04_noiseless_auc": float(exp4_ref.get("roc_auc_mean", math.nan)),
                    "exp05_cptp_l1_auc": float(exp5_ref.get("roc_auc_mean", math.nan)),
                    "transpile_time_s_mean": float(grp["transpile_time_s"].mean()),
                    "sim_time_s_mean": float(grp["sim_time_s"].mean()),
                    "kernel_time_s_mean": float(grp["kernel_time_s"].mean()),
                    "fit_time_s_mean": float(grp["fit_time_s"].mean()),
                    "predict_time_s_mean": float(grp["predict_time_s"].mean()),
                }
            )
    df_table03 = pd.DataFrame(table03_rows)

    # Paired McNemar tests on seed 42 (Pareto vs Single-Obj, Pareto vs Fixed, Quantum vs Classical RBF)
    mcnemar_rows: list[dict[str, Any]] = []
    pair_specs = [
        ("pqk", "ga_pqk_pareto3d_knee", "ga_pqk_single_obj_best", "pareto_vs_single_obj"),
        ("pqk", "ga_pqk_pareto3d_knee", "fixed_pqk_zz_linear_r1", "pareto_vs_fixed"),
        ("pqk", "ga_pqk_pareto3d_knee", "classical_rbf", "quantum_vs_classical_rbf"),
        ("fqk", "ga_fqk_pareto3d_knee", "ga_fqk_single_obj_best", "pareto_vs_single_obj"),
        ("fqk", "ga_fqk_pareto3d_knee", "fixed_fqk_zz_linear_r1", "pareto_vs_fixed"),
        ("fqk", "ga_fqk_pareto3d_knee", "fixed_fqk_zz_linear_r3", "pareto_vs_deep_fixed"),
        ("fqk", "ga_fqk_pareto3d_knee", "classical_rbf", "quantum_vs_classical_rbf"),
    ]
    for b_key in backend_snapshots.keys():
        for proto in ("noisy_train_to_noisy_test", "ideal_train_to_noisy_test"):
            for kern, m_a, m_b, comp_type in pair_specs:
                pa = pred_store.get((b_key, m_a, proto, ref_seed))
                if m_b == "classical_rbf":
                    pb = rbf_preds.get(("pqk_split" if kern == "pqk" else "fqk_split", ref_seed))
                else:
                    pb = pred_store.get((b_key, m_b, proto, ref_seed))
                if pa is None or pb is None:
                    continue
                y_te_ref = splits_pqk[ref_seed][3] if kern == "pqk" else splits_fqk[ref_seed][3]
                mc = exact_mcnemar_test(
                    y_te_ref,
                    np.asarray(pa["y_pred"], dtype=np.int64),
                    np.asarray(pb["y_pred"], dtype=np.int64),
                )
                mcnemar_rows.append(
                    {
                        "backend_key": b_key,
                        "protocol": proto,
                        "kernel": kern,
                        "comparison_type": comp_type,
                        "model_a": m_a,
                        "model_b": m_b,
                        "seed": ref_seed,
                        **mc,
                    }
                )
    df_mcnemar = pd.DataFrame(mcnemar_rows)

    # Structured highlights for exp06_summary.json
    shot_highlights = _compute_shot_highlights(df_table02, benchmark_shots=benchmark_shots)
    fakebackend_highlights = _compute_fakebackend_highlights(df_table03)

    return {
        "table02": df_table02,
        "table03": df_table03,
        "shot_per_seed": df_shot_raw,
        "bench_per_seed": df_bench_raw,
        "fqk_gram_geometry": df_fqk_geom,
        "mcnemar_tests": df_mcnemar,
        "shot_highlights": shot_highlights,
        "fakebackend_highlights": fakebackend_highlights,
        "sim_wall_time_s": float(sim_wall_s),
    }


def _compute_shot_highlights(
    df_table02: pd.DataFrame, *, benchmark_shots: int | None = None
) -> dict[str, Any]:
    """Derive Subgroup 2 finite-shot highlights from table02 DataFrame."""
    shot_highlights: dict[str, Any] = {}
    if df_table02 is None or df_table02.empty or "kernel" not in df_table02.columns:
        return shot_highlights
    if benchmark_shots is None:
        finite_shots = pd.to_numeric(df_table02["shots"], errors="coerce").dropna()
        benchmark_shots = int(finite_shots.max()) if not finite_shots.empty else 4096
    for kern in ("pqk", "fqk"):
        sub = df_table02[df_table02["kernel"] == kern]
        if sub.empty:
            continue
        shots_str = sub["shots"].astype(str)
        low_s = sub[shots_str == "64"]
        hi_s = sub[shots_str == str(benchmark_shots)]
        if hi_s.empty:
            finite_sub = sub[shots_str != "inf"]
            if not finite_sub.empty:
                max_sh = pd.to_numeric(finite_sub["shots"], errors="coerce").max()
                if pd.notna(max_sh):
                    hi_s = finite_sub[pd.to_numeric(finite_sub["shots"], errors="coerce") == max_sh]
        shot_highlights[kern] = {
            "best_at_benchmark_shots": (
                hi_s.sort_values("roc_auc_mean", ascending=False).iloc[0].to_dict()
                if not hi_s.empty
                else None
            ),
            "mean_snr_at_64_shots": float(
                low_s["snr_shot_mean"].replace([np.inf, -np.inf], np.nan).mean()
            )
            if not low_s.empty
            else None,
            "mean_snr_at_benchmark_shots": float(
                hi_s["snr_shot_mean"].replace([np.inf, -np.inf], np.nan).mean()
            )
            if not hi_s.empty
            else None,
        }
    return shot_highlights


def _compute_fakebackend_highlights(df_table03: pd.DataFrame) -> dict[str, Any]:
    """Derive Subgroup 3 calibrated FakeBackend highlights from table03 DataFrame."""
    fakebackend_highlights: dict[str, Any] = {}
    if df_table03 is None or df_table03.empty or "backend_key" not in df_table03.columns:
        return fakebackend_highlights
    for b_key in df_table03["backend_key"].dropna().unique():
        sub = df_table03[df_table03["backend_key"] == b_key]
        if sub.empty:
            continue
        best_row = sub.sort_values("roc_auc_mean", ascending=False).iloc[0]
        fakebackend_highlights[str(b_key)] = {
            "best_model_id": str(best_row["model_id"]),
            "best_protocol": str(best_row["protocol"]),
            "best_roc_auc_mean": float(best_row["roc_auc_mean"]),
            "best_accuracy_mean": float(best_row["accuracy_mean"]),
        }
    return fakebackend_highlights


# ---------------------------------------------------------------------------
# Subgroup 4: Real IBM QPU Validation (Preflight, Submit, Persist, Analyze)
# ---------------------------------------------------------------------------


def _resolve_qpu_model_selection(
    catalog: Sequence[HardwareCatalogEntry],
    *,
    qpu_part: str = "all",
    qpu_models: Sequence[str] | None = None,
) -> tuple[list[HardwareCatalogEntry], list[HardwareCatalogEntry]]:
    """Select Part 4A (PQK) and Part 4B (FQK) models respecting --qpu-part and --qpu-models."""
    by_id = {e.model_id: e for e in catalog}
    pqk_ids = list(QPU_PART4A_PQK_MODELS) if qpu_part in ("pqk", "all") else []
    fqk_ids = list(QPU_PART4B_FQK_MODELS) if qpu_part in ("fqk", "all") else []

    if qpu_models:
        wanted = {m.strip() for m in qpu_models if m.strip()}
        pqk_ids = [m for m in pqk_ids if m in wanted]
        fqk_ids = [m for m in fqk_ids if m in wanted]

    pqk_entries = [by_id[m] for m in pqk_ids if m in by_id]
    fqk_entries = [by_id[m] for m in fqk_ids if m in by_id]
    return pqk_entries, fqk_entries


def estimate_qpu_job_seconds(
    *,
    n_circuits: int,
    shots: int,
    circuit_duration_us: float,
    rep_delay_s: float = DEFAULT_REP_DELAY_S,
    overhead_factor: float = QPU_ESTIMATE_OVERHEAD_FACTOR,
) -> float:
    """Estimate QPU wall-time seconds from circuit count, shots, live rep_delay, and 20% overhead."""
    per_shot_s = max(1e-6, float(rep_delay_s)) + max(0.0, float(circuit_duration_us) * 1e-6)
    return float(n_circuits * shots * per_shot_s * float(overhead_factor))


def build_qpu_preflight_plan(
    *,
    catalog: Sequence[HardwareCatalogEntry],
    backend_or_snapshot: Any,
    patch_info: dict[str, Any],
    qpu_part: str = "all",
    qpu_models: Sequence[str] | None = None,
    max_qpu_seconds: float = DEFAULT_MAX_QPU_SECONDS,
    output_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Transpile Subgroup 4 QPU circuits, calculate exact budget, save qpu_preflight_plan.json."""
    snap = (
        backend_or_snapshot
        if isinstance(backend_or_snapshot, dict)
        else extract_backend_calibration_snapshot(backend_or_snapshot, source="qpu_preflight")
    )
    rep_delay_s = float(snap.get("rep_delay_s") or DEFAULT_REP_DELAY_S)
    pqk_entries, fqk_entries = _resolve_qpu_model_selection(
        catalog, qpu_part=qpu_part, qpu_models=qpu_models
    )

    n_pqk_events = (12 if dry_run else QPU_PART4A_N_TRAIN) + (12 if dry_run else QPU_PART4A_N_TEST)
    pqk_shots = 128 if dry_run else QPU_PART4A_SHOTS
    n_fqk_events = 6 if dry_run else QPU_PART4B_N_SAMPLES
    n_fqk_pairs = n_fqk_events * (n_fqk_events + 1) // 2
    fqk_shots = 128 if dry_run else QPU_PART4B_SHOTS

    two_q_name = str(snap.get("two_qubit_gate", "cz"))
    jobs: list[dict[str, Any]] = []

    for entry in pqk_entries:
        basis_qcs = build_pqk_basis_circuits(entry.circuit, num_qubits=NUM_QUBITS)
        max_dur_us = 0.0
        max_depth = 0
        max_2q = 0
        for basis in ("Z", "X", "Y"):
            _, compact_qc, active_phys = transpile_circuit_for_hardware_patch(
                basis_qcs[basis], backend_or_snapshot, patch_info
            )
            dur = estimate_circuit_duration_us(compact_qc, snap, active_phys)
            max_dur_us = max(max_dur_us, dur)
            max_depth = max(max_depth, int(compact_qc.depth()))
            max_2q = max(max_2q, int(compact_qc.count_ops().get(two_q_name, 0)))

        n_circuits = 3 * n_pqk_events
        est_s = estimate_qpu_job_seconds(
            n_circuits=n_circuits,
            shots=pqk_shots,
            circuit_duration_us=max_dur_us,
            rep_delay_s=rep_delay_s,
        )
        jobs.append(
            {
                "job_tag": f"pqk__{entry.model_id}",
                "qpu_part": "pqk",
                "model_id": entry.model_id,
                "display_label": entry.display_label,
                "n_events": n_pqk_events,
                "n_pubs": 3,
                "n_circuits": n_circuits,
                "shots": pqk_shots,
                "transpiled_depth": max_depth,
                "native_2q_count": max_2q,
                "circuit_duration_us": float(max_dur_us),
                "estimated_qpu_seconds": float(est_s),
            }
        )

    for entry in fqk_entries:
        cu_qc = build_fqk_compute_uncompute_circuit(entry.circuit, num_qubits=NUM_QUBITS)
        _, compact_qc, active_phys = transpile_circuit_for_hardware_patch(
            cu_qc, backend_or_snapshot, patch_info
        )
        dur = estimate_circuit_duration_us(compact_qc, snap, active_phys)
        est_s = estimate_qpu_job_seconds(
            n_circuits=n_fqk_pairs,
            shots=fqk_shots,
            circuit_duration_us=dur,
            rep_delay_s=rep_delay_s,
        )
        jobs.append(
            {
                "job_tag": f"fqk__{entry.model_id}",
                "qpu_part": "fqk",
                "model_id": entry.model_id,
                "display_label": entry.display_label,
                "n_events": n_fqk_events,
                "n_pubs": 1,
                "n_circuits": n_fqk_pairs,
                "shots": fqk_shots,
                "transpiled_depth": int(compact_qc.depth()),
                "native_2q_count": int(compact_qc.count_ops().get(two_q_name, 0)),
                "circuit_duration_us": float(dur),
                "estimated_qpu_seconds": float(est_s),
            }
        )

    total_est_s = float(sum(j["estimated_qpu_seconds"] for j in jobs))
    total_circuits = int(sum(j["n_circuits"] for j in jobs))
    within_budget = bool(total_est_s <= float(max_qpu_seconds) + 1e-9)

    plan = {
        "experiment": EXPERIMENT_NAME,
        "backend_name": str(snap["backend_name"]),
        "processor_family": str(snap["processor_family"]),
        "selected_physical_qubits": [int(q) for q in patch_info["physical_qubits"]],
        "patch_mean_t2_us": float(patch_info["mean_t2_us"]),
        "rep_delay_us": float(rep_delay_s * 1e6),
        "overhead_factor": float(QPU_ESTIMATE_OVERHEAD_FACTOR),
        "qpu_part": qpu_part,
        "max_qpu_seconds": float(max_qpu_seconds),
        "total_jobs": len(jobs),
        "total_circuits": total_circuits,
        "total_estimated_qpu_seconds": total_est_s,
        "within_budget": within_budget,
        "jobs": jobs,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    plan_path = output_dir / "qpu_preflight_plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(_json_safe(plan), indent=2) + "\n", encoding="utf-8")

    # Print concise preflight table
    print(f"\n[{EXPERIMENT_NAME}] QPU Preflight Plan ({plan['backend_name']}):")
    print(
        f"  Patch: {plan['selected_physical_qubits']} | rep_delay={plan['rep_delay_us']:.1f} us | "
        f"budget={plan['max_qpu_seconds']:.1f} s"
    )
    print(f"  {'Job Tag':34s} {'Part':5s} {'Ckts':6s} {'Shots':6s} {'2Q':4s} {'Dur(us)':8s} {'Est(s)':8s}")
    for j in jobs:
        print(
            f"  {j['job_tag']:34s} {j['qpu_part']:5s} {j['n_circuits']:6d} {j['shots']:6d} "
            f"{j['native_2q_count']:4d} {j['circuit_duration_us']:8.2f} {j['estimated_qpu_seconds']:8.2f}"
        )
    print(
        f"  TOTAL: {total_circuits} circuits | estimated={total_est_s:.2f} s / "
        f"limit={float(max_qpu_seconds):.2f} s | within_budget={within_budget}\n"
    )

    if not within_budget:
        raise RuntimeError(
            f"QPU preflight budget exceeded: estimated {total_est_s:.2f} s > "
            f"--max-qpu-seconds {float(max_qpu_seconds):.2f} s. Reduce --qpu-part or --qpu-models."
        )
    return plan


_PRIMITIVE_QPY_OPS: frozenset[str] = frozenset(
    {
        "rx",
        "ry",
        "rz",
        "h",
        "x",
        "y",
        "z",
        "s",
        "sdg",
        "t",
        "tdg",
        "sx",
        "sxdg",
        "cx",
        "cz",
        "cy",
        "ecr",
        "swap",
        "p",
        "u",
        "u1",
        "u2",
        "u3",
        "rxx",
        "ryy",
        "rzz",
        "crx",
        "cry",
        "crz",
        "cp",
        "measure",
        "barrier",
        "reset",
        "id",
    }
)
_PARAM_BRACKET_RE = re.compile(r"^([A-Za-z]+)\[(\d+)\]$")
_PARAM_SCALAR_RE = re.compile(r"^([A-Za-z]+)_(\d+)$")


def _parse_param_prefix_and_index(name: str) -> tuple[str, int]:
    """Extract (prefix, index) from either bracket (x[0], b[3]) or scalar (x_0, b_3) parameter names."""
    m = _PARAM_BRACKET_RE.match(name)
    if m:
        return m.group(1), int(m.group(2))
    m = _PARAM_SCALAR_RE.match(name)
    if m:
        return m.group(1), int(m.group(2))
    digits = "".join(c for c in name if c.isdigit())
    prefix = "".join(c for c in name if c.isalpha())
    return prefix, int(digits)


def _sympy_to_qiskit_expr(expr: Any, name_to_param: dict[str, Parameter]) -> Any:
    """Rebuild a Qiskit ParameterExpression from a SymPy AST with clean QPY replay history."""
    if getattr(expr, "is_Number", False) or getattr(expr, "is_number", False):
        return float(expr.evalf())
    if getattr(expr, "is_Symbol", False):
        return name_to_param[str(expr)]
    if isinstance(expr, sympy.Add):
        acc = _sympy_to_qiskit_expr(expr.args[0], name_to_param)
        for arg in expr.args[1:]:
            acc = acc + _sympy_to_qiskit_expr(arg, name_to_param)
        return acc
    if isinstance(expr, sympy.Mul):
        acc = _sympy_to_qiskit_expr(expr.args[0], name_to_param)
        for arg in expr.args[1:]:
            acc = acc * _sympy_to_qiskit_expr(arg, name_to_param)
        return acc
    if isinstance(expr, sympy.Pow):
        base = _sympy_to_qiskit_expr(expr.args[0], name_to_param)
        exponent = _sympy_to_qiskit_expr(expr.args[1], name_to_param)
        return base**exponent
    if isinstance(expr, sympy.sin):
        return _sympy_to_qiskit_expr(expr.args[0], name_to_param).sin()
    if isinstance(expr, sympy.cos):
        return _sympy_to_qiskit_expr(expr.args[0], name_to_param).cos()
    if isinstance(expr, sympy.tan):
        return _sympy_to_qiskit_expr(expr.args[0], name_to_param).tan()
    if isinstance(expr, sympy.exp):
        return _sympy_to_qiskit_expr(expr.args[0], name_to_param).exp()
    if isinstance(expr, sympy.log):
        return _sympy_to_qiskit_expr(expr.args[0], name_to_param).log()
    if isinstance(expr, sympy.Abs):
        return abs(_sympy_to_qiskit_expr(expr.args[0], name_to_param))
    raise ValueError(f"Unsupported SymPy expression node for QPY export: {type(expr).__name__}")


def _substitute_expr_with_scalar_params(
    val: Any,
    scalar_map: dict[Parameter, Parameter],
) -> Any:
    """Substitute ParameterVectorElements with independent scalar Parameters cleanly for QPY."""
    if isinstance(val, Parameter):
        return scalar_map.get(val, val)
    if isinstance(val, ParameterExpression):
        sub_map = {p: scalar_map[p] for p in val.parameters if p in scalar_map}
        new_expr = val.subs(sub_map) if sub_map else val
        if not new_expr.parameters:
            return float(new_expr)
        sym_expr = sympy.sympify(str(new_expr._symbol_expr))
        name_to_param = {p.name: p for p in new_expr.parameters}
        return _sympy_to_qiskit_expr(sym_expr, name_to_param)
    return val


def convert_circuit_to_scalar_parameters(qc: QuantumCircuit) -> QuantumCircuit:
    """Convert ParameterVectorElements (x[i], a[i], b[i]) to independent scalar Parameters (x_i, a_i, b_i).

    Decomposes composite blueprint gates first and rebuilds ParameterExpressions cleanly so
    QPY export to Qiskit 2.x produces zero partial-ParameterVector warnings even when
    optimization_level=3 eliminates a subset of parameters.
    """
    work = qc
    for _ in range(4):
        has_composite = any(
            inst.operation.name not in _PRIMITIVE_QPY_OPS
            and getattr(inst.operation, "definition", None) is not None
            for inst in work.data
        )
        if not has_composite:
            break
        work = work.decompose()

    scalar_map: dict[Parameter, Parameter] = {}
    name_registry: dict[str, Parameter] = {}
    for p in sorted(work.parameters, key=lambda item: item.name):
        nm = p.name
        m = _PARAM_BRACKET_RE.match(nm)
        scalar_name = f"{m.group(1)}_{int(m.group(2))}" if m else nm
        if scalar_name not in name_registry:
            name_registry[scalar_name] = Parameter(scalar_name)
        scalar_map[p] = name_registry[scalar_name]

    out = QuantumCircuit(work.num_qubits, work.num_clbits, name=work.name)
    out.global_phase = _substitute_expr_with_scalar_params(work.global_phase, scalar_map)
    for inst in work.data:
        op = inst.operation.copy()
        if getattr(op, "params", None):
            op.params = [
                _substitute_expr_with_scalar_params(par, scalar_map) for par in op.params
            ]
        qargs = [out.qubits[work.find_bit(q).index] for q in inst.qubits]
        cargs = [out.clbits[work.find_bit(c).index] for c in inst.clbits]
        out.append(op, qargs, cargs)
    return out


def _extract_counts_from_pub_result(pub_result: Any, idx: int) -> dict[str, int]:
    """Extract bitstring counts dict from a Qiskit SamplerV2 PubResult at parameter index idx."""
    join_fn = getattr(pub_result, "join_data", None)
    bitarray = None
    if callable(join_fn):
        try:
            bitarray = join_fn()
        except Exception:
            bitarray = None
    if bitarray is None:
        data = pub_result.data
        bitarray = getattr(data, "meas", None)
        if bitarray is None:
            bitarray = getattr(data, "c", None)
        if bitarray is None:
            vals = list(data.values()) if hasattr(data, "values") else []
            if not vals:
                raise RuntimeError("SamplerV2 PubResult contains no classical measurement BitArray.")
            bitarray = vals[0]
    if hasattr(bitarray, "get_counts"):
        try:
            return {str(k): int(v) for k, v in dict(bitarray.get_counts(idx)).items()}
        except TypeError:
            return {str(k): int(v) for k, v in dict(bitarray[idx].get_counts()).items()}
    return {str(k): int(v) for k, v in dict(bitarray[idx].get_counts()).items()}


def _parse_usage_seconds(payload: Any) -> float | None:
    """Parse billed QPU seconds prioritizing qpu_charge_time_seconds, quantum_seconds, seconds."""
    if payload is None:
        return None
    if isinstance(payload, (int, float)) and not isinstance(payload, bool):
        val = float(payload)
        return val if math.isfinite(val) else None
    if isinstance(payload, dict):
        usage = payload.get("usage")
        if isinstance(usage, dict):
            for key in ("qpu_charge_time_seconds", "quantum_seconds", "seconds"):
                val = usage.get(key)
                if val is not None and not isinstance(val, bool):
                    try:
                        fval = float(val)
                        if math.isfinite(fval):
                            return fval
                    except (TypeError, ValueError):
                        pass
        for key in ("qpu_charge_time_seconds", "quantum_seconds", "seconds"):
            val = payload.get(key)
            if val is not None and not isinstance(val, bool):
                try:
                    fval = float(val)
                    if math.isfinite(fval):
                        return fval
                except (TypeError, ValueError):
                    pass
    return None


def _extract_job_quantum_seconds(job: Any) -> float | None:
    """Safely extract actual billed QPU seconds from Runtime 0.52+ or legacy job objects/dicts."""
    if isinstance(job, dict):
        return _parse_usage_seconds(job)

    metrics_fn = getattr(job, "metrics", None)
    if callable(metrics_fn):
        try:
            parsed = _parse_usage_seconds(metrics_fn())
            if parsed is not None:
                return parsed
        except Exception:
            pass

    usage_fn = getattr(job, "usage", None)
    if callable(usage_fn):
        try:
            parsed = _parse_usage_seconds(usage_fn())
            if parsed is not None:
                return parsed
        except Exception:
            pass

    return None


def _build_sampler_v2(backend: Any, *, sampler_cls: Any = None) -> tuple[Any, bool]:
    """Instantiate SamplerV2(mode=backend) with XY4 dynamical decoupling when supported."""
    if sampler_cls is None:
        from qiskit_ibm_runtime import SamplerV2

        sampler_cls = SamplerV2
    sampler = sampler_cls(mode=backend)
    dd_enabled = False
    try:
        opts = getattr(sampler, "options", None)
        dd = getattr(opts, "dynamical_decoupling", None)
        if dd is not None:
            dd.enable = True
            dd.sequence_type = "XY4"
            dd_enabled = True
    except Exception:
        dd_enabled = False
    return sampler, dd_enabled


def _order_param_array_for_circuit(
    isa_qc: QuantumCircuit,
    X: np.ndarray,
    *,
    is_compute_uncompute: bool = False,
    X_b: np.ndarray | None = None,
) -> np.ndarray:
    """Align parameter columns to isa_qc.parameters order for both bracket (x[i]) and scalar (x_i) names."""
    params = list(isa_qc.parameters)
    n_rows = X.shape[0]
    arr = np.empty((n_rows, len(params)), dtype=np.float64)
    for col_i, p in enumerate(params):
        prefix, idx = _parse_param_prefix_and_index(p.name)
        if is_compute_uncompute and prefix == "b":
            assert X_b is not None
            arr[:, col_i] = X_b[:, idx]
        else:
            arr[:, col_i] = X[:, idx]
    return arr


def _bridge_cli_path_arg(path: Path) -> str:
    """Return a repo-relative POSIX path for CLI arguments when inside the repository."""
    if not path.is_absolute():
        return path.as_posix()
    resolved = path.resolve()
    for base in (REPO_ROOT.resolve(), Path.cwd().resolve()):
        try:
            return resolved.relative_to(base).as_posix()
        except ValueError:
            continue
    return path.as_posix()


def _run_isolated_qpu_bridge_job(
    *,
    job_tag: str,
    backend_name: str,
    selected_physical_qubits: Sequence[int],
    shots: int,
    logical_pub_circuits: Sequence[tuple[str, QuantumCircuit, np.ndarray, Sequence[str]]],
    bridge_tmp_dir: Path,
    enable_dd: bool = True,
) -> dict[str, Any]:
    """Execute one QPU job inside an isolated Qiskit 2.x / Runtime 0.40+ uv subprocess."""
    bridge_tmp_dir.mkdir(parents=True, exist_ok=True)
    created_files: list[Path] = []
    npz_arrays: dict[str, np.ndarray] = {}
    pub_entries: list[dict[str, Any]] = []

    for pub_idx, (label, logical_qc, param_matrix, param_names) in enumerate(logical_pub_circuits):
        scalar_qc = convert_circuit_to_scalar_parameters(logical_qc)
        qpy_path = bridge_tmp_dir / f"{job_tag}__pub{pub_idx}_{label}.qpy"
        save_circuit_qpy(scalar_qc, qpy_path)
        created_files.append(qpy_path)

        param_key = f"pub_{pub_idx}"
        mat = np.ascontiguousarray(param_matrix, dtype=np.float64)
        npz_arrays[param_key] = mat
        pub_entries.append(
            {
                "label": str(label),
                "qpy_path": to_repo_relative_path(qpy_path, fallback_base=bridge_tmp_dir),
                "param_key": param_key,
                "param_names": [str(nm) for nm in param_names],
                "n_events": int(mat.shape[0]),
            }
        )

    params_npz_path = bridge_tmp_dir / f"{job_tag}__params.npz"
    np.savez_compressed(params_npz_path, **npz_arrays)
    created_files.append(params_npz_path)

    request_path = bridge_tmp_dir / f"{job_tag}__request.json"
    response_path = bridge_tmp_dir / f"{job_tag}__response.json"
    created_files.extend([request_path, response_path])

    request_payload = {
        "job_tag": str(job_tag),
        "backend_name": str(backend_name),
        "selected_physical_qubits": [int(q) for q in selected_physical_qubits],
        "shots": int(shots),
        "enable_dd": bool(enable_dd),
        "dd_sequence_type": "XY4",
        "optimization_level": int(HARDWARE_TRANSPILER_OPT_LEVEL),
        "seed_transpiler": int(HARDWARE_TRANSPILER_SEED),
        "params_npz_path": to_repo_relative_path(params_npz_path, fallback_base=bridge_tmp_dir),
        "pubs": pub_entries,
    }
    request_path.write_text(json.dumps(_json_safe(request_payload), indent=2) + "\n", encoding="utf-8")

    cmd = [
        "uv",
        "run",
        "--isolated",
        "--no-project",
        "--with",
        "qiskit>=2.0",
        "--with",
        "qiskit-ibm-runtime>=0.40",
        "--with",
        "python-dotenv",
        "--with",
        "numpy",
        "python",
        "ga_qsvm/experiments/ibm_qpu_bridge.py",
        "--request",
        _bridge_cli_path_arg(request_path),
        "--response",
        _bridge_cli_path_arg(response_path),
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

    if not response_path.is_file():
        raise RuntimeError(
            f"Isolated IBM QPU bridge exited cleanly but did not produce response JSON for '{job_tag}'."
        )
    response = json.loads(response_path.read_text(encoding="utf-8"))

    # Clean up temporary bridge artifacts on success
    for fpath in created_files:
        if fpath.is_file():
            fpath.unlink(missing_ok=True)
    try:
        if bridge_tmp_dir.is_dir() and not any(bridge_tmp_dir.iterdir()):
            bridge_tmp_dir.rmdir()
    except OSError:
        pass

    return response


def prepare_qpu_splits(
    X_pool: np.ndarray,
    y_pool: np.ndarray,
    X_holdout: np.ndarray,
    y_holdout: np.ndarray,
    *,
    encoder: str = DEFAULT_ENCODER,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Prepare fixed deterministic leak-free Subgroup 4 splits (Part 4A PQK 60/60 + 1000 ideal; Part 4B FQK 16)."""
    n_tr_pqk = 12 if dry_run else QPU_PART4A_N_TRAIN
    n_te_pqk = 12 if dry_run else QPU_PART4A_N_TEST
    n_tr_sim2real = 36 if dry_run else QPU_PART4A_SIM_TO_REAL_N_TRAIN
    n_fqk = 6 if dry_run else QPU_PART4B_N_SAMPLES

    X_tr_60, y_tr_60 = sample_stratified(X_pool, y_pool, n_tr_pqk, seed=QPU_SEED)
    X_te_60, y_te_60 = sample_stratified(X_holdout, y_holdout, n_te_pqk, seed=QPU_SEED)
    X_tr_1k, y_tr_1k = sample_stratified(X_pool, y_pool, n_tr_sim2real, seed=QPU_SEED)

    # Fit angular scaler strictly on the QPU training set (zero holdout leakage!)
    scaler_pqk = Pipeline([("angular_scaler", make_angular_scaler(encoder, seed=QPU_SEED))])
    X_tr_60_ang = scaler_pqk.fit_transform(X_tr_60)
    X_te_60_ang = scaler_pqk.transform(X_te_60)
    X_tr_1k_ang = scaler_pqk.transform(X_tr_1k)

    # Part 4B FQK balanced 16 events (8 Signal, 8 Background from holdout_10k, seed=42)
    X_fqk_raw, y_fqk = sample_stratified(X_holdout, y_holdout, n_fqk, seed=QPU_SEED)
    # Fit angular scaler strictly on training pool (quantum_pool_5k, never holdout!)
    scaler_fqk = Pipeline([("angular_scaler", make_angular_scaler(encoder, seed=QPU_SEED))])
    scaler_fqk.fit(X_tr_1k)
    X_fqk_ang = scaler_fqk.transform(X_fqk_raw)

    return {
        "pqk": {
            "X_train_60_raw": X_tr_60,
            "y_train_60": y_tr_60,
            "X_test_60_raw": X_te_60,
            "y_test_60": y_te_60,
            "X_train_60_ang": X_tr_60_ang,
            "X_test_60_ang": X_te_60_ang,
            "X_train_1k_ang": X_tr_1k_ang,
            "y_train_1k": y_tr_1k,
        },
        "fqk": {
            "X_raw": X_fqk_raw,
            "X_ang": X_fqk_ang,
            "y": y_fqk,
        },
    }


def run_qpu_submit(
    *,
    catalog: Sequence[HardwareCatalogEntry],
    backend: Any,
    patch_info: dict[str, Any],
    qpu_splits: dict[str, Any],
    output_dir: Path,
    run_qpu: bool,
    qpu_part: str = "all",
    qpu_models: Sequence[str] | None = None,
    max_qpu_seconds: float = DEFAULT_MAX_QPU_SECONDS,
    force_qpu: bool = False,
    dry_run: bool = False,
    sampler_cls: Any = None,
) -> dict[str, Any]:
    """Submit real IBM QPU jobs via SamplerV2 with strict quota guard and immediate disk persistence."""
    if not run_qpu:
        raise RuntimeError(
            "Refusing to submit IBM QPU jobs because --run-qpu was not explicitly passed. "
            "Run --stage qpu-preflight first, then pass --stage qpu-submit --run-qpu."
        )

    plan = build_qpu_preflight_plan(
        catalog=catalog,
        backend_or_snapshot=backend,
        patch_info=patch_info,
        qpu_part=qpu_part,
        qpu_models=qpu_models,
        max_qpu_seconds=max_qpu_seconds,
        output_dir=output_dir,
        dry_run=dry_run,
    )

    qpu_raw_dir = output_dir / "qpu_raw"
    qpu_raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = qpu_raw_dir / "qpu_jobs_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"experiment": EXPERIMENT_NAME, "jobs": {}}

    by_id = {e.model_id: e for e in catalog}
    pending_jobs = []
    for job_spec in plan["jobs"]:
        jtag = str(job_spec["job_tag"])
        npz_path = qpu_raw_dir / f"{jtag}.npz"
        if npz_path.is_file() and not force_qpu:
            print(f"[{EXPERIMENT_NAME}] Skipping already-persisted QPU job '{jtag}' (use --force-qpu to re-run).")
            continue
        pending_jobs.append(job_spec)

    est_remaining = float(sum(j["estimated_qpu_seconds"] for j in pending_jobs))
    if est_remaining > float(max_qpu_seconds) + 1e-9:
        raise RuntimeError(
            f"Remaining QPU jobs require {est_remaining:.2f} s > --max-qpu-seconds {float(max_qpu_seconds):.2f} s."
        )

    if not pending_jobs:
        print(f"[{EXPERIMENT_NAME}] All requested QPU jobs are already persisted in qpu_raw/.")
        return manifest

    use_isolated_bridge = sampler_cls is None
    sampler: Any = None
    default_dd_enabled = False
    if not use_isolated_bridge:
        sampler, default_dd_enabled = _build_sampler_v2(backend, sampler_cls=sampler_cls)

    raw_bname = getattr(backend, "name", None)
    backend_name = str(raw_bname() if callable(raw_bname) else (raw_bname or plan["backend_name"]))
    bridge_tmp_dir = qpu_raw_dir / "_bridge_tmp"

    for job_spec in pending_jobs:
        jtag = str(job_spec["job_tag"])
        part = str(job_spec["qpu_part"])
        model_id = str(job_spec["model_id"])
        shots = int(job_spec["shots"])
        entry = by_id[model_id]
        t_submit = dt.datetime.now(dt.timezone.utc).isoformat()
        t0 = time.perf_counter()

        qiskit_bridge_version: str | None = None
        runtime_bridge_version: str | None = None
        pub_transpiled_stats: list[dict[str, Any]] | None = None
        dd_enabled = default_dd_enabled

        if part == "pqk":
            X_all = np.vstack([qpu_splits["pqk"]["X_train_60_ang"], qpu_splits["pqk"]["X_test_60_ang"]])
            n_ev = X_all.shape[0]
            basis_qcs = build_pqk_basis_circuits(entry.circuit, num_qubits=NUM_QUBITS)

            if use_isolated_bridge:
                x_names = [f"x_{i}" for i in range(NUM_QUBITS)]
                bridge_pubs = [
                    (basis, basis_qcs[basis], X_all, x_names) for basis in ("X", "Y", "Z")
                ]
                bridge_resp = _run_isolated_qpu_bridge_job(
                    job_tag=jtag,
                    backend_name=backend_name,
                    selected_physical_qubits=patch_info["physical_qubits"],
                    shots=shots,
                    logical_pub_circuits=bridge_pubs,
                    bridge_tmp_dir=bridge_tmp_dir,
                    enable_dd=True,
                )
                t_done = dt.datetime.now(dt.timezone.utc).isoformat()
                wall_s = time.perf_counter() - t0
                billed_s = _parse_usage_seconds(bridge_resp.get("billed_qpu_seconds"))
                if billed_s is None:
                    billed_s = _parse_usage_seconds(bridge_resp.get("raw_usage_metrics"))
                job_id = str(bridge_resp.get("job_id") or "unknown")
                dd_enabled = bool(bridge_resp.get("dd_enabled", False))
                qiskit_bridge_version = str(bridge_resp.get("qiskit_version") or "unknown")
                runtime_bridge_version = str(
                    bridge_resp.get("qiskit_ibm_runtime_version") or "unknown"
                )
                pub_transpiled_stats = bridge_resp.get("pub_transpiled_stats")
                counts_by_pub = bridge_resp["counts_by_pub"]
                if len(counts_by_pub) != 3:
                    raise RuntimeError(
                        f"Expected 3 PUB count lists (X, Y, Z) from bridge for '{jtag}', "
                        f"got {len(counts_by_pub)}."
                    )
                raw_counts_by_basis: dict[str, list[dict[str, int]]] = {"X": [], "Y": [], "Z": []}
                ex = np.empty((n_ev, NUM_QUBITS), dtype=np.float64)
                ey = np.empty((n_ev, NUM_QUBITS), dtype=np.float64)
                ez = np.empty((n_ev, NUM_QUBITS), dtype=np.float64)
                for b_idx, (basis, target_arr) in enumerate((("X", ex), ("Y", ey), ("Z", ez))):
                    pub_counts = counts_by_pub[b_idx]
                    if len(pub_counts) != n_ev:
                        raise RuntimeError(
                            f"Bridge returned {len(pub_counts)} samples for PUB '{basis}' "
                            f"of '{jtag}', expected {n_ev}."
                        )
                    for i, raw_cnt in enumerate(pub_counts):
                        cnt = {str(k): int(v) for k, v in dict(raw_cnt).items()}
                        raw_counts_by_basis[basis].append(cnt)
                        target_arr[i] = pauli_expectations_from_bitstring_counts(
                            cnt, num_qubits=NUM_QUBITS
                        )
            else:
                pubs = []
                for basis in ("X", "Y", "Z"):
                    isa_qc, _, _ = transpile_circuit_for_hardware_patch(
                        basis_qcs[basis], backend, patch_info
                    )
                    p_arr = _order_param_array_for_circuit(isa_qc, X_all, is_compute_uncompute=False)
                    pubs.append((isa_qc, p_arr))
                job = sampler.run(pubs, shots=shots)
                result = job.result()
                t_done = dt.datetime.now(dt.timezone.utc).isoformat()
                wall_s = time.perf_counter() - t0
                billed_s = _extract_job_quantum_seconds(job)
                job_id = str(job.job_id()) if callable(getattr(job, "job_id", None)) else "unknown"

                raw_counts_by_basis = {"X": [], "Y": [], "Z": []}
                ex = np.empty((n_ev, NUM_QUBITS), dtype=np.float64)
                ey = np.empty((n_ev, NUM_QUBITS), dtype=np.float64)
                ez = np.empty((n_ev, NUM_QUBITS), dtype=np.float64)
                for b_idx, (basis, target_arr) in enumerate((("X", ex), ("Y", ey), ("Z", ez))):
                    pub_res = result[b_idx]
                    for i in range(n_ev):
                        cnt = _extract_counts_from_pub_result(pub_res, i)
                        raw_counts_by_basis[basis].append(cnt)
                        target_arr[i] = pauli_expectations_from_bitstring_counts(
                            cnt, num_qubits=NUM_QUBITS
                        )

            bloch_all = np.empty((n_ev, 3 * NUM_QUBITS), dtype=np.float64)
            for q in range(NUM_QUBITS):
                bloch_all[:, 3 * q] = ex[:, q]
                bloch_all[:, 3 * q + 1] = ey[:, q]
                bloch_all[:, 3 * q + 2] = ez[:, q]

            npz_path = qpu_raw_dir / f"{jtag}.npz"
            np.savez_compressed(
                npz_path,
                bloch_all=bloch_all,
                n_train=np.array(len(qpu_splits["pqk"]["y_train_60"]), dtype=np.int64),
                n_test=np.array(len(qpu_splits["pqk"]["y_test_60"]), dtype=np.int64),
                shots=np.array(shots, dtype=np.int64),
                raw_counts_json=np.array(json.dumps(raw_counts_by_basis), dtype=object),
            )
        else:
            X_fqk = qpu_splits["fqk"]["X_ang"]
            n_ev = X_fqk.shape[0]
            iu, ju = np.triu_indices(n_ev)
            n_pairs = len(iu)
            cu_qc = build_fqk_compute_uncompute_circuit(entry.circuit, num_qubits=NUM_QUBITS)

            if use_isolated_bridge:
                ab_names = [f"a_{i}" for i in range(NUM_QUBITS)] + [
                    f"b_{i}" for i in range(NUM_QUBITS)
                ]
                X_pairs = np.hstack([X_fqk[iu], X_fqk[ju]])
                bridge_resp = _run_isolated_qpu_bridge_job(
                    job_tag=jtag,
                    backend_name=backend_name,
                    selected_physical_qubits=patch_info["physical_qubits"],
                    shots=shots,
                    logical_pub_circuits=[("compute_uncompute", cu_qc, X_pairs, ab_names)],
                    bridge_tmp_dir=bridge_tmp_dir,
                    enable_dd=True,
                )
                t_done = dt.datetime.now(dt.timezone.utc).isoformat()
                wall_s = time.perf_counter() - t0
                billed_s = _parse_usage_seconds(bridge_resp.get("billed_qpu_seconds"))
                if billed_s is None:
                    billed_s = _parse_usage_seconds(bridge_resp.get("raw_usage_metrics"))
                job_id = str(bridge_resp.get("job_id") or "unknown")
                dd_enabled = bool(bridge_resp.get("dd_enabled", False))
                qiskit_bridge_version = str(bridge_resp.get("qiskit_version") or "unknown")
                runtime_bridge_version = str(
                    bridge_resp.get("qiskit_ibm_runtime_version") or "unknown"
                )
                pub_transpiled_stats = bridge_resp.get("pub_transpiled_stats")
                counts_by_pub = bridge_resp["counts_by_pub"]
                if len(counts_by_pub) != 1 or len(counts_by_pub[0]) != n_pairs:
                    raise RuntimeError(
                        f"Bridge returned unexpected FQK counts shape for '{jtag}': "
                        f"n_pubs={len(counts_by_pub)}, expected 1 PUB of {n_pairs} pairs."
                    )
                raw_counts_pairs: list[dict[str, int]] = []
                K_qpu = np.zeros((n_ev, n_ev), dtype=np.float64)
                for idx_pair, (i, j) in enumerate(zip(iu.tolist(), ju.tolist())):
                    cnt = {str(k): int(v) for k, v in dict(counts_by_pub[0][idx_pair]).items()}
                    raw_counts_pairs.append(cnt)
                    val = p0_from_bitstring_counts(cnt, num_qubits=NUM_QUBITS)
                    K_qpu[i, j] = val
                    K_qpu[j, i] = val
            else:
                isa_cu, _, _ = transpile_circuit_for_hardware_patch(cu_qc, backend, patch_info)
                p_arr = _order_param_array_for_circuit(
                    isa_cu, X_fqk[iu], is_compute_uncompute=True, X_b=X_fqk[ju]
                )
                job = sampler.run([(isa_cu, p_arr)], shots=shots)
                result = job.result()
                t_done = dt.datetime.now(dt.timezone.utc).isoformat()
                wall_s = time.perf_counter() - t0
                billed_s = _extract_job_quantum_seconds(job)
                job_id = str(job.job_id()) if callable(getattr(job, "job_id", None)) else "unknown"

                pub_res = result[0]
                raw_counts_pairs = []
                K_qpu = np.zeros((n_ev, n_ev), dtype=np.float64)
                for idx_pair, (i, j) in enumerate(zip(iu.tolist(), ju.tolist())):
                    cnt = _extract_counts_from_pub_result(pub_res, idx_pair)
                    raw_counts_pairs.append(cnt)
                    val = p0_from_bitstring_counts(cnt, num_qubits=NUM_QUBITS)
                    K_qpu[i, j] = val
                    K_qpu[j, i] = val

            npz_path = qpu_raw_dir / f"{jtag}.npz"
            np.savez_compressed(
                npz_path,
                K_qpu=K_qpu,
                n_samples=np.array(n_ev, dtype=np.int64),
                shots=np.array(shots, dtype=np.int64),
                raw_counts_json=np.array(json.dumps(raw_counts_pairs), dtype=object),
            )

        job_record: dict[str, Any] = {
            "job_tag": jtag,
            "qpu_part": part,
            "model_id": model_id,
            "display_label": entry.display_label,
            "job_id": job_id,
            "backend_name": backend_name,
            "physical_qubits": [int(q) for q in patch_info["physical_qubits"]],
            "shots": shots,
            "n_circuits": int(job_spec["n_circuits"]),
            "dynamical_decoupling_xy4": dd_enabled,
            "submitted_utc": t_submit,
            "completed_utc": t_done,
            "wall_time_s": float(wall_s),
            "estimated_qpu_seconds": float(job_spec["estimated_qpu_seconds"]),
            "billed_qpu_seconds": billed_s,
            "billed_quantum_seconds": billed_s,
            "qiskit_bridge_version": qiskit_bridge_version,
            "runtime_bridge_version": runtime_bridge_version,
            "raw_file_relative": to_repo_relative_path(npz_path, fallback_base=output_dir),
        }
        if pub_transpiled_stats is not None:
            job_record["pub_transpiled_stats"] = pub_transpiled_stats

        manifest["jobs"][jtag] = job_record
        total_billed_all = float(
            sum(
                float(
                    j.get("billed_qpu_seconds")
                    if j.get("billed_qpu_seconds") is not None
                    else (j.get("billed_quantum_seconds") or 0.0)
                )
                for j in manifest["jobs"].values()
            )
        )
        manifest["total_billed_qpu_seconds"] = total_billed_all
        manifest["total_billed_quantum_seconds"] = total_billed_all
        manifest_path.write_text(json.dumps(_json_safe(manifest), indent=2) + "\n", encoding="utf-8")
        print(
            f"[{EXPERIMENT_NAME}] Persisted QPU job '{jtag}' (job_id={job_id}, "
            f"billed_s={billed_s}, wall_s={wall_s:.2f}, bridge_runtime={runtime_bridge_version})."
        )

    manifest_path.write_text(json.dumps(_json_safe(manifest), indent=2) + "\n", encoding="utf-8")
    return manifest


def _five_fold_cv_gram_roc_auc(K: np.ndarray, y: np.ndarray, *, c_grid: Sequence[float], seed: int = 42) -> float:
    """5-fold stratified CV ROC-AUC on a small hardware Gram matrix (with PSD projection per fold)."""
    min_class = int(np.min(np.bincount(y)))
    n_splits = min(5, max(2, min_class))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    K_psd, _ = project_kernel_to_psd(K)
    best_auc = 0.0
    for c_val in c_grid:
        fold_aucs: list[float] = []
        for tr_idx, va_idx in skf.split(np.zeros(len(y)), y):
            svc = SVC(kernel="precomputed", C=float(c_val))
            svc.fit(K_psd[np.ix_(tr_idx, tr_idx)], y[tr_idx])
            dec = svc.decision_function(K_psd[np.ix_(va_idx, tr_idx)])
            fold_aucs.append(_safe_roc_auc(y[va_idx], dec))
        best_auc = max(best_auc, float(np.mean(fold_aucs)))
    return float(best_auc)


def run_subgroup4_qpu_analysis(
    *,
    catalog: Sequence[HardwareCatalogEntry],
    twin_backend_snap: dict[str, Any],
    twin_patch_info: dict[str, Any],
    qpu_splits: dict[str, Any],
    output_dir: Path,
    dry_run: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyze saved qpu_raw/ counts vs Ideal Statevector vs Digital Twin (without touching IBM Quantum)."""
    qpu_raw_dir = output_dir / "qpu_raw"
    manifest_path = qpu_raw_dir / "qpu_jobs_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {"jobs": {}}
    )
    saved_jobs: dict[str, Any] = manifest.get("jobs", {})
    by_id = {e.model_id: e for e in catalog}

    c_grid = DRY_C_GRID if dry_run else DEFAULT_C_GRID
    pqk_gamma_grid = DRY_PQK_GAMMA_GRID if dry_run else DEFAULT_PQK_GAMMA_GRID
    classical_gamma_grid = DRY_CLASSICAL_GAMMA_GRID if dry_run else DEFAULT_CLASSICAL_GAMMA_GRID
    cv_folds = 2 if dry_run else 5

    pqk_shots_twin = 128 if dry_run else QPU_PART4A_SHOTS
    fqk_shots_twin = 128 if dry_run else QPU_PART4B_SHOTS

    rows: list[dict[str, Any]] = []
    qpu_completed_count = 0
    total_billed_s = 0.0

    # Classical RBF control on exact Part 4A 60/60 split
    pqk_sp = qpu_splits["pqk"]
    rbf_60 = evaluate_classical_rbf_on_split(
        pqk_sp["X_train_60_raw"],
        pqk_sp["y_train_60"],
        pqk_sp["X_test_60_raw"],
        pqk_sp["y_test_60"],
        seed=QPU_SEED,
        c_grid=c_grid,
        gamma_grid=classical_gamma_grid,
        cv_folds=cv_folds,
    )
    rows.append(
        {
            "qpu_part": "pqk",
            "model_id": "classical_rbf_60_60",
            "display_label": "Classical RBF (60/60)",
            "regime": "classical_rbf",
            "qpu_status": "completed",
            "shots": 0,
            "roc_auc": float(rbf_60["roc_auc"]),
            "accuracy": float(rbf_60["accuracy"]),
            "brier_score": float(rbf_60["brier_score"]),
            "bloch_mae_vs_ideal": math.nan,
            "bloch_rmse_vs_ideal": math.nan,
            "bloch_pearson_r_vs_ideal": math.nan,
            "bloch_mae_vs_twin": math.nan,
            "mean_diag_fidelity": math.nan,
            "off_diag_var": math.nan,
            "frobenius_rel_err_vs_ideal": math.nan,
            "spearman_rho_vs_ideal": math.nan,
            "billed_quantum_seconds": 0.0,
        }
    )

    # Part 4A: PQK analysis
    pqk_models_eval = [m for m in QPU_PART4A_PQK_MODELS if m in by_id]
    if dry_run:
        pqk_models_eval = pqk_models_eval[:2]
    X_all_120 = np.vstack([pqk_sp["X_train_60_ang"], pqk_sp["X_test_60_ang"]])
    n_tr_60 = len(pqk_sp["y_train_60"])

    for model_id in pqk_models_eval:
        entry = by_id[model_id]
        sv_eng = VectorizedStatevectorEngine(transpile_for_nisq(entry.circuit))
        R_tr60_id = sv_eng.statevectors_to_1rdm_pauli(sv_eng.simulate_statevectors(pqk_sp["X_train_60_ang"]))
        R_te60_id = sv_eng.statevectors_to_1rdm_pauli(sv_eng.simulate_statevectors(pqk_sp["X_test_60_ang"]))
        R_tr1k_id = sv_eng.statevectors_to_1rdm_pauli(sv_eng.simulate_statevectors(pqk_sp["X_train_1k_ang"]))
        R_all_id = np.vstack([R_tr60_id, R_te60_id])

        # Ideal 60->60 reference
        res_id = fit_and_eval_pqk_from_bloch(
            R_tr60_id, pqk_sp["y_train_60"], R_te60_id, pqk_sp["y_test_60"],
            c_grid=c_grid, pqk_gamma_grid=pqk_gamma_grid, cv_folds=cv_folds, seed=QPU_SEED,
        )
        rows.append(
            {
                "qpu_part": "pqk",
                "model_id": model_id,
                "display_label": entry.display_label,
                "regime": "ideal_60_to_60",
                "qpu_status": "completed",
                "shots": 0,
                "roc_auc": float(res_id["roc_auc"]),
                "accuracy": float(res_id["accuracy"]),
                "brier_score": float(res_id["brier_score"]),
                "bloch_mae_vs_ideal": 0.0,
                "bloch_rmse_vs_ideal": 0.0,
                "bloch_pearson_r_vs_ideal": 1.0,
                "bloch_mae_vs_twin": math.nan,
                "mean_diag_fidelity": math.nan,
                "off_diag_var": math.nan,
                "frobenius_rel_err_vs_ideal": 0.0,
                "spearman_rho_vs_ideal": 1.0,
                "billed_quantum_seconds": 0.0,
            }
        )

        # Digital twin on exact same 120 events at shots=512
        b_probs, _, _ = simulate_pqk_exact_basis_probs(
            entry.circuit, twin_backend_snap, twin_patch_info, X_all_120, include_noise=True
        )
        R_all_twin = sample_pqk_bloch_from_basis_probs(
            b_probs["X"], b_probs["Y"], b_probs["Z"], shots=pqk_shots_twin, seed=QPU_SEED
        )
        R_tr60_tw, R_te60_tw = R_all_twin[:n_tr_60], R_all_twin[n_tr_60:]
        res_tw = fit_and_eval_pqk_from_bloch(
            R_tr60_tw, pqk_sp["y_train_60"], R_te60_tw, pqk_sp["y_test_60"],
            c_grid=c_grid, pqk_gamma_grid=pqk_gamma_grid, cv_folds=cv_folds, seed=QPU_SEED,
        )
        tw_diff = R_all_twin - R_all_id
        tw_r = float(pearsonr(R_all_twin.ravel(), R_all_id.ravel())[0]) if np.std(R_all_twin) > 1e-12 else math.nan
        rows.append(
            {
                "qpu_part": "pqk",
                "model_id": model_id,
                "display_label": entry.display_label,
                "regime": "digital_twin_60_to_60",
                "qpu_status": "completed",
                "shots": pqk_shots_twin,
                "roc_auc": float(res_tw["roc_auc"]),
                "accuracy": float(res_tw["accuracy"]),
                "brier_score": float(res_tw["brier_score"]),
                "bloch_mae_vs_ideal": float(np.mean(np.abs(tw_diff))),
                "bloch_rmse_vs_ideal": float(np.sqrt(np.mean(tw_diff * tw_diff))),
                "bloch_pearson_r_vs_ideal": tw_r,
                "bloch_mae_vs_twin": 0.0,
                "mean_diag_fidelity": math.nan,
                "off_diag_var": math.nan,
                "frobenius_rel_err_vs_ideal": math.nan,
                "spearman_rho_vs_ideal": math.nan,
                "billed_quantum_seconds": 0.0,
            }
        )

        # Real QPU data (if persisted in qpu_raw/)
        jtag = f"pqk__{model_id}"
        npz_path = qpu_raw_dir / f"{jtag}.npz"
        if npz_path.is_file():
            qpu_completed_count += 1
            jmeta = saved_jobs.get(jtag, {})
            billed_val = (
                jmeta.get("billed_qpu_seconds")
                if jmeta.get("billed_qpu_seconds") is not None
                else jmeta.get("billed_quantum_seconds")
            )
            billed = float(billed_val or 0.0)
            total_billed_s += billed
            data = np.load(npz_path, allow_pickle=True)
            R_all_qpu = np.asarray(data["bloch_all"], dtype=np.float64)
            shots_used = int(data["shots"]) if "shots" in data else pqk_shots_twin
            R_tr60_qpu, R_te60_qpu = R_all_qpu[:n_tr_60], R_all_qpu[n_tr_60:]

            diff_id = R_all_qpu - R_all_id
            diff_tw = R_all_qpu - R_all_twin
            r_id = float(pearsonr(R_all_qpu.ravel(), R_all_id.ravel())[0]) if np.std(R_all_qpu) > 1e-12 else math.nan

            # (a) QPU-Train(60) -> QPU-Test(60)
            res_qq = fit_and_eval_pqk_from_bloch(
                R_tr60_qpu, pqk_sp["y_train_60"], R_te60_qpu, pqk_sp["y_test_60"],
                c_grid=c_grid, pqk_gamma_grid=pqk_gamma_grid, cv_folds=cv_folds, seed=QPU_SEED,
            )
            # (b) Ideal-Train(60) -> QPU-Test(60)
            res_iq60 = _fit_and_eval_ideal_to_noisy_pqk(
                R_tr60_id, pqk_sp["y_train_60"], R_te60_qpu, pqk_sp["y_test_60"],
                c_grid=c_grid, pqk_gamma_grid=pqk_gamma_grid, cv_folds=cv_folds, seed=QPU_SEED,
            )
            # (c) Ideal-Train(1000) -> QPU-Test(60) sim-to-real
            res_iq1k = _fit_and_eval_ideal_to_noisy_pqk(
                R_tr1k_id, pqk_sp["y_train_1k"], R_te60_qpu, pqk_sp["y_test_60"],
                c_grid=c_grid, pqk_gamma_grid=pqk_gamma_grid, cv_folds=cv_folds, seed=QPU_SEED,
            )
            for reg_name, res_obj in (
                ("qpu_train60_to_qpu_test60", res_qq),
                ("ideal_train60_to_qpu_test60", res_iq60),
                ("ideal_train1000_to_qpu_test60", res_iq1k),
            ):
                rows.append(
                    {
                        "qpu_part": "pqk",
                        "model_id": model_id,
                        "display_label": entry.display_label,
                        "regime": reg_name,
                        "qpu_status": "completed",
                        "shots": shots_used,
                        "roc_auc": float(res_obj["roc_auc"]),
                        "accuracy": float(res_obj["accuracy"]),
                        "brier_score": float(res_obj["brier_score"]),
                        "bloch_mae_vs_ideal": float(np.mean(np.abs(diff_id))),
                        "bloch_rmse_vs_ideal": float(np.sqrt(np.mean(diff_id * diff_id))),
                        "bloch_pearson_r_vs_ideal": r_id,
                        "bloch_mae_vs_twin": float(np.mean(np.abs(diff_tw))),
                        "mean_diag_fidelity": math.nan,
                        "off_diag_var": math.nan,
                        "frobenius_rel_err_vs_ideal": math.nan,
                        "spearman_rho_vs_ideal": math.nan,
                        "billed_quantum_seconds": billed if reg_name == "qpu_train60_to_qpu_test60" else 0.0,
                    }
                )
        else:
            rows.append(
                {
                    "qpu_part": "pqk",
                    "model_id": model_id,
                    "display_label": entry.display_label,
                    "regime": "qpu_train60_to_qpu_test60",
                    "qpu_status": "pending_qpu_execution",
                    "shots": pqk_shots_twin,
                    "roc_auc": math.nan,
                    "accuracy": math.nan,
                    "brier_score": math.nan,
                    "bloch_mae_vs_ideal": math.nan,
                    "bloch_rmse_vs_ideal": math.nan,
                    "bloch_pearson_r_vs_ideal": math.nan,
                    "bloch_mae_vs_twin": math.nan,
                    "mean_diag_fidelity": math.nan,
                    "off_diag_var": math.nan,
                    "frobenius_rel_err_vs_ideal": math.nan,
                    "spearman_rho_vs_ideal": math.nan,
                    "billed_quantum_seconds": 0.0,
                }
            )

    # Part 4B: FQK 16x16 Gram analysis
    fqk_sp = qpu_splits["fqk"]
    X_fqk_ang, y_fqk = fqk_sp["X_ang"], fqk_sp["y"]
    n_fqk = len(y_fqk)
    off_mask = ~np.eye(n_fqk, dtype=bool)
    fqk_models_eval = [m for m in QPU_PART4B_FQK_MODELS if m in by_id]
    if dry_run:
        fqk_models_eval = fqk_models_eval[:2]

    for model_id in fqk_models_eval:
        entry = by_id[model_id]
        sv_eng = VectorizedStatevectorEngine(transpile_for_nisq(entry.circuit))
        psi_fqk = sv_eng.simulate_statevectors(X_fqk_ang)
        K_ideal = compute_fqk_kernel(psi_fqk, psi_fqk)
        auc_id = _five_fold_cv_gram_roc_auc(K_ideal, y_fqk, c_grid=c_grid, seed=QPU_SEED)

        rows.append(
            {
                "qpu_part": "fqk",
                "model_id": model_id,
                "display_label": entry.display_label,
                "regime": "ideal_gram_16x16",
                "qpu_status": "completed",
                "shots": 0,
                "roc_auc": auc_id,
                "accuracy": math.nan,
                "brier_score": math.nan,
                "bloch_mae_vs_ideal": math.nan,
                "bloch_rmse_vs_ideal": math.nan,
                "bloch_pearson_r_vs_ideal": math.nan,
                "bloch_mae_vs_twin": math.nan,
                "mean_diag_fidelity": float(np.mean(np.diag(K_ideal))),
                "off_diag_var": float(np.var(K_ideal[off_mask])),
                "frobenius_rel_err_vs_ideal": 0.0,
                "spearman_rho_vs_ideal": 1.0,
                "billed_quantum_seconds": 0.0,
            }
        )

        # Digital twin 16x16 Gram at shots=1024
        K_tw_inf, _, _, _ = simulate_fqk_exact_p0_matrices(
            entry.circuit, twin_backend_snap, twin_patch_info, X_fqk_ang, None, include_noise=True, method="direct"
        )
        K_tw_s, _ = sample_fqk_grams_from_exact_p0(K_tw_inf, None, shots=fqk_shots_twin, seed=QPU_SEED)
        auc_tw = _five_fold_cv_gram_roc_auc(K_tw_s, y_fqk, c_grid=c_grid, seed=QPU_SEED)
        fro_tw = float(np.linalg.norm(K_tw_s - K_ideal, "fro") / max(1e-15, float(np.linalg.norm(K_ideal, "fro"))))
        rho_tw = float(spearmanr(K_tw_s[off_mask], K_ideal[off_mask]).statistic) if np.std(K_tw_s[off_mask]) > 1e-12 else math.nan

        rows.append(
            {
                "qpu_part": "fqk",
                "model_id": model_id,
                "display_label": entry.display_label,
                "regime": "digital_twin_gram_16x16",
                "qpu_status": "completed",
                "shots": fqk_shots_twin,
                "roc_auc": auc_tw,
                "accuracy": math.nan,
                "brier_score": math.nan,
                "bloch_mae_vs_ideal": math.nan,
                "bloch_rmse_vs_ideal": math.nan,
                "bloch_pearson_r_vs_ideal": math.nan,
                "bloch_mae_vs_twin": math.nan,
                "mean_diag_fidelity": float(np.mean(np.diag(K_tw_s))),
                "off_diag_var": float(np.var(K_tw_s[off_mask])),
                "frobenius_rel_err_vs_ideal": fro_tw,
                "spearman_rho_vs_ideal": rho_tw,
                "billed_quantum_seconds": 0.0,
            }
        )

        jtag = f"fqk__{model_id}"
        npz_path = qpu_raw_dir / f"{jtag}.npz"
        if npz_path.is_file():
            qpu_completed_count += 1
            jmeta = saved_jobs.get(jtag, {})
            billed_val = (
                jmeta.get("billed_qpu_seconds")
                if jmeta.get("billed_qpu_seconds") is not None
                else jmeta.get("billed_quantum_seconds")
            )
            billed = float(billed_val or 0.0)
            total_billed_s += billed
            data = np.load(npz_path, allow_pickle=True)
            K_qpu = np.asarray(data["K_qpu"], dtype=np.float64)
            shots_used = int(data["shots"]) if "shots" in data else fqk_shots_twin
            auc_qpu = _five_fold_cv_gram_roc_auc(K_qpu, y_fqk, c_grid=c_grid, seed=QPU_SEED)
            fro_qpu = float(np.linalg.norm(K_qpu - K_ideal, "fro") / max(1e-15, float(np.linalg.norm(K_ideal, "fro"))))
            rho_qpu = (
                float(spearmanr(K_qpu[off_mask], K_ideal[off_mask]).statistic)
                if np.std(K_qpu[off_mask]) > 1e-12
                else math.nan
            )
            rows.append(
                {
                    "qpu_part": "fqk",
                    "model_id": model_id,
                    "display_label": entry.display_label,
                    "regime": "qpu_gram_16x16",
                    "qpu_status": "completed",
                    "shots": shots_used,
                    "roc_auc": auc_qpu,
                    "accuracy": math.nan,
                    "brier_score": math.nan,
                    "bloch_mae_vs_ideal": math.nan,
                    "bloch_rmse_vs_ideal": math.nan,
                    "bloch_pearson_r_vs_ideal": math.nan,
                    "bloch_mae_vs_twin": math.nan,
                    "mean_diag_fidelity": float(np.mean(np.diag(K_qpu))),
                    "off_diag_var": float(np.var(K_qpu[off_mask])),
                    "frobenius_rel_err_vs_ideal": fro_qpu,
                    "spearman_rho_vs_ideal": rho_qpu,
                    "billed_quantum_seconds": billed,
                }
            )
        else:
            rows.append(
                {
                    "qpu_part": "fqk",
                    "model_id": model_id,
                    "display_label": entry.display_label,
                    "regime": "qpu_gram_16x16",
                    "qpu_status": "pending_qpu_execution",
                    "shots": fqk_shots_twin,
                    "roc_auc": math.nan,
                    "accuracy": math.nan,
                    "brier_score": math.nan,
                    "bloch_mae_vs_ideal": math.nan,
                    "bloch_rmse_vs_ideal": math.nan,
                    "bloch_pearson_r_vs_ideal": math.nan,
                    "bloch_mae_vs_twin": math.nan,
                    "mean_diag_fidelity": math.nan,
                    "off_diag_var": math.nan,
                    "frobenius_rel_err_vs_ideal": math.nan,
                    "spearman_rho_vs_ideal": math.nan,
                    "billed_quantum_seconds": 0.0,
                }
            )

    df_table04 = pd.DataFrame(rows)
    qpu_highlights: dict[str, Any] = {
        "status": "completed" if qpu_completed_count > 0 else "pending_qpu_execution",
        "n_qpu_jobs_persisted": int(qpu_completed_count),
        "total_billed_quantum_seconds": float(total_billed_s),
    }
    if qpu_completed_count > 0 and not df_table04.empty:
        qpu_pqk = df_table04[df_table04["regime"] == "ideal_train1000_to_qpu_test60"].dropna(subset=["roc_auc"])
        if not qpu_pqk.empty:
            best_p = qpu_pqk.sort_values("roc_auc", ascending=False).iloc[0]
            qpu_highlights["best_pqk_sim_to_real"] = {
                "model_id": str(best_p["model_id"]),
                "roc_auc": float(best_p["roc_auc"]),
                "bloch_pearson_r_vs_ideal": float(best_p["bloch_pearson_r_vs_ideal"]),
            }
        qpu_fqk = df_table04[df_table04["regime"] == "qpu_gram_16x16"].dropna(subset=["mean_diag_fidelity"])
        if not qpu_fqk.empty:
            best_f = qpu_fqk.sort_values("mean_diag_fidelity", ascending=False).iloc[0]
            qpu_highlights["best_fqk_hardware_fidelity"] = {
                "model_id": str(best_f["model_id"]),
                "mean_diag_fidelity": float(best_f["mean_diag_fidelity"]),
                "spearman_rho_vs_ideal": float(best_f["spearman_rho_vs_ideal"]),
                "cv5_roc_auc": float(best_f["roc_auc"]),
            }
    return df_table04, qpu_highlights


# ---------------------------------------------------------------------------
# Publication-Grade Okabe-Ito Figures (PDF + 300 DPI PNG)
# ---------------------------------------------------------------------------


def _save_fig(fig: plt.Figure, figures_dir: Path, stem: str, out_root: Path) -> dict[str, str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = figures_dir / f"{stem}.pdf"
    png_path = figures_dir / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {
        "pdf": to_repo_relative_path(pdf_path, fallback_base=out_root),
        "png": to_repo_relative_path(png_path, fallback_base=out_root),
    }


def _style_axis(ax: plt.Axes, *, fontsize: int = 13) -> None:
    ax.grid(axis="both", linestyle="--", alpha=0.65)
    ax.tick_params(labelsize=fontsize - 2)
    ax.xaxis.label.set_size(fontsize)
    ax.yaxis.label.set_size(fontsize)
    ax.title.set_size(fontsize + 1)


def _style_legend(ax: plt.Axes, *, loc: str = "best", fontsize: int = 10, ncol: int = 1) -> None:
    leg = ax.legend(loc=loc, fontsize=fontsize, ncol=ncol, frameon=True, fancybox=False)
    if leg is not None:
        frame = leg.get_frame()
        frame.set_facecolor("white")
        frame.set_edgecolor("#CCCCCC")
        frame.set_linewidth(0.8)


def _plot_fig01_transpilation_overhead(
    df_t01: pd.DataFrame, figures_dir: Path, out_root: Path
) -> dict[str, str]:
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fm = df_t01[df_t01["circuit_form"] == "feature_map"].copy()
    models = list(dict.fromkeys(fm["model_id"].tolist()))
    labels = [fm[fm["model_id"] == m]["display_label"].iloc[0] for m in models]
    x = np.arange(len(models))
    markers = {"eagle_r3": "s", "heron": "o", "ibm_fez_live": "D"}

    for b_key in fm["backend_key"].unique():
        sub = fm[fm["backend_key"] == b_key].set_index("model_id").reindex(models)
        color = BACKEND_COLORS.get(b_key, OKABE_ITO["sky_blue"])
        mk = markers.get(b_key, "^")
        b_label = f"{sub['processor_family'].dropna().iloc[0]} ({sub['backend_name'].dropna().iloc[0]})"
        axes[0].plot(
            x, sub["native_2q_count"], marker=mk, linewidth=2.2, markersize=8, color=color, label=b_label
        )
        axes[1].plot(
            x, sub["estimated_duration_us"], marker=mk, linewidth=2.2, markersize=8, color=color, label=b_label
        )

    # Overlay logical CNOT baseline on left panel
    first_b = fm["backend_key"].unique()[0]
    sub0 = fm[fm["backend_key"] == first_b].set_index("model_id").reindex(models)
    axes[0].plot(
        x, sub0["logical_n_cx"], linestyle=":", marker="x", linewidth=1.8, markersize=7,
        color=OKABE_ITO["black"], label="Logical CNOTs",
    )

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=32, ha="right")
        _style_axis(ax)
        _style_legend(ax, loc="upper left")

    axes[0].set_ylabel("Native 2Q Gate Count (ECR / CZ)")
    axes[0].set_title("(a) Transpiled 2Q Gate Overhead Across Ladder")
    axes[1].set_ylabel("Estimated Circuit Duration (us)")
    axes[1].set_title("(b) Hardware Execution Duration (Eagle r3 vs. Heron)")
    fig.tight_layout()
    return _save_fig(fig, figures_dir, "fig01_hardware_transpilation_overhead", out_root)


def _plot_fig02_finite_shot_curves_and_snr(
    df_t02: pd.DataFrame, figures_dir: Path, out_root: Path
) -> dict[str, str]:
    sns.set_theme(style="white")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex="col")
    shot_order = [s for s in ("64", "256", "1024", "4096", "inf") if s in set(df_t02["shots"].astype(str))]
    x_pos = np.arange(len(shot_order))
    palette = [
        OKABE_ITO["bluish_green"],
        OKABE_ITO["blue"],
        OKABE_ITO["vermilion"],
        OKABE_ITO["orange"],
        OKABE_ITO["reddish_purple"],
    ]
    mk_list = ["o", "D", "^", "s", "v"]

    for col_idx, kern in enumerate(("pqk", "fqk")):
        sub_k = df_t02[df_t02["kernel"] == kern]
        models = list(dict.fromkeys(sub_k["model_id"].tolist()))
        for m_i, mid in enumerate(models):
            sub_m = sub_k[sub_k["model_id"] == mid].copy()
            sub_m["shots_str"] = sub_m["shots"].astype(str)
            sub_m = sub_m.set_index("shots_str").reindex(shot_order)
            col = palette[m_i % len(palette)]
            mk = mk_list[m_i % len(mk_list)]
            lbl = sub_m["display_label"].dropna().iloc[0] if not sub_m["display_label"].dropna().empty else mid

            y_auc = sub_m["roc_auc_mean"].to_numpy(dtype=float)
            y_std = sub_m["roc_auc_std"].fillna(0.0).to_numpy(dtype=float)
            axes[0, col_idx].plot(x_pos, y_auc, marker=mk, linewidth=2.2, markersize=8, color=col, label=lbl)
            axes[0, col_idx].fill_between(x_pos, y_auc - y_std, y_auc + y_std, color=col, alpha=0.16)

            # Finite-shot SNR (exclude inf where SNR is infinite)
            fin_idx = [i for i, s in enumerate(shot_order) if s != "inf"]
            snr_vals = sub_m["snr_shot_mean"].iloc[fin_idx].to_numpy(dtype=float)
            axes[1, col_idx].plot(
                [x_pos[i] for i in fin_idx], snr_vals, marker=mk, linewidth=2.2, markersize=8, color=col, label=lbl
            )

        axes[0, col_idx].set_title(f"{kern.upper()} ROC-AUC vs. Shot Budget (Heron)")
        axes[0, col_idx].set_ylabel("Holdout ROC-AUC" if col_idx == 0 else "")
        axes[1, col_idx].set_title(f"{kern.upper()} Kernel Shot SNR vs. Shot Budget")
        axes[1, col_idx].set_ylabel("SNR_shot = std(K_off) / RMSE(K_S - K_inf)" if col_idx == 0 else "")
        axes[1, col_idx].set_xlabel("Measurement Shots (S)")
        axes[1, col_idx].axhline(1.0, linestyle="--", color=OKABE_ITO["black"], linewidth=1.2, alpha=0.8)
        for row_i in (0, 1):
            axes[row_i, col_idx].set_xticks(x_pos)
            axes[row_i, col_idx].set_xticklabels([r"$\infty$" if s == "inf" else s for s in shot_order])
            _style_axis(axes[row_i, col_idx])
            _style_legend(axes[row_i, col_idx], loc="best", fontsize=9)

    fig.tight_layout()
    return _save_fig(fig, figures_dir, "fig02_finite_shot_curves_and_snr", out_root)


def _plot_fig03_eagle_vs_heron_sim_to_real(
    df_t03: pd.DataFrame, figures_dir: Path, out_root: Path
) -> dict[str, str]:
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)

    for col_idx, kern in enumerate(("pqk", "fqk")):
        ax = axes[col_idx]
        sub_k = df_t03[(df_t03["kernel"] == kern) & (df_t03["backend_key"] != "classical_cpu")]
        models = list(dict.fromkeys(sub_k["model_id"].tolist()))
        if not models:
            continue
        labels = [sub_k[sub_k["model_id"] == m]["display_label"].iloc[0] for m in models]
        x = np.arange(len(models))

        combos = [
            ("eagle_r3", "noisy_train_to_noisy_test", "-", "s", "Eagle r3 (Noisy->Noisy)"),
            ("eagle_r3", "ideal_train_to_noisy_test", "--", "s", "Eagle r3 (Ideal->Noisy)"),
            ("heron", "noisy_train_to_noisy_test", "-", "o", "Heron (Noisy->Noisy)"),
            ("heron", "ideal_train_to_noisy_test", "--", "o", "Heron (Ideal->Noisy)"),
            ("ibm_fez_twin", "noisy_train_to_noisy_test", "-", "D", "ibm_fez Twin (Noisy->Noisy)"),
        ]
        for b_key, proto, ls, mk, lbl in combos:
            part = sub_k[(sub_k["backend_key"] == b_key) & (sub_k["protocol"] == proto)]
            if part.empty:
                continue
            part = part.set_index("model_id").reindex(models)
            color = BACKEND_COLORS.get(b_key, OKABE_ITO["bluish_green"])
            ax.errorbar(
                x,
                part["roc_auc_mean"],
                yerr=part["roc_auc_std"].fillna(0.0),
                linestyle=ls,
                marker=mk,
                linewidth=2.0,
                markersize=8,
                capsize=3,
                color=color,
                label=lbl,
            )

        # Classical RBF horizontal reference line
        rbf_sub = df_t03[(df_t03["kernel"] == kern) & (df_t03["backend_key"] == "classical_cpu")]
        if not rbf_sub.empty:
            rbf_auc = float(rbf_sub["roc_auc_mean"].iloc[0])
            ax.axhline(
                rbf_auc, linestyle=":", linewidth=2.0, color=OKABE_ITO["black"],
                label=f"Classical RBF ({rbf_auc:.3f})",
            )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right")
        ax.set_title(f"({chr(97 + col_idx)}) {kern.upper()}: Eagle r3 vs. Heron & Sim-to-Real")
        if col_idx == 0:
            ax.set_ylabel("Holdout ROC-AUC (Mean +/- SD)")
        _style_axis(ax)
        _style_legend(ax, loc="lower left", fontsize=9)

    fig.tight_layout()
    return _save_fig(fig, figures_dir, "fig03_eagle_vs_heron_sim_to_real", out_root)


def _plot_fig04_ideal_vs_fakebackend_vs_qpu(
    df_t04: pd.DataFrame, qpu_highlights: dict[str, Any], figures_dir: Path, out_root: Path
) -> dict[str, str]:
    sns.set_theme(style="white")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    is_pending = qpu_highlights.get("status") != "completed"

    # Left panel: PQK ROC-AUC across regimes
    ax_p = axes[0]
    pqk_df = df_t04[(df_t04["qpu_part"] == "pqk") & (df_t04["model_id"] != "classical_rbf_60_60")]
    models_p = list(dict.fromkeys(pqk_df["model_id"].tolist()))
    if models_p:
        labels_p = [pqk_df[pqk_df["model_id"] == m]["display_label"].iloc[0] for m in models_p]
        xp = np.arange(len(models_p))
        regime_styles = [
            ("ideal_60_to_60", OKABE_ITO["black"], "o", "-", "Ideal (60->60)"),
            ("digital_twin_60_to_60", OKABE_ITO["blue"], "s", "--", "Digital Twin (60->60)"),
            ("qpu_train60_to_qpu_test60", OKABE_ITO["vermilion"], "D", "-", "ibm_fez QPU (60->60)"),
            ("ideal_train1000_to_qpu_test60", OKABE_ITO["bluish_green"], "^", "-.", "Ideal(1000)->QPU(60)"),
        ]
        for reg, col, mk, ls, lbl in regime_styles:
            sub = pqk_df[pqk_df["regime"] == reg].set_index("model_id").reindex(models_p)
            if sub["roc_auc"].notna().any():
                ax_p.plot(xp, sub["roc_auc"], marker=mk, linestyle=ls, linewidth=2.2, markersize=9, color=col, label=lbl)
        rbf_row = df_t04[df_t04["model_id"] == "classical_rbf_60_60"]
        if not rbf_row.empty:
            rv = float(rbf_row["roc_auc"].iloc[0])
            ax_p.axhline(rv, linestyle=":", color=OKABE_ITO["orange"], linewidth=2.0, label=f"Classical RBF ({rv:.3f})")
        ax_p.set_xticks(xp)
        ax_p.set_xticklabels(labels_p, rotation=24, ha="right")
    ax_p.set_ylabel("ROC-AUC (Holdout Test)")
    ax_p.set_title("(a) PQK: Ideal vs. Digital Twin vs. ibm_fez QPU")
    _style_axis(ax_p)
    _style_legend(ax_p, loc="lower left", fontsize=9)

    # Right panel: FQK 16x16 Mean Diagonal Fidelity & Off-Diag Spearman rho
    ax_f = axes[1]
    fqk_df = df_t04[df_t04["qpu_part"] == "fqk"]
    models_f = list(dict.fromkeys(fqk_df["model_id"].tolist()))
    if models_f:
        labels_f = [fqk_df[fqk_df["model_id"] == m]["display_label"].iloc[0] for m in models_f]
        xf = np.arange(len(models_f))
        f_styles = [
            ("ideal_gram_16x16", OKABE_ITO["black"], "o", "-", "Ideal Diag Fidelity"),
            ("digital_twin_gram_16x16", OKABE_ITO["blue"], "s", "--", "Digital Twin Diag Fidelity"),
            ("qpu_gram_16x16", OKABE_ITO["vermilion"], "D", "-", "ibm_fez QPU Diag Fidelity"),
        ]
        for reg, col, mk, ls, lbl in f_styles:
            sub = fqk_df[fqk_df["regime"] == reg].set_index("model_id").reindex(models_f)
            if sub["mean_diag_fidelity"].notna().any():
                ax_f.plot(
                    xf, sub["mean_diag_fidelity"], marker=mk, linestyle=ls,
                    linewidth=2.2, markersize=9, color=col, label=lbl,
                )
        ax_f.set_xticks(xf)
        ax_f.set_xticklabels(labels_f, rotation=24, ha="right")
    ax_f.set_ylabel("Mean Compute-Uncompute Fidelity K(x, x)")
    ax_f.set_ylim(0.0, 1.08)
    ax_f.set_title("(b) FQK 16x16 Gram Fidelity: Ideal vs. Twin vs. ibm_fez")
    _style_axis(ax_f)
    _style_legend(ax_f, loc="lower left", fontsize=9)

    if is_pending:
        fig.suptitle(
            "Subgroup 4 Preview (Ideal vs. Calibrated Twin — Live ibm_fez QPU Execution Pending)",
            fontsize=13,
            y=1.02,
        )
    fig.tight_layout()
    return _save_fig(fig, figures_dir, "fig04_ideal_vs_fakebackend_vs_qpu", out_root)


# ---------------------------------------------------------------------------
# Weights & Biases Logging & Artifact Upload
# ---------------------------------------------------------------------------


def _sanitize_dataframe_for_wandb_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return a W&B-safe copy of df with uniform column types and finite numerics."""
    out = df.copy()
    for col in out.columns:
        series = out[col]
        if pd.api.types.is_bool_dtype(series):
            if series.isna().any():
                out[col] = pd.Series(
                    [bool(v) if pd.notna(v) else None for v in series.tolist()],
                    index=out.index,
                    dtype=object,
                )
            else:
                out[col] = series.astype(bool)
        elif pd.api.types.is_integer_dtype(series):
            if series.isna().any():
                out[col] = pd.Series(
                    [int(v) if pd.notna(v) else None for v in series.tolist()],
                    index=out.index,
                    dtype=object,
                )
            else:
                out[col] = series.astype(np.int64)
        elif pd.api.types.is_numeric_dtype(series):
            arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=True)
            arr[~np.isfinite(arr)] = np.nan
            out[col] = pd.Series(arr, index=out.index, dtype=np.float64)
        else:
            # Object, string, categorical, or mixed-type columns -> uniform str / None
            cleaned: list[str | None] = []
            for v in series.tolist():
                if v is None:
                    cleaned.append(None)
                else:
                    try:
                        is_missing = bool(pd.isna(v))
                    except Exception:
                        is_missing = False
                    if is_missing:
                        cleaned.append(None)
                    else:
                        cleaned.append(str(v))
            out[col] = pd.Series(cleaned, index=out.index, dtype=object)
    return out


def _log_exp06_wandb(
    *,
    enable_wandb: bool,
    wandb_entity: str,
    wandb_project: str,
    wandb_group: str,
    stage: str,
    dry_run: bool,
    hardware: dict[str, Any],
    output_dir: Path,
    summary: dict[str, Any],
    tables: dict[str, pd.DataFrame],
    figures: dict[str, dict[str, str]],
    wandb_module: Any = None,
) -> dict[str, Any]:
    """Log Exp 6 subgroup tables, figures, metrics, and exp06-hardware-results artifact to W&B."""
    if not enable_wandb or os.environ.get("WANDB_MODE", "").strip().lower() == "disabled":
        return {"logged": False, "reason": "disabled"}

    if wandb_module is None:
        try:
            import wandb as wb
        except Exception as exc:
            return {"logged": False, "reason": f"import_error:{type(exc).__name__}"}
    else:
        wb = wandb_module

    # Strictly credential-free W&B config
    base_cfg = {
        "experiment": EXPERIMENT_NAME,
        "stage": stage,
        "dry_run": dry_run,
        "encoder": summary.get("encoder"),
        "backend_target": summary.get("backend_target"),
        "hardware": hardware,
        "qpu_status": summary.get("qpu_highlights", {}).get("status"),
    }

    subgroup_specs = [
        ("hardware-transpilation-audit", "eagle-vs-heron", "table01", "fig01"),
        ("finite-shot-ablation", "heron-shot-sweep", "table02", "fig02"),
        ("calibrated-fakebackend-benchmark", "eagle-vs-heron-sim2real", "table03", "fig03"),
        ("ibm-qpu-validation", str(summary.get("backend_target", "ibm_fez")), "table04", "fig04"),
    ]

    for subgroup, detail, t_key, f_key in subgroup_specs:
        df = tables.get(t_key)
        fig_entry = figures.get(f_key)
        if (df is None or df.empty) and fig_entry is None:
            continue
        run = wb.init(
            entity=wandb_entity,
            project=wandb_project,
            group=wandb_group,
            job_type=subgroup,
            name=f"exp06__{subgroup}__{detail}__seed42",
            config=_json_safe(base_cfg),
            tags=["exp06", subgroup, stage, "dry-run" if dry_run else "full"],
            reinit=True,
        )
        try:
            payload: dict[str, Any] = {}
            if df is not None and not df.empty and getattr(wb, "Table", None) is not None:
                payload[f"{subgroup}/{t_key}"] = wb.Table(
                    dataframe=_sanitize_dataframe_for_wandb_table(df.head(500))
                )
            if fig_entry is not None and getattr(wb, "Image", None) is not None:
                png_rel = fig_entry.get("png")
                if png_rel:
                    png_path = Path(png_rel)
                    if not png_path.is_file():
                        png_path = output_dir / Path(png_rel).name
                    if not png_path.is_file():
                        png_path = output_dir / "figures" / Path(png_rel).name
                    if png_path.is_file():
                        payload[f"{subgroup}/{f_key}"] = wb.Image(str(png_path))
            if payload:
                wb.log(_json_safe(payload))
        finally:
            wb.finish()

    # Master summary run + Artifact upload
    run = wb.init(
        entity=wandb_entity,
        project=wandb_project,
        group=wandb_group,
        job_type="experiment-summary",
        name=f"exp06__summary__hardware-validation__seed42",
        config=_json_safe(base_cfg),
        tags=["exp06", "summary", stage, "dry-run" if dry_run else "full"],
        reinit=True,
    )
    try:
        wb.log(
            _json_safe(
                {
                    "summary/total_pipeline_wall_time_s": summary.get("timings", {}).get(
                        "total_pipeline_wall_time_s"
                    ),
                    "summary/qpu_usage_seconds": summary.get("qpu_usage_seconds", 0.0),
                }
            )
        )
        log_fn = getattr(run, "log_artifact", None) or getattr(wb, "log_artifact", None)
        if getattr(wb, "Artifact", None) is not None and log_fn is not None:
            art = wb.Artifact(
                name=DEFAULT_WANDB_ARTIFACT_NAME,
                type="experiment-results",
                metadata={
                    "experiment": EXPERIMENT_NAME,
                    "stage": stage,
                    "dry_run": dry_run,
                    "encoder": summary.get("encoder"),
                },
            )
            for subdir in ("tables", "figures", "qpu_raw"):
                sub_path = output_dir / subdir
                if sub_path.is_dir():
                    if hasattr(art, "add_dir"):
                        art.add_dir(str(sub_path), name=subdir)
                    else:
                        for f in sorted(sub_path.glob("*")):
                            if f.is_file():
                                art.add_file(str(f), name=f"{subdir}/{f.name}")
            for fname in (
                "exp06_summary.json",
                "qpu_preflight_plan.json",
                f"{summary.get('backend_target', 'ibm_fez')}_calibration_snapshot.json",
            ):
                fpath = output_dir / fname
                if fpath.is_file():
                    art.add_file(str(fpath), name=fname)
            log_fn(art)
    finally:
        wb.finish()

    return {"logged": True, "artifact_name": DEFAULT_WANDB_ARTIFACT_NAME}


# ---------------------------------------------------------------------------
# Master Experiment 6 Orchestrator
# ---------------------------------------------------------------------------

OFFLINE_TABLE_SPECS: tuple[tuple[str, str], ...] = (
    ("table01", "table01_hardware_transpilation_audit"),
    ("table02", "table02_finite_shot_ablation"),
    ("table03", "table03_calibrated_fakebackend_benchmark"),
)

OFFLINE_FIGURE_SPECS: tuple[tuple[str, str], ...] = (
    ("fig01", "fig01_hardware_transpilation_overhead"),
    ("fig02", "fig02_finite_shot_curves_and_snr"),
    ("fig03", "fig03_eagle_vs_heron_sim_to_real"),
)


def _reload_existing_offline_artifacts(
    *,
    out_path: Path,
    tables_dir: Path,
    figures_dir: Path,
    dry_run: bool,
) -> dict[str, Any]:
    """Reload existing Subgroup 1-3 tables, figures, and cached summary metadata without re-running them."""
    reloaded_tables: dict[str, pd.DataFrame] = {}
    reloaded_figures: dict[str, dict[str, str]] = {}
    reloaded_timings: dict[str, Any] = {}
    transpilation_highlights: dict[str, Any] = {}
    shot_highlights: dict[str, Any] = {}
    fakebackend_highlights: dict[str, Any] = {}
    qpu_highlights: dict[str, Any] | None = None
    preflight_summary: dict[str, Any] | None = None

    summary_path = out_path / "exp06_summary.json"
    if summary_path.is_file():
        try:
            prev = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(prev, dict):
                if isinstance(prev.get("transpilation_highlights"), dict):
                    transpilation_highlights = dict(prev["transpilation_highlights"])
                if isinstance(prev.get("shot_ablation_highlights"), dict):
                    shot_highlights = dict(prev["shot_ablation_highlights"])
                if isinstance(prev.get("fakebackend_highlights"), dict):
                    fakebackend_highlights = dict(prev["fakebackend_highlights"])
                if isinstance(prev.get("qpu_highlights"), dict):
                    qpu_highlights = dict(prev["qpu_highlights"])
                if isinstance(prev.get("qpu_preflight_summary"), dict):
                    preflight_summary = dict(prev["qpu_preflight_summary"])
                prev_timings = prev.get("timings")
                if isinstance(prev_timings, dict):
                    for k, v in prev_timings.items():
                        if k != "total_pipeline_wall_time_s":
                            reloaded_timings[str(k)] = v
        except Exception:
            pass

    if preflight_summary is None:
        preflight_path = out_path / "qpu_preflight_plan.json"
        if preflight_path.is_file():
            try:
                plan_data = json.loads(preflight_path.read_text(encoding="utf-8"))
                if isinstance(plan_data, dict) and "total_jobs" in plan_data:
                    preflight_summary = {
                        "total_jobs": plan_data["total_jobs"],
                        "total_circuits": plan_data["total_circuits"],
                        "total_estimated_qpu_seconds": plan_data["total_estimated_qpu_seconds"],
                        "within_budget": plan_data["within_budget"],
                    }
            except Exception:
                pass

    for t_key, stem in OFFLINE_TABLE_SPECS:
        csv_path = tables_dir / f"{stem}.csv"
        if csv_path.is_file():
            try:
                reloaded_tables[t_key] = pd.read_csv(csv_path)
            except Exception:
                pass

    for f_key, stem in OFFLINE_FIGURE_SPECS:
        pdf_path = figures_dir / f"{stem}.pdf"
        png_path = figures_dir / f"{stem}.png"
        entry: dict[str, str] = {}
        if pdf_path.is_file():
            entry["pdf"] = to_repo_relative_path(pdf_path, fallback_base=out_path)
        if png_path.is_file():
            entry["png"] = to_repo_relative_path(png_path, fallback_base=out_path)
        if entry:
            reloaded_figures[f_key] = entry

    # Recompute highlights from reloaded CSVs if prior summary did not store them
    if not transpilation_highlights and "table01" in reloaded_tables:
        transpilation_highlights = _compute_transpilation_highlights(reloaded_tables["table01"])
    if not shot_highlights and "table02" in reloaded_tables:
        benchmark_shots = 1024 if dry_run else 4096
        shot_highlights = _compute_shot_highlights(
            reloaded_tables["table02"], benchmark_shots=benchmark_shots
        )
    if not fakebackend_highlights and "table03" in reloaded_tables:
        fakebackend_highlights = _compute_fakebackend_highlights(reloaded_tables["table03"])

    return {
        "tables": reloaded_tables,
        "figures": reloaded_figures,
        "timings": reloaded_timings,
        "transpilation_highlights": transpilation_highlights,
        "shot_highlights": shot_highlights,
        "fakebackend_highlights": fakebackend_highlights,
        "qpu_highlights": qpu_highlights,
        "preflight_summary": preflight_summary,
    }


def _log_hardware_banner_exp06(hw: dict[str, Any], stage: str, backend_name: str) -> None:
    print(
        f"[{EXPERIMENT_NAME}] Hardware configuration: "
        f"CPUs detected={hw['detected_cpus']} | Requested={hw['requested_n_jobs']} | "
        f"Effective={hw['n_jobs_effective']} | ram_avail_gb={hw.get('mem_available_gb')} | "
        f"stage={stage} | target_backend={backend_name}"
    )


def run_hardware_validation_experiment(
    *,
    stage: str = "offline",
    backend_name: str = DEFAULT_BACKEND_NAME,
    run_qpu: bool = False,
    max_qpu_seconds: float = DEFAULT_MAX_QPU_SECONDS,
    qpu_part: str = "all",
    qpu_models: Sequence[str] | None = None,
    force_qpu: bool = False,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    fallback_cache_dir: str | Path = DEFAULT_FALLBACK_CACHE_DIR,
    wandb_artifact: str = DEFAULT_DATASET_ARTIFACT,
    exp04_dir: str | Path | None = None,
    exp04_cache_dir: str | Path = DEFAULT_EXP04_CACHE_DIR,
    exp04_wandb_artifact: str = DEFAULT_EXP04_ARTIFACT,
    exp05_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    encoder: str = DEFAULT_ENCODER,
    n_jobs: str | int | None = "auto",
    dry_run: bool = False,
    enable_wandb: bool = True,
    wandb_entity: str = DEFAULT_WANDB_ENTITY,
    wandb_project: str = DEFAULT_WANDB_PROJECT,
    wandb_group: str = DEFAULT_WANDB_GROUP,
    dotenv_path: str | Path = ".env",
    live_service_factory: Callable[[], Any] | None = None,
    sampler_cls: Any = None,
    wandb_module: Any = None,
) -> dict[str, Any]:
    """Run Experiment 6 (exp06-hardware-validation) across offline, preflight, QPU submit, and analyze stages."""
    if stage not in VALID_STAGES:
        raise ValueError(f"Unsupported stage {stage!r}; choose from {VALID_STAGES}.")
    if qpu_part not in VALID_QPU_PARTS:
        raise ValueError(f"Unsupported qpu_part {qpu_part!r}; choose from {VALID_QPU_PARTS}.")
    if encoder not in ANGULAR_ENCODERS:
        raise ValueError(f"Unsupported encoder {encoder!r}; choose from {ANGULAR_ENCODERS}.")

    t_start = time.perf_counter()
    if output_dir is None:
        out_path = Path(DEFAULT_DRY_RUN_OUTPUT_DIR if dry_run else DEFAULT_OUTPUT_DIR)
    else:
        out_path = Path(output_dir)
    tables_dir = out_path / "tables"
    figures_dir = out_path / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Hardware resolution (with safe memory awareness & anti-oversubscription)
    hw = resolve_memory_aware_n_jobs(n_jobs, per_worker_ram_gb=1.0)
    if hw["n_jobs_effective"] > 1:
        _configure_worker_blas_threads()
    _log_hardware_banner_exp06(hw, stage=stage, backend_name=backend_name)

    # 1. Verify and load sealed SUSY datasets
    ds_info = resolve_and_verify_datasets(
        dataset_dir=dataset_dir,
        fallback_cache_dir=fallback_cache_dir,
        wandb_artifact=wandb_artifact,
    )
    X_pool, y_pool = ds_info["splits"]["quantum_5k"]
    X_holdout, y_holdout = ds_info["splits"]["holdout_10k"]

    # 2. Resolve Exp 4 frozen circuits & Exp 4/5 reference metrics
    exp04_info = resolve_exp04_manifest_for_exp06(
        exp04_dir=exp04_dir,
        exp04_cache_dir=exp04_cache_dir,
        exp04_wandb_artifact=exp04_wandb_artifact,
        out_root=out_path,
        dry_run=dry_run,
    )
    catalog = build_exp06_circuit_catalog(exp04_info, out_root=out_path, num_qubits=NUM_QUBITS)
    ref_metrics = load_reference_metrics_from_exp04_exp05(
        exp04_manifest_path=Path(exp04_info["manifest_path"]),
        exp05_dir=exp05_dir,
        out_root=out_path,
    )

    # 3. Resolve FakeBackends + optional live IBM calibration snapshot
    fake_backends = resolve_fake_backends()
    allow_live_network = (not dry_run) and (stage in ("qpu-preflight", "qpu-submit", "all"))
    live_backend, live_snapshot = fetch_live_ibm_calibration_snapshot(
        backend_name=backend_name,
        output_dir=out_path,
        dotenv_path=dotenv_path,
        allow_network=allow_live_network,
        service_factory=live_service_factory,
    )

    # Build unified backend registry & select optimal 8-qubit heavy-hex patches
    audit_backends: dict[str, Any] = {
        "eagle_r3": fake_backends["eagle_r3"],
        "heron": fake_backends["heron"],
    }
    backend_snapshots: dict[str, dict[str, Any]] = {
        "eagle_r3": extract_backend_calibration_snapshot(fake_backends["eagle_r3"], source="fake_eagle_r3"),
        "heron": extract_backend_calibration_snapshot(fake_backends["heron"], source="fake_heron"),
    }
    if live_snapshot is not None:
        audit_backends["ibm_fez_twin"] = live_backend if live_backend is not None else live_snapshot
        backend_snapshots["ibm_fez_twin"] = live_snapshot

    patches: dict[str, dict[str, Any]] = {
        b_key: select_best_8qubit_patch(b_snap, num_qubits=NUM_QUBITS)
        for b_key, b_snap in backend_snapshots.items()
    }

    timings: dict[str, Any] = {}
    tables: dict[str, pd.DataFrame] = {}
    figures: dict[str, dict[str, str]] = {}
    transpilation_highlights: dict[str, Any] = {}
    shot_highlights: dict[str, Any] = {}
    fakebackend_highlights: dict[str, Any] = {}
    qpu_highlights: dict[str, Any] = {"status": "pending_qpu_execution", "n_qpu_jobs_persisted": 0}
    preflight_plan: dict[str, Any] | None = None
    preflight_summary: dict[str, Any] | None = None
    preserved_summary_figures: dict[str, dict[str, str]] = {}
    qpu_manifest: dict[str, Any] | None = None

    # --- Offline Subgroups 1, 2, 3 ---
    if stage in ("offline", "all"):
        t0_s1 = time.perf_counter()
        df_t01, transpilation_highlights = run_subgroup1_transpilation_audit(
            catalog, audit_backends, patches
        )
        timings["subgroup1_transpilation_s"] = float(time.perf_counter() - t0_s1)
        tables["table01"] = df_t01
        write_table_csv_and_tex(
            df_t01,
            tables_dir / "table01_hardware_transpilation_audit.csv",
            tables_dir / "table01_hardware_transpilation_audit.tex",
            caption="Experiment 6 Subgroup 1: Heavy-hex hardware transpilation audit (Eagle r3 vs. Heron).",
            label="tab:exp06_transpilation_audit",
        )
        figures["fig01"] = _plot_fig01_transpilation_overhead(df_t01, figures_dir, out_path)

        t0_s23 = time.perf_counter()
        s23 = run_subgroups2_and_3_offline(
            catalog=catalog,
            backend_snapshots=backend_snapshots,
            patches=patches,
            X_pool=X_pool,
            y_pool=y_pool,
            X_holdout=X_holdout,
            y_holdout=y_holdout,
            encoder=encoder,
            dry_run=dry_run,
            n_jobs_effective=int(hw["n_jobs_effective"]),
            ref_metrics=ref_metrics,
        )
        timings["subgroups2_3_offline_s"] = float(time.perf_counter() - t0_s23)
        shot_highlights = s23["shot_highlights"]
        fakebackend_highlights = s23["fakebackend_highlights"]
        tables["table02"] = s23["table02"]
        tables["table03"] = s23["table03"]

        write_table_csv_and_tex(
            s23["table02"],
            tables_dir / "table02_finite_shot_ablation.csv",
            tables_dir / "table02_finite_shot_ablation.tex",
            caption="Experiment 6 Subgroup 2: Finite-shot ablation and kernel SNR on calibrated Heron backend.",
            label="tab:exp06_finite_shot_ablation",
        )
        write_table_csv_and_tex(
            s23["table03"],
            tables_dir / "table03_calibrated_fakebackend_benchmark.csv",
            tables_dir / "table03_calibrated_fakebackend_benchmark.tex",
            caption="Experiment 6 Subgroup 3: Calibrated Eagle r3 vs. Heron benchmark and sim-to-real transfer.",
            label="tab:exp06_calibrated_fakebackend",
        )
        if not s23["shot_per_seed"].empty:
            s23["shot_per_seed"].to_csv(tables_dir / "subgroup2_finite_shot_per_seed.csv", index=False)
        if not s23["bench_per_seed"].empty:
            s23["bench_per_seed"].to_csv(tables_dir / "subgroup3_fakebackend_per_seed.csv", index=False)
        if not s23["fqk_gram_geometry"].empty:
            s23["fqk_gram_geometry"].to_csv(tables_dir / "subgroup2_fqk_gram_geometry.csv", index=False)
        if not s23["mcnemar_tests"].empty:
            s23["mcnemar_tests"].to_csv(tables_dir / "subgroup3_mcnemar_tests.csv", index=False)

        figures["fig02"] = _plot_fig02_finite_shot_curves_and_snr(s23["table02"], figures_dir, out_path)
        figures["fig03"] = _plot_fig03_eagle_vs_heron_sim_to_real(s23["table03"], figures_dir, out_path)
    else:
        reloaded = _reload_existing_offline_artifacts(
            out_path=out_path,
            tables_dir=tables_dir,
            figures_dir=figures_dir,
            dry_run=dry_run,
        )
        timings.update(reloaded["timings"])
        transpilation_highlights = reloaded["transpilation_highlights"]
        shot_highlights = reloaded["shot_highlights"]
        fakebackend_highlights = reloaded["fakebackend_highlights"]
        preflight_summary = reloaded["preflight_summary"]
        preserved_summary_figures = dict(reloaded["figures"])
        if reloaded["qpu_highlights"] is not None:
            qpu_highlights = reloaded["qpu_highlights"]
        if stage in ("analyze", "qpu-submit"):
            tables.update(reloaded["tables"])
            figures.update(reloaded["figures"])

    # --- Subgroup 4: Preflight / Submit / Analyze ---
    qpu_splits = prepare_qpu_splits(
        X_pool, y_pool, X_holdout, y_holdout, encoder=encoder, dry_run=dry_run
    )
    qpu_target_backend = live_backend if live_backend is not None else fake_backends["heron"]
    qpu_target_snap = (
        live_snapshot if live_snapshot is not None else backend_snapshots["heron"]
    )
    qpu_target_patch = (
        patches["ibm_fez_twin"] if "ibm_fez_twin" in patches else patches["heron"]
    )

    if stage == "qpu-preflight":
        t0_pre = time.perf_counter()
        preflight_plan = build_qpu_preflight_plan(
            catalog=catalog,
            backend_or_snapshot=qpu_target_backend,
            patch_info=qpu_target_patch,
            qpu_part=qpu_part,
            qpu_models=qpu_models,
            max_qpu_seconds=max_qpu_seconds,
            output_dir=out_path,
            dry_run=dry_run,
        )
        timings["subgroup4_preflight_s"] = float(time.perf_counter() - t0_pre)

    if stage in ("qpu-submit", "all") and (stage == "qpu-submit" or run_qpu):
        if not run_qpu:
            raise RuntimeError(
                "Stage 'qpu-submit' requires explicit --run-qpu flag to authorize IBM QPU usage."
            )
        if live_backend is None and sampler_cls is None:
            raise RuntimeError(
                f"Live IBM Runtime backend '{backend_name}' is not available. "
                "Check .env credentials (API_KEY_IBM_Q / CRN_IBM_Q) and network connectivity."
            )
        t0_sub = time.perf_counter()
        qpu_manifest = run_qpu_submit(
            catalog=catalog,
            backend=qpu_target_backend,
            patch_info=qpu_target_patch,
            qpu_splits=qpu_splits,
            output_dir=out_path,
            run_qpu=run_qpu,
            qpu_part=qpu_part,
            qpu_models=qpu_models,
            max_qpu_seconds=max_qpu_seconds,
            force_qpu=force_qpu,
            dry_run=dry_run,
            sampler_cls=sampler_cls,
        )
        timings["subgroup4_submit_s"] = float(time.perf_counter() - t0_sub)

    if stage in ("offline", "qpu-submit", "analyze", "all"):
        t0_ana = time.perf_counter()
        df_t04, qpu_highlights = run_subgroup4_qpu_analysis(
            catalog=catalog,
            twin_backend_snap=qpu_target_snap,
            twin_patch_info=qpu_target_patch,
            qpu_splits=qpu_splits,
            output_dir=out_path,
            dry_run=dry_run,
        )
        timings["subgroup4_analyze_s"] = float(time.perf_counter() - t0_ana)
        tables["table04"] = df_t04
        write_table_csv_and_tex(
            df_t04,
            tables_dir / "table04_ibm_qpu_validation.csv",
            tables_dir / "table04_ibm_qpu_validation.tex",
            caption="Experiment 6 Subgroup 4: Real IBM QPU (ibm_fez) vs. Calibrated Twin vs. Ideal validation.",
            label="tab:exp06_ibm_qpu_validation",
        )
        figures["fig04"] = _plot_fig04_ideal_vs_fakebackend_vs_qpu(
            df_t04, qpu_highlights, figures_dir, out_path
        )

    elapsed_total = float(time.perf_counter() - t_start)
    timings["total_pipeline_wall_time_s"] = elapsed_total

    # Assemble strictly portable, credential-free exp06_summary.json
    summary = {
        "experiment": EXPERIMENT_NAME,
        "stage": stage,
        "dry_run": bool(dry_run),
        "encoder": encoder,
        "backend_target": backend_name,
        "elapsed_total_s": elapsed_total,
        "output_dir": to_repo_relative_path(out_path, fallback_base=out_path),
        "hardware": {
            "cpu_count": int(hw["detected_cpus"]),
            "n_jobs_requested": hw["requested_n_jobs"],
            "n_jobs_effective": int(hw["n_jobs_effective"]),
            "ram_gb": hw.get("mem_total_gb"),
            "ram_available_gb": hw.get("mem_available_gb"),
            "blas_threads_capped_to_1": bool(hw["blas_threads_capped_to_1"]),
        },
        "dataset_integrity": {
            "source_mode": ds_info.get("source_mode"),
            "verified_sha256": bool(ds_info.get("all_checksums_verified", True)),
            "n_quantum_pool": int(len(y_pool)),
            "n_holdout": int(len(y_holdout)),
        },
        "exp04_source": {
            "source_mode": exp04_info["source_mode"],
            "manifest_path_relative": exp04_info["manifest_path_relative"],
        },
        "exp05_source_relative": ref_metrics.get("exp05_source_relative"),
        "ibm_credentials_configured": has_ibm_credentials(dotenv_path),
        "live_calibration_snapshot_available": bool(live_snapshot is not None),
        "backends_evaluated": {
            k: {
                "backend_name": v["backend_name"],
                "processor_family": v["processor_family"],
                "num_qubits": v["num_qubits"],
                "two_qubit_gate": v["two_qubit_gate"],
                "median_t1_us": v["median_t1_us"],
                "median_t2_us": v["median_t2_us"],
                "median_2q_error": v["median_2q_error"],
                "median_readout_error": v["median_readout_error"],
                "selected_patch": patches[k]["physical_qubits"],
            }
            for k, v in backend_snapshots.items()
        },
        "timings": timings,
        "qpu_usage_seconds": float(qpu_highlights.get("total_billed_quantum_seconds", 0.0)),
        "transpilation_highlights": transpilation_highlights,
        "shot_ablation_highlights": shot_highlights,
        "fakebackend_highlights": fakebackend_highlights,
        "qpu_highlights": qpu_highlights,
        "qpu_preflight_summary": (
            {
                "total_jobs": preflight_plan["total_jobs"],
                "total_circuits": preflight_plan["total_circuits"],
                "total_estimated_qpu_seconds": preflight_plan["total_estimated_qpu_seconds"],
                "within_budget": preflight_plan["within_budget"],
            }
            if preflight_plan is not None
            else preflight_summary
        ),
        "artifacts": {
            "tables": {
                k: to_repo_relative_path(tables_dir / f"{fname}.csv", fallback_base=out_path)
                for k, fname in (
                    ("table01", "table01_hardware_transpilation_audit"),
                    ("table02", "table02_finite_shot_ablation"),
                    ("table03", "table03_calibrated_fakebackend_benchmark"),
                    ("table04", "table04_ibm_qpu_validation"),
                )
                if (tables_dir / f"{fname}.csv").is_file()
            },
            "figures": {**preserved_summary_figures, **figures},
        },
    }

    summary_path = out_path / "exp06_summary.json"
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8")

    wandb_info = _log_exp06_wandb(
        enable_wandb=enable_wandb,
        wandb_entity=wandb_entity,
        wandb_project=wandb_project,
        wandb_group=wandb_group,
        stage=stage,
        dry_run=dry_run,
        hardware=summary["hardware"],
        output_dir=out_path,
        summary=summary,
        tables=tables,
        figures=figures,
        wandb_module=wandb_module,
    )
    summary["wandb"] = wandb_info
    summary_path.write_text(json.dumps(_json_safe(summary), indent=2) + "\n", encoding="utf-8")

    return {
        "summary": summary,
        "output_dir": to_repo_relative_path(out_path, fallback_base=out_path),
        "tables": tables,
        "figures": figures,
        "preflight_plan": preflight_plan,
        "qpu_manifest": qpu_manifest,
    }
