"""Standalone isolated Qiskit 2.x / qiskit-ibm-runtime 0.40+ worker for live IBM QPU execution.

This module intentionally has ZERO imports from ``ga_qsvm`` or ``qoop`` so it can be executed
directly inside an isolated ``uv run --isolated --no-project`` environment while keeping the
main repository pinned to Qiskit 1.3.x.

Credentials (``API_KEY_IBM_Q``, ``CRN_IBM_Q``) are read strictly from environment variables or
the current working directory's ``.env`` file and are NEVER printed, logged, or serialized.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from dotenv import dotenv_values
import qiskit
from qiskit import qpy
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
import qiskit_ibm_runtime
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2


_PARAM_BRACKET_RE = re.compile(r"^([A-Za-z]+)\[(\d+)\]$")
_PARAM_SCALAR_RE = re.compile(r"^([A-Za-z]+)_(\d+)$")


def _json_safe(obj: Any) -> Any:
    """Recursively convert objects into JSON-serializable primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (dt.datetime, dt.date)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _load_ibm_credentials(dotenv_path: str | Path = ".env") -> tuple[str, str | None]:
    """Load API_KEY_IBM_Q and CRN_IBM_Q from environment or CWD .env without ever logging them."""
    env_values: dict[str, str | None] = {}
    dot_path = Path(dotenv_path)
    if dot_path.is_file():
        try:
            raw = dotenv_values(str(dot_path))
            env_values = {
                str(k): (str(v).strip() if v is not None else None) for k, v in raw.items()
            }
        except Exception:
            env_values = {}

    api_key = os.environ.get("API_KEY_IBM_Q", "").strip() or (
        env_values.get("API_KEY_IBM_Q") or ""
    ).strip()
    crn = os.environ.get("CRN_IBM_Q", "").strip() or (env_values.get("CRN_IBM_Q") or "").strip()
    if not api_key:
        raise RuntimeError(
            "IBM Quantum API credential (API_KEY_IBM_Q) is not configured in environment or .env."
        )
    return api_key, (crn if crn else None)


def _init_runtime_service(dotenv_path: str | Path = ".env") -> QiskitRuntimeService:
    """Initialize QiskitRuntimeService on ibm_quantum_platform without leaking secrets."""
    api_key, crn = _load_ibm_credentials(dotenv_path)
    kwargs: dict[str, Any] = {"token": api_key}
    if crn:
        kwargs["instance"] = crn

    try:
        return QiskitRuntimeService(channel="ibm_quantum_platform", **kwargs)
    except Exception as exc:
        msg = str(exc).lower()
        if (
            isinstance(exc, (ValueError, TypeError))
            or "channel" in msg
            or "ibm_quantum_platform" in msg
        ):
            try:
                return QiskitRuntimeService(channel="ibm_cloud", **kwargs)
            except Exception as fallback_exc:
                raise RuntimeError(
                    "Failed to initialize QiskitRuntimeService on fallback channel 'ibm_cloud': "
                    f"{type(fallback_exc).__name__}"
                ) from None
        raise RuntimeError(
            "Failed to initialize QiskitRuntimeService on channel 'ibm_quantum_platform': "
            f"{type(exc).__name__}"
        ) from None


def _resolve_relative_input(path_str: str, request_dir: Path) -> Path:
    """Resolve a repo-relative (or request-relative) input path."""
    candidate = Path(path_str)
    if candidate.is_file():
        return candidate
    alt = request_dir / candidate
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"Bridge input file not found: {path_str}")


def _normalize_param_name(name: str) -> str:
    """Normalize parameter names so both x[0] and x_0 map to canonical x_0."""
    m = _PARAM_BRACKET_RE.match(name)
    if m:
        return f"{m.group(1)}_{int(m.group(2))}"
    m = _PARAM_SCALAR_RE.match(name)
    if m:
        return f"{m.group(1)}_{int(m.group(2))}"
    return name


def align_param_array_for_isa_circuit(
    isa_qc: Any,
    raw_matrix: np.ndarray,
    param_names: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """Align parameter matrix columns strictly to list(isa_qc.parameters) by scalar name.

    Handles both partial parameter elimination (slices matching columns only) and complete
    parameter elimination (returns an array of shape ``(n_events, 0)``).
    """
    active_params = list(isa_qc.parameters)
    active_names = [str(p.name) for p in active_params]
    n_events = int(raw_matrix.shape[0])
    if not active_params:
        return np.empty((n_events, 0), dtype=np.float64), active_names

    name_to_col: dict[str, int] = {}
    for col_idx, raw_name in enumerate(param_names):
        name_to_col[str(raw_name)] = col_idx
        name_to_col[_normalize_param_name(str(raw_name))] = col_idx

    col_indices: list[int] = []
    for pname in active_names:
        norm = _normalize_param_name(pname)
        if pname in name_to_col:
            col_indices.append(name_to_col[pname])
        elif norm in name_to_col:
            col_indices.append(name_to_col[norm])
        else:
            raise KeyError(
                f"Active transpiled parameter '{pname}' not found in request param_names: "
                f"{list(param_names)}"
            )

    aligned = np.ascontiguousarray(raw_matrix[:, col_indices], dtype=np.float64)
    return aligned, active_names


def _get_pub_bitarray(pub_result: Any) -> Any:
    """Extract the combined measurement BitArray from a SamplerV2 PubResult."""
    join_fn = getattr(pub_result, "join_data", None)
    if callable(join_fn):
        try:
            return join_fn()
        except Exception:
            pass
    data = pub_result.data
    for attr in ("meas", "c"):
        bitarray = getattr(data, attr, None)
        if bitarray is not None:
            return bitarray
    vals = list(data.values()) if hasattr(data, "values") else []
    if not vals:
        raise RuntimeError("SamplerV2 PubResult contains no classical measurement BitArray.")
    return vals[0]


def _extract_counts_from_bitarray(bitarray: Any, idx: int | None) -> dict[str, int]:
    """Extract a JSON-safe {bitstring: int} counts dict for a single PUB sample."""
    if idx is None:
        raw = bitarray.get_counts()
    else:
        try:
            raw = bitarray.get_counts(idx)
        except (TypeError, IndexError):
            raw = bitarray[idx].get_counts()
    return {str(k): int(v) for k, v in dict(raw).items()}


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


def _extract_job_usage(job: Any) -> tuple[float | None, dict[str, Any]]:
    """Extract billed QPU seconds and JSON-safe raw usage metrics from a Runtime job."""
    raw_usage: dict[str, Any] = {}
    billed: float | None = None

    metrics_fn = getattr(job, "metrics", None)
    if callable(metrics_fn):
        try:
            metrics = metrics_fn()
            if isinstance(metrics, dict):
                usage_obj = metrics.get("usage")
                raw_usage["metrics_usage"] = _json_safe(
                    usage_obj if usage_obj is not None else metrics
                )
                billed = _parse_usage_seconds(metrics)
        except Exception:
            pass

    usage_fn = getattr(job, "usage", None)
    if callable(usage_fn):
        try:
            u_val = usage_fn()
            raw_usage["job_usage"] = _json_safe(u_val)
            if billed is None:
                billed = _parse_usage_seconds(u_val)
        except Exception:
            pass

    return billed, raw_usage


def execute_bridge_request(
    request_path: Path,
    response_path: Path,
    *,
    dotenv_path: str | Path = ".env",
) -> dict[str, Any]:
    """Load bridge request JSON, execute PUBs on live IBM QPU via SamplerV2, and write response."""
    request = json.loads(request_path.read_text(encoding="utf-8"))
    req_dir = request_path.parent

    backend_name = str(request["backend_name"])
    selected_physical_qubits = [int(q) for q in request["selected_physical_qubits"]]
    shots = int(request["shots"])
    enable_dd = bool(request.get("enable_dd", True))
    dd_sequence_type = str(request.get("dd_sequence_type", "XY4"))
    opt_level = int(request.get("optimization_level", 3))
    seed_transpiler = int(request.get("seed_transpiler", 42))
    pub_specs: list[dict[str, Any]] = list(request["pubs"])

    params_npz_path = _resolve_relative_input(str(request["params_npz_path"]), req_dir)
    params_archive = np.load(params_npz_path, allow_pickle=False)

    service = _init_runtime_service(dotenv_path=dotenv_path)
    backend = service.backend(backend_name)
    pm = generate_preset_pass_manager(
        backend=backend,
        optimization_level=opt_level,
        initial_layout=selected_physical_qubits,
        seed_transpiler=seed_transpiler,
    )

    runtime_pubs: list[tuple[Any, ...]] = []
    pub_dispatch_map: list[dict[str, Any]] = []
    pub_transpiled_stats: list[dict[str, Any]] = []

    for spec in pub_specs:
        label = str(spec["label"])
        qpy_file = _resolve_relative_input(str(spec["qpy_path"]), req_dir)
        with qpy_file.open("rb") as handle:
            loaded_circuits = qpy.load(handle)
        if not loaded_circuits:
            raise ValueError(f"Empty QPY file for PUB '{label}': {spec['qpy_path']}")
        logical_qc = loaded_circuits[0]

        isa_qc = pm.run(logical_qc)
        param_key = str(spec["param_key"])
        param_names = [str(nm) for nm in spec["param_names"]]
        raw_matrix = np.asarray(params_archive[param_key], dtype=np.float64)
        if raw_matrix.ndim == 1:
            raw_matrix = raw_matrix.reshape(-1, len(param_names))
        n_events = int(spec.get("n_events", raw_matrix.shape[0]))
        if raw_matrix.shape[0] != n_events:
            raise ValueError(
                f"PUB '{label}' parameter matrix row count {raw_matrix.shape[0]} "
                f"does not match n_events={n_events}."
            )

        aligned_arr, active_names = align_param_array_for_isa_circuit(
            isa_qc, raw_matrix, param_names
        )

        ops = isa_qc.count_ops()
        native_2q = int(ops.get("cz", 0)) + int(ops.get("ecr", 0)) + int(ops.get("cx", 0))
        replicated = len(active_names) == 0

        start_idx = len(runtime_pubs)
        if replicated:
            for _ in range(n_events):
                runtime_pubs.append((isa_qc,))
            pub_dispatch_map.append(
                {
                    "replicated": True,
                    "start_idx": start_idx,
                    "n_events": n_events,
                }
            )
        else:
            runtime_pubs.append((isa_qc, aligned_arr))
            pub_dispatch_map.append(
                {
                    "replicated": False,
                    "start_idx": start_idx,
                    "n_events": n_events,
                }
            )

        pub_transpiled_stats.append(
            {
                "label": label,
                "transpiled_depth": int(isa_qc.depth()),
                "native_2q_count": native_2q,
                "active_parameters": active_names,
                "n_events": n_events,
                "replicated_parameterless": replicated,
            }
        )

    sampler = SamplerV2(mode=backend)
    dd_enabled = False
    if enable_dd:
        try:
            opts = getattr(sampler, "options", None)
            dd = getattr(opts, "dynamical_decoupling", None)
            if dd is not None:
                dd.enable = True
                dd.sequence_type = dd_sequence_type
                dd_enabled = True
        except Exception:
            dd_enabled = False

    job = sampler.run(runtime_pubs, shots=shots)
    result = job.result()
    billed_qpu_seconds, raw_usage_metrics = _extract_job_usage(job)

    counts_by_pub: list[list[dict[str, int]]] = []
    for dispatch in pub_dispatch_map:
        n_ev = int(dispatch["n_events"])
        start_idx = int(dispatch["start_idx"])
        pub_counts: list[dict[str, int]] = []
        if dispatch["replicated"]:
            for offset in range(n_ev):
                bitarray = _get_pub_bitarray(result[start_idx + offset])
                pub_counts.append(_extract_counts_from_bitarray(bitarray, None))
        else:
            bitarray = _get_pub_bitarray(result[start_idx])
            for sample_idx in range(n_ev):
                pub_counts.append(_extract_counts_from_bitarray(bitarray, sample_idx))
        counts_by_pub.append(pub_counts)

    job_id = str(job.job_id()) if callable(getattr(job, "job_id", None)) else "unknown"
    raw_backend_name = getattr(backend, "name", backend_name)
    resolved_backend_name = str(
        raw_backend_name() if callable(raw_backend_name) else raw_backend_name
    )

    response: dict[str, Any] = {
        "job_id": job_id,
        "backend_name": resolved_backend_name,
        "qiskit_version": str(getattr(qiskit, "__version__", "unknown")),
        "qiskit_ibm_runtime_version": str(getattr(qiskit_ibm_runtime, "__version__", "unknown")),
        "dd_enabled": bool(dd_enabled),
        "billed_qpu_seconds": billed_qpu_seconds,
        "raw_usage_metrics": raw_usage_metrics,
        "pub_transpiled_stats": pub_transpiled_stats,
        "counts_by_pub": counts_by_pub,
    }
    response_path.parent.mkdir(parents=True, exist_ok=True)
    response_path.write_text(json.dumps(_json_safe(response), indent=2) + "\n", encoding="utf-8")
    return response


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Isolated Qiskit 2.x / qiskit-ibm-runtime bridge worker for live IBM QPU jobs."
    )
    parser.add_argument(
        "--request",
        required=True,
        help="Repo-relative path to the bridge request JSON file.",
    )
    parser.add_argument(
        "--response",
        required=True,
        help="Repo-relative path to write the bridge response JSON file.",
    )
    parser.add_argument(
        "--dotenv",
        default=".env",
        help="Relative path to .env file containing API_KEY_IBM_Q and CRN_IBM_Q (default: .env).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    execute_bridge_request(
        Path(args.request),
        Path(args.response),
        dotenv_path=args.dotenv,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
