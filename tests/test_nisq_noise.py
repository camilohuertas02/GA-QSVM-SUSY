from __future__ import annotations

import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import DensityMatrix, Kraus, Operator, Pauli, SuperOp

from ga_qsvm.cli import nisq_noise as nisq_cli
from ga_qsvm.datasets.susy import (
    SUSY_LOW_LEVEL_FEATURES,
    SUSY_TARGET_COLUMN,
    compute_file_sha256,
)
from ga_qsvm.experiments.ga_qsvm_pareto import load_circuit_qpy, save_circuit_qpy
from ga_qsvm.experiments.nisq_noise import (
    DEFAULT_T_1Q_S,
    DEFAULT_T_2Q_S,
    DEFAULT_WANDB_ARTIFACT_NAME,
    EXPERIMENT_NAME,
    ExactNISQDensityMatrixEngine,
    NoiseChannelConfig,
    _load_exp04_offline_timings,
    _plot_fig05_noise_aware_ga_vs_pareto,
    apply_bitstring_readout_confusion,
    apply_coherent_error_to_circuit,
    apply_readout_noise_fqk,
    apply_readout_noise_pqk,
    compute_resilience_metrics,
    detect_crossover_intensity,
    evaluate_circuit_under_noise_on_split,
    make_combined_nisq_config,
    resolve_exp04_circuits_manifest,
    resolve_memory_aware_n_jobs,
    run_nisq_noise_experiment,
    transpile_for_nisq,
)
from ga_qsvm.experiments.standard_qsvm import (
    REQUIRED_SPLIT_FILES,
    build_feature_map_circuit,
    compute_pqk_kernel,
    resolve_circuit_parameter_indices,
)


# ---------------------------------------------------------------------------
# Reference Qiskit quantum_info CPTP Helpers (Ground Truth)
# ---------------------------------------------------------------------------


def _qiskit_kraus_dep1(p: float) -> Kraus:
    I = np.eye(2, dtype=np.complex128)
    X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    Z = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    return Kraus(
        [
            math.sqrt(max(0.0, 1.0 - 0.75 * p)) * I,
            math.sqrt(0.25 * p) * X,
            math.sqrt(0.25 * p) * Y,
            math.sqrt(0.25 * p) * Z,
        ]
    )


def _qiskit_kraus_dep2(p: float) -> Kraus:
    paulis = [
        np.eye(2, dtype=np.complex128),
        np.array([[0, 1], [1, 0]], dtype=np.complex128),
        np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        np.array([[1, 0], [0, -1]], dtype=np.complex128),
    ]
    ops = []
    for i, A in enumerate(paulis):
        for j, B in enumerate(paulis):
            w = math.sqrt(max(0.0, 1.0 - (15.0 / 16.0) * p)) if (i == 0 and j == 0) else math.sqrt(p / 16.0)
            ops.append(w * np.kron(B, A))
    return Kraus(ops)


def _qiskit_superop_thermal(dt_s: float, t1_us: float, t2_us: float) -> SuperOp:
    t1_s = t1_us * 1e-6
    t2_s = t2_us * 1e-6
    e1 = math.exp(-dt_s / t1_s)
    e2 = math.exp(-dt_s / t2_s)
    gamma = 1.0 - e1
    e_phi = min(1.0, e2 / math.sqrt(e1))
    pz = 0.5 * (1.0 - e_phi)
    k_ad = [
        np.array([[1.0, 0.0], [0.0, math.sqrt(e1)]], dtype=np.complex128),
        np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128),
    ]
    k_pd = [
        math.sqrt(max(0.0, 1.0 - pz)) * np.eye(2, dtype=np.complex128),
        math.sqrt(max(0.0, pz)) * np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
    ]
    return SuperOp(Kraus([P @ A for P in k_pd for A in k_ad]))


def _qiskit_reference_evolve(
    circuit: QuantumCircuit,
    x_row: np.ndarray,
    cfg: NoiseChannelConfig,
    *,
    initial_dm: DensityMatrix | None = None,
) -> DensityMatrix:
    """Exact layer-by-layer Qiskit DensityMatrix + Kraus/SuperOp reference evolution."""
    tqc = transpile_for_nisq(circuit)
    perturbed = apply_coherent_error_to_circuit(
        tqc, delta_rel=cfg.delta_rel, delta_add=cfg.delta_add
    )
    param_to_idx = resolve_circuit_parameter_indices(perturbed, num_features=perturbed.num_qubits)
    bind_map = {p: float(x_row[idx]) for p, idx in param_to_idx.items()}
    bound = perturbed.assign_parameters(bind_map, inplace=False)

    n = bound.num_qubits
    dm = DensityMatrix.from_int(0, 1 << n) if initial_dm is None else initial_dm.copy()
    dag = circuit_to_dag(bound)
    for layer_dict in dag.layers():
        nodes = [nd for nd in layer_dict["graph"].op_nodes() if nd.op.name != "barrier"]
        if not nodes:
            continue
        has_cx = any(nd.op.name == "cx" for nd in nodes)
        t_layer = cfg.t_2q_s if has_cx else cfg.t_1q_s
        for nd in nodes:
            q_idxs = [bound.find_bit(qb).index for qb in nd.qargs]
            dm = dm.evolve(Operator(nd.op), q_idxs)
            if nd.op.name == "cx":
                if cfg.p_2q > 0.0:
                    dm = dm.evolve(_qiskit_kraus_dep2(cfg.p_2q), q_idxs)
            else:
                if cfg.p_1q > 0.0:
                    dm = dm.evolve(_qiskit_kraus_dep1(cfg.p_1q), q_idxs)
        if cfg.has_thermal_noise:
            assert cfg.t1_us is not None and cfg.t2_us is not None
            sup_th = _qiskit_superop_thermal(t_layer, cfg.t1_us, cfg.t2_us)
            for q in range(n):
                dm = dm.evolve(sup_th, [q])
    return dm


def _build_test_4q_circuit() -> QuantumCircuit:
    x = ParameterVector("x", 4)
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.ry(x[0], 0)
    qc.rx(x[2], 2)
    qc.cx(0, 3)  # non-adjacent CX!
    qc.rz(x[1], 1)
    qc.ry(x[3], 3)
    qc.cx(1, 2)
    qc.rx(x[1] + 0.5 * x[2], 2)
    qc.cx(0, 2)
    qc.rz(x[0], 0)
    return qc


def _create_synthetic_susy_dataset_dir(root: Path, *, seed: int = 321) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    split_specs = [
        ("holdout_10k", REQUIRED_SPLIT_FILES["holdout_10k"], 120, 0.46, "stratified"),
        ("dev_50k", REQUIRED_SPLIT_FILES["dev_50k"], 160, 0.46, "stratified"),
        ("quantum_5k", REQUIRED_SPLIT_FILES["quantum_5k"], 160, 0.50, "balanced_50_50"),
        ("quantum_2k", REQUIRED_SPLIT_FILES["quantum_2k"], 100, 0.50, "balanced_50_50"),
    ]
    manifest_entries = []
    for split_id, filename, n_rows, sig_ratio, balance_type in split_specs:
        n_sig = int(round(n_rows * sig_ratio))
        n_bg = n_rows - n_sig
        y = np.concatenate([np.zeros(n_bg, dtype=np.int64), np.ones(n_sig, dtype=np.int64)])
        rng.shuffle(y)
        data: dict[str, np.ndarray] = {SUSY_TARGET_COLUMN: y}
        for f_idx, feat in enumerate(SUSY_LOW_LEVEL_FEATURES):
            base = rng.normal(loc=0.0, scale=1.0, size=n_rows)
            if "pT" in feat or feat == "missing_energy_magnitude":
                base = np.exp(rng.normal(loc=0.0, scale=0.5, size=n_rows))
            shift = (0.65 if f_idx in (0, 3, 6) else 0.15) * y
            data[feat] = base + shift
        df = pd.DataFrame(data, columns=[SUSY_TARGET_COLUMN, *SUSY_LOW_LEVEL_FEATURES])
        csv_path = root / filename
        df.to_csv(csv_path, index=False)
        manifest_entries.append(
            {
                "id": split_id,
                "filename": filename,
                "relative_path": f"datasets/{filename}",
                "num_rows": n_rows,
                "signal_count": n_sig,
                "background_count": n_bg,
                "signal_ratio": n_sig / n_rows,
                "balance_type": balance_type,
                "sha256": compute_file_sha256(csv_path),
            }
        )
    manifest = {"seed": seed, "dry_run": True, "datasets": manifest_entries}
    (root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def _assert_no_absolute_paths(text: str, *, context: str) -> None:
    forbidden = [r"/home/", r"/Users/", r"/tmp/", r"/var/", r"[A-Za-z]:\\"]
    for pattern in forbidden:
        assert not re.search(pattern, text), (
            f"Found forbidden absolute path pattern {pattern!r} in {context}"
        )


# ---------------------------------------------------------------------------
# 1. Exact CPTP Density-Matrix Equivalence vs Qiskit quantum_info (atol=1e-10)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,cfg",
    [
        ("depolarizing_1q_2q", NoiseChannelConfig(p_1q=0.015, p_2q=0.08)),
        ("thermal_t1_t2_with_idle", NoiseChannelConfig(t1_us=25.0, t2_us=18.0)),
        ("coherent_mul_and_add", NoiseChannelConfig(delta_rel=0.12, delta_add=0.07)),
        (
            "combined_nisq",
            NoiseChannelConfig(
                p_1q=0.008, p_2q=0.06, t1_us=40.0, t2_us=30.0, delta_rel=0.09, delta_add=0.03
            ),
        ),
    ],
)
def test_exact_cptp_equivalence_4q_vs_qiskit(label: str, cfg: NoiseChannelConfig) -> None:
    qc = _build_test_4q_circuit()
    rng = np.random.default_rng(101)
    X = rng.uniform(0.0, math.pi, size=(3, 4))

    engine = ExactNISQDensityMatrixEngine(qc, cfg, batch_size=2)
    rhos = engine.simulate_density_matrices(X)

    for i in range(X.shape[0]):
        ref_dm = _qiskit_reference_evolve(qc, X[i], cfg)
        max_diff = float(np.max(np.abs(rhos[i] - ref_dm.data)))
        assert max_diff < 1e-10, f"{label} sample {i}: max_diff={max_diff:.3e}"

        # Physical density-matrix invariants
        tr = complex(np.trace(rhos[i]))
        assert abs(tr - 1.0) < 1e-10, f"Trace != 1: {tr}"
        assert np.allclose(rhos[i], rhos[i].conj().T, atol=1e-10), "Non-Hermitian rho"
        eigs = np.linalg.eigvalsh(0.5 * (rhos[i] + rhos[i].conj().T))
        assert float(np.min(eigs)) >= -1e-10, f"Negative eigenvalue: {np.min(eigs)}"


def test_exact_cptp_equivalence_8q_combined_and_coherent_fast_path() -> None:
    qc = build_feature_map_circuit("zz_linear", reps=1, num_qubits=8)
    rng = np.random.default_rng(202)
    X = rng.uniform(0.0, math.pi, size=(2, 8))

    # 1. Combined physical NISQ channel on 8 qubits vs Qiskit DensityMatrix + Kraus/SuperOp
    cfg_comb = make_combined_nisq_config(1.5)
    engine_comb = ExactNISQDensityMatrixEngine(qc, cfg_comb, batch_size=2)
    rhos = engine_comb.simulate_density_matrices(X)
    for i in range(X.shape[0]):
        ref_dm = _qiskit_reference_evolve(qc, X[i], cfg_comb)
        assert np.allclose(rhos[i], ref_dm.data, atol=1e-10)
        assert abs(np.trace(rhos[i]) - 1.0) < 1e-10
        assert np.allclose(rhos[i], rhos[i].conj().T, atol=1e-10)
        eigs = np.linalg.eigvalsh(0.5 * (rhos[i] + rhos[i].conj().T))
        assert float(np.min(eigs)) >= -1e-10

    # 2. Pure-state fast path vs density-matrix path under coherent rotation error
    cfg_coh = NoiseChannelConfig(delta_rel=0.15, delta_add=0.05)
    assert cfg_coh.is_pure_state_fast_path
    eng_fast = ExactNISQDensityMatrixEngine(qc, cfg_coh, batch_size=2)
    assert eng_fast._sv_engine is not None
    rhos_fast = eng_fast.simulate_density_matrices(X)
    for i in range(X.shape[0]):
        ref_dm = _qiskit_reference_evolve(qc, X[i], cfg_coh)
        assert np.allclose(rhos_fast[i], ref_dm.data, atol=1e-10)

    # 3. Enforcing physical T2 <= 2*T1 constraint
    with pytest.raises(ValueError, match="T2 <= 2\\*T1"):
        NoiseChannelConfig(t1_us=50.0, t2_us=120.0)


# ---------------------------------------------------------------------------
# 2. Exact Noisy PQK, FQK Hilbert-Schmidt, Compute-Uncompute & Readout Scaling
# ---------------------------------------------------------------------------


def test_exact_noisy_pqk_fqk_and_compute_uncompute_equivalence() -> None:
    qc = _build_test_4q_circuit()
    rng = np.random.default_rng(303)
    X = rng.uniform(0.0, math.pi, size=(4, 4))
    cfg = NoiseChannelConfig(p_1q=0.01, p_2q=0.05, t1_us=30.0, t2_us=20.0, delta_rel=0.05)

    engine = ExactNISQDensityMatrixEngine(qc, cfg, batch_size=2)
    train_state = engine.extract_train_state(X, need_fqk=True, need_pqk=True)
    test_state = engine.stream_test_state(X, train_state, need_fqk=True, need_pqk=True)
    rhos = engine.simulate_density_matrices(X)

    # Verify exact single-qubit Pauli expectations (<X_k>, <Y_k>, <Z_k>) vs Qiskit expectation_value
    R_ref = np.zeros((X.shape[0], 12), dtype=np.float64)
    for i in range(X.shape[0]):
        dm_i = DensityMatrix(rhos[i])
        for q in range(4):
            for p_idx, p_char in enumerate(("X", "Y", "Z")):
                label_str = "I" * (4 - 1 - q) + p_char + "I" * q
                R_ref[i, 3 * q + p_idx] = float(np.real(dm_i.expectation_value(Pauli(label_str))))

    assert np.allclose(train_state["R_train"], R_ref, atol=1e-10)
    assert np.allclose(test_state["R_test"], R_ref, atol=1e-10)

    # Verify exact noisy FQK Hilbert-Schmidt overlap Re(Tr(rho_i rho_j)) and purity Tr(rho^2)
    K_ref = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            K_ref[i, j] = float(np.real(np.trace(rhos[i] @ rhos[j])))
    assert np.allclose(train_state["K_fqk_train"], K_ref, atol=1e-10)
    assert np.allclose(test_state["K_fqk_test"], K_ref, atol=1e-10)
    assert np.allclose(train_state["purities"], np.diag(K_ref), atol=1e-10)
    # PSD check
    assert float(np.min(np.linalg.eigvalsh(train_state["K_fqk_train"]))) >= -1e-10

    # Verify exact O(N) adjoint compute-uncompute FQK vs explicit O(N^2) Qiskit pairwise evolution
    K_cu_fast = engine.compute_noisy_compute_uncompute_fqk(X)
    inv_circ = transpile_for_nisq(engine.transpiled_circuit.inverse())
    K_cu_ref = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        dm_i = _qiskit_reference_evolve(qc, X[i], cfg)
        for j in range(4):
            dm_ij = _qiskit_reference_evolve(inv_circ, X[j], cfg, initial_dm=dm_i)
            K_cu_ref[i, j] = float(np.real(dm_ij.data[0, 0]))
    assert np.allclose(K_cu_fast, K_cu_ref, atol=1e-10)


def test_readout_noise_scaling_and_bitstring_confusion() -> None:
    R = np.array([[0.5, -0.4, 0.8], [-0.2, 0.3, -0.6]])
    K = np.array([[1.0, 0.6], [0.6, 1.0]])
    assert np.allclose(apply_readout_noise_pqk(R, 0.15), 0.70 * R)
    assert np.allclose(apply_readout_noise_pqk(R, 0.50), np.zeros_like(R))
    assert np.allclose(apply_readout_noise_fqk(K, 0.20), 0.60 * K)
    assert np.allclose(apply_readout_noise_fqk(K, 0.50), np.zeros_like(K))

    # Compare fast O(n 2^n) bitstring confusion against explicit Kronecker M^{otimes 3}
    probs = np.array([0.4, 0.1, 0.05, 0.15, 0.05, 0.1, 0.05, 0.1], dtype=np.float64)
    eps = 0.12
    M1 = np.array([[1.0 - eps, eps], [eps, 1.0 - eps]], dtype=np.float64)
    M3 = np.kron(np.kron(M1, M1), M1)
    expected = M3 @ probs
    actual = apply_bitstring_readout_confusion(probs, eps)
    assert np.allclose(actual, expected, atol=1e-12)
    assert abs(float(np.sum(actual)) - 1.0) < 1e-12


# ---------------------------------------------------------------------------
# 3. Resilience Metrics, Crossover Detection, Safe RAM Cap & Zero Leakage
# ---------------------------------------------------------------------------


def test_resilience_metrics_and_crossover_detection() -> None:
    # Linear decay from AUC 0.9 -> 0.7 over eta in [0, 1, 2]
    res = compute_resilience_metrics(
        noise_levels=[0.0, 1.0, 2.0],
        roc_aucs=[0.90, 0.80, 0.70],
        accuracies=[0.80, 0.72, 0.64],
        nominal_idx=1,
    )
    assert math.isclose(res["delta_roc_auc_nominal"], -0.10, abs_tol=1e-12)
    assert math.isclose(res["R_auc_nominal"], 0.75, abs_tol=1e-12)  # (0.8-0.5)/(0.9-0.5)
    assert math.isclose(res["R_auc_severe"], 0.50, abs_tol=1e-12)
    assert math.isclose(res["AURC_auc"], 0.75, abs_tol=1e-12)  # avg of 1.0, 0.75, 0.5
    assert math.isclose(res["R_acc_nominal"], 0.90, abs_tol=1e-12)

    # Crossover overtake at exact midpoint lambda = 1.0
    c_over = detect_crossover_intensity(
        [0.0, 1.0, 2.0],
        compact_scores=[0.78, 0.76, 0.74],
        baseline_scores=[0.82, 0.76, 0.66],
    )
    assert c_over["crossover_detected"] is True
    assert c_over["crossover_type"] == "overtake"
    assert math.isclose(float(c_over["lambda_crossover"]), 1.0, abs_tol=1e-12)

    # Always ahead
    c_ahead = detect_crossover_intensity([0.0, 1.0], [0.85, 0.80], [0.80, 0.70])
    assert c_ahead["crossover_detected"] is True
    assert c_ahead["crossover_type"] == "always_ahead"

    # Never crosses
    c_none = detect_crossover_intensity([0.0, 1.0], [0.70, 0.65], [0.85, 0.80])
    assert c_none["crossover_detected"] is False
    assert c_none["lambda_crossover"] is None


def test_memory_aware_n_jobs_and_zero_test_leakage() -> None:
    # Low-RAM host caps workers safely even with many CPUs
    hw_low = resolve_memory_aware_n_jobs(
        "auto", cpu_count=64, mem_available_gb=3.0, per_worker_ram_gb=1.5, dm_batch_size=32
    )
    assert hw_low["n_jobs_effective"] == 1
    assert hw_low["mem_max_workers"] == 1
    assert hw_low["dm_batch_size"] == 32

    # High-RAM Threadripper-like host reserves OS cores and enables BLAS thread cap
    hw_high = resolve_memory_aware_n_jobs(
        "auto", cpu_count=128, mem_available_gb=220.0, per_worker_ram_gb=1.5, dm_batch_size=32
    )
    assert hw_high["n_jobs_effective"] == 64
    assert hw_high["reserved_cores"] == 8
    assert hw_high["blas_threads_capped_to_1"] is True

    # Zero test-set leakage: mutating X_test_raw must NOT change training Gram or CV-selected params
    rng = np.random.default_rng(404)
    X_tr = rng.normal(size=(24, 8))
    y_tr = np.array([0] * 12 + [1] * 12, dtype=np.int64)
    X_te_a = rng.normal(size=(16, 8))
    X_te_b = rng.normal(loc=50.0, scale=20.0, size=(16, 8))
    y_te = np.array([0] * 8 + [1] * 8, dtype=np.int64)

    tqc = transpile_for_nisq(build_feature_map_circuit("z_feature_map", reps=1, num_qubits=8))
    cfg = NoiseChannelConfig(p_1q=0.005, p_2q=0.02)
    res_a = evaluate_circuit_under_noise_on_split(
        tqc, X_tr, y_tr, X_te_a, y_te,
        train_noise=cfg, encoder_name="quantile_uniform_0_pi", seed=42,
        kernels=("fqk", "pqk"), c_grid=(0.1, 1.0), pqk_gamma_grid=("scale", 0.5),
        cv_folds=2, dm_batch_size=8, return_ideal_artifacts=True,
    )
    res_b = evaluate_circuit_under_noise_on_split(
        tqc, X_tr, y_tr, X_te_b, y_te,
        train_noise=cfg, encoder_name="quantile_uniform_0_pi", seed=42,
        kernels=("fqk", "pqk"), c_grid=(0.1, 1.0), pqk_gamma_grid=("scale", 0.5),
        cv_folds=2, dm_batch_size=8, return_ideal_artifacts=True,
    )
    assert np.allclose(res_a["_artifacts"]["K_fqk_train"], res_b["_artifacts"]["K_fqk_train"], atol=1e-12)
    assert np.allclose(res_a["_artifacts"]["R_train"], res_b["_artifacts"]["R_train"], atol=1e-12)
    assert res_a["fqk"]["best_C"] == res_b["fqk"]["best_C"]
    assert res_a["pqk"]["best_C"] == res_b["pqk"]["best_C"]
    assert math.isclose(res_a["pqk"]["best_gamma_numeric"], res_b["pqk"]["best_gamma_numeric"], abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 4. CLI, Bash Script, Mock W&B Fallback & End-to-End Dry-Run Smoke Test
# ---------------------------------------------------------------------------


def test_cli_parser_and_bash_script_hygiene() -> None:
    parser = nisq_cli.build_parser()
    args = parser.parse_args(["--dry-run", "--no-wandb", "--n-jobs", "2"])
    assert args.dry_run is True
    assert args.no_wandb is True
    assert args.n_jobs == "2"
    assert args.encoder == "quantile_uniform_0_pi"
    assert args.dm_batch_size == 32

    script_path = Path("scripts/exp05_nisq_noise.sh")
    assert script_path.is_file()
    assert os.access(script_path, os.X_OK), "scripts/exp05_nisq_noise.sh must be executable"
    script_text = script_path.read_text(encoding="utf-8")
    _assert_no_absolute_paths(script_text, context="scripts/exp05_nisq_noise.sh")
    chk = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True)
    assert chk.returncode == 0, f"bash -n failed: {chk.stderr}"


def test_mock_wandb_exp04_artifact_fallback(tmp_path: Path) -> None:
    cache_dir = tmp_path / "exp04_cache"
    out_dir = tmp_path / "exp05_out"
    called: list[str] = []

    class _FakeArtifact:
        def download(self, root: str) -> str:
            target = Path(root)
            (target / "frozen_circuits").mkdir(parents=True, exist_ok=True)
            qc = transpile_for_nisq(build_feature_map_circuit("z_feature_map", reps=1, num_qubits=8))
            qpy_p = target / "frozen_circuits" / "ga_pqk_single_obj_best.qpy"
            save_circuit_qpy(qc, qpy_p)
            manifest = {
                "experiment": "exp04-ga-qsvm-pareto",
                "representatives": {
                    "ga_pqk_single_obj_best": {
                        "model_id": "ga_pqk_single_obj_best",
                        "kernel": "pqk",
                        "role": "single_obj_best",
                        "qpy_path": "frozen_circuits/ga_pqk_single_obj_best.qpy",
                    }
                },
            }
            (target / "pareto_circuits_manifest.json").write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            return str(target)

    class _FakeApi:
        def artifact(self, ref: str) -> _FakeArtifact:
            called.append(ref)
            return _FakeArtifact()

    # Point exp04_dir=None, dry_run=False, and override local default by checking cache directly
    info = resolve_exp04_circuits_manifest(
        exp04_dir=None,
        exp04_cache_dir=cache_dir,
        exp04_wandb_artifact="isabeln-universidaddistrital/GA-QSVM-SUSY/exp04-ga-qsvm-results:latest",
        out_root=out_dir,
        dry_run=False,
        api_factory=_FakeApi,
    )
    assert info["source_mode"] in {"wandb_artifact", "local_exp04"}
    if info["source_mode"] == "wandb_artifact":
        assert len(called) == 1
        assert (cache_dir / "pareto_circuits_manifest.json").is_file()


def test_end_to_end_dry_run_smoke_and_zero_absolute_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds_dir = _create_synthetic_susy_dataset_dir(tmp_path / "datasets")
    out_dir = tmp_path / "exp05_dry_out"

    # Minimal mock Exp 4 manifest with compact fast circuits for rapid pytest execution
    exp04_dir = tmp_path / "exp04_mock"
    (exp04_dir / "frozen_circuits").mkdir(parents=True, exist_ok=True)
    reps: dict[str, Any] = {}
    # Build compact mock GA-style circuits (single-parameter rotations, matching Exp 4 QPY exports)
    theta_s = ParameterVector("theta", 8)
    qc_shallow = QuantumCircuit(8)
    for q in range(8):
        qc_shallow.ry(theta_s[q], q)
    qc_shallow.cx(0, 1)
    qc_shallow.cx(2, 3)

    theta_d = ParameterVector("theta", 8)
    qc_deeper = QuantumCircuit(8)
    for q in range(8):
        qc_deeper.h(q)
        qc_deeper.rx(theta_d[q], q)
    for q in range(7):
        qc_deeper.cx(q, q + 1)
    save_circuit_qpy(qc_shallow, exp04_dir / "frozen_circuits" / "shallow.qpy")
    save_circuit_qpy(qc_deeper, exp04_dir / "frozen_circuits" / "deeper.qpy")
    for kernel in ("pqk", "fqk"):
        for role, fname in (
            ("single_obj_best", "deeper.qpy"),
            ("pareto2d_shallow", "shallow.qpy"),
            ("pareto2d_knee", "shallow.qpy"),
            ("pareto3d_shallow", "shallow.qpy"),
            ("pareto3d_knee", "shallow.qpy"),
            ("pareto3d_min_cx", "shallow.qpy"),
            ("pareto3d_max_perf", "deeper.qpy"),
        ):
            mid = f"ga_{kernel}_{role}"
            reps[mid] = {
                "model_id": mid,
                "kernel": kernel,
                "role": role,
                "qpy_path": f"frozen_circuits/{fname}",
            }
    (exp04_dir / "pareto_circuits_manifest.json").write_text(
        json.dumps({"experiment": "mock-exp04", "representatives": reps}, indent=2),
        encoding="utf-8",
    )
    mock_exp04_summary = {
        "experiment": "exp04-ga-qsvm-pareto",
        "ga_config": {"population_size": 40, "num_generations": 200},
        "timings": {
            "offline_search": {
                "by_kernel_mode": {
                    "fqk": {
                        "single_obj": {
                            "n_seeds": 5,
                            "evolution_time_s_mean": 96.0,
                            "evolution_time_s_std": 5.0,
                            "mean_generation_time_s_mean": 0.48,
                            "n_unique_evaluated_mean": 2100.0,
                            "cache_hit_rate_mean": 0.73,
                        },
                        "pareto_2d": {
                            "n_seeds": 5,
                            "evolution_time_s_mean": 62.0,
                            "evolution_time_s_std": 4.0,
                            "mean_generation_time_s_mean": 0.31,
                            "n_unique_evaluated_mean": 1400.0,
                            "cache_hit_rate_mean": 0.82,
                        },
                        "pareto_3d": {
                            "n_seeds": 5,
                            "evolution_time_s_mean": 72.0,
                            "evolution_time_s_std": 6.0,
                            "mean_generation_time_s_mean": 0.36,
                            "n_unique_evaluated_mean": 1880.0,
                            "cache_hit_rate_mean": 0.76,
                        },
                    },
                    "pqk": {
                        "single_obj": {
                            "n_seeds": 5,
                            "evolution_time_s_mean": 95.0,
                            "evolution_time_s_std": 8.0,
                            "mean_generation_time_s_mean": 0.475,
                            "n_unique_evaluated_mean": 2300.0,
                            "cache_hit_rate_mean": 0.71,
                        },
                        "pareto_2d": {
                            "n_seeds": 5,
                            "evolution_time_s_mean": 69.0,
                            "evolution_time_s_std": 5.0,
                            "mean_generation_time_s_mean": 0.345,
                            "n_unique_evaluated_mean": 1560.0,
                            "cache_hit_rate_mean": 0.80,
                        },
                        "pareto_3d": {
                            "n_seeds": 5,
                            "evolution_time_s_mean": 70.0,
                            "evolution_time_s_std": 7.0,
                            "mean_generation_time_s_mean": 0.35,
                            "n_unique_evaluated_mean": 2030.0,
                            "cache_hit_rate_mean": 0.75,
                        },
                    },
                }
            }
        },
    }
    (exp04_dir / "exp04_summary.json").write_text(
        json.dumps(mock_exp04_summary, indent=2),
        encoding="utf-8",
    )

    # Mock W&B module to verify taxonomy + artifact upload + Subgroup 4 timing summaries without network
    logged_runs: list[str] = []
    logged_artifacts: list[str] = []
    logged_summaries: dict[str, dict[str, Any]] = {}

    class _FakeArtifact:
        def __init__(self, name: str, type: str, metadata: dict[str, Any] | None = None) -> None:
            self.name = name
            self.type = type
            self.files: list[str] = []

        def add_dir(self, path: str, name: str | None = None) -> None:
            self.files.append(name or path)

        def add_file(self, path: str, name: str | None = None) -> None:
            self.files.append(name or path)

    class _FakeRun:
        def __init__(self, run_name: str) -> None:
            self.name = run_name
            self.summary: dict[str, Any] = {}
            logged_summaries[run_name] = self.summary

        def log_artifact(self, art: _FakeArtifact) -> None:
            logged_artifacts.append(art.name)

    class _FakeWandb:
        Artifact = _FakeArtifact

        @staticmethod
        def Table(dataframe: pd.DataFrame) -> dict[str, int]:
            return {"rows": len(dataframe)}

        @staticmethod
        def Image(path: str) -> str:
            return Path(path).name

        @staticmethod
        def init(**kwargs: Any) -> _FakeRun:
            run_name = str(kwargs["name"])
            logged_runs.append(run_name)
            return _FakeRun(run_name)

        @staticmethod
        def log(payload: dict[str, Any]) -> None:
            pass

        @staticmethod
        def finish() -> None:
            pass

    monkeypatch.delenv("WANDB_MODE", raising=False)
    res = run_nisq_noise_experiment(
        dataset_dir=ds_dir,
        exp04_dir=exp04_dir,
        output_dir=out_dir,
        encoder="quantile_uniform_0_pi",
        dm_batch_size=8,
        na_population_size=4,
        na_num_generations=2,
        init_depth=6,
        init_cnot=4,
        n_jobs=2,
        dry_run=True,
        enable_wandb=True,
        wandb_module=_FakeWandb,
        n_train_override=12,
        n_test_override=16,
        seeds_override=(42, 43),
    )

    # Verify all 5 tables (CSV + LaTeX)
    expected_tables = [
        "table01_mechanistic_noise_sweeps",
        "table02_combined_nisq_and_crossover",
        "table03_resilience_and_structural_corr",
        "table04_noisy_kernel_geometry",
        "table05_noise_aware_ga_ablation",
    ]
    for stem in expected_tables:
        csv_p = out_dir / "tables" / f"{stem}.csv"
        tex_p = out_dir / "tables" / f"{stem}.tex"
        assert csv_p.is_file() and csv_p.stat().st_size > 0
        assert tex_p.is_file() and tex_p.stat().st_size > 0
        _assert_no_absolute_paths(csv_p.read_text(encoding="utf-8"), context=csv_p.name)
        _assert_no_absolute_paths(tex_p.read_text(encoding="utf-8"), context=tex_p.name)

    # Verify timing CSVs exist and have ZERO absolute paths
    for extra_csv in (
        "online_timing_clean_single_thread.csv",
        "noise_aware_ga_per_seed.csv",
        "noise_aware_ga_history.csv",
    ):
        extra_p = out_dir / "tables" / extra_csv
        assert extra_p.is_file() and extra_p.stat().st_size > 0
        _assert_no_absolute_paths(extra_p.read_text(encoding="utf-8"), context=extra_csv)

    # 1. Verify online timing columns in table01 & table02
    online_timing_cols = (
        "density_matrix_time_s",
        "statevector_time_s",
        "kernel_time_s",
        "fit_time_s",
        "predict_time_s",
        "total_online_time_s",
    )
    t1_df = pd.read_csv(out_dir / "tables" / "table01_mechanistic_noise_sweeps.csv")
    t2_df = pd.read_csv(out_dir / "tables" / "table02_combined_nisq_and_crossover.csv")
    for df_name, df_tbl in (("table01", t1_df), ("table02", t2_df)):
        for base_col in online_timing_cols:
            for suffix in ("_mean", "_std"):
                col = f"{base_col}{suffix}"
                assert col in df_tbl.columns, f"Missing {col} in {df_name}"
                vals = df_tbl[col].to_numpy(dtype=np.float64)
                assert np.all(np.isfinite(vals)), f"Non-finite values in {df_name}.{col}"
                assert np.all(vals >= 0.0), f"Negative values in {df_name}.{col}"

        rbf_rows = df_tbl[df_tbl["model_id"] == "classical_rbf"]
        assert not rbf_rows.empty
        assert np.all(rbf_rows["density_matrix_time_s_mean"].to_numpy() == 0.0)
        assert np.all(rbf_rows["statevector_time_s_mean"].to_numpy() == 0.0)
        assert np.all(rbf_rows["kernel_time_s_mean"].to_numpy() == 0.0)

    # Inactive quantum paths must be strictly 0.0
    t2_q_ideal = t2_df[(t2_df["model_id"] != "classical_rbf") & (t2_df["lambda_intensity"] == 0.0)]
    t2_q_noisy = t2_df[(t2_df["model_id"] != "classical_rbf") & (t2_df["lambda_intensity"] > 0.0)]
    assert not t2_q_ideal.empty and not t2_q_noisy.empty
    assert np.all(t2_q_ideal["density_matrix_time_s_mean"].to_numpy() == 0.0)
    assert np.all(t2_q_ideal["statevector_time_s_mean"].to_numpy() > 0.0)
    assert np.all(t2_q_noisy["statevector_time_s_mean"].to_numpy() == 0.0)
    assert np.all(t2_q_noisy["density_matrix_time_s_mean"].to_numpy() > 0.0)

    t1_q_depol_noisy = t1_df[
        (t1_df["channel"] == "depolarizing")
        & (t1_df["noise_intensity"] > 0.0)
        & (t1_df["model_id"] != "classical_rbf")
    ]
    t1_q_coh_noisy = t1_df[
        (t1_df["channel"] == "coherent_multiplicative")
        & (t1_df["noise_intensity"] > 0.0)
        & (t1_df["model_id"] != "classical_rbf")
    ]
    assert np.all(t1_q_depol_noisy["statevector_time_s_mean"].to_numpy() == 0.0)
    assert np.all(t1_q_depol_noisy["density_matrix_time_s_mean"].to_numpy() > 0.0)
    assert np.all(t1_q_coh_noisy["density_matrix_time_s_mean"].to_numpy() == 0.0)
    assert np.all(t1_q_coh_noisy["statevector_time_s_mean"].to_numpy() > 0.0)

    # 2. Verify offline timing columns & Exp 4 normalized cost ratios in table05 + history
    t5_df = pd.read_csv(out_dir / "tables" / "table05_noise_aware_ga_ablation.csv")
    for col in ("evolution_time_s_mean", "evolution_time_s_std", "mean_generation_time_s_mean"):
        assert col in t5_df.columns
        vals = t5_df[col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(vals)) and np.all(vals >= 0.0)

    na_rows = t5_df[t5_df["family"].isin({"noise_aware_single", "noise_aware_pareto3d"})]
    assert len(na_rows) == 4
    exp04_budget = 40 * 200
    exp05_budget = 4 * 2
    for _, row in na_rows.iterrows():
        k = str(row["kernel"])
        e4_p3d = 72.0 if k == "fqk" else 70.0
        evo_mean = float(row["evolution_time_s_mean"])
        assert evo_mean > 0.0
        assert float(row["mean_generation_time_s_mean"]) > 0.0
        assert 0.0 <= float(row["cache_hit_rate_mean"]) <= 1.0
        expected_ratio_run = evo_mean / e4_p3d
        expected_ratio_eval = (evo_mean / exp05_budget) / (e4_p3d / exp04_budget)
        assert math.isclose(float(row["compute_cost_ratio_per_run"]), expected_ratio_run, rel_tol=1e-6)
        assert math.isclose(float(row["compute_cost_ratio_per_eval"]), expected_ratio_eval, rel_tol=1e-6)

    na_hist_df = pd.read_csv(out_dir / "tables" / "noise_aware_ga_history.csv")
    for hcol in ("generation_time_s", "evolution_time_s", "mean_generation_time_s", "n_unique_evaluated", "cache_hit_rate"):
        assert hcol in na_hist_df.columns
        vals = na_hist_df[hcol].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(vals)) and np.all(vals >= 0.0)

    # Verify all 5 figures (PDF + PNG)
    expected_figs = [
        "fig01_mechanistic_noise_curves",
        "fig02_combined_nisq_crossover",
        "fig03_retention_and_structural_correlation",
        "fig04_noise_induced_kernel_collapse",
        "fig05_noise_aware_ga_vs_pareto",
    ]
    for stem in expected_figs:
        pdf_p = out_dir / "figures" / f"{stem}.pdf"
        png_p = out_dir / "figures" / f"{stem}.png"
        assert pdf_p.is_file() and pdf_p.stat().st_size > 100
        assert png_p.is_file() and png_p.stat().st_size > 100

    # Verify frozen noise-aware QPY round-trip + manifest + summary JSON zero absolute paths
    na_manifest_p = out_dir / "frozen_noise_aware_circuits" / "noise_aware_manifest.json"
    assert na_manifest_p.is_file()
    na_manifest_text = na_manifest_p.read_text(encoding="utf-8")
    _assert_no_absolute_paths(na_manifest_text, context="noise_aware_manifest.json")
    na_manifest = json.loads(na_manifest_text)
    assert len(na_manifest["circuits"]) == 4
    for mid, meta in na_manifest["circuits"].items():
        qpy_file = out_dir / meta["qpy_path"]
        assert qpy_file.is_file(), f"Missing frozen QPY for {mid}: {meta['qpy_path']}"
        reloaded = load_circuit_qpy(qpy_file)
        assert reloaded.num_qubits == 8
        assert reloaded.num_parameters == 8

    summary_p = out_dir / "exp05_summary.json"
    assert summary_p.is_file()
    summary_text = summary_p.read_text(encoding="utf-8")
    _assert_no_absolute_paths(summary_text, context="exp05_summary.json")
    summary = json.loads(summary_text)
    assert summary["experiment"] == EXPERIMENT_NAME
    assert summary["dataset_integrity"]["all_checksums_verified"] is True
    assert len(summary["fqk_swap_vs_compute_uncompute"]) >= 1

    # 3. Verify structured timings block in exp05_summary.json
    assert "timings" in summary
    timings = summary["timings"]
    for top_key in ("hardware", "offline_search", "online_evaluation", "total_pipeline_wall_time_s"):
        assert top_key in timings
    assert float(timings["total_pipeline_wall_time_s"]) > 0.0

    t_hw = timings["hardware"]
    for hw_key in ("detected_cpus", "available_ram_gb", "requested_n_jobs", "n_jobs_effective", "density_matrix_batch_size"):
        assert hw_key in t_hw

    t_off = timings["offline_search"]
    assert float(t_off["noise_aware_ga_subgroup_wall_time_s"]) > 0.0
    assert float(t_off["total_offline_cpu_equiv_time_s"]) > 0.0
    assert float(t_off["wall_times_n_jobs_ceiling_s"]) >= float(t_off["noise_aware_ga_subgroup_wall_time_s"])
    assert t_off["exp04_timings_source"] is not None
    _assert_no_absolute_paths(str(t_off["exp04_timings_source"]), context="exp04_timings_source")
    for k in ("fqk", "pqk"):
        for mode in ("noise_aware_single", "noise_aware_pareto3d"):
            entry = t_off["by_kernel_mode"][k][mode]
            assert float(entry["evolution_time_s_mean"]) > 0.0
            assert float(entry["mean_generation_time_s_mean"]) > 0.0
            assert entry["compute_cost_ratio_per_run"] is not None
            assert entry["compute_cost_ratio_per_eval"] is not None

    t_on = timings["online_evaluation"]
    for wkey in (
        "subgroup1_mechanistic_wall_time_s",
        "subgroup2_combined_wall_time_s",
        "subgroup3_geometry_wall_time_s",
        "subgroup4_holdout_wall_time_s",
        "clean_single_thread_pass_wall_time_s",
    ):
        assert float(t_on[wkey]) >= 0.0
    assert t_on["sweep_timing_mode"] == "parallel_workers_blas1"
    clean_bench = t_on["clean_single_thread_benchmark"]
    assert "lambda_0.0" in clean_bench and "lambda_1.0" in clean_bench
    for lam_k in ("lambda_0.0", "lambda_1.0"):
        assert "classical_rbf" in clean_bench[lam_k]
        rbf_t = clean_bench[lam_k]["classical_rbf"]
        assert rbf_t["density_matrix_time_s"] == 0.0
        assert rbf_t["statevector_time_s"] == 0.0
        assert rbf_t["kernel_time_s"] == 0.0
        assert rbf_t["total_online_time_s"] >= 0.0
        q_models = [m for m in clean_bench[lam_k] if m != "classical_rbf"]
        assert len(q_models) >= 2
        for qm in q_models:
            qt = clean_bench[lam_k][qm]
            for fkey in online_timing_cols:
                assert math.isfinite(float(qt[fkey])) and float(qt[fkey]) >= 0.0
            if lam_k == "lambda_0.0":
                assert qt["density_matrix_time_s"] == 0.0
                assert qt["statevector_time_s"] > 0.0
            else:
                assert qt["statevector_time_s"] == 0.0
                assert qt["density_matrix_time_s"] > 0.0

    # Verify W&B taxonomy, Subgroup 4 timing summaries & artifact upload
    assert DEFAULT_WANDB_ARTIFACT_NAME in logged_artifacts
    assert any("exp05__mechanistic-noise-sweeps__" in r for r in logged_runs)
    assert any("exp05__combined-nisq-stress__" in r for r in logged_runs)
    assert any("exp05__noise-kernel-geometry-and-retention__" in r for r in logged_runs)
    sg4_run_names = [r for r in logged_runs if "exp05__noise-aware-ga-ablation__" in r]
    assert len(sg4_run_names) == 1
    sg4_summary = logged_summaries[sg4_run_names[0]]
    assert "noise_aware_ga_subgroup_wall_time_s" in sg4_summary
    assert "pqk_noise_aware_pareto3d_compute_cost_ratio_per_eval" in sg4_summary
    assert res["wandb"]["logged"] is True


def test_exp04_timings_graceful_fallback_when_absent(tmp_path: Path) -> None:
    manifest_p = tmp_path / "isolated_exp04" / "pareto_circuits_manifest.json"
    manifest_p.parent.mkdir(parents=True, exist_ok=True)
    manifest_p.write_text(json.dumps({"representatives": {}}), encoding="utf-8")

    loaded = _load_exp04_offline_timings(
        {"manifest_path": manifest_p},
        exp04_dir=manifest_p.parent,
        out_root=tmp_path,
    )
    assert loaded["available"] is False
    assert loaded["source_relative"] is None
    assert loaded["total_evals"] is None

    # Verify fig05 cost-comparison panel degrades cleanly when Exp 4 ratios are NaN
    hist_df = pd.DataFrame(
        [
            {
                "kernel": "pqk",
                "mode_name": "noise_aware_pareto3d",
                "seed": 42,
                "generation": 1,
                "mean_transpiled_depth": 10.0,
                "elite_transpiled_depth": 8.0,
                "mean_transpiled_n_cx": 4.0,
                "elite_transpiled_n_cx": 3.0,
            }
        ]
    )
    curves_df = pd.DataFrame(
        [
            {"model_id": "na_pqk_noise_aware_pareto3d", "lambda_intensity": 0.0, "roc_auc_mean": 0.78},
            {"model_id": "na_pqk_noise_aware_pareto3d", "lambda_intensity": 1.0, "roc_auc_mean": 0.75},
            {"model_id": "classical_rbf", "lambda_intensity": 0.0, "roc_auc_mean": 0.80},
        ]
    )
    t5_df = pd.DataFrame(
        [
            {
                "model_id": "na_pqk_noise_aware_pareto3d",
                "family": "noise_aware_pareto3d",
                "kernel": "pqk",
                "display_label": "NA-PQK Pareto-3D",
                "AURC_auc": 0.85,
                "evolution_time_s_mean": 12.0,
                "evolution_wall_time_s": 12.0,
                "compute_cost_ratio_vs_ideal": 4.0,
                "compute_cost_ratio_per_run": math.nan,
                "compute_cost_ratio_per_eval": math.nan,
            }
        ]
    )
    figs_dir = tmp_path / "figures"
    figs_dir.mkdir(parents=True, exist_ok=True)
    out = _plot_fig05_noise_aware_ga_vs_pareto(hist_df, curves_df, t5_df, figs_dir)
    assert (figs_dir.parent / out["pdf"]).is_file()
    assert (figs_dir.parent / out["png"]).is_file()
