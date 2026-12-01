from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from ga_qsvm.cli.hardware_validation import build_parser as build_exp06_parser
from ga_qsvm.experiments.hardware_validation import (
    NUM_QUBITS,
    apply_asymmetric_readout_to_probs,
    build_exp06_circuit_catalog,
    build_fqk_compute_uncompute_circuit,
    build_pqk_basis_circuits,
    build_qpu_preflight_plan,
    compact_transpiled_circuit_and_noise_model,
    connect_ibm_runtime_service,
    extract_backend_calibration_snapshot,
    load_ibm_credentials,
    p0_from_bitstring_counts,
    pauli_expectations_from_bitstring_counts,
    prepare_qpu_splits,
    project_kernel_to_psd,
    resolve_exp04_manifest_for_exp06,
    resolve_fake_backends,
    run_hardware_validation_experiment,
    run_qpu_submit,
    run_subgroup4_qpu_analysis,
    sample_pqk_bloch_from_basis_probs,
    select_best_8qubit_patch,
    simulate_fqk_exact_p0_matrices,
    simulate_pqk_exact_basis_probs,
    transpile_circuit_for_hardware_patch,
)
from ga_qsvm.experiments.nisq_noise import transpile_for_nisq
from ga_qsvm.experiments.standard_qsvm import (
    VectorizedStatevectorEngine,
    build_feature_map_circuit,
    compute_fqk_kernel,
)


ABS_PATH_PATTERNS = (
    re.compile(r"/home/[^\s\"']+"),
    re.compile(r"/Users/[^\s\"']+"),
    re.compile(r"/root/[^\s\"']+"),
    re.compile(r"/tmp/[^\s\"']+"),
    re.compile(r"[A-Za-z]:\\[^\s\"']+"),
)


def _assert_no_absolute_paths_in_dir(root: Path) -> None:
    text_exts = {".json", ".csv", ".tex", ".md", ".txt"}
    for fpath in sorted(root.rglob("*")):
        if not fpath.is_file() or fpath.suffix.lower() not in text_exts:
            continue
        content = fpath.read_text(encoding="utf-8", errors="ignore")
        for pat in ABS_PATH_PATTERNS:
            match = pat.search(content)
            assert match is None, (
                f"Forbidden absolute path '{match.group(0)}' found in {fpath.name}"
            )


def _make_synthetic_susy_dataset_dir(base_dir: Path) -> Path:
    """Create a tiny SHA-256 verified synthetic SUSY benchmark dataset directory for isolated tests."""
    import hashlib
    from ga_qsvm.experiments.standard_qsvm import REQUIRED_SPLIT_FILES, SUSY_TARGET_COLUMN

    ds_dir = base_dir / "datasets"
    ds_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    cols = [
        "lepton_1_pT",
        "lepton_1_eta",
        "lepton_1_phi",
        "lepton_2_pT",
        "lepton_2_eta",
        "lepton_2_phi",
        "missing_energy_magnitude",
        "missing_energy_phi",
    ]

    def _make_df(n: int) -> pd.DataFrame:
        y = np.array([0] * (n // 2) + [1] * (n - n // 2), dtype=np.int64)
        X = rng.normal(loc=0.0, scale=1.0, size=(n, 8))
        X[y == 1, 0] += 0.9
        X[y == 1, 6] += 0.7
        df = pd.DataFrame(X, columns=cols)
        df[SUSY_TARGET_COLUMN] = y
        return df

    datasets_list: list[dict[str, Any]] = []
    for split_id, fname in REQUIRED_SPLIT_FILES.items():
        nrows = 120
        fpath = ds_dir / fname
        _make_df(nrows).to_csv(fpath, index=False)
        sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        datasets_list.append(
            {
                "split_id": split_id,
                "filename": fname,
                "sha256": sha,
                "n_rows": nrows,
            }
        )
    manifest = {
        "dataset": "susy-synthetic-test",
        "datasets": datasets_list,
    }
    (ds_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return ds_dir


# ---------------------------------------------------------------------------
# 1. Credential Loader, Channel Fallback & Zero Secret Leakage
# ---------------------------------------------------------------------------


def test_credential_loader_and_zero_secret_leakage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret_key = "SUPER_SECRET_IBM_API_KEY_99999"
    secret_crn = "crn:v1:bluemix:public:quantum-computing:us-east:a/SECRET_CRN_88888::"

    monkeypatch.delenv("API_KEY_IBM_Q", raising=False)
    monkeypatch.delenv("CRN_IBM_Q", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        f'API_KEY_IBM_Q="{secret_key}"\nCRN_IBM_Q="{secret_crn}"\n',
        encoding="utf-8",
    )

    creds = load_ibm_credentials(env_file)
    assert creds["api_key"] == secret_key
    assert creds["crn"] == secret_crn

    # Verify channel fallback from ibm_quantum_platform -> ibm_cloud
    seen_channels: list[str] = []

    class _FakeService:
        def __init__(self, *, channel: str, token: str, instance: str | None = None) -> None:
            seen_channels.append(channel)
            if channel == "ibm_quantum_platform":
                raise ValueError("Invalid channel: ibm_quantum_platform")
            self.channel = channel
            self._token = token
            self._instance = instance

    svc, used_channel = connect_ibm_runtime_service(dotenv_path=env_file, service_cls=_FakeService)
    assert seen_channels == ["ibm_quantum_platform", "ibm_cloud"]
    assert used_channel == "ibm_cloud"
    assert svc.channel == "ibm_cloud"

    # Run a tiny dry-run offline experiment with this .env and verify secrets NEVER leak
    ds_dir = _make_synthetic_susy_dataset_dir(tmp_path)
    out_dir = tmp_path / "exp06_secret_check"
    res = run_hardware_validation_experiment(
        stage="offline",
        dataset_dir=ds_dir,
        output_dir=out_dir,
        dry_run=True,
        n_jobs=1,
        enable_wandb=False,
        dotenv_path=env_file,
    )
    captured = capsys.readouterr()
    assert secret_key not in captured.out
    assert secret_key not in captured.err
    assert secret_crn not in captured.out
    assert secret_crn not in captured.err

    summary_text = json.dumps(res["summary"])
    assert secret_key not in summary_text
    assert secret_crn not in summary_text
    assert res["summary"]["ibm_credentials_configured"] is True

    for fpath in out_dir.rglob("*"):
        if fpath.is_file() and fpath.suffix.lower() in {".json", ".csv", ".tex"}:
            txt = fpath.read_text(encoding="utf-8", errors="ignore")
            assert secret_key not in txt
            assert secret_crn not in txt


# ---------------------------------------------------------------------------
# 2. 8-Qubit Subgraph Compaction Matches Exact Statevector When Noise Disabled
# ---------------------------------------------------------------------------


def test_compact_transpiled_circuit_is_8q_and_matches_statevector() -> None:
    backends = resolve_fake_backends()
    qc = build_feature_map_circuit("zz_linear", reps=1, num_qubits=NUM_QUBITS)
    rng = np.random.default_rng(123)
    X_sample = rng.uniform(0.0, np.pi, size=(3, NUM_QUBITS))

    sv_engine = VectorizedStatevectorEngine(transpile_for_nisq(qc))
    psi_exact = sv_engine.simulate_statevectors(X_sample)
    probs_exact = np.abs(psi_exact) ** 2

    for b_key in ("eagle_r3", "heron"):
        backend = backends[b_key]
        assert backend.num_qubits >= 127
        patch = select_best_8qubit_patch(backend, num_qubits=NUM_QUBITS)
        assert len(patch["physical_qubits"]) == NUM_QUBITS

        qc_m = qc.copy()
        qc_m.measure_all()
        isa_qc, compact_qc, active_phys = transpile_circuit_for_hardware_patch(qc_m, backend, patch)
        assert isa_qc.num_qubits == backend.num_qubits
        assert compact_qc.num_qubits == NUM_QUBITS
        assert len(active_phys) == NUM_QUBITS

        c_qc, nm_clean, meta_clean = compact_transpiled_circuit_and_noise_model(
            isa_qc, backend, active_phys, include_noise=False
        )
        assert c_qc.num_qubits == NUM_QUBITS
        assert nm_clean.noise_qubits == []

        # Simulate without noise and compare exact probabilities to Statevector
        from ga_qsvm.experiments.hardware_validation import simulate_compact_circuit_probabilities

        probs_aer = simulate_compact_circuit_probabilities(c_qc, nm_clean, meta_clean, X_sample)
        np.testing.assert_allclose(probs_aer, probs_exact, atol=1e-10)

        # Also check noisy NoiseModel uses strictly compact qubits 0..7
        _, nm_noisy, meta_noisy = compact_transpiled_circuit_and_noise_model(
            isa_qc, backend, active_phys, include_noise=True
        )
        assert all(0 <= q < NUM_QUBITS for q in nm_noisy.noise_qubits)
        assert meta_noisy["readout_matrices"].shape == (NUM_QUBITS, 2, 2)


# ---------------------------------------------------------------------------
# 3. PQK 3-Basis (Z, X, Y) Expectation Reconstruction (Exact & Finite-Shot)
# ---------------------------------------------------------------------------


def test_pqk_three_basis_expectations_match_statevector_exact_and_shots() -> None:
    backends = resolve_fake_backends()
    heron = backends["heron"]
    patch = select_best_8qubit_patch(heron, num_qubits=NUM_QUBITS)

    # Use a circuit with non-adjacent entanglement to verify SWAP/clbit permutation handling
    qc = build_feature_map_circuit("zz_linear", reps=1, num_qubits=NUM_QUBITS)
    qc.cx(0, 5)
    qc.cx(2, 7)

    rng = np.random.default_rng(77)
    X = rng.uniform(0.0, np.pi, size=(4, NUM_QUBITS))

    # Exact Statevector Bloch expectations
    sv_engine = VectorizedStatevectorEngine(transpile_for_nisq(qc))
    bloch_exact = sv_engine.statevectors_to_1rdm_pauli(sv_engine.simulate_statevectors(X))

    # Reconstruct via 3-basis compacted AerSimulator with noise disabled
    basis_probs, _, _ = simulate_pqk_exact_basis_probs(
        qc, heron, patch, X, include_noise=False
    )
    bloch_inf = sample_pqk_bloch_from_basis_probs(
        basis_probs["X"], basis_probs["Y"], basis_probs["Z"], shots=None, seed=42
    )
    np.testing.assert_allclose(bloch_inf, bloch_exact, atol=1e-10)

    # Finite-shot mode: within 4 sigma (std <= 1/sqrt(S))
    shots = 4096
    bloch_shots = sample_pqk_bloch_from_basis_probs(
        basis_probs["X"], basis_probs["Y"], basis_probs["Z"], shots=shots, seed=42
    )
    max_err = float(np.max(np.abs(bloch_shots - bloch_exact)))
    assert max_err < 4.5 / np.sqrt(shots)

    # Direct bitstring counts helper check on known state |+>_0 |1>_1 |0>_{2..7}
    counts = {"00000010": 600, "00000011": 400}
    exp_z = pauli_expectations_from_bitstring_counts(counts, num_qubits=8)
    assert pytest.approx(exp_z[0], abs=1e-12) == 0.2   # 0.6*(+1) + 0.4*(-1)
    assert pytest.approx(exp_z[1], abs=1e-12) == -1.0  # bit 1 is always '1'
    assert pytest.approx(exp_z[2], abs=1e-12) == 1.0   # bit 2 is always '0'


# ---------------------------------------------------------------------------
# 4. FQK Compute-Uncompute P(0^8), Adjoint Equivalence & PSD Clipping Invariants
# ---------------------------------------------------------------------------


def test_fqk_compute_uncompute_matches_exact_fidelity_adjoint_and_psd() -> None:
    backends = resolve_fake_backends()
    heron = backends["heron"]
    patch = select_best_8qubit_patch(heron, num_qubits=NUM_QUBITS)

    qc = build_feature_map_circuit("zz_linear", reps=1, num_qubits=NUM_QUBITS)
    rng = np.random.default_rng(99)
    X = rng.uniform(0.0, np.pi, size=(5, NUM_QUBITS))

    sv_engine = VectorizedStatevectorEngine(transpile_for_nisq(qc))
    psi = sv_engine.simulate_statevectors(X)
    K_exact = compute_fqk_kernel(psi, psi)

    # Noiseless compute-uncompute (both direct and O(N) adjoint) must match |<psi_i|psi_j>|^2 to 1e-10
    K_direct_clean, _, _, _ = simulate_fqk_exact_p0_matrices(
        qc, heron, patch, X, None, include_noise=False, method="direct"
    )
    K_adj_clean, _, _, _ = simulate_fqk_exact_p0_matrices(
        qc, heron, patch, X, None, include_noise=False, method="adjoint"
    )
    np.testing.assert_allclose(K_direct_clean, K_exact, atol=1e-10)
    np.testing.assert_allclose(K_adj_clean, K_exact, atol=1e-10)

    # Noisy compute-uncompute: O(N) Hilbert-Schmidt adjoint must match O(N^2) direct AerSimulator to 1e-10!
    K_direct_noisy, _, _, _ = simulate_fqk_exact_p0_matrices(
        qc, heron, patch, X, None, include_noise=True, method="direct"
    )
    K_adj_noisy, _, _, _ = simulate_fqk_exact_p0_matrices(
        qc, heron, patch, X, None, include_noise=True, method="adjoint"
    )
    np.testing.assert_allclose(K_adj_noisy, K_direct_noisy, atol=1e-10)
    assert float(np.mean(np.diag(K_direct_noisy))) < 1.0  # Noise strictly degrades diagonal fidelity

    # Bitstring P(0^8) helper check
    assert pytest.approx(p0_from_bitstring_counts({"00000000": 75, "00000001": 25}), abs=1e-12) == 0.75

    # PSD clipping invariants on an indefinite noisy matrix
    K_indef = np.array(
        [[1.0, 0.9, 0.9], [0.9, 1.0, -0.5], [0.9, -0.5, 1.0]], dtype=np.float64
    )
    K_psd, info = project_kernel_to_psd(K_indef)
    assert info["min_eig_before_psd"] < 0.0
    assert info["psd_distortion_fro"] > 0.0
    assert float(np.min(np.linalg.eigvalsh(K_psd))) >= -1e-12
    np.testing.assert_allclose(K_psd, K_psd.T, atol=1e-14)


# ---------------------------------------------------------------------------
# 5. QPU Preflight Budget Guard & --run-qpu Safety Gate
# ---------------------------------------------------------------------------


def test_qpu_preflight_budget_guard_and_run_qpu_gate(tmp_path: Path) -> None:
    backends = resolve_fake_backends()
    heron = backends["heron"]
    patch = select_best_8qubit_patch(heron, num_qubits=NUM_QUBITS)

    out_dir = tmp_path / "preflight_test"
    exp04_info = resolve_exp04_manifest_for_exp06(out_root=out_dir, dry_run=True)
    catalog = build_exp06_circuit_catalog(exp04_info, out_root=out_dir, num_qubits=NUM_QUBITS)

    # Full plan fits under 360 s budget
    plan = build_qpu_preflight_plan(
        catalog=catalog,
        backend_or_snapshot=heron,
        patch_info=patch,
        qpu_part="all",
        max_qpu_seconds=360.0,
        output_dir=out_dir,
        dry_run=False,
    )
    assert plan["within_budget"] is True
    assert plan["total_jobs"] == 7  # 4 PQK + 3 FQK
    assert plan["total_estimated_qpu_seconds"] <= 360.0
    assert (out_dir / "qpu_preflight_plan.json").is_file()

    # Over-budget limit MUST fail loudly
    with pytest.raises(RuntimeError, match="budget exceeded"):
        build_qpu_preflight_plan(
            catalog=catalog,
            backend_or_snapshot=heron,
            patch_info=patch,
            qpu_part="all",
            max_qpu_seconds=10.0,
            output_dir=out_dir,
            dry_run=False,
        )

    # run_qpu_submit MUST refuse when run_qpu=False
    ds_dir = _make_synthetic_susy_dataset_dir(tmp_path)
    pool_df = pd.read_csv(ds_dir / "susy_quantum_pool_5k_balanced.csv")
    hold_df = pd.read_csv(ds_dir / "susy_test_holdout_10k_stratified.csv")
    feat_cols = [c for c in pool_df.columns if c != "signal"]
    qpu_splits = prepare_qpu_splits(
        pool_df[feat_cols].to_numpy(),
        pool_df["signal"].to_numpy(),
        hold_df[feat_cols].to_numpy(),
        hold_df["signal"].to_numpy(),
        dry_run=True,
    )
    with pytest.raises(RuntimeError, match="--run-qpu"):
        run_qpu_submit(
            catalog=catalog,
            backend=heron,
            patch_info=patch,
            qpu_splits=qpu_splits,
            output_dir=out_dir,
            run_qpu=False,
            dry_run=True,
        )


# ---------------------------------------------------------------------------
# 6. Mocked End-to-End qpu-submit -> qpu_raw -> Skip-on-Resume -> analyze
# ---------------------------------------------------------------------------


class _MockBitArray:
    def __init__(self, counts_list: list[dict[str, int]]) -> None:
        self._counts = counts_list

    def get_counts(self, idx: int) -> dict[str, int]:
        return self._counts[idx]


class _MockPubData:
    def __init__(self, counts_list: list[dict[str, int]]) -> None:
        self.meas = _MockBitArray(counts_list)


class _MockPubResult:
    def __init__(self, counts_list: list[dict[str, int]]) -> None:
        self.data = _MockPubData(counts_list)


class _MockRuntimeJob:
    def __init__(self, job_id: str, pub_results: list[_MockPubResult], billed_s: float) -> None:
        self._id = job_id
        self._res = pub_results
        self._billed_s = billed_s

    def job_id(self) -> str:
        return self._id

    def result(self) -> list[_MockPubResult]:
        return self._res

    def metrics(self) -> dict[str, Any]:
        return {"usage": {"quantum_seconds": self._billed_s}}


def test_mocked_qpu_submit_resume_and_analyze_pipeline(tmp_path: Path) -> None:
    backends = resolve_fake_backends()
    heron = backends["heron"]
    heron_snap = extract_backend_calibration_snapshot(heron, source="mock_heron")
    patch = select_best_8qubit_patch(heron, num_qubits=NUM_QUBITS)

    ds_dir = _make_synthetic_susy_dataset_dir(tmp_path)
    out_dir = tmp_path / "exp06_mock_qpu"
    exp04_info = resolve_exp04_manifest_for_exp06(out_root=out_dir, dry_run=True)
    catalog = build_exp06_circuit_catalog(exp04_info, out_root=out_dir, num_qubits=NUM_QUBITS)

    pool_df = pd.read_csv(ds_dir / "susy_quantum_pool_5k_balanced.csv")
    hold_df = pd.read_csv(ds_dir / "susy_test_holdout_10k_stratified.csv")
    feat_cols = [c for c in pool_df.columns if c != "signal"]
    qpu_splits = prepare_qpu_splits(
        pool_df[feat_cols].to_numpy(),
        pool_df["signal"].to_numpy(),
        hold_df[feat_cols].to_numpy(),
        hold_df["signal"].to_numpy(),
        dry_run=True,
    )

    submit_calls: list[int] = []

    class _MockSamplerV2:
        def __init__(self, mode: Any) -> None:
            self.mode = mode

        def run(self, pubs: list[tuple[Any, np.ndarray]], shots: int = 128) -> _MockRuntimeJob:
            submit_calls.append(len(pubs))
            rng = np.random.default_rng(100 + len(submit_calls))
            pub_results: list[_MockPubResult] = []
            for _isa_qc, param_arr in pubs:
                n_items = param_arr.shape[0]
                c_list: list[dict[str, int]] = []
                for idx in range(n_items):
                    n0 = int(rng.integers(shots // 2, shots))
                    c_list.append({"00000000": n0, "00000001": shots - n0})
                pub_results.append(_MockPubResult(c_list))
            return _MockRuntimeJob(
                job_id=f"mock-job-{len(submit_calls)}",
                pub_results=pub_results,
                billed_s=4.5,
            )

    selected_models = ["ga_pqk_pareto3d_knee", "ga_fqk_pareto3d_knee"]
    manifest_1 = run_qpu_submit(
        catalog=catalog,
        backend=heron,
        patch_info=patch,
        qpu_splits=qpu_splits,
        output_dir=out_dir,
        run_qpu=True,
        qpu_part="all",
        qpu_models=selected_models,
        max_qpu_seconds=120.0,
        dry_run=True,
        sampler_cls=_MockSamplerV2,
    )
    assert len(submit_calls) == 2  # 1 PQK job + 1 FQK job
    assert "pqk__ga_pqk_pareto3d_knee" in manifest_1["jobs"]
    assert "fqk__ga_fqk_pareto3d_knee" in manifest_1["jobs"]
    assert (out_dir / "qpu_raw" / "pqk__ga_pqk_pareto3d_knee.npz").is_file()
    assert (out_dir / "qpu_raw" / "fqk__ga_fqk_pareto3d_knee.npz").is_file()

    # Re-running without --force-qpu MUST skip already-persisted jobs (zero new sampler calls!)
    run_qpu_submit(
        catalog=catalog,
        backend=heron,
        patch_info=patch,
        qpu_splits=qpu_splits,
        output_dir=out_dir,
        run_qpu=True,
        qpu_part="all",
        qpu_models=selected_models,
        max_qpu_seconds=120.0,
        force_qpu=False,
        dry_run=True,
        sampler_cls=_MockSamplerV2,
    )
    assert len(submit_calls) == 2

    # Run --stage analyze (zero IBM network calls) and verify Table 4 + Fig 4
    res_ana = run_hardware_validation_experiment(
        stage="analyze",
        dataset_dir=ds_dir,
        output_dir=out_dir,
        dry_run=True,
        n_jobs=1,
        enable_wandb=False,
    )
    assert res_ana["summary"]["qpu_highlights"]["status"] == "completed"
    assert res_ana["summary"]["qpu_highlights"]["n_qpu_jobs_persisted"] == 2
    assert pytest.approx(res_ana["summary"]["qpu_usage_seconds"], abs=1e-6) == 9.0
    assert (out_dir / "tables" / "table04_ibm_qpu_validation.csv").is_file()
    assert (out_dir / "tables" / "table04_ibm_qpu_validation.tex").is_file()
    assert (out_dir / "figures" / "fig04_ideal_vs_fakebackend_vs_qpu.pdf").is_file()
    assert (out_dir / "figures" / "fig04_ideal_vs_fakebackend_vs_qpu.png").is_file()

    df_t04 = pd.read_csv(out_dir / "tables" / "table04_ibm_qpu_validation.csv")
    assert "ideal_train1000_to_qpu_test60" in set(df_t04["regime"])
    assert "qpu_gram_16x16" in set(df_t04["regime"])
    _assert_no_absolute_paths_in_dir(out_dir)


# ---------------------------------------------------------------------------
# 7. CLI Parser Hygiene & End-to-End Dry-Run Script + Zero Absolute Paths
# ---------------------------------------------------------------------------


def test_cli_parser_defaults_and_flags() -> None:
    parser = build_exp06_parser()
    args = parser.parse_args([])
    assert args.stage == "offline"
    assert args.backend == "ibm_fez"
    assert args.run_qpu is False
    assert args.max_qpu_seconds == 360.0
    assert args.qpu_part == "all"
    assert args.encoder == "quantile_uniform_0_pi"


def test_bash_wrapper_dry_run_end_to_end_and_zero_abs_paths(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "exp06_hardware_validation.sh"
    assert script.is_file()
    assert os.access(script, os.X_OK)

    ds_dir = _make_synthetic_susy_dataset_dir(tmp_path)
    out_rel = Path("results/exp06_hardware_validation_pytest_smoke")
    out_abs = repo_root / out_rel

    env = os.environ.copy()
    env.update(
        {
            "DRY_RUN": "1",
            "WANDB_MODE": "disabled",
            "N_JOBS": "2",
            "DATASET_DIR": str(ds_dir),
            "OUTPUT_DIR": str(out_rel),
        }
    )
    proc = subprocess.run(
        [str(script)],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        assert proc.returncode == 0, f"Dry-run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert (out_abs / "exp06_summary.json").is_file()
        for tname in (
            "table01_hardware_transpilation_audit",
            "table02_finite_shot_ablation",
            "table03_calibrated_fakebackend_benchmark",
            "table04_ibm_qpu_validation",
        ):
            assert (out_abs / "tables" / f"{tname}.csv").is_file()
            assert (out_abs / "tables" / f"{tname}.tex").is_file()
        for fname in (
            "fig01_hardware_transpilation_overhead",
            "fig02_finite_shot_curves_and_snr",
            "fig03_eagle_vs_heron_sim_to_real",
            "fig04_ideal_vs_fakebackend_vs_qpu",
        ):
            assert (out_abs / "figures" / f"{fname}.pdf").is_file()
            assert (out_abs / "figures" / f"{fname}.png").is_file()

        summary = json.loads((out_abs / "exp06_summary.json").read_text(encoding="utf-8"))
        assert summary["qpu_highlights"]["status"] == "pending_qpu_execution"
        assert summary["qpu_usage_seconds"] == 0.0
        _assert_no_absolute_paths_in_dir(out_abs)
    finally:
        # Clean up temporary smoke output inside repo results/
        import shutil

        if out_abs.exists():
            shutil.rmtree(out_abs, ignore_errors=True)
