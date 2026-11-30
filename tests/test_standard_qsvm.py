from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from squlearn import Executor
from squlearn.encoding_circuit import QiskitEncodingCircuit
from squlearn.kernel import ProjectedQuantumKernel

from ga_qsvm.cli import standard_qsvm as standard_qsvm_cli
from ga_qsvm.datasets.susy import (
    SUSY_LOW_LEVEL_FEATURES,
    SUSY_TARGET_COLUMN,
    compute_file_sha256,
)
from ga_qsvm.experiments.standard_qsvm import (
    ANSATZ_FAMILIES,
    REQUIRED_SPLIT_FILES,
    PercentileClipMinMaxScaler,
    QuantileUniformAngularScaler,
    VectorizedStatevectorEngine,
    build_feature_map_circuit,
    compute_fqk_kernel,
    compute_pqk_kernel,
    resolve_and_verify_datasets,
    resolve_safe_n_jobs,
    run_standard_qsvm_experiment,
)


def _create_synthetic_susy_dataset_dir(root: Path, *, seed: int = 123) -> Path:
    """Create a valid 4-split SUSY directory + SHA-256 dataset_manifest.json for tests."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    split_specs = [
        ("holdout_10k", REQUIRED_SPLIT_FILES["holdout_10k"], 160, 0.46, "stratified"),
        ("dev_50k", REQUIRED_SPLIT_FILES["dev_50k"], 200, 0.46, "stratified"),
        ("quantum_5k", REQUIRED_SPLIT_FILES["quantum_5k"], 200, 0.50, "balanced_50_50"),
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
                base = np.exp(rng.normal(loc=0.0, scale=0.6, size=n_rows))
            # Mild nonlinear class shift for realistic non-trivial ROC-AUC
            shift = (0.55 if f_idx in (0, 3, 6) else 0.15) * y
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

    manifest = {
        "seed": seed,
        "dry_run": True,
        "datasets": manifest_entries,
    }
    (root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def _assert_no_absolute_paths(text: str, *, context: str) -> None:
    forbidden = [
        r"/home/",
        r"/Users/",
        r"/tmp/",
        r"/var/",
        r"[A-Za-z]:\\",
    ]
    for pattern in forbidden:
        assert not re.search(pattern, text), f"Found forbidden absolute path pattern {pattern!r} in {context}"


# ---------------------------------------------------------------------------
# 1. Exact Equivalence Tests (Statevector, FQK vs Qiskit-ML, PQK vs squlearn)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ansatz_name", ANSATZ_FAMILIES)
@pytest.mark.parametrize("reps", [1, 2])
def test_vectorized_statevector_matches_qiskit_statevector(ansatz_name: str, reps: int):
    rng = np.random.default_rng(7 + reps)
    X = rng.uniform(0.0, 2.0 * math.pi, size=(5, 8))
    circuit = build_feature_map_circuit(ansatz_name, reps=reps, num_qubits=8)
    engine = VectorizedStatevectorEngine(circuit, batch_size=2)

    psi_vec = engine.simulate_statevectors(X)
    assert psi_vec.shape == (5, 256)

    params = list(circuit.parameters)
    ordered_params = sorted(params, key=lambda p: int(p.name.split("[")[1].rstrip("]")))
    psi_ref = np.array(
        [
            Statevector(
                circuit.assign_parameters({ordered_params[k]: float(row[k]) for k in range(8)})
            ).data
            for row in X
        ],
        dtype=np.complex128,
    )
    np.testing.assert_allclose(psi_vec, psi_ref, atol=1e-10, rtol=0.0)


@pytest.mark.parametrize("ansatz_name", ["z_feature_map", "zz_linear", "pauli_zy_zz_linear", "efficient_su2_linear"])
def test_fqk_matches_qiskit_machine_learning_fidelity_kernel(ansatz_name: str):
    rng = np.random.default_rng(19)
    X_a = rng.uniform(0.0, math.pi, size=(4, 8))
    X_b = rng.uniform(0.0, math.pi, size=(3, 8))

    circuit = build_feature_map_circuit(ansatz_name, reps=1, num_qubits=8)
    engine = VectorizedStatevectorEngine(circuit, batch_size=2)
    psi_a = engine.simulate_statevectors(X_a)
    psi_b = engine.simulate_statevectors(X_b)

    K_ours_sym = compute_fqk_kernel(psi_a, psi_a)
    K_ours_rect = compute_fqk_kernel(psi_a, psi_b)

    qml_kernel = FidelityQuantumKernel(feature_map=circuit)
    K_ref_sym = qml_kernel.evaluate(X_a)
    K_ref_rect = qml_kernel.evaluate(X_a, X_b)

    np.testing.assert_allclose(K_ours_sym, K_ref_sym, atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(K_ours_rect, K_ref_rect, atol=1e-9, rtol=0.0)


@pytest.mark.parametrize("ansatz_name", ["z_feature_map", "zz_linear", "two_local_ryrz_cx"])
def test_pqk_matches_squlearn_projected_quantum_kernel(ansatz_name: str):
    rng = np.random.default_rng(31)
    X = rng.uniform(0.0, math.pi, size=(4, 8))
    gamma = 0.25

    circuit = build_feature_map_circuit(ansatz_name, reps=1, num_qubits=8)
    engine = VectorizedStatevectorEngine(circuit, batch_size=2)
    psi = engine.simulate_statevectors(X)
    R = engine.statevectors_to_1rdm_pauli(psi)
    assert R.shape == (4, 24)
    K_ours = compute_pqk_kernel(R, R, gamma=gamma)

    enc = QiskitEncodingCircuit(circuit, mode="features")
    sq_pqk = ProjectedQuantumKernel(
        encoding_circuit=enc,
        executor=Executor(),
        outer_kernel="Gaussian",
        gamma=gamma,
    )
    K_ref = sq_pqk.evaluate(X)

    np.testing.assert_allclose(K_ours, K_ref, atol=1e-9, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. Zero Data Leakage Scaler Tests
# ---------------------------------------------------------------------------


def test_angular_scalers_zero_data_leakage_and_bounds():
    rng = np.random.default_rng(42)
    X_train = rng.normal(loc=0.0, scale=1.0, size=(200, 8))
    X_test_normal = rng.normal(loc=0.0, scale=1.0, size=(20, 8))
    X_test_extreme = X_test_normal.copy()
    X_test_extreme[0] = 1e6
    X_test_extreme[1] = -1e6

    for scaler, upper in (
        (PercentileClipMinMaxScaler(1.0, 99.0, (0.0, math.pi)), math.pi),
        (PercentileClipMinMaxScaler(1.0, 99.0, (0.0, 2.0 * math.pi)), 2.0 * math.pi),
        (QuantileUniformAngularScaler(upper=math.pi, random_state=42), math.pi),
        (QuantileUniformAngularScaler(upper=2.0 * math.pi, random_state=42), 2.0 * math.pi),
    ):
        scaler.fit(X_train)
        out_normal = scaler.transform(X_test_normal)
        out_extreme = scaler.transform(X_test_extreme)

        assert np.all(np.isfinite(out_extreme))
        assert float(np.min(out_extreme)) >= -1e-12
        assert float(np.max(out_extreme)) <= upper + 1e-12
        # Unchanged test rows must produce bit-identical outputs even when extreme outliers exist in batch
        np.testing.assert_allclose(out_normal[2:], out_extreme[2:], atol=1e-14, rtol=0.0)


# ---------------------------------------------------------------------------
# 3. SHA-256 Integrity & W&B Fallback Tests
# ---------------------------------------------------------------------------


def test_dataset_sha256_verification_passes_and_fails_fast(tmp_path: Path):
    ds_dir = _create_synthetic_susy_dataset_dir(tmp_path / "datasets")
    bundle = resolve_and_verify_datasets(dataset_dir=ds_dir)
    assert bundle["source_mode"] == "local"
    assert bundle["all_checksums_verified"] is True
    assert set(bundle["splits"].keys()) == set(REQUIRED_SPLIT_FILES.keys())
    for X, y in bundle["splits"].values():
        assert X.shape[1] == 8
        assert len(X) == len(y)

    # Corrupt one CSV split and verify fail-fast ValueError
    corrupted = ds_dir / REQUIRED_SPLIT_FILES["quantum_5k"]
    corrupted.write_text(corrupted.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        resolve_and_verify_datasets(dataset_dir=ds_dir)


def test_dataset_wandb_fallback_download_mock(tmp_path: Path):
    source_ds = _create_synthetic_susy_dataset_dir(tmp_path / "remote_artifact_payload")
    missing_local = tmp_path / "nonexistent_local_dir"
    fallback_cache = tmp_path / "downloaded_cache"
    requested_refs: list[str] = []

    class _FakeArtifact:
        def download(self, root: str) -> str:
            target = Path(root) / "datasets"
            target.mkdir(parents=True, exist_ok=True)
            for item in source_ds.iterdir():
                if item.is_file():
                    (target / item.name).write_bytes(item.read_bytes())
            return str(Path(root))

    class _FakeApi:
        def artifact(self, ref: str):
            requested_refs.append(ref)
            return _FakeArtifact()

    bundle = resolve_and_verify_datasets(
        dataset_dir=missing_local,
        fallback_cache_dir=fallback_cache,
        api_factory=_FakeApi,
    )
    assert bundle["source_mode"] == "wandb_fallback"
    assert bundle["all_checksums_verified"] is True
    assert len(requested_refs) == 1
    assert "susy-benchmark-datasets:latest" in requested_refs[0]


# ---------------------------------------------------------------------------
# 4. Safe Parallelism Unit Tests
# ---------------------------------------------------------------------------


def test_resolve_safe_n_jobs_tiers_and_clamping(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("N_JOBS", raising=False)
    monkeypatch.delenv("GA_QSVM_MAX_WORKERS", raising=False)

    hw128 = resolve_safe_n_jobs("auto", cpu_count=128)
    assert hw128["reserved_cores"] == 8
    assert hw128["n_jobs_effective"] == 64
    assert hw128["blas_threads_capped_to_1"] is True

    hw64 = resolve_safe_n_jobs("auto", cpu_count=64)
    assert hw64["reserved_cores"] == 8
    assert hw64["n_jobs_effective"] == 32

    hw32 = resolve_safe_n_jobs("auto", cpu_count=32)
    assert hw32["reserved_cores"] == 4
    assert hw32["n_jobs_effective"] == 28

    hw12 = resolve_safe_n_jobs("auto", cpu_count=12)
    assert hw12["reserved_cores"] == 2
    assert hw12["n_jobs_effective"] == 10

    hw4 = resolve_safe_n_jobs("auto", cpu_count=4)
    assert hw4["reserved_cores"] == 1
    assert hw4["n_jobs_effective"] == 3

    # Clamping when user requests more than safe max
    hw_clamped = resolve_safe_n_jobs(99, cpu_count=8)
    assert hw_clamped["reserved_cores"] == 2
    assert hw_clamped["n_jobs_effective"] == 6

    # Single worker does not require BLAS cap
    hw1 = resolve_safe_n_jobs(1, cpu_count=8)
    assert hw1["n_jobs_effective"] == 1
    assert hw1["blas_threads_capped_to_1"] is False

    # Environment variable fallback
    monkeypatch.setenv("N_JOBS", "2")
    hw_env = resolve_safe_n_jobs(None, cpu_count=8)
    assert hw_env["request_source"] == "env:N_JOBS"
    assert hw_env["n_jobs_effective"] == 2


# ---------------------------------------------------------------------------
# 5. End-to-End Dry-Run Smoke Test + Mock W&B + Zero Absolute Paths Check
# ---------------------------------------------------------------------------


def test_end_to_end_dry_run_outputs_and_zero_absolute_paths(tmp_path: Path):
    ds_dir = _create_synthetic_susy_dataset_dir(tmp_path / "susy_datasets")
    out_dir = tmp_path / "exp03_dry_run"

    logged_runs: list[dict] = []
    logged_artifacts: list[dict] = []

    class _FakeArtifact:
        def __init__(self, name: str, type: str, metadata: dict | None = None):
            self.name = name
            self.type = type
            self.metadata = metadata or {}
            self.entries: list[str] = []

        def add_dir(self, local_path: str, name: str | None = None):
            self.entries.append(f"dir:{name or local_path}")

        def add_file(self, local_path: str, name: str | None = None):
            self.entries.append(f"file:{name or local_path}")

    class _FakeRun:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def log_artifact(self, art):
            logged_artifacts.append({"name": art.name, "type": art.type, "entries": art.entries})

    class _FakeWandb:
        Artifact = _FakeArtifact

        @staticmethod
        def Table(columns, data):
            return {"columns": columns, "n_rows": len(data)}

        @staticmethod
        def Image(path):
            return {"image": path}

        @staticmethod
        def init(**kwargs):
            logged_runs.append(kwargs)
            return _FakeRun(**kwargs)

        @staticmethod
        def log(payload):
            pass

        @staticmethod
        def finish():
            pass

    result = run_standard_qsvm_experiment(
        dataset_dir=ds_dir,
        output_dir=out_dir,
        n_jobs=1,
        dry_run=True,
        enable_wandb=True,
        wandb_module=_FakeWandb,
    )

    summary = result["summary"]
    assert summary["experiment"] == "exp03-standard-qsvm"
    assert summary["dry_run"] is True
    assert summary["dataset_integrity"]["all_checksums_verified"] is True
    assert summary["dataset_integrity"]["n_qubits"] == 8

    # Verify all 5 W&B runs (4 subgroups + 1 summary run) and artifact upload
    job_types = [r["job_type"] for r in logged_runs]
    assert job_types == [
        "angular-encoding-ablation",
        "ansatz-benchmark",
        "kernel-geometry-diagnostics",
        "quantum-learning-curve",
        "experiment-summary",
    ]
    assert len(logged_artifacts) == 1
    assert logged_artifacts[0]["name"] == "exp03-qsvm-results"
    assert logged_artifacts[0]["type"] == "experiment-results"

    # Verify all 5 tables (CSV + LaTeX) + per-seed CSVs
    expected_tables = [
        "table_01_angular_encoding_ablation.csv",
        "table_01_angular_encoding_ablation.tex",
        "table_02_ansatz_benchmark_summary.csv",
        "table_02_ansatz_benchmark_summary.tex",
        "table_02_ansatz_benchmark_per_seed.csv",
        "table_03_kernel_geometry_diagnostics.csv",
        "table_03_kernel_geometry_diagnostics.tex",
        "table_04_learning_curve_summary.csv",
        "table_04_learning_curve_summary.tex",
        "table_04_learning_curve_per_seed.csv",
        "table_05_statistical_tests_and_balance.csv",
        "table_05_statistical_tests_and_balance.tex",
    ]
    for fname in expected_tables:
        fpath = out_dir / "tables" / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing table: {fname}"
        _assert_no_absolute_paths(fpath.read_text(encoding="utf-8"), context=fname)

    # Verify all 5 figures (PDF + PNG)
    for stem in (
        "fig01_angular_encoding_ablation",
        "fig02_ansatz_benchmark_fqk_vs_pqk",
        "fig03_kernel_concentration_diagnostics",
        "fig04_performance_vs_circuit_complexity",
        "fig05_quantum_learning_curves",
    ):
        for ext in ("pdf", "png"):
            fpath = out_dir / "figures" / f"{stem}.{ext}"
            assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing figure: {stem}.{ext}"

    # Verify representative Gram matrices (.npz)
    gram_files = list((out_dir / "gram_matrices").glob("gram_*.npz"))
    assert len(gram_files) == 10

    # Verify exp03_summary.json exists, parses, and has ZERO absolute paths
    summary_path = out_dir / "exp03_summary.json"
    assert summary_path.is_file()
    raw_json = summary_path.read_text(encoding="utf-8")
    _assert_no_absolute_paths(raw_json, context="exp03_summary.json")
    parsed = json.loads(raw_json)
    for key in (
        "hardware",
        "dataset_integrity",
        "winning_angular_encoder",
        "top_models",
        "kernel_concentration_highlights",
        "statistical_tests",
        "single_worker_reference_timings",
        "artifacts",
    ):
        assert key in parsed


# ---------------------------------------------------------------------------
# 6. CLI & Bash Script Checks
# ---------------------------------------------------------------------------


def test_cli_parser_and_main_dispatch(monkeypatch: pytest.MonkeyPatch):
    parser = standard_qsvm_cli.build_parser()
    args = parser.parse_args(
        ["--dry-run", "--n-jobs", "2", "--no-wandb", "--output-dir", "results/custom_exp03"]
    )
    assert args.dry_run is True
    assert args.n_jobs == "2"
    assert args.no_wandb is True
    assert args.output_dir == "results/custom_exp03"

    captured: list[dict] = []

    def _fake_runner(**kwargs):
        captured.append(kwargs)
        return {
            "output_dir": kwargs["output_dir"],
            "summary": {
                "elapsed_total_s": 1.23,
                "winning_angular_encoder": "quantile_uniform_0_pi",
                "top_models": {
                    "best_fqk": {"ansatz": "z_feature_map", "reps": 1, "roc_auc_mean": 0.72},
                    "best_pqk": {"ansatz": "zz_linear", "reps": 1, "roc_auc_mean": 0.78},
                    "classical_rbf": {"roc_auc_mean": 0.81},
                },
            },
        }

    monkeypatch.setattr(standard_qsvm_cli, "run_standard_qsvm_experiment", _fake_runner)
    exit_code = standard_qsvm_cli.main(["--dry-run", "--n-jobs", "2", "--no-wandb"])
    assert exit_code == 0
    assert len(captured) == 1
    assert captured[0]["dry_run"] is True
    assert captured[0]["n_jobs"] == "2"
    assert captured[0]["enable_wandb"] is False
    assert captured[0]["output_dir"] == "results/exp03_standard_qsvm_dry_run"


def test_bash_runner_is_executable_and_portable():
    script_path = Path("scripts/exp03_standard_qsvm.sh")
    assert script_path.is_file()
    assert os.access(script_path, os.X_OK), "scripts/exp03_standard_qsvm.sh must be executable"
    content = script_path.read_text(encoding="utf-8")
    _assert_no_absolute_paths(content, context="scripts/exp03_standard_qsvm.sh")
    assert "DRY_RUN" in content
    assert "N_JOBS" in content
    assert "WANDB_MODE" in content
