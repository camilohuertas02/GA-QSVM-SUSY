from __future__ import annotations

import json
import math
import os
import stat
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from ga_qsvm.cli import classical_svm as classical_svm_cli
from ga_qsvm.datasets.susy import (
    SUSY_ALL_FEATURES,
    SUSY_COLUMNS,
    SUSY_LOW_LEVEL_FEATURES,
    SUSY_TARGET_COLUMN,
    compute_file_sha256,
)
from ga_qsvm.experiments.classical_svm import (
    MANIFEST_FILENAME,
    MAX_ITER_SAFEGUARD_FINAL,
    MAX_ITER_SAFEGUARD_GRID,
    REQUIRED_DATASET_FILES,
    PercentileClipMinMaxScaler,
    build_kernel_grids,
    configure_blas_threads,
    exact_mcnemar_test,
    resolve_and_load_datasets,
    resolve_cache_size_mb,
    resolve_safe_n_jobs,
    run_classical_svm_benchmark,
    verify_dataset_manifest,
)


def _make_synthetic_susy_df(n_rows: int, *, seed: int, balanced: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    if balanced:
        n_sig = n_rows // 2
        n_bg = n_rows - n_sig
    else:
        n_sig = int(round(n_rows * 0.46))
        n_bg = n_rows - n_sig
    y = np.concatenate([np.zeros(n_bg, dtype=np.int8), np.ones(n_sig, dtype=np.int8)])
    rng.shuffle(y)

    data: dict[str, np.ndarray] = {SUSY_TARGET_COLUMN: y}
    for feat in SUSY_ALL_FEATURES:
        base = rng.normal(loc=0.0, scale=1.0, size=n_rows)
        if "pT" in feat or feat == "missing_energy_magnitude":
            base = np.exp(rng.normal(loc=0.0, scale=0.5, size=n_rows))
        shift = (0.45 if feat in SUSY_LOW_LEVEL_FEATURES else 0.85) * y
        data[feat] = base + shift

    return pd.DataFrame(data, columns=list(SUSY_COLUMNS))


def _create_synthetic_dataset_dir(dataset_dir: Path, *, seed: int = 42) -> dict[str, str]:
    dataset_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("holdout_10k", "susy_test_holdout_10k_stratified.csv", 120, False, seed + 1),
        ("dev_50k", "susy_dev_50k_stratified.csv", 260, False, seed + 2),
        ("quantum_5k", "susy_quantum_pool_5k_balanced.csv", 180, True, seed + 3),
        ("quantum_2k", "susy_quantum_pool_2k_balanced.csv", 100, True, seed + 4),
    ]
    manifest_entries = []
    hashes: dict[str, str] = {}
    for ds_id, filename, n_rows, balanced, s in specs:
        df = _make_synthetic_susy_df(n_rows, seed=s, balanced=balanced)
        csv_path = dataset_dir / filename
        df.to_csv(csv_path, index=False)
        sha = compute_file_sha256(csv_path)
        hashes[filename] = sha
        manifest_entries.append(
            {
                "id": ds_id,
                "filename": filename,
                "relative_path": f"datasets/{filename}",
                "num_rows": n_rows,
                "signal_count": int((df[SUSY_TARGET_COLUMN] == 1).sum()),
                "background_count": int((df[SUSY_TARGET_COLUMN] == 0).sum()),
                "signal_ratio": float((df[SUSY_TARGET_COLUMN] == 1).mean()),
                "balance_type": "balanced_50_50" if balanced else "stratified",
                "sha256": sha,
            }
        )

    manifest = {
        "seed": seed,
        "dry_run": True,
        "disjoint_holdout_verified": True,
        "datasets": manifest_entries,
    }
    (dataset_dir / MANIFEST_FILENAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return hashes


def _assert_no_absolute_paths_in_obj(obj, *, path_prefix: str = "$") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_absolute_paths_in_obj(v, path_prefix=f"{path_prefix}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_absolute_paths_in_obj(item, path_prefix=f"{path_prefix}[{idx}]")
    elif isinstance(obj, str):
        assert not obj.startswith("/"), f"Absolute path found at {path_prefix}: {obj!r}"
        assert "/home/" not in obj, f"Machine-specific /home/ path found at {path_prefix}: {obj!r}"
        assert "/Users/" not in obj, f"Machine-specific /Users/ path found at {path_prefix}: {obj!r}"
        assert "C:\\" not in obj, f"Windows absolute path found at {path_prefix}: {obj!r}"


# ---------------------------------------------------------------------------
# 1. Zero leakage in PercentileClipMinMaxScaler
# ---------------------------------------------------------------------------


def test_percentile_clip_minmax_scaler_zero_leakage():
    rng = np.random.default_rng(123)
    X_train = rng.normal(loc=5.0, scale=1.5, size=(500, 4))
    X_test_extreme = np.array(
        [
            [-1e6, 1e6, 5.0, -500.0],
            [1e6, -1e6, 5.0, 500.0],
            [5.0, 5.0, 5.0, 5.0],
        ]
    )

    scaler = PercentileClipMinMaxScaler(low_percentile=1.0, high_percentile=99.0, feature_range=(0.0, 2.0 * math.pi))
    X_tr_scaled = scaler.fit_transform(X_train)

    expected_lo = np.percentile(X_train, 1.0, axis=0)
    expected_hi = np.percentile(X_train, 99.0, axis=0)
    np.testing.assert_allclose(scaler.lower_bounds_, expected_lo)
    np.testing.assert_allclose(scaler.upper_bounds_, expected_hi)

    # Transform test set with huge outliers: fitted bounds MUST NOT change and outputs stay in [0, 2pi]
    X_te_scaled = scaler.transform(X_test_extreme)
    np.testing.assert_allclose(scaler.lower_bounds_, expected_lo)
    np.testing.assert_allclose(scaler.upper_bounds_, expected_hi)

    assert np.min(X_tr_scaled) >= 0.0 and np.max(X_tr_scaled) <= 2.0 * math.pi
    assert np.min(X_te_scaled) >= 0.0 and np.max(X_te_scaled) <= 2.0 * math.pi
    assert math.isclose(X_te_scaled[0, 0], 0.0, abs_tol=1e-12)
    assert math.isclose(X_te_scaled[0, 1], 2.0 * math.pi, abs_tol=1e-12)

    # Verify scikit-learn clone compatibility
    cloned = clone(scaler)
    assert cloned.low_percentile == 1.0
    assert cloned.high_percentile == 99.0
    assert cloned.feature_range == (0.0, 2.0 * math.pi)


# ---------------------------------------------------------------------------
# 2. SHA-256 verification (success + failure on corrupted file) & W&B fallback
# ---------------------------------------------------------------------------


def test_sha256_manifest_verification_success_and_corruption(tmp_path):
    ds_dir = tmp_path / "datasets"
    hashes = _create_synthetic_dataset_dir(ds_dir)

    verified = verify_dataset_manifest(ds_dir)
    assert set(verified["verified_files"].keys()) == set(REQUIRED_DATASET_FILES)
    for fname, sha in hashes.items():
        assert verified["verified_files"][fname]["sha256"] == sha

    # Corrupt one CSV file and verify immediate failure
    corrupted = ds_dir / "susy_dev_50k_stratified.csv"
    corrupted.write_text(corrupted.read_text(encoding="utf-8") + "\n0,0,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        verify_dataset_manifest(ds_dir)


def test_dataset_wandb_artifact_fallback_download(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    source_dir = tmp_path / "artifact_src"
    _create_synthetic_dataset_dir(source_dir)
    target_dir = tmp_path / "missing_local_datasets"

    requested_refs: list[str] = []

    class FakeArtifact:
        def download(self, root: str) -> str:
            dst = Path(root) / "datasets"
            dst.mkdir(parents=True, exist_ok=True)
            for item in source_dir.iterdir():
                (dst / item.name).write_bytes(item.read_bytes())
            return str(root)

    class FakeApi:
        def artifact(self, ref: str):
            requested_refs.append(ref)
            return FakeArtifact()

    class FakeWandb:
        Api = FakeApi

    bundle = resolve_and_load_datasets(
        target_dir,
        wandb_entity="isabeln-universidaddistrital",
        wandb_project="GA-QSVM-SUSY",
        wandb_module=FakeWandb,
    )
    assert requested_refs == ["isabeln-universidaddistrital/GA-QSVM-SUSY/susy-benchmark-datasets:latest"]
    assert set(bundle["frames"].keys()) == {"holdout_10k", "dev_50k", "quantum_5k", "quantum_2k"}


# ---------------------------------------------------------------------------
# 3. Safe parallelism (resolve_safe_n_jobs), BLAS guards & dynamic cache_size_mb
# ---------------------------------------------------------------------------


def test_resolve_safe_n_jobs_modes_and_caps(capsys):
    # Auto mode across small, medium, large servers
    assert resolve_safe_n_jobs("auto", cpu_count=1) == 1
    assert resolve_safe_n_jobs("auto", cpu_count=4) == 3
    assert resolve_safe_n_jobs("auto", cpu_count=8) == 6
    assert resolve_safe_n_jobs("auto", cpu_count=16) == 12
    assert resolve_safe_n_jobs("auto", cpu_count=32) == 16
    assert resolve_safe_n_jobs("auto", cpu_count=64) == 32
    assert resolve_safe_n_jobs("auto", cpu_count=128) == 64

    # Explicit valid requests below max_safe
    assert resolve_safe_n_jobs(2, cpu_count=8) == 2
    assert resolve_safe_n_jobs(48, cpu_count=64) == 48

    # Over-request must be capped with a clear warning showing CPUs detectados | Solicitados | Efectivos
    with pytest.warns(UserWarning, match="CPUs detectados: 64"):
        eff = resolve_safe_n_jobs(64, cpu_count=64)
    assert eff == 56
    stderr = capsys.readouterr().err
    assert "CPUs detectados: 64" in stderr
    assert "Solicitados: 64" in stderr
    assert "Efectivos: 56" in stderr

    with pytest.warns(UserWarning, match="CPUs detectados: 16"):
        assert resolve_safe_n_jobs(16, cpu_count=16) == 12

    with pytest.raises(ValueError):
        resolve_safe_n_jobs(0, cpu_count=8)


def test_dynamic_cache_size_mb_and_blas_threads(monkeypatch):
    # 0.35 * 16384 / 4 = 1433
    assert resolve_cache_size_mb("auto", n_jobs_effective=4, total_ram_mb=16384.0) == 1433
    # Upper clamp at 1500 MB
    assert resolve_cache_size_mb("auto", n_jobs_effective=2, total_ram_mb=65536.0) == 1500
    # Lower clamp at 200 MB
    assert resolve_cache_size_mb("auto", n_jobs_effective=32, total_ram_mb=4096.0) == 200
    # Explicit override
    assert resolve_cache_size_mb(512, n_jobs_effective=4, total_ram_mb=16384.0) == 512

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        monkeypatch.delenv(var, raising=False)
    configure_blas_threads(4)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        assert os.environ[var] == "1"


def test_exact_mcnemar_test_known_case():
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 0])
    pred_a = np.array([1, 0, 0, 0, 0, 1, 1, 1, 0, 1])  # 2 correct
    pred_b = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 0])  # 10 correct
    res = exact_mcnemar_test(y_true, pred_a, pred_b)
    assert res["n10_a_only"] == 0
    assert res["n01_b_only"] == 8
    assert math.isclose(res["p_value_exact"], 2.0 * (0.5**8), rel_tol=1e-9)
    assert res["significant_0_05"] is True


def test_poly_grid_and_max_iter_safeguard_constants():
    assert MAX_ITER_SAFEGUARD_GRID == 150_000
    assert MAX_ITER_SAFEGUARD_FINAL == 500_000

    full_grids = build_kernel_grids(dry_run=False)
    poly_full = full_grids["poly"]
    c_vals = {cfg["C"] for cfg in poly_full}
    deg_vals = {cfg["degree"] for cfg in poly_full}
    coef0_vals = {cfg["coef0"] for cfg in poly_full}
    gamma_vals = {cfg["gamma"] for cfg in poly_full}

    assert c_vals == {0.001, 0.01, 0.1, 1.0, 10.0}
    assert deg_vals == {2, 3, 4}
    assert coef0_vals == {0.0, 1.0}
    assert gamma_vals == {"scale", 0.01, 0.1}
    assert len(poly_full) == 90

    dry_grids = build_kernel_grids(dry_run=True)
    dry_c_vals = {cfg["C"] for cfg in dry_grids["poly"]}
    assert 0.001 in dry_c_vals
    assert 0.01 in dry_c_vals


# ---------------------------------------------------------------------------
# 4 & 5. End-to-end --dry-run smoke test + portability + W&B taxonomy verification
# ---------------------------------------------------------------------------


def test_exp02_dry_run_end_to_end_outputs_portability_and_wandb(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    ds_dir = tmp_path / "datasets"
    out_dir = tmp_path / "exp02_out"
    _create_synthetic_dataset_dir(ds_dir, seed=42)

    init_calls: list[dict] = []
    log_calls: list[dict] = []
    finish_calls: list[bool] = []
    logged_artifacts: list = []

    class FakeTable:
        def __init__(self, *, columns, data):
            self.columns = columns
            self.data = data

    class FakeImage:
        def __init__(self, path):
            self.path = path

    class FakeArtifact:
        def __init__(self, *, name, type, metadata=None):
            self.name = name
            self.type = type
            self.metadata = metadata or {}
            self.dirs = []
            self.files = []

        def add_dir(self, local_path, name=None):
            self.dirs.append((Path(local_path), name))

        def add_file(self, local_path, name=None):
            self.files.append((Path(local_path), name))

    class FakeRun:
        def log_artifact(self, artifact):
            logged_artifacts.append(artifact)

    class FakeWandb:
        Table = FakeTable
        Image = FakeImage
        Artifact = FakeArtifact

        @staticmethod
        def init(**kwargs):
            init_calls.append(kwargs)
            return FakeRun()

        @staticmethod
        def log(payload):
            log_calls.append(payload)

        @staticmethod
        def finish():
            finish_calls.append(True)

    result = run_classical_svm_benchmark(
        dataset_dir=ds_dir,
        output_dir=out_dir,
        seed=42,
        n_jobs=2,
        cache_size_mb="auto",
        dry_run=True,
        enable_wandb=True,
        wandb_entity="isabeln-universidaddistrital",
        wandb_project="GA-QSVM-SUSY",
        wandb_group="exp02-classical-svm",
        wandb_module=FakeWandb,
    )

    # Verify all 5 required tables (CSV + LaTeX booktabs) + auxiliary CSVs
    expected_tables = [
        "table_01_scaler_ablation",
        "table_02_kernel_grid_summary",
        "table_03_feature_set_comparison",
        "table_04_mcnemar_tests",
        "table_05_learning_curve",
    ]
    for stem in expected_tables:
        csv_path = out_dir / "tables" / f"{stem}.csv"
        tex_path = out_dir / "tables" / f"{stem}.tex"
        assert csv_path.is_file() and csv_path.stat().st_size > 0
        assert tex_path.is_file()
        tex_text = tex_path.read_text(encoding="utf-8")
        assert r"\toprule" in tex_text
        assert r"\midrule" in tex_text
        assert r"\bottomrule" in tex_text

    assert (out_dir / "tables" / "rbf_grid_coarse.csv").is_file()
    assert (out_dir / "tables" / "rbf_grid_refined.csv").is_file()
    assert (out_dir / "tables" / "rbf_grid_all18_coarse.csv").is_file()
    assert (out_dir / "tables" / "rbf_grid_all18_refined.csv").is_file()
    assert (out_dir / "tables" / "learning_curve_per_seed.csv").is_file()

    # Check table contents
    t1 = pd.read_csv(out_dir / "tables" / "table_01_scaler_ablation.csv")
    assert len(t1) == 6
    t3 = pd.read_csv(out_dir / "tables" / "table_03_feature_set_comparison.csv")
    assert len(t3) == 8
    assert t3["brier_score"].notna().all()
    assert t3["roc_auc_ci_low"].notna().all()
    t4 = pd.read_csv(out_dir / "tables" / "table_04_mcnemar_tests.csv")
    assert len(t4) == 10
    t5 = pd.read_csv(out_dir / "tables" / "table_05_learning_curve.csv")

    # Verify all 5 figures exist in both PDF and PNG
    expected_figures = [
        "fig01_scaler_ablation",
        "fig02_rbf_heatmap",
        "fig03_roc_pr_kernels",
        "fig04_learning_curves",
        "fig05_best_rbf_diagnostics",
    ]
    for stem in expected_figures:
        pdf_path = out_dir / "figures" / f"{stem}.pdf"
        png_path = out_dir / "figures" / f"{stem}.png"
        assert pdf_path.is_file() and pdf_path.stat().st_size > 0
        assert png_path.is_file() and png_path.stat().st_size > 0

    # Verify exp02_summary.json and STRICT absence of absolute paths
    summary_path = out_dir / "exp02_summary.json"
    assert summary_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["experiment"] == "exp02-classical-svm"
    for hw_key in ("cpu_count", "n_jobs_requested", "n_jobs_effective", "ram_gb", "cache_size_mb"):
        assert hw_key in summary["hardware"]

    # Fix 1: Verify dedicated 18D (C, gamma) RBF tuning and registered relative CSV paths
    assert summary["paths"]["tables"]["rbf_grid_all18_coarse"]["csv"] == "tables/rbf_grid_all18_coarse.csv"
    assert summary["paths"]["tables"]["rbf_grid_all18_refined"]["csv"] == "tables/rbf_grid_all18_refined.csv"
    sg3_summary = summary["subgroup3_feature_comparison"]
    assert "rbf_all_18_tuning" in sg3_summary
    tuning_18d = sg3_summary["rbf_all_18_tuning"]
    for key in ("best_params", "best_roc_auc", "coarse_center", "optimum_is_interior", "max_iter_hits"):
        assert key in tuning_18d
    assert np.isclose(
        sg3_summary["rbf_50k_scale_check"]["all_18"]["c_star_from_10k"],
        tuning_18d["best_params"]["C"],
        atol=1e-12,
    )
    assert sg3_summary["effective_params_50k"]["all_18__rbf"]["gamma"] == tuning_18d["best_params"]["gamma"]

    # Fix 2: Verify split max_iter protocol constants in exp02_summary.json
    protocol = summary["protocol"]
    assert "max_iter_safeguard_grid" in protocol
    assert "max_iter_safeguard_final" in protocol
    assert 0 < protocol["max_iter_safeguard_grid"] < protocol["max_iter_safeguard_final"]

    # Fix 3: Verify exact numerical parity between table_03 (low_level_8) and table_05 (stratified, full dev)
    full_dev_n = int(protocol["dev_rows_used"])
    assert summary["subgroup4_learning_curve"]["params_used"]["rbf"] == sg3_summary["effective_params_50k"]["low_level_8__rbf"]
    assert summary["subgroup4_learning_curve"]["params_used"]["linear"] == sg3_summary["effective_params_50k"]["low_level_8__linear"]
    for kernel in ("rbf", "linear"):
        row_t3 = t3[(t3["feature_set"] == "low_level_8") & (t3["kernel"] == kernel)].iloc[0]
        row_t5 = t5[
            (t5["kernel"] == kernel)
            & (t5["pool"] == "stratified")
            & (t5["n_train"] == full_dev_n)
        ].iloc[0]
        assert np.isclose(row_t3["accuracy"], row_t5["accuracy_mean"], atol=1e-12)
        assert np.isclose(row_t3["roc_auc"], row_t5["roc_auc_mean"], atol=1e-12)
        assert np.isclose(row_t3["pr_auc"], row_t5["pr_auc_mean"], atol=1e-12)
        assert np.isclose(row_t3["n_support_vectors"], row_t5["n_support_vectors_mean"], atol=1e-12)
        assert np.isclose(row_t3["support_vector_ratio"], row_t5["support_vector_ratio_mean"], atol=1e-12)
        assert np.isclose(row_t3["fit_time_s"], row_t5["fit_time_s_mean"], atol=1e-12)
        assert np.isclose(row_t3["predict_time_s"], row_t5["predict_time_s_mean"], atol=1e-12)

    _assert_no_absolute_paths_in_obj(summary)

    # Also verify no absolute paths leaked into any generated table file (.csv or .tex)
    for table_file in (out_dir / "tables").iterdir():
        if table_file.suffix in {".csv", ".tex"}:
            text = table_file.read_text(encoding="utf-8")
            assert "/home/" not in text
            assert "/Users/" not in text
            assert "/tmp/" not in text

    # Verify W&B taxonomy (4 subgroup runs + 1 experiment-results artifact)
    assert len(init_calls) == 4
    assert [c["job_type"] for c in init_calls] == [
        "scaler-ablation",
        "kernel-grid-search",
        "feature-set-comparison",
        "learning-curve",
    ]
    for call in init_calls:
        assert call["entity"] == "isabeln-universidaddistrital"
        assert call["project"] == "GA-QSVM-SUSY"
        assert call["group"] == "exp02-classical-svm"
        assert call["name"].startswith(f"exp02__{call['job_type']}__")
        assert call["name"].endswith("__seed42")
        for hw_key in ("cpu_count", "n_jobs_requested", "n_jobs_effective", "ram_gb", "cache_size_mb"):
            assert hw_key in call["config"]

    assert len(log_calls) == 4
    assert len(finish_calls) == 4
    assert len(logged_artifacts) == 1
    assert logged_artifacts[0].name == "exp02-svm-results"
    assert logged_artifacts[0].type == "experiment-results"
    assert [name for _, name in logged_artifacts[0].dirs] == ["tables", "figures"]
    assert [name for _, name in logged_artifacts[0].files] == ["exp02_summary.json"]
    assert result["wandb"]["artifact_uploaded"] is True


# ---------------------------------------------------------------------------
# 6. CLI parser, env var fallback, and bash script verification
# ---------------------------------------------------------------------------


def test_classical_svm_cli_parser_and_dispatch(monkeypatch):
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    monkeypatch.delenv("WANDB_RUN_GROUP", raising=False)
    monkeypatch.delenv("N_JOBS", raising=False)
    monkeypatch.setenv("GA_QSVM_MAX_WORKERS", "4")

    parser = classical_svm_cli.build_parser()
    parsed = parser.parse_args(["--dry-run", "--no-wandb"])
    assert parsed.dataset_dir == "results/exp01_eda_susy/datasets"
    assert parsed.output_dir == "results/exp02_classical_svm"
    assert parsed.n_jobs == "4"
    assert parsed.cache_size_mb == "auto"
    assert parsed.wandb_entity == "isabeln-universidaddistrital"
    assert parsed.wandb_project == "GA-QSVM-SUSY"
    assert parsed.wandb_group == "exp02-classical-svm"

    calls: list[dict] = []

    def fake_run(**kwargs):
        calls.append(kwargs)
        return {
            "summary": {
                "hardware": {"cpu_count": 8, "n_jobs_effective": 4, "cache_size_mb": 512},
                "subgroup1_scaler_ablation": {"best_scaler": "standard"},
                "subgroup3_feature_comparison": {
                    "rbf_low_level_8": {"roc_auc": 0.85, "accuracy": 0.78, "brier_score": 0.15},
                    "rbf_all_18": {"roc_auc": 0.87, "accuracy": 0.80, "brier_score": 0.14},
                },
                "paths": {"output_dir": kwargs["output_dir"]},
            }
        }

    monkeypatch.setattr(classical_svm_cli, "run_classical_svm_benchmark", fake_run)
    rc = classical_svm_cli.main(["--dry-run", "--no-wandb", "--n-jobs", "2", "--seed", "7"])
    assert rc == 0
    assert calls[0]["n_jobs"] == "2"
    assert calls[0]["seed"] == 7
    assert calls[0]["dry_run"] is True
    assert calls[0]["enable_wandb"] is False


def test_exp02_bash_script_flags_and_portability():
    script_path = Path("scripts/exp02_classical_svm.sh")
    assert script_path.is_file()
    mode = script_path.stat().st_mode
    assert bool(mode & stat.S_IXUSR), "scripts/exp02_classical_svm.sh must be executable"

    text = script_path.read_text(encoding="utf-8")
    assert "uv run python -m ga_qsvm.cli.classical_svm" in text
    assert "results/exp01_eda_susy/datasets" in text
    assert "results/exp02_classical_svm" in text
    assert "DRY_RUN" in text
    assert "N_JOBS" in text
    assert "WANDB_MODE" in text
    assert "/home/" not in text
    assert "/Users/" not in text
