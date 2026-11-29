import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from ga_qsvm.cli import susy_eda as susy_eda_cli
from ga_qsvm.datasets.susy import (
    SUSY_ALL_FEATURES,
    SUSY_COLUMNS,
    SUSY_HIGH_LEVEL_FEATURES,
    SUSY_LOW_LEVEL_FEATURES,
    SUSY_TARGET_COLUMN,
    compute_file_sha256,
    iter_susy_chunks,
)
from ga_qsvm.experiments.susy_eda import run_susy_eda


def _write_synthetic_susy_gz(path: Path, *, n_rows: int = 400, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_sig = int(round(n_rows * 0.46))
    n_bg = n_rows - n_sig
    y = np.concatenate([np.zeros(n_bg, dtype=np.int8), np.ones(n_sig, dtype=np.int8)])
    rng.shuffle(y)

    # Create distinct rows with realistic heavy tails on pT/MET and class signal shift
    data = {SUSY_TARGET_COLUMN: y.astype(np.float64)}
    for idx, feature in enumerate(SUSY_ALL_FEATURES):
        base = rng.normal(loc=0.0, scale=1.0, size=n_rows)
        if "pT" in feature or "missing_energy_magnitude" == feature:
            base = np.exp(rng.normal(loc=0.0, scale=0.65, size=n_rows))
        shift = (0.35 if feature in SUSY_LOW_LEVEL_FEATURES else 0.75) * y
        # Add unique deterministic jitter per row so every row is uniquely identifiable for leakage checks
        unique_eps = (np.arange(n_rows, dtype=np.float64) + 1.0) * (1e-6 * (idx + 1))
        data[feature] = base + shift + unique_eps

    df = pd.DataFrame(data, columns=list(SUSY_COLUMNS))
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        df.to_csv(handle, header=False, index=False)
    return df


def test_susy_canonical_schema_and_chunked_streaming(tmp_path):
    assert len(SUSY_LOW_LEVEL_FEATURES) == 8
    assert len(SUSY_HIGH_LEVEL_FEATURES) == 10
    assert len(SUSY_ALL_FEATURES) == 18
    assert len(SUSY_COLUMNS) == 19
    assert SUSY_COLUMNS[0] == "signal"
    assert SUSY_LOW_LEVEL_FEATURES == (
        "lepton_1_pT",
        "lepton_1_eta",
        "lepton_1_phi",
        "lepton_2_pT",
        "lepton_2_eta",
        "lepton_2_phi",
        "missing_energy_magnitude",
        "missing_energy_phi",
    )
    assert SUSY_HIGH_LEVEL_FEATURES == (
        "MET_rel",
        "axial_MET",
        "M_R",
        "M_TR_2",
        "R",
        "MT2",
        "S_R",
        "M_Delta_R",
        "dPhi_r_b",
        "cos_theta_r1",
    )

    gz_path = tmp_path / "SUSY.csv.gz"
    _write_synthetic_susy_gz(gz_path, n_rows=250)

    chunks = list(iter_susy_chunks(gz_path, chunk_size=100))
    assert [len(chunk) for chunk in chunks] == [100, 100, 50]
    assert list(chunks[0].columns) == list(SUSY_COLUMNS)
    assert chunks[0][SUSY_TARGET_COLUMN].dtype == np.int8
    digest = compute_file_sha256(gz_path)
    assert len(digest) == 64


def test_susy_eda_end_to_end_outputs_disjoint_splits_and_exact_moments(tmp_path):
    gz_path = tmp_path / "SUSY.csv.gz"
    raw_df = _write_synthetic_susy_gz(gz_path, n_rows=360, seed=7)
    out_dir = tmp_path / "exp01_out"

    result = run_susy_eda(
        input_path=gz_path,
        output_dir=out_dir,
        seed=42,
        chunk_size=110,
        dry_run=True,
        enable_wandb=False,
    )

    # Verify all 5 tables in CSV and LaTeX booktabs
    expected_tables = [
        "table_01_population_stats",
        "table_02_univariate_discriminability",
        "table_03_separability_diagnostics",
        "table_04_scaling_diagnostics",
        "table_05_subsample_validation",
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

    # Verify correlation matrices and PCA variance CSVs
    for aux_csv in (
        "corr_pearson_low8.csv",
        "corr_spearman_low8.csv",
        "corr_abs_diff_signal_vs_bg_low8.csv",
        "pca_explained_variance_low8.csv",
    ):
        assert (out_dir / "tables" / aux_csv).is_file()

    # Verify exact streaming moments (mean, std, skew, excess kurtosis) against ground truth
    t1 = pd.read_csv(out_dir / "tables" / "table_01_population_stats.csv").set_index("feature")
    for feat in ("lepton_1_pT", "M_R"):
        vals = raw_df[feat].to_numpy(dtype=np.float64)
        assert np.isclose(t1.loc[feat, "mean"], np.mean(vals), rtol=1e-6, atol=1e-6)
        assert np.isclose(t1.loc[feat, "std"], np.std(vals, ddof=1), rtol=1e-6, atol=1e-6)
        assert np.isclose(t1.loc[feat, "skewness"], skew(vals, bias=True), rtol=1e-5, atol=1e-5)
        assert np.isclose(t1.loc[feat, "kurtosis"], kurtosis(vals, fisher=True, bias=True), rtol=1e-5, atol=1e-5)

    # Verify all 5 figures exist in PDF and PNG
    expected_figures = [
        "fig01_kinematic_distributions",
        "fig02_univariate_discriminability",
        "fig03_correlation_structure",
        "fig04_pca_and_manifold_separability",
        "fig05_scaling_angular_diagnostics",
    ]
    for stem in expected_figures:
        pdf_path = out_dir / "figures" / f"{stem}.pdf"
        png_path = out_dir / "figures" / f"{stem}.png"
        assert pdf_path.is_file() and pdf_path.stat().st_size > 0
        assert png_path.is_file() and png_path.stat().st_size > 0

    # Verify eda_summary.json and dataset_manifest.json with exact SHA-256 hashes
    summary_path = out_dir / "eda_summary.json"
    manifest_path = out_dir / "datasets" / "dataset_manifest.json"
    assert summary_path.is_file()
    assert manifest_path.is_file()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert summary["population"]["total_rows"] == 360
    assert manifest["disjoint_holdout_verified"] is True
    assert manifest["source_sha256"] == compute_file_sha256(gz_path)

    for entry in manifest["datasets"]:
        csv_file = out_dir / entry["relative_path"]
        assert csv_file.is_file()
        assert entry["sha256"] == compute_file_sha256(csv_file)

    # Verify strict zero data leakage between holdout and dev/quantum pools
    def _row_keys(csv_file: Path) -> set[tuple]:
        df = pd.read_csv(csv_file)
        return {tuple(np.round(row, 8)) for row in df.to_numpy(dtype=np.float64)}

    holdout_rows = _row_keys(out_dir / "datasets" / "susy_test_holdout_10k_stratified.csv")
    dev_rows = _row_keys(out_dir / "datasets" / "susy_dev_50k_stratified.csv")
    q5k_rows = _row_keys(out_dir / "datasets" / "susy_quantum_pool_5k_balanced.csv")
    q2k_rows = _row_keys(out_dir / "datasets" / "susy_quantum_pool_2k_balanced.csv")

    assert holdout_rows.isdisjoint(dev_rows)
    assert holdout_rows.isdisjoint(q5k_rows)
    assert holdout_rows.isdisjoint(q2k_rows)
    assert q2k_rows.issubset(q5k_rows)

    # Verify 50/50 class balance in quantum pools
    for q_file in ("susy_quantum_pool_5k_balanced.csv", "susy_quantum_pool_2k_balanced.csv"):
        q_df = pd.read_csv(out_dir / "datasets" / q_file)
        assert (q_df[SUSY_TARGET_COLUMN] == 0).sum() == (q_df[SUSY_TARGET_COLUMN] == 1).sum()

    assert result["summary"]["experiment"] == "exp01-eda-susy"


def test_susy_eda_logs_wandb_metrics_tables_images_and_two_artifacts(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    gz_path = tmp_path / "SUSY.csv.gz"
    _write_synthetic_susy_gz(gz_path, n_rows=240, seed=99)
    out_dir = tmp_path / "exp01_wandb"

    init_calls = []
    log_calls = []
    finish_calls = []
    logged_artifacts = []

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

    run_susy_eda(
        input_path=gz_path,
        output_dir=out_dir,
        seed=42,
        chunk_size=100,
        dry_run=True,
        enable_wandb=True,
        wandb_project="GA-QSVM-SUSY",
        wandb_group="exp01-eda-susy",
        wandb_job_type="dry-run-eda",
        wandb_entity="isabeln-universidaddistrital",
        wandb_module=FakeWandb,
    )

    assert len(init_calls) == 1
    assert init_calls[0]["project"] == "GA-QSVM-SUSY"
    assert init_calls[0]["entity"] == "isabeln-universidaddistrital"
    assert init_calls[0]["group"] == "exp01-eda-susy"
    assert "dry-run" in init_calls[0]["tags"]

    assert len(log_calls) == 1
    payload = log_calls[0]
    assert payload["eda/total_rows"] == 240
    assert len([k for k in payload if k.startswith("tables/")]) == 5
    assert len([k for k in payload if k.startswith("figures/")]) == 5

    assert [(art.name, art.type) for art in logged_artifacts] == [
        ("susy-eda-report", "eda-report"),
        ("susy-benchmark-datasets", "dataset"),
    ]
    report_art, dataset_art = logged_artifacts
    assert [name for _, name in report_art.dirs] == ["tables", "figures"]
    assert [name for _, name in report_art.files] == ["eda_summary.json"]
    assert [name for _, name in dataset_art.dirs] == ["datasets"]
    assert finish_calls == [True]


def test_susy_eda_cli_parser_and_dispatch(monkeypatch):
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    monkeypatch.delenv("WANDB_RUN_GROUP", raising=False)

    calls = []

    def fake_run(**kwargs):
        calls.append(kwargs)
        return {
            "output_dir": Path(kwargs["output_dir"]),
            "summary": {"population": {"total_rows": 100, "signal_pct": 45.0, "background_pct": 55.0}},
        }

    monkeypatch.setattr(susy_eda_cli, "run_susy_eda", fake_run)

    rc = susy_eda_cli.main(["--dry-run", "--no-wandb", "--seed", "7"])
    assert rc == 0
    assert calls[0]["input_path"] == "data/susy/SUSY.csv.gz"
    assert calls[0]["output_dir"] == "results/exp01_eda_susy"
    assert calls[0]["seed"] == 7
    assert calls[0]["dry_run"] is True
    assert calls[0]["enable_wandb"] is False
    assert calls[0]["wandb_entity"] == "isabeln-universidaddistrital"
    assert calls[0]["wandb_project"] == "GA-QSVM-SUSY"
    assert calls[0]["wandb_group"] == "exp01-eda-susy"
    assert calls[0]["wandb_job_type"] == "dry-run-eda"
