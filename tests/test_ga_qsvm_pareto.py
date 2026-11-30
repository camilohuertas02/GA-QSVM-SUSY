from __future__ import annotations

import json
import math
import os
import random
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from qiskit.quantum_info import Statevector
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from squlearn import Executor
from squlearn.encoding_circuit import QiskitEncodingCircuit
from squlearn.kernel import ProjectedQuantumKernel

from ga_qsvm.cli import ga_qsvm_pareto as ga_pareto_cli
from ga_qsvm.datasets.susy import (
    SUSY_LOW_LEVEL_FEATURES,
    SUSY_TARGET_COLUMN,
    compute_file_sha256,
)
from ga_qsvm.experiments.ga_qsvm_pareto import (
    DEFAULT_ENCODER,
    EXPERIMENT_NAME,
    REPRESENTATIVE_ROLES,
    CircuitEvalRecord,
    ParetoArchive,
    canonicalize_ga_circuit,
    circuit_canonical_signature,
    compute_circuit_anatomy,
    compute_crowding_distance,
    compute_hypervolume_2d,
    compute_hypervolume_3d,
    draw_ga_internal_split,
    fast_non_dominated_sort,
    load_circuit_qpy,
    run_ga_qsvm_pareto_experiment,
    run_single_ga_evolution,
    save_circuit_qpy,
    select_next_parents,
    transpile_and_measure_circuit,
)
from ga_qsvm.experiments.standard_qsvm import (
    REQUIRED_SPLIT_FILES,
    VectorizedStatevectorEngine,
    compute_fqk_kernel,
    compute_pqk_kernel,
)
from qoop.backend import constant as qoop_constant
from qoop.evolution import crossover as qoop_crossover
from qoop.evolution import divider as qoop_divider
from qoop.evolution import generator as qoop_generator
from qoop.evolution import mutate as qoop_mutate
from qoop.evolution import normalizer as qoop_normalizer
from qoop.evolution.environment_synthesis import MetadataSynthesis


def _create_synthetic_susy_dataset_dir(root: Path, *, seed: int = 123) -> Path:
    """Create a valid 4-split synthetic SUSY dataset directory with SHA-256 manifest."""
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
            shift = (0.60 if f_idx in (0, 3, 6) else 0.15) * y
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


def _sample_ga_circuits(seed: int = 77) -> list[tuple[str, object]]:
    random.seed(seed)
    np.random.seed(seed)
    meta = MetadataSynthesis(
        num_qubits=8, depth=25, num_cnot=16, num_circuit=4, num_generation=2, prob_mutate=0.1
    )
    raw_gen = qoop_generator.by_num_rotations_and_cnot(meta)
    raw_gen2 = qoop_generator.by_num_rotations_and_cnot(meta)
    norm = qoop_normalizer.by_num_rotation_gate(8)
    cx = qoop_crossover.onepoint(qoop_divider.by_num_rotation_gate(4), norm)
    mut = qoop_mutate.bitflip_mutate_with_normalizer(
        qoop_constant.operations_with_rotations, norm, prob_mutate=0.15
    )
    child, _ = cx(raw_gen.copy(), raw_gen2.copy())
    mutated = mut(child.copy())
    canonical = canonicalize_ga_circuit(mutated, num_qubits=8)
    return [
        ("raw_generated", raw_gen),
        ("crossed_and_mutated", mutated),
        ("canonicalized", canonical),
    ]


# ---------------------------------------------------------------------------
# 1. Exact Numerical Equivalence on GA Circuits (Statevector, FQK, PQK)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("circuit_label,circuit", _sample_ga_circuits(seed=77))
def test_vectorized_engine_matches_qiskit_and_squlearn_on_ga_circuits(circuit_label: str, circuit):
    rng = np.random.default_rng(101)
    X_a = rng.uniform(0.0, math.pi, size=(4, 8))
    X_b = rng.uniform(0.0, math.pi, size=(3, 8))

    engine = VectorizedStatevectorEngine(circuit, batch_size=2)
    psi_a = engine.simulate_statevectors(X_a)
    psi_b = engine.simulate_statevectors(X_b)
    assert psi_a.shape == (4, 256)

    # Exact Statevector equivalence (binding in Qiskit's canonical circuit.parameters order)
    ordered_params = list(circuit.parameters)
    assert len(ordered_params) == 8
    psi_ref = np.array(
        [
            Statevector(
                circuit.assign_parameters({ordered_params[k]: float(row[k]) for k in range(8)})
            ).data
            for row in X_a
        ],
        dtype=np.complex128,
    )
    np.testing.assert_allclose(psi_a, psi_ref, atol=1e-10, rtol=0.0)

    # Exact FQK equivalence vs Qiskit Machine Learning FidelityQuantumKernel
    K_fqk_sym = compute_fqk_kernel(psi_a, psi_a)
    K_fqk_rect = compute_fqk_kernel(psi_a, psi_b)
    qml_kernel = FidelityQuantumKernel(feature_map=circuit)
    np.testing.assert_allclose(K_fqk_sym, qml_kernel.evaluate(X_a), atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(K_fqk_rect, qml_kernel.evaluate(X_a, X_b), atol=1e-9, rtol=0.0)

    # Exact PQK equivalence vs squlearn ProjectedQuantumKernel
    gamma = 0.75
    R_a = engine.statevectors_to_1rdm_pauli(psi_a)
    K_pqk_ours = compute_pqk_kernel(R_a, R_a, gamma=gamma)
    enc = QiskitEncodingCircuit(circuit, mode="features")
    sq_pqk = ProjectedQuantumKernel(
        encoding_circuit=enc,
        executor=Executor(),
        outer_kernel="Gaussian",
        gamma=gamma,
    )
    np.testing.assert_allclose(K_pqk_ours, sq_pqk.evaluate(X_a), atol=1e-9, rtol=0.0)


# ---------------------------------------------------------------------------
# 2. NSGA-II 2D/3D Sorting, Crowding Distance, External Archive & Hypervolume
# ---------------------------------------------------------------------------


def test_nsga2_sorting_crowding_and_parent_selection_2d_3d():
    # 2D objectives (minimization): F0 = {0, 1, 2}, F1 = {3}, F2 = {4}
    obj_2d = np.array(
        [
            [-0.90, 20.0],  # 0: front 0 boundary (best auc)
            [-0.85, 12.0],  # 1: front 0 interior
            [-0.75, 5.0],   # 2: front 0 boundary (shallowest)
            [-0.80, 15.0],  # 3: dominated by 1 -> front 1
            [-0.70, 18.0],  # 4: dominated by 1 and 3 -> front 2
        ],
        dtype=np.float64,
    )
    fronts_2d = fast_non_dominated_sort(obj_2d)
    assert set(fronts_2d[0]) == {0, 1, 2}
    assert fronts_2d[1] == [3]
    assert fronts_2d[2] == [4]

    crowd_2d = compute_crowding_distance(fronts_2d[0], obj_2d)
    assert math.isinf(crowd_2d[0])
    assert math.isinf(crowd_2d[2])
    assert math.isfinite(crowd_2d[1]) and crowd_2d[1] > 0.0

    # 3D objectives: point 2 has lower CNOT than point 1 despite same depth -> non-dominated in 3D
    obj_3d = np.array(
        [
            [-0.90, 20.0, 18.0],  # 0: front 0
            [-0.85, 12.0, 14.0],  # 1: front 0
            [-0.82, 12.0, 6.0],   # 2: front 0 (better cx than 1)
            [-0.80, 14.0, 10.0],  # 3: dominated by 2 -> front 1
        ],
        dtype=np.float64,
    )
    fronts_3d = fast_non_dominated_sort(obj_3d)
    assert set(fronts_3d[0]) == {0, 1, 2}
    assert fronts_3d[1] == [3]

    # Parent selection respects single_obj (0), pareto_2d (1), pareto_3d (2)
    recs = [
        CircuitEvalRecord(0.90, 0.85, 20, 18, 22, 70, 30, (("h", (0,), None),)),
        CircuitEvalRecord(0.85, 0.81, 12, 14, 14, 50, 20, (("h", (1,), None),)),
        CircuitEvalRecord(0.82, 0.79, 12, 6, 14, 40, 18, (("h", (2,), None),)),
        CircuitEvalRecord(0.80, 0.77, 14, 10, 16, 45, 20, (("h", (3,), None),)),
    ]
    assert select_next_parents(recs, opt_mode=0, num_select=2) == [0, 1]
    sel_2d = select_next_parents(recs, opt_mode=1, num_select=2)
    assert set(sel_2d) == {0, 1}  # in 2D, point 1 dominates point 2 (0.85>0.82 at depth 12)
    sel_3d = select_next_parents(recs, opt_mode=2, num_select=3)
    assert set(sel_3d) == {0, 1, 2}  # in 3D, all 3 are front 0


def test_exact_2d_and_3d_hypervolume_values_and_monotonicity():
    # Empty / below reference box -> 0.0
    assert compute_hypervolume_2d([]) == 0.0
    assert compute_hypervolume_2d([(0.45, 10.0), (0.80, 75.0)]) == 0.0
    assert compute_hypervolume_3d([(0.45, 10.0, 5.0), (0.80, 10.0, 70.0)]) == 0.0

    # Utopia point -> 1.0
    assert math.isclose(compute_hypervolume_2d([(1.0, 0.0)]), 1.0, abs_tol=1e-12)
    assert math.isclose(compute_hypervolume_3d([(1.0, 0.0, 0.0)]), 1.0, abs_tol=1e-12)

    # Exact hand-computed 2D union:
    # A: auc=0.90 -> u1=0.8, depth=30 -> u2=0.5
    # B: auc=0.70 -> u1=0.4, depth=6  -> u2=0.9
    # Union = 0.8*0.5 + 0.4*0.9 - 0.4*0.5 = 0.40 + 0.36 - 0.20 = 0.56
    hv2_a = compute_hypervolume_2d([(0.90, 30.0)])
    hv2_ab = compute_hypervolume_2d([(0.90, 30.0), (0.70, 6.0)])
    hv2_abc = compute_hypervolume_2d([(0.90, 30.0), (0.70, 6.0), (0.80, 36.0)])  # C dominated by A
    assert math.isclose(hv2_a, 0.40, abs_tol=1e-12)
    assert math.isclose(hv2_ab, 0.56, abs_tol=1e-12)
    assert hv2_ab > hv2_a
    assert math.isclose(hv2_abc, hv2_ab, abs_tol=1e-12)

    # Exact hand-computed 3D union:
    # A: (u1=0.8, u2=0.5, u3=0.6) -> auc=0.90, depth=30, cx=24
    # B: (u1=0.4, u2=0.9, u3=0.3) -> auc=0.70, depth=6,  cx=42
    # V(A)=0.24, V(B)=0.108, V(A cap B)=0.4*0.5*0.3=0.06 -> union = 0.288
    hv3_a = compute_hypervolume_3d([(0.90, 30.0, 24.0)])
    hv3_ab = compute_hypervolume_3d([(0.90, 30.0, 24.0), (0.70, 6.0, 42.0)])
    assert math.isclose(hv3_a, 0.24, abs_tol=1e-12)
    assert math.isclose(hv3_ab, 0.288, abs_tol=1e-12)
    assert hv3_ab > hv3_a


def test_external_pareto_archive_preservation_and_monotonic_hv():
    circuits = [c for _, c in _sample_ga_circuits(seed=11)]
    qc0, qc1, qc2 = circuits[0], circuits[1], circuits[2]

    rec_a = CircuitEvalRecord(0.90, 0.85, 30, 24, 32, 70, 30, (("a", (0,), None),))
    rec_b = CircuitEvalRecord(0.70, 0.68, 6, 42, 8, 25, 10, (("b", (0,), None),))
    rec_dom = CircuitEvalRecord(0.80, 0.75, 36, 30, 38, 80, 35, (("c", (0,), None),))

    arch3 = ParetoArchive(mode="pareto_3d")
    assert arch3.update(qc0, rec_a, generation=1, source_seed=42) is True
    hv_1 = arch3.hypervolume_3d()
    assert arch3.update(qc1, rec_b, generation=2, source_seed=42) is True
    hv_2 = arch3.hypervolume_3d()
    assert hv_2 > hv_1
    # Dominated point must be rejected and HV preserved
    assert arch3.update(qc2, rec_dom, generation=3, source_seed=42) is False
    assert math.isclose(arch3.hypervolume_3d(), hv_2, abs_tol=1e-12)
    assert len(arch3.entries) == 2

    # Single-objective elite archive never downgrades
    arch0 = ParetoArchive(mode="single_obj")
    assert arch0.update(qc0, rec_a, generation=1, source_seed=42) is True
    assert arch0.update(qc1, rec_b, generation=2, source_seed=42) is False
    assert arch0.best_entry().record.val_roc_auc == 0.90


# ---------------------------------------------------------------------------
# 3. Determinism, Disabled Early Stopping & Zero Data Leakage on GA Splits
# ---------------------------------------------------------------------------


def test_ga_internal_split_zero_data_leakage():
    rng = np.random.default_rng(7)
    X_pool = rng.normal(size=(200, 8))
    y_pool = np.array([0] * 100 + [1] * 100, dtype=np.int64)

    split_clean = draw_ga_internal_split(
        X_pool, y_pool, n_train=60, n_val=40, seed=42, encoder_name=DEFAULT_ENCODER
    )
    assert len(set(split_clean["train_idx"]).intersection(set(split_clean["val_idx"]))) == 0
    assert split_clean["X_tr_ang"].shape == (60, 8)
    assert split_clean["X_va_ang"].shape == (40, 8)

    # Inject extreme outlier into one validation row; scaler fitted strictly on GA-train must be unaffected
    X_corrupt = X_pool.copy()
    first_val_idx = int(split_clean["val_idx"][0])
    X_corrupt[first_val_idx] = 1e6
    split_corrupt = draw_ga_internal_split(
        X_corrupt, y_pool, n_train=60, n_val=40, seed=42, encoder_name=DEFAULT_ENCODER
    )
    np.testing.assert_allclose(split_clean["X_tr_ang"], split_corrupt["X_tr_ang"], atol=1e-14)
    np.testing.assert_allclose(split_clean["X_va_ang"][1:], split_corrupt["X_va_ang"][1:], atol=1e-14)


def test_ga_reproducibility_and_no_early_stopping():
    rng = np.random.default_rng(21)
    X_pool = rng.normal(size=(150, 8))
    y_pool = np.array([0] * 75 + [1] * 75, dtype=np.int64)
    X_pool[y_pool == 1, 0] += 0.9

    run_a = run_single_ga_evolution(
        X_pool,
        y_pool,
        kernel="pqk",
        opt_mode=2,
        seed=42,
        population_size=8,
        num_generations=3,
        n_ga_train=50,
        n_ga_val=30,
    )
    run_b = run_single_ga_evolution(
        X_pool,
        y_pool,
        kernel="pqk",
        opt_mode=2,
        seed=42,
        population_size=8,
        num_generations=3,
        n_ga_train=50,
        n_ga_val=30,
    )
    assert len(run_a["history_rows"]) == 3
    assert len(run_b["history_rows"]) == 3
    for ra, rb in zip(run_a["history_rows"], run_b["history_rows"]):
        assert ra["best_val_roc_auc"] == rb["best_val_roc_auc"]
        assert ra["hypervolume_2d"] == rb["hypervolume_2d"]
        assert ra["hypervolume_3d"] == rb["hypervolume_3d"]
        assert ra["archive_size"] == rb["archive_size"]
    # 3D archive hypervolume must be monotonically non-decreasing across generations
    hvs = [r["hypervolume_3d"] for r in run_a["history_rows"]]
    assert hvs[0] <= hvs[1] + 1e-12 <= hvs[2] + 1e-12


# ---------------------------------------------------------------------------
# 4. QPY Export + Reload Round-Trip Integrity & Circuit Anatomy
# ---------------------------------------------------------------------------


def test_qpy_roundtrip_and_circuit_anatomy(tmp_path: Path):
    _, circuit = _sample_ga_circuits(seed=99)[2]
    qpy_path = tmp_path / "frozen_test.qpy"
    save_circuit_qpy(circuit, qpy_path)
    reloaded = load_circuit_qpy(qpy_path)

    assert reloaded.num_qubits == 8
    assert reloaded.num_parameters == 8
    assert circuit_canonical_signature(reloaded) == circuit_canonical_signature(circuit)
    assert transpile_and_measure_circuit(reloaded) == transpile_and_measure_circuit(circuit)

    rng = np.random.default_rng(55)
    X = rng.uniform(0.0, math.pi, size=(4, 8))
    psi_orig = VectorizedStatevectorEngine(circuit).simulate_statevectors(X)
    psi_reload = VectorizedStatevectorEngine(reloaded).simulate_statevectors(X)
    np.testing.assert_allclose(psi_orig, psi_reload, atol=1e-12, rtol=0.0)

    anatomy = compute_circuit_anatomy(reloaded)
    assert set(anatomy["per_feature"].keys()) == set(SUSY_LOW_LEVEL_FEATURES)
    assert anatomy["transpiled_depth"] >= 1


# ---------------------------------------------------------------------------
# 5. CLI, Bash Script & Full End-to-End Dry-Run Smoke Test + Mock W&B
# ---------------------------------------------------------------------------


def test_cli_parser_and_bash_script_validation():
    parser = ga_pareto_cli.build_parser()
    args = parser.parse_args(
        [
            "--dry-run",
            "--no-wandb",
            "--encoder",
            "minmax_0_pi",
            "--population-size",
            "8",
            "--num-generations",
            "4",
            "--n-jobs",
            "2",
        ]
    )
    assert args.dry_run is True
    assert args.no_wandb is True
    assert args.encoder == "minmax_0_pi"
    assert args.population_size == 8
    assert args.num_generations == 4
    assert args.n_jobs == "2"

    script_path = Path("scripts/exp04_ga_qsvm_pareto.sh")
    assert script_path.is_file()
    assert os.access(script_path, os.X_OK), "scripts/exp04_ga_qsvm_pareto.sh must be executable"
    script_text = script_path.read_text(encoding="utf-8")
    _assert_no_absolute_paths(script_text, context="scripts/exp04_ga_qsvm_pareto.sh")
    res = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True)
    assert res.returncode == 0, f"Bash syntax error: {res.stderr}"


def test_end_to_end_dry_run_outputs_wandb_and_zero_absolute_paths(tmp_path: Path):
    ds_dir = _create_synthetic_susy_dataset_dir(tmp_path / "susy_datasets")
    out_dir = tmp_path / "exp04_dry_run"

    logged_runs: list[dict] = []
    logged_payloads: list[dict] = []
    logged_summaries: list[dict] = []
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
            self.summary: dict = {}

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
            run_obj = _FakeRun(**kwargs)
            logged_summaries.append(run_obj.summary)
            return run_obj

        @staticmethod
        def log(payload):
            logged_payloads.append(dict(payload))

        @staticmethod
        def finish():
            pass

    result = run_ga_qsvm_pareto_experiment(
        dataset_dir=ds_dir,
        output_dir=out_dir,
        population_size=4,
        num_generations=2,
        n_jobs=1,
        dry_run=True,
        enable_wandb=True,
        wandb_module=_FakeWandb,
    )

    summary = result["summary"]
    assert summary["experiment"] == EXPERIMENT_NAME
    assert summary["dry_run"] is True
    assert summary["ga_config"]["early_stopping_enabled"] is False
    assert summary["dataset_integrity"]["all_checksums_verified"] is True

    # Verify all 5 W&B runs (4 subgroups + 1 summary), timing summaries, and artifact name
    job_types = [r["job_type"] for r in logged_runs]
    assert job_types == [
        "evolution-single-vs-pareto",
        "random-search-ablation",
        "frozen-pareto-holdout-eval",
        "evolved-circuit-anatomy-and-geometry",
        "experiment-summary",
    ]
    for idx in (0, 1, 4):
        assert "evolution_time_s" in logged_summaries[idx]
        assert "mean_generation_time_s" in logged_summaries[idx]
        assert math.isfinite(float(logged_summaries[idx]["evolution_time_s"]))
        assert float(logged_summaries[idx]["evolution_time_s"]) >= 0.0
        assert math.isfinite(float(logged_summaries[idx]["mean_generation_time_s"]))
        assert float(logged_summaries[idx]["mean_generation_time_s"]) >= 0.0
    assert len(logged_artifacts) == 1
    assert logged_artifacts[0]["name"] == "exp04-ga-qsvm-results"
    assert logged_artifacts[0]["type"] == "experiment-results"

    # Verify all 5 tables (CSV + TeX) + raw per-gen / per-seed CSVs with ZERO absolute paths
    expected_tables = [
        "table01_evolution_mode_ablation.csv",
        "table01_evolution_mode_ablation.tex",
        "table02_pareto_front_catalog.csv",
        "table02_pareto_front_catalog.tex",
        "table03_holdout_benchmark_comparison.csv",
        "table03_holdout_benchmark_comparison.tex",
        "table04_kernel_geometry_and_anatomy.csv",
        "table04_kernel_geometry_and_anatomy.tex",
        "table05_evolved_learning_curves.csv",
        "table05_evolved_learning_curves.tex",
        "evolution_generation_history.csv",
        "evolution_runs_per_seed.csv",
        "holdout_benchmark_per_seed.csv",
        "evolved_learning_curves_per_seed.csv",
        "statistical_tests_mcnemar_and_bootstrap.csv",
    ]
    for fname in expected_tables:
        fpath = out_dir / "tables" / fname
        assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing table: {fname}"
        _assert_no_absolute_paths(fpath.read_text(encoding="utf-8"), context=fname)

    # Verify Axis 1 (Offline Architecture Search) timing columns in table01 & per-run evolution CSVs
    t01_df = pd.read_csv(out_dir / "tables" / "table01_evolution_mode_ablation.csv")
    assert set(t01_df["mode_name"]) == {"single_obj", "pareto_2d", "pareto_3d", "random_search"}
    for col in (
        "evolution_time_s_mean",
        "evolution_time_s_std",
        "mean_generation_time_s_mean",
        "mean_generation_time_s_std",
        "n_unique_evaluated_mean",
        "cache_hit_rate_mean",
    ):
        assert col in t01_df.columns, f"Missing {col} in table01_evolution_mode_ablation.csv"
        vals = t01_df[col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(vals)) and np.all(vals >= 0.0)
    t01_tex = (out_dir / "tables" / "table01_evolution_mode_ablation.tex").read_text(
        encoding="utf-8"
    )
    assert "Evolution Time S Mean" in t01_tex
    assert "Mean Generation Time S Mean" in t01_tex

    evo_runs_df = pd.read_csv(out_dir / "tables" / "evolution_runs_per_seed.csv")
    for col in ("evolution_time_s", "mean_generation_time_s", "n_unique_evaluated", "cache_hit_rate"):
        assert col in evo_runs_df.columns
        vals = evo_runs_df[col].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(vals)) and np.all(vals >= 0.0)

    # Verify Axis 2 (Online Training & Inference) timing columns in table03 & table05 (+ per-seed)
    t03_df = pd.read_csv(out_dir / "tables" / "table03_holdout_benchmark_comparison.csv")
    t03_per_seed = pd.read_csv(out_dir / "tables" / "holdout_benchmark_per_seed.csv")
    online_timing_bases = (
        "statevector_time_s",
        "kernel_time_s",
        "fit_time_s",
        "predict_time_s",
        "total_online_time_s",
    )
    for base in online_timing_bases:
        assert base in t03_per_seed.columns
        raw_vals = t03_per_seed[base].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(raw_vals)) and np.all(raw_vals >= 0.0)
        for suffix in ("_mean", "_std"):
            col = f"{base}{suffix}"
            assert col in t03_df.columns, f"Missing {col} in table03"
            vals = t03_df[col].to_numpy(dtype=np.float64)
            assert np.all(np.isfinite(vals)) and np.all(vals >= 0.0)
    rbf_t03 = t03_df[t03_df["model_id"] == "classical_rbf"].iloc[0]
    assert float(rbf_t03["statevector_time_s_mean"]) == 0.0
    assert float(rbf_t03["kernel_time_s_mean"]) == 0.0
    np.testing.assert_allclose(
        t03_per_seed["total_online_time_s"].to_numpy(dtype=np.float64),
        (
            t03_per_seed["statevector_time_s"]
            + t03_per_seed["kernel_time_s"]
            + t03_per_seed["fit_time_s"]
            + t03_per_seed["predict_time_s"]
        ).to_numpy(dtype=np.float64),
        atol=1e-12,
    )

    t05_df = pd.read_csv(out_dir / "tables" / "table05_evolved_learning_curves.csv")
    t05_per_seed = pd.read_csv(out_dir / "tables" / "evolved_learning_curves_per_seed.csv")
    for base in online_timing_bases:
        assert base in t05_per_seed.columns
        raw_vals = t05_per_seed[base].to_numpy(dtype=np.float64)
        assert np.all(np.isfinite(raw_vals)) and np.all(raw_vals >= 0.0)
        for suffix in ("_mean", "_std"):
            col = f"{base}{suffix}"
            assert col in t05_df.columns, f"Missing {col} in table05"
            vals = t05_df[col].to_numpy(dtype=np.float64)
            assert np.all(np.isfinite(vals)) and np.all(vals >= 0.0)
    t05_tex = (out_dir / "tables" / "table05_evolved_learning_curves.tex").read_text(
        encoding="utf-8"
    )
    assert "Total Online Time S Mean" in t05_tex

    # Verify all 5 publication figures (PDF + PNG)
    for stem in (
        "fig01_pareto_front_evolution",
        "fig02_convergence_and_hypervolume",
        "fig03_holdout_benchmark_comparison",
        "fig04_evolved_kernel_geometry_and_anatomy",
        "fig05_evolved_learning_curves",
    ):
        for ext in ("pdf", "png"):
            fpath = out_dir / "figures" / f"{stem}.{ext}"
            assert fpath.is_file() and fpath.stat().st_size > 0, f"Missing figure: {stem}.{ext}"

    # Verify QPY exports, pareto_circuits_manifest.json, gram matrices, and exp04_summary.json
    manifest_path = out_dir / "pareto_circuits_manifest.json"
    assert manifest_path.is_file()
    manifest_text = manifest_path.read_text(encoding="utf-8")
    _assert_no_absolute_paths(manifest_text, context="pareto_circuits_manifest.json")
    manifest = json.loads(manifest_text)
    for kernel in ("fqk", "pqk"):
        for role in REPRESENTATIVE_ROLES:
            mid = f"ga_{kernel}_{role}"
            assert mid in manifest["representatives"]
            qpy_file = out_dir / "frozen_circuits" / f"{mid}.qpy"
            assert qpy_file.is_file() and qpy_file.stat().st_size > 0
            reloaded = load_circuit_qpy(qpy_file)
            assert reloaded.num_qubits == 8
            assert reloaded.num_parameters == 8

    gram_files = list((out_dir / "gram_matrices").glob("gram_*.npz"))
    assert len(gram_files) == 18

    summary_path = out_dir / "exp04_summary.json"
    assert summary_path.is_file()
    summary_text = summary_path.read_text(encoding="utf-8")
    _assert_no_absolute_paths(summary_text, context="exp04_summary.json")

    # Verify structured timings block in exp04_summary.json
    summary_loaded = json.loads(summary_text)
    assert "timings" in summary_loaded
    timings = summary_loaded["timings"]
    assert timings["hardware"]["n_jobs_effective"] == 1
    assert timings["hardware"]["detected_cpus"] >= 1
    assert "requested_n_jobs" in timings["hardware"]
    assert math.isfinite(timings["total_pipeline_wall_time_s"])
    assert timings["total_pipeline_wall_time_s"] >= 0.0

    offline = timings["offline_search"]
    for key in (
        "ga_subgroup_wall_time_s",
        "random_subgroup_wall_time_s",
        "total_offline_wall_time_s",
        "total_offline_cpu_equiv_time_s",
        "total_offline_cpu_equiv_ceiling_s",
    ):
        assert math.isfinite(offline[key]) and offline[key] >= 0.0
    for kernel in ("fqk", "pqk"):
        for mode_name in ("single_obj", "pareto_2d", "pareto_3d", "random_search"):
            entry = offline["by_kernel_mode"][kernel][mode_name]
            for k in (
                "evolution_time_s_mean",
                "evolution_time_s_std",
                "mean_generation_time_s_mean",
                "mean_generation_time_s_std",
            ):
                assert math.isfinite(entry[k]) and entry[k] >= 0.0

    online = timings["online_evaluation"]
    assert math.isfinite(online["holdout_subgroup_wall_time_s"])
    assert online["holdout_subgroup_wall_time_s"] >= 0.0
    assert math.isfinite(online["anatomy_and_learning_curve_wall_time_s"])
    assert online["anatomy_and_learning_curve_wall_time_s"] >= 0.0
    assert "classical_rbf" in online["representative_models"]
    assert online["representative_models"]["classical_rbf"]["statevector_time_s_mean"] == 0.0
    assert online["representative_models"]["classical_rbf"]["kernel_time_s_mean"] == 0.0
    for kernel in ("fqk", "pqk"):
        for role in REPRESENTATIVE_ROLES:
            mid = f"ga_{kernel}_{role}"
            m_t = online["representative_models"][mid]
            assert math.isfinite(m_t["total_online_time_s"]) and m_t["total_online_time_s"] >= 0.0
