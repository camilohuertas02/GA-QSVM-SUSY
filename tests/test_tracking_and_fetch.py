import sys
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from ga_qsvm.cli import fetch_run, transfer_benchmark as transfer_cli
from ga_qsvm.experiments import frozen_benchmark, transfer_benchmark as transfer_exp
from ga_qsvm.runners import train as train_runner
from ga_qsvm.tracking.wandb import (
    build_train_wandb_config,
    log_benchmark_artifact,
    log_train_run_artifact,
)


def _sample_params():
    return {
        "num_qubits": 8,
        "num_cnot": 12,
        "depth": 20,
        "num_circuit": 16,
        "num_generation": 50,
        "prob_mutate": 0.1,
        "kernel": "pqk",
    }


def test_build_train_wandb_config_defaults_and_backward_compat(monkeypatch):
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    monkeypatch.delenv("WANDB_ENTITY", raising=False)
    monkeypatch.delenv("WANDB_RUN_GROUP", raising=False)

    cfg = build_train_wandb_config("susy", _sample_params(), machine_id=0, index=2)

    assert cfg["project"] == "GA-QSVM-susy-pqk-N8-D20-C16"
    assert cfg["name"] == "n8-c12-D20-C16-g50-p0.1-id0"
    assert "entity" not in cfg
    assert "group" not in cfg
    assert cfg["config"]["i"] == 2
    assert cfg["config"]["dataset"] == "susy"
    assert "opt_mode" not in cfg["config"]


def test_build_train_wandb_config_reads_env_and_opt_mode(monkeypatch):
    monkeypatch.setenv("WANDB_PROJECT", "GA-QSVM-SUSY")
    monkeypatch.setenv("WANDB_ENTITY", "isabeln-universidaddistrital")
    monkeypatch.setenv("WANDB_RUN_GROUP", "pareto-sweep-1")

    cfg = build_train_wandb_config("susy", _sample_params(), machine_id=1, index=0, opt_mode=1)

    assert cfg["project"] == "GA-QSVM-SUSY"
    assert cfg["entity"] == "isabeln-universidaddistrital"
    assert cfg["group"] == "pareto-sweep-1"
    assert cfg["name"].endswith("-id1-m1")
    assert cfg["config"]["opt_mode"] == 1


def _make_fake_wandb(active_run=True):
    logged = []

    class FakeArtifact:
        def __init__(self, *, name, type, metadata=None):
            self.name = name
            self.type = type
            self.metadata = metadata or {}
            self.files = []

        def add_file(self, local_path, name=None):
            self.files.append((Path(local_path), name))

    class FakeRun:
        name = "test-run-m1"

        def log_artifact(self, artifact):
            logged.append(artifact)

    class FakeWandb:
        Artifact = FakeArtifact
        run = FakeRun() if active_run else None

        @staticmethod
        def init(**kwargs):
            FakeWandb.run = FakeRun()
            return FakeWandb.run

        @staticmethod
        def Table(*, columns, data):
            return {"columns": columns, "data": data}

        @staticmethod
        def log(payload):
            pass

        @staticmethod
        def finish():
            pass

    return FakeWandb, logged


def test_log_train_run_artifact_uploads_only_key_files_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    for filename in (
        "best_circuit.qpy",
        "metadata.json",
        "funcs.json",
        "pareto_history.json",
        "circuit_1_0.qpy",
        "best_circuit_1.qpy",
    ):
        (tmp_path / filename).write_text("data")

    fake_wandb, logged = _make_fake_wandb(active_run=True)

    artifact = log_train_run_artifact(tmp_path, metadata={"opt_mode": 1}, wandb_module=fake_wandb)

    assert artifact is not None
    assert len(logged) == 1
    assert artifact.type == "ga-qsvm-run"
    assert artifact.metadata == {"opt_mode": 1}
    uploaded_names = [entry_name for _, entry_name in artifact.files]
    assert uploaded_names == [
        "best_circuit.qpy",
        "metadata.json",
        "funcs.json",
        "pareto_history.json",
    ]


def test_log_train_run_artifact_handles_no_run_and_disabled_mode(tmp_path, monkeypatch):
    (tmp_path / "metadata.json").write_text("{}")

    fake_wandb_no_run, logged_no_run = _make_fake_wandb(active_run=False)
    assert log_train_run_artifact(tmp_path, wandb_module=fake_wandb_no_run) is None
    assert logged_no_run == []

    monkeypatch.setenv("WANDB_MODE", "disabled")
    fake_wandb_active, logged_disabled = _make_fake_wandb(active_run=True)
    assert log_train_run_artifact(tmp_path, wandb_module=fake_wandb_active) is None
    assert logged_disabled == []


def test_log_benchmark_artifact_uploads_csvs_and_manifest(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    out_dir = tmp_path / "bench"
    out_dir.mkdir()
    (out_dir / "per_seed_results.csv").write_text("a,b\n1,2\n")
    (out_dir / "summary.csv").write_text("a,b\n1,2\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")

    fake_wandb, logged = _make_fake_wandb(active_run=True)
    artifact = log_benchmark_artifact(out_dir, manifest=manifest, wandb_module=fake_wandb)

    assert artifact is not None
    assert len(logged) == 1
    assert artifact.type == "ga-qsvm-benchmark"
    assert [name for _, name in artifact.files] == [
        "per_seed_results.csv",
        "summary.csv",
        "manifest.json",
    ]


def test_train_runner_sets_output_dir_and_logs_artifact_before_wandb_finish(tmp_path, monkeypatch):
    events = []
    run_dir = tmp_path / "results" / "runs" / "digits_pqk_n3_m1_20260101_000000_i0"
    run_dir.mkdir(parents=True)
    (run_dir / "metadata.json").write_text("{}")

    class FakeEnv:
        def __init__(self):
            self.saved_dir = str(run_dir)
            self.file_name = str(run_dir)

        def evol(self, verbose=False, mode="parallel"):
            events.append("evol")

    def fake_log_artifact(path, **kwargs):
        events.append(("log_artifact", Path(path), kwargs["metadata"]["opt_mode"]))

    monkeypatch.setattr(train_runner, "log_train_run_artifact", fake_log_artifact)
    monkeypatch.setattr(train_runner.wandb, "finish", lambda: events.append("wandb.finish"))

    captured_factory_kwargs = []

    def fake_env_factory(**kwargs):
        captured_factory_kwargs.append(kwargs)
        return FakeEnv()

    run_train = train_runner.build_train_runner(
        dataset_loader=Mock(return_value=("xtr", "xte", "ytr", "yte")),
        environment_factory=fake_env_factory,
    )
    run_train(
        dataset_name="digits",
        depths=[4],
        num_circuits=[4],
        num_generations=[2],
        prob_mutations=[0.1],
        qubits=[3],
        training_size=10,
        test_size=5,
        num_machines=1,
        machine_id=0,
        start_index=0,
        kernel="pqk",
        opt_mode=1,
        output_dir=str(tmp_path / "custom_out"),
    )

    assert captured_factory_kwargs[0]["output_dir"] == str(tmp_path / "custom_out")
    assert events == [
        "evol",
        ("log_artifact", run_dir, 1),
        "wandb.finish",
    ]


def test_build_train_environment_sets_nested_run_filename(tmp_path, monkeypatch):
    captured = {}

    class FakeEnvironment:
        def __init__(self, **kwargs):
            captured["init"] = kwargs
            self.file_name = None

        def set_filename(self, name):
            self.file_name = name

    monkeypatch.setattr(train_runner, "EEnvironment", FakeEnvironment)
    monkeypatch.setattr(train_runner, "build_train_wandb_config", lambda *args: {"args": args})

    env = train_runner.build_train_environment(
        dataset_name="digits",
        params={
            "num_qubits": 3,
            "num_cnot": 4,
            "depth": 6,
            "num_circuit": 4,
            "num_generation": 2,
            "prob_mutate": 0.1,
            "kernel": "pqk",
        },
        machine_id=0,
        index=0,
        dataset_split=(
            np.zeros((4, 3)),
            np.zeros((2, 3)),
            np.array([0, 1, 0, 1]),
            np.array([0, 1]),
        ),
        opt_mode=0,
        output_dir=str(tmp_path / "runs"),
    )

    assert Path(env.file_name).parent == tmp_path / "runs"
    assert "digits_pqk_n3_m0_" in Path(env.file_name).name
    assert captured["init"]["wandb_config"]["args"][-1] == 0


def test_frozen_benchmark_logs_artifact_when_wandb_supports_artifacts(tmp_path, monkeypatch):
    monkeypatch.delenv("WANDB_MODE", raising=False)
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "per_seed_results.csv").write_text("dataset,model,accuracy\ndigits,rbf,0.9\n")
    (out_dir / "summary.csv").write_text("dataset,model,mean_accuracy\ndigits,rbf,0.9\n")
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"circuits": []}')

    fake_wandb, logged = _make_fake_wandb(active_run=True)
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    frozen_benchmark._log_wandb(
        wandb_config={"project": "bench-proj"},
        rows=[{"dataset": "digits", "model": "rbf", "accuracy": 0.9}],
        summary=[{"dataset": "digits", "model": "rbf", "mean_accuracy": 0.9, "std_accuracy": 0.0, "n": 1}],
        manifest=manifest,
        output_dir=out_dir,
    )

    assert len(logged) == 1
    assert logged[0].type == "ga-qsvm-benchmark"
    assert [name for _, name in logged[0].files] == [
        "per_seed_results.csv",
        "summary.csv",
        "manifest.json",
    ]


def test_transfer_benchmark_cli_and_runner_forward_wandb_config(tmp_path, monkeypatch):
    cli_calls = []
    monkeypatch.setattr(transfer_cli, "run_transfer_benchmark", lambda **kwargs: cli_calls.append(kwargs))

    transfer_cli.main(
        [
            "--manifest",
            "transfer.json",
            "--seeds",
            "100",
            "101",
            "--output-dir",
            str(tmp_path),
            "--wandb-project",
            "GA-QSVM-Transfer",
            "--wandb-group",
            "fig7",
            "--wandb-name",
            "digits-to-wine",
        ]
    )

    assert cli_calls[0]["wandb_config"] == {
        "project": "GA-QSVM-Transfer",
        "name": "digits-to-wine",
        "group": "fig7",
        "job_type": "transfer-benchmark",
        "config": {
            "manifest": "transfer.json",
            "seeds": [100, 101],
            "test_size": 0.3,
            "preprocess": "legacy",
            "output_dir": str(tmp_path),
            "n_features": 7,
        },
    }

    frozen_calls = []
    monkeypatch.setattr(
        transfer_exp,
        "load_transfer_manifest",
        lambda path: [
            transfer_exp.TransferArtifact(
                id="t1",
                source_dataset="digits",
                target_dataset="wine",
                kernel="ga-pqk",
                path=tmp_path / "src",
                qpy_path=tmp_path / "src" / "best_circuit.qpy",
                metadata={},
            )
        ],
    )
    monkeypatch.setattr(transfer_exp, "run_frozen_benchmark", lambda **kwargs: frozen_calls.append(kwargs))

    transfer_exp.run_transfer_benchmark(
        manifest="transfer.json",
        seeds=[100],
        test_size=0.3,
        preprocess="paper",
        output_dir=tmp_path / "out",
        n_features=7,
        wandb_config=cli_calls[0]["wandb_config"],
    )

    assert frozen_calls[0]["wandb_config"] == cli_calls[0]["wandb_config"]


def test_fetch_run_cli_and_api_download_from_run_and_artifact(tmp_path, monkeypatch, capsys):
    api_calls = []

    class FakeDownloadedArtifact:
        def __init__(self, name, art_type, files):
            self.name = name
            self.type = art_type
            self._files = files

        def download(self, root):
            target = Path(root)
            target.mkdir(parents=True, exist_ok=True)
            for filename, content in self._files.items():
                (target / filename).write_text(content)
            return str(target)

    class FakeRun:
        id = "abc123"

        def logged_artifacts(self):
            return [
                FakeDownloadedArtifact(
                    "susy-m1-run:v0",
                    "ga-qsvm-run",
                    {
                        "best_circuit.qpy": "qpy",
                        "metadata.json": "{}",
                        "pareto_history.json": "[[[0.8, 4]]]",
                    },
                )
            ]

    class FakeApi:
        def run(self, path):
            api_calls.append(("run", path))
            return FakeRun()

        def artifact(self, ref):
            api_calls.append(("artifact", ref))
            return FakeDownloadedArtifact("bench:v0", "ga-qsvm-benchmark", {"summary.csv": "a\n1\n"})

    class FakeWandbModule:
        Api = FakeApi

    monkeypatch.setitem(sys.modules, "wandb", FakeWandbModule)
    monkeypatch.delenv("WANDB_ENTITY", raising=False)

    parser = fetch_run.build_parser()
    parsed = parser.parse_args(["--project", "GA-QSVM-SUSY", "--run-id", "abc123"])
    assert parsed.entity == "isabeln-universidaddistrital"
    assert parsed.output_dir == "results/downloaded"

    rc_run = fetch_run.main(
        [
            "--project",
            "GA-QSVM-SUSY",
            "--run-id",
            "abc123",
            "--output-dir",
            str(tmp_path / "dl_run"),
        ]
    )
    assert rc_run == 0
    out_run = capsys.readouterr().out
    assert api_calls[0] == ("run", "isabeln-universidaddistrital/GA-QSVM-SUSY/abc123")
    assert "pareto_history.json" in out_run
    assert "ga_qsvm.experiments.pareto_analysis --dir" in out_run
    assert (tmp_path / "dl_run" / "abc123" / "pareto_history.json").is_file()

    rc_art = fetch_run.main(
        [
            "--artifact",
            "isabeln-universidaddistrital/GA-QSVM-SUSY/bench:v0",
            "--output-dir",
            str(tmp_path / "dl_art"),
        ]
    )
    assert rc_art == 0
    out_art = capsys.readouterr().out
    assert api_calls[1] == ("artifact", "isabeln-universidaddistrital/GA-QSVM-SUSY/bench:v0")
    assert "summary.csv" in out_art
