"""Exercise the real screening loops and MLflow reader without the IDS dataset."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import mlflow
import numpy as np
import pandas as pd
import pytest

from ids_ml import baseline_models, evaluation, reporting, screening, screening_workflows as workflows
from ids_ml.data import (
    BASELINE_SOURCE_FEATURES,
    DatasetContract, ExperimentData, LABEL_ORDER, index_fingerprint,
    baseline_export_paths, load_baseline_contract, load_baseline_data,
    EXPECTED_BASELINE_FIT_FINGERPRINT, EXPECTED_BASELINE_VALIDATION_FINGERPRINT,
    EXPECTED_BASELINE_TIMING_FINGERPRINT,
    model_partition_paths, write_partition_manifest,
)
from ids_ml.evaluation import TimingInputs
from ids_ml.reporting import build_screening_report, display_leaderboard


@pytest.fixture
def tracking_project(tmp_path: Path, monkeypatch):
    """Keep project discovery, SQLite, artifacts, and CSVs out of the real repo."""
    prior_uri = mlflow.get_tracking_uri()
    monkeypatch.setattr(mlflow.tracking.fluent, "_active_experiment_id", None)
    (tmp_path / "ml").mkdir()
    (tmp_path / "pyproject.toml").touch()
    monkeypatch.chdir(tmp_path)
    try:
        yield tmp_path
    finally:
        mlflow.end_run()
        mlflow.set_tracking_uri(prior_uri)


@pytest.fixture
def baseline_exports(tracking_project):
    rng = np.random.default_rng(42)
    paths = model_partition_paths(tracking_project)
    paths["train"].parent.mkdir(parents=True)
    for role, path in paths.items():
        repeats = 30 if role == "train" else 1
        labels = np.repeat(LABEL_ORDER, repeats)
        x = pd.DataFrame(
            rng.normal(size=(len(labels), len(BASELINE_SOURCE_FEATURES))),
            columns=BASELINE_SOURCE_FEATURES,
        )
        x["Protocol"] = np.resize([0, 6, 17], len(labels))
        x.assign(Label=labels).to_parquet(path, index=False)
    write_partition_manifest(paths)
    return baseline_export_paths(tracking_project)


def test_baseline_loads_only_exports_and_hashes_actual_contents(baseline_exports):
    data = load_baseline_data()
    assert len(data.X_fit) == 450
    assert len(data.X_validation) == 15
    assert data.X_fit.index[0] == data.X_validation.index[0] == 0
    assert not hasattr(data, "X_test")
    assert data.contract.test_fingerprint is None
    assert len(data.model_input_features) == 71
    assert data.model_input_features == list(BASELINE_SOURCE_FEATURES)
    _, validation = baseline_exports
    frame = pd.read_parquet(validation)
    frame.loc[0, "Flow Duration"] += 1
    frame.to_parquet(validation, index=False)
    with pytest.raises(ValueError, match=r"cicids2017_validation.parquet does not match"):
        load_baseline_contract()
    write_partition_manifest(model_partition_paths())
    new = load_baseline_contract()
    assert new.fit_fingerprint == data.contract.fit_fingerprint
    assert new.validation_fingerprint != data.contract.validation_fingerprint
    assert new.dataset_version != data.contract.dataset_version
    assert new.timing_fingerprint != data.contract.timing_fingerprint
    frame[list(reversed(frame.columns))].to_parquet(validation, index=False)
    write_partition_manifest(model_partition_paths())
    with pytest.raises(ValueError, match="features are out of order"):
        load_baseline_data()


def test_manifest_verification_never_requires_the_protected_file(baseline_exports):
    model_partition_paths()["test"].unlink()
    assert load_baseline_contract().test_fingerprint is None
    assert len(load_baseline_data().X_validation) == 15


def test_manifest_failure_precedes_mlflow(baseline_exports):
    training, validation = baseline_exports
    validation.write_bytes(training.read_bytes())
    with pytest.raises(ValueError, match=r"cicids2017_validation.parquet does not match"):
        workflows.baseline_main([])
    assert not Path("ml/mlflow.db").exists()

    manifest = write_partition_manifest(model_partition_paths())
    with pytest.raises(ValueError, match="are identical"):
        workflows.baseline_main([])
    manifest.unlink()
    with pytest.raises(FileNotFoundError, match="Missing partition_manifest.json"):
        workflows.baseline_main([])


def test_baseline_rejects_target_code_replacing_a_feature_in_both_exports(baseline_exports):
    for path in baseline_exports:
        frame = pd.read_parquet(path).rename(columns={"Flow Duration": "ClassLabel"})
        frame["ClassLabel"] = pd.Categorical(frame["Label"], categories=LABEL_ORDER).codes
        assert frame.shape[1] == 72
        frame.to_parquet(path, index=False)
    write_partition_manifest(model_partition_paths())
    with pytest.raises(ValueError, match=r"missing .*Flow Duration.*unexpected .*ClassLabel"):
        load_baseline_data()


def test_baseline_smoke_fits_all_11_without_creating_mlflow(baseline_exports, capsys):
    assert workflows.baseline_main(["--smoke"]) == 0
    assert capsys.readouterr().out.count("Passed: baseline:") == 11
    assert not Path("ml/mlflow.db").exists()


def test_baseline_smoke_failure_does_not_block_healthy_runs(baseline_exports, capsys, monkeypatch):
    attempted = []
    fitted = []

    def check(adapter_factory, *_):
        spec = adapter_factory().spec
        attempted.append(spec.model_key)
        if spec.model_key == "dummy":
            raise ValueError("synthetic smoke failure")

    def run(spec, data, timing_inputs, adapter_factory, extra_tags):
        fitted.append(spec.model_key)
        with mlflow.start_run(tags={**data.contract.comparison_fields(), **extra_tags}):
            mlflow.log_metric("macro_f1", 0.5)
        return {"macro_f1": 0.5}

    monkeypatch.setattr(workflows, "smoke_fit_adapter", check)
    monkeypatch.setattr(workflows, "run_validation_experiment", run)
    filters = ["--models", "dummy", "sgd", "--weighting-modes", "unweighted"]
    assert workflows.baseline_main([*filters, "--smoke"]) == 1
    assert attempted == ["dummy", "sgd"] and not fitted
    assert not Path("ml/mlflow.db").exists()
    assert "Smoke checks passed: 1/2" in capsys.readouterr().out

    assert workflows.baseline_main(filters) == 1
    assert attempted == ["dummy", "sgd"] * 2
    assert fitted == ["sgd"]
    output = capsys.readouterr().out
    assert "Smoke check failed: synthetic smoke failure" in output
    assert "Run group completed: 1/2" in output


@pytest.mark.parametrize("stage", ["construction", "fingerprinting"])
def test_baseline_setup_failure_does_not_block_healthy_runs(
    baseline_exports, capsys, monkeypatch, stage
):
    fitted = []
    build_adapter = baseline_models.build_adapter
    fingerprint = baseline_models.BaselineAdapter.experiment_fingerprint

    def build(spec, features, **kwargs):
        if spec.model_key == "dummy" and stage == "construction":
            raise ValueError("synthetic setup failure")
        return build_adapter(spec, features, **kwargs)

    def identify(adapter, contract):
        if adapter.spec.model_key == "dummy" and stage == "fingerprinting":
            raise ValueError("synthetic setup failure")
        return fingerprint(adapter, contract)

    def run(spec, data, timing_inputs, adapter_factory, extra_tags):
        fitted.append(adapter_factory().spec.model_key)
        with mlflow.start_run(tags={**data.contract.comparison_fields(), **extra_tags}):
            mlflow.log_metric("macro_f1", 0.5)
        return {"macro_f1": 0.5}

    monkeypatch.setattr(baseline_models, "build_adapter", build)
    monkeypatch.setattr(baseline_models.BaselineAdapter, "experiment_fingerprint", identify)
    monkeypatch.setattr(workflows, "smoke_fit_adapter", lambda *args: None)
    monkeypatch.setattr(workflows, "run_validation_experiment", run)
    filters = ["--models", "dummy", "sgd", "--weighting-modes", "unweighted"]
    assert workflows.baseline_main(filters) == 1
    assert fitted == ["sgd"]
    output = capsys.readouterr().out
    assert "baseline:dummy:all_71:unweighted: Setup failed: ValueError: synthetic setup failure" in output
    assert "Run group completed: 1/2" in output

    # If the healthy fit is already complete, the setup failure still matters.
    assert workflows.baseline_main(filters) == 1
    assert fitted == ["sgd"]
    assert "Run group completed: 0/1" in capsys.readouterr().out


def test_baseline_skip_uses_exact_recipe_success(baseline_exports, monkeypatch, capsys):
    from ids_ml.data import baseline_feature_sets
    from ids_ml.experiment_specs import specs_for_round
    from ids_ml.tracking import setup_mlflow_experiment

    fitted = []
    batch_size = 1024
    build_adapter = baseline_models.build_adapter

    def build(spec, features, **kwargs):
        adapter = build_adapter(spec, features, **kwargs)
        if spec.model_key == "mlp":
            adapter.pipeline.named_steps["classifier"].set_params(batch_size=batch_size)
        return adapter

    def run(spec, data, timing_inputs, adapter_factory, extra_tags):
        adapter = adapter_factory()
        assert extra_tags["experiment_fingerprint"] == adapter.experiment_fingerprint(data.contract)
        fitted.append(spec.model_key)
        score = 0.74 if batch_size == 1024 else 0.62
        name = f"screening_{spec.model_key}_{spec.weighting_mode}"
        with mlflow.start_run(run_name=name, tags={**data.contract.comparison_fields(), **extra_tags}):
            mlflow.log_metric("macro_f1", score)
        return {"macro_f1": score}

    monkeypatch.setattr(baseline_models, "build_adapter", build)
    monkeypatch.setattr(workflows, "smoke_fit_adapter", lambda *args: None)
    monkeypatch.setattr(workflows, "run_validation_experiment", run)
    setup_mlflow_experiment("cicids2017-multiclass-baselines")
    contract = load_baseline_contract()
    specs = specs_for_round("baseline")
    identities = {
        spec.configuration_key: build(spec, baseline_feature_sets()).experiment_fingerprint(contract)
        for spec in specs
    }
    assert len(set(identities.values())) == 11
    dummy, balanced_mlp = specs[0], specs[-1]
    with mlflow.start_run(tags={**contract.comparison_fields(),
                                "configuration_key": dummy.configuration_key}):
        mlflow.log_metric("macro_f1", 0.5)  # An old run cannot prove recipe equality.
    tags = {
        **contract.comparison_fields(),
        "configuration_key": balanced_mlp.configuration_key,
        "experiment_fingerprint": identities[balanced_mlp.configuration_key],
    }
    with mlflow.start_run(tags=tags):
        pass  # FINISHED without a score cannot satisfy the skip check.
    mlflow.start_run(tags=tags)
    mlflow.log_metric("macro_f1", 0.5)
    mlflow.end_run(status="FAILED")

    filters = ["--models", "dummy", "mlp"]
    assert workflows.baseline_main(filters) == 0
    assert fitted == ["dummy", "mlp", "mlp"]
    fitted.clear()
    assert workflows.baseline_main(filters) == 0
    assert fitted == []
    batch_size = 2048
    assert workflows.baseline_main(filters) == 0
    assert fitted == ["mlp", "mlp"]
    fitted.clear()
    capsys.readouterr()
    batch_size = 1024
    assert workflows.baseline_main(filters) == 0
    assert fitted == []  # An older successful matching recipe is still valid.
    output = capsys.readouterr().out
    assert "0.74" in output and "0.62" not in output
    csv_path = next(
        line.removeprefix("Saved leaderboard: ") for line in output.splitlines()
        if line.startswith("Saved leaderboard: ")
    )
    current = pd.read_csv(csv_path, index_col=0)
    assert current.loc["screening_mlp_balanced", "Macro F1"] == 0.74
    history = build_screening_report("baseline")
    assert history.leaderboard.set_index("run_name").loc["screening_mlp_balanced", "macro_f1"] == 0.62
    assert history.duplicate_runs.empty  # Different recipes are not reruns.

    assert workflows.baseline_main(["--models", "mlp", "--rerun"]) == 0
    assert fitted == ["mlp", "mlp"]
    duplicates = build_screening_report("baseline").duplicate_runs
    assert dict(zip(duplicates["configuration_key"], duplicates["successful_run_count"])) == {
        "baseline:mlp:all_71:unweighted": 2,
        "baseline:mlp:all_71:balanced": 2,
    }
    fitted.clear()

    _, validation = baseline_exports
    frame = pd.read_parquet(validation)
    frame.loc[0, "Flow Duration"] += 1
    frame.to_parquet(validation, index=False)
    write_partition_manifest(model_partition_paths())
    assert workflows.baseline_main(filters) == 0
    assert fitted == ["dummy", "mlp", "mlp"]


@pytest.mark.parametrize("round_name, schedule, expected", [
    ("baseline", "scheduled", 11), ("tree", "not scheduled", 0),
])
def test_report_recognizes_local_revised_exports_before_the_first_run(
    baseline_exports, capsys, round_name, schedule, expected,
):
    contract = load_baseline_contract()
    version = contract.dataset_version
    report = build_screening_report(round_name, dataset_version=version)
    coverage = report.coverage.iloc[0]
    assert (coverage["schedule"], coverage["completed_configurations"],
            coverage["expected_configurations"]) == (schedule, 0, expected)
    assert workflows.show_results_main(["--round", round_name, "--dataset-version", version]) == 0
    output = capsys.readouterr().out
    assert f"'dataset_version': '{version}'" in output
    (csv_path,) = Path("ml/reports/generated").glob(f"{round_name}_leaderboard_*.csv")
    assert str(csv_path.name) in output
    assert pd.read_csv(csv_path).empty


def test_python_and_cli_default_to_the_same_verified_baseline(
    baseline_exports, tracking_project, monkeypatch,
):
    from ids_ml.experiment_specs import ROUND_EXPERIMENTS
    from ids_ml.tracking import setup_mlflow_experiment

    local = load_baseline_contract()
    stored = DatasetContract(dataset_sha256="stored", fit_fingerprint="stored-fit")
    setup_mlflow_experiment(ROUND_EXPERIMENTS["baseline"])
    with mlflow.start_run(tags={
        **stored.comparison_fields(), "configuration_key": "baseline:dummy:all_71:unweighted",
    }) as run:
        mlflow.log_metric("macro_f1", 0.75)
    loader = Mock(wraps=load_baseline_contract)
    monkeypatch.setattr(reporting, "load_baseline_contract", loader)
    print_report = Mock(wraps=workflows._print_report)
    monkeypatch.setattr(workflows, "_print_report", print_report)

    python_report = build_screening_report("baseline", project_root=tracking_project)
    loader.assert_called_once_with(tracking_project)
    assert python_report.contract == local.comparison_fields()
    coverage = python_report.coverage.iloc[0]
    assert (coverage["completed_configurations"], coverage["expected_configurations"]) == (0, 11)
    assert python_report.leaderboard.empty

    loader.reset_mock()
    assert workflows.show_results_main(["--round", "baseline"]) == 0
    loader.assert_called_once_with(None)
    cli_report = print_report.call_args.args[0]
    assert cli_report.contract == python_report.contract
    pd.testing.assert_frame_equal(cli_report.coverage, python_report.coverage)
    pd.testing.assert_frame_equal(cli_report.leaderboard, python_report.leaderboard)

    loader.reset_mock()
    explicit_report = build_screening_report("baseline", dataset_version=stored.dataset_version)
    assert workflows.show_results_main([
        "--round", "baseline", "--dataset-version", stored.dataset_version,
    ]) == 0
    assert explicit_report.leaderboard["run_id"].tolist() == [run.info.run_id]
    pd.testing.assert_frame_equal(print_report.call_args.args[0].leaderboard, explicit_report.leaderboard)
    assert build_screening_report("baseline", contract=stored.comparison_fields()).contract == (
        stored.comparison_fields()
    )
    assert build_screening_report(["baseline", "tree"]).contract == stored.comparison_fields()
    loader.assert_not_called()


def test_revised_baseline_times_only_existing_validation_and_single_flow_calls(
    baseline_exports, monkeypatch,
):
    from ids_ml.experiment_specs import ROUND_EXPERIMENTS, specs_for_round
    from ids_ml.tracking import setup_mlflow_experiment

    data = load_baseline_data()
    timing = evaluation.make_timing_inputs(
        data.X_validation, validation_export_fingerprint=data.contract.validation_fingerprint,
    )
    assert timing.batch_rows is None
    spec = specs_for_round("baseline")[0]
    setup_mlflow_experiment(ROUND_EXPERIMENTS["baseline"])
    now = 0.0
    calls = []
    fits = []
    artifact_context = {}
    calculate = screening.calculate_metrics_and_diagnostics

    def fit(X, y):
        fits.append(len(X))
        return screening.FitDetails()

    def predict(X):
        nonlocal now
        calls.append(len(X))
        if X is data.X_validation:
            now += 3.0
        else:
            slowest_call = 1 + evaluation.LATENCY_WARMUP_RUNS + len(timing.single_rows)
            now += 1.25 if len(calls) == slowest_call else 0.25
        return np.full(len(X), "BENIGN")

    def score(*args):
        nonlocal now
        now += 9.0  # Scoring must not be part of validation throughput.
        return calculate(*args)

    monkeypatch.setattr(evaluation, "perf_counter", lambda: now)
    monkeypatch.setattr(screening, "perf_counter", lambda: now)
    monkeypatch.setattr(screening, "calculate_metrics_and_diagnostics", score)
    monkeypatch.setattr(
        screening, "log_evaluation_artifacts", lambda *args: artifact_context.update(args[-1]),
    )
    adapter = SimpleNamespace(
        metadata=screening.AdapterMetadata("synthetic", "1", "none", "string", "one_hot", "none", "float64"),
        transformed_feature_count=73,
        parameters=dict, fit=fit, predict=predict, fitted_context=dict,
        log_diagnostics=lambda *_: None, cleanup=lambda: None,
    )
    result = screening.run_validation_experiment(spec, data, timing, lambda: adapter)
    recorded = mlflow.get_run(result["run_id"]).data.metrics
    warmups = evaluation.LATENCY_WARMUP_RUNS
    rows = len(data.X_validation)
    assert fits == [len(data.X_fit)]
    assert calls == [rows] + [1] * (warmups + rows)
    assert recorded["throughput_flows_per_second"] == rows / (rows * 0.25 + 1.0)
    assert recorded["validation_batch_throughput_flows_per_second"] == rows / 3.0
    assert "validation_prediction_seconds" not in recorded
    assert recorded["latency_p50_ms"] == 250.0
    assert recorded["latency_p95_ms"] == pytest.approx(550.0)
    assert artifact_context["evaluation_rows"] == rows
    assert artifact_context["single_flow_timing"] == {
        "method": "cpu_one_flow_per_call", "warmup_calls": warmups, "timed_flows": rows,
    }


def test_two_mlp_runs_and_fresh_group_proof(baseline_exports, tracking_project, monkeypatch, capsys):
    from ids_ml.experiment_specs import ROUND_EXPERIMENTS, expected_configuration_keys
    from ids_ml.tracking import setup_mlflow_experiment

    setup_mlflow_experiment(ROUND_EXPERIMENTS["baseline"])
    old_contract = {
        "dataset_version": "sha256:historical",
        "fit_split_fingerprint": EXPECTED_BASELINE_FIT_FINGERPRINT,
        "evaluation_split_fingerprint": EXPECTED_BASELINE_VALIDATION_FINGERPRINT,
        "timing_input_fingerprint": EXPECTED_BASELINE_TIMING_FINGERPRINT,
    }
    for key in expected_configuration_keys("baseline", historical_baseline=True):
        with mlflow.start_run(tags={**old_contract, "configuration_key": key}):
            mlflow.log_metric("macro_f1", 0.99)
    assert build_screening_report("baseline").leaderboard.empty
    historical = build_screening_report("baseline", dataset_version="sha256:historical")
    assert historical.coverage.iloc[0]["completed_configurations"] == 21
    # Test the full tracked path but use a tiny network and one epoch.
    build_adapter = baseline_models.build_adapter
    monkeypatch.setattr(
        baseline_models, "build_adapter",
        lambda spec, feature_sets, **kw: build_adapter(spec, feature_sets, smoke=True),
    )
    assert workflows.baseline_main(["--models", "mlp"]) == 0
    report = build_screening_report(["baseline"], project_root=tracking_project)
    assert len(report.leaderboard) == 2
    assert set(zip(report.leaderboard.source_feature_count,
                   report.leaderboard.transformed_feature_count)) == {(71, 73)}
    assert list(display_leaderboard(report)) == [
        "Macro F1", "Macro Precision", "Macro Recall", "FPR (%)",
        "Binary Attack Recall (%)", "p50 Latency (ms)", "p95 Latency (ms)",
        "Throughput (flows/s)", "Training Time (s)", "Peak RAM (MiB)",
    ]
    existing_csvs = {path.resolve() for path in Path("ml/reports/generated").glob("*.csv")}
    capsys.readouterr()
    assert workflows.show_results_main(["--round", "baseline"]) == 0
    csv_path = Path(next(
        line.removeprefix("Saved leaderboard: ")
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("Saved leaderboard: ")
    ))
    assert csv_path.resolve() not in existing_csvs
    exported = pd.read_csv(csv_path, index_col=0)
    pd.testing.assert_frame_equal(exported, display_leaderboard(report))
    matched = report.matching_runs
    assert matched["run_group_id"].nunique() == 1
    assert matched["experiment_fingerprint"].nunique() == 2
    assert len(matched) == 2
    client = mlflow.MlflowClient()
    split_pairs = set()
    for run_id in report.leaderboard["run_id"]:
        run = client.get_run(run_id)
        assert run.info.status == "FINISHED"
        assert run.info.run_name in {"screening_mlp_balanced", "screening_mlp_unweighted"}
        assert run.data.tags["mlflow.source.name"] == "ids-run-baselines"
        assert run.data.metrics["peak_training_ram_mib"] > 0
        assert "peak_training_vram_mib" not in run.data.metrics
        assert "best_epoch" in run.data.metrics
        assert "selected_epochs" not in run.data.metrics
        assert "test_split_fingerprint" not in run.data.tags
        artifacts = {item.path for item in client.list_artifacts(run_id)}
        assert "environment.json" in artifacts
        assert {item.path for item in client.list_artifacts(run_id, "evaluation")} >= {
            "evaluation/per_class_report.csv", "evaluation/confusion_matrix_raw.csv",
            "evaluation/confusion_matrix_row_normalized.csv",
        }
        context = client.download_artifacts(run_id, "evaluation/run_context.json")
        metadata = json.loads(Path(context).read_text(encoding="utf-8"))
        split_pairs.add((
            metadata["inner_training_fingerprint"], metadata["inner_stopping_fingerprint"]
        ))
        assert metadata["inner_training_rows"] + metadata["inner_stopping_rows"] == 450
    assert len(split_pairs) == 1
    assert report.leaderboard["peak_training_ram_mib"].gt(0).all()

    # A normal invocation skips these two, but a broken explicit rerun
    # must not pass based on the previous successful records.
    assert workflows.baseline_main(["--models", "mlp"]) == 0
    monkeypatch.setattr(
        workflows, "run_validation_experiment", lambda *args, **kwargs: {"macro_f1": 0.0}
    )
    assert workflows.baseline_main(["--models", "mlp", "--rerun"]) != 0


@pytest.mark.parametrize("model", ["mlp", "tabnet"])
def test_neural_run_persists_both_epoch_phases(tracking_project, model):
    """Use native training loops; on CPU-only CI this still tests both phases."""
    import torch
    from ids_ml.experiment_specs import specs_for_round
    from ids_ml.neural.experiments import build_adapter
    from ids_ml.screening import run_validation_experiment, ValidationPartition
    from ids_ml.tracking import setup_mlflow_experiment

    rng = np.random.default_rng(81)
    y = pd.Series(np.repeat(LABEL_ORDER, 20))
    X = pd.DataFrame({"Protocol": rng.choice([0, 6, 17], len(y)), "Bytes": rng.random(len(y))})
    xv = X.sample(30, random_state=42).reset_index(drop=True)
    xv.index += 1000
    yv = pd.Series(LABEL_ORDER * 2, index=xv.index)
    spec = next(
        s for s in specs_for_round("neural")
        if (s.model_key, s.feature_set, s.weighting_mode) == (model, "all_71", "balanced")
    )
    data = ExperimentData(X, xv, pd.DataFrame(), y, yv, pd.Series(dtype=object),
                          list(X), {"all_71": list(X)}, DatasetContract("synthetic"))
    prior_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        setup_mlflow_experiment("synthetic-neural", tracking_project)
        result = run_validation_experiment(
            spec, data, None, lambda: build_adapter(spec, data.feature_sets, smoke=True),
            partition=ValidationPartition(X, y, xv, yv, 42, "smoke"),
        )
        client = mlflow.MlflowClient()
        run_id = result["run_id"]
        detail = client.get_run(run_id).data
        for metric in ("training_loss", "inner_validation_macro_f1", "epoch_duration_seconds",
                       "refit_training_loss", "refit_epoch_duration_seconds"):
            history = client.get_metric_history(run_id, metric)
            assert [v.step for v in history] == [1]
            assert np.isfinite(history[0].value)
        assert detail.metrics["peak_training_ram_mib"] > 0
        assert detail.tags["mlflow.source.name"] == "ids-run-neural"
        if torch.cuda.is_available():
            assert detail.tags["training_device"] == "cuda"
            assert detail.metrics["peak_training_vram_mib"] > 0
        assert detail.tags["inference_device"] == "cpu"
        assert set(p.path for p in client.list_artifacts(run_id, "training")) >= {
            "training/epoch_selection_history.csv", "training/final_refit_history.csv"
        }
    finally:
        torch.set_num_threads(prior_threads)
