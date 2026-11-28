from __future__ import annotations

import json
import subprocess
import sys
from argparse import Namespace
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

from ids_ml import baseline_models, epoch_logging
from ids_ml.data import (
    EXPECTED_BASELINE_FIT_FINGERPRINT,
    LABEL_ORDER,
    PARTITION_MANIFEST,
    balanced_sample_weights,
    baseline_export_paths,
    encode_labels,
    load_baseline_contract,
    make_inner_split,
    transformed_feature_count,
    write_partition_manifest,
)
from ids_ml.evaluation import calculate_metrics_and_diagnostics
from ids_ml.experiment_specs import (
    expected_configuration_keys,
    specs_for_round,
    validate_round_filter,
)
from ids_ml.reporting import (
    BaselineReportVerificationError,
    build_screening_report,
    display_leaderboard,
    filter_to_contract,
    latest_successful_runs,
    normalize_runs,
    summarize_contracts,
)
from ids_ml.screening import smoke_fit_adapter
from ids_ml.screening_workflows import (
    _filter_specs,
    _print_report,
    baseline_main,
    neural_main,
    partition_specs_for_execution,
    show_results_main,
    tree_main,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def test_experiment_matrices_are_complete_and_unique() -> None:
    matrices = {
        round_name: specs_for_round(round_name)
        for round_name in ["baseline", "tree", "neural"]
    }
    expected_counts = {"baseline": 11, "tree": 12, "neural": 16}
    for round_name, specs in matrices.items():
        keys = {spec.configuration_key for spec in specs}
        assert len(specs) == expected_counts[round_name]
        assert len(keys) == len(specs)
        assert keys == expected_configuration_keys(round_name)
    baseline = matrices["baseline"]
    assert {spec.feature_set for spec in baseline} == {"all_71"}
    modes = {spec.model_key: set() for spec in baseline}
    for spec in baseline:
        modes[spec.model_key].add(spec.weighting_mode)
    assert modes.pop("dummy") == {"unweighted"}
    assert len(modes) == 5 and all(mode == {"balanced", "unweighted"} for mode in modes.values())
    assert len(expected_configuration_keys("baseline", historical_baseline=True)) == 21


def test_screening_diagnostics_distinguish_false_alarms_from_wrong_attack_names() -> None:
    true = pd.Series(["BENIGN", "BENIGN", "Bot", "Bot", "DDoS", "DDoS"])
    predicted = np.array(["BENIGN", "DDoS", "Bot", "DDoS", "BENIGN", "DDoS"])
    metrics, _, _, _ = calculate_metrics_and_diagnostics(true, predicted)
    assert metrics["macro_f1"] == pytest.approx((0.5 + 2 / 3 + 0.4) / 15)
    assert metrics["macro_precision"] == pytest.approx((0.5 + 1 + 1 / 3) / 15)
    assert metrics["macro_recall"] == pytest.approx(1.5 / 15)
    assert metrics["benign_false_positive_rate"] == 0.5
    assert metrics["binary_attack_recall"] == 0.75


@pytest.mark.parametrize("predictions, message", [
    (["BENIGN"], "one prediction per flow"),
    ([["BENIGN"], ["Bot"], ["DDoS"]], "one prediction per flow"),
    (["BENIGN", "Bot", "UNKNOWN"], "Unknown predicted label"),
])
def test_smoke_and_evaluation_reject_invalid_predictions(predictions, message):
    inputs = pd.DataFrame({"Protocol": [0, 6, 17]})
    labels = pd.Series(["BENIGN", "Bot", "DDoS"])
    output = np.array(predictions)
    adapter = SimpleNamespace(
        fit=lambda *_: None, predict=lambda _: output, cleanup=lambda: None
    )
    with pytest.raises(ValueError, match=message):
        smoke_fit_adapter(lambda: adapter, inputs, labels)
    with pytest.raises(ValueError, match=message):
        calculate_metrics_and_diagnostics(labels, output)


def test_protocol_contract_produces_expected_transformed_counts() -> None:
    assert transformed_feature_count(71, "one_hot") == 73
    assert transformed_feature_count(64, "one_hot") == 66
    assert transformed_feature_count(71, "embedding") == 71
    assert transformed_feature_count(64, "embedding") == 64

    neural_modes = {
        spec.model_key: spec.protocol_mode
        for spec in specs_for_round("neural")
    }
    assert neural_modes == {
        "mlp": "one_hot",
        "resnet": "one_hot",
        "ft_transformer": "embedding",
        "tabnet": "embedding",
    }


@pytest.mark.parametrize("mode", ["unweighted", "balanced"])
def test_baseline_mlp_uses_fixed_holdout_and_refits_fresh(mode, monkeypatch):
    spec = next(
        s for s in specs_for_round("baseline")
        if s.model_key == "mlp" and s.weighting_mode == mode
    )
    rng = np.random.default_rng(42)
    labels = [LABEL_ORDER[0]] * 120 + LABEL_ORDER[1:] * 20
    y = pd.Series(labels, index=np.arange(4_000, 4_000 + len(labels)))
    X = pd.DataFrame(
        {"Duration": rng.random(len(y)), "Protocol": rng.choice([6, 17], len(y))},
        index=y.index,
    )
    split = make_inner_split(y)
    inner_train = y.iloc[split.training_positions]
    inner_stop = y.iloc[split.stopping_positions]
    adapter = baseline_models.build_adapter(spec, {spec.feature_set: list(X)})
    adapter.pipeline.named_steps["classifier"].set_params(
        hidden_layer_sizes=(8,), batch_size=32, learning_rate_init=1e-12
    )
    assert adapter.parameters()["early_stopping_metric"] == "inner_validation_macro_f1"

    logged = []
    monkeypatch.setattr(epoch_logging.mlflow, "active_run", lambda: True)
    monkeypatch.setattr(
        epoch_logging.mlflow,
        "log_metrics",
        lambda values, step, synchronous: logged.append((step, values)),
    )
    fitted_scaler_rows = []
    original_scaler_fit = baseline_models.StandardScaler.fit

    def check_scaler_fit(self, X, *args, **kwargs):
        fitted_scaler_rows.append(X.index.tolist())
        return original_scaler_fit(self, X, *args, **kwargs)

    monkeypatch.setattr(baseline_models.StandardScaler, "fit", check_scaler_fit)
    calls = []
    original_partial_fit = baseline_models.MLPClassifier.partial_fit

    def check_partial_fit(self, X, y_encoded, classes=None, sample_weight=None):
        assert self.early_stopping is False
        assert isinstance(self.random_state, np.random.RandomState)
        first = not hasattr(self, "coefs_")
        if first:
            np.testing.assert_array_equal(classes, np.arange(len(LABEL_ORDER)))
        else:
            assert classes is None
        fitting_labels = inner_train if len(X) == len(inner_train) else y
        np.testing.assert_array_equal(y_encoded, encode_labels(fitting_labels))
        if mode == "balanced":
            np.testing.assert_allclose(sample_weight, balanced_sample_weights(fitting_labels))
        else:
            assert sample_weight is None
        before = self.random_state.get_state()
        result = original_partial_fit(
            self, X, y_encoded, classes=classes, sample_weight=sample_weight
        )
        after = self.random_state.get_state()
        assert before[2] != after[2] or not np.array_equal(before[1], after[1])
        calls.append((self, first, len(X)))
        return result

    monkeypatch.setattr(baseline_models.MLPClassifier, "partial_fit", check_partial_fit)
    expected = []

    def check_score(y_true, y_pred, **kwargs):
        np.testing.assert_array_equal(y_true, encode_labels(inner_stop))
        assert "sample_weight" not in kwargs
        score = f1_score(y_true, y_pred, **kwargs)
        expected.append(score)
        return score

    monkeypatch.setattr(epoch_logging, "f1_score", check_score)
    summary = adapter.fit(X, y).metrics
    assert fitted_scaler_rows == [inner_train.index.tolist(), y.index.tolist()]
    selection_model = calls[0][0]
    refit_model = adapter.pipeline.named_steps["classifier"]
    assert selection_model is not refit_model
    assert selection_model.random_state is not refit_model.random_state
    assert calls == (
        [(selection_model, i == 0, len(inner_train)) for i in range(len(expected))]
        + [(refit_model, i == 0, len(y)) for i in range(int(summary["best_epoch"]))]
    )
    assert selection_model.t_ == len(inner_train) * len(expected)
    assert refit_model.t_ == len(y) * summary["best_epoch"]
    assert 1 < len(expected) < selection_model.max_iter
    selection = logged[: len(expected)]
    refit = logged[len(expected):]
    assert [step for step, _ in selection] == list(range(1, len(expected) + 1))
    assert [metric["inner_validation_macro_f1"] for _, metric in selection] == pytest.approx(
        expected
    )
    assert all(metric["epoch_duration_seconds"] >= 0 for _, metric in selection)
    assert [metric["refit_training_loss"] for _, metric in refit] == pytest.approx(
        refit_model.loss_curve_
    )
    assert all(
        set(metric) == {"refit_training_loss", "refit_epoch_duration_seconds"}
        for _, metric in refit
    )
    assert summary["best_epoch"] == np.argmax(expected) + 1
    assert summary["epochs_trained"] == len(expected)
    assert summary["best_inner_validation_macro_f1"] == pytest.approx(max(expected))


def test_baseline_mlp_complete_fits_are_reproducible() -> None:
    spec = next(s for s in specs_for_round("baseline") if s.model_key == "mlp")
    rng = np.random.default_rng(42)
    y = pd.Series(np.repeat(LABEL_ORDER, 20))
    X = pd.DataFrame(
        {"Duration": rng.random(len(y)), "Protocol": rng.choice([0, 6, 17], len(y))}
    )
    model_runs = []
    for _ in range(2):
        adapter = baseline_models.build_adapter(
            spec, {spec.feature_set: list(X)}, smoke=True
        )
        adapter.pipeline.named_steps["classifier"].set_params(max_iter=3)
        adapter.fit(X, y)
        model_runs.append(adapter)

    first, second = model_runs
    np.testing.assert_array_equal(first.predict(X), second.predict(X))
    np.testing.assert_allclose(
        first.fit_result.selection_history["training_loss"],
        second.fit_result.selection_history["training_loss"],
        rtol=0,
        atol=0,
    )
    assert first.fit_result.selected_epochs == second.fit_result.selected_epochs


def test_baseline_mlp_rejects_inner_holdout_with_missing_classes() -> None:
    spec = next(s for s in specs_for_round("baseline") if s.model_key == "mlp")
    y = pd.Series([LABEL_ORDER[0]] * 120 + LABEL_ORDER[1:] * 6)
    X = pd.DataFrame({"Duration": np.arange(len(y)), "Protocol": np.ones(len(y))})
    adapter = baseline_models.build_adapter(
        spec, {spec.feature_set: list(X)}, smoke=True
    )
    with pytest.raises(AssertionError, match="inner stopping is missing labels"):
        adapter.fit(X, y)


def test_round_filter_supports_every_nonempty_combination() -> None:
    rounds = ["baseline", "tree", "neural"]
    for size in range(1, len(rounds) + 1):
        for selected in combinations(rounds, size):
            assert validate_round_filter(list(selected)) == selected
    assert validate_round_filter(None) == tuple(rounds)
    assert validate_round_filter("tree") == ("tree",)


@pytest.mark.parametrize(
    "invalid_filter, message",
    [
        ([], "cannot be empty"),
        (["tree", "tree"], "duplicate"),
        (["unknown"], "Unknown experiment rounds"),
    ],
)
def test_round_filter_rejects_invalid_values(invalid_filter, message) -> None:
    with pytest.raises(ValueError, match=message):
        validate_round_filter(invalid_filter)


def test_model_feature_and_weighting_filters() -> None:
    args = Namespace(
        models=["xgboost"],
        feature_sets=["reduced_64"],
        weighting_modes=["balanced"],
    )
    selected = _filter_specs(specs_for_round("tree"), args)
    assert len(selected) == 1
    assert selected[0].model_key == "xgboost"
    assert selected[0].feature_set == "reduced_64"
    assert selected[0].weighting_mode == "balanced"


def test_completed_configurations_are_skipped_unless_rerun() -> None:
    specs = specs_for_round("tree")[:2]
    completed_key = specs[0].configuration_key
    pending, skipped = partition_specs_for_execution(
        specs, {completed_key}, rerun=False
    )
    assert [key for key, _ in pending] == [specs[1].configuration_key]
    assert skipped == [completed_key]

    rerun_pending, rerun_skipped = partition_specs_for_execution(
        specs, {completed_key}, rerun=True
    )
    assert len(rerun_pending) == 2
    assert rerun_skipped == []


def test_legacy_run_normalization_and_latest_deduplication() -> None:
    raw = pd.DataFrame(
        {
            "run_id": ["old", "new", "failed"],
            "experiment_id": ["1", "1", "1"],
            "experiment_name": [
                "cicids2017-multiclass-baselines",
                "cicids2017-multiclass-baselines",
                "cicids2017-multiclass-baselines",
            ],
            "status": ["FINISHED", "FINISHED", "FAILED"],
            "start_time": pd.to_datetime(
                ["2026-01-01", "2026-01-02", "2026-01-03"], utc=True
            ),
            "tags.model_family": ["SGDClassifier"] * 3,
            "tags.weighting_mode": ["balanced"] * 3,
            "tags.feature_set": ["all_71"] * 3,
            "params.model_key": ["sgd"] * 3,
            "tags.dataset_version": ["sha256:test"] * 3,
            "tags.fit_split_fingerprint": ["fit"] * 3,
            "tags.evaluation_split_fingerprint": ["validation"] * 3,
            "tags.timing_input_fingerprint": ["timing"] * 3,
            "metrics.macro_f1": [0.0, 1.0, 0.9],
        }
    )
    invalid_scores = raw.loc[[2] * 5].assign(
        status="FINISHED",
        run_id=["missing", "infinite", "negative-infinite", "negative", "above-one"],
        **{"metrics.macro_f1": [np.nan, np.inf, -np.inf, -0.1, 1.01]},
    )
    normalized = normalize_runs(pd.concat([raw, invalid_scores], ignore_index=True))
    assert set(normalized["screening_round"]) == {"baseline"}
    assert set(normalized["model_key"]) == {"sgd"}
    assert set(normalized["configuration_key"]) == {
        "baseline:sgd:all_71:balanced"
    }

    contract = {
        "dataset_version": "sha256:test",
        "fit_split_fingerprint": "fit",
        "evaluation_split_fingerprint": "validation",
        "timing_input_fingerprint": "timing",
    }
    matching = filter_to_contract(normalized, contract)
    latest, duplicates = latest_successful_runs(matching)
    assert latest.iloc[0]["run_id"] == "new"
    assert duplicates.iloc[0]["successful_run_count"] == 2


def test_contracts_are_ranked_by_coverage_before_recency() -> None:
    runs = pd.DataFrame(
        {
            "run_id": ["old-1", "old-2", "new-1"],
            "status": ["FINISHED"] * 3,
            "macro_f1": [0.8, 0.9, 0.95],
            "configuration_key": ["tree:a", "tree:b", "tree:a"],
            "dataset_version": ["sha256:complete"] * 2 + ["sha256:new"],
            "fit_split_fingerprint": ["fit"] * 3,
            "evaluation_split_fingerprint": ["validation"] * 3,
            "timing_input_fingerprint": ["timing"] * 3,
            "start_time": pd.to_datetime(
                ["2026-01-01", "2026-01-01", "2026-02-01"], utc=True
            ),
        }
    )
    summary = summarize_contracts(runs)
    assert summary.iloc[0]["dataset_version"] == "sha256:complete"
    assert summary.iloc[0]["successful_configurations"] == 2


@pytest.fixture
def screening_report_records(monkeypatch):
    def record(run_id, status, revised):
        return {
            "run_id": run_id,
            "status": status,
            "start_time": pd.Timestamp("2026-01-02" if revised else "2026-01-01"),
            "tags.screening_round": "baseline",
            "tags.configuration_key": "baseline:dummy:all_71:unweighted",
            "tags.dataset_version": "sha256:revised" if revised else "sha256:historical",
            "tags.fit_split_fingerprint": "revised-fit" if revised else EXPECTED_BASELINE_FIT_FINGERPRINT,
            "tags.evaluation_split_fingerprint": "validation",
            "tags.timing_input_fingerprint": "timing",
            # Even if a failed run logged a score, it must not be ranked or skipped.
            "metrics.macro_f1": 0.9,
        }

    records = [record("historical", "FINISHED", False)]
    records.append(record("revised-failed", "FAILED", True))

    def query(round_filter, project_root):
        return normalize_runs(pd.DataFrame([
            run for run in records
            if round_filter is None or run["tags.screening_round"] in round_filter
        ]))

    def missing_exports(project_root):
        raise FileNotFoundError("No local exports in this fixture")

    monkeypatch.setattr("ids_ml.reporting.query_screening_runs", query)
    monkeypatch.setattr(
        "ids_ml.reporting.load_baseline_contract", missing_exports,
    )
    return records


@pytest.mark.parametrize("dataset_version", [None, "sha256:revised"])
def test_reports_keep_failed_only_contracts_visible(screening_report_records, dataset_version):
    report = build_screening_report(["baseline"], dataset_version=dataset_version)
    assert report.contract["dataset_version"] == "sha256:revised"
    assert report.failed_runs["run_id"].tolist() == ["revised-failed"]
    assert report.coverage.iloc[0]["failed_runs"] == 1
    assert report.leaderboard.empty
    assert latest_successful_runs(report.matching_runs)[0].empty


def test_revised_coverage_does_not_expect_later_rounds(screening_report_records):
    rounds = ["baseline", "tree", "neural"]
    revised = build_screening_report(rounds, dataset_version="sha256:revised")
    coverage = revised.coverage.set_index("screening_round")
    assert coverage["schedule"].to_dict() == {
        "baseline": "scheduled", "tree": "not scheduled", "neural": "not scheduled",
    }
    assert coverage["expected_configurations"].tolist() == [11, 0, 0]
    assert coverage["missing_configurations"].tolist() == [11, 0, 0]

    historical = build_screening_report(rounds, dataset_version="sha256:historical")
    assert historical.coverage["schedule"].eq("scheduled").all()
    assert historical.coverage["expected_configurations"].tolist() == [21, 12, 16]
    assert historical.leaderboard["run_id"].tolist() == ["historical"]


def test_unverifiable_runs_are_not_ranked_together(screening_report_records, tmp_path):
    from ids_ml.reporting import save_leaderboard

    old, revised = screening_report_records
    old.pop("tags.timing_input_fingerprint")
    revised.update({"status": "FINISHED", "tags.timing_input_fingerprint": " "})
    report = build_screening_report(["baseline", "tree"])
    assert report.contract == {}
    assert "No complete comparison contract" in report.contract_notice
    assert report.leaderboard.empty
    assert pd.read_csv(save_leaderboard(report, project_root=tmp_path)).empty


def test_tree_only_query_resolves_revised_version_outside_tree_records(screening_report_records):
    report = build_screening_report(["tree"], dataset_version="sha256:revised")
    assert report.contract["dataset_version"] == "sha256:revised"
    assert report.matching_runs.empty
    coverage = report.coverage.iloc[0]
    assert coverage["schedule"] == "not scheduled"
    assert coverage["missing_configurations"] == 0


@pytest.mark.parametrize("tree_status", ["FINISHED", "FAILED"])
def test_explicit_dataset_prefers_a_contract_from_the_selected_round(screening_report_records, tree_status, capsys):
    old = screening_report_records[0]
    screening_report_records.extend([
        {**old, "run_id": "another-baseline", "tags.configuration_key": "baseline:sgd:all_71:balanced"},
        {
            **old, "run_id": "tree-only", "status": tree_status,
            "tags.screening_round": "tree",
            "tags.configuration_key": "tree:xgboost:all_71:balanced",
            "tags.timing_input_fingerprint": "tree-timing",
        },
    ])
    report = build_screening_report(["tree"], dataset_version="sha256:historical")
    assert report.contract["timing_input_fingerprint"] == "tree-timing"
    assert len(report.available_contracts) == 2
    assert report.matching_runs["run_id"].tolist() == ["tree-only"]
    assert len(report.leaderboard) == (tree_status == "FINISHED")
    assert len(report.failed_runs) == (tree_status == "FAILED")
    _print_report(report)
    output = capsys.readouterr().out
    assert "2 comparison contracts share this dataset version." in output
    assert "Showing the contract selected for: tree." in output
    assert "--dataset-version" not in output


def test_cli_suggests_dataset_filter_only_for_different_versions(screening_report_records, capsys):
    _print_report(build_screening_report(["baseline", "tree"]))
    output = capsys.readouterr().out
    assert "2 comparison contracts span 2 dataset versions." in output
    assert "--dataset-version to filter by dataset version" in output


def test_leaderboard_exports_do_not_overwrite_other_contracts(screening_report_records, tmp_path):
    from ids_ml.reporting import save_leaderboard

    old = screening_report_records[0]
    screening_report_records.append({
        **old, "run_id": "historical-tree", "tags.screening_round": "tree",
        "tags.configuration_key": "tree:xgboost:all_71:balanced",
    })
    historical = build_screening_report(["tree"], dataset_version="sha256:historical")
    revised = build_screening_report(["tree"], dataset_version="sha256:revised")
    other_timing = build_screening_report(
        ["tree"], contract={**historical.contract, "timing_input_fingerprint": "other-timing"},
    )
    paths = [
        save_leaderboard(report, project_root=tmp_path)
        for report in (historical, revised, other_timing)
    ]
    assert len(set(paths)) == 3
    assert len(pd.read_csv(paths[0])) == 1
    assert all(pd.read_csv(path).empty for path in paths[1:])
    assert save_leaderboard(historical, project_root=tmp_path) == paths[0]


@pytest.mark.parametrize("local_state", ["missing", "malformed", "incomplete", "mismatched"])
def test_unknown_version_is_not_reported_as_missing_work(
    screening_report_records, monkeypatch, tmp_path, local_state
):
    monkeypatch.setattr("ids_ml.reporting.load_baseline_contract", load_baseline_contract)
    train, validation = baseline_export_paths(tmp_path)
    train.parent.mkdir(parents=True)
    train.write_bytes(b"original train export")
    validation.write_bytes(b"validation export")
    if local_state == "malformed":
        train.with_name("partition_manifest.json").write_text("{", encoding="utf-8")
    elif local_state == "incomplete":
        write_partition_manifest({"train": train})
    elif local_state == "mismatched":
        write_partition_manifest({"train": train, "validation": validation})
        train.write_bytes(b"changed train export")

    known = build_screening_report(
        ["baseline"], project_root=tmp_path, dataset_version="sha256:historical"
    )
    assert known.leaderboard["run_id"].tolist() == ["historical"]
    report = build_screening_report(
        ["baseline"], project_root=tmp_path, dataset_version="sha256:unknown"
    )
    assert report.contract_notice == "No stored results match dataset version sha256:unknown."
    assert report.leaderboard.empty
    assert report.coverage.iloc[0]["schedule"] == "unknown"
    assert report.coverage.iloc[0]["missing_configurations"] == 0


def test_default_baseline_report_points_to_historical_version(
    screening_report_records, monkeypatch, tmp_path, capsys,
):
    screening_report_records.pop()  # Only the historical baseline has stored results.
    screening_report_records.append({
        **screening_report_records[0],
        "run_id": "historical-other-timing",
        "tags.timing_input_fingerprint": "other-timing",
    })
    (tmp_path / "ml").mkdir()
    (tmp_path / "pyproject.toml").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("ids_ml.reporting.load_baseline_contract", load_baseline_contract)
    assert show_results_main(["--round", "baseline"]) == 0
    output = capsys.readouterr().out
    assert "No revised baseline results were found." in output
    assert 'ids-show-results --round baseline --dataset-version "sha256:historical"' in output
    assert "No complete comparison contract" not in output
    assert "No matching successful runs were found." in output
    assert "2 comparison contracts share this dataset version." in output
    assert "Showing the contract selected for:" not in output


@pytest.mark.parametrize("local_state, expected_error", [
    ("malformed", "Invalid partition_manifest.json."),
    ("incomplete", "partition_manifest.json: expected validation entry"),
    ("mismatched", "cicids2017_train.parquet does not match its manifest fingerprint"),
])
def test_default_baseline_cli_rejects_unverified_exports(
    monkeypatch, tmp_path, capsys, local_state, expected_error,
):
    train, validation = baseline_export_paths(tmp_path)
    train.parent.mkdir(parents=True)
    train.write_bytes(b"original train export")
    validation.write_bytes(b"validation export")
    if local_state == "malformed":
        train.with_name(PARTITION_MANIFEST).write_text("{", encoding="utf-8")
    elif local_state == "incomplete":
        write_partition_manifest({"train": train})
    else:
        write_partition_manifest({"train": train, "validation": validation})
        train.write_bytes(b"changed train export")
    (tmp_path / "pyproject.toml").touch()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "ids_ml.reporting.query_screening_runs",
        lambda *args: pytest.fail("Invalid exports must not query stored results automatically."),
    )

    with pytest.raises(BaselineReportVerificationError) as invalid:
        build_screening_report("baseline", project_root=tmp_path)
    assert "partition_manifest.json" in str(invalid.value)

    with pytest.raises(SystemExit) as stopped:
        show_results_main(["--round", "baseline"])
    assert stopped.value.code == 1
    message = capsys.readouterr().err
    assert expected_error in message
    assert "no results were selected automatically" in message.lower()
    assert "Stored MLflow scores are unchanged." in message
    assert 'ids-show-results --round baseline --dataset-version "sha256:<recorded hash>"' in message


def test_reporting_import_preserves_notebook_plotting_backend():
    subprocess.run(
        [sys.executable, "-c", (
            "import matplotlib.pyplot as plt\n"
            "plt.switch_backend('module://matplotlib_inline.backend_inline')\n"
            "before = plt.get_backend()\n"
            "import ids_ml.reporting\n"
            "assert plt.get_backend() == before, (before, plt.get_backend())\n"
        )],
        check=True,
        timeout=30,
    )


def test_leaderboard_does_not_mix_single_flow_and_batch_throughput(screening_report_records):
    historical, revised = screening_report_records
    historical["metrics.throughput_flows_per_second"] = 10_000.0
    revised.update({
        "run_id": "revised-with-old-timing",
        "status": "FINISHED",
        "metrics.throughput_flows_per_second": 9_000.0,
    })
    screening_report_records.append({
        **revised,
        "run_id": "revised-with-new-timing",
        "tags.configuration_key": "baseline:sgd:all_71:unweighted",
        "metrics.throughput_flows_per_second": 100.0,
        "metrics.validation_batch_throughput_flows_per_second": 11_000.0,
    })
    revised_report = build_screening_report("baseline")
    key = "throughput_flows_per_second"
    leaderboard = revised_report.leaderboard.set_index("run_id")
    assert leaderboard.loc["revised-with-new-timing", key] == 100.0
    assert pd.isna(leaderboard.loc["revised-with-old-timing", key])
    assert revised_report.matching_runs.set_index("run_id").loc["revised-with-old-timing", key] == 9_000.0
    revised_view = display_leaderboard(revised_report)
    assert revised_view.loc["revised-with-new-timing", "Throughput (flows/s)"] == 100.0
    assert pd.isna(revised_view.loc["revised-with-old-timing", "Throughput (flows/s)"])
    assert [column for column in revised_view if "Throughput" in column] == ["Throughput (flows/s)"]
    historical_report = build_screening_report("baseline", dataset_version="sha256:historical")
    assert historical_report.leaderboard.set_index("run_id").loc["historical", key] == 10_000.0
    historical_view = display_leaderboard(historical_report)
    assert historical_view.loc["historical", "Batch Throughput (flows/s)"] == 10_000.0


def test_running_attempts_are_separate_from_failed_or_interrupted(screening_report_records):
    failed = screening_report_records[-1]
    for status in ("RUNNING", "KILLED", "SCHEDULED"):
        screening_report_records.append({**failed, "run_id": status.lower(), "status": status})

    report = build_screening_report(["baseline"], dataset_version="sha256:revised")
    assert report.running_runs["run_id"].tolist() == ["running"]
    assert set(report.failed_runs["run_id"]) == {"revised-failed", "killed"}
    coverage = report.coverage.iloc[0]
    assert coverage["running_runs"] == 1
    assert coverage["failed_runs"] == 2
    assert report.leaderboard.empty


def test_multiclass_metric_calculation_is_exact_for_perfect_predictions() -> None:
    y_true = np.asarray(LABEL_ORDER, dtype=object)
    metrics, report, raw_matrix, normalized_matrix = (
        calculate_metrics_and_diagnostics(y_true, y_true.copy())
    )
    assert metrics == {
        "macro_f1": 1.0,
        "macro_precision": 1.0,
        "macro_recall": 1.0,
        "accuracy_reference": 1.0,
        "benign_false_positive_rate": 0.0,
        "binary_attack_recall": 1.0,
    }
    assert (report[["precision", "recall", "f1"]] == 1.0).all().all()
    assert np.array_equal(raw_matrix, np.eye(len(LABEL_ORDER), dtype=int))
    assert np.allclose(normalized_matrix.sum(axis=1), 1.0)


def test_comparison_notebook_is_read_only_and_compiles() -> None:
    notebook_path = (
        PROJECT_ROOT
        / "ml"
        / "notebooks"
        / "03_model_screening_analysis.ipynb"
    )
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    cell_ids = [cell["id"] for cell in notebook["cells"]]
    assert len(cell_ids) == len(set(cell_ids))
    code = "\n".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    compile(code, str(notebook_path), "exec")
    assert ".fit(" not in code
    assert ".predict(" not in code
    assert "run_tree_experiment" not in code
    assert "run_neural_experiment" not in code
    assert "run_baseline_experiment" not in code
    assert "X_test" not in code


def test_pyproject_exposes_the_expected_commands() -> None:
    configuration = tomllib.loads(
        (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    assert configuration["project"]["scripts"] == {
        "ids-run-baselines": "ids_ml.screening_workflows:baseline_main",
        "ids-run-trees": "ids_ml.screening_workflows:tree_main",
        "ids-run-neural": "ids_ml.screening_workflows:neural_main",
        "ids-show-results": "ids_ml.screening_workflows:show_results_main",
        "ids-tune-trees": "ids_ml.tree_tuning.cli:tuning_main",
        "ids-serve": "ids_backend.app:serve_main",
        "ids-generate-flows": "ids_tools.replay_flows:generator_main",
    }


@pytest.mark.parametrize(
    "command_main",
    [baseline_main, tree_main, neural_main, show_results_main],
)
def test_command_help_does_not_load_the_dataset(command_main) -> None:
    with pytest.raises(SystemExit) as exit_info:
        command_main(["--help"])
    assert exit_info.value.code == 0
