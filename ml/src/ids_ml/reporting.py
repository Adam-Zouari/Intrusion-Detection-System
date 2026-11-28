"""Programmatic MLflow queries and comparison tables for screening runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import mlflow
import numpy as np
import pandas as pd

from .data import (
    COMPARISON_CONTRACT_FIELDS,
    EXPECTED_BASELINE_FIT_FINGERPRINT,
    find_project_root,
    load_baseline_contract,
)
from .evaluation import VALIDATION_BATCH_THROUGHPUT
from .experiment_specs import (
    ROUND_EXPERIMENTS,
    expected_configuration_keys,
    make_configuration_key,
    validate_round_filter,
)
from .telemetry import RESOURCE_METRIC_NAMES
from .tracking import configure_tracking
CONTRACT_COLUMNS = list(COMPARISON_CONTRACT_FIELDS)
SCREENING_METRICS = {
    "macro_f1": "Macro F1",
    "macro_precision": "Macro Precision",
    "macro_recall": "Macro Recall",
    "benign_false_positive_rate": "FPR (%)",
    "binary_attack_recall": "Binary Attack Recall (%)",
    "latency_p50_ms": "p50 Latency (ms)",
    "latency_p95_ms": "p95 Latency (ms)",
    "throughput_flows_per_second": "Throughput (flows/s)",
    "training_time_seconds": "Training Time (s)",
    "peak_training_ram_mib": "Peak RAM (MiB)",
    "peak_training_vram_mib": "Peak VRAM (MiB)",
}
RECORDED_METRICS = (
    *dict.fromkeys((*SCREENING_METRICS, *RESOURCE_METRIC_NAMES)),
    "accuracy_reference",
    "latency_p99_ms",
    VALIDATION_BATCH_THROUGHPUT,
)
LEADERBOARD_COLUMNS = [
    "screening_round",
    "experiment_name",
    "run_id",
    "run_name",
    "model_key",
    "model_family",
    "weighting_mode",
    "feature_set",
    "source_feature_count",
    "transformed_feature_count",
    *RECORDED_METRICS,
    "best_epoch",
    "selected_epochs",
    "training_device",
    "start_time",
    "configuration_key",
    "experiment_fingerprint",
]


@dataclass
class ScreeningReport:
    selected_rounds: tuple[str, ...]
    contract: dict[str, str]
    available_contracts: pd.DataFrame
    matching_runs: pd.DataFrame
    leaderboard: pd.DataFrame
    coverage: pd.DataFrame
    failed_runs: pd.DataFrame
    running_runs: pd.DataFrame
    duplicate_runs: pd.DataFrame
    contract_notice: str | None = None
    expected_fingerprints: dict[str, str | None] | None = None


class BaselineReportVerificationError(ValueError):
    """Local exports could not identify the default baseline benchmark."""


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    if name in frame:
        return frame[name]
    return pd.Series(index=frame.index, dtype=object)


def _coalesce(frame: pd.DataFrame, *names: str) -> pd.Series:
    result = pd.Series(index=frame.index, dtype=object)
    for name in names:
        candidate = _column(frame, name)
        missing = result.isna()
        result.loc[missing] = candidate.loc[missing]
    return result


def normalize_runs(raw_runs: pd.DataFrame) -> pd.DataFrame:
    if raw_runs.empty:
        return pd.DataFrame(
            columns=[
                *LEADERBOARD_COLUMNS,
                *CONTRACT_COLUMNS,
                "status",
                "evaluation_stage",
                "run_group_id",
            ]
        )

    normalized = pd.DataFrame(index=raw_runs.index)
    passthrough = [
        "run_id",
        "experiment_id",
        "status",
        "start_time",
        "end_time",
        "artifact_uri",
    ]
    for name in passthrough:
        normalized[name] = _column(raw_runs, name)
    normalized["experiment_name"] = _column(raw_runs, "experiment_name")
    round_by_experiment = {
        experiment_name: round_name
        for round_name, experiment_name in ROUND_EXPERIMENTS.items()
    }
    normalized["screening_round"] = _coalesce(
        raw_runs, "tags.screening_round"
    ).fillna(normalized["experiment_name"].map(round_by_experiment))
    normalized["run_name"] = _coalesce(raw_runs, "tags.mlflow.runName")
    normalized["model_key"] = _coalesce(
        raw_runs, "tags.model_key", "params.model_key"
    )
    normalized["model_family"] = _coalesce(raw_runs, "tags.model_family")
    normalized["weighting_mode"] = _coalesce(
        raw_runs, "tags.weighting_mode", "params.weighting_mode"
    )
    normalized["feature_set"] = _coalesce(
        raw_runs, "tags.feature_set", "params.feature_set"
    )
    normalized["source_feature_count"] = pd.to_numeric(
        _coalesce(raw_runs, "tags.source_feature_count", "params.source_feature_count"),
        errors="coerce",
    )
    normalized["transformed_feature_count"] = pd.to_numeric(
        _coalesce(
            raw_runs,
            "tags.transformed_feature_count",
            "tags.expected_transformed_feature_count",
            "params.transformed_feature_count",
            "params.expected_transformed_feature_count",
        ),
        errors="coerce",
    )
    normalized["training_device"] = _coalesce(raw_runs, "tags.training_device")
    normalized["evaluation_stage"] = _coalesce(raw_runs, "tags.evaluation_stage")
    normalized["run_group_id"] = _coalesce(raw_runs, "tags.run_group_id")
    normalized["experiment_fingerprint"] = _coalesce(raw_runs, "tags.experiment_fingerprint")

    for name in CONTRACT_COLUMNS:
        normalized[name] = _coalesce(raw_runs, f"tags.{name}")
    for name in RECORDED_METRICS:
        normalized[name] = pd.to_numeric(_column(raw_runs, f"metrics.{name}"), errors="coerce")
    normalized["best_epoch"] = pd.to_numeric(
        _coalesce(raw_runs, "metrics.best_epoch", "metrics.selected_epochs"), errors="coerce"
    )
    # Retain the old internal column for consumers of historical reports.
    normalized["selected_epochs"] = normalized["best_epoch"]

    tagged_key = _coalesce(raw_runs, "tags.configuration_key")
    computed_key = pd.Series(index=normalized.index, dtype=object)
    required = ["screening_round", "model_key", "feature_set", "weighting_mode"]
    complete = normalized[required].notna().all(axis=1)
    computed_key.loc[complete] = normalized.loc[complete, required].apply(
        lambda row: make_configuration_key(
            str(row["screening_round"]),
            str(row["model_key"]),
            str(row["feature_set"]),
            str(row["weighting_mode"]),
        ),
        axis=1,
    )
    normalized["configuration_key"] = tagged_key.fillna(computed_key)
    return normalized.reset_index(drop=True)


def query_screening_runs(
    round_filter: Iterable[str] | str | None = None,
    project_root: Path | None = None,
) -> pd.DataFrame:
    rounds = validate_round_filter(round_filter)
    configure_tracking(project_root)
    experiments = []
    for round_name in rounds:
        experiment = mlflow.get_experiment_by_name(ROUND_EXPERIMENTS[round_name])
        if experiment is not None:
            experiments.append(experiment)
    if not experiments:
        return normalize_runs(pd.DataFrame())
    raw_runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id for experiment in experiments],
        output_format="pandas",
    )
    experiment_name_by_id = {
        str(experiment.experiment_id): experiment.name for experiment in experiments
    }
    raw_runs["experiment_name"] = raw_runs["experiment_id"].astype(str).map(
        experiment_name_by_id
    )
    return normalize_runs(raw_runs)


def filter_to_contract(
    runs: pd.DataFrame, contract: dict[str, str]
) -> pd.DataFrame:
    matching = runs.copy()
    for column, value in contract.items():
        matching = matching.loc[matching[column] == value]
    return matching.copy()


def successful_run_mask(runs: pd.DataFrame) -> pd.Series:
    return (
        runs["status"].eq("FINISHED")
        & runs["macro_f1"].between(0, 1)
        & runs["configuration_key"].notna()
    )


def successful_experiment_fingerprints(runs: pd.DataFrame) -> set[str]:
    """Keep every successful recipe, not just the latest run of each configuration."""
    return set(
        runs.loc[successful_run_mask(runs), "experiment_fingerprint"].dropna()
    )


def summarize_contracts(runs: pd.DataFrame) -> pd.DataFrame:
    """Rank contracts by successful coverage, including those with only failed attempts."""
    fields = runs[CONTRACT_COLUMNS].apply(lambda column: column.astype("string").str.strip())
    attempts = runs.loc[(fields.notna() & fields.ne("")).all(axis=1)]
    if attempts.empty:
        return pd.DataFrame(
            columns=CONTRACT_COLUMNS
            + ["successful_configurations", "successful_runs", "latest_run"]
        )
    successful = successful_run_mask(attempts)
    summary = (
        attempts.assign(
            _successful=successful,
            _scored_configuration=attempts["configuration_key"].where(successful),
        )
        .groupby(CONTRACT_COLUMNS, dropna=False)
        .agg(
            successful_configurations=("_scored_configuration", "nunique"),
            successful_runs=("_successful", "sum"),
            latest_run=("start_time", "max"),
        )
        .reset_index()
        .sort_values(
            ["successful_configurations", "latest_run"],
            ascending=[False, False],
        )
        .reset_index(drop=True)
    )
    return summary


def latest_successful_runs(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Show the latest run per configuration; count repeats of the same recipe."""
    successful = runs.loc[successful_run_mask(runs)].sort_values("start_time", ascending=False)
    counts = successful.groupby(
        ["configuration_key", "experiment_fingerprint"], dropna=False
    ).size()
    duplicates = (
        counts.loc[counts > 1]
        .rename("successful_run_count")
        .reset_index()
    )
    latest = successful.drop_duplicates("configuration_key", keep="first")
    return latest, duplicates


def build_screening_report(
    round_filter: Iterable[str] | str | None = None,
    project_root: Path | None = None,
    contract: dict[str, str] | None = None,
    dataset_version: str | None = None,
    *,
    expected_fingerprints: dict[str, str | None] | None = None,
) -> ScreeningReport:
    """Report compatible runs; default baseline requests use verified local exports when present."""
    if contract is not None and dataset_version is not None:
        raise ValueError("Supply either contract or dataset_version, not both.")
    if contract is not None and any(
        not (contract.get(column) or "").strip() for column in CONTRACT_COLUMNS
    ):
        raise ValueError("A comparison contract must specify all four dataset, split, and timing fingerprints.")
    selected_rounds = validate_round_filter(round_filter)
    if selected_rounds == ("baseline",) and contract is None and dataset_version is None:
        try:
            contract = load_baseline_contract(project_root).comparison_fields()
        except FileNotFoundError:
            # Without local exports, look for stored revised baseline runs.
            pass
        except (OSError, ValueError) as error:
            raise BaselineReportVerificationError(str(error)) from error

    # A dataset version may only have records in a round the caller did not select.
    query_rounds = None if dataset_version is not None else selected_rounds
    runs = query_screening_runs(query_rounds, project_root)
    round_runs = runs.loc[runs["screening_round"].isin(selected_rounds)]
    revised_baseline_only = (
        selected_rounds == ("baseline",) and contract is None and dataset_version is None
    )
    candidates = round_runs
    if dataset_version is not None:
        candidates = runs.loc[runs["dataset_version"].eq(dataset_version)]
    elif revised_baseline_only:
        candidates = round_runs.loc[
            round_runs["fit_split_fingerprint"].ne(EXPECTED_BASELINE_FIT_FINGERPRINT)
        ]
    available_contracts = summarize_contracts(candidates)
    preferred_contracts = available_contracts
    if dataset_version is not None and not available_contracts.empty:
        requested = candidates.loc[candidates["screening_round"].isin(selected_rounds)]
        requested_contracts = summarize_contracts(requested)
        if not requested_contracts.empty:
            preferred_contracts = requested_contracts
    contract_notice = None
    if contract is not None:
        selected_contract = contract
    elif not preferred_contracts.empty:
        reference = preferred_contracts.iloc[0]
        selected_contract = {column: str(reference[column]) for column in CONTRACT_COLUMNS}
    else:
        selected_contract = {}
        if dataset_version is not None:
            # The exported baseline may be known before it has any MLflow runs.
            try:
                local = load_baseline_contract(project_root)
            except (OSError, ValueError):
                local = None
            if local is not None and local.dataset_version == dataset_version:
                selected_contract = local.comparison_fields()
            elif candidates.empty:
                contract_notice = f"No stored results match dataset version {dataset_version}."
    if revised_baseline_only:
        available_contracts = summarize_contracts(round_runs)
        if not selected_contract and candidates.empty and not available_contracts.empty:
            historical_version = available_contracts.iloc[0]["dataset_version"]
            contract_notice = (
                "No revised baseline results were found. To view the historical benchmark:\n"
                f'  ids-show-results --round baseline --dataset-version "{historical_version}"'
            )
    if not selected_contract and contract_notice is None:
        contract_notice = "No complete comparison contract found; runs cannot be ranked together."
    matching = (
        filter_to_contract(round_runs, selected_contract)
        if selected_contract else round_runs.iloc[:0]
    )
    if expected_fingerprints is not None:
        expected_recipe = matching["configuration_key"].map(expected_fingerprints)
        matching = matching.loc[
            expected_recipe.notna() & matching["experiment_fingerprint"].eq(expected_recipe)
        ].copy()
    latest, duplicates = latest_successful_runs(matching)
    fit_fingerprint = selected_contract.get("fit_split_fingerprint")
    historical = fit_fingerprint == EXPECTED_BASELINE_FIT_FINGERPRINT
    revised = fit_fingerprint is not None and not historical
    leaderboard = latest.sort_values("macro_f1", ascending=False).reset_index(drop=True)
    available_columns = [column for column in LEADERBOARD_COLUMNS if column in leaderboard]
    leaderboard = leaderboard[available_columns]
    if revised:
        # Older revised runs used the same key for dedicated batch timing.
        # Only the new procedure also records the validation pass's throughput.
        leaderboard["throughput_flows_per_second"] = leaderboard[
            "throughput_flows_per_second"
        ].where(leaderboard[VALIDATION_BATCH_THROUGHPUT].notna())
    leaderboard.insert(0, "rank", np.arange(1, len(leaderboard) + 1))

    failed_runs = matching.loc[matching["status"].isin(["FAILED", "KILLED"])].copy()
    running_runs = matching.loc[matching["status"].eq("RUNNING")].copy()
    coverage_records = []
    for round_name in selected_rounds:
        scheduled = bool(selected_contract) and (not revised or round_name == "baseline")
        schedule = "scheduled" if scheduled else "not scheduled" if selected_contract else "unknown"
        expected = (
            expected_configuration_keys(round_name, historical_baseline=historical)
            if scheduled else set()
        )
        if expected_fingerprints is not None:
            expected.intersection_update(expected_fingerprints)
        completed = set(
            leaderboard.loc[
                leaderboard["screening_round"].eq(round_name), "configuration_key"
            ].dropna()
        )
        failed_count = int(failed_runs["screening_round"].eq(round_name).sum())
        duplicate_count = (
            duplicates.loc[
                duplicates["configuration_key"].str.startswith(f"{round_name}:"),
                "configuration_key",
            ].nunique()
            if not duplicates.empty else 0
        )
        missing = sorted(expected - completed)
        coverage_records.append(
            {
                "screening_round": round_name,
                "schedule": schedule,
                "expected_configurations": len(expected),
                "completed_configurations": len(completed & expected),
                "missing_configurations": len(missing),
                "failed_runs": failed_count,
                "running_runs": int(running_runs["screening_round"].eq(round_name).sum()),
                "duplicated_configurations": duplicate_count,
                "missing_configuration_keys": "; ".join(missing),
            }
        )
    coverage = pd.DataFrame(coverage_records)
    return ScreeningReport(
        selected_rounds=selected_rounds,
        contract=selected_contract,
        available_contracts=available_contracts,
        matching_runs=matching,
        leaderboard=leaderboard,
        coverage=coverage,
        failed_runs=failed_runs,
        running_runs=running_runs,
        duplicate_runs=duplicates,
        contract_notice=contract_notice,
        expected_fingerprints=expected_fingerprints,
    )


def best_per_family(leaderboard: pd.DataFrame) -> pd.DataFrame:
    if leaderboard.empty:
        return leaderboard.copy()
    ranked = leaderboard.sort_values("macro_f1", ascending=False)
    return ranked.drop_duplicates(
        ["screening_round", "model_family"], keep="first"
    ).reset_index(drop=True)


def download_csv_artifact(run_id: str, artifact_path: str) -> pd.DataFrame:
    local_path = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path=artifact_path
    )
    return pd.read_csv(local_path)


def save_leaderboard(
    report: ScreeningReport,
    filename: str | None = None,
    project_root: Path | None = None,
) -> Path:
    root = project_root or find_project_root()
    output_directory = root / "ml" / "reports" / "generated"
    output_directory.mkdir(parents=True, exist_ok=True)
    if filename is None:
        name = "_".join(report.selected_rounds)
        contract_id = "unresolved"
        if report.contract:
            payload = json.dumps(report.contract, sort_keys=True).encode("utf-8")
            contract_id = hashlib.sha256(payload).hexdigest()[:16]
        recipe_suffix = ""
        if report.expected_fingerprints is not None:
            payload = json.dumps(report.expected_fingerprints, sort_keys=True).encode("utf-8")
            recipe_suffix = f"_{hashlib.sha256(payload).hexdigest()[:16]}"
        filename = f"{name}_leaderboard_{contract_id}{recipe_suffix}.csv"
    output_path = output_directory / filename
    display_leaderboard(report).to_csv(output_path)
    return output_path


def display_leaderboard(report: ScreeningReport) -> pd.DataFrame:
    """Present the same ordered metrics in terminal and CSV reports."""
    runs = report.leaderboard
    output = runs.reindex(columns=list(SCREENING_METRICS)).copy()
    for column in ("benign_false_positive_rate", "binary_attack_recall"):
        output[column] *= 100
    if report.selected_rounds == ("baseline",) or (
        not runs.empty and runs["training_device"].eq("cpu").all()
    ):
        output = output.drop(columns="peak_training_vram_mib")
    names = runs["run_name"].fillna(runs["run_id"])
    headers = SCREENING_METRICS
    fit_fingerprint = report.contract.get("fit_split_fingerprint")
    if fit_fingerprint == EXPECTED_BASELINE_FIT_FINGERPRINT:
        headers = {**headers, "throughput_flows_per_second": "Batch Throughput (flows/s)"}
    return output.rename(columns=headers).set_axis(names.rename("Run name"))
