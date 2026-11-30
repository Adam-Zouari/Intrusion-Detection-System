"""Command-line workflows for reproducible screening and result inspection."""

from __future__ import annotations

import argparse
import gc
import importlib
import traceback
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from .data import (
    PartitionFingerprintMismatch,
    baseline_feature_sets,
    class_preserving_sample,
    load_baseline_contract,
    load_baseline_data,
    load_dataset_contract,
    load_experiment_data,
)
from .evaluation import make_baseline_timing_inputs, make_timing_inputs
from .reporting import (
    BaselineReportVerificationError,
    ScreeningReport,
    build_screening_report,
    display_leaderboard,
    filter_to_contract,
    latest_successful_runs,
    query_screening_runs,
    save_leaderboard,
    successful_configuration_fingerprints,
    successful_run_mask,
)
from .screening import BaselineRun, run_validation_experiment, smoke_fit_adapter
from .experiment_specs import (
    ROUND_EXPERIMENTS,
    WEIGHTING_MODES,
    ExperimentSpec,
    baseline_configuration_slot,
    model_keys_for_round,
    round_definition,
    specs_for_round,
)
from .tracking import baseline_environment, refresh_training_provenance, setup_mlflow_experiment


def _parser(round_name: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Run CIC-IDS-2017 {round_name} screening."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=model_keys_for_round(round_name),
        help="Run only the selected model families.",
    )
    parser.add_argument(
        "--feature-sets",
        nargs="+",
        choices=sorted({spec.feature_set for spec in specs_for_round(round_name)}),
        help="Run only the selected source feature schemas.",
    )
    parser.add_argument(
        "--weighting-modes",
        nargs="+",
        choices=WEIGHTING_MODES,
        help="Run only the selected weighting modes.",
    )
    parser.add_argument(
        "--smoke" if round_name == "baseline" else "--smoke-only",
        dest="smoke_only",
        action="store_true",
        help="Smoke-fit selected configurations or model families, then exit without full training.",
    )
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="Run configurations even when matching successful MLflow runs exist.",
    )
    return parser


def _filter_specs(
    specs: Sequence[ExperimentSpec], args: argparse.Namespace
) -> list[ExperimentSpec]:
    selected = [
        spec
        for spec in specs
        if (args.models is None or spec.model_key in args.models)
        and (args.feature_sets is None or spec.feature_set in args.feature_sets)
        and (
            args.weighting_modes is None
            or spec.weighting_mode in args.weighting_modes
        )
    ]
    if not selected:
        raise ValueError("The supplied filters select no valid configurations.")
    return selected


def partition_specs_for_execution(
    specs: Sequence[ExperimentSpec],
    completed_keys: set[str],
    rerun: bool,
    *,
    slot_for: Callable[[ExperimentSpec], str] = lambda spec: spec.configuration_key,
) -> tuple[list[tuple[str, ExperimentSpec]], list[str]]:
    requested_by_key = {slot_for(spec): spec for spec in specs}
    if rerun:
        return list(requested_by_key.items()), []
    pending = [
        item for item in requested_by_key.items() if item[0] not in completed_keys
    ]
    skipped = [key for key in requested_by_key if key in completed_keys]
    return pending, skipped


def _preferred_smoke_specs(
    specs: Sequence[ExperimentSpec],
) -> list[ExperimentSpec]:
    selected = []
    for model_key in dict.fromkeys(spec.model_key for spec in specs):
        candidates = [spec for spec in specs if spec.model_key == model_key]
        candidates.sort(
            key=lambda spec: (
                spec.feature_set != "all_71",
                spec.weighting_mode != "balanced",
            )
        )
        selected.append(candidates[0])
    return selected


def _print_plan(specs: Sequence[ExperimentSpec]) -> None:
    print("\nRequested configurations:")
    print(pd.DataFrame([asdict(spec) for spec in specs]).to_string(index=False))


def _print_report(report: ScreeningReport, output_path: Path | None = None) -> None:
    if report.contract_notice:
        print(f"\n{report.contract_notice}")
    else:
        print(f"\nSelected data/split contract: {report.contract}")
    if report.performance_notice:
        print(f"\n{report.performance_notice}")
    count = len(report.available_contracts)
    if count > 1:
        versions = report.available_contracts["dataset_version"].nunique()
        if versions == 1:
            notice = f"{count} comparison contracts share this dataset version."
            if report.contract:
                rounds = ", ".join(report.selected_rounds)
                notice += f" Showing the contract selected for: {rounds}."
            print(notice)
        else:
            print(f"{count} comparison contracts span {versions} dataset versions. "
                  "Use --dataset-version to filter by dataset version.")
    print("\nExperiment coverage:")
    coverage_columns = [
        column
        for column in report.coverage.columns
        if column != "missing_configuration_keys"
    ]
    print(report.coverage[coverage_columns].to_string(index=False))
    if report.expected_fingerprints is None:
        print("\nLatest successful configurations ranked by Macro F1:")
    else:
        print("\nRequested baseline recipes ranked by Macro F1:")
    if report.leaderboard.empty:
        print("No matching successful runs were found.")
    else:
        print(display_leaderboard(report).to_string(na_rep=""))
    if output_path is not None:
        print(f"\nSaved leaderboard: {output_path}")


def _round_main(round_name: str, argv: Sequence[str] | None = None) -> int:
    args = _parser(round_name).parse_args(argv)
    specs = _filter_specs(specs_for_round(round_name), args)
    _print_plan(specs)

    definition = round_definition(round_name)
    baseline = round_name == "baseline"

    def slot_for(spec: ExperimentSpec) -> str:
        return (
            baseline_configuration_slot(spec.model_key, spec.weighting_mode)
            if baseline else spec.configuration_key
        )

    load_contract = load_baseline_contract if baseline else load_dataset_contract
    load_data = load_baseline_data if baseline else load_experiment_data
    contract = load_contract()
    comparison_contract = contract.comparison_fields()
    baseline_adapters = {}
    fingerprints: dict[str, str | None] = {}
    failures: list[tuple[str, str]] = []
    refresh_training_provenance()
    if baseline and not args.smoke_only:
        build_adapter = importlib.import_module(definition.implementation_module).build_adapter
        environment = baseline_environment()
        for spec in specs:
            key = slot_for(spec)
            try:
                adapter = build_adapter(spec, baseline_feature_sets())
                fingerprints[key] = adapter.configuration_fingerprint(contract, environment)
                baseline_adapters[key] = adapter
            except Exception as error:
                fingerprints[key] = None
                message = f"Setup failed: {type(error).__name__}: {error}"
                failures.append((key, message))
                print(f"FAILED: {key}: {message}")
    completed_keys = set()
    if not args.smoke_only:
        setup_mlflow_experiment(definition.experiment_name)
        existing = query_screening_runs([round_name])
        if baseline:
            completed = successful_configuration_fingerprints(
                filter_to_contract(existing, comparison_contract)
            )
            completed_keys = {
                key for key, value in fingerprints.items() if (key, value) in completed
            }
        else:
            latest_existing, _ = latest_successful_runs(
                filter_to_contract(existing, comparison_contract)
            )
            completed_keys = set(latest_existing["configuration_key"].dropna())
    failed_setup_keys = {key for key, _ in failures}
    runnable = [spec for spec in specs if slot_for(spec) not in failed_setup_keys]
    pending, skipped = partition_specs_for_execution(
        runnable, completed_keys, args.rerun, slot_for=slot_for,
    )
    requested_fits = len(pending) + len(failures)

    def current_report() -> ScreeningReport:
        return build_screening_report(
            [round_name],
            contract=comparison_contract,
            expected_fingerprints=fingerprints if baseline else None,
        )

    print(f"\nAlready completed and skipped: {len(skipped)}")
    for key in skipped:
        print(f"  {key}")
    print(f"Configurations to execute: {len(pending)}")

    if not args.smoke_only and not pending:
        report = current_report()
        output_path = save_leaderboard(report)
        _print_report(report, output_path)
        if failures:
            print(f"Run group completed: 0/{requested_fits} requested fits.")
        return int(bool(failures))

    if not baseline or args.smoke_only:
        build_adapter = importlib.import_module(definition.implementation_module).build_adapter
    data = load_data(contract=contract)
    smoke_targets = specs if args.smoke_only else [spec for _, spec in pending]
    X_smoke, y_smoke = class_preserving_sample(
        data.X_fit, data.y_fit, maximum_rows_per_class=100
    )

    def smoke_fit(spec: ExperimentSpec) -> None:
        smoke_fit_adapter(
            lambda: build_adapter(spec, data.feature_sets, smoke=True),
            X_smoke,
            y_smoke,
        )
        print(f"Passed: {slot_for(spec)}")

    if args.smoke_only or not baseline:
        print("\nSmoke fitting:")
        smoke_failures = 0
        for spec in smoke_targets if baseline else _preferred_smoke_specs(smoke_targets):
            try:
                smoke_fit(spec)
            except Exception as error:
                if not baseline:
                    raise
                smoke_failures += 1
                print(f"FAILED: {slot_for(spec)}: {type(error).__name__}: {error}")
        if args.smoke_only:
            if baseline:
                print(f"Smoke checks passed: {len(smoke_targets) - smoke_failures}/{len(smoke_targets)}.")
            print("Smoke-only validation completed; no MLflow runs were created.")
            return int(smoke_failures > 0)
        del X_smoke, y_smoke
        gc.collect()

    timing_inputs = (make_baseline_timing_inputs if baseline else make_timing_inputs)(data.X_validation)
    run_group_id = uuid.uuid4().hex
    print(f"Run group: {run_group_id}")
    for run_number, (key, spec) in enumerate(pending, start=1):
        print(f"\n[{run_number}/{len(pending)}] {key}")
        run_tags = {"configuration_key": key, "run_group_id": run_group_id}
        adapter_factory = lambda: build_adapter(spec, data.feature_sets)
        baseline_run = None
        try:
            if baseline:
                try:
                    smoke_fit(spec)
                except Exception as error:
                    raise RuntimeError(f"Smoke check failed: {error}") from error
                fingerprint = fingerprints[key]
                assert fingerprint is not None
                baseline_run = BaselineRun(run_group_id, fingerprint, environment)
                run_tags = None
                adapter_factory = lambda: baseline_adapters.pop(key)
            result = run_validation_experiment(
                spec,
                data,
                timing_inputs,
                adapter_factory,
                extra_tags=run_tags,
                baseline_run=baseline_run,
            )
            print(f"Macro F1: {result['macro_f1']:.6f}")
        except Exception as error:  # independent configurations must keep running
            message = f"{type(error).__name__}: {error}"
            failures.append((key, message))
            print(f"FAILED: {message}")
            traceback.print_exc()

    report = current_report()
    output_path = save_leaderboard(report)
    _print_report(report, output_path)
    current_runs = report.matching_runs
    successful_counts = current_runs.loc[
        current_runs["run_group_id"].eq(run_group_id) & successful_run_mask(current_runs),
        "configuration_key",
    ].value_counts()
    incomplete = [key for key, _ in pending if successful_counts.get(key, 0) != 1]
    print(
        f"Run group completed: {len(pending) - len(incomplete)}/{requested_fits} "
        "requested fits (historical results not counted)."
    )
    if failures:
        print("\nFailures in this invocation:")
        for key, message in failures:
            print(f"  {key}: {message}")
    if incomplete:
        print("\nExpected exactly one successful run in this group for each configuration:")
        for key in incomplete:
            print(f"  {key}: found {successful_counts.get(key, 0)}")
    return 1 if failures or incomplete else 0


def baseline_main(argv: Sequence[str] | None = None) -> int:
    return _round_main("baseline", argv)


def tree_main(argv: Sequence[str] | None = None) -> int:
    return _round_main("tree", argv)


def neural_main(argv: Sequence[str] | None = None) -> int:
    return _round_main("neural", argv)


def show_results_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Show the latest CIC-IDS-2017 screening results from MLflow."
    )
    parser.add_argument(
        "--round",
        nargs="+",
        choices=list(ROUND_EXPERIMENTS),
        dest="rounds",
        help="One or more experiment rounds; omit to include all rounds.",
    )
    parser.add_argument(
        "--dataset-version",
        help="Restrict automatic contract selection to one dataset version.",
    )
    args = parser.parse_args(argv)
    try:
        report = build_screening_report(args.rounds, dataset_version=args.dataset_version)
    except BaselineReportVerificationError as error:
        mismatch = error.__cause__
        if isinstance(mismatch, PartitionFingerprintMismatch):
            notice = (
                f"{mismatch.filename} does not match its manifest fingerprint, so no results "
                "were selected automatically."
            )
            training_note = (
                "\nRerun Notebook 2 to regenerate verified exports for training, "
                "not to view stored results.\n"
            )
        else:
            notice = f"{error}\nNo results were selected automatically."
            training_note = ""
        parser.exit(
            1,
            f"{notice} Stored MLflow scores are unchanged.\n\n"
            "To view a known benchmark, specify its recorded dataset version:\n"
            '  ids-show-results --round baseline --dataset-version "sha256:<recorded hash>"\n'
            f"{training_note}",
        )
    output_path = save_leaderboard(report)
    _print_report(report, output_path)
    return 0
