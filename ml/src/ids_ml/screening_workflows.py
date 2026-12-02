"""Command-line workflows for reproducible screening and result inspection."""

from __future__ import annotations

import argparse
import gc
import importlib
import re
import sys
import traceback
import uuid
import warnings
from collections.abc import Callable, Sequence
from dataclasses import asdict

import pandas as pd
from joblib import cpu_count
from sklearn.exceptions import ConvergenceWarning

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
    BASELINE_CONTRACT_COLUMN,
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


def _error_summary(error: Exception) -> str:
    # Database and estimator exceptions can append SQL, parameters or diagnostics.
    return next((s.strip() for s in str(error).splitlines() if s.strip()), type(error).__name__)


class _ConciseParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        self.exit(2, f"{self.prog}: {message}\nSee {self.prog} --help for usage.\n")


def _parser(round_name: str) -> argparse.ArgumentParser:
    baseline = round_name == "baseline"
    parser_type = _ConciseParser if baseline else argparse.ArgumentParser
    models = model_keys_for_round(round_name)
    parser = parser_type(
        description=("Run the 11 CIC-IDS-2017 baseline configurations, skipping matching successful runs."
                     if baseline else f"Run CIC-IDS-2017 {round_name} screening.")
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=models, metavar="MODEL" if baseline else None,
        help=f"Models: {', '.join(models)}." if baseline else "Run only the selected model families.",
    )
    if round_name != "baseline":
        parser.add_argument(
            "--feature-sets",
            nargs="+",
            choices=sorted({spec.feature_set for spec in specs_for_round(round_name)}),
            help="Run only the selected source feature schemas.",
        )
    else:
        parser.set_defaults(feature_sets=None)
    parser.add_argument(
        "--weighting-modes",
        nargs="+",
        choices=WEIGHTING_MODES,
        metavar="MODE" if baseline else None,
        help=f"Weighting: {', '.join(WEIGHTING_MODES)}." if baseline else "Run only the selected weighting modes.",
    )
    modes = parser.add_mutually_exclusive_group() if round_name == "baseline" else parser
    modes.add_argument(
        "--smoke" if round_name == "baseline" else "--smoke-only",
        dest="smoke_only",
        action="store_true",
        help=("Check each selection on a small training sample; no MLflow runs."
              if baseline else "Smoke-fit selected configurations or model families, then exit without full training."),
    )
    modes.add_argument(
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
    if specs[0].screening_round == "baseline":
        print(f"Selected configurations: {len(specs)}")
        table = pd.DataFrame([(s.model_key, s.weighting_mode) for s in specs], columns=["Model", "Weighting"])
        print(table.to_string(index=False))
        return
    print("\nRequested configurations:")
    print(pd.DataFrame([asdict(spec) for spec in specs]).to_string(index=False))


def _print_report(report: ScreeningReport, *, save: bool = False, list_versions: bool = True) -> None:
    version = report.contract.get(BASELINE_CONTRACT_COLUMN) or report.contract.get("dataset_version")
    if report.contract_notice:
        print(f"\n{report.contract_notice}")
    elif version:
        print(f"\nDataset version: {version.removeprefix('sha256:')}")
    if report.performance_notice:
        print(f"\n{report.performance_notice}")
    count = len(report.available_contracts)
    versions = {v.removeprefix("sha256:") for v in report.available_contracts["dataset_version"].dropna()}
    if version:
        versions.add(version.removeprefix("sha256:"))
    if len(versions) > 1:
        if list_versions:
            print("Available dataset versions (select one with --dataset-version):")
            for digest in sorted(versions):
                print(f"  {digest}")
    elif count > 1:
        notice = f"{count} comparison contracts share this dataset version."
        if report.contract:
            rounds = ", ".join(report.selected_rounds)
            notice += f" Showing the contract selected for: {rounds}."
        print(notice)
    if report.selected_rounds == ("baseline",) and report.contract:
        row = report.coverage.iloc[0]
        counts = [f"{row.completed_configurations}/{row.expected_configurations} completed"]
        for key, label in (("failed_runs", "failed runs"), ("running_runs", "running runs"),
                           ("duplicated_configurations", "configurations with repeats")):
            if row[key]:
                counts.append(f"{label}: {row[key]}")
        print(f"Baseline coverage: {', '.join(counts)}.")
    elif report.contract:
        print("\nExperiment coverage:")
        print(report.coverage.drop(columns="missing_configuration_keys").to_string(index=False))
    if report.leaderboard.empty:
        if save:
            print("No leaderboard saved: no scored configurations.")
        return
    if report.expected_fingerprints is None:
        print("\nLatest successful configurations ranked by Macro F1:")
    else:
        print("\nRequested baseline recipes ranked by Macro F1:")
    print(display_leaderboard(report).reset_index().to_string(index=False, na_rep=""))
    if save:
        print(f"\nSaved leaderboard: {save_leaderboard(report)}")


def _round_main(round_name: str, argv: Sequence[str] | None = None) -> int:
    parser = _parser(round_name)
    args = parser.parse_args(argv)
    matrix = specs_for_round(round_name)
    specs = _filter_specs(matrix, args)
    if not specs:
        if round_name == "baseline":
            choices = ", ".join(dict.fromkeys(s.weighting_mode for s in matrix if s.model_key in args.models))
            parser.error(f"No configurations match: {', '.join(args.models)} supports only {choices}.")
        raise ValueError("The supplied filters select no valid configurations.")

    definition = round_definition(round_name)
    baseline = round_name == "baseline"
    if not baseline:
        _print_plan(specs)

    def slot_for(spec: ExperimentSpec) -> str:
        return (
            baseline_configuration_slot(spec.model_key, spec.weighting_mode)
            if baseline else spec.configuration_key
        )

    load_contract = load_baseline_contract if baseline else load_dataset_contract
    load_data = load_baseline_data if baseline else load_experiment_data
    contract = load_contract()
    if baseline and not args.smoke_only:
        _print_plan(specs)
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
                message = f"Setup failed: {type(error).__name__}: {_error_summary(error)}"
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
    requested_runs = len(pending) + len(failures)

    def print_group_summary(completed: int) -> None:
        noun = "run" if requested_runs == 1 else "runs"
        print(f"Run group: {completed}/{requested_runs} {noun} completed.")

    def current_report() -> ScreeningReport:
        return build_screening_report(
            [round_name],
            contract=comparison_contract,
            expected_fingerprints=fingerprints if baseline else None,
        )

    if baseline:
        if skipped:
            print(f"Matching successful configurations skipped: {len(skipped)}.")
    else:
        print(f"\nAlready completed and skipped: {len(skipped)}")
        for key in skipped:
            print(f"  {key}")
        print(f"Configurations to execute: {len(pending)}")

    if not args.smoke_only and not pending:
        report = current_report()
        _print_report(report, save=True, list_versions=not baseline)
        if failures:
            print_group_summary(0)
        return int(bool(failures))

    if not baseline or args.smoke_only:
        build_adapter = importlib.import_module(definition.implementation_module).build_adapter
    data = load_data(contract=contract)
    smoke_targets = specs if args.smoke_only else [spec for _, spec in pending]
    if baseline and sys.platform == "win32" and any(s.model_key == "hist_gradient_boosting" for s in smoke_targets):
        # On Windows, joblib caches this probe but prints its internal stack on
        # the first failure if neither CIM nor WMIC can supply a core count.
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Could not find the number of physical cores", category=UserWarning)
            try:
                cpu_count(only_physical_cores=True)
            except UserWarning:
                print("Physical CPU core count unavailable; using the logical core count.", file=sys.stderr)
    X_smoke, y_smoke = class_preserving_sample(
        data.X_fit, data.y_fit, maximum_rows_per_class=100
    )

    def smoke_fit(spec: ExperimentSpec) -> None:
        with warnings.catch_warnings():
            if baseline and spec.model_key == "mlp":
                warnings.filterwarnings("ignore", message=r"Stochastic Optimizer: Maximum iterations \(1\) reached",
                                        category=ConvergenceWarning, module=r"sklearn\.neural_network\.")
            smoke_fit_adapter(
                lambda: build_adapter(spec, data.feature_sets, smoke=True), X_smoke, y_smoke,
            )
        if args.smoke_only or not baseline:
            print(f"{'Smoke check passed' if baseline else 'Passed'}: {slot_for(spec)}")

    if args.smoke_only or not baseline:
        print(f"Configurations to check: {len(smoke_targets)}" if baseline else "\nSmoke fitting:")
        smoke_failures = 0
        for spec in smoke_targets if baseline else _preferred_smoke_specs(smoke_targets):
            try:
                smoke_fit(spec)
            except Exception as error:
                if not baseline:
                    raise
                smoke_failures += 1
                print(f"FAILED: {slot_for(spec)}: {type(error).__name__}: {_error_summary(error)}")
        if args.smoke_only:
            if baseline:
                print(f"Smoke checks passed: {len(smoke_targets) - smoke_failures}/{len(smoke_targets)}. No MLflow runs created.")
            else:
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
            message = f"{type(error).__name__}: {_error_summary(error) if baseline else error}"
            failures.append((key, message))
            print(f"FAILED: {message}")
            if not baseline:
                traceback.print_exc()

    report = current_report()
    _print_report(report, save=True, list_versions=not baseline)
    current_runs = report.matching_runs
    successful_counts = current_runs.loc[
        current_runs["run_group_id"].eq(run_group_id) & successful_run_mask(current_runs),
        "configuration_key",
    ].value_counts()
    incomplete = [key for key, _ in pending if successful_counts.get(key, 0) != 1]
    print_group_summary(len(pending) - len(incomplete))
    if failures and not baseline:
        print("\nFailures in this invocation:")
        for key, message in failures:
            print(f"  {key}: {message}")
    known_failures = {key for key, _ in failures} if baseline else set()
    unexplained = [key for key in incomplete if key not in known_failures]
    if unexplained:
        print("\nExpected exactly one successful run in this group for each configuration:")
        for key in unexplained:
            print(f"  {key}: found {successful_counts.get(key, 0)}")
    return 1 if failures or incomplete else 0


def baseline_main(argv: Sequence[str] | None = None) -> int:
    with warnings.catch_warnings():
        original = warnings.showwarning

        def showwarning(message, category, filename, lineno, file=None, line=None):
            if issubclass(category, ConvergenceWarning):
                print(f"Convergence warning: {message}", file=file or sys.stderr)
            else:
                original(message, category, filename, lineno, file, line)

        warnings.showwarning = showwarning
        return _cli_result("Baseline screening", lambda: _round_main("baseline", argv))


def _cli_result(command: str, run: Callable[[], int]) -> int:
    """Keep errors concise at the terminal boundary; leave library exceptions intact."""
    try:
        return run()
    except KeyboardInterrupt:
        print(f"{command} interrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"{command} failed: {_error_summary(error)}", file=sys.stderr)
        return 1


def tree_main(argv: Sequence[str] | None = None) -> int:
    return _round_main("tree", argv)


def neural_main(argv: Sequence[str] | None = None) -> int:
    return _round_main("neural", argv)


def show_results_main(argv: Sequence[str] | None = None) -> int:
    return _cli_result("Screening results", lambda: _show_results(argv))


def _dataset_digest(value: str) -> str:
    if not re.fullmatch(r"[a-fA-F0-9]{64}", value):
        raise argparse.ArgumentTypeError("expected a full 64-character hexadecimal hash without the sha256: prefix")
    return value.lower()


def _show_results(argv: Sequence[str] | None) -> int:
    parser = _ConciseParser(
        description="Show the latest CIC-IDS-2017 screening results from MLflow."
    )
    parser.add_argument(
        "--round",
        nargs="+",
        choices=list(ROUND_EXPERIMENTS),
        metavar="ROUND",
        dest="rounds",
        help=f"Rounds: {', '.join(ROUND_EXPERIMENTS)}. Omit to compare all rounds.",
    )
    parser.add_argument(
        "--dataset-version",
        type=_dataset_digest,
        metavar="HASH",
        help="Select the dataset by its full 64-character SHA-256 hash, without a prefix.",
    )
    args = parser.parse_args(argv)
    try:
        version = f"sha256:{args.dataset_version}" if args.dataset_version else None
        report = build_screening_report(args.rounds, dataset_version=version)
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
            '  ids-show-results --round baseline --dataset-version "<64-character hash>"\n'
            f"{training_note}",
        )
    if args.dataset_version and not report.contract:
        print(report.contract_notice, file=sys.stderr)
        return 1
    _print_report(report, save=True, list_versions=args.dataset_version is None)
    return 0
