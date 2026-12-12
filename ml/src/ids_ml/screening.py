"""Shared lifecycle for every tracked validation experiment."""

from __future__ import annotations

import gc
from collections.abc import Mapping
from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable, Protocol

import mlflow
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import (
    LABEL_ORDER, RANDOM_STATE, SOURCE_LABEL_ORDER, ExperimentData, ScreeningData, index_fingerprint,
)
from .evaluation import (
    VALIDATION_BATCH_THROUGHPUT,
    TimingInputs,
    baseline_timing_context,
    calculate_metrics_and_diagnostics,
    log_evaluation_artifacts,
    measure_predictor_speed,
    validate_predictions,
)
from .experiment_specs import ExperimentSpec
from .telemetry import monitor_training
from .tracking import log_baseline_inputs, log_training_environment, start_training_run


SCREENING_COMMANDS = {
    "baseline": "ids-run-baselines",
    "tree": "ids-run-trees",
    "neural": "ids-run-neural",
}


@dataclass(frozen=True)
class AdapterMetadata:
    model_library: str
    model_library_version: str
    weighting_mechanism: str
    target_encoding: str
    protocol_encoding: str
    numeric_preprocessing: str
    numeric_dtype: str
    training_device: str = "cpu"
    inference_device: str = "cpu"


@dataclass
class FitDetails:
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidationPartition:
    """One development-data fit/evaluation split for a tracked experiment."""

    X_training: pd.DataFrame
    y_training: pd.Series
    X_evaluation: pd.DataFrame
    y_evaluation: pd.Series
    split_seed: int
    evaluation_stage: str


class ScreeningAdapter(Protocol):
    spec: ExperimentSpec
    metadata: AdapterMetadata
    transformed_feature_count: int

    def parameters(self) -> dict[str, object]: ...

    def fit(self, X: pd.DataFrame, y: pd.Series) -> FitDetails: ...

    def predict(self, X: pd.DataFrame) -> np.ndarray: ...

    def fitted_context(self) -> dict[str, object]: ...

    def log_diagnostics(self, X: pd.DataFrame, y: pd.Series) -> None: ...

    def cleanup(self) -> None: ...


def _label_order(spec: ExperimentSpec) -> list[str]:
    return SOURCE_LABEL_ORDER if spec.screening_round == "baseline" else LABEL_ORDER


def smoke_fit_adapter(
    adapter_factory: Callable[[], ScreeningAdapter],
    X_smoke: pd.DataFrame,
    y_smoke: pd.Series,
) -> None:
    adapter: ScreeningAdapter | None = None
    try:
        adapter = adapter_factory()
        # Tiny smoke fits do not benefit from a full native CPU thread pool.
        with threadpool_limits(limits=1):
            adapter.fit(X_smoke, y_smoke)
            sample = X_smoke.iloc[:32]
            predictions = adapter.predict(sample)
        validate_predictions(predictions, len(sample), _label_order(adapter.spec))
    finally:
        if adapter is not None:
            adapter.cleanup()
        gc.collect()


@dataclass(frozen=True)
class BaselineRun:
    group_id: str
    configuration_fingerprint: str
    environment: Mapping[str, object]


def _fit_and_evaluate(
    adapter: ScreeningAdapter,
    partition: ValidationPartition,
    timing_inputs: TimingInputs | None,
    *,
    time_validation_pass: bool = False,
) -> tuple[dict[str, float], pd.DataFrame, np.ndarray, np.ndarray]:
    with monitor_training(
        training_device=adapter.metadata.training_device,
        gpu_context="torch" if adapter.spec.screening_round == "neural" else "native",
    ):
        training_start = perf_counter()
        fit_details = adapter.fit(partition.X_training, partition.y_training)
        training_time_seconds = perf_counter() - training_start

    prediction_start = perf_counter() if time_validation_pass else 0.0
    predictions = adapter.predict(partition.X_evaluation)
    if time_validation_pass:
        validation_throughput = len(partition.X_evaluation) / (perf_counter() - prediction_start)
    metrics, report, raw_matrix, normalized_matrix = calculate_metrics_and_diagnostics(
        partition.y_evaluation, predictions,
        _label_order(adapter.spec),
    )
    metrics["training_time_seconds"] = training_time_seconds
    if time_validation_pass:
        metrics[VALIDATION_BATCH_THROUGHPUT] = validation_throughput
    metrics.update(fit_details.metrics)
    if timing_inputs is not None:
        metrics.update(measure_predictor_speed(adapter, timing_inputs))
    return metrics, report, raw_matrix, normalized_matrix


def _run_baseline_validation(
    adapter: ScreeningAdapter,
    data: ScreeningData,
    partition: ValidationPartition,
    timing_inputs: TimingInputs,
    baseline_run: BaselineRun,
    source: str,
) -> dict[str, object]:
    spec, metadata = adapter.spec, adapter.metadata
    timing = baseline_timing_context(len(partition.X_evaluation))
    if (
        timing_inputs.batch_rows is not None
        or len(timing_inputs.single_rows) != timing["timed_flows"]
        or len(partition.X_evaluation) != data.contract.validation_rows
    ):
        raise ValueError("The shared baseline timing sample does not match the validation export.")
    with start_training_run(
        run_name=f"{spec.model_key}_{spec.weighting_mode}",
        source=source,
        tags={"group_id": baseline_run.group_id},
        baseline=True,
    ) as active_run:
        run_id = active_run.info.run_id
        log_baseline_inputs(run_id, data.contract)
        mlflow.log_dict(dict(baseline_run.environment), "environment.json")
        mlflow.log_params({
            "configuration_fingerprint": baseline_run.configuration_fingerprint,
            "train_validation_fingerprint": data.contract.train_validation_fingerprint,
            "model": spec.model_key,
            "weighting_mode": spec.weighting_mode,
            "weighting_mechanism": metadata.weighting_mechanism,
            "label_encoding": metadata.target_encoding,
            "protocol_encoding": metadata.protocol_encoding,
            "numeric_preprocessing": metadata.numeric_preprocessing,
            "source_feature_count": len(data.model_input_features),
            "training_device": metadata.training_device,
            "inference_device": metadata.inference_device,
            **adapter.parameters(),
        })
        metrics, report, raw_matrix, normalized_matrix = _fit_and_evaluate(
            adapter, partition, timing_inputs, time_validation_pass=True,
        )
        mlflow.log_params({
            "transformed_feature_count": adapter.transformed_feature_count,
            "transformed_feature_dtype": adapter.transformed_feature_dtype,
        })
        mlflow.log_metrics(metrics)
        log_evaluation_artifacts(report, raw_matrix, normalized_matrix, {
            "source_features": data.model_input_features,
            "label_order": report.index.tolist(),
            "fit_rows": len(partition.X_training),
            "evaluation_rows": len(partition.X_evaluation),
            "single_flow_timing": timing,
        })
        adapter.log_diagnostics(partition.X_evaluation, partition.y_evaluation)
        return {"run_id": run_id, **metrics}


def run_validation_experiment(
    spec: ExperimentSpec,
    data: ExperimentData | ScreeningData,
    timing_inputs: TimingInputs | None,
    adapter_factory: Callable[[], ScreeningAdapter],
    extra_tags: dict[str, str] | None = None,
    *,
    partition: ValidationPartition | None = None,
    run_name: str | None = None,
    source: str | None = None,
    baseline_run: BaselineRun | None = None,
) -> dict[str, object]:
    selected_features = data.feature_sets[spec.feature_set]
    default_partition = partition is None
    if isinstance(data, ScreeningData) and not default_partition:
        raise ValueError("The baseline must use Notebook 2's exported partitions.")
    partition = partition or ValidationPartition(
        X_training=data.X_fit,
        y_training=data.y_fit,
        X_evaluation=data.X_validation,
        y_evaluation=data.y_validation,
        split_seed=RANDOM_STATE,
        evaluation_stage=f"{spec.screening_round}_screening_validation",
    )
    if isinstance(data, ScreeningData):
        if baseline_run is None or timing_inputs is None:
            raise ValueError("Baseline validation needs run provenance and shared single-flow timing.")
        adapter = adapter_factory()
        try:
            return _run_baseline_validation(
                adapter, data, partition, timing_inputs, baseline_run,
                source or SCREENING_COMMANDS["baseline"],
            )
        finally:
            adapter.cleanup()
            gc.collect()

    if (
        default_partition
        and timing_inputs is not None
        and timing_inputs.fingerprint != data.contract.timing_fingerprint
    ):
        raise AssertionError("Timing inputs do not match the dataset contract.")
    comparison_contract = {
        "dataset_version": data.contract.dataset_version,
        "fit_split_fingerprint": index_fingerprint(partition.X_training.index),
        "evaluation_split_fingerprint": index_fingerprint(partition.X_evaluation.index),
        "timing_input_fingerprint": (
            timing_inputs.fingerprint if timing_inputs is not None else "not_measured"
        ),
    }
    if default_partition and comparison_contract != data.contract.comparison_fields():
        raise AssertionError("The default validation partition changed unexpectedly.")
    selected_run_name = run_name or (
        f"{spec.screening_round}_screening__{spec.model_key}__"
        f"{spec.weighting_mode}__{spec.feature_set}"
    )
    base_tags = {
        "screening_round": spec.screening_round,
        "model_family": spec.model_family,
        "model_key": spec.model_key,
        "weighting_mode": spec.weighting_mode,
        "split_seed": str(partition.split_seed),
        "feature_set": spec.feature_set,
        "source_feature_count": str(len(selected_features)),
        "evaluation_stage": partition.evaluation_stage,
        **comparison_contract,
    }
    if data.contract.test_fingerprint is not None:
        base_tags["test_split_fingerprint"] = data.contract.test_fingerprint
    base_tags.update(extra_tags or {})

    adapter: ScreeningAdapter | None = None
    try:
        with start_training_run(
            run_name=selected_run_name,
            source=source or SCREENING_COMMANDS[spec.screening_round],
            tags=base_tags,
        ) as active_run:
            adapter = adapter_factory()
            metadata = adapter.metadata
            mlflow.set_tags(
                {
                    "model_library": metadata.model_library,
                    "model_library_version": metadata.model_library_version,
                    "training_device": metadata.training_device,
                    "inference_device": metadata.inference_device,
                    "weighting_mechanism": metadata.weighting_mechanism,
                    "target_encoding": metadata.target_encoding,
                    "protocol_encoding": metadata.protocol_encoding,
                }
            )
            parameters = {
                "model_key": spec.model_key,
                "weighting_mode": spec.weighting_mode,
                "weighting_mechanism": metadata.weighting_mechanism,
                "target_encoding": metadata.target_encoding,
                "feature_set": spec.feature_set,
                "source_feature_count": len(selected_features),
                "protocol_encoding": metadata.protocol_encoding,
                "numeric_preprocessing": metadata.numeric_preprocessing,
                "numeric_dtype": metadata.numeric_dtype,
                "random_state": RANDOM_STATE,
                "data_split_seed": partition.split_seed,
                **adapter.parameters(),
            }
            mlflow.log_params(parameters)
            log_training_environment(
                training_device=metadata.training_device,
                inference_device=metadata.inference_device,
                model_library=metadata.model_library,
                model_library_version=metadata.model_library_version,
                configured_threads={
                    key: value
                    for key, value in parameters.items()
                    if key.endswith("__n_jobs") and isinstance(value, int)
                },
            )

            metrics, report, raw_matrix, normalized_matrix = _fit_and_evaluate(
                adapter, partition, timing_inputs,
            )
            mlflow.log_metrics(metrics)
            mlflow.set_tag(
                "transformed_feature_count", str(adapter.transformed_feature_count)
            )

            run_context = {
                "dataset_sha256": data.contract.dataset_sha256,
                "label_order": report.index.tolist(),
                "pipeline_input_features": data.model_input_features,
                "selected_source_features": selected_features,
                "source_feature_count": len(selected_features),
                "transformed_feature_count": adapter.transformed_feature_count,
                "protocol_encoding": metadata.protocol_encoding,
                "target_encoding": metadata.target_encoding,
                "evaluation_stage": partition.evaluation_stage,
                "data_split_seed": partition.split_seed,
                "model_random_state": RANDOM_STATE,
                "fit_rows": len(partition.X_training),
                "evaluation_rows": len(partition.X_evaluation),
                "training_device": metadata.training_device,
                "inference_device": metadata.inference_device,
                "comparison_contract": comparison_contract,
                **adapter.fitted_context(),
            }
            run_context["test_rows_not_evaluated"] = len(data.X_test)
            log_evaluation_artifacts(
                report, raw_matrix, normalized_matrix, run_context
            )
            adapter.log_diagnostics(
                partition.X_evaluation, partition.y_evaluation
            )

            return {
                "run_id": active_run.info.run_id,
                "model_key": spec.model_key,
                "model_family": spec.model_family,
                "library_version": metadata.model_library_version,
                "weighting_mode": spec.weighting_mode,
                "weighting_mechanism": metadata.weighting_mechanism,
                "feature_set": spec.feature_set,
                "source_feature_count": len(selected_features),
                "transformed_feature_count": adapter.transformed_feature_count,
                "protocol_encoding": metadata.protocol_encoding,
                "training_device": metadata.training_device,
                "inference_device": metadata.inference_device,
                **comparison_contract,
                **metrics,
            }
    finally:
        if adapter is not None:
            adapter.cleanup()
        gc.collect()
