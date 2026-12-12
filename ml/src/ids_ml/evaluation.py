"""Shared metrics, timing procedure, and MLflow evaluation artifacts."""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from .data import (
    EXPECTED_BASELINE_TIMING_FINGERPRINT,
    LATENCY_MEASUREMENTS,
    LABEL_ORDER,
    RANDOM_STATE,
    timing_positions,
)

LATENCY_WARMUP_RUNS = 50
THROUGHPUT_REPETITIONS = 5
VALIDATION_BATCH_THROUGHPUT = "validation_batch_throughput_flows_per_second"


class Predictor(Protocol):
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class TimingInputs:
    single_rows: tuple[pd.DataFrame, ...]
    batch_rows: pd.DataFrame | None
    fingerprint: str | None


def baseline_timing_context(validation_rows: int) -> dict[str, str | int]:
    return {
        "method": "cpu_one_flow_per_call",
        "warmup_calls": LATENCY_WARMUP_RUNS,
        "timed_flows": min(LATENCY_MEASUREMENTS, validation_rows),
        "sampling": "without_replacement",
        "sampling_seed": RANDOM_STATE,
    }


def validate_predictions(
    predictions: np.ndarray, expected_rows: int, label_order: list[str] = LABEL_ORDER,
) -> None:
    values = np.asarray(predictions, dtype=object)
    if values.ndim != 1 or len(values) != expected_rows:
        raise ValueError(
            f"Expected one prediction per flow ({expected_rows}); got shape {values.shape}."
        )
    unknown = ~pd.Index(values).isin(label_order)
    if unknown.any():
        raise ValueError(f"Unknown predicted label: {values[unknown][0]!r}.")


def calculate_metrics_and_diagnostics(
    y_true: pd.Series | np.ndarray, y_pred: np.ndarray, label_order: list[str] = LABEL_ORDER,
) -> tuple[dict[str, float], pd.DataFrame, np.ndarray, np.ndarray]:
    validate_predictions(y_pred, len(y_true), label_order)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=label_order, zero_division=0
    )
    report = pd.DataFrame(
        {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support.astype(np.int64),
        },
        index=pd.Index(label_order, name="label"),
    )
    raw_matrix = confusion_matrix(y_true, y_pred, labels=label_order)
    row_totals = raw_matrix.sum(axis=1, keepdims=True)
    normalized_matrix = np.divide(
        raw_matrix,
        row_totals,
        out=np.zeros_like(raw_matrix, dtype=float),
        where=row_totals != 0,
    )
    nonempty_rows = row_totals.ravel() > 0
    if not np.allclose(normalized_matrix[nonempty_rows].sum(axis=1), 1.0):
        raise AssertionError("A normalized confusion-matrix row does not sum to 1.")

    true_positive = np.diag(raw_matrix).astype(float)
    false_positive = raw_matrix.sum(axis=0) - true_positive
    false_negative = raw_matrix.sum(axis=1) - true_positive
    denominator = 2 * true_positive + false_positive + false_negative
    f1_from_matrix = np.divide(
        2 * true_positive,
        denominator,
        out=np.zeros_like(true_positive),
        where=denominator != 0,
    )
    macro_f1 = float(f1.mean())
    if not np.isclose(macro_f1, f1_from_matrix.mean()):
        raise AssertionError("Macro F1 does not match the confusion-matrix calculation.")

    benign = label_order.index("BENIGN")
    benign_total = int(row_totals[benign, 0])
    attack_total = int(raw_matrix.sum()) - benign_total
    benign_flagged = benign_total - int(raw_matrix[benign, benign])
    attacks_missed = int(raw_matrix[:, benign].sum()) - int(raw_matrix[benign, benign])
    metrics = {
        "macro_f1": float(macro_f1),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "accuracy_reference": float(accuracy_score(y_true, y_pred)),
        "benign_false_positive_rate": benign_flagged / benign_total if benign_total else 0.0,
        "binary_attack_recall": (attack_total - attacks_missed) / attack_total if attack_total else 0.0,
    }
    return metrics, report, raw_matrix, normalized_matrix


def make_baseline_timing_inputs(X_source: pd.DataFrame) -> TimingInputs:
    if X_source.empty:
        raise ValueError("Timing requires at least one validation row.")
    settings = baseline_timing_context(len(X_source))
    positions = np.random.default_rng(RANDOM_STATE).choice(
        len(X_source), size=settings["timed_flows"], replace=False,
    )
    return TimingInputs(tuple(X_source.iloc[[int(i)]].copy() for i in positions), None, None)


def make_timing_inputs(X_source: pd.DataFrame) -> TimingInputs:
    latency_positions, batch_positions = timing_positions(len(X_source))
    single_rows = tuple(
        X_source.iloc[[int(position)]].copy() for position in latency_positions
    )
    batch_rows = X_source.iloc[batch_positions].copy()
    latency_indices = np.asarray(
        [int(row.index[0]) for row in single_rows], dtype=np.int64
    )
    batch_indices = np.asarray(batch_rows.index, dtype=np.int64)
    digest = hashlib.sha256()
    digest.update(latency_indices.tobytes())
    digest.update(batch_indices.tobytes())
    fingerprint = digest.hexdigest()
    if fingerprint != EXPECTED_BASELINE_TIMING_FINGERPRINT:
        raise AssertionError("Timing rows do not match the baseline experiment.")
    return TimingInputs(single_rows, batch_rows, fingerprint)


def measure_predictor_speed(
    predictor: Predictor, timing_inputs: TimingInputs
) -> dict[str, float]:
    warmup_row = timing_inputs.single_rows[0]
    for _ in range(LATENCY_WARMUP_RUNS):
        predictor.predict(warmup_row)

    latency_ms = []
    batch = timing_inputs.batch_rows
    loop_start = perf_counter() if batch is None else 0.0
    for row in timing_inputs.single_rows:
        start = perf_counter()
        predictor.predict(row)
        latency_ms.append((perf_counter() - start) * 1_000)
    if batch is None:
        throughput = len(timing_inputs.single_rows) / (perf_counter() - loop_start)
    else:
        predictor.predict(batch)
        batch_start = perf_counter()
        for _ in range(THROUGHPUT_REPETITIONS):
            predictor.predict(batch)
        throughput = len(batch) * THROUGHPUT_REPETITIONS / (perf_counter() - batch_start)
    return {
        "latency_p50_ms": float(np.percentile(latency_ms, 50)),
        "latency_p95_ms": float(np.percentile(latency_ms, 95)),
        "latency_p99_ms": float(np.percentile(latency_ms, 99)),
        "throughput_flows_per_second": float(throughput),
    }


def _save_confusion_figure(
    matrix: pd.DataFrame, output_path: Path, title: str, value_format: str
) -> None:
    from .plotting import plt
    from seaborn import heatmap

    figure, axis = plt.subplots(figsize=(15, 12))
    heatmap(
        matrix,
        annot=True,
        fmt=value_format,
        cmap="Blues",
        xticklabels=matrix.columns,
        yticklabels=matrix.index,
        ax=axis,
    )
    axis.set_title(title)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.tick_params(axis="x", labelrotation=45)
    axis.tick_params(axis="y", labelrotation=0)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def log_evaluation_artifacts(
    report: pd.DataFrame,
    raw_matrix: np.ndarray,
    normalized_matrix: np.ndarray,
    run_context: dict[str, Any],
) -> None:
    labels = report.index.tolist()
    raw_frame = pd.DataFrame(raw_matrix, index=labels, columns=labels)
    normalized_frame = pd.DataFrame(
        normalized_matrix, index=labels, columns=labels
    )
    with tempfile.TemporaryDirectory() as temporary_directory:
        directory = Path(temporary_directory)
        report.to_csv(directory / "per_class_report.csv")
        raw_frame.to_csv(directory / "confusion_matrix_raw.csv")
        normalized_frame.to_csv(directory / "confusion_matrix_row_normalized.csv")
        _save_confusion_figure(
            raw_frame,
            directory / "confusion_matrix_raw.png",
            "Raw multiclass confusion matrix",
            "d",
        )
        _save_confusion_figure(
            normalized_frame,
            directory / "confusion_matrix_row_normalized.png",
            "Row-normalized multiclass confusion matrix",
            ".3f",
        )
        with (directory / "run_context.json").open("w", encoding="utf-8") as handle:
            json.dump(run_context, handle, indent=2)
        mlflow.log_artifacts(directory, artifact_path="evaluation")


def log_table_artifact(
    frame: pd.DataFrame, filename: str, artifact_path: str
) -> None:
    with tempfile.TemporaryDirectory() as temporary_directory:
        path = Path(temporary_directory) / filename
        frame.to_csv(path, index=True)
        mlflow.log_artifact(path, artifact_path=artifact_path)


def log_line_figure(
    frame: pd.DataFrame,
    columns: list[str],
    filename: str,
    title: str,
    artifact_path: str,
) -> None:
    from .plotting import plt

    with tempfile.TemporaryDirectory() as temporary_directory:
        path = Path(temporary_directory) / filename
        figure, axis = plt.subplots(figsize=(10, 6))
        for column in columns:
            if column in frame:
                axis.plot(frame.index, frame[column], label=column)
        axis.set_title(title)
        axis.set_xlabel(frame.index.name or "step")
        axis.legend()
        figure.tight_layout()
        figure.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(figure)
        mlflow.log_artifact(path, artifact_path=artifact_path)
