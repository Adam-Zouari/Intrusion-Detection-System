"""Scikit-learn baseline model adapters."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data import (
    SOURCE_LABEL_ORDER,
    BaselineContract,
    RANDOM_STATE,
    balanced_sample_weights,
    decode_labels,
    encode_labels,
    transformed_feature_count,
)
from .evaluation import baseline_timing_context
from .experiment_specs import ExperimentSpec
from .preprocessing import OneHotPipelineAdapterBase, make_one_hot_pipeline
from .screening import AdapterMetadata, FitDetails


class _ObservedPreprocessor(ColumnTransformer):
    """Capture the matrix that Pipeline.fit passes to the classifier."""

    def fit_transform(self, X, y=None, **params):
        transformed = super().fit_transform(X, y, **params)
        self.transformed_dtype_ = np.dtype(transformed.dtype).name
        self.transformed_feature_count_ = transformed.shape[1]
        return transformed


def build_baseline_pipeline(
    spec: ExperimentSpec,
    feature_sets: dict[str, list[str]],
    smoke: bool = False,
) -> Pipeline:
    weighted = spec.weighting_mode == "balanced"
    scale_numeric = spec.model_key in {"sgd", "mlp"}
    if spec.model_key == "dummy":
        classifier = DummyClassifier(strategy="most_frequent")
    elif spec.model_key == "sgd":
        classifier = SGDClassifier(
            loss="log_loss",
            class_weight="balanced" if weighted else None,
            max_iter=3 if smoke else 1_000,
            tol=None if smoke else 1e-3,
            n_jobs=1 if smoke else -1,
            random_state=RANDOM_STATE,
        )
    elif spec.model_key == "decision_tree":
        classifier = DecisionTreeClassifier(
            max_depth=4 if smoke else 20,
            min_samples_leaf=5,
            class_weight="balanced" if weighted else None,
            random_state=RANDOM_STATE,
        )
    elif spec.model_key == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=3 if smoke else 100,
            max_depth=4 if smoke else 20,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=1 if smoke else -1,
            random_state=RANDOM_STATE,
        )
    elif spec.model_key == "hist_gradient_boosting":
        classifier = HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=3 if smoke else 100,
            max_leaf_nodes=7 if smoke else 31,
            l2_regularization=1.0,
            class_weight="balanced" if weighted else None,
            early_stopping=not smoke,
            random_state=RANDOM_STATE,
        )
    elif spec.model_key == "mlp":
        classifier = MLPClassifier(
            hidden_layer_sizes=(16,) if smoke else (128, 64),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=128 if smoke else 2_048,
            learning_rate_init=1e-3,
            max_iter=1 if smoke else 100,
            tol=1e-4,
            early_stopping=False,
            n_iter_no_change=5,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"Unknown baseline model: {spec.model_key}")

    numeric = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale_numeric:
        numeric.append(("scale", StandardScaler()))
    return make_one_hot_pipeline(
        feature_sets[spec.feature_set],
        Pipeline(numeric),
        np.float64,
        classifier,
        preprocessor_type=_ObservedPreprocessor,
    )


def _weighting_mechanism(classifier, spec: ExperimentSpec) -> str:
    if spec.model_key == "mlp":
        return "sample_weight:balanced" if spec.weighting_mode == "balanced" else "none"
    class_weight = getattr(classifier, "class_weight", None)
    return "none" if class_weight is None else f"class_weight:{class_weight}"


def _active_classifier_parameters(classifier) -> dict[str, object]:
    settings = classifier.get_params(deep=False)
    inactive = {"class_weight", "verbose"}
    if isinstance(classifier, DummyClassifier):
        if classifier.strategy != "constant":
            inactive.add("constant")
        if classifier.strategy not in {"stratified", "uniform"}:
            inactive.add("random_state")
    elif isinstance(classifier, SGDClassifier):
        if not classifier.early_stopping:
            inactive.add("validation_fraction")
        if classifier.loss not in {"huber", "epsilon_insensitive", "squared_epsilon_insensitive"}:
            inactive.add("epsilon")
        if classifier.penalty != "elasticnet":
            inactive.add("l1_ratio")
        if classifier.learning_rate != "invscaling":
            inactive.add("power_t")
        if classifier.learning_rate == "optimal":
            inactive.add("eta0")
    elif isinstance(classifier, MLPClassifier):
        if classifier.solver == "adam":
            inactive.update({"learning_rate", "power_t", "momentum", "nesterovs_momentum", "max_fun"})
        if not classifier.early_stopping:
            inactive.add("validation_fraction")
    elif isinstance(classifier, HistGradientBoostingClassifier):
        if not classifier.early_stopping:
            inactive.update({"scoring", "validation_fraction", "n_iter_no_change", "tol"})
        if classifier.loss != "quantile":
            inactive.add("quantile")
    elif isinstance(classifier, RandomForestClassifier) and not classifier.bootstrap:
        inactive.update({"oob_score", "max_samples"})
    return {name: value for name, value in settings.items() if name not in inactive}


class BaselineAdapter(OneHotPipelineAdapterBase):
    """Expose one scikit-learn baseline through the shared runner."""

    def __init__(
        self,
        spec: ExperimentSpec,
        feature_sets: dict[str, list[str]],
        smoke: bool = False,
    ) -> None:
        if spec.protocol_mode != "one_hot":
            raise ValueError("Scikit-learn baselines require one-hot Protocol input.")
        self.spec = spec
        super().__init__(
            build_baseline_pipeline(spec, feature_sets, smoke=smoke),
            transformed_feature_count(len(feature_sets[spec.feature_set]), spec.protocol_mode),
        )
        classifier = self.pipeline.named_steps["classifier"]
        self.metadata = AdapterMetadata(
            model_library="scikit-learn",
            model_library_version=sklearn.__version__,
            weighting_mechanism=_weighting_mechanism(classifier, spec),
            target_encoding="fixed_label_index" if spec.model_key == "mlp" else "original_string_labels",
            protocol_encoding=spec.protocol_mode,
            numeric_preprocessing=(
                "median_then_standard_scaler" if spec.model_key in {"sgd", "mlp"} else "median"
            ),
            numeric_dtype="float64",  # Encoder configuration, not the observed classifier input.
        )

    def parameters(self) -> dict[str, object]:
        classifier = self.pipeline.named_steps["classifier"]
        return {
            f"classifier__{name}": value
            for name, value in _active_classifier_parameters(classifier).items()
        }

    def configuration_fingerprint(
        self, contract: BaselineContract, environment: Mapping[str, object],
    ) -> str:
        """Hash the data, active settings, and timing environment of this recipe."""
        preprocessor = self.pipeline.named_steps["preprocessor"]
        transformations = []
        for name, transformer, columns in preprocessor.transformers:
            steps = transformer.steps if isinstance(transformer, Pipeline) else [(name, transformer)]
            for step, operation in steps:
                settings = operation.get_params(deep=False)
                if isinstance(operation, SimpleImputer) and np.isnan(operation.missing_values):
                    settings["missing_values"] = "NaN"  # JSON has no NaN literal.
                if name == "protocol":
                    settings["dtype"] = np.dtype(settings["dtype"]).name
                transformations.append((step, type(operation).__name__, columns, settings))
        classifier = self.pipeline.named_steps["classifier"]
        recipe = {
            "data": contract.train_validation_fingerprint,
            "model": self.spec.model_key,
            "classifier": type(classifier).__name__,
            "classifier_parameters": self.parameters(),
            "preprocessing": transformations,
            "remainder": preprocessor.remainder,
            "label_order": SOURCE_LABEL_ORDER,
            "label_encoding": self.metadata.target_encoding,
            "weighting_mode": self.spec.weighting_mode,
            "weighting_mechanism": self.metadata.weighting_mechanism,
            "training_device": self.metadata.training_device,
            "inference_device": self.metadata.inference_device,
            "environment": {
                name: environment[name]
                for name in (
                    "operating_system", "architecture", "cpu_model", "physical_cpu_cores",
                    "logical_cpu_cores", "total_ram_mib", "python_version", "scikit_learn_version",
                    "numpy_version", "pandas_version", "scipy_version", "joblib_effective_cpu_count",
                    "threadpools",
                )
            },
            "timing": baseline_timing_context(contract.validation_rows),
        }
        payload = json.dumps(recipe, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def fit(self, X: pd.DataFrame, y: pd.Series) -> FitDetails:
        options = {}
        if self.metadata.weighting_mechanism == "sample_weight:balanced":
            options["classifier__sample_weight"] = balanced_sample_weights(y)
        target = encode_labels(y, SOURCE_LABEL_ORDER) if self.spec.model_key == "mlp" else y
        self.pipeline.fit(X, target, **options)
        self.inspect_fitted_preprocessor()
        preprocessor = self.pipeline.named_steps["preprocessor"]
        self.transformed_feature_dtype = preprocessor.transformed_dtype_
        if self.transformed_feature_count != preprocessor.transformed_feature_count_:
            raise AssertionError("Transformed feature names do not match the classifier input.")
        classifier = self.pipeline.named_steps["classifier"]
        if self.spec.model_key in {"mlp", "sgd"}:
            return FitDetails(metrics={"epochs_trained": float(classifier.n_iter_)})
        if self.spec.model_key == "hist_gradient_boosting":
            return FitDetails(metrics={"boosting_rounds_trained": float(classifier.n_iter_)})
        return FitDetails()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        predictions = np.asarray(self.pipeline.predict(X))
        return decode_labels(predictions, SOURCE_LABEL_ORDER) if self.spec.model_key == "mlp" else predictions

    def log_diagnostics(self, X: pd.DataFrame, y: pd.Series) -> None:
        if self.spec.model_key == "mlp":
            classifier = self.pipeline.named_steps["classifier"]
            for step, loss in enumerate(classifier.loss_curve_, start=1):
                mlflow.log_metric("training_loss", float(loss), step=step)


def build_adapter(
    spec: ExperimentSpec,
    feature_sets: dict[str, list[str]],
    smoke: bool = False,
) -> BaselineAdapter:
    return BaselineAdapter(spec, feature_sets, smoke=smoke)
