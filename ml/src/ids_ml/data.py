"""Dataset contracts, feature schemas, and reproducible partitions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as parquet
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

from .experiment_specs import BASELINE_FEATURE_SET, FEATURE_SETS

RANDOM_STATE = 42
TEST_SIZE = 0.20
VALIDATION_SIZE_WITHIN_TRAINING = 0.20
INNER_STOPPING_SIZE = 0.10
LATENCY_MEASUREMENTS = 1_000
THROUGHPUT_BATCH_SIZE = 10_000

EXPECTED_ROWS = 2_824_752
EXPECTED_COLUMNS = 76
EXPECTED_PROTOCOL_VALUES = [0, 6, 17]
EXPECTED_BASELINE_FIT_FINGERPRINT = (
    "95748603225bb464de387eb900629353bbba8657b24af7dba91208231886e33a"
)
EXPECTED_BASELINE_VALIDATION_FINGERPRINT = (
    "f21bc202dcdfb13964ca7cf323d7327212f2a5231e3715a248aad1a6a51a0ce6"
)
EXPECTED_BASELINE_TEST_FINGERPRINT = (
    "b695227aac126f599fb19e726881f08a4c412dc861cc473c93a498c78c498fec"
)
EXPECTED_BASELINE_TIMING_FINGERPRINT = (
    "da802a73d33489107c9109db2a6b15637c8675ad59708829e7afa6b2f5a2a871"
)
COMPARISON_CONTRACT_FIELDS = (
    "dataset_version",
    "fit_split_fingerprint",
    "evaluation_split_fingerprint",
    "timing_input_fingerprint",
)

SOURCE_LABEL_ORDER = [
    "BENIGN",
    "Bot",
    "DDoS",
    "DoS GoldenEye",
    "DoS Hulk",
    "DoS Slowhttptest",
    "DoS slowloris",
    "FTP-Patator",
    "Heartbleed",
    "Infiltration",
    "PortScan",
    "SSH-Patator",
    "Web Attack – Brute Force",
    "Web Attack – Sql Injection",
    "Web Attack – XSS",
]
# Preserve the original benchmark and frozen predictor’s class names and indices.
LABEL_ORDER = [label.replace(" – ", " - ") for label in SOURCE_LABEL_ORDER]

IDENTIFIER_COLUMNS = ["Flow ID", "Src IP", "Dst IP", "Timestamp"]
# Numeric features retained after cleaning, in export order.
CLEANED_FEATURES = (
    "Src Port",
    "Dst Port",
    "Protocol",
    "Flow Duration",
    "Total Fwd Packet",
    "Total Bwd packets",
    "Total Length of Fwd Packet",
    "Total Length of Bwd Packet",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Packet Length Min",
    "Packet Length Max",
    "Packet Length Mean",
    "Packet Length Std",
    "Down/Up Ratio",
    "FWD Init Win Bytes",
    "Bwd Init Win Bytes",
    "Fwd Seg Size Min",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
)
# Only these measurements can be unavailable in the cleaned export.
RATE_FEATURES = ("Flow Bytes/s", "Flow Packets/s", "Fwd Packets/s", "Bwd Packets/s")
GAP_MINIMA = ("Flow IAT Min", "Fwd IAT Min")
HEADER_FEATURES = ("Fwd Header Length", "Bwd Header Length", "Fwd Seg Size Min")


def validate_missing_measurements(frame: pd.DataFrame) -> None:
    """Enforce Notebook 1's missing-value policy before any imputation."""
    zero = frame["Flow Duration"].eq(0)
    tcp = frame["Protocol"].eq(6)
    for name in CLEANED_FEATURES:
        column = frame[name]
        missing = column.isna()
        if np.isinf(column).any():
            raise ValueError(f"Infinite values in {name}.")
        if name in RATE_FEATURES:
            if not missing.equals(zero):
                raise ValueError(f"{name} must be missing only and always at zero duration.")
        elif name in HEADER_FEATURES:
            if (missing & ~tcp).any():
                raise ValueError(f"Unexpected missing non-TCP measurement in {name}.")
        elif name not in GAP_MINIMA and missing.any():
            raise ValueError(f"Unexpected missing values in {name}.")


REDUNDANT_FEATURES = [
    "Fwd Segment Size Avg",
    "Bwd Segment Size Avg",
    "Subflow Fwd Packets",
    "Subflow Bwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Bytes",
    "Packet Length Variance",
]


@dataclass(frozen=True)
class DatasetContract:
    dataset_sha256: str
    fit_fingerprint: str = EXPECTED_BASELINE_FIT_FINGERPRINT
    validation_fingerprint: str = EXPECTED_BASELINE_VALIDATION_FINGERPRINT
    test_fingerprint: str | None = EXPECTED_BASELINE_TEST_FINGERPRINT
    timing_fingerprint: str = EXPECTED_BASELINE_TIMING_FINGERPRINT

    @property
    def dataset_version(self) -> str:
        return f"sha256:{self.dataset_sha256}"

    def comparison_fields(self) -> dict[str, str]:
        return dict(
            zip(
                COMPARISON_CONTRACT_FIELDS,
                (
                    self.dataset_version,
                    self.fit_fingerprint,
                    self.validation_fingerprint,
                    self.timing_fingerprint,
                ),
                strict=True,
            )
        )


@dataclass(frozen=True)
class BaselineContract:
    training_sha256: str
    validation_sha256: str
    train_validation_fingerprint: str
    validation_rows: int

    @property
    def dataset_version(self) -> str:
        return f"sha256:{self.train_validation_fingerprint}"

    def comparison_fields(self) -> dict[str, str]:
        return {"train_validation_fingerprint": self.train_validation_fingerprint}


@dataclass
class ScreeningData:
    X_fit: pd.DataFrame
    X_validation: pd.DataFrame
    y_fit: pd.Series
    y_validation: pd.Series
    model_input_features: list[str]
    feature_sets: dict[str, list[str]]
    contract: BaselineContract


@dataclass
class ExperimentData:
    X_fit: pd.DataFrame
    X_validation: pd.DataFrame
    X_test: pd.DataFrame
    y_fit: pd.Series
    y_validation: pd.Series
    y_test: pd.Series
    model_input_features: list[str]
    feature_sets: dict[str, list[str]]
    contract: DatasetContract


@dataclass(frozen=True)
class InnerSplit:
    """Positions and fingerprints for a stratified holdout within fitting data."""

    training_positions: np.ndarray
    stopping_positions: np.ndarray
    training_fingerprint: str
    stopping_fingerprint: str


def find_project_root() -> Path:
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if (candidate / "pyproject.toml").exists() and (candidate / "ml").is_dir():
            return candidate.resolve()
    raise FileNotFoundError("Could not locate the project root.")


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while chunk := file_handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def processed_dataset_path(project_root: Path | None = None) -> Path:
    root = project_root or find_project_root()
    return root / "ml" / "data" / "processed" / "cicids2017_cleaned.parquet"


def timing_positions(row_count: int) -> tuple[np.ndarray, np.ndarray]:
    if row_count < 1:
        raise ValueError("Timing requires at least one validation row.")
    generator = np.random.default_rng(RANDOM_STATE)
    return (
        generator.choice(row_count, size=min(LATENCY_MEASUREMENTS, row_count), replace=False),
        generator.choice(row_count, size=min(THROUGHPUT_BATCH_SIZE, row_count), replace=False),
    )


def train_validation_fingerprint(training_sha256: str, validation_sha256: str) -> str:
    """Hash the ordered full digests of the two development exports."""
    return hashlib.sha256(bytes.fromhex(training_sha256 + validation_sha256)).hexdigest()


PARTITION_MANIFEST = "partition_manifest.json"


class PartitionFingerprintMismatch(ValueError):
    """A development export differs from its recorded fingerprint."""

    def __init__(self, filename: str, regenerate: str) -> None:
        self.filename = filename
        super().__init__(
            f"{filename} does not match its fingerprint in {PARTITION_MANIFEST}. {regenerate}"
        )


def model_partition_paths(project_root: Path | None = None) -> dict[str, Path]:
    directory = processed_dataset_path(project_root).parent
    return {
        role: directory / f"cicids2017_{role}.parquet"
        for role in ("train", "validation", "test")
    }


def baseline_export_paths(project_root: Path | None = None) -> tuple[Path, Path]:
    paths = model_partition_paths(project_root)
    return paths["train"], paths["validation"]


def baseline_feature_sets() -> dict[str, list[str]]:
    return {BASELINE_FEATURE_SET: list(CLEANED_FEATURES)}


def write_partition_manifest(paths: dict[str, Path]) -> Path:
    """Record the completed Notebook 2 exports by their partition roles."""
    manifest = paths["train"].with_name(PARTITION_MANIFEST)
    records = {
        role: {"filename": path.name, "sha256": sha256_file(path)}
        for role, path in paths.items()
    }
    records["train_validation_fingerprint"] = train_validation_fingerprint(
        records["train"]["sha256"], records["validation"]["sha256"]
    )
    manifest.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return manifest


def _verify_baseline_exports(training: Path, validation: Path) -> tuple[str, str, str]:
    manifest = training.with_name(PARTITION_MANIFEST)
    regenerate = "Run 02_model_data_preparation.ipynb to regenerate the exports and manifest."
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest.name}. {regenerate}")
    try:
        records = json.loads(manifest.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"Invalid {manifest.name}. {regenerate}") from error
    hashes = []
    for role, path in (("train", training), ("validation", validation)):
        record = records.get(role) if isinstance(records, dict) else None
        if not isinstance(record, dict) or record.get("filename") != path.name:
            raise ValueError(f"{manifest.name}: expected {role} entry for {path.name}. {regenerate}")
        actual = sha256_file(path)
        if actual != record.get("sha256"):
            raise PartitionFingerprintMismatch(path.name, regenerate)
        hashes.append(actual)
    fit_hash, validation_hash = hashes
    if fit_hash == validation_hash:
        raise ValueError(f"{training.name} and {validation.name} are identical. {regenerate}")
    combined = train_validation_fingerprint(fit_hash, validation_hash)
    if "train_validation_fingerprint" not in records:
        raise ValueError(f"{manifest.name}: missing train_validation_fingerprint. {regenerate}")
    if records["train_validation_fingerprint"] != combined:
        raise ValueError(f"{manifest.name}: incorrect train_validation_fingerprint. {regenerate}")
    return fit_hash, validation_hash, combined


def load_baseline_contract(project_root: Path | None = None) -> BaselineContract:
    """Identify Notebook 2's two development exports without touching the test file."""
    training, validation = baseline_export_paths(project_root)
    missing = [path.name for path in (training, validation) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing baseline exports: {', '.join(missing)}. "
            "Run 02_model_data_preparation.ipynb first."
        )
    fit_hash, validation_hash, combined = _verify_baseline_exports(training, validation)
    return BaselineContract(
        fit_hash, validation_hash, combined, parquet.ParquetFile(validation).metadata.num_rows,
    )


def load_baseline_data(
    project_root: Path | None = None, contract: BaselineContract | None = None,
) -> ScreeningData:
    contract = contract or load_baseline_contract(project_root)
    feature_sets = baseline_feature_sets()
    features = feature_sets[BASELINE_FEATURE_SET]
    partitions = []
    for path in baseline_export_paths(project_root):
        frame = pd.read_parquet(path)
        if not frame.columns.is_unique or "Label" not in frame:
            raise ValueError(f"{path.name}: expected unique columns including Label.")
        labels = frame.pop("Label")
        columns = frame.columns.tolist()
        if columns != features:
            missing = sorted(set(features) - set(columns))
            unexpected = sorted(set(columns) - set(features))
            detail = (
                f"missing {missing}; unexpected {unexpected}"
                if missing or unexpected else "features are out of order"
            )
            raise ValueError(f"{path.name}: does not match the expected feature schema ({detail}).")
        if labels.isna().any() or set(labels.unique()) != set(SOURCE_LABEL_ORDER):
            raise ValueError(
                f"{path.name}: expected all 15 original labels and no missing labels. "
                "Rerun notebooks 1 and 2 to regenerate the exports."
            )
        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes):
            raise ValueError(f"{path.name}: expected numeric feature columns.")
        if tuple(sorted(frame["Protocol"].dropna().unique())) != tuple(EXPECTED_PROTOCOL_VALUES):
            raise ValueError(f"{path.name}: unexpected Protocol values.")
        validate_missing_measurements(frame)
        partitions.append((frame, labels))
    (X_fit, y_fit), (X_validation, y_validation) = partitions
    return ScreeningData(
        X_fit, X_validation, y_fit, y_validation, features, feature_sets, contract,
    )


def load_dataset_contract(project_root: Path | None = None) -> DatasetContract:
    dataset_path = processed_dataset_path(project_root)
    if not dataset_path.exists():
        raise FileNotFoundError(
            "The cleaned parquet dataset is missing. Run 01_data_exploration.ipynb first."
        )
    metadata = parquet.ParquetFile(dataset_path)
    observed_shape = (metadata.metadata.num_rows, len(metadata.schema_arrow.names))
    if observed_shape != (EXPECTED_ROWS, EXPECTED_COLUMNS):
        raise AssertionError(
            f"Expected {(EXPECTED_ROWS, EXPECTED_COLUMNS)}, observed {observed_shape}."
        )
    if "Label" not in metadata.schema_arrow.names:
        raise AssertionError("The cleaned parquet schema does not contain Label.")
    return DatasetContract(dataset_sha256=sha256_file(dataset_path))


def model_input_features_from_schema(
    project_root: Path | None = None,
) -> list[str]:
    """Read the 71-feature input contract without loading any dataset rows."""

    dataset_path = processed_dataset_path(project_root)
    metadata = parquet.ParquetFile(dataset_path)
    columns = metadata.schema_arrow.names
    if "Label" not in columns:
        raise AssertionError("The cleaned parquet schema does not contain Label.")
    missing_identifiers = [column for column in IDENTIFIER_COLUMNS if column not in columns]
    if missing_identifiers:
        raise KeyError(f"Identifier columns are missing: {missing_identifiers}")
    features = [
        column
        for column in columns
        if column != "Label" and column not in IDENTIFIER_COLUMNS
    ]
    if len(features) != 71 or "Protocol" not in features:
        raise AssertionError("The 71-feature model-input schema has changed.")
    return features


def index_fingerprint(index: pd.Index) -> str:
    values = np.asarray(index, dtype=np.int64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def encode_labels(labels: pd.Series | np.ndarray, label_order: list[str] = LABEL_ORDER) -> np.ndarray:
    encoded = pd.Series(labels).map({label: index for index, label in enumerate(label_order)})
    if encoded.isna().any():
        unknown = sorted(set(pd.Series(labels)[encoded.isna()].astype(str)))
        raise ValueError(f"Unknown target labels: {unknown}")
    return encoded.to_numpy(dtype=np.int64)


def decode_labels(indices: np.ndarray, label_order: list[str] = LABEL_ORDER) -> np.ndarray:
    values = np.asarray(indices, dtype=np.int64)
    if ((values < 0) | (values >= len(label_order))).any():
        raise ValueError("A prediction contains an unknown label index.")
    return np.asarray(label_order, dtype=object)[values]


def transformed_feature_count(source_feature_count: int, protocol_mode: str) -> int:
    if protocol_mode == "one_hot":
        return source_feature_count - 1 + len(EXPECTED_PROTOCOL_VALUES)
    if protocol_mode == "embedding":
        return source_feature_count
    raise ValueError(f"Unknown Protocol mode: {protocol_mode}")


def balanced_sample_weights(labels: pd.Series | np.ndarray) -> np.ndarray:
    weights = np.asarray(compute_sample_weight("balanced", labels), dtype=np.float64)
    if len(weights) != len(labels):
        raise AssertionError("Sample weights do not match the fitting labels.")
    return weights


def make_inner_split(
    labels: pd.Series,
    test_size: float = INNER_STOPPING_SIZE,
    random_state: int = RANDOM_STATE,
) -> InnerSplit:
    """Create a deterministic class-preserving split without touching outer data."""

    all_positions = np.arange(len(labels), dtype=np.int64)
    training_positions, stopping_positions = train_test_split(
        all_positions,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )
    training_index = labels.index[training_positions]
    stopping_index = labels.index[stopping_positions]
    if not training_index.intersection(stopping_index).empty:
        raise AssertionError("Inner training and stopping rows overlap.")
    for name, target in {
        "inner training": labels.iloc[training_positions],
        "inner stopping": labels.iloc[stopping_positions],
    }.items():
        missing = set(LABEL_ORDER) - set(target.unique())
        if missing:
            raise AssertionError(f"{name} is missing labels: {sorted(missing)}")
    return InnerSplit(
        training_positions=training_positions,
        stopping_positions=stopping_positions,
        training_fingerprint=index_fingerprint(training_index),
        stopping_fingerprint=index_fingerprint(stopping_index),
    )


def make_development_split(
    data: ExperimentData, random_state: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split the fixed 80% development partition without touching protected test rows."""

    if random_state == RANDOM_STATE:
        return data.X_fit, data.X_validation, data.y_fit, data.y_validation
    X_development = pd.concat([data.X_fit, data.X_validation]).sort_index()
    y_development = pd.concat([data.y_fit, data.y_validation]).sort_index()
    return train_test_split(
        X_development,
        y_development,
        test_size=VALIDATION_SIZE_WITHIN_TRAINING,
        random_state=random_state,
        stratify=y_development,
    )


def load_experiment_data(
    project_root: Path | None = None,
    contract: DatasetContract | None = None,
) -> ExperimentData:
    dataset_path = processed_dataset_path(project_root)
    contract = contract or load_dataset_contract(project_root)

    data = pd.read_parquet(dataset_path)
    if "Label" not in data or data["Label"].isna().any():
        raise AssertionError("The target is missing or contains missing labels.")
    if set(data["Label"].unique()) != set(LABEL_ORDER):
        raise AssertionError("The detailed label set differs from the expected classes.")
    if data.drop(columns="Label").isna().any().any():
        raise AssertionError("The cleaned feature data contains missing values.")

    required_columns = IDENTIFIER_COLUMNS + REDUNDANT_FEATURES + ["Protocol"]
    missing_columns = [column for column in required_columns if column not in data]
    if missing_columns:
        raise KeyError(f"Required columns are missing: {missing_columns}")

    y = data.pop("Label")
    X = data.drop(columns=IDENTIFIER_COLUMNS)
    del data

    model_input_features = X.columns.tolist()
    reduced_features = [
        feature for feature in model_input_features if feature not in REDUNDANT_FEATURES
    ]
    feature_sets = dict(
        zip(FEATURE_SETS, (model_input_features, reduced_features), strict=True)
    )
    expected_feature_counts = dict(zip(FEATURE_SETS, (71, 64), strict=True))
    if {
        name: len(features) for name, features in feature_sets.items()
    } != expected_feature_counts:
        raise AssertionError("The 71/64 source feature contracts have changed.")
    protocol_values = sorted(X["Protocol"].unique().tolist())
    if protocol_values != EXPECTED_PROTOCOL_VALUES:
        raise AssertionError(
            f"Expected Protocol values {EXPECTED_PROTOCOL_VALUES}, observed {protocol_values}."
        )

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_fit, X_validation, y_fit, y_validation = train_test_split(
        X_train_full,
        y_train_full,
        test_size=VALIDATION_SIZE_WITHIN_TRAINING,
        random_state=RANDOM_STATE,
        stratify=y_train_full,
    )
    del X, y, X_train_full, y_train_full

    partitions = {
        "fit": X_fit.index,
        "validation": X_validation.index,
        "test": X_test.index,
    }
    for first_name, first_index in partitions.items():
        for second_name, second_index in partitions.items():
            if first_name < second_name and not first_index.intersection(second_index).empty:
                raise AssertionError(f"{first_name} and {second_name} rows overlap.")

    for partition_name, target in {
        "fit": y_fit,
        "validation": y_validation,
        "test": y_test,
    }.items():
        missing_labels = set(LABEL_ORDER) - set(target.unique())
        if missing_labels:
            raise AssertionError(
                f"{partition_name} is missing labels: {sorted(missing_labels)}"
            )

    fit_fingerprint = index_fingerprint(X_fit.index)
    validation_fingerprint = index_fingerprint(X_validation.index)
    test_fingerprint = index_fingerprint(X_test.index)
    if fit_fingerprint != contract.fit_fingerprint:
        raise AssertionError("The fitting rows do not match the baseline split.")
    if validation_fingerprint != contract.validation_fingerprint:
        raise AssertionError("The validation rows do not match the baseline split.")
    if test_fingerprint != contract.test_fingerprint:
        raise AssertionError("The protected test rows do not match the baseline split.")

    return ExperimentData(
        X_fit=X_fit,
        X_validation=X_validation,
        X_test=X_test,
        y_fit=y_fit,
        y_validation=y_validation,
        y_test=y_test,
        model_input_features=model_input_features,
        feature_sets=feature_sets,
        contract=contract,
    )


def class_preserving_sample(
    X: pd.DataFrame,
    y: pd.Series,
    maximum_rows_per_class: int,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    positions: list[int] = []
    generator = np.random.default_rng(random_state)
    y_values = y.to_numpy()
    for label in sorted(y.unique()):
        label_positions = np.flatnonzero(y_values == label)
        take = min(maximum_rows_per_class, len(label_positions))
        positions.extend(
            generator.choice(label_positions, size=take, replace=False).tolist()
        )
    positions_array = np.asarray(positions, dtype=np.int64)
    generator.shuffle(positions_array)
    return X.iloc[positions_array].copy(), y.iloc[positions_array].copy()
