# Machine-learning workflow

This guide reproduces the CIC-IDS-2017 research workflow in chronological order. Static dataset semantics live in [DATASET.md](DATASET.md), metric definitions in [METRICS.md](METRICS.md), and the completed decision record in [RESULTS.md](RESULTS.md).

The raw and processed datasets, MLflow and Optuna databases, generated reports, native booster backup, and non-final model artifacts remain local and uncommitted. The frozen multiclass Joblib model used by the application is committed. The notebooks retain their executed outputs, and selected final diagnostics are published under `reports/published/`.

## 1. Environment setup

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

The editable installation exposes the `ids_ml` package and its commands while keeping source edits immediately available.

### NVIDIA GPU setup

The standard dependency declaration installs the normal PyTorch package. On a CUDA-capable Windows machine, install the project-tested CUDA build afterward:

```powershell
python -m pip install --force-reinstall -r ml/requirements-gpu.txt
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

Neural screening and tuned XGBoost training use CUDA when required by their workflow. All recorded inference latency and throughput measurements use CPU inference for a consistent deployment comparison.

## 2. Merged source dataset

Notebook 1 starts from the merged CIC-IDS-2017 flow CSV at:

```text
ml/data/raw/cicids2017_merged.csv
```

If you already have the reference CSV at that path, go straight to Notebook 1. Otherwise, the [preparation guide](PREPARE_CICIDS2017.md) shows where to download `GeneratedLabelledFlows.zip` and how to merge it. The command verifies the merged file before saving it.

## 3. Data exploration and cleaning

Notebook 1 is executed with:

```powershell
jupyter lab ml/notebooks/01_data_exploration.ipynb
```

Notebook 1 investigates the target, class imbalance, missing and infinite values, constant features, invalid measurements, and duplicate records. It excludes seven records with invalid TCP-header measurements and writes the 2,824,745-row dataset to:

```text
ml/data/processed/cicids2017_cleaned.parquet
```

Notebooks 1 and 2 use this revised export. The **published benchmark** used an earlier 2,824,752-row export and different partitions. To reproduce the published workflow, use revision `5425709` with the same merged CSV in a separate checkout. The exports share feature names, but their rows and splits are not interchangeable.

## 4. Preparing the model data

Notebook 2 is executed with:

```powershell
jupyter lab ml/notebooks/02_model_data_preparation.ipynb
```

Notebook 2 keeps one row per distinct combination of the 71 features after checking label agreement. It saves the revised partitions under `ml/data/processed/` as `cicids2017_train.parquet`, `cicids2017_validation.parquet`, and `cicids2017_test.parquet`. Each file contains the 71 features and `Label`, with no index or split column. Notebook 1’s cleaned Parquet remains unchanged.

The initial screening command reads the training and validation files directly, so every configuration uses the split made in Notebook 2. Before consulting MLflow, it verifies both file SHA-256 digests and their combined `train_validation_fingerprint` against `partition_manifest.json`. If the manifest is missing the combined fingerprint or the files no longer match, rerun Notebook 2 to recreate the exports and manifest together. Screening neither recreates the split nor opens the test file. The challenger, tuning, and final-evaluation commands still use the historical benchmark.

## 5. Model-screening rounds

The baseline round tests six models on CPU with all 71 source features. Dummy runs once; SGD, Decision Tree, Random Forest, Histogram Gradient Boosting, and the scikit-learn MLP each run unweighted and balanced. This gives **11 configurations**. Balanced Random Forest computes class weights within each bootstrap sample, the MLP receives balanced training sample weights, and the other estimators use `class_weight="balanced"`. We one-hot encode `Protocol` inside each pipeline, so fitting and inference use the same transformation.

```powershell
ids-run-baselines --smoke
ids-run-baselines
```

`--models` and `--weighting-modes` narrow the selection; the baseline feature set is fixed. `--smoke` checks the selected configurations on a small class-preserving sample from the verified exports and exits without full training or MLflow runs. A full invocation runs the same check before each pending fit, so there is no need to run both commands. If one configuration fails its check, the others still run, and the command returns a nonzero exit status to signal incomplete work. `--rerun` applies only to full fits and cannot be combined with `--smoke`.

New runs go to the `baseline-screening` experiment. Its `configuration_fingerprint` identifies the verified development files, active training settings, preprocessing, timing procedure, and CPU environment. Screening skips a configuration only when its fingerprint matches a finished run with a valid Macro F1. Changing the MLP batch size changes both MLP fingerprints and leaves the other nine unchanged; changing the CPU environment can invalidate all eleven. The screening leaderboard shows the latest successful result for each requested recipe, even if a different recipe ran more recently. Use `--rerun` to repeat an unchanged recipe deliberately.

The scikit-learn MLP fits all exported training rows once. The network uses two hidden layers (128 and 64 units), Adam, batch size 2,048, initial learning rate 0.001, and L2 regularization of 0.0001. With `early_stopping=False`, scikit-learn monitors training loss with a tolerance of 0.0001 and patience of five epochs, up to 100 epochs. No inner holdout or refit is needed, and validation is scored only after fitting. MLflow records the actual epoch count and the native training-loss curve after the timed fit. See [METRICS.md](METRICS.md) for the timing boundaries.

The later tree and neural commands are separate from the initial 11-run screen. They still require the historical data contract:

```powershell
ids-run-trees
```

The neural families that produced the eight completed configurations in the published investigation execute with:

```powershell
ids-run-neural --models mlp resnet
```

The larger neural matrix was stopped midway. FT-Transformer and TabNet required substantial computation while their monitored validation behavior showed no meaningful improvement. This was a resource-allocation decision, not proof that those architectures can never perform well.

To rerun just the two MLP configurations deliberately:

```powershell
ids-run-baselines --models mlp --rerun
```

Use the printed run-group summary to confirm **2/2** new fits finished. If a rerun fails, the leaderboard can still show an earlier successful fit of the same recipe; that result does not count as a new fit.

Baseline runs record the workflow command as **Source**, Git revision and dirty status when available, and the Git user name (or local user name) as **Created by**. MLflow's Dataset Inputs list the verified training and validation exports as metadata references; no files are uploaded. The `environment.json` artifact records the CPU, OS, package versions, and native thread pools. Memory is recorded per fit when observable. Earlier runs are not backfilled.

## 6. Screening-results investigation

The committed read-only investigation opens with:

```powershell
jupyter lab ml/notebooks/03_model_screening_analysis.ipynb
```

It compares the completed screening evidence in decision order and contains no training or protected-test evaluation. Its conclusion hands off XGBoost and LightGBM to tuning.

For terminal-only inspection of local runs:

```powershell
ids-show-results
ids-show-results --round baseline
ids-show-results --round baseline tree
ids-show-results --round neural
```

These commands report existing MLflow records; they do not train or score models. To view a specific benchmark, including the historical 21-configuration baseline, copy the full hash printed beside **Dataset version** into `--dataset-version <hash>` (64 hexadecimal characters, without a prefix). A verified local baseline with no scored runs yet reports 0/11 completed. The CLI saves a leaderboard CSV only when it has scores to publish. An unrecognized hash returns an error. A multi-round comparison uses only runs with matching data and split fingerprints, so historical challengers are not compared with revised baselines.

`ids-show-results --round baseline` shows the latest successful run for each model and weighting mode on the verified local development exports. Without local exports, it can use stored baseline results. `--dataset-version` selects a stored version explicitly, including a historical benchmark. By contrast, the table printed by `ids-run-baselines` shows the latest successful result for each recipe requested in that invocation.

The baseline terminal table and generated CSV rank by Macro F1. A run name such as `mlp_balanced` identifies the model and weighting mode. Benign FPR and Binary Attack Recall are displayed as percentages; their MLflow values remain fractions. Accuracy, training time, p99 latency, and offline validation batch throughput are available in MLflow rather than in the table.

For the baseline, CPU p50, p95, and **Throughput (flows/s)** come from the same warmed-up loop of one-flow predictions. This matches how the live IDS calls the model without measuring HTTP, queueing, or storage. The report withholds performance values if the selected runs' benchmark metadata is missing or differs, while retaining classification scores. Historical reports label the old 10,000-flow measurement as batch throughput.

## 7. XGBoost and LightGBM tuning

First smoke-test the training paths without starting full studies:

```powershell
ids-tune-trees search --smoke-only
```

The resumable studies target 20 successful trials per model:

```powershell
ids-tune-trees search --target-trials 20
```

`--target-trials` is the total target, so interrupted studies resume without repeating successful trials. Optuna search uses an inner validation holdout and never evaluates the outer validation or protected test partitions.

XGBoost tuning uses CUDA. LightGBM tuning uses the deterministic CPU build installed for this project.
Each new Optuna trial measures memory during its own booster fit. The matrices are prepared once per search invocation and already resident at the start of each trial. The tuning report exports trial and verification CSVs with the available memory fields.

## 8. Strongest-trial verification

```powershell
ids-tune-trees verify
ids-tune-trees report
```

`verify` refits the three strongest trials from each study and evaluates them on the fixed outer validation partition. It then compares the selected XGBoost and LightGBM settings across development-split seeds `42`, `123`, and `2025`. The protected test partition is not scored.

The diagnostic original-versus-tuned XGBoost comparison is:

```powershell
ids-tune-trees compare-original-xgboost
```

This command trains only missing comparison configurations and does not participate directly in automatic final selection.

## 9. Selected-model freeze

```powershell
ids-tune-trees freeze-final
```

This read-only selection command chooses the verified tuned XGBoost run with the highest full-precision outer-validation macro F1 and writes `ml/final_model_spec.json`. It validates the dataset, split, feature, parameter, and iteration contracts without predicting on the test partition.

The committed specification records the completed project's frozen recipe. A fresh reproduction must recreate compatible source MLflow runs before it can regenerate or validate that recipe.

## 10. One-time final evaluation

```powershell
ids-tune-trees evaluate-final
ids-tune-trees final-report
```

`evaluate-final` is the only command allowed to predict on the protected 20% test partition. It refits the frozen recipe on the complete 80% development data, serializes and reload-verifies the pipeline, evaluates the test once, and blocks another successful evaluation for the same protected-test fingerprint.

The published project has already completed this step. Its result is final and must not be used to restart tuning. `final-report` is read-only.

## 11. Published evidence

[RESULTS.md](RESULTS.md) explains the actual decisions using the recorded baseline, tree, neural, tuning, stability, and protected-test results. The selected final diagnostic CSV and PNG artifacts are available in [reports/published](reports/published/README.md) without the local MLflow database.

## Application handoff

Model development ends after the frozen pipeline and protected-test result are produced. Runtime serving is owned by the separate [`ids_backend`](../backend/README.md) package, while the temporary replay producer belongs to [`ids_tools`](../tools/README.md). See the [application guide](../docs/APPLICATION.md) for the flow contract, setup, endpoints, and execution commands.

For ad-hoc inspection when local tracking state is available:

```powershell
mlflow ui --backend-store-uri sqlite:///ml/mlflow.db
```

## Implementation and tests

The [source-package guide](src/ids_ml/README.md) documents module ownership. The deeper [tree-tuning guide](src/ids_ml/tree_tuning/README.md) documents tuning dependencies and final-test isolation. The [test guide](../tests/README.md) explains the data-free suite used locally and in GitHub Actions.

```powershell
python -m pytest -q
```

The tests do not require CIC-IDS-2017, a GPU, or existing MLflow or Optuna state. Training-path tests use short synthetic fits and temporary tracking stores instead of running the benchmark suites.
