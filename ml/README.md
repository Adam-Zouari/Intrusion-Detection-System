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

Download the official CIC-IDS-2017 flow CSV exports and concatenate them without cleaning into:

```text
ml/data/raw/cicids2017_merged.csv
```

This source file remains local and uncommitted. [DATASET.md](DATASET.md) records its provenance and feature meanings.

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

The initial screening command reads the training and validation files directly, so every configuration uses the split made in Notebook 2. It checks both files against the SHA-256 fingerprints recorded in `partition_manifest.json` before consulting MLflow. If the manifest is missing or the files no longer match it, rerun Notebook 2 to recreate the exports and manifest together. Screening neither recreates the split nor opens the test file. The later challenger, tuning, and final-evaluation commands still use the historical benchmark; they have not been migrated to these exports.

## 5. Model-screening rounds

The revised baseline round tests six models on all 71 features. Dummy runs once; SGD, Decision Tree, Random Forest, Histogram Gradient Boosting, and the scikit-learn MLP each run unweighted and with balanced class weights. This gives **11 configurations**. We keep `Protocol` as one source column and one-hot encode it inside each pipeline, so the same transformation runs during fitting and inference.

```powershell
ids-run-baselines --smoke
ids-run-baselines
```

`--smoke` checks all selected configurations on a small class-preserving sample and exits without full training or MLflow runs. A full invocation runs the same check before each pending fit, so there is no need to run both commands. If one configuration fails its check, the others still run, and the command returns a nonzero exit status to signal incomplete work.

Each baseline configuration has one experiment fingerprint derived from the verified development files and its fitting recipe. Screening skips a configuration only if that fingerprint appears on a finished MLflow run with Macro F1. For example, changing the MLP batch size changes the fingerprints for its two configurations and leaves the other nine unchanged. The screening leaderboard and CSV show the latest successful result for each requested recipe, even if a different recipe ran more recently. Older runs without a fingerprint remain in MLflow but cannot skip a fit. Use `--rerun` to repeat an unchanged experiment deliberately.

The scikit-learn MLP stays on CPU. Like the PyTorch challengers, it reserves a stratified 10% holdout from its own training partition for early stopping. The scaler and any balanced weights are fitted only on the remaining inner-training rows. Both weighting modes select the epoch using unweighted macro F1 across the fixed 15 labels. The earliest highest-scoring epoch is retained; patience resets on an improvement of at least `1e-4` over the last qualifying score. A fresh model and preprocessor then fit all fitting rows for that epoch count, with balanced weights recalculated when applicable. The outer validation set is scored only after refitting.

Selection logs loss, inner Macro F1, and elapsed time per epoch in the terminal and MLflow. `best_epoch` records the chosen epoch; `epochs_trained` records how many epochs selection attempted. Refit logs loss and duration under separate names. The run context includes both inner split fingerprints and their per-class support. See [METRICS.md](METRICS.md) for the timing boundaries.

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

New training runs record the workflow command as **Source**, use the effective Git user name for **Created by** if configured, and include Git revision and an `environment.json` artifact. Without a Git name, MLflow supplies the creator. Search trials, verification/stability fits, and final refits use the same tracking. Memory is recorded per fit when observable, with measurement method and scope recorded alongside it. Earlier runs without telemetry are not backfilled.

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

These commands report existing MLflow records; they do not train or score models. `--round baseline` shows the revised benchmark by default. To view the historical 21-configuration baseline by itself, pass its logged `--dataset-version "sha256:…"`. A multi-round comparison uses only runs with matching data and split fingerprints, so historical challengers are not compared with revised baselines.

`ids-show-results --round baseline` shows the latest successful run for each configuration name on the selected data, regardless of recipe. By contrast, the table printed by `ids-run-baselines` shows the latest successful result for each recipe requested in that invocation.

The terminal and generated CSV use the same columns and rank by Macro F1. The run name identifies the row, for example `screening_mlp_balanced`. FPR and Binary Attack Recall are displayed as percentages; their MLflow values remain fractions. Peak VRAM is omitted for CPU-only comparisons; other unavailable measurements stay blank.

For the revised baseline, CPU p50, p95, and **Throughput (flows/s)** come from the same warmed-up loop of one-flow predictions. This matches how the live IDS calls the model without measuring HTTP, queueing, or storage. Validation still predicts all rows in one call. Its observed batch rate is a separate scalar in the MLflow run's **Metrics** section (`validation_batch_throughput_flows_per_second`), not a leaderboard column. Historical reports label the old 10,000-flow measurement as batch throughput; older revised runs leave the single-flow column blank.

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
