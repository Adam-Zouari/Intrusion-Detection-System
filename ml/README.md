# Machine-learning workflow

This guide covers installation and commands. For the revised study, follow the [project reading path](../README.md#project-journey-and-evidence); the [original results](RESULTS.md) describe the separate benchmark behind the shipped model.

The raw and processed datasets, MLflow and Optuna databases, generated reports, native booster backup, and non-final model artifacts remain local and uncommitted. The frozen multiclass Joblib model used by the application is committed. The notebooks retain their executed outputs, and selected final diagnostics are published under `reports/published/`.

## 1. Environment setup

We ran both data notebooks on Windows x64 with Python 3.10.11. The [benchmark constraints](constraints-benchmark.txt) pin the main libraries used to read the CSV, write Parquet files, split the data and run the CPU baselines. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -c ml/constraints-benchmark.txt -e ".[dev]"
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

The [merge guide](MERGING_CICIDS2017.md) explains how to assemble the eight original labeled-flow exports into `ml/data/raw/cicids2017_merged.csv`. Notebook 1 checks the file against the reference checksum before reading it. If you have a CSV from an earlier merge, back it up and regenerate it from the original archive.

## 3. Data exploration and cleaning

Notebook 1 is executed with:

```powershell
jupyter lab ml/notebooks/01_data_exploration.ipynb
```

Notebook 1 explores the records and writes the cleaned table to:

```text
ml/data/processed/cicids2017_cleaned.parquet
```

Notebook 1 checks the exported measurements against one another before comparing records. It rebuilds packet-length statistics from the two directions, marks unavailable measurements as missing and removes unreliable or repeated features. The [feature dictionary](DATASET.md#feature-dictionary) distinguishes the source fields from their cleaned values. When replacing an older export, rerun Notebooks 1 and 2 in order so the partitions and manifest describe the same data.

The **published benchmark** and the frozen model use 71 source features, including ten TCP flag counters. To reproduce the published workflow, use revision `5425709` in a separate checkout with the CSV prepared at revision `af90383` using pandas 2.3.3.

## 4. Preparing the model data

Notebook 2 is executed with:

```powershell
jupyter lab ml/notebooks/02_model_data_preparation.ipynb
```

Notebook 2 checks that rows with identical features agree on the label, then keeps one row per distinct combination. It saves the partitions under `ml/data/processed/` as `cicids2017_train.parquet`, `cicids2017_validation.parquet`, and `cicids2017_test.parquet`. Each file contains the 52 features and `Label`, with no index or split column. Unavailable measurements remain missing in these files. Notebook 1’s cleaned Parquet remains unchanged.

The initial screening command reads the training and validation files directly, so every configuration uses the split made in Notebook 2. Before consulting MLflow, it verifies both file SHA-256 digests and their combined `train_validation_fingerprint` against `partition_manifest.json`. If the manifest is missing the combined fingerprint or the files no longer match, rerun Notebook 2 to recreate the exports and manifest together. Screening neither recreates the split nor opens the test file. The challenger, tuning, and final-evaluation commands still use the historical benchmark.

## 5. Model-screening rounds

The [baseline methodology](BASELINE_METHODOLOGY.md) explains the candidates, weighting choices, and evaluation measures. The commands below run the benchmark; the [baseline report](reports/baseline_screening.md) explains the recorded results.

```powershell
ids-run-baselines --smoke
ids-run-baselines
```

`--models` and `--weighting-modes` narrow the selection; the baseline feature set is fixed. `--smoke` checks the selected configurations on a small class-preserving sample from the verified exports and exits without full training or MLflow runs. A full invocation runs the same check before each pending run, so there is no need to run both commands. If one configuration fails its check, the others still run, and the command returns a nonzero exit status to signal incomplete work. `--rerun` applies only to full runs and cannot be combined with `--smoke`.

New runs go to the `baseline-screening` experiment. Its `configuration_fingerprint` identifies the verified development files, active training settings, preprocessing, timing procedure, and CPU environment. Screening skips a configuration only when its fingerprint matches a finished run with a valid Macro F1. Changing the MLP batch size changes both MLP fingerprints and leaves the other nine unchanged; changing the CPU environment can invalidate all eleven. The screening leaderboard shows the latest successful result for each requested recipe, even if a different recipe ran more recently. Use `--rerun` to repeat an unchanged recipe deliberately.

The scikit-learn MLP fits all exported training rows once. The network uses two hidden layers (128 and 64 units), Adam, batch size 2,048, initial learning rate 0.001, and L2 regularization of 0.0001. With `early_stopping=False`, scikit-learn monitors training loss with a tolerance of 0.0001 and patience of five epochs, up to 100 epochs. No inner holdout or refit is needed, and validation is scored only after fitting. MLflow records the actual epoch count and the native training-loss curve after the timed fit. See [METRICS.md](METRICS.md) for the timing boundaries.

To rerun just the two MLP configurations deliberately:

```powershell
ids-run-baselines --models mlp --rerun
```

`Run group: 2/2 runs completed.` confirms that both MLP runs finished in this invocation. If a rerun fails, the leaderboard can still show an earlier successful run of the same recipe.

Baseline runs record the workflow command as **Source**, Git revision and dirty status when available, and the Git user name (or local user name) as **Created by**. MLflow's Dataset Inputs list the verified training and validation exports as metadata references; no files are uploaded. The `environment.json` artifact records the CPU, OS, package versions, and native thread pools. Memory is recorded per fit when observable. Earlier runs are not backfilled.

### Original benchmark commands

These commands use the original benchmark partitions, not the revised Notebook 2 exports:

```powershell
ids-run-trees
```

The neural families that produced the eight completed configurations in the published investigation execute with:

```powershell
ids-run-neural --models mlp resnet
```

The larger neural matrix was stopped midway. FT-Transformer and TabNet required substantial computation while their monitored validation behavior showed no meaningful improvement. This was a resource-allocation decision, not proof that those architectures can never perform well.

## 6. Screening-results investigation

For the revised study, see [baseline screening](reports/baseline_screening.md). To inspect the **original benchmark** instead, open its read-only notebook:

```powershell
jupyter lab ml/notebooks/03_model_screening_analysis.ipynb
```

It compares the completed screening evidence in decision order and contains no training or protected-test evaluation. Its conclusion hands off XGBoost and LightGBM to tuning.

The [recorded baseline](reports/baseline_screening.md) used the merge from revision `af90383` with pandas 2.3.3. The current workflow preserves the original decimal text and the en dashes in the Web Attack labels. Removing the TCP flag counters also changes which records match, so the partitions and their fingerprints differ. To view the earlier scores in an MLflow store containing those runs:

```powershell
ids-show-results --round baseline --dataset-version d33dcdca56176701d0afeae1507b8f01dc81a1a8d4d32e80334d1b4f40ddd814
```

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
