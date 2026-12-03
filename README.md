# Intrusion Detection System

An end-to-end multiclass network-intrusion detection project using the official CIC-IDS-2017 flow dataset. It includes the complete research path from raw-data inspection to one protected-test evaluation, plus a local application that serves the frozen XGBoost pipeline and classifies replayed or live CICFlowMeter flows as soon as they complete.

The model shipped with the application achieved the following on the original benchmark:

- **0.9602 macro F1** across 15 classes;
- **99.991% binary attack recall**;
- **13.31 ms model-pipeline CPU p99 inference latency**; and
- approximately **51,090 flows per second** in the recorded batch-throughput test.

The [original benchmark report](ml/RESULTS.md) documents the evidence behind the shipped model.

## Project journey and evidence

Follow the revised benchmark in this order. The notebooks retain their outputs and the report includes the recorded scores, so you can read the whole study without training models.

1. [Dataset and feature reference](ml/DATASET.md) — Where do the flows come from, and what do their measurements mean?
2. [Merging the flow files](ml/MERGING_CICIDS2017.md) — How do eight capture files become one reproducible table?
3. [Notebook 1: Data exploration](ml/notebooks/01_data_exploration.ipynb) — Explore the records and investigate their quality.
4. [Notebook 2: Model data preparation](ml/notebooks/02_model_data_preparation.ipynb) — Prepare the data for training and evaluation.
5. [Baseline methodology](ml/BASELINE_METHODOLOGY.md) — Which models do we compare, and how do we judge their predictions?
6. [Baseline screening](ml/reports/baseline_screening.md) — Compare the validation results and see which models they point to next.

**Original benchmark and shipped model.** [Notebook 3](ml/notebooks/03_model_screening_analysis.ipynb), the [published results](ml/RESULTS.md), and the [frozen recipe](ml/final_model_spec.json) belong to the earlier study. Its data partitions differ from the revised benchmark; its scores are not the next round of the comparison above.

## Reproduction

The detailed [machine-learning workflow guide](ml/README.md) gives the environment setup and commands in execution order. The raw and processed datasets, local MLflow and Optuna stores, generated reports, and native booster backup remain local. The frozen multiclass Joblib model required by the application is committed.

The committed notebooks retain their outputs, and [published result artifacts](ml/reports/published/README.md) expose the final diagnostics without requiring the local tracking database.

The [application guide](docs/APPLICATION.md) is the entry point for running the frozen model through the local FastAPI and React application.

## Repository layout

```text
.
|-- ml/
|   |-- DATASET.md                 # Dataset provenance and feature dictionary
|   |-- METRICS.md                 # Evaluation metric definitions
|   |-- MERGING_CICIDS2017.md       # Verified raw-data merge
|   |-- BASELINE_METHODOLOGY.md     # Revised screening design
|   |-- RESULTS.md                 # Original benchmark and final results
|   |-- final_model_spec.json      # Frozen final XGBoost recipe
|   |-- data/                      # Ignored raw and processed datasets
|   |-- notebooks/
|   |   |-- 01_data_exploration.ipynb
|   |   |-- 02_model_data_preparation.ipynb
|   |   `-- 03_model_screening_analysis.ipynb
|   |-- src/ids_ml/                # Model-development package
|   |-- reports/                   # Revised baseline report and published diagnostics
|   |-- models/                    # Frozen model plus ignored local artifacts
|-- backend/                       # FastAPI, model inference, and SQLite runtime
|   `-- src/ids_backend/
|-- tools/                         # Synthetic completed-flow replay utility
|   `-- src/ids_tools/
|-- integrations/cicflowmeter/     # Tested Windows live-capture distribution
|-- tests/                         # Synthetic and repository-contract tests
|-- frontend/                      # React flow dashboard
|-- docs/APPLICATION.md            # Application architecture and commands
|-- pyproject.toml
`-- LICENSE
```

## Flow-level application

The former CSV watcher and Node API have been replaced by one Python serving path using the final 15-class pipeline. Synthetic replay and the bundled live CICFlowMeter integration both send one completed flow at a time. FastAPI validates and predicts, SQLite stores results, Server-Sent Events publish updates, and React displays backend-calculated statistics.

```text
Synthetic replay ---+
                    +-> FastAPI -> final XGBoost pipeline -> SQLite -> live dashboard
Live CICFlowMeter --+
```

See the [application guide](docs/APPLICATION.md) for the shared backend and dashboard workflow, or the [live integration guide](integrations/cicflowmeter/README.md) to start direct Windows capture. Live classification occurs after a flow terminates or times out; it does not inspect unfinished flows or block traffic.

## Tests

The data-free test suite runs locally with:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
```

GitHub Actions runs the Python tests and compilation checks plus the dashboard lint and production build on a clean hosted environment after pushes and pull requests. The tests fit small models on synthetic data; CI does not download CIC-IDS-2017, run the full benchmarks, require a GPU, or access the protected test set.

## License and attribution

Copyright © 2026 Adam Zouari.

The original project material is licensed under [PolyForm Strict License 1.0.0](LICENSE). Use is permitted for the purposes defined in the license, including noncommercial use; modification and redistribution are not permitted under its grant.

Third-party components retain their own licenses. CICFlowMeter retains its included [MIT license](integrations/cicflowmeter/CICFlowMeter-LICENSE.txt). CIC-IDS-2017 is not covered by this repository's license and should be cited separately; see [ml/DATASET.md](ml/DATASET.md).
