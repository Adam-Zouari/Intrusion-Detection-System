# Model-Evaluation Metrics

This document defines the metrics used to evaluate and compare the multiclass intrusion-detection models in this project. **Macro F1 is the only primary model-selection metric.** All other measurements provide class-level, diagnostic, operational, or reference information.

## Multiclass counting convention

For a class $c$, its metrics are calculated using a one-vs-rest view:

- **True positives ($TP_c$)**: samples whose true label and predicted label are both $c$.
- **False positives ($FP_c$)**: samples predicted as $c$ whose true label is another class.
- **False negatives ($FN_c$)**: samples whose true label is $c$ but that are predicted as another class.
- **Support ($N_c$)**: the number of samples in the evaluated partition whose true label is $c$, so $N_c = TP_c + FN_c$.

These definitions apply independently to `BENIGN` and to every attack class.

## Primary model-selection metric

### Macro F1

For each class $c$, calculate its precision, recall, and F1 score:

$$
P_c = \frac{TP_c}{TP_c + FP_c}
$$

$$
R_c = \frac{TP_c}{TP_c + FN_c}
$$

$$
F1_c = \frac{2P_cR_c}{P_c + R_c}
     = \frac{2TP_c}{2TP_c + FP_c + FN_c}
$$

For $K$ classes, macro F1 is the unweighted mean of their individual F1 scores:

$$
\text{Macro F1} = \frac{1}{K}\sum_{c=1}^{K} F1_c
$$

The fixed set of dataset classes defines $K$. When a precision, recall, or F1 denominator is zero, the corresponding class score is recorded as 0 so every run follows the same convention.

Every class contributes equally, regardless of how many samples it contains. This makes macro F1 suitable for the highly imbalanced CIC-IDS-2017 dataset: a model cannot obtain a strong primary score merely by performing well on `BENIGN` and frequent attack classes. It must balance precision and recall across all classes.

Macro F1 must be used to select and rank models on development validation splits. After one configuration is frozen, macro F1 is calculated once on the protected test set to report its final generalization result; that result must not be used to restart model selection.

A rare class can make macro F1 unstable because its class-level score is based on very few examples. Macro F1 must therefore be read together with per-class scores and support. A poor score for a tiny class is important, but the small support means that its exact value has greater uncertainty.

### Macro Precision and Macro Recall

Macro Precision averages the 15 per-class precision scores; Macro Recall averages the 15 per-class recall scores. Both use the same label order and zero-division convention as Macro F1. They help explain why balanced training changes the ranking: it may recognize more examples across classes while assigning some labels less precisely. Neither metric changes the ranking rule, and Macro F1 remains the mean of the per-class F1 scores.

## Per-class metrics

### Precision

$$
P_c = \frac{TP_c}{TP_c + FP_c}
$$

Precision answers: *Of all flows predicted as class $c$, how many actually belong to that class?* Low precision means that the model raises many incorrect alerts for that class.

### Recall

$$
R_c = \frac{TP_c}{TP_c + FN_c}
$$

Recall answers: *Of all flows that truly belong to class $c$, how many did the model identify correctly?* Low recall for an attack class means that many occurrences of that attack are missed or assigned to another class.

### F1

$$
F1_c = \frac{2P_cR_c}{P_c + R_c}
$$

Per-class F1 summarizes the balance between false alerts and missed or misclassified instances for one class. It is useful for finding attack families on which a model is weak even when its overall macro F1 is competitive.

### Support

$$
N_c = TP_c + FN_c
$$

Support is not a performance score. It provides the sample count needed to interpret the reliability of each per-class result. Scores based on very small support can change substantially after only a few predictions.

Per-class precision, recall, F1, and support must be recorded for every class.

## Secondary alert diagnostics

For these two diagnostics, we treat any attack as positive and `BENIGN` as negative. The multiclass scores still require the exact label; the alert diagnostics ask only whether the flow was flagged.

### False-positive rate (FPR)

FPR is the number of truly benign flows predicted as any attack, divided by all truly benign flows. It is therefore `1 − BENIGN recall` when benign support is nonzero. An IDS can detect more attacks by flagging more traffic, so FPR shows how much benign traffic also raises an alert.

### Binary attack-detection recall

Using the same attack-versus-benign grouping as FPR, binary attack recall measures the fraction of true attack flows that were flagged:

$$
\text{Binary attack recall}
= \frac{TP_{attack}}{TP_{attack} + FN_{attack}}
$$

Here, $TP_{attack}$ is an attack flow predicted as any attack class, while $FN_{attack}$ is an attack flow predicted as `BENIGN`.

This measures whether the IDS detects malicious traffic at all. If the true class is `DoS Hulk` but the prediction is `DDoS`, binary attack-detection recall counts the flow as detected. The per-class recall for `DoS Hulk`, however, counts it as a miss because the exact attack family was incorrect. This metric is secondary because it does not measure the correctness of attack-family classification, and frequent attacks can dominate its value.

## Reference metric

### Accuracy

$$
\text{Accuracy} = \frac{\text{number of exactly correct predictions}}{\text{total number of predictions}}
$$

A prediction is correct only when it matches the exact multiclass label. Accuracy provides a familiar overall reference, but it must not be used to select models because the majority classes can dominate it and hide weak performance on rare attacks.

## Diagnostic artifacts

### Raw confusion matrix

The raw multiclass confusion matrix contains sample counts:

- Rows represent true classes.
- Columns represent predicted classes.
- Diagonal cells are correct predictions.
- Off-diagonal cell $(i, j)$ counts samples of true class $i$ predicted as class $j$.

It shows the absolute number of errors and which attack families the model confuses. Large classes naturally produce larger counts, so the raw matrix must be considered together with the row-normalized matrix.

### Row-normalized confusion matrix

Each raw matrix cell is divided by the total of its true-class row:

$$
C^{normalized}_{i,j} = \frac{C_{i,j}}{\sum_j C_{i,j}}
$$

Each non-empty row therefore sums to 1. The diagonal value for a class is its recall, and each off-diagonal value is the fraction of that true class assigned to another class. Row normalization makes error patterns comparable across classes with very different support.

## Operational measurements

Operational measurements must be collected under documented, consistent conditions so model comparisons are meaningful. Record the hardware, software versions, test-set size, batch size, number of timed repetitions, and whether CPU or GPU execution was used.

### Training time

Training time is the elapsed wall-clock time, in seconds, required to fit the complete trainable pipeline on the training data. It includes fitted preprocessing and model fitting, but excludes dataset loading, exploratory analysis, and test-set evaluation.

Optuna reports the estimated standalone fit cost as `training_time_seconds`: shared preprocessing time plus the individual booster fit. The shared preprocessing actually runs once per search invocation; summing those estimates across trials overcounts study time.

### Training memory

- `peak_training_ram_mib`: sampled peak resident memory (RSS, or working set on Windows) of the training process during the fit. This includes memory already resident when the fit starts but excludes separate child processes. A sampled peak can miss short spikes.
- `peak_training_vram_mib`: for PyTorch CUDA, the peak allocated according to PyTorch's allocator; for native CUDA training, the sampled GPU memory attributed to this process when available. These measurements do not have the same scope.
- `peak_training_vram_reserved_mib`: PyTorch's peak reserved CUDA allocator memory, including allocations kept in the allocator cache.
- `peak_training_device_vram_mib`: sampled peak device-wide GPU memory, where available. It includes other processes and is not a substitute for process or allocator memory.

The measurement window covers fitted preprocessing, epoch selection (including its inner validation), and refitting when they occur inside the fit. It ends before the fitted model is evaluated on the outer validation or test partition, benchmarked, plotted, or serialized. Each Optuna trial has a separate booster-fit window and starts with the shared matrices already resident. CPU runs have no CUDA memory measurement. See the recorded method and scope before comparing memory numbers; missing values are not zeros.

### Baseline fit diagnostics

The CPU baseline reports `epochs_trained` for SGD and MLP and `boosting_rounds_trained` for Histogram Gradient Boosting, all from the fitted estimator's `n_iter_`. MLP also records each point in scikit-learn's `loss_curve_` as `training_loss` at a one-based epoch step. Logging runs after the timed fit. The baseline MLP does not score an inner validation set or refit; the challenger diagnostics below describe a different training procedure.

### Neural challenger epoch diagnostics

Selection logs `training_loss`, `inner_validation_macro_f1`, and `epoch_duration_seconds` after each epoch. Selection duration includes the inner-validation prediction and scoring. Fixed-epoch refitting logs `refit_training_loss` and `refit_epoch_duration_seconds`; refitting does not score the stopping set. Epoch duration excludes the terminal and MLflow logging itself.

The run summary records the selected epoch, number of attempted selection epochs, best observed inner macro F1, inner macro F1 at the selected epoch, `epoch_selection_time_seconds`, and `final_refit_time_seconds`. The stage totals include preprocessing and library bookkeeping within the stage. Dividing a stage total by its epoch count does not reproduce the direct epoch timing.

### Single-flow prediction latency

Single-flow latency measures the complete path for one flow through **all fitted preprocessing transformations and model prediction**. After warm-up runs, collect enough repeated measurements to report:

- **p50 latency**: the median; half of predictions complete at or below this time.
- **p95 latency**: 95% of predictions complete at or below this time.
- **p99 latency**: 99% of predictions complete at or below this time and represents rarer slow responses.

Record all three in milliseconds. The screening leaderboard shows p50 and p95 to compare typical and slower predictions; p99 remains available in MLflow. Use the same input preparation, execution environment, warm-up procedure, and repetition count for every model.

### Throughput

$$
\text{Throughput} = \frac{\text{number of flows predicted}}{\text{elapsed prediction time in seconds}}
$$

The baseline leaderboard reports **single-flow throughput** because the live IDS predicts one completed flow per request. Each configuration uses the same sample of up to 1,000 validation rows, drawn without replacement with seed 42. After 50 warm-up calls, we time the same loop used for single-flow latency and divide the sample size by the loop's total elapsed time. Each prediction call receives one flow. The run context records the procedure and actual sample size; the report checks that the selected runs used the same procedure and CPU environment before displaying performance measurements together.

Offline validation has a different workload: all its flows are available at once. We divide the validation row count by the time spent in the existing batched prediction call, excluding metric calculation and artifact generation. This observed rate is logged separately in MLflow and does not appear on the screening leaderboard. It requires no additional predictions.

Both rates include fitted preprocessing and model prediction, but exclude HTTP, queueing, and storage. The historical workflows still use `throughput_flows_per_second` for their dedicated 10,000-flow batch benchmark. That measurement is distinct from both revised baseline rates.

### Finalist pipeline size

Pipeline size is the size in MiB of the serialized, deployment-ready artifact containing the fitted preprocessing and model. Record it for finalist models so storage and loading costs are compared using the actual deployable pipelines rather than model estimators alone.

## MLflow logging convention

Log scalar values with these exact names:

| Measurement | MLflow metric name |
|---|---|
| Macro F1 | `macro_f1` |
| Macro Precision | `macro_precision` |
| Macro Recall | `macro_recall` |
| False-positive rate on benign flows | `benign_false_positive_rate` |
| Accuracy | `accuracy_reference` |
| Binary attack-detection recall | `binary_attack_recall` |
| Training time in seconds | `training_time_seconds` |
| Single-flow p50 latency in milliseconds | `latency_p50_ms` |
| Single-flow p95 latency in milliseconds | `latency_p95_ms` |
| Single-flow p99 latency in milliseconds | `latency_p99_ms` |
| Single-flow throughput in flows per second (revised baseline); dedicated batch throughput (historical workflows) | `throughput_flows_per_second` |
| Full-validation batch throughput in flows per second (revised baseline only) | `validation_batch_throughput_flows_per_second` |
| Serialized finalist pipeline size in MiB | `model_size_mib` |

Log the complete per-class precision, recall, F1, and support report as an MLflow artifact. Log both the raw and row-normalized confusion matrices as MLflow artifacts for every evaluated model. The scalar `macro_f1` remains the only metric used for primary model selection.

Classification scores are stored as fractions. The screening leaderboard shows the macro scores on the 0–1 scale and displays FPR and Binary Attack Recall as percentages. Its time and memory headers give the units; Peak VRAM is omitted for CPU-only comparisons.

## Boosting-tuning diagnostics

The XGBoost and LightGBM tuning studies also record the following diagnostics. They explain training behavior and early stopping; they do not replace macro F1 as the sole optimization and model-selection metric.

| Measurement | MLflow name or artifact column |
|---|---|
| Optuna objective at the retained iteration | `tuning_objective_macro_f1` |
| Inner-validation multiclass log loss at the retained iteration | `inner_validation_log_loss` |
| Lowest observed inner-validation multiclass log loss | `best_validation_log_loss` |
| Training-monitor multiclass log loss at the retained iteration | `training_monitor_log_loss` |
| Booster-only fitting time, excluding the shared preprocessing fit | `booster_training_time_seconds` |
| Shared preprocessing duration, recorded for context on each trial | `shared_preprocessing_time_seconds` |
| Iteration with the highest inner-validation macro F1 | `best_macro_iteration` |
| Iteration with the lowest inner-validation log loss | `best_loss_iteration` |
| Fixed iteration count used for a verification refit | `selected_boosting_iterations` |
| Per-iteration inner-validation macro F1 | `inner_validation_macro_f1` in `tuning/iteration_history.csv` |
| Per-iteration inner-validation log loss | `inner_validation_log_loss` in `tuning/iteration_history.csv` |
| Per-iteration training-monitor log loss | `training_monitor_log_loss` in `tuning/iteration_history.csv` |
| Per-iteration elapsed time | `iteration_time_seconds` in `tuning/iteration_history.csv` |

The training-monitor sample is selected reproducibly from inner-training rows. It is never used to select parameters. Early-stopping patience resets when either inner-validation macro F1 improves by at least `1e-4` or inner-validation log loss decreases by at least `1e-5`. The retained model iteration is always the iteration with the highest observed inner-validation macro F1; the best-loss iteration is saved only as a diagnostic comparison.
