# Model-Evaluation Metrics

We use the benchmark metrics both to compare models and to understand the differences between them. A higher overall score tells us which model ranked better, but not which attacks it recognized more reliably, whether it raised fewer false alarms, or how quickly it classified a flow. This guide explains what each metric measures, how we calculate it, and how to interpret it when reading the results.

| Question | Measurements | How to read them |
|---|---|---|
| How well does the model distinguish the 15 labels? | Macro F1 | Higher is better. This alone determines the ranking. |
| Which labels does it miss or assign too often? | Macro and per-class precision and recall, per-class F1, support, confusion matrices | Compare missed cases with incorrect predictions; use class counts to judge how much evidence there is. |
| Would the flow raise an alert? | Benign FPR and Binary Attack Recall | Fewer false alerts and more detected attacks are desirable; either rate alone can hide a bad trade-off. |
| How quickly can the pipeline classify a completed flow? | CPU latency and sequential throughput | Lower latency and more flows per second are better on the same workload and hardware. |
| How expensive was the fit? | Training time and peak training memory | Seconds and MiB describe resource cost, not prediction quality. |

## Per-class metrics

To evaluate one label, say XSS, we ask a yes-or-no question: **is this flow XSS?** A *positive* prediction means the model says XSS; a *negative* prediction means it chose any other label. Comparing that answer with the actual label gives four possible outcomes:

| Outcome | What it means for XSS | Example: actual → predicted |
|---|---|---|
| True positive (TP) | The flow is XSS, and the model recognizes it. | XSS → XSS |
| False positive (FP) | The flow is not XSS, but the model calls it XSS. | BENIGN → XSS |
| True negative (TN) | The flow is not XSS, and the model does not call it XSS. | DDoS → DDoS |
| False negative (FN) | The flow is XSS, but the model gives it another label. | XSS → DDoS |

These counts depend on the label we ask about. An XSS flow predicted as DDoS is a false negative for XSS **and** a false positive for DDoS.

### Precision

Precision asks: when the model predicts class $c$, how often is it right?

$$
P_c = \frac{TP_c}{TP_c + FP_c}
$$

For example, if eight flows are predicted as XSS and six really are XSS, precision is **6/8 = 75%**. If a model never predicts a label, we record its precision as zero.

### Recall

Recall asks: of the flows that truly belong to class $c$, how many did the model recognize?

$$
R_c = \frac{TP_c}{TP_c + FN_c}
$$

For example, if ten flows really are XSS and six are recognized, recall is **6/10 = 60%**. The four missed XSS flows count against recall regardless of which other labels they received.

### F1

F1 balances two kinds of error for a class: assigning its label to the wrong flows and missing flows that belong to it. It is the harmonic mean of precision and recall when they are not both zero:

$$
F1_c = \frac{2P_cR_c}{P_c + R_c}
$$

We can also calculate it directly from the counts:

$$
F1_c = \frac{2TP_c}{2TP_c + FP_c + FN_c}
$$

Suppose a model correctly labels six XSS flows, wrongly calls two other flows XSS, and misses four actual XSS flows. Its **XSS F1 is 12/(12 + 2 + 4) ≈ 0.667**. If a model misses every XSS flow and never predicts XSS, the count-based formula gives zero.

### Support

Support is the number of actual examples of a class in the evaluated partition: $N_c = TP_c + FN_c$. If ten validation flows are labeled XSS, their **support is 10**, whether the model recognizes all ten or none.

## Multiclass scores

### Macro F1

We rank models by the mean of the class F1 scores. With $K$ labels, each label contributes one score: we calculate F1 **before** averaging, not from the averages of precision and recall.

$$
\text{Macro F1} = \frac{1}{K}\sum_{c=1}^{K} F1_c
$$

For example, suppose a three-class classifier has F1 scores of 0.981 for BENIGN, 0.667 for XSS, and 0.870 for DDoS. Its **Macro F1 is (0.981 + 0.667 + 0.870) / 3 ≈ 0.839**. Each class contributes one score regardless of its size.

In the current split, $K = 15$ and the validation partition contains two Heartbleed flows. If we raise no false Heartbleed alerts, detecting both gives that class an F1 of 1. Detecting only one gives an F1 of 2/3. With the other class scores held fixed, that one miss would lower Macro F1 by about 0.022. A perfect score based on two examples tells us much less about reliable detection than the same score based on hundreds.

### Macro Precision

Macro Precision asks how reliable the predicted labels are when each label receives equal weight. We calculate precision for each of the $K$ classes, then average:

$$
\text{Macro Precision} = \frac{1}{K}\sum_{c=1}^{K} P_c
$$

For example, if predictions labeled BENIGN are correct about 99% of the time, XSS predictions 75%, and DDoS predictions about 77%, **Macro Precision is (99% + 75% + 77%) / 3 ≈ 84%** using those rounded values. Each label counts once, however often the model predicts it.

### Macro Recall

Macro Recall asks how much of each class the model recognizes. We calculate recall for each of the $K$ classes, then average. In this multiclass setting, that average is also called **balanced accuracy**:

$$
\text{Macro Recall} = \frac{1}{K}\sum_{c=1}^{K} R_c
$$

For example, if a model recognizes 97.5% of benign flows, 60% of XSS flows, and 100% of DDoS flows, **Macro Recall is (97.5% + 60% + 100%) / 3 ≈ 85.8%**. The XSS recall contributes as much to this average as the benign recall, even if benign flows are far more common.

### Accuracy

Accuracy asks how often the model predicts the exact label. Unlike the macro scores, it gives equal weight to each **flow**, not each class:

$$
\text{Accuracy} = \frac{\text{number of flows with the correct label}}{\text{total number of evaluated flows}}
$$

If a model correctly classifies 94 of 100 flows, its **accuracy is 94%**. Mistaking XSS for DDoS counts as an error even though both are attacks.

We keep accuracy as a reference, not as a ranking metric. On the actual validation partition, the most-frequent baseline achieved 80.46% accuracy by predicting BENIGN for every flow, without detecting a single attack.

## Alert diagnostics

For an alert, we ask a different yes-or-no question: **is this flow an attack?** Here *positive* means any attack and *negative* means BENIGN. An XSS flow flagged as DDoS is therefore a true positive for alerting, even though the predicted attack label is wrong.

### Benign false-positive rate (FPR)

Benign FPR asks how often benign traffic raises a false alarm:

$$
\text{Benign FPR} = \frac{FP}{FP + TN} = \frac{\text{benign flows flagged as attacks}}{\text{all actual benign flows}}
$$

If two of 80 benign flows raise alerts and the other 78 do not, **Benign FPR is 2/80 = 2.5%**. The denominator is all benign flows, not all alerts.

### Binary attack-detection recall

Binary Attack Recall asks how many real attacks raise an alert, regardless of which attack label the model predicts:

$$
\text{Binary Attack Recall} = \frac{TP}{TP + FN} = \frac{\text{attack flows flagged as attacks}}{\text{all actual attack flows}}
$$

If 20 flows are attacks and the model flags 19 but calls one benign, **Binary Attack Recall is 19/20 = 95%**.

## Confusion matrices

### Raw confusion matrix

A raw confusion matrix counts predictions by actual label (rows) and predicted label (columns). A cell $C_{ij}$ is the number of flows with actual label $i$ and predicted label $j$. In this example, the XSS row shows that six XSS flows were recognized, one was missed as benign, and three were mistaken for DDoS.

| Actual / Predicted | BENIGN | XSS | DDoS |
|---|---:|---:|---:|
| BENIGN | 78 | 2 | 0 |
| XSS | 1 | 6 | 3 |
| DDoS | 0 | 0 | 10 |

### Row-normalized confusion matrix

$$
\widetilde{C}_{ij}
= \frac{C_{ij}}{\sum_{k=1}^{K} C_{ik}}
= \frac{\text{flows with actual label } i \text{ and predicted label } j}{\text{all flows with actual label } i}
$$

The sum runs across the $K$ predicted labels in row $i$. Dividing by that row total lets us compare classes even when one has many more flows than another. MLflow stores the fractions; the table shows them as percentages, with correct predictions in bold.

| Actual / Predicted | BENIGN | XSS | DDoS |
|---|---:|---:|---:|
| BENIGN | **97.5%** | 2.5% | 0% |
| XSS | 10% | **60%** | 30% |
| DDoS | 0% | 0% | **100%** |

Read across the XSS row: of ten actual XSS flows, six were predicted as XSS. The cell at **row XSS, column XSS** is therefore **6/10 = 60%**. That is exactly what XSS recall measures. Reading the diagonal from top left to bottom right gives recall for each class: 97.5% for BENIGN, 60% for XSS, and 100% for DDoS. The other cells in each row show where the missed flows went.

## Operational measurements

The same model can give different timing results on different hardware or when flows are supplied in batches rather than individually. We compare like workloads and distinguish the cost of fitting the pipeline from the cost of predicting with it.

### Single-flow prediction latency

After warm-up, we measure how many milliseconds the fitted pipeline takes to predict one flow at a time. Two percentiles describe the typical call and the slower ones:

- **p50** is the median: half the predictions finished in this time or less.
- **p95** shows the slower end: 95% finished in this time or less.

For example, if p50 is 2 ms and p95 is 8 ms, a typical prediction takes about 2 ms, and about 95 in 100 finish within 8 ms. MLflow also records p99: a p99 of 10 ms means about 99 in 100 finish within 10 ms. Only p50 and p95 appear on the leaderboard.

### Throughput

$$
\text{Throughput (flows/s)} = \frac{\text{number of flows predicted}}{\text{elapsed prediction time in seconds}}
$$

The live IDS classifies one completed flow at a time, so we measure throughput the same way. After warm-up, we pass flows to the fitted pipeline one at a time and divide the number of flows by the total elapsed time. For example, 1,000 flows in 5 seconds gives **200 flows/s**. This includes preprocessing and prediction, but not HTTP, queueing, or storage.

For offline scoring, we time one prediction call on the entire validation batch. Scoring 10,000 flows in one second gives **10,000 flows/s in batch**, not 10,000 individual requests per second.

### Training time

Training time is the elapsed time for the complete fitting step. We start the timer before preparing any weights or labels the model needs and stop it after fitting and checking the pipeline, before making predictions on the validation data. If fitting takes 30 seconds and validation prediction takes another 5 seconds, we report a training time of **30 seconds**.

### Training memory

Peak training RAM is the **maximum observed memory use of the training process during fitting**, in MiB. If the process starts at 3,000 MiB and the highest reading is 4,200 MiB, we report **4,200 MiB**.

## MLflow logging convention

The baseline records these evaluation measurements:

| Measurement | MLflow metric name |
|---|---|
| Macro F1 | `macro_f1` |
| Macro Precision | `macro_precision` |
| Macro Recall | `macro_recall` |
| Benign false-positive rate | `benign_false_positive_rate` |
| Accuracy | `accuracy_reference` |
| Binary attack-detection recall | `binary_attack_recall` |
| Training time in seconds | `training_time_seconds` |
| Peak training RAM in MiB | `peak_training_ram_mib` |
| Single-flow p50 latency in milliseconds | `latency_p50_ms` |
| Single-flow p95 latency in milliseconds | `latency_p95_ms` |
| Single-flow p99 latency in milliseconds | `latency_p99_ms` |
| Single-flow throughput in flows per second | `throughput_flows_per_second` |
| Offline validation batch throughput in flows per second | `validation_batch_throughput_flows_per_second` |

Per-class scores and both confusion matrices are stored as artifacts. MLflow records classification scores as fractions; the leaderboard displays Benign FPR and Binary Attack Recall as percentages.

Return to the [baseline methodology](BASELINE_METHODOLOGY.md) for how we compare the models, or continue to the [baseline screening report](reports/baseline_screening.md) to see how they performed.
