# Baseline screening

## Validation results

The table compares the eleven configurations from the [baseline methodology](../BASELINE_METHODOLOGY.md). Each of the five learned models was trained both with and without balanced weights. The most-frequent classifier (Dummy) is the single unweighted reference.

| Model | Macro F1, unweighted | Macro F1, balanced |
|---|---:|---:|
| Most-frequent classifier (Dummy) | 0.0594 | — |
| Logistic classifier (SGD) | 0.3613 | 0.4584 |
| Multilayer perceptron | 0.6961 | 0.5760 |
| Decision Tree | 0.7772 | 0.9139 |
| Random Forest | 0.8235 | 0.8848 |
| Histogram Gradient Boosting | 0.8960 | **0.9367** |

## Interpreting the baseline results

The **Dummy** classifier illustrates why accuracy alone is a poor guide here. By calling every flow BENIGN, it achieved 80.46% accuracy without detecting a single attack. Its Macro F1 of 0.0594 gives us a reference for what a model can achieve without using the flow measurements.

The **logistic classifier (SGD)** flagged 98.78% of attack flows with balanced weights, up from 88.94% without weighting. A flow counted as detected even if the classifier assigned it the wrong attack label. On the harder task of distinguishing all 15 labels, its Macro F1 improved from 0.3613 to 0.4584 but remained the lowest among the learned models. The higher detection rate also came with more false alarms: the share of benign flows flagged as attacks rose from 2.63% to 8.97%.

The **MLP** was the only model whose Macro F1 fell with balancing, from 0.6961 to 0.5760. Its XSS predictions illustrate the trade-off. Without weighting, it identified only 9 of the 104 actual XSS flows and predicted XSS 27 times in total. With balanced weights, it identified 101 of the 104, but assigned the XSS label to 1,809 flows. It found nearly every XSS flow, yet an individual XSS prediction became much less reliable. Across all attack labels, the share of benign flows that raised a false alarm rose from 0.30% to 4.28%.

Without weighting, the **Random Forest** outscored the **Decision Tree** (0.8235 versus 0.7772). With balanced weights, the Decision Tree moved ahead (0.9139 versus 0.8848). Two rare attacks explain much of that reversal. For **Infiltration**, the tree’s F1 rose from 0 to 1 across six validation flows, while the forest was already at 0.91 and improved to 1. For **Heartbleed**, both unweighted models missed the only validation flow; after balancing, the tree recognized it and the forest still missed it. The forest made larger gains elsewhere, notably on SQL Injection, but not enough to retain its lead. Because Macro F1 gives every class equal weight, these few examples mattered to the ranking without establishing that the tree would consistently outperform the forest on rare attacks.

**Histogram Gradient Boosting** ranked first under both weighting modes. Balancing raised its Macro F1 by **0.041**, but class-level F1 improved only for Heartbleed and XSS. One label was unchanged, and twelve scored lower, although nine of those declines were smaller than 0.01. The largest gain came from the single Heartbleed flow: the unweighted model missed it, while the balanced model recognized it without assigning that label to any other flow. Moving Heartbleed F1 from 0 to 1 contributed **1/15 ≈ 0.067** to Macro F1, more than the overall gain. That one prediction mattered to the ranking, but it is not enough to establish reliable Heartbleed detection.

## Which models should we investigate next?

Histogram Gradient Boosting led even without balanced weights. That gives us a reason to investigate boosting itself before spending another round on linear or neural models. We propose **XGBoost** and **LightGBM** because both build trees in sequence to correct earlier predictions, but they grow those trees differently. By default, [XGBoost](https://xgboost.readthedocs.io/en/stable/parameter.html#parameters-for-tree-booster) gives priority to splits closer to the root. [LightGBM](https://lightgbm.readthedocs.io/en/stable/Features.html#leaf-wise-best-first-tree-growth) splits the leaf that offers the largest reduction in training loss, even if it is already deep in the tree. Neither choice guarantees better detection; the comparison will show how the two perform on these flows.

We plan **four configurations**: XGBoost unweighted and balanced, and LightGBM unweighted and balanced. All four will use the same features and the same training and validation partitions from Notebook 2 as the baselines. We will hold each model's other settings fixed within its pair. Balancing helped the boosting baseline, but its gain depended heavily on one rare example. Testing both modes lets us see whether weighting helps each challenger and compare the two models without changing the weighting at the same time.

Balanced Histogram Gradient Boosting sets the score to beat at **0.9367 Macro F1**. The balanced Decision Tree gives us a reference for the live IDS, where flows arrive one at a time: in the reported run, its single-flow CPU p95 latency was **1.48 ms**, compared with **13.77 ms** for boosting. We will rank the challengers by validation Macro F1 and compare their single-flow latency on the same workload.
