# Baseline methodology

[Notebook 2](notebooks/02_model_data_preparation.ipynb) prepared the data for model training. We now want to know which model families are worth investigating further. We train each model on the same features and compare its predictions on the same validation flows. We fit preprocessing on training data only and leave the test set untouched.

## 1. Which models do we compare?

We start with a classifier that ignores the features entirely. It gives us a reference for how well a model can score simply by predicting the most frequent label. We then compare five models that learn from the flow measurements. Each uses a fixed starting configuration: the aim is to decide which approaches merit a closer look, not to find the best settings for each one.

| Model | Why include it? | Screening configuration |
|---|---|---|
| Most-frequent classifier (Dummy) | Establishes a reference without learning from the flow measurements. | Always predicts the most frequent training label. |
| Logistic classifier (SGD) | Tests whether a linear combination of the measurements can distinguish the classes. | Logistic loss, up to 1,000 passes through the training set. |
| Decision Tree | Can learn rules in which the importance of one measurement depends on the value of another. | One tree, maximum depth 20, at least 5 training examples per leaf. |
| Random Forest | Tests whether combining trees trained on different samples improves on a single tree. | 100 bootstrap trees, maximum depth 20, at least 2 examples per leaf. |
| Histogram Gradient Boosting | Builds trees in sequence to correct errors that the preceding trees still make. This is a different way to combine trees from averaging them in a forest. | Up to 100 boosting rounds, at most 31 leaves per tree, learning rate 0.1. |
| Multilayer perceptron (MLP) | Tests whether a neural network can learn useful combinations of the measurements without relying on tree splits. | Two ReLU hidden layers (128 and 64 units), Adam, batch size 2,048, up to 100 epochs. |

Some measurements are unavailable even when the rest of a flow is usable. For example, the packet count is known at zero recorded duration, but the packet rate is not. For a common numeric input across models, we fill each gap with that feature’s median from the training partition. Unlike the mean, the median is less sensitive to a few very large rates. It gives the classifier a substitute, not an estimate of the actual packet timing. We use the same training medians on validation flows.

We one-hot encode `Protocol` because its numbers identify categories: UDP (`17`) is not “larger” than TCP (`6`). For the logistic classifier and MLP, we also standardize the remaining features so that a measurement expressed in microseconds does not have a larger numerical scale simply because of its unit. The tree models use those measurements without scaling. The [baseline definitions](src/ids_ml/baseline_models.py) contain the full configurations.

## 2. Why test both unweighted and balanced training?

Benign traffic is much more common than several of the attack classes. In unweighted training, every flow counts equally, so the model can get many more examples right by improving its predictions on common traffic than by recognizing a rare attack. Balanced weighting gives each example from a less frequent class more influence during training. This may help the model recognize attacks it would otherwise miss, but it may also lead it to flag more benign traffic. We train each of the five learned models both ways and compare them on the same validation flows. Together with the single Dummy reference, that gives us eleven configurations.

## 3. How do we evaluate the models?

Suppose a flow is labeled XSS. We want the model to recognize it as XSS, but we don’t want it to achieve that by calling every web attack XSS. F1 accounts for both kinds of error: missing examples of a class and assigning that label to the wrong flows. We calculate F1 separately for each of the 15 labels and average the scores. This is **Macro F1**, our ranking metric: recognizing a rare attack counts just as much in the average as recognizing benign traffic.

The ranking tells us which model scored highest, but not where it made mistakes or how quickly it classified a flow. The measures below help answer those questions.

| Measure | What does it tell us? |
|---|---|
| Macro Precision | When the model assigns a label, how often is it right? We give each label equal weight so that reliable predictions on common traffic do not hide unreliable predictions on rare attacks. |
| Macro Recall | Of the flows that truly belong to each class, what fraction does the model recognize? We give each class equal weight here as well. |
| Benign false-positive rate | What fraction of benign flows would raise a false alarm? |
| Binary Attack Recall | What fraction of actual attacks would raise an alert, even if the model identified the wrong attack family? |
| p50 latency | How long does a typical single-flow prediction take on CPU? |
| p95 latency | Within what time do 95% of single-flow predictions finish? This reveals delays that the median alone can hide. |
| Single-flow throughput | How many flows can the pipeline classify per second when it receives them one at a time? |
| Training time | How long does it take to fit the pipeline? This is a training cost, not a delay experienced by an incoming flow. |
| Peak training RAM | How much memory does the training process use at its highest observed point? |

The inference measurements cover preprocessing and prediction, not HTTP, queueing, or storage. The [metrics reference](METRICS.md) explains the calculations and gives worked examples.

The [baseline screening report](reports/baseline_screening.md) shows how the models performed and what the results suggest testing next.
