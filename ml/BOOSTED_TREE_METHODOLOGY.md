# Boosted-tree screening methodology

## How do boosted trees differ?

Boosted-tree models take different approaches to building trees and learning from earlier predictions. We want to compare these approaches on the same network flows and see how the resulting models differ in detection quality and single-flow latency. To understand what we are comparing, it helps to distinguish three decisions. The first two concern **how an individual tree is built**; the third concerns **how trees learn from one another**.

1. **[Split finding](https://arxiv.org/pdf/1603.02754) — How should we divide the flows that reach a node?** Suppose a node contains TCP flows. The model might consider dividing them by flow duration or by packet count. Split finding evaluates candidate rules: *“Is the flow shorter than 500 µs?”* is one possible rule. **Histogram-based split search** belongs here: it groups numeric values into intervals and considers their boundaries as candidate thresholds. It helps find a rule for dividing the flows; it does not decide which node grows next.
2. **[Tree growth policy](https://catboost.ai/docs/en/concepts/parameter-tuning#tree-growing-policy) — Where should the tree expand next?** Suppose the tree now has two leaves: one containing shorter TCP flows and one containing longer ones. Both could be divided further. The growth policy determines which leaves are considered for expansion next. The distinction is **how versus where**: *“divide these flows by packet count”* is a split rule; *“expand the leaf containing shorter flows next”* is a growth decision.
3. **[Boosting algorithm](https://scikit-learn.org/stable/modules/ensemble.html) — What guides the next tree after the previous one has been fitted?** Suppose some short TCP flows labeled XSS are still being classified as benign. The question is no longer where to add a branch to the existing tree. It is how those training examples and the predictions made so far should influence the **next tree added to the ensemble**. The boosting algorithm determines how that next tree is trained and how its predictions are combined with the earlier trees.

## Which models are we comparing, and why?

We will use Histogram Gradient Boosting as the reference and compare four challengers. LightGBM gives us the closest comparison; XGBoost and CatBoost use different **tree growth policies**; AdaBoost changes the **boosting algorithm** itself.

| Model | What differs? | Why compare it? |
|---|---|---|
| **Histogram Gradient Boosting** *(reference)* | Uses gradient boosting with histogram-based **split finding** and a best-first **tree growth policy**. Among the leaves eligible to grow, it selects the one whose proposed split offers the largest reduction in training loss. | This lets the tree refine one branch while leaving others shallow. The benefit is concentrating splits where they help most; the risk is that a deep branch learns rules from very few flows. Its measured Macro F1 and latency give us the reference. |
| [**LightGBM**](https://lightgbm.readthedocs.io/en/stable/Features.html#leaf-wise-best-first-tree-growth) | Shares all three broad choices with the reference: gradient boosting, histogram-based split finding, and best-first growth. It is a different implementation, not a different growth policy. | This overlap is deliberate. Can another implementation of the same approach improve detection or return a single-flow prediction faster? |
| [**XGBoost**](https://xgboost.readthedocs.io/en/stable/parameter.html#parameters-for-tree-booster) | Keeps gradient boosting and histogram-based split finding, but uses a **depth-wise tree growth policy**. Shallower nodes have priority, and each node can choose its own split rule. | A leaf containing short TCP flows might benefit from a split on packet count, while one containing longer flows might benefit from a split on transferred bytes. Both can develop their own rules, though prioritizing shallower nodes can delay a useful split deeper in the tree. |
| [**CatBoost**](https://catboost.ai/docs/en/concepts/parameter-tuning#tree-growing-policy) | Uses gradient boosting with a **symmetric tree growth policy**: every node at a given depth uses the same feature and threshold. In the TCP example, the two leaves cannot choose different rules at that level. | The regular structure can make prediction faster, but a rule that separates short flows well may add little for longer flows. We want to see what that trade-off means for Macro F1 and single-flow latency. |
| [**AdaBoost**](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) | Changes the **boosting algorithm**. Rather than fitting each new tree to a correction derived from the ensemble’s loss, it gives more weight to flows the preceding tree misclassified. | A missed XSS flow and a benign flow that raised a false alarm both gain influence. This may help correct recurring mistakes, but it can also draw repeated attention to ambiguous or mislabeled examples. |

These comparisons tell us **which configured model works better for the IDS**. They do not, by themselves, prove that a particular growth policy caused a difference in score or latency.

## Screening configurations

We will train each challenger both **unweighted and balanced**. Balanced Histogram Gradient Boosting scored higher overall, but its class-level F1 improved only for Heartbleed and XSS. Recognizing the single Heartbleed validation flow accounted for more than the entire net gain in Macro F1. That result gives us a reason to **try** balancing, not to assume it will improve every boosted model. Comparing each challenger with its own unweighted run will show whether weighting helps that model and which classes gain or lose. For AdaBoost, the two modes determine the *starting* weights; both runs still reweight misclassified flows as training proceeds.

## How will we compare them?

This gives us **eight new runs** on the same training and validation partitions from [Notebook 2](notebooks/02_model_data_preparation.ipynb), with all other settings held fixed within each model’s pair.

We will evaluate the challengers using the [same metrics as baseline screening](METRICS.md). We will rank them by validation Macro F1 against the **0.9367** set by balanced Histogram Gradient Boosting. For single-flow CPU latency, the balanced Decision Tree remains a useful reference: it achieved **0.9139 Macro F1 at 1.48 ms p95**, compared with **13.77 ms p95** for balanced Histogram Gradient Boosting.
