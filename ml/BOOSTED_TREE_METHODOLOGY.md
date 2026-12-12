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
| [**AdaBoost**](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.AdaBoostClassifier.html) | Uses **adaptive boosting** rather than gradient boosting. Instead of fitting a correction to the ensemble’s scores, it gives more weight to flows the preceding tree misclassified. | A missed XSS flow and a benign flow that raised a false alarm both gain influence. This may help correct recurring mistakes, but it can also draw repeated attention to ambiguous or mislabeled examples. |

These comparisons tell us **which configured model works better for the IDS**. They do not, by themselves, prove that a particular growth policy caused a difference in score or latency.

## How do boosted trees learn and predict?

### Training: what does the next tree learn?

A **boosting round** is one update to the ensemble. Gradient boosting uses the current predictions to decide what correction to learn. Here is how that works in scikit-learn’s [Histogram Gradient Boosting classifier](https://scikit-learn.org/1.7/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html):

1. **Start with a score for every class.** Before fitting any trees, the model uses the training class frequencies, taking training weights into account. At this point every flow gets the same starting scores: the model has not yet used any features to tell flows apart.
2. **Learn where the scores need to change.** The model compares its current predictions with the known training labels. For example, suppose four short flows have equal weight: one is XSS and three are benign. If the model currently gives each a 10% probability of XSS, it underestimates XSS for this group. A tree can learn a rule that raises the XSS score for flows with those features. The benign examples matter too: if the model instead predicted 65% XSS for the group, the useful correction would be downward.
3. **Add the corrections and repeat.** With 15 labels, this classifier fits **15 trees per round**: one adjusts the BENIGN score, one adjusts the XSS score, and so on. “Per class” describes the score a tree updates, not a restriction to training rows of that class. The model adds the corrections to its scores. The next round learns from those updated predictions, not from the same errors the first round saw. If it completes 50 rounds, the ensemble contains 750 trees.

**AdaBoost** also trains in rounds, but it fits **one classification tree per round** in our configuration. What changes between rounds is how much each training flow counts:

1. **Fit the first tree.** In unweighted training every flow starts with the same **training weight**. In balanced training, a flow from a rarer class starts with more weight. The tree learns rules for predicting the labels using those weights.
2. **Check which flows it got wrong.** AdaBoost compares its predictions with the training labels. A tree with a lower weighted error earns a larger **vote weight** for its predictions. This is one weight for the tree, not a separate weight for every class.
3. **Fit the next tree with updated training weights.** For example, if the first tree calls an XSS flow benign, that flow gains weight relative to correctly classified flows. Misclassifying it now costs the next tree more. The next tree learns its own rules; it does not edit the first tree.

### Inference: how is one new flow classified?

In **gradient boosting**, the model starts with the same initial class scores it used in training. It sends the new flow through the fitted trees, follows one path to a leaf in each tree, and adds the leaf corrections to the corresponding scores. It then returns the highest-scoring label. Using only the last round would discard the scores that its corrections were learned to adjust.

In **AdaBoost**, each fitted tree follows its rules and votes for one label. The model adds the vote weights by label and returns the label with the largest total. For example, suppose two trees vote XSS with weights of 1 each and a third votes BENIGN with a weight of 3. The prediction is BENIGN: its total is 3 against 2. The new flow needs no training weight; the votes use the tree weights learned during training.

## Which configurations will we tune?

In the [baseline comparison](reports/baseline_screening.md), balanced Histogram Gradient Boosting achieved a higher Macro F1 than unweighted Histogram Gradient Boosting, but its class-level F1 improved only for Heartbleed and XSS. Recognizing the single Heartbleed flow in the validation partition accounted for more than the entire net gain: lower scores on other classes offset part of that improvement. This is evidence that balancing helped this configuration, not proof that it will help every boosted model. Rather than choosing a weighting mode from that result alone, we will test each of the five models with both [balanced and unweighted training](BASELINE_METHODOLOGY.md#2-why-test-both-unweighted-and-balanced-training).

### What will we vary?

We begin with the shape of a single tree, then consider how strongly it contributes to the ensemble and which flows and features it sees during training.

#### Tree structure

Imagine a training set of 1,000 flows: 997 benign and three attacks. The tree looks for splits on the features that separate the two labels. Here is one hypothetical tree it could learn:

```text
Is the flow shorter than 500 µs?
├── No  → 980 benign flows → predict BENIGN
└── Yes → 20 flows: 17 benign, 3 attacks
          Is the packet count greater than 10?
          ├── No  → 17 benign flows → predict BENIGN
          └── Yes →  3 attack flows → predict ATTACK
```

A new flow follows one path until it reaches a **leaf**, where the tree makes its prediction. Three hyperparameters shape the rules a tree can learn:

| Hyperparameter | What it controls |
|---|---|
| Maximum depth | How many successive questions can be asked about one example. |
| Maximum number of leaves | How many final groups the whole tree can distinguish. |
| Minimum rows per leaf | How many training rows each new leaf must contain for a split to be allowed. |

In the 1,000-flow example above, a **maximum depth of one** prevents the tree from relying on a chain of questions that might work only in training, but it also means the tree cannot ask about packet count after checking duration. A **two-leaf limit** keeps the tree from dividing the data into many narrowly defined groups, but it cannot keep all three groups shown here: the 980 longer flows, the 17 short benign flows and the three attacks. Even with enough depth and leaves, a **minimum of five rows per leaf** would reject the last split because only three flows reach the attack leaf. That restriction can help if the three attacks look alike by chance, but it can also hide a real attack pattern.

[XGBoost’s **minimum child weight**](https://xgboost.readthedocs.io/en/stable/parameter.html#parameters-for-tree-booster) asks a different question. Instead of counting rows in a proposed child, it adds up their contributions to the *curvature* of the training loss. A row’s contribution depends on its training weight and the model’s current prediction. Suppose two possible leaves each contain six rows. With a minimum of five **rows**, both pass. With a minimum **child weight** of 1, the result can differ: if each row contributes 0.20, the sum is 1.20 and the leaf passes; if each contributes 0.10, the sum is 0.60 and it fails. LightGBM offers both controls.

#### Leaf penalties and learning rate

A **leaf penalty** limits the size of the correction learned in a gradient-boosted tree. For example, a handful of XSS flows might suggest a large increase in the XSS score that would not hold for new traffic. L2 shrinks corrections toward zero, penalizing larger ones more strongly; L1 can shrink a weak correction all the way to zero. Histogram Gradient Boosting and CatBoost offer only an L2 leaf penalty, while LightGBM and XGBoost offer both L1 and L2.

The **learning rate** scales the correction *after* it has been fitted. For example, if a leaf proposes adding 2 to the XSS score and the rate is 0.1, the ensemble adds 0.2 to that score. We tune the rate **between configurations** and keep it constant **within each fit**. Later trees still learn from the remaining errors, so their corrections can change even at the same rate. A decreasing rate would be a different training strategy: we would also need to choose when and how quickly to reduce it.

An AdaBoost tree, by contrast, votes for a label such as XSS. There is no numerical correction in that leaf for L1 or L2 to shrink. Depth and minimum rows per leaf still limit the rule the tree can learn; the learning rate scales the voting weight of the whole tree.

#### Row and feature sampling

Sampling changes what a tree sees during training. We consider two types:

- **Row sampling** chooses which rows participate. For example, if we have 1,000 training flows and include each with an 80% probability, about 800 participate in a draw. A later draw can select different flows, so the same unusual examples need not influence every tree. The drawback is that some draws may contain few or no examples of a rare attack.
- **Feature sampling** chooses which features can be considered for a split. For example, if destination port is not among the features drawn, the tree must look for another useful rule, perhaps one based on forward packet count. That can reduce dependence on a single feature, but it can also hide the most useful one. Neither type of sampling permanently removes anything from the dataset.

Feature sampling **per tree** means drawing one set of candidate features for the whole tree. Sampling **per split** means drawing again when choosing another split.

Going back to the packet-count example, suppose destination port is missing from the first draw:

| Feature sampling | At the first split | At the next split in the same tree |
|---|---|---|
| Per tree | Forward packet count is available; destination port is not. | The same features are available; destination port is still excluded. |
| Per split | Forward packet count is available; destination port is not. | A new draw can include destination port. |

The following table shows when each model samples in our benchmark. At a fraction of 100%, all fitting flows or all candidate features are available.

| Model | Row Sampling | Feature Sampling |
|---|---|---|
| Histogram Gradient Boosting | Uses all fitting flows; this classifier has no per-round row-sampling fraction. | **Per split.** Each node draws its own candidate features. |
| LightGBM | Draws a uniform sample of fitting flows once per boosting round. | **Per tree.** One set of candidate features is drawn for the whole tree. |
| XGBoost | Draws a uniform sample of fitting flows once per boosting round. | **Per tree.** One set of candidate features is drawn for the whole tree. |
| AdaBoost | Uses all fitting flows but gives misclassified flows more weight for the next tree. | **Per split.** Each node draws its own candidate features. |
| CatBoost | No bootstrap keeps the existing weights. Bernoulli draws a subset of flows; Bayesian keeps all flows but draws new weight multipliers. Both draw again at each tree level. | **Per level.** One set of candidate features is drawn for the level, and all nodes at that level use the same split rule. |

[LightGBM](https://lightgbm.readthedocs.io/en/stable/Parameters.html#data_sample_strategy) and [XGBoost](https://xgboost.readthedocs.io/en/stable/parameter.html#parameters-for-tree-booster) offer **uniform row sampling**, where every row has the same chance of selection, and **gradient-based sampling**, which favors rows whose predictions contribute a stronger signal to the next update. That can make a smaller sample useful for learning a correction, but a large gradient is not a measure of how important a flow is to Macro F1. For example, a confidently misclassified benign flow can have a large gradient too. We use uniform sampling so that changing the row fraction changes how many flows participate without also favoring particular prediction errors. We draw features once per tree in both models for the same comparison.

CatBoost’s [Bayesian bootstrap](https://catboost.ai/docs/en/concepts/algorithm-main-stages_bootstrap-options) lets us ask a different question: what if we keep every flow but randomly vary how much it counts? For example, suppose two XSS flows start with equal weights. If one draws a multiplier of 0.5 and the other draws 1.5, both contribute to the next split, but the second counts three times as much as the first. The **bagging temperature** controls this variation. We fix it at 1 for Bayesian reweighting. At 0 every multiplier would be 1, so including that option would repeat the unchanged row weights we already test with **no bootstrap**.

#### Search ranges

Each model and weighting mode has its own search, which Optuna calls a **study**. One **trial** tests one combination of hyperparameters from the table below. **—** means that the chosen model or growth policy does not offer that control. **No cap** means we set no separate limit there; the tree is still constrained by the other hyperparameters. **Fixed** means the hyperparameter stays at the stated value throughout tuning.

| Hyperparameter | Histogram Gradient Boosting | LightGBM | XGBoost | CatBoost | AdaBoost |
|---|---:|---:|---:|---:|---:|
| Maximum leaves per tree | 7–127 | 7–127 | No cap | — | No cap |
| Maximum depth | No cap | No cap | 3–10 | 3–10 | 1–6 |
| Minimum rows per leaf | 5–300 | 5–300 | — | — | 1–100 |
| Minimum child weight | — | Fixed (0.001) | 0.5–32 | — | — |
| Learning rate | 0.02–0.30 | 0.02–0.30 | 0.02–0.30 | 0.02–0.30 | 0.05–1.0 |
| Boosting rounds | 50–2,000 | 50–2,000 | 50–2,000 | 50–2,000 | 25–500 |
| L1 penalty | — | 0 or 0.001–10 | 0 or 0.001–10 | — | — |
| L2 penalty | 0 or 0.001–10 | 0 or 0.001–10 | 0 or 0.001–10 | 0.1–30 | — |
| Row sampling | All | 60–100% | 60–100% | All / Bernoulli 60–90% / Bayesian | All |
| Feature sampling | 60–100% | 60–100% | 60–100% | 60–100% | 60–100% |

### Why these ranges?

Balanced Histogram Gradient Boosting achieved the highest baseline Macro F1 on the validation partition, so we use its [baseline hyperparameters](BASELINE_METHODOLOGY.md#1-which-models-do-we-compare) as anchors: 31 leaves per tree, a learning rate of 0.1 and up to 100 rounds. The ranges extend on either side to give both simpler and more complex configurations a chance.

**Histogram Gradient Boosting and LightGBM.** Both grow best-first, so we control tree size by allowing 7–127 leaves without also capping depth. For example, a tree with four leaves could ask two questions on every path, or ask just one on one path and three on another. Both use the same number of leaves, but a depth cap of two would prevent the second tree from following its most useful branch. Varying minimum rows per leaf from 5 to 300 lets us test whether rules that cover small groups of flows help recognize rare attacks or whether they generalize better with broader support.

LightGBM also offers a [minimum child weight](https://lightgbm.readthedocs.io/en/stable/Parameters.html#min_sum_hessian_in_leaf). Both thresholds can reject a split, but they measure different things: minimum rows per leaf approximates a row count, whereas child weight measures support through the training loss. We tune minimum rows per leaf because it answers the more direct question for this dataset: how many flows should support a rule? We keep minimum child weight at its low default of 0.001.

**XGBoost.** Its depth-wise policy gives shallower nodes priority, so we vary how many successive questions a branch can ask: 3–10. Depth already limits the number of leaves. At depth three, for example, a binary tree has at most eight; adding a cap of four would exclude some trees even though they meet the depth limit. We leave leaf count uncapped and vary minimum child weight from 0.5 to 32 to test how much support a new branch needs.

**CatBoost.** We use its default [symmetric trees](https://catboost.ai/docs/en/concepts/parameter-tuning#tree-growing-policy). For example, suppose the first split separates short flows from long ones. XGBoost could next split the short-flow branch by packet count and the long-flow branch by bytes transferred. CatBoost must ask both branches the same question at that level. This gives each branch less freedom, but the regular structure may make prediction faster. We tune depth from 3 to 10. Each level doubles the number of leaf positions, so depth already sets the tree size: 8 positions at depth 3 and 1,024 at depth 10. This policy has no separate leaf cap. CatBoost’s [minimum rows per leaf](https://catboost.ai/docs/en/references/training-parameters/common#min_data_in_leaf) applies only to its depth-wise and loss-guided policies.

**AdaBoost.** We tune the depth of each voting tree from 1 to 6. A depth-one tree, called a **decision stump**, makes its prediction from a single split. Greater depth lets one tree combine several conditions before it votes. Depth already bounds the number of leaves, so we do not add a separate leaf cap. We vary minimum rows per leaf from 1 to 100 to test whether rules supported by only a few examples generalize or whether each rule needs more evidence.

**Learning rate and boosting rounds.** For Histogram Gradient Boosting, LightGBM, XGBoost and CatBoost, a shared rate of 0.02–0.30 and 50–2,000 rounds lets us compare small steps taken many times with larger steps taken fewer times. AdaBoost scales classifier votes instead. Its range of 0.05–1.0 covers strongly reduced through full-strength votes; 25–500 rounds lets us test whether adding more voting trees is useful.

**Leaf penalties.** For Histogram Gradient Boosting, LightGBM and XGBoost, 0.001–10 spans weak to much stronger penalties. Zero is a separate choice so we can also test no penalty. Where both L1 and L2 are available, neither determines the other. For CatBoost, 0.1–30 includes penalties both weaker and stronger than its [default L2 value of 3](https://catboost.ai/docs/en/references/training-parameters/common#l2_leaf_reg).

**Row and feature fractions.** We try 60%, 70%, 80%, 90% and 100% wherever a fraction applies. Even at the low end a majority of the flows or features remain available, while 100% lets the model use them all. CatBoost’s Bernoulli choices stop at 90% because including every row with probability 1 would duplicate no bootstrap.

**Search scale.** We sample positive penalties, learning rates, XGBoost child weights and boosting-round counts on a logarithmic scale. For example, increasing an L2 penalty from 0.01 to 0.1 covers the same distance on this scale as increasing it from 0.1 to 1: both are tenfold increases. Boosting-round counts remain integers.

## How will we compare them?

### How do we score one configuration?

In baseline screening, we trained configurations chosen in advance and compared them on the validation partition. If we repeated that procedure for every tuning trial, each score on that partition would guide the next choice. After hundreds of attempts, a configuration might win partly because it suits those particular flows. This is [overfitting during model selection](https://jmlr.org/papers/v11/cawley10a.html). We therefore search **within the 64% training partition** from [Notebook 2](notebooks/02_model_data_preparation.ipynb) and reserve the 16% validation partition for comparing the finalists.

We divide the training partition into three groups, called **folds**. We train on two and predict on the third, then rotate until every training flow has one prediction from a model that did not train on it. With two folds, each fit would use only half the training partition. Four or more folds would let each fit use a larger share of the training partition, but every additional fold would require one more fit per trial. Three folds let each model learn from two thirds of the training partition while keeping the cost of comparing many configurations manageable.

How we assign flows to those folds matters for rare attacks. For example, only five training flows are labeled Heartbleed. A random assignment could put all five in the same fold, leaving none to learn from when that fold is held out. We use **stratified** folds to distribute each label as evenly as possible: for Heartbleed, two, two and one. Every trial uses the same assignments. Stratification keeps rare classes represented; it does not give us more than five Heartbleed examples. [Kohavi’s paper](https://ijcai.org/proceedings/1995/147) compared stratified and ordinary cross-validation and found that preserving class proportions generally reduced bias and variability in the accuracy estimates on the classification problems he studied.

We use **pooled Macro F1** because we want to know how well each class was recognized across *all* its held-out flows. For example, suppose two configurations each detect two of the five Heartbleed flows, miss the other three, and never falsely predict Heartbleed. Only the location of the two detections differs:

| Heartbleed detections by fold (out of 2, 2, 1) | Heartbleed F1 by fold | Mean fold F1 | Pooled Heartbleed F1 |
|---|---|---:|---:|
| 2, 0, 0 | 1, 0, 0 | 0.333 | 0.571 |
| 1, 0, 1 | 0.667, 0, 1 | 0.556 | 0.571 |

Both configurations detected two of the five Heartbleed flows and produced no false Heartbleed alerts. Why, then, does mean fold F1 give one configuration 0.333 and the other 0.556? Detecting the only Heartbleed flow in the last fold earns a perfect F1 there, and the average gives that fold just as much weight as a fold containing two Heartbleed flows. For tuning, we want to judge detection across **all five examples**. Pooling counts the same two detections, three misses and zero false alarms for each configuration, so both receive a Heartbleed F1 of 0.571. We then average the 15 class scores equally to obtain Macro F1.

### How will we choose the next configuration?

Once we can score a configuration, we need a way to choose which combinations to try. **Grid search** lists a finite set of candidate values for each hyperparameter and tests every combination of those values, so we know exactly what has been covered. For example, our continuous learning-rate range of 0.02–0.30 allows a rate such as 0.074; a grid will never try 0.074 unless we list it. The first problem is cost: even five values for each of four hyperparameters give 625 combinations, or 1,875 fits for a single study. Another problem is that a grid cannot redirect that effort. For example, even if deeper trees repeatedly score poorly, the search still tests every remaining combination at those depths.

**Random search** can draw from a finite list, such as our five feature fractions, or from a continuous range, such as our learning rates. It tests a fixed number of configurations rather than enumerating every combination. Each draw is independent of the scores so far. For example, if shallow trees consistently outperform deeper trees for balanced XGBoost, random search does not favor shallow trees on its next draw.

The [**Tree-structured Parzen Estimator (TPE)**](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html) uses the pooled Macro F1 of completed trials **in the same study** to guide its next suggestion. After the initial random trials, it compares the hyperparameters in the higher-scoring trials with those in the rest. In the balanced XGBoost example, it can favor depths associated with higher pooled Macro F1 while continuing to explore other depths.

We use [Optuna](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/001_rdb.html) to run each model and weighting mode as a separate TPE study.

We choose **100 completed trials per study** as a practical search budget. Ten initial random trials explore the ranges; the remaining 90 let TPE follow up on combinations that scored well. Across five models, two weighting modes and three fits per trial, that amounts to 3,000 tuning fits. The common budget gives each study the same number of chances to improve, not equal runtime or a guarantee that 100 is optimal.

### Which model do we keep?

From each study we take the configuration with the highest pooled Macro F1. We train these ten finalists on the full 64% training partition and compare them on the same **16% validation partition**. We use balanced Histogram Gradient Boosting as the reference, trained and scored on the same partition files as the finalists. The [recorded baseline](reports/baseline_screening.md) used an earlier export, so we need a new baseline score for this comparison.

We rank the finalists and the baseline by their **unrounded Macro F1 on the validation partition**, retaining the baseline if none beats it. The [other baseline metrics](METRICS.md) help interpret the choice: which attacks the model misses, how often it flags benign traffic, and how quickly it classifies one flow on CPU.

We freeze the winning training recipe, refit it on the combined **80% development data**, and evaluate the resulting model **once on the protected 20% test set**. Its test score is the result we report, not a reason to choose a different configuration.
