<!-- markdownlint-disable code-block-style -->

# The PKH Operator

!!! abstract "Characterization Operator"

    `pkh` (**Predictive Kernel Herding**) spends a fixed measurement budget on
    the entities that best represent a finite discovery space. It returns one
    table that covers every entity: the measured value where it ran the
    experiment and a model prediction everywhere else.

!!! tip

    To see PKH at work from start to finish, follow the tutorial
    [Map a whole space from a few representative
    measurements](../examples/pkh.md).

## When to use PKH

Use PKH when each measurement is expensive, the discovery space is a finite
grid, and you need a value for every entity from a budget that you set in
advance. PKH measures one entity at a time, and each choice uses every
measurement made so far, including those already in the sample store when the
operation starts.

| Operator | Type | Budget | How it chooses | Result |
| :--- | :--- | :--- | :--- | :--- |
| **`pkh`** | `characterize` | Fixed number of new entities | Matches the sample to the whole space under a similarity learned from the measurements | Table of measured and predicted values |
| **[`trim`](trim.md)** | `characterize` | Adaptive up to a point limit | Stops when holdout scores stabilize or the run reaches its budget | Surrogate model and predictions |
| **[`random_walk`](random-walk.md)** | `explore` | Fixed count or all entities | Sequential or random order (Sobol or CLHS with a custom sampler) | Measurements for the sampled entities |
| **[`ray_tune`](ray-tune.md)** | `explore` | Sample or time budget, with optional early stopping | Optimizes a target metric | Best observed configuration and stop reason |

### Requirements

- **A finite grid.** Give each input property a nonempty, finite domain, and
  define at least one input property. PKH keeps every candidate in memory.
  Numeric coordinates must fit the single-precision (`float32`) range of the
  sampling forest, and binary values must be individual coordinates.
- **One experiment.** The measurement space contains exactly one experiment,
  which can return several outputs.
- **A numeric target.** `targetOutput` names one numeric output, and every
  measured entity must return a finite value for it.
- **Python 3.11–3.13.** The final predictor uses AutoGluon, which does not
  support Python 3.14 yet.
- **At least four measured targets for predictions.** PKH checks this before it
  starts measuring.

!!! warning "PKH assumes a feasible space"

    PKH currently assumes that every entity in the space returns a finite
    `targetOutput` value. If a selected entity returns none, for example because
    its configuration is infeasible, PKH stops with an error and creates no data
    container. The measurements already taken stay in the sample store, but a
    rerun can select the same entity again.

## Run PKH

These steps create the discovery space from the
[tutorial](../examples/pkh.md#step-1-create-the-discovery-space) and model its
`pressure`. Run the commands from the root of an `ado` checkout.

1. Install `ado`, the PKH plugin, and the example experiment:

    ```bash
    pip install -e . \
      -e plugins/operators/active_learning \
      -e examples/trim/custom_experiments/
    ```

    This installs AutoGluon with its required dependencies for the final
    predictor. The last package, `examples/trim/custom_experiments/`, provides
    the `calculate_pressure_ideal_gas` experiment that the space uses.

2. Create the discovery space:

    ```bash
    ado create space \
      -f examples/trim/example_yamls/space_pressure.yaml \
      --new-sample-store
    ```

    `--new-sample-store` creates an empty sample store for the measurements. The
    command prints the identifier of the new space.

3. Use this operation, which sets only the required `targetOutput` and
   `numberEntities`:

    <!-- prettier-ignore-start -->

    ```yaml
    {%
      include-markdown "../../../plugins/operators/active_learning/examples/ideal_gas/operation_pkh_minimal.yaml"
    %}
    ```

    <!-- prettier-ignore-end -->

4. Run the operation on the space:

    ```bash
    ado create operation \
      --use-latest space \
      -f plugins/operators/active_learning/examples/ideal_gas/operation_pkh_minimal.yaml
    ```

    `--use-latest space` replaces the placeholder identifier in the file with
    your latest space, the one from step 2. When the operation finishes, use the
    printed identifier to [read the results](#read-the-results).

!!! note "Remote Ray clusters"

    Install the plugin, and the backend of any model family that you
    configure, in the Python environment of the Ray job. See
    [Installing Python packages on a remote Ray cluster](../advanced/remote-execution.md#installing-python-packages-on-a-remote-ray-cluster).

## How PKH chooses entities

### 1. Start from what is already measured

When the operation starts, PKH reads the target values already in the sample
store. A **label** is the measured target value of one entity. If fewer than
`pilotSize` entities have a label, PKH adds unmeasured entities chosen
uniformly at random, without replacement and using `seed`, until `pilotSize`
entities have one. These random choices form the **pilot**. When the store
already holds `pilotSize` labels, herding starts at once.

The sampling forest needs at least two labels.

### 2. Learn which entities behave alike

PKH trains a Random Forest regressor on the labels. Each tree divides the grid
into regions called **leaves**, and each entity falls into one leaf per tree.
Two entities are similar when they fall into the same leaf in many trees: their
similarity is the fraction of trees in which they share a leaf. The trees learn
from the labels, so the similarity follows how the target varies across the
grid.

### 3. Measure where the sample is thin

For each leaf, PKH compares the share of all candidates that fall into it with
the share of the labelled sample. Each unmeasured entity scores the difference
for the leaves it falls into, averaged over the trees, and PKH measures the
entity with the highest score. The seed breaks ties.

In this example, one tree has two leaves, the pool has ten entities, and five
of them have labels:

| Leaf | Pool count | Labelled count | Pool share − sample share |
| :--- | :--- | :--- | :--- |
| Left | 6 | 2 | `0.6 − 0.4 = 0.2` |
| Right | 4 | 3 | `0.4 − 0.6 = −0.2` |

PKH measures an entity from the left leaf, which the sample under-represents.
Repeating this greedy choice is **kernel herding**. It drives the sample toward
the whole space under the learned similarity, and the maximum mean discrepancy
(MMD) measures the remaining gap.

??? info "The math behind the score"

    PKH targets a uniform distribution $\mathbb{P}$ over the $N$ candidates.
    For a forest of $T$ trees, entity $\mathbf{x}$ maps to the concatenated
    one-hot leaf vector

    $$
    \Phi(\mathbf{x}) = \frac{1}{\sqrt{T}} \left[
    \mathbf{e}_{\ell_1(\mathbf{x})}^\top, \, \dots, \,
    \mathbf{e}_{\ell_T(\mathbf{x})}^\top \right]^\top,
    $$

    where $\ell_t(\mathbf{x})$ is the leaf that $\mathbf{x}$ reaches in tree
    $t$, and $\mathbf{e}_\ell$ has a one at position $\ell$ and zeros
    elsewhere. The inner product
    $\langle \Phi(\mathbf{x}), \Phi(\mathbf{x}') \rangle$ is the fraction of
    trees in which $\mathbf{x}$ and $\mathbf{x}'$ share a leaf.

    For a labelled sample
    $\mathcal{S} = \{\mathbf{x}_1, \dots, \mathbf{x}_S\}$, the MMD is

    $$
    \text{MMD}^2(\mathbb{P}, \mathcal{S}) = \left\| \mu_{\mathbb{P}} -
    \frac{1}{S} \sum_{s=1}^{S} \Phi(\mathbf{x}_s) \right\|^2,
    \qquad
    \mu_{\mathbb{P}} = \frac{1}{N} \sum_{i=1}^{N} \Phi(\mathbf{x}_i).
    $$

    PKH measures next the unmeasured entity

    $$
    \mathbf{x}_{S+1} = \arg\max_{\mathbf{x} \in \mathcal{X}_{\text{unmeasured}}}
    \left\langle \mu_{\mathbb{P}} - \frac{1}{S} \sum_{s=1}^{S}
    \Phi(\mathbf{x}_s), \, \Phi(\mathbf{x}) \right\rangle.
    $$

    Expanding this inner product gives the score above: the pool share minus
    the sample share of each leaf that $\mathbf{x}$ reaches, averaged over the
    trees.

### 4. Refit as labels arrive

After each measurement, PKH adds the new label to the leaf counts of the
current forest. Every `epochLength` new measurements, it refits the forest on
all labels, which updates the similarity. Selection ends after `numberEntities`
new measurements, or earlier when every entity has a label.

### 5. Complete the table

If some entities still have no label, PKH fits the final predictor on all
labels and predicts their targets. When every entity has a label, the table
holds measurements only.

The method and its evaluation on LLM serving workloads are described in
[Sampling Where It Matters: Predicting LLM Serving Performance](https://research.ibm.com/publications/sampling-where-it-matters-predicting-llm-serving-performance)
(EuroMLSys 2026).

## Configure PKH

The tutorial's configuration sets every sampling parameter explicitly:

<!-- prettier-ignore-start -->

```yaml
{%
  include-markdown "../../../plugins/operators/active_learning/examples/ideal_gas/operation_pkh.yaml"
%}
```
<!-- prettier-ignore-end -->

| Parameter | Type | Default | Required |
| :--- | :--- | :--- | :--- |
| [`targetOutput`](#targetoutput) | `str` | — | Yes |
| [`numberEntities`](#numberentities) | `int` | — | Yes |
| [`pilotSize`](#pilotsize) | `int` | `5` | No |
| [`epochLength`](#epochlength) | `int` | `10` | No |
| [`seed`](#seed) | `int \| None` | `42` | No |
| [`nEstimators`](#sampling-forest) | `int` | `100` | No |
| [`minSamplesLeaf`](#sampling-forest) | `int` | `2` | No |
| [`maxFeatures`](#sampling-forest) | `float \| int \| "sqrt" \| "log2" \| None` | `"sqrt"` | No |
| [`criterion`](#sampling-forest) | `str` | `"squared_error"` | No |
| [`nJobs`](#sampling-forest) | `int` | `1` | No |
| [`finalPredictor`](#finalpredictor) | `"random_forest"`, `"autogluon"` | `"random_forest"` | No |
| [`autoGluon`](#autogluon) | object | AutoGluon defaults | No |

The counts `numberEntities`, `pilotSize`, `epochLength`, `nEstimators`, and
`minSamplesLeaf` are positive integers.

### Budget and target

#### `targetOutput`

The numeric property to model, such as `pressure`, given as its bare name or
as its qualified observed-property identifier. Use the qualified identifier
when several outputs share a bare name. The results table names the target
column after the bare name, so the target and the input properties need
distinct names. PKH reserves `entityIdentifier` and `is_predicted` for the
results table.

#### `numberEntities`

The number of new entities to measure, pilot included. Existing labels add to
it: ten existing labels and a budget of twenty give the final predictor up to
thirty labels. Set it at or below the pool size. When fewer unmeasured entities
remain, PKH measures them all and stops.

PKH measures through a child `random_walk` operation that runs the space's
experiment on one entity at a time. Each selected entity must produce a finite
`targetOutput` value before PKH selects the next one. See the warning under
[Requirements](#requirements).

### Sampling

#### `pilotSize`

The number of labels to reach with random draws before herding starts.
Existing labels count toward it. When starting from an empty sample store,
keep it below `numberEntities` so that part of the budget goes to herding.

#### `epochLength`

The number of new measurements between forest refits. Smaller values update
the similarity more often and train more forests.

#### `seed`

An integer from `0` to `2³² − 1`, or `None`. The seed controls the pilot draw,
the forests, tie-breaking, and the final predictor. Runs with the same seed,
candidate pool, labels, and package versions select the same entities.

### Sampling forest

These parameters shape the forest that defines the similarity, so they change
which entities PKH measures.

| Parameter | Meaning |
| :--- | :--- |
| `nEstimators` | Number of trees. The similarity takes values in steps of `1/nEstimators`. |
| `minSamplesLeaf` | Minimum number of labelled entities in each leaf. |
| `maxFeatures` | Features considered at each split: a positive count, a fraction in `(0, 1]`, `"sqrt"`, `"log2"`, or `None` for all features. The tutorial uses `1.0`. |
| `criterion` | Split rule: `"squared_error"`, `"absolute_error"`, or `"poisson"`. Poisson requires nonnegative labels with a positive sum. |
| `nJobs` | Parallel jobs for the sampling forest and the final predictor. `-1` uses all processors. |

### Final predictor

#### `finalPredictor`

- `random_forest` (default) fits an AutoGluon Random Forest.
- `autogluon` fits the models of the selected preset, or the families in
  `autoGluon.hyperparameters`, and a weighted ensemble when one can be fitted.
  It keeps the model with the lowest validation root mean squared error
  (RMSE). Ties favor a base model over the ensemble, then the model name.

Both modes refit the chosen model on all labels before they predict. Model
selection scores each model on a validation split of the labels, so with few
labels the comparison is noisy. In the tutorial's 20-label run, the default
Random Forest predicted the remaining pressures more accurately than the
`medium_quality` preset. For a small budget with `finalPredictor: autogluon`,
set `presets: best_quality`. It usually gives a better final predictor, at the
cost of a longer computation time.

#### `autoGluon`

Settings for the final predictor in both modes:

- `presets`: `"medium_quality"` (default), `"good_quality"`, `"high_quality"`,
  or `"best_quality"`.
- `timeLimit`: time limit in seconds for the initial fit (default `60`). The
  refit on all labels runs after it.
- `hyperparameters`: model settings by family, passed to `TabularPredictor.fit`
  (default `None`). The families are `CAT`, `DUMMY`, `GBM`, `KNN`, `LR`,
  `NN_TORCH`, `RF`, `XGB`, and `XT`. With `random_forest`, use only `RF`. With
  `autogluon` and `None`, the preset chooses the models.

A small training split can hold a single target value, so PKH sets
`allow_const_label: true` on `CAT` models unless you set it. An explicit `KNN`
model uses numeric features by default and needs at least `n_neighbors`
training rows after the validation split. With a bagged preset, keep the
preset's validation settings for `KNN`.

=== "Tune the Random Forest"

    <!-- prettier-ignore-start -->

    ```yaml
    {%
      include-markdown "../../../plugins/operators/active_learning/examples/ideal_gas/operation_pkh_tuned_rf.yaml"
    %}
    ```

    <!-- prettier-ignore-end -->

=== "Select among model families"

    <!-- prettier-ignore-start -->

    ```yaml
    {%
      include-markdown "../../../plugins/operators/active_learning/examples/ideal_gas/operation_pkh_autogluon.yaml"
    %}
    ```

    <!-- prettier-ignore-end -->

## Read the results

Besides its discovery space, a PKH operation links to the child `random_walk`
operation that ran the measurements and to a `DataContainer` that holds the
completed table. List them with:

```bash
ado show related operation <PKH operation identifier> --max-hops 1
```

!!! warning "Be careful if using `--use-latest operation`"

    Because PKH creates a child `random_walk`, `--use-latest operation` selects
    the child walk rather than the PKH operation. To view related resources,
    pass the explicit PKH identifier (starting with `operation-pkh@`, printed by
    `ado create operation` or listed with `ado get operations`) to
    `ado show related operation <id>`. To fetch the predictions dataset
    directly, use `ado get datacontainer --use-latest`.

### The predictions table

The `predictions` table of the `DataContainer` has one row per entity and
these columns:

- one column per input property, with the entity's coordinates
- `entityIdentifier`, the entity's identifier in the sample store
- the target, under its bare name, with the measured or predicted value
- `is_predicted`, `False` for a measurement and `True` for a prediction

The tutorial shows how to
[export the table](../examples/pkh.md#export-the-predictions) to
`pkh-results.json`. The stored table keeps integer measurements exact and
distinguishes numeric and text coordinates such as `1` and `"1"`. Binary
coordinates use ADO's `BLOB_VALUE_TYPE` tag and a base64-encoded `value`. When
a column mixes large integers with floating-point predictions, pandas can
round the integers during type inference. To keep their exact values, load the
columns with `dtype=object`:

```python
from pathlib import Path

import pandas as pd

from ado.core.datacontainer.resource import DataContainerResource

resource = DataContainerResource.model_validate_json(
    Path("pkh-results.json").read_text(encoding="utf-8")
)
columns = resource.config.tabularData["predictions"].data
table = pd.DataFrame(columns, dtype=object)
```

When PKH predicts, two labels on the `DataContainer` describe the predictor:

- `config.metadata.labels.predictor` names the AutoGluon model that made the
  predictions, such as `RandomForest_FULL`.
- `config.metadata.labels.predictorTrainingRows` records the smallest number
  of training rows among the regressors in that model, when they report it.
  Some families, such as `DUMMY`, keep the original training split or a single
  training fold. PKH logs a warning when this number is below the number of
  labels.

### The MMD² diagnostic

When at least two entities have labels, the PKH operation records the final
[MMD²](#3-measure-where-the-sample-is-thin) in `metadata.pkhMmdSquared`.
`ado create operation` prints it when the run ends, and
`ado get operation <PKH operation identifier> -o yaml` shows it later. Lower
values mean a closer match between the sample and the whole space, and zero
means that both have the same mean leaf profile.

!!! note

    PKH records only the final value. Each forest refit changes the similarity,
    so values computed with different forests are not comparable.

### The measurements

The `random_walk` operation from `ado show related` holds the measurements.
Export its measured targets as CSV, and count its successful and failed
measurement requests:

```bash
ado show measurements operation <random_walk identifier> -o csv
ado show stats operation <random_walk identifier>
```

The completed table, with the measured and predicted values, belongs to the
PKH operation's data container. See the warning in
[Read the results](#read-the-results).

## Troubleshooting

| Message or symptom | Cause | Fix |
| :--- | :--- | :--- |
| `PKH requires at least 4 target labels for AutoGluon and can reach at most …` | Existing labels plus `numberEntities` leave fewer than four labels for the final predictor. | Increase `numberEntities`, or measure every entity so that no prediction is needed. |
| `PKH requires a finite domain for constitutive property '…'` | An input property is continuous or unbounded. | Give the property explicit values, or a range with an interval. |
| `PKH prediction could not load …` | AutoGluon, or the backend of a configured model family, cannot be imported. PKH checks this when it validates the operation. | On macOS, XGBoost and LightGBM also need OpenMP: `brew install libomp`. |
| `targetOutput '…' must identify exactly one observed property` | The target is missing or ambiguous. | Use a unique target name or its qualified observed-property identifier. |
| `PKH requires exactly 1 experiment` | The measurement space has zero or several experiments. | Use a space with one experiment. It can return several outputs. |
| `random_forest accepts only RF hyperparameters.` | `autoGluon.hyperparameters` names another family. | Use only `RF`, or set `finalPredictor: autogluon` to compare families. |
| `Unsupported AutoGluon model families for PKH regression` | A family outside PKH's list. | Use one of the families that the message lists. |
| `Missing finite target measurement` | A selected entity returned no finite value for the target. | Inspect the measurements of the related `random_walk` operation. See the warning under [Requirements](#requirements). |
| `Non-finite predictions` | The final predictor returned infinite or undefined values, for example for targets beyond the `float32` range. | Rescale the target, or choose another model family. |
| Validation error on an unknown parameter | The configuration uses a name outside the PKH parameters. | Compare the name with the [parameter table](#configure-pkh). |
| `ado show related operation --use-latest` lists no data container | `--use-latest` selects the child `random_walk`, which `ado` creates after the PKH operation. | See the warning in [Read the results](#read-the-results). |

## What's next

<!-- markdownlint-disable line-length -->
<!-- markdownlint-disable no-inline-html -->
<!-- prettier-ignore-start -->

<div class="grid cards" markdown>

- :octicons-rocket-24:{ .lg .middle } **Try the PKH tutorial**

    ---

    Measure 20 of 1,215 gas conditions, predict the rest, and check the predictions against the ideal gas law.

    [Map a whole space from a few representative measurements :octicons-arrow-right-24:](../examples/pkh.md)

- :octicons-workflow-24:{ .lg .middle } **Also try TRIM**

    ---

    See how TRIM uses holdout scores to decide when to stop sampling.

    [TRIM operator :octicons-arrow-right-24:](trim.md)

- :octicons-search-24:{ .lg .middle } **Learn about Random Walk**

    ---

    PKH collects its measurements through a `random_walk` operation. See how
    that operator runs experiments.

    [Random Walk operator :octicons-arrow-right-24:](random-walk.md)

</div>

<!-- prettier-ignore-end -->

<!-- markdownlint-enable no-inline-html -->
<!-- markdownlint-enable line-length -->
