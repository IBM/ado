<!-- markdownlint-disable code-block-style -->

# The FLORA Operator

!!! abstract "Characterization Operator"

    The `flora` operator selects entities from a finite discovery space within
    a fixed budget. It fits a surrogate model on the measured entities and
    uses that model to predict the target value for the remaining entities.

!!! tip

    For a step-by-step walkthrough on an example problem, see the
    [Minimise prediction risk with a forest, one measurement at a
    time](../examples/flora.md).

## Why Use FLORA?

Use FLORA when you want to concentrate a fixed measurement budget in regions
with few measurements. A Random Forest predicts the target by averaging the
predictions of many decision trees. FLORA gives priority to regions that contain
few labelled entities and where trees disagree. In an acid–base titration, for
example, pH can change sharply as the added base neutralises the acid.
Disagreement can help locate such a transition. When trees disagree, FLORA
gives more weight to regions with fewer measurements, all else being equal.

FLORA reuses existing target measurements. It returns a table of measured and
predicted values for the whole candidate pool, which is every point in the
finite grid of discrete values that defines the entity space.

Each tree assigns an entity to a final node called a **leaf**. The candidate
entities, their encoded features, and their leaf assignments must fit in the
memory available to the operator.

FLORA requires exactly one experiment in the measurement space. That
experiment can return several outputs. `targetOutput` selects the numeric
output that guides sampling and model training. The final predictor uses
AutoGluon, so FLORA runs on Python 3.11–3.13.

!!! warning "FLORA assumes a feasible space"

    FLORA assumes that every entity in the space returns a finite
    `targetOutput` value. If a selected entity returns none, for example because
    its configuration is infeasible, FLORA stops with an error and creates no
    data container. The measurements already taken stay in the sample store.

### Comparison with Other Operators

| Operator | Type | Budget | Sampling / Strategy | Primary Deliverable |
| :--- | :--- | :--- | :--- | :--- |
| **`flora`** | `characterize` | Fixed entity budget | Prioritize leaves with high tree disagreement and few measurements | Table of measured and predicted values |
| **[`pkh`](pkh.md)** | `characterize` | Fixed entity budget | Match the pool in forest leaf space | Table of measured and predicted values |
| **[`trim`](trim.md)** | `characterize` | Adaptive up to a point limit | Stop when holdout scores stabilize or TRIM reaches its budget | Surrogate model and predictions |
| **[`random_walk`](random-walk.md)** | `explore` | Fixed count or all entities | Sequential or random order (Sobol or CLHS with a custom sampler) | Sampled entity observations (no surrogate model) |
| **[`ray_tune`](ray-tune.md)** | `explore` | Sample or time budget, with optional early stopping | Optimize a target metric | Best observed configuration and stop reason |

## Quick Start

These steps create the titration space from the
[tutorial](../examples/flora.md#step-1-create-the-discovery-space) and model its
`ph`. Run the commands from the root of an `ado` checkout.

1. Install `ado`, the FLORA plugin, and the example experiment:

    ```bash
    pip install -e . \
      -e plugins/operators/active_learning \
      -e examples/titration/custom_experiments/
    ```

    This installs AutoGluon with its required dependencies for the final
    predictor. The last package provides the `titrate_strong_acid` experiment
    that the space uses.

2. Create the discovery space:

    ```bash
    ado create space \
      -f examples/titration/example_yamls/space_titration.yaml \
      --new-sample-store
    ```

    `--new-sample-store` creates an empty sample store for the measurements. The
    command prints the identifier of the new space.

3. Use this operation, which sets only the required `targetOutput` and
   `numberEntities`:

    <!-- prettier-ignore-start -->

    ```yaml
    {%
      include-markdown "../../../plugins/operators/active_learning/examples/titration/operation_flora_minimal.yaml"
    %}
    ```

    <!-- prettier-ignore-end -->

4. Run the operation on the space:

    ```bash
    ado create operation \
      --use-latest space \
      -f plugins/operators/active_learning/examples/titration/operation_flora_minimal.yaml
    ```

    `--use-latest space` replaces the placeholder identifier in the file with
    your latest space, the one from step 2. When the operation finishes, use the
    printed identifier to [read the results](#read-the-results).

!!! note "Remote Ray clusters"

    Install the plugin, and the backend of any model family that you
    configure, in the Python environment of the Ray job. See
    [Installing Python packages on a remote Ray cluster](../advanced/remote-execution.md#installing-python-packages-on-a-remote-ray-cluster).

---

## How FLORA Works

??? info "The math behind FLORA's selection"

    FLORA uses the disagreement between the trees of a Random Forest and the
    number of measurements in each leaf to score the remaining entities. It
    selects the entity with the highest score. A **label** is the measured target
    value for one entity.

    **1. The Pilot Sample (Bootstrap Phase)**

    FLORA first reads existing target measurements. Each entity with a target
    measurement counts once toward `pilotSize`. If an entity has several
    measurements of the target, FLORA uses the first finite one. If fewer than
    `pilotSize` labelled entities are available, FLORA selects additional
    unmeasured entities uniformly at random without replacement, using `seed`.
    These measurements provide the initial training data for the Random Forest.

    **2. Disagreement Between Trees**

    FLORA fits a Random Forest of $T$ trees on the labelled entities. Let
    $\hat{y}_t(\mathbf{x})$ be the prediction of tree $t$ for entity $\mathbf{x}$
    and $\bar{y}(\mathbf{x})$ the mean prediction of the trees. The **disagreement**
    of entity $\mathbf{x}$ is the variance of the tree predictions:

    $$
    d(\mathbf{x}) = \frac{1}{T} \sum_{t=1}^{T}
    \left( \hat{y}_t(\mathbf{x}) - \bar{y}(\mathbf{x}) \right)^2
    $$

    FLORA computes $d(\mathbf{x})$ for every entity in the pool. A high value
    means the individual trees give different predictions for that entity.

    **3. Leaf Gain**

    For each tree $t$ and leaf $\ell$, let

    - $p_{t\ell}$ be the number of pool entities in the leaf.
    - $c_{t\ell}$ be the number of measured entities in the leaf.
    - $D_{t\ell} = \sum_{\mathbf{x} \in \ell} d(\mathbf{x})$ be the total
      disagreement of the entities in the leaf.
    - $N$ be the number of entities in the pool.

    FLORA treats the leaf's mean disagreement as a proxy for its prediction error.
    The $p_{t\ell}$ pool entities share $c_{t\ell}$ labels, so the leaf's estimated
    risk is $\frac{D_{t\ell}}{N\,c_{t\ell}}$.

    One more label in the leaf lowers this risk by
    $\frac{D_{t\ell}}{N\,c_{t\ell}(c_{t\ell}+1)}$. The newly measured entity no
    longer needs a prediction, which removes a further
    $\frac{D_{t\ell}}{N\,p_{t\ell}}$. The **gain** of the leaf is the sum of both
    terms:

    $$
    g_{t\ell} = \frac{D_{t\ell}}{N}
    \left( \frac{1}{c_{t\ell}(c_{t\ell}+1)} + \frac{1}{p_{t\ell}} \right)
    $$

    The gain is large for leaves with high disagreement and few labels. It
    falls as labels accumulate. Every leaf of a fitted tree contains at least
    one measured entity, because the forest builds each leaf from labelled
    entities, so $c_{t\ell} \ge 1$.

    At each step, FLORA scores every unmeasured entity by the mean gain of the
    leaves it reaches, where $\ell_t(\mathbf{x})$ is its leaf in tree $t$:

    $$
    s(\mathbf{x}) = \frac{1}{T} \sum_{t=1}^{T} g_{t\,\ell_t(\mathbf{x})}
    $$

    FLORA selects $\arg\max_{\mathbf{x}} s(\mathbf{x})$ over the unmeasured
    entities. When several entities have exactly the same maximum score, it draws
    one of them uniformly with a seeded random generator.

    For example, consider two leaves in one tree of the forest. The pool contains
    ten entities, and four entities have target measurements:

    <!-- markdownlint-disable MD013 -->

    | Leaf | Pool count $p$ | Measured count $c$ | Total disagreement $D$ | Gain |
    | :--- | :--- | :--- | :--- | :--- |
    | Left | 6 | 1 | 3.0 | `0.3 × (1/2 + 1/6) = 0.200` |
    | Right | 4 | 3 | 0.8 | `0.08 × (1/12 + 1/4) = 0.027` |

    <!-- markdownlint-enable MD013 -->

    This tree contributes a larger gain for candidates in its left leaf, where
    one label supports six entities and disagreement is higher. FLORA averages
    that contribution with each candidate's gain from the other trees.

    **4. Refits and Stopping**

    Between refits, FLORA keeps the fitted trees and updates the measured count
    of each leaf after every new measurement. After fitting on $n$ measured
    entities, FLORA refits the forest when the number of measured entities
    reaches

    $$
    n + \left\lceil \frac{n}{\ln(n + 1)} \right\rceil
    $$

    Starting with five entities, the first four fits use 5, 8, 12, and 17
    measured entities. The interval between refits grows more slowly than the
    sample, so FLORA refits often while the forest is learning quickly and less
    often later. Each refit draws a new forest seed from `seed`. FLORA has no
    `epochLength` parameter.

    Sampling ends when the operation selects `numberEntities` new entities or
    exhausts the unmeasured pool. Existing target measurements count toward the
    pilot and training set, but they do not consume this budget.

    If some entities still have no label, FLORA fits the final predictor on all
    labels and predicts their targets. When every entity has a label, the table
    holds measurements only.

---

## Configuration Parameters

### Example Configuration

This example sets most parameters explicitly. Values shown are typical, not
required.

<!-- prettier-ignore-start -->

```yaml
{%
  include-markdown "../../../plugins/operators/active_learning/examples/titration/operation_flora.yaml"
%}
```

<!-- prettier-ignore-end -->

### Parameters at a Glance

| Parameter | Type | Default | Required |
| :--- | :--- | :--- | :--- |
| [`targetOutput`](#targetoutput) | `str` | — | Yes |
| [`numberEntities`](#numberentities) | `int` | — | Yes |
| [`pilotSize`](#pilotsize) | `int` | `5` | No |
| [`seed`](#seed) | `int \| None` | `42` | No |
| [`nEstimators`](#nestimators) | `int` | `100` | No |
| [`minSamplesLeaf`](#minsamplesleaf) | `int` | `2` | No |
| [`maxFeatures`](#maxfeatures) | `float \| int \| "sqrt" \| "log2" \| None` | `"sqrt"` | No |
| [`criterion`](#criterion) | `str` | `"squared_error"` | No |
| [`nJobs`](#njobs) | `int` | `1` | No |
| [`finalPredictor`](#finalpredictor) | `"random_forest"`, `"autogluon"` | `"random_forest"` | No |
| [`autoGluon`](#autogluon) | object | AutoGluon defaults | No |

---

Counts (`numberEntities`, `pilotSize`, `nEstimators`, and `minSamplesLeaf`)
must be positive integers. FLORA rejects parameters it does not define,
including `epochLength`.

### Core Parameters

#### `targetOutput`

The numeric target property to model, such as `ph`. Use its bare name or
fully qualified observed-property identifier. A single experiment can return
several outputs, but FLORA models only the selected target. The results table
names the target column after the bare name, so choose distinct names for the
target and input properties. FLORA reserves `entityIdentifier` and
`is_predicted` for the results table.

#### `numberEntities`

The maximum number of new entities selected for measurement, including pilot
additions. Existing target measurements do not consume this budget. Ten existing
measurements and a budget of twenty provide up to thirty training entities.

The budget cannot exceed the total pool size. Sampling ends early if fewer
unmeasured entities remain.

FLORA selects one entity at a time and uses `random_walk` to run the space's
experiment. Each selected entity must produce a finite measurement of
`targetOutput` before FLORA selects the next entity.

#### `pilotSize`

`pilotSize` sets the initial labelled-entity count. Existing labels count toward
the threshold. FLORA samples any shortfall uniformly without replacement. Keep
it below `numberEntities` when starting from an empty store to reserve budget
for active selection.

#### `seed`

An integer from `0` to `2³² − 1`, or `None`. It seeds the pilot draw, the
forests, and the tie-breaking, each with an independent random stream, and the
final predictor. Runs with the same seed, candidate pool, labels, and package
versions select the same entities.

### Random Forest Parameters

These parameters configure the sampling forest.

#### `nEstimators`

Each Random Forest contains this number of trees. More trees give a smoother
disagreement estimate.

!!! tip "Choosing the number of trees"

    With `nEstimators: 1`, every candidate has zero disagreement, so after the
    pilot FLORA samples uniformly from the unmeasured entities. Use at least
    two trees if you want disagreement to guide selection.

#### `minSamplesLeaf`

Each leaf must contain at least this number of training samples.

#### `maxFeatures`

`maxFeatures` controls the features considered per split. It accepts a positive
integer count, a fraction in `(0, 1]`, `"sqrt"`, `"log2"`, or `None` for all
features. The example uses `1.0` explicitly.

#### `criterion`

`criterion` selects the regression split rule. It accepts `"squared_error"`,
`"absolute_error"`, or `"poisson"`. Poisson requires nonnegative labels with a
positive sum.

#### `nJobs`

`nJobs` sets the parallel jobs for the sampling forest and the final
predictor. `-1` uses all processors.

### Final Predictor Parameters

#### `finalPredictor`

- `random_forest` (default) fits an AutoGluon Random Forest.
- `autogluon` fits the models of the selected preset, or the families in
  `autoGluon.hyperparameters`, and a weighted ensemble when one can be fitted.
  It keeps the model with the lowest validation root mean squared error (RMSE).

Both modes refit the chosen model on all labels before they predict, and both
need at least four labels when entities remain to predict. FLORA checks this
before it starts measuring.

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

FLORA and PKH share the final predictor. The
[PKH guide](pkh.md#autogluon) describes the defaults that the predictor applies
to `CAT` and `KNN` models.

## Read the results

Besides its discovery space, a FLORA operation links to the child
`random_walk` operation that ran the measurements and to a `DataContainer` that
holds the completed table. List them with:

```bash
ado show related operation <FLORA operation identifier> --max-hops 1
```

!!! warning "Be careful if using `--use-latest operation`"

    Because FLORA creates a child `random_walk`, `--use-latest operation`
    selects the child walk rather than the FLORA operation. To view related
    resources, pass the explicit FLORA identifier (starting with
    `operation-flora@`, printed by `ado create operation` or listed with
    `ado get operations`) to `ado show related operation <id>`. To fetch the
    predictions dataset directly, use `ado get datacontainer --use-latest`.

### The predictions table

The `predictions` table of the `DataContainer` has one row per entity and
these columns:

- one column per input property, with the entity's coordinates
- `entityIdentifier`, the entity's identifier in the sample store
- the target, under its bare name, with the measured or predicted value
- `is_predicted`, `False` for a measurement and `True` for a prediction

FLORA does not add predictions to the sample store as measurements. The
tutorial shows how to
[export the table](../examples/flora.md#export-the-predictions) and read it
with pandas.

When FLORA predicts, two labels on the `DataContainer` describe the predictor:

- `config.metadata.labels.predictor` names the AutoGluon model that made the
  predictions, such as `RandomForest_FULL`.
- `config.metadata.labels.predictorTrainingRows` records the smallest number
  of training rows among the regressors in that model, when they report it.

### The measurements

The `random_walk` operation from `ado show related` holds the measurements.
Export its measured targets as CSV, and count its successful and failed
measurement requests:

```bash
ado show measurements operation <random_walk identifier> -o csv
ado show stats operation <random_walk identifier>
```

---

## Troubleshooting

| Message or symptom | Cause | Fix |
| :--- | :--- | :--- |
| `targetOutput '...' must identify exactly one observed property` | The target is missing or ambiguous. | Use a unique target name or its qualified observed-property identifier. |
| `PKH requires exactly 1 experiment; found N.` | The discovery space has zero or multiple experiments. FLORA checks the space with the same validation as PKH. | Create a space containing one experiment. That experiment can return several outputs. |
| `PKH requires a finite domain for constitutive property '...'` | An input property is continuous or unbounded. | Give the property explicit values, or a range with an interval. |
| `FLORA requires at least 4 target labels for AutoGluon and can reach at most ...` | Existing labels plus `numberEntities` leave fewer than four labels for the final predictor. | Increase `numberEntities`, or measure every entity so that no prediction is needed. |
| `Missing finite target measurement for '...'` | A selected entity finished without a usable target value. | Inspect the measurement results for the related `random_walk` operation. See [Why Use FLORA?](#why-use-flora). |
| `random_forest accepts only RF hyperparameters.` | `autoGluon.hyperparameters` names another family. | Use only `RF`, or set `finalPredictor: autogluon` to compare families. |
| `PKH prediction could not load ...` | AutoGluon, or the backend of a configured model family, cannot be imported. FLORA uses the final predictor of PKH. | On macOS, XGBoost and LightGBM also need OpenMP: `brew install libomp`. |
| `Non-finite predictions` | The final predictor returned infinite or undefined values. | Rescale the target, or choose another model family. |
| `ado show related operation --use-latest` lists no data container | `--use-latest` selects the child `random_walk`, which `ado` creates after the FLORA operation. | See the warning in [Read the results](#read-the-results). |
| Validation error on an unknown parameter | FLORA rejects parameters it does not define, so typos are caught. | Check the name against [Parameters at a glance](#parameters-at-a-glance). |

---

## What's next

<!-- markdownlint-disable line-length -->
<!-- markdownlint-disable no-inline-html -->
<!-- prettier-ignore-start -->

<div class="grid cards" markdown>

- :octicons-rocket-24:{ .lg .middle } **Try FLORA**

    ---

    Build a surrogate model for pH from an acid–base titration space.

    [FLORA tutorial :octicons-arrow-right-24:](../examples/flora.md)

- :octicons-workflow-24:{ .lg .middle } **Also try PKH**

    ---

    See how PKH selects a sample that matches the whole space in the leaf
    space of a Random Forest.

    [PKH operator :octicons-arrow-right-24:](pkh.md)

- :octicons-workflow-24:{ .lg .middle } **Also try TRIM**

    ---

    See how TRIM uses holdout scores to decide when to stop sampling.

    [TRIM operator :octicons-arrow-right-24:](trim.md)

- :octicons-search-24:{ .lg .middle } **Learn about Random Walk**

    ---

    FLORA collects its measurements through a `random_walk` operation. See how
    that operator runs experiments.

    [Random Walk operator :octicons-arrow-right-24:](random-walk.md)

</div>

<!-- prettier-ignore-end -->

<!-- markdownlint-enable no-inline-html -->
<!-- markdownlint-enable line-length -->
