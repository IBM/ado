<!-- markdownlint-disable code-block-style -->

# Build a surrogate model with PKH

In this tutorial, you model the pressure of a gas from its temperature, volume,
and amount. These conditions form the same grid of 1,215 combinations as in the
[TRIM tutorial](trim.md), and measuring all of them takes 1,215 experiments.
Predictive Kernel Herding (PKH) measures 20 of them and predicts the other 1,195
with a **surrogate model**, a model trained on the measurements. You then check
the predictions against the ideal gas law, $P = nRT/V$, and measure 20 more
conditions to see the predictions improve.

## Prerequisites

Use Python 3.11–3.13 and a current `ado` source checkout, and run the commands
from the repository root. See [Getting Started](../getting-started.md#installing)
to set up `ado`. Install `ado`, the PKH plugin, and the example experiment from
the same checkout:

```bash
pip install -e . \
  -e plugins/operators/active_learning \
  -e examples/trim/custom_experiments/
```

A **context** selects the database where `ado` stores resources and
measurements. Check the active context, the installed operators, and the
example experiment:

```bash
ado context
ado get operators
ado describe experiment calculate_pressure_ideal_gas
```

`pkh` appears as a `characterize` operator, and the experiment lists `pressure`
as its output. See the [context guide](../../cli-reference/index.md#ado-context)
to select another database.

## Step 1: Create the discovery space

A **discovery space** defines the candidate conditions and the experiment that
measures them. Each **entity** is one combination of temperature, volume, and
amount of gas. The **target** is the property to model, here pressure, and a
**label** is the measured target value of one entity.

Create the space with an empty sample store for its measurements:

```bash
ado create space \
  -f examples/trim/example_yamls/space_pressure.yaml --new-sample-store
```

The command prints the identifier of the new space. Your identifiers will
differ from the ones in this tutorial:

```text
Success! Created space with identifier: space-e57c29-dd07b1
```

The space defines this grid. Each range includes its lower bound and excludes
its upper bound:

| Property | Range | Step | Number of values |
| :--- | :--- | :--- | :--- |
| `temperature` | 270 to 300 K | 2 | 15 |
| `volume` | 1 to 10 m³ | 1 | 9 |
| `mol` | 0.1 to 1 mol | 0.1 | 9 |

The grid contains 15 × 9 × 9 = **1,215 entities**. When PKH selects an entity,
the `calculate_pressure_ideal_gas` experiment calculates its pressure.

## Step 2: Run PKH

The operation configuration is in
`plugins/operators/active_learning/examples/ideal_gas/operation_pkh.yaml`:

<!-- prettier-ignore-start -->

```yaml
{%
  include-markdown "../../../plugins/operators/active_learning/examples/ideal_gas/operation_pkh.yaml"
%}
```
<!-- prettier-ignore-end -->

These settings shape the run:

| Parameter | Value | Meaning |
| :--- | :--- | :--- |
| `targetOutput` | `pressure` | The property that guides selection and that the final model predicts |
| `numberEntities` | `20` | New entities to measure, pilot included |
| `pilotSize` | `5` | Labels drawn at random before herding starts |
| `epochLength` | `5` | New measurements between forest refits |

Start the operation:

```bash
ado create operation \
  -f plugins/operators/active_learning/examples/ideal_gas/operation_pkh.yaml \
  --use-latest space
```

`--use-latest space` runs the operation on the space that you just created, in
place of the identifier in the file. The run takes about a minute. It prints
the operation, including its `pkhMmdSquared` metadata, and ends with the PKH
operation identifier:

<!-- markdownlint-disable MD013 -->

```text
Success! Created operation with identifier operation-pkh@0.1.0-336e48f0 and it finished successfully.
```

<!-- markdownlint-enable MD013 -->

### What happens during the run

1. **Pilot:** PKH measures five entities chosen at random.
2. **Learn:** PKH fits a Random Forest to the five pressures. Each tree groups
   the gas conditions into regions called leaves.
3. **Select:** PKH measures one entity from the leaves that the sample covers
   least, compared with the whole grid. It waits for that pressure, then
   updates the leaf counts.
4. **Refit:** After every five new measurements, PKH refits the forest.
   Selection continues until 20 entities have pressures.
5. **Predict:** PKH fits the final model on the 20 pressures and predicts the
   other 1,195.

This selection is **herding**: PKH keeps the sample's leaf proportions close to
those of the whole grid. The
[operator guide](../operators/pkh.md#how-pkh-chooses-entities) explains the
score with a small example.

## Step 3: Inspect the results

### Check the measurements

```bash
ado show measurements space --use-latest --property pressure
```

The table lists the identifier and pressure of each of the 20 measured
entities. The row order can vary. This run starts with:

```text
INFO:   Using space space-e57c29-dd07b1.
┌───────┬──────────────────────────────────┬────────────────────┐
│ INDEX │ identifier                       │ pressure           │
├───────┼──────────────────────────────────┼────────────────────┤
│ 0     │ mol.0.1-temperature.296-volume.3 │ 82.03603116426667  │
│ 1     │ mol.0.4-temperature.274-volume.8 │ 113.9081378666     │
│ 2     │ mol.0.4-temperature.276-volume.2 │ 458.9583365136     │
```

### Export the predictions

PKH saves the completed table in a `DataContainer` linked to the operation.
List the operation's related resources, using your PKH operation identifier:

```bash
ado show related operation operation-pkh@0.1.0-336e48f0 --max-hops 1
```

The output lists the data container, the space, and the child `random_walk`
operation that ran the experiments:

```text
datacontainer
  - datacontainer-fb20fced
discoveryspace
  - space-e57c29-dd07b1
operation
  - random_walk@2.1.0-ad4593
```

Export the data container to JSON:

```bash
ado get datacontainer datacontainer-fb20fced -o json --output-file pkh-results.json
```

### Compare the predictions with the ideal gas law

The table holds 20 measured and 1,195 predicted pressures. Compute the exact
pressure of each predicted condition and the median relative error of the
predictions:

```python
from pathlib import Path

from ado.core.datacontainer.resource import DataContainerResource

resource = DataContainerResource.model_validate_json(
    Path("pkh-results.json").read_text()
)
table = resource.config.tabularData["predictions"].dataframe()
predicted = table[table["is_predicted"]]
R = 8.314462618  # gas constant in J/(mol·K)
ideal = predicted["mol"] * R * predicted["temperature"] / predicted["volume"]
median = ((predicted["pressure"] - ideal).abs() / ideal).median()
print(f"{len(predicted)} predictions, median relative error {median:.0%}")
```

Your numbers can differ slightly with platform and package versions:

```text
1195 predictions, median relative error 22%
```

Twenty measurements cover 1.6% of the grid. The model follows the trend of the
ideal gas law, and more measurements tighten its predictions.

## Step 4: Measure 20 more entities

Run the same command again:

```bash
ado create operation \
  -f plugins/operators/active_learning/examples/ideal_gas/operation_pkh.yaml \
  --use-latest space
```

PKH finds the 20 pressures from the first run in the sample store. They exceed
`pilotSize`, so herding starts at once, and the budget of 20 goes to new
entities. Export the new operation's data container as in Step 3, then run the
comparison again. With 40 measurements, the median error drops by about half:

```text
1175 predictions, median relative error 10%
```

## Next steps

- Change `numberEntities`, `pilotSize`, or `epochLength`, and compare the
  median error.
- Read [how PKH chooses entities](../operators/pkh.md#how-pkh-chooses-entities),
  including the math behind the selection score.
- Adapt PKH to your own finite space with the
  [configuration reference](../operators/pkh.md#configure-pkh).
- Try [TRIM](trim.md), which stops sampling when holdout scores stabilize or
  the run reaches its budget.
