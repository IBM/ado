# ADO Active Learning Operators

Operators that decide which entities of a finite ADO discovery space are worth
measuring when each experiment is expensive.

- [`pkh`](#pkh-predictive-kernel-herding) measures a representative sample of
  the space and returns a completed table.
- [`flora`](#flora) measures the entities where Random Forest trees disagree
  most and saves a predictor of the target.

## PKH: Predictive Kernel Herding

The `pkh` characterize operator measures a fixed budget of entities and returns
a complete table for the space: measured values where it ran the experiment and
predictions everywhere else. It chooses entities in four steps:

1. **Start from what is known.** Target values already in the sample store
   count toward a small random pilot.
2. **Learn similarity.** A Random Forest trained on the measurements groups
   the entities into leaves. Entities that share leaves in many trees are
   similar.
3. **Measure where the sample is thin.** PKH measures the entity from the
   leaves that the sample covers least compared with the whole space, waits for
   its value, and refits the forest every few measurements.
4. **Complete the table.** A final AutoGluon model trained on all measurements
   predicts the remaining entities.

The discovery space needs a finite grid and exactly one experiment, and
`targetOutput` selects the numeric output to model.

## FLORA

The `flora` characterize operator measures a fixed budget of entities and saves
a predictor of the target together with a table of measured and predicted
values. It chooses entities in four steps:

1. **Start from what is known.** Target values already in the sample store
   count toward a small random pilot.
2. **Measure disagreement.** A Random Forest trained on the measurements
   predicts every entity. The variance of the trees' predictions is the
   entity's disagreement.
3. **Spend labels where they help most.** FLORA scores each entity by the
   disagreement of its leaves and the number of measurements they hold, waits
   for the selected entity's value, and refits the forest at a growing
   interval.
4. **Save a predictor.** A Random Forest, or optionally AutoGluon, trained on
   all measurements predicts the remaining entities. FLORA writes
   `combined_predictions.csv`, `metadata.json` and the model to
   `{outputDirectory}_finalized/`.

The discovery space needs a finite grid and exactly one experiment, and
`targetOutput` selects the numeric output to model.

## Installation

From the root of an `ado` checkout:

```bash
pip install -e . -e plugins/operators/active_learning
```

On Python 3.11–3.13, this installs AutoGluon for the final predictor. To add
CatBoost, LightGBM, and XGBoost to model selection, install the extra:

```bash
pip install -e "plugins/operators/active_learning[autogluon]"
```

## Learn more

- [PKH operator guide](../../../docs/user-guide/operators/pkh.md)
- [Tutorial: build a surrogate model with PKH](../../../docs/user-guide/examples/pkh.md)
- [FLORA operator guide](../../../docs/user-guide/operators/flora.md)
- [Tutorial: FLORA surrogate modeling](../../../docs/user-guide/examples/flora.md)
