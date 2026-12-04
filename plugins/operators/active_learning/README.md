# ADO Active Learning Operators

Operators that decide which entities of a finite ADO discovery space are worth
measuring when each experiment is expensive.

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
