# Rules: pydantic

Applies to changed Python files that define or change pydantic models.

- `pydantic-fields` (`script`, `design`) — a default inside `Field`, or a
  mutable default value on a class field
  ([Pydantic](../../../../AGENTS.md#pydantic)). Verify: read the field at the
  reported line. Fix: assign the default to the annotated variable, or use
  `default_factory` inside `Field` for a mutable default.
- `pydantic-conventions` (`judged`, `design`) — the annotated form, a
  discriminated union for union types, and `Defaultable` for fields that accept
  `None` but default to another type
  ([Pydantic](../../../../AGENTS.md#pydantic)). Verify: compare with
  `ado/schema/entity.py` and `ExperimentType` in `ado/schema/experiment.py`.
  Fix: use the matching form.
