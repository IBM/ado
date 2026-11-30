# Rules: naming and types

Applies to changed Python files, test modules included.

- `annotations` (`script`, `design`) — a touched function has an unannotated
  parameter or return type
  ([General Conventions](../../../../AGENTS.md#general-conventions)). Verify:
  read the signature at the reported line. Fix: add the annotations.
- `short-names` (`script`, `design`) — a single-letter parameter or variable
  other than `i`, `j`, `k`, `_`
  ([General Conventions](../../../../AGENTS.md#general-conventions)). Verify:
  read the surrounding code; a conventional loop index is a false positive. Fix:
  rename to say what it holds.
- `naming` (`judged`, `design`) — PEP8 names, camelCase for pydantic model
  fields, clear self-explanatory names, and no renamed existing names
  ([General Conventions](../../../../AGENTS.md#general-conventions)). Verify:
  compare each changed or added name with `git show <target>:<path>` to detect a
  rename. Fix: restore the old name or use a descriptive one.
