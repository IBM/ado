# Rules: imports and YAML

Applies to changed Python files, test modules included.

- `relative-imports` (`script`, `design`) — a relative import added to a file
  that had none
  ([Imports and Serialization](../../../../AGENTS.md#imports-and-serialization)).
  Verify: `git show <target>:<path>` has no relative import. Fix: use an
  absolute import.
- `yaml-loaders` (`script`, `design`) — a direct call to `yaml.safe_load` or
  `yaml.safe_dump`, or their `_all` forms
  ([Imports and Serialization](../../../../AGENTS.md#imports-and-serialization)).
  Verify: read the call at the reported line. Fix: import the C-backed loader
  and dumper with the pure-Python fallback and pass them explicitly.
- `serialization` (`judged`, `design`) — pydantic models are dumped with
  `ado.utilities.output.pydantic_model_as_yaml`, and YAML is read and written
  with the C-backed loader and dumper
  ([Imports and Serialization](../../../../AGENTS.md#imports-and-serialization)).
  Verify: `grep -n "yaml\.\|model_dump" <path>` on changed files. Fix: use the
  helper or the explicit loader and dumper.
