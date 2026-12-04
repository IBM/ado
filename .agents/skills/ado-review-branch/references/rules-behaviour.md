# Rules: behaviour

Applies to changed Python files, test modules included.

- `syntax` (`script`, `bug`) — a file does not parse. Verify:
  `uv run python -m py_compile <path>`. Fix: correct the syntax.
- `behaviour` (`judged`, `bug`) — the change does what the commits and
  description say, and it does not break callers. Verify: run it, as in
  [General Rules](../SKILL.md#general-rules), and compare with the target
  branch to tell a regression from a pre-existing bug. Fix: restore the
  behaviour the callers rely on.
