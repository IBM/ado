# Rules: helpers and structure

Applies to changed Python files, test modules included.

- `private-helpers` (`script`, `design`) — a new private function is mentioned
  on at most one other line, or its body is a single call
  ([Helpers](../../../../AGENTS.md#helpers)). Verify: `git grep -nw <name>`
  lists the callers. Fix: inline it.
- `helpers` (`judged`, `design`) — every new private function or method
  satisfies the helper rules, including the ones the script cannot see, such as
  a private helper that renames an existing call
  ([Helpers](../../../../AGENTS.md#helpers)). Verify: read the body and the
  callers. Fix: inline it.
- `guard-clauses` (`judged`, `design`, Minor) — nesting that an early `return`,
  `continue`, or `raise` clearly removes
  ([General Conventions](../../../../AGENTS.md#general-conventions)). Report
  only when the inversion clearly improves readability. Fix: invert the
  condition.
- `structure` (`judged`, `design`) — new code is in the most specific existing
  subpackage and no new top-level package is created
  ([Structure Guidelines](../../../../AGENTS.md#structure-guidelines)); for
  plugin packages (actuators, operators, custom experiments), the package
  structure, entry-point, and decorator rules in
  [ado-develop-plugin](../../ado-develop-plugin/SKILL.md). Plugin versioning
  is a separate step. Verify: `git diff --name-status <target>...HEAD` shows new
  paths. Fix: move the code.
