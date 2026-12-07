# Review rules

The rule-review step of the skill checks every changed file against a fixed
list of rules, so a rule is never skipped because it was not thought of. The
rules are split into groups, one file each. A group is reviewed on its own, and
every rule in it gets a verdict for every changed file it applies to.

Some rules are checked by a script, the others by reading the code. Rules are
identified by a lowercase ID, for example `private-helpers`.

## Groups

| Group file | Applies to | Rules |
| --- | --- | --- |
| `rules-naming-types.md` | Python files | `annotations`, `short-names`, `naming` |
| `rules-pydantic.md` | Python files | `pydantic-fields`, `pydantic-conventions` |
| `rules-helpers-structure.md` | Python files | `private-helpers`, `helpers`, `guard-clauses`, `structure` |
| `rules-imports-yaml.md` | Python files | `relative-imports`, `yaml-loaders`, `serialization` |
| `rules-docs-comments.md` | Python files, documentation, skills, YAML files, any other file | `docstrings`, `process-comments`, `docstring-accuracy`, `model-config-docstring`, `comments`, `docs-accuracy`, `docs-missing` |
| `rules-test-fixtures-mocks.md` | test modules and `conftest.py` files | `test-mocks`, `fixture-placement`, `test-fixtures` |
| `rules-test-value.md` | test modules | `test-assertions`, `test-redundancy`, `test-strength`, `test-lifecycle`, `test-scope`, `test-missing` |
| `rules-behaviour.md` | Python files | `syntax`, `behaviour` |

"Python files" includes test modules. `test-missing` and `docs-missing` apply to
the branch as a whole, not to a file. `comments` applies to every changed file,
and `docs-accuracy` to documentation, skills, and YAML files.

## Scripted rules

The script `scripts/check_guidelines.py` checks the lines that `HEAD` adds or
changes relative to the merge base with the review target. It prints one line
per deviation as `<rule> <path>:<line> <message>` and ends with the number of
Python files scanned. A rule with no line for a file passed on that file,
except for a file with a `syntax` line, which no other rule checks.

Each line is a candidate. Confirm it by reading the code, then record it as a
finding with the tag shown in its group file, or record it as a false positive
with the reason. Do not drop a line without a record. The script does not
replace the judged rules: it finds only the violations that a syntactic check
can see.

## Rule format

Each rule in a group file reads:

- `id` (`script` or `judged`, tag) — what to check, linked to the section of
  [AGENTS.md](../../../../AGENTS.md) that defines it. `Verify:` is the command
  or step that confirms a candidate. `Fix:` is the fix to propose.

Tags are the report tags: `bug`, `design`, `test`, `docs`.

## Verdicts

A verdict for a rule on a file is `ok`, or the ID of the finding or observation
that records the problem, for example `F3`. A group is done for a file only when
every rule that applies to it has a verdict.

## AGENTS.md rules not covered by a group

- Test-Driven Development: a process rule; the resulting tests are checked by
  the `test-value` rules.
- Linting, Setup, and Running Tests: checked by the linting step of
  [SKILL.md](../SKILL.md#linting).
- Testing YAML Resources and Testing ado CLI Commands: checked as
  `docs-accuracy`.
- Commits and Pull Requests, and Security: not checked by this skill. Do not
  report commit titles or sign-offs.
- Links: not a rule.
