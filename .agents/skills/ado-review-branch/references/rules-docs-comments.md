# Rules: documentation and comments

Applies to every changed file: `docstrings`, `process-comments`,
`docstring-accuracy`, and `model-config-docstring` to Python files;
`docs-accuracy` to documentation,
skills, and YAML files; `comments` to all of them. `docs-missing` applies to
the branch as a whole.

- `docstrings` (`script`, `docs`) — a touched function has no docstring
  ([General Conventions](../../../../AGENTS.md#general-conventions)). Verify:
  read the function at the reported line. Fix: add a Google-style docstring.
- `process-comments` (`script`, `docs`) — an added line narrates the
  development process, such as "written before implementation" or "expected to
  fail"
  ([Writing Documentation and Comments](../../../../AGENTS.md#writing-documentation-and-comments)).
  Verify: read the line. Fix: remove it.
- `docstring-accuracy` (`judged`, `docs`) — for every changed function or
  method, the docstring still describes what it does, even if the docstring is
  not in the diff. The `pydoclint` pre-commit hook covers parameters, returns,
  and raises; this rule covers changed behaviour, defaults, and side effects
  such as caching
  ([Writing Documentation and Comments](../../../../AGENTS.md#writing-documentation-and-comments)).
  Also check that `Args:`/`Raises:` sections and `# noqa` annotations follow
  the pydoclint rules in [Linting](../../../../AGENTS.md#linting) (Typer
  entry points, `Raises:` contents, `pytest.raises` in tests).
  Verify: read the function body and compare it with the docstring. Fix:
  update the docstring.
- `model-config-docstring` (`judged`, `docs`) — the class docstring of a
  pydantic model has an `Attributes:` section. Pydantic serialises the class
  docstring into the model's JSON schema `description`, so the section
  duplicates the field descriptions there; the DOC601 and DOC603 violations
  its absence causes are silenced with `# noqa: DOC601, DOC603` on the closing
  quotes ([Linting](../../../../AGENTS.md#linting)).
  Verify: `grep -n "Attributes:" <changed Python files>` and check whether
  each hit sits inside the docstring of a pydantic model. Fix: remove the
  section and append `# noqa: DOC601, DOC603` to the closing quotes of the
  docstring.
- `comments` (`judged`, `docs`) — comments, docstrings, and prose describe only
  what the code does, not what it does not do, how other functions use it, or
  the conversation that produced it
  ([Writing Documentation and Comments](../../../../AGENTS.md#writing-documentation-and-comments)).
  Verify: read each added comment and paragraph. Fix: rewrite or remove it.
- `docs-accuracy` (`judged`, `docs`) — CLI commands and options in
  documentation and skills exist, and resource YAML is valid
  ([Testing ado CLI Commands](../../../../AGENTS.md#testing-ado-cli-commands),
  [Testing YAML Resources](../../../../AGENTS.md#testing-yaml-resources)).
  Verify: `uv run ado <command> --help` for each command, and
  `uv run ado create <kind> -f <file> --dry-run` for each YAML file. Fix:
  correct the command or YAML.
- `docs-missing` (`judged`, `docs`, branch-wide) — a user-facing addition has no
  documentation under `docs/`: a new or changed CLI command or option, a field
  in a resource YAML model (discoveryspace, operation, samplestore,
  datacontainer, actuatorconfiguration, document), or an actuator, operator, or
  experiment. This applies even when no documentation file changed. Verify: list
  the additions from `git diff <target>...HEAD -- ado plugins`, and for each run
  `grep -rn "<field, option, or name>" docs/`; no match is a finding. Fix: add
  the name and its meaning to the page that describes the resource or command.
