# Rules: documentation and comments

Applies to every changed file: `docstrings`, `docstring-params`,
`process-comments`, and `docstring-accuracy` to Python files; `docs-accuracy` to
documentation, skills, and YAML files; `comments` to all of them.
`docs-missing` applies to the branch as a whole.

- `docstrings` (`script`, `docs`) — a touched function has no docstring
  ([General Conventions](../../../../AGENTS.md#general-conventions)). Verify:
  read the function at the reported line. Fix: add a Google-style docstring.
- `docstring-params` (`script`, `docs`) — a touched function whose docstring has
  an Args, Returns, Yields, or Raises section disagrees with the code: a
  parameter missing from or extra in Args, no Args section for a function with
  parameters, a returned or yielded value without a Returns or Yields section, a
  Returns section for a function that returns nothing, or an explicit `raise`
  without a Raises section
  ([Writing Documentation and Comments](../../../../AGENTS.md#writing-documentation-and-comments)).
  The script skips functions named `test_*`; read their docstrings yourself.
  Verify: read the function body. Fix: update the docstring.
- `process-comments` (`script`, `docs`) — an added line narrates the
  development process, such as "written before implementation" or "expected to
  fail"
  ([Writing Documentation and Comments](../../../../AGENTS.md#writing-documentation-and-comments)).
  Verify: read the line. Fix: remove it.
- `docstring-accuracy` (`judged`, `docs`) — for every changed function or
  method, the docstring still describes what it does, even if the docstring is
  not in the diff. The script covers parameters, returns, and raises; this rule
  covers changed behaviour, defaults, and side effects such as caching
  ([Writing Documentation and Comments](../../../../AGENTS.md#writing-documentation-and-comments)).
  Verify: read the function body and compare it with the docstring. Fix: update
  the docstring.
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
