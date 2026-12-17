---
name: ado-develop-plugin
description: >-
  Guidelines for developing ado plugins (actuators, operators, and custom
  experiments). Covers where to create the package, package structure,
  versioning, entry points, custom experiment decorators, testing, and linting.
  Use when creating, modifying, or reviewing a plugin in the ado repo or in any
  other location; adding an actuator, operator, or custom experiment; or when
  the user asks how to extend ado.
---

# Plugin Development

Follow these instructions when creating or modifying ado plugins, whether in
the ado repo (`plugins/` or `examples/`) or in any other location. When working
in the ado repo, also follow its root `AGENTS.md`.

---

## Output Location

Decide where the package goes before creating any files. Use the first case
that applies:

### Cases

- **A. Under `plugins/`.** The user names a location under `plugins/`, or gives
  no location while the working directory is the ado repo and the user does not
  ask for an example. Create the package as `plugins/<type>/<package_name>`,
  where `<type>` is one of `actuators`, `operators` or `custom_experiments`.
- **B. Under `examples/`.** The user names a location under `examples/`, or
  gives no location and asks for an example while the working directory is the
  ado repo. Create the package as `examples/<package_name>`.
- **C. Anywhere else.** The user names a location outside the ado repo's
  `plugins/` and `examples/`, or gives no location and the working directory is
  not the ado repo. Create the package only there, as
  `<location>/<package_name>` or `./<package_name>`. For example, "create a
  plugin named `my_plugin` in `/home/agent/work/output`" creates
  `/home/agent/work/output/my_plugin`.

The working directory is the ado repo when it, or an ancestor directory,
contains a `pyproject.toml` with `name = "ado-core"` and a `plugins/` directory.

The [case](#cases) sets how the package is versioned, installed, tested and
linted. The sections below give the details for each row:

| Case | Version source                 | Environment           | Run commands                | Lint                                        |
| ---- | ------------------------------ | --------------------- | --------------------------- | ------------------------------------------- |
| A    | `VERSION` + namespaced git tag | ado venv              | `uv run` from root          | pre-commit                                  |
| B    | unprefixed ado release tag     | ado venv              | `uv run` from root          | pre-commit                                  |
| C    | git tag or `fallback-version`  | `<package_dir>/.venv` | `uv run` in `<package_dir>` | `uvx ruff` / `uvx tombi` in `<package_dir>` |

"Root" is the ado repo root. `<package_dir>` is the directory of the package.

---

## Plugin Structure

### Package Organization

At any location, each actuator or operator is its own package, and custom
experiments can share one package. In-tree paths:

- **Actuators**: Each actuator is its own package under `plugins/actuators/`
  - Note: In-tree actuator plugins currently use the `ado_actuators` namespace
    package, but this is not required for new actuator plugins
- **Operators**: Each operator is its own package under `plugins/operators/`
- **Custom Experiments**: Can have multiple custom experiments in a single
  package under `plugins/custom_experiments/`

### Directory Layout

Each plugin package should contain:

- `pyproject.toml` - Package configuration
- `tests/` - Unit and integration tests (keep within the plugin package)
- `examples/` - Example discoveryspace and operation files for the plugin
- Plugin implementation code

Packages under `plugins/` (case A) also contain a `VERSION` file (see
[Plugin Versioning](#plugin-versioning)).

---

## Package Setup

### Plugin Versioning

The versioning scheme depends on where the package is created.

**Under `plugins/` (case A):** each plugin has a `VERSION` file at its root
(e.g. `2.0.0`) and uses `hatchling` + `uv-dynamic-versioning` with a namespaced
git tag (e.g. `my-plugin/2.0.0`) as the version source. Start from
[references/pyproject-toml-case-a.toml](references/pyproject-toml-case-a.toml),
which declares `ado-core` and includes the `format-jinja` block. Tag prefixes
use hyphens matching the plugin's directory name (e.g. `my-plugin/` for
`plugins/operators/my_plugin`).

**Under `examples/` (case B):** there is no `VERSION` file. Start from
[references/pyproject-toml-case-b.toml](references/pyproject-toml-case-b.toml),
which uses `uv-dynamic-versioning` with unprefixed ado release tags, declares
`ado-core`, and gives dev and dirty builds unique versions for remote Ray runs.
Replace the example project name, package path and entry point with those of
your plugin.

**Case C:** use `hatchling` + `uv-dynamic-versioning` with the configuration
in [references/pyproject-toml-case-c.toml](references/pyproject-toml-case-c.toml),
so every build gets a unique version with or without a git repository. Do not
create a `VERSION` file or a tag prefix. Add the entry points from
[Plugin Registration](#plugin-registration) and, if the package uses a `src/`
layout, `[tool.hatch.build.targets.wheel] packages`.

**When making changes to a plugin, bump the version if needed** (edit `VERSION`
for case A, or create a new git tag or update `fallback-version` for case C;
case B takes its version from the ado release tag):

- **Patch** (`x.y.Z`): bug fixes, no behaviour change
- **Minor** (`x.Y.0`): new features, backwards compatible
- **Major** (`X.0.0`): breaking changes to the operator interface or output

If the plugin has a `version=` argument in a `@characterize_operation`
decorator (or equivalent), keep it in sync with the package's version source:
`VERSION` for case A, the ado release tag for case B, or the git tag or
`fallback-version` for case C.

#### pyproject.toml configuration (under `plugins/`)

In the case A reference, replace the example project name, package path and
entry point with those of your plugin. Set `pattern-prefix` to the plugin's
namespaced tag prefix, and `[tool.hatch.build.targets.wheel] packages` to the
plugin's source directory.

Keep the `format-jinja` and `format-jinja-imports` entries unchanged: they give
every dev or dirty build a unique version, which remote Ray clusters need to
reinstall updated plugins.

### Dependencies

**Always include `ado-core`** in `[project] dependencies`.

### Installation

For cases A and B, install the package editable into the ado venv from the ado
repo root:

```bash
uv pip install -e <package_dir>
```

For case C, run `uv sync` in the package directory. It creates `.venv` and
`uv.lock`, and installs `ado-core` and the package editable:

```bash
cd <package_dir>
uv sync
```

### Workspace Membership

This section applies to in-tree packages (cases A and B).

By default, plugins added in-tree are not workspace members and should not be
added to `[tool.uv.workspace]` members in the root `pyproject.toml`.

This means the plugins pyproject.toml should not include a `[tool.uv.sources]`
section resolving `ado-core` via `{ workspace = true }`.

Only add a plugin to the workspace when explicitly asked, for example when the
plugin must be included in `uv sync` for CI or cross-plugin dependency
resolution.

If you mistakenly add `ado-core = { workspace = true }` to a plugin's
`[tool.uv.sources]` without adding it to the workspace, `uv pip install` will
fail with:

```text
Failed to parse entry: `ado-core`
`ado-core` references a workspace ... but is not a workspace member
```

### Adding Dependencies with uv

Use `uv` to add new dependencies to your plugin, running it from the package
directory:

```bash
cd <package_dir>
uv add --frozen package-name
```

For cases A and B, `--frozen` stops uv from creating a lock file or a separate
`.venv` in the package directory. After adding the dependency, reinstall the
package as described in [Installation](#installation) so the dependency is
installed into the ado venv. Use plain `uv add` for in-tree workspace members
(see [Workspace Membership](#workspace-membership)), which updates the root
`uv.lock`, and for case C, which updates the package's `uv.lock` and `.venv`.

---

## Plugin Registration

### Actuators: Entry Points

Actuators use the `ado.actuators` entry point in `pyproject.toml`:

```toml
[project.entry-points."ado.actuators"]
my-actuator = "my_plugin.actuators:MyActuator"
```

Actuators may optionally include an `experiments.yaml` file for experiment
catalog definitions. Place it inside the wheel package directory (e.g.
`src/my_actuator/experiments.yaml` for `packages = ["src/my_actuator"]`);
hatchling includes it in the wheel automatically.

### Operators and Custom Experiments: Entry Points

Operators and custom experiments use entry points in `pyproject.toml`:

**Operator Example:**

```toml
[project.entry-points."ado.operators"]
ado-ray-tune = "ado_ray_tune.operator"
```

**Custom Experiment Example:**

```toml
[project.entry-points."ado.custom_experiments"]
min_gpu_experiment = "autoconf.min_gpu_recommender"
```

---

## Custom Experiments

### Decorator Requirements

Custom experiments **must** use the `@custom_experiment` decorator correctly:

```python
from typing import Any
from ado.modules.actuators.custom_experiments import custom_experiment
from ado.schema.property import ConstitutiveProperty

# Define your properties explicitly (or let ado infer from type annotations)
MyProperty = ConstitutiveProperty(...)

@custom_experiment(
    required_properties=[MyProperty, ...],
    optional_properties=[...],
    output_property_identifiers=["output1", "output2"],
    metadata={
        "description": "Clear description of what this experiment does"
    },
    parameterization={},
)
def my_custom_experiment(my_property: float, ...) -> dict[str, Any]:
    # Function parameters must match required/optional property identifiers
    return {"output1": ..., "output2": ...}
```

**Key Points:**

- Function **parameter names must match the property identifiers** — ado maps
  values to the function by name, not by position
- Positional parameters become required properties; keyword parameters become
  optional properties
- Type annotations on positional parameters allow ado to infer domains: `float`
  → continuous, `int` → discrete, `Literal` → categorical
- Return a `dict` whose keys include the `output_property_identifiers`

For the full decorator API and worked examples, see
`docs/developer-guide/creating-custom-experiments.md` if the source repo is
available, otherwise see
<https://ibm.github.io/ado/latest/developer-guide/creating-custom-experiments/>.

---

## Testing Requirements

### Unit & Integration Test Location

Keep unit and integration tests **within the plugin package** (at any
location), not in the top-level `tests/` directory of the ado repo.

### Testing Checklist

Before considering a plugin complete, verify the following. Run the commands as
shown in the "Run commands" column of the
[Output Location](#output-location) table for the package's case.

- **Plugin Installation**: Install the plugin as described in
  [Installation](#installation).

- **Confirm actuator or operator registration**: run one of the following and
  confirm the plugin is listed:

  ```bash
  uv run ado get actuators --details
  uv run ado get operators
  ```

- **Experiment execution**: Use the `run_experiment` tool to verify
  custom_experiment or actuator experiments can execute successfully — see
  [ado-run-experiment](../ado-run-experiment/SKILL.md). For example:

  ```bash
  uv run run_experiment point.yaml
  ```

- **Valid DiscoverySpace YAML**: Create and validate a discoveryspace YAML that
  uses the experiment/actuator

  ```bash
  uv run ado create discoveryspace -f space.yaml --dry-run
  ```

- **Valid Operation YAML**: Create and validate an operation YAML that uses the
  operator

  ```bash
  uv run ado create operation -f operation.yaml --dry-run
  ```

- **Unit tests pass**: Run pytest on the plugin package's `tests/` directory.
  For cases A and B, run from the root:

  ```bash
  uv run pytest <package_dir>/tests/
  ```

  For case C, run from `<package_dir>`:

  ```bash
  uv run pytest tests/
  ```

Keep the validated `space.yaml` and `operation.yaml` in the package's `examples/`
directory as its example YAML files.

---

## Linting

After making changes to plugin code, lint the package with the command from
the "Lint" column of the [Output Location](#output-location) table.

**pre-commit (cases A and B):** run pre-commit from the ado repo root as
described in the root `AGENTS.md`. Pre-commit only checks files tracked by git,
so stage new files first:

```bash
git add <package_dir>
uv run pre-commit run -a
```

**`uvx` (case C):**

```bash
cd <package_dir>
uvx ruff format .
uvx ruff check --fix .
uvx tombi fmt .
```

Fix any issues that ruff cannot automatically resolve.
