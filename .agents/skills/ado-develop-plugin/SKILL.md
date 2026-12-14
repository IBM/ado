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

- **A. The user indicates where the work or its outputs should go, outside the
  ado repo's `plugins/` and `examples/`.** Create the package only there, as
  `<location>/<package_name>`. For example, "store your outputs in
  `/home/agent/work/output`" creates `/home/agent/work/output/my_plugin`.
- **B. The user asks for an in-tree plugin, names a location under `plugins/`
  or `examples/`, or gives no location and the working directory is the ado
  repo.** Create the package under `plugins/<type>/<package_name>`
  (`actuators`, `operators` or `custom_experiments`), or under `examples/` when
  the user asks for an example.
- **C. Otherwise.** Create the package in `./<package_name>`.

The working directory is the ado repo when it, or an ancestor directory,
contains a `pyproject.toml` with `name = "ado-core"` and a `plugins/` directory.

The case sets how the package is versioned, installed, tested and linted. The
sections below give the details for each row:

| Package                        | Version source                  | Environment                | Run commands         | Lint                                        |
| ------------------------------ | ------------------------------- | -------------------------- | -------------------- | ------------------------------------------- |
| B, under `plugins/`            | `VERSION` + namespaced git tag  | ado venv                   | `uv run` from root   | pre-commit                                  |
| B, under `examples/`           | unprefixed ado release tag      | ado venv                   | `uv run` from root   | pre-commit                                  |
| A, working dir is the ado repo | static `version`                | ado venv                   | `uv run` from root   | `uv run ruff` / `uv run tombi` from root    |
| A elsewhere, or C              | static `version`                | active env with `ado-core` | no `uv run` prefix   | `uvx ruff` / `uvx tombi` in `<package_dir>` |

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
- `VERSION` - Under `plugins/` only (see [Plugin Versioning](#plugin-versioning))
- `tests/` - Unit and integration tests (keep within the plugin package)
- `yamls/` - Example discoveryspace and operation files for the plugin
- Plugin implementation code

---

## Package Setup

### Plugin Versioning

The versioning scheme depends on where the package is created.

**Under `plugins/` (case B):** each plugin has a `VERSION` file at its root
(e.g. `2.0.0`) and uses `hatchling` + `uv-dynamic-versioning` with a namespaced
git tag (e.g. `trim/2.0.0`) as the version source. Tag prefixes use hyphens
matching the plugin's directory name (e.g. `ray-tune/` for
`plugins/operators/ray_tune`).

**Under `examples/` (case B):** there is no `VERSION` file. Follow the
`pyproject.toml` of an existing example, e.g.
`examples/density_example/pyproject.toml`: `uv-dynamic-versioning` with
unprefixed ado release tags.

**Standalone, any other location (cases A and C):** set a static version and
use plain `hatchling` as the build backend. Do not create a `VERSION` file or a
tag prefix. Add the entry points from
[Plugin Registration](#plugin-registration) and, if the package uses a `src/`
layout, `[tool.hatch.build.targets.wheel] packages`:

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "my-plugin"
version = "0.1.0"
description = "Description of your plugin"
dependencies = [
  "ado-core",
]
```

Exception: if the package is in a git repository and will be shipped to a
remote Ray cluster via `fromSource` (see
[ado-run-operation-remote](../ado-run-operation-remote/SKILL.md)), use
`dynamic = ["version"]` with the `[build-system]`, `[tool.hatch.version]` and
`[tool.uv-dynamic-versioning]` blocks from the trim `pyproject.toml` (see
[pyproject.toml configuration](#pyprojecttoml-configuration-under-plugins)),
omitting `pattern-prefix`, so each build gets a unique version. If the package
is not in a git repository, keep the static version and bump it before each
remote run; otherwise Ray reuses the cached wheel with the same version.

**When making changes to a plugin, bump the version if needed** (edit `VERSION`
under `plugins/`, or `version` in `pyproject.toml` for standalone packages;
packages under `examples/` take their version from the ado release tag):

- **Patch** (`x.y.Z`): bug fixes, no behaviour change
- **Minor** (`x.Y.0`): new features, backwards compatible
- **Major** (`X.0.0`): breaking changes to the operator interface or output

If the plugin has a `version=` argument in a `@characterize_operation`
decorator (or equivalent), keep it in sync with `VERSION` (or the static
`version`).

#### pyproject.toml configuration (under `plugins/`)

Use the trim plugin as a reference: `plugins/operators/trim/pyproject.toml` if
the source repo is available, otherwise see
[trim `pyproject.toml`](https://github.com/IBM/ado/blob/main/plugins/operators/trim/pyproject.toml).

Set `pattern-prefix` to the plugin's namespaced tag prefix, and
`[tool.hatch.build.targets.wheel] packages` to the plugin's source directory.

Keep the `format-jinja` and `format-jinja-imports` entries unchanged: they give
every dev or dirty build a unique version, which remote Ray clusters need to
reinstall updated plugins.

### Dependencies

**Always include `ado-core`** in `[project] dependencies`.

### Installation

Install the package editable into the environment from the
[Output Location](#output-location) table:

```bash
uv pip install -e <package_dir>
```

For the ado venv, run it from the ado repo root, using an absolute path if the
package is outside the repo. Otherwise run it in the active environment that
has `ado-core`.

### Workspace Membership

This section applies to in-tree packages only. Standalone packages list
`ado-core` as a normal dependency and have no `[tool.uv.sources]` workspace
entry.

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

`--frozen` stops uv from creating a lock file or a separate `.venv` in the
package directory. After adding the dependency, reinstall the package as
described in [Installation](#installation) so the dependency is installed into
the environment the package uses. For in-tree workspace members (see
[Workspace Membership](#workspace-membership)), use plain `uv add`, which
updates the root `uv.lock`.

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
[Output Location](#output-location) table. Outside the ado venv, drop the
`uv run` prefix: `uv run` inside the package directory would create a separate
`.venv` for the package.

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

- **Unit tests pass**: Run pytest on the plugin package

  ```bash
  uv run pytest <package_dir>/tests/
  ```

Keep the validated `space.yaml` and `operation.yaml` in the package's `yamls/`
directory as its example YAML files.

---

## Linting

After making changes to plugin code, lint the package with the command from
the "Lint" column of the [Output Location](#output-location) table.

**pre-commit (case B):** run pre-commit from the ado repo root as
described in the root `AGENTS.md`. Pre-commit only checks files tracked by git,
so stage new files first:

```bash
git add <package_dir>
uv run pre-commit run -a
```

**`uv run` from the root (case A in the ado repo):** run the tools from the ado
repo root so they come from the top-level venv and uv does not create a
separate venv for the plugin:

```bash
uv run ruff format <package_dir>
uv run ruff check --fix <package_dir>
uv run tombi fmt <package_dir>
```

**`uvx` (case A elsewhere, or C):**

```bash
cd <package_dir>
uvx ruff format .
uvx ruff check --fix .
uvx tombi fmt .
```

Fix any issues that ruff cannot automatically resolve.
