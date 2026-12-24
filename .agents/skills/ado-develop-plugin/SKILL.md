---
name: ado-develop-plugin
description: >-
  Guidelines for developing ado plugins (actuators, operators, custom
  experiments, and sample stores). Covers where to create the package, package
  structure, versioning, entry points, custom experiment decorators, testing,
  and linting. Use when creating, modifying, or reviewing an ado plugin; adding
  an actuator, operator, custom experiment, or sample store; or when the user
  asks how to extend ado.
---

# Plugin Development

> **Repository instructions:** When working in the ado repo, also follow its
> root `AGENTS.md`.

## Output Location

Decide where the package goes before creating any files. Use the first case
that applies:

### Cases

- **A. Under `plugins/`.** The user names a location under the ado repo's
  `plugins/`, or gives no location while the working directory is the ado repo
  and the user does not ask for an example. Create the package as
  `plugins/<type>/<package_name>`, where `<type>` is one of `actuators`,
  `operators`, `custom_experiments` or `samplestores`.
- **B. Under `examples/`.** The user names a location under the ado repo's
  `examples/`, or gives no location and asks for an example while the working
  directory is the ado repo. Create the package as `examples/<package_name>`.
- **C. Anywhere else.** The user names a location outside the ado repo's
  `plugins/` and `examples/`, including elsewhere inside the ado repo, or gives
  no location and the working directory is not the ado repo. Create the package
  only there, as `<location>/<package_name>` or `./<package_name>`. For example,
  "create a plugin named `my_plugin` in `/home/agent/work/output`" creates
  `/home/agent/work/output/my_plugin`.

The working directory is the ado repo when it, or an ancestor directory,
contains a `pyproject.toml` with `name = "ado-core"` and a `plugins/` directory.
Resolve the `plugins/...` and `examples/...` paths in cases A and B from that
directory (the ado repo root), not from the current working directory.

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

Each actuator, operator, or sample store is its own package, and custom
experiments can share one package. The package directory is determined by
[Output Location](#output-location).

### Directory Layout

Each plugin package should contain:

- `pyproject.toml` - Package configuration
- `tests/` - Unit and integration tests (keep within the plugin package)
- `examples/` - Example discoveryspace and operation files for the plugin
- Plugin implementation code in a `src/` directory (e.g. `src/my_plugin/`)

Packages under `plugins/` (case A) also contain a `VERSION` file (see
[Plugin Versioning](#plugin-versioning)).

---

## Package Setup

### Plugin Versioning

The versioning scheme depends on where the package is created.

**Under `plugins/` (case A):** each plugin has a `VERSION` file at its root
(e.g. `2.0.0`) and uses `hatchling` + `uv-dynamic-versioning` with a namespaced
git tag (e.g. `my-plugin/2.0.0`) as the version source. Start from
[assets/pyproject-toml-case-a.toml](assets/pyproject-toml-case-a.toml).
Tag prefixes use hyphens matching the plugin's directory name (e.g.
`my-plugin/` for `plugins/operators/my_plugin`).

**Under `examples/` (case B):** there is no `VERSION` file. Start from
[assets/pyproject-toml-case-b.toml](assets/pyproject-toml-case-b.toml),
which uses `uv-dynamic-versioning` with unprefixed ado release tags.

**Case C:** start from
[assets/pyproject-toml-case-c.toml](assets/pyproject-toml-case-c.toml),
which uses `hatchling` + `uv-dynamic-versioning` with unprefixed tags. Do not
create a `VERSION` file or a tag prefix.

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

### Workspace Membership

This section applies to in-tree packages (cases A and B).

By default, do not add in-tree plugins to `[tool.uv.workspace]` members in the
root `pyproject.toml`: workspace membership makes uv resolve the plugin's
dependencies together with ado's, which can change the root resolution. Only add
one when explicitly asked, for example when the plugin must be included in
`uv sync` for CI or cross-plugin dependency resolution.

If a plugin is added to the workspace, use `ado-core = { workspace = true }` in
its `[tool.uv.sources]`.

### Dependencies

**Always include `ado-core`** in `[project] dependencies`.

In-tree packages (cases A and B) that are not workspace members resolve
`ado-core` from the ado checkout with a `[tool.uv.sources]` path entry (see
[Workspace Membership](#workspace-membership)):

- Case A (`plugins/<type>/<package_name>`):
  `ado-core = { path = "../../..", editable = true }`
- Case B (`examples/<package_name>`):
  `ado-core = { path = "../..", editable = true }`

The paths are relative to the package directory and assume the layouts above.
Adjust them for deeper nesting: for example, a package at
`examples/<group>/<package_name>` needs `path = "../../.."`. Do not use
`{ workspace = true }` unless the package has been added to the workspace.

Case C installs `ado-core` from PyPI.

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

### Sample Stores: Entry Points

Sample stores use the `ado.samplestores` entry point. Use a class entry point by
default:

```toml
[project.entry-points."ado.samplestores"]
my_store = "my_plugin.stores:MySampleStore"
```

For a module that defines several sample stores, use a module entry point; ado
scans it for concrete `SampleStore` subclasses:

```toml
[project.entry-points."ado.samplestores"]
my_stores = "my_plugin.stores"
```

The entry-point name is only a label. Sample stores are referenced by the class
name they are registered under, so class names must be unique. Built-in names
(`SQLSampleStore`, `CSVSampleStore`) are reserved. If two plugin classes register
the same name, an error is logged and lookups of that name raise an error.

Entry-point modules are imported before their classes are registered, so do
not construct sample-store configs at module level. Define sample-store
resources in YAML (see the testing checklist), or construct configs at runtime
once the registry is loaded.

For the resource-side documentation, see `docs/resources/sample-stores.md` if
the source repo is available, otherwise see
<https://ibm.github.io/ado/latest/resources/sample-stores/#custom-sample-stores>.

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

- **Valid SampleStore YAML**: Create and validate a samplestore YAML that uses
  the sample store class

  ```bash
  uv run ado create samplestore -f samplestore.yaml --dry-run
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

Keep the validated `space.yaml`, `operation.yaml`, and any `samplestore.yaml` in
the package's `examples/` directory as its example YAML files.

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
