# Migrating from ado 1.x to ado 2.x

ado 2.x introduces a set of breaking changes that remove obsolete commands and
APIs. This guide describes each breaking change and shows how to update your
workflows.

## Non-breaking changes

### Renamed: `operationType: search` → `operationType: explore`

The `explore` operation type was previously serialised as `"search"`. It is now
serialised as `"explore"` to match what is shown in `ado get operators`.

**Existing YAML files and stored operations continue to work without
modification.** The value `"search"` is transparently accepted and treated as
`"explore"` when loading any resource.

To update stored operation records to the new canonical value, run:

```shell
ado upgrade operations
```

New operations and YAML files should use `operationType: explore`.

### Removed: `modulePath` in module configurations

The `modulePath` field of module configurations, such as the `module` of a
samplestore or a custom sampler, is no longer supported. For module
configurations that still use `moduleName`, such as custom samplers, modules are
loaded by importing the installed Python package it names. Sample stores are
selected by `moduleClass` alone; see
[Removed: samplestore `moduleName` and `modulePath`](#removed-samplestore-modulename-and-modulepath).

**Existing YAML files and stored resources continue to work without
modification.** The `modulePath` field is ignored when a resource is loaded and
is omitted when the resource is saved again.

To clean stored records, remove `modulePath` from your YAML files and run:

```shell
ado upgrade samplestores
```

For other resources that embed a module configuration, re-save them to drop the
field from the stored record.

## Breaking Changes

### Renamed: Python import package `orchestrator` → `ado`

The Python import package has been renamed from `orchestrator` to `ado`. This is
a breaking change for anyone who writes Python code that directly imports from
the package — custom actuators, operators, custom experiments, or scripts.

**Who is affected:** any code that contains `from orchestrator.` or
`import orchestrator.` statements, and any samplestore YAML files that contain
`moduleName` values beginning with `orchestrator.`.

**Before (ado 1.x):**

```python
from orchestrator.schema.property import ConstitutiveProperty
from orchestrator.modules.actuators.custom_experiments import custom_experiment
from orchestrator.schema.experiment import Experiment
```

**After (ado 2.x):**

```python
from ado.schema.property import ConstitutiveProperty
from ado.modules.actuators.custom_experiments import custom_experiment
from ado.schema.experiment import Experiment
```

**YAML files:** samplestore YAML files no longer use `moduleName`. A legacy
`moduleName` (including `orchestrator.*` values) is ignored when `moduleClass`
is registered, and can be removed:

```yaml
# Before
module:
  moduleName: orchestrator.modules.samplestores.my_store
  moduleClass: MySQLSampleStore

# After
module:
  moduleClass: MySQLSampleStore
```

See
[Removed: samplestore `moduleName` and `modulePath`](#removed-samplestore-modulename-and-modulepath)
for details.

To find all affected imports and module names in your codebase, run:

<!-- markdownlint-disable line-length -->

```shell
grep -rn "from orchestrator\|import orchestrator" .
grep -rn "orchestrator\." --include="*.yaml" --include="*.json" .
```

<!-- markdownlint-enable line-length -->

### Removed: operation `module` fields `moduleName` and `moduleClass`

Operations can no longer reference an operator with `moduleName` and
`moduleClass`. The `module` field of an operation must be one of:

- an operator reference, using `operatorName` and `operationType`
- a script, using `name`

The `modulePath`, `moduleType` and `moduleFunction` fields of an operation's
`module` are no longer supported either.

`moduleName`/`moduleClass` pairs that identify the built-in RandomWalk operator
(`random_walk`) or the RayTune operator (`ray_tune`) are temporarily
auto-upgraded to the `operatorName`/`operationType` format when an operation is
validated. A warning is printed when this happens. Run `ado upgrade operations`
to upgrade operations already stored in a metastore. This auto-upgrade will be
removed in ado 3.0.0.

Any other `module` that uses the old fields fails validation.

The `module` field is also required. In ado 1.x, an operation without a
`module` defaulted to RandomWalk. In ado 2.x, an operation without a `module`
fails validation with "Field required": set `module` explicitly, for example
with `operatorName: random_walk` and `operationType: explore`.

**Who is affected:** any operation YAML file whose `module` contains
`moduleName` or `moduleClass`, or that has no `module`.

**Before (ado 1.x):**

```yaml
operation:
  module:
    moduleName: orchestrator.modules.operators.randomwalk
    moduleClass: RandomWalk
  parameters:
    numberEntities: 10
```

**After (ado 2.x):**

```yaml
operation:
  module:
    operatorName: random_walk
    operationType: explore
  parameters:
    numberEntities: 10
```

Use `ado get operators` to list the available operators and their operation
types, and `ado template operation --operator-name OPERATOR_NAME` to generate a
valid operation YAML file.

Nested `moduleName` and `moduleClass` fields inside operation `parameters`, such
as those that configure a custom sampler, are unchanged.

### Removed: samplestore `moduleName` and `modulePath`

The `module` field of a samplestore no longer has `moduleName` or `modulePath`
fields. Sample stores are selected by the `moduleClass` field alone, which is
the class name the sample store is registered under. The built-in names are
`SQLSampleStore` and `CSVSampleStore`; installed plugins can register
additional names through the `ado.samplestores` entry-point group.

`moduleName`, `modulePath` and `moduleFunction` are temporarily auto-upgraded
when `moduleClass` resolves to a registered sample store, and a warning is
printed. Run `ado upgrade samplestores` to persist the upgraded form of sample
stores already stored in a metastore. If `moduleClass` is not registered, or is
claimed by multiple classes, the legacy fields are rejected. This auto-upgrade
will be removed in ado 3.0.0.

**Who is affected:** any samplestore YAML file whose `module` contains
`moduleName`, `modulePath` or `moduleFunction`.

**Before (ado 1.x):**

```yaml
specification:
  module:
    moduleName: ado.core.samplestore.sql
    moduleClass: SQLSampleStore
```

**After (ado 2.x):**

```yaml
specification:
  module:
    moduleClass: SQLSampleStore
```

### Renamed: `ado show entities` → `ado show measurements`

The `ado show entities` command has been renamed to `ado show measurements`. All
options and behaviour are unchanged; only the command name differs.

**Before (ado 1.x):**

```shell
ado show entities space <space-id>
ado show entities operation <operation-id> --property-format target -o csv
```

**After (ado 2.x):**

```shell
ado show measurements space <space-id>
ado show measurements operation <operation-id> --property-format target -o csv
```

### Renamed: `--query` → `--filter` in `ado get` and `ado show` commands

The `--query` long flag has been renamed to `--filter` across `ado get`,
`ado show trace`, and `ado show stats`. The short alias `-q` is unchanged.

**Before (ado 1.x):**

```shell
ado get operations --query labels.issue=123
ado show trace operation <op-id> --query status=failed
```

**After (ado 2.x):**

```shell
ado get operations --filter labels.issue=123
ado show trace operation <op-id> --filter status=failed
```

### Removed: legacy migrator system in `ado upgrade`

The legacy v1-era migrator system has been removed from `ado upgrade`. The
individual migration steps it provided (e.g. `entitysource_to_samplestore`,
`properties_field_removal`, `actuators_field_removal`, and several others) are
no longer available.

If you have ado resources that were created with a very early 1.x release and
have never been migrated, those resources can no longer be automatically
upgraded.

### Removed: `ado show requests` and `ado show results`

The `ado show requests` and `ado show results` commands have been removed. They
displayed `MeasurementRequest` and `MeasurementResult` metadata for an explore
operation in separate views. The `ado show trace` command supersedes both: it
provides the same information in a single, unified view with additional
capabilities such as field filtering, and YAML output.

**Before (ado 1.x):**

Inspect measurement requests for an operation:

```shell
ado show requests operation randomwalk-0.5.0-123abc -o csv --output-file requests.csv
```

Inspect measurement results metadata for an operation:

```shell
ado show results operation randomwalk-0.5.0-123abc -o csv --output-file results.csv
```

**After (ado 2.x):**

Use `ado show trace` to inspect the trace of measurement requests and optionally
metadata about the individual entity measurements made (the result metadata)

```shell
ado show trace operation randomwalk-0.5.0-123abc -o csv --output-file trace.csv
```

To see one row per entity (equivalent to the detail previously spread across the
two separate commands), add `--unroll-entities`:

<!-- markdownlint-disable line-length -->

```shell
ado show trace operation randomwalk-0.5.0-123abc --unroll-entities -o csv --output-file trace.csv
```

<!-- markdownlint-enable line-length -->

You can also filter by field or hide specific columns:

```shell
# Filter to failed requests only
ado show trace operation randomwalk-0.5.0-123abc --filter status=failed

# Hide a column
ado show trace operation randomwalk-0.5.0-123abc --hide uid
```

For the full `ado show trace` reference, see the
[ado CLI documentation](../../cli-reference/index.md#ado-show-trace).

### Removed: `ado get measurementrequest`

The `ado get measurementrequest` command (and its `request` alias) has been
removed. The `ado show trace` command supersedes it: use the `--filter` option
to look up a specific measurement request by ID.

**Before (ado 1.x):**

```shell
ado get request <ID> --from-operation <OP-ID> -o yaml
ado get request <ID> --from-space <SPACE-ID> -o yaml
ado get request <ID> --from-sample-store <SAMPLE-STORE-ID> -o yaml
```

**After (ado 2.x):**

```shell
ado show trace operation <OP-ID> --filter requestid=<ID> -o yaml
ado show trace space <SPACE-ID> --filter requestid=<ID> -o yaml
ado show trace store <SAMPLE-STORE-ID> --filter requestid=<ID> -o yaml
```

### Removed: `ado show summary`

The `ado show summary` command has been removed entirely. The markdown
prose-report output format (`-o md-report`) it provided has no direct
replacement.

For numeric and tabular space statistics (EXPERIMENTS, OPERATIONS,
EXPLORE_OPS, ENTITY_SPACE_SIZE, UNSAMPLED,
SAMPLED_COMPLETE, SAMPLED_PARTIAL, SAMPLED_FAILED, MATCHING_COMPLETE,
MATCHING_PARTIAL, MATCHING_FAILED), use `ado show stats discoveryspace`.

**Before (ado 1.x):**

```shell
ado show summary space space-abc123-456def
ado show summary space -l issue=123 -o csv --output-file summary.csv
```

**After (ado 2.x):**

```shell
ado show stats discoveryspace space-abc123-456def
ado show stats discoveryspace -l issue=123 -o csv --output-file summary.csv
```

### Removed: `ado show details`

The `ado show details` command has been removed entirely.

**`ado show details discoveryspace`** used to display aggregate statistics about
a space (number of experiments, measured entities, etc.). Use
`ado show stats discoveryspace` for the same numeric statistics, and
`ado show related discoveryspace` to list resources associated with the space.

**`ado show details operation`** used to display statistics stored in operation
metadata after an operation finished. Use `ado show stats operation` for numeric
operation statistics, and `ado show related operation` to list resources
associated with the operation.

**Before (ado 1.x):**

```shell
ado show details space space-abc123-456def
ado show details operation randomwalk-0.5.0-123abc
```

**After (ado 2.x):**

```shell
ado show stats discoveryspace space-abc123-456def
ado show related discoveryspace space-abc123-456def

ado show stats operation randomwalk-0.5.0-123abc
ado show related operation randomwalk-0.5.0-123abc
```

### Removed: legacy custom experiment format

Define custom experiments with the `@custom_experiment` decorator. ado no
longer loads a `custom_experiments.yaml` catalog file from an installed
package.

See
<!-- markdownlint-disable-next-line line-length -->
[Creating custom experiments](../../developer-guide/creating-custom-experiments.md).

**Who is affected:** any package that ships a `custom_experiments.yaml`
file, and any code that constructs `ActuatorCatalogExtensionConf` or
passes `parameters` to `custom_experiment_executor`.
