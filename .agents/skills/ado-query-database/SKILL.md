---
name: ado-query-database
description: >-
  Covers how to query ado catalog listings (available experiments and operators),
  ado metastores (resource metadata queries), and ado samplestores (measurement
  data queries) via the ado CLI tool. Use when the user asks what experiments,
  actuators, or operators are available; to list projects or contexts or check the
  active context or project; to list or find ado resources like spaces, operations,
  or datacontainers; to get ado resource schemas; to filter resources by metadata or
  labels; or to retrieve/export entities and measurement data.
---

# Query ado Data

ado stores data in two places:

1. **Metastore**: Metadata about all resources (operations, discoveryspaces,
   samplestores, datacontainers, actuatorconfigurations, documents)
2. **Samplestores**: Entities and measurements made on them

Installed **plugins** (experiments, actuators, operators) and **contexts**
(projects) are listed with the same `ado get` / `ado context` CLI patterns.

## Guidelines

- When getting a list of resources the output will always be tabular formatted
  string
- Do not change context to answer a query unless specifically requested -
  metadata and data is context specific

### Fast Querying

DOs:

- IMPORTANT Before deciding on what to query check the resource schema to
  confirm what is available in metadata - ado template RESOURCETYPE
  --include-schema
- Write lists for reading with `-o csv --output-file`, then read the file.
  Stdout capture of `ado get --details` can be truncated by agent harness. See
  [ado-use-cli](../ado-use-cli/SKILL.md) (Output Format and File Handling).
- Use Server side filtering
  - prefer --filter or --matching to fetching metadata and filtering on client
    side
- Fetch metadata over fetching data
  - if a query can be answered via metadata it is much faster
  - filter via metadata first if possible, before obtaining data
- Consider writing a script directly using SQLResourceStore API if the CLI is
  not expressive enough BEFORE fetching data
  - you can make batch requests e.g. getResources - much faster than one-by-one
    requests

DONTs

- Do not fetch discoveryspace or operation data for summary queries
  - Do not use: ado show measurements, ado show trace
  - Do not instantiate DiscoverySpace or SQLResourceStore instances
- Only use these commands or classes when drilling down on a narrow set of
  resources

### Using Resource models

Each resource type has a Pydantic model. If working in code you can import these
models directly (source repo required) or inspect their JSON schema via Python.

| Resource type | Class | Import path |
| --- | --- | --- |
| `discoveryspace` | `DiscoverySpaceResource` | `ado.core.discoveryspace.resource` |
| `samplestore` | `SampleStoreResource` | `ado.core.samplestore.resource` |
| `datacontainer` | `DataContainerResource` | `ado.core.datacontainer.resource` |
| `operation` | `OperationResource` | `ado.core.operation.resource` |
| `actuatorconfiguration` | `ActuatorConfigurationResource` | `ado.core.actuatorconfiguration.resource` |
| `document` | `DocumentResource` | `ado.core.document.resource` |

To inspect a model's JSON schema without reading the source:

```python
uv run python -c \
  "from ado.core.discoveryspace.resource import DiscoverySpaceResource; \
import json; print(json.dumps(DiscoverySpaceResource.model_json_schema()))"
```

Replace `DiscoverySpaceResource` with any class from the table above.

## Querying Metadata

### Listing Resources

Get a general overview of what's present:

```bash
uv run ado get $RESOURCETYPE --details -o csv --output-file /tmp/ado-$RESOURCETYPE-details.csv
```

Returns an age-sorted list (most recent last) of resources of the specified
type. Read the file; do not treat stdout as complete.

**Resource types**: `operations` (`op`), `discoveryspaces` (`space`),
`samplestores` (`store`), `datacontainers` (`dcr`), `actuatorconfigurations`
(`ac`), `documents` (`doc`)

### Resource Statistics

`--stats` adds statistics columns to the table without fetching full resource
data. Supported for **operations**, **discovery spaces**, **sample stores**, and
**data containers**. With `-o yaml` or `-o json` the statistics are added under
`metadata.stats` using lowercase keys (e.g. `total_measurements`).

```bash
# Operations
uv run ado get operations --stats -o csv --output-file operations-stats.csv
uv run ado get operation OPERATION_ID --stats --no-trunc

# Discovery Spaces
uv run ado get spaces --stats -o csv --output-file spaces-stats.csv
uv run ado get space SPACE_ID --stats --no-trunc
# Include property domains in space table output
# (constitutive, parameterized, optional, all, or specific IDs)
uv run ado get spaces -p constitutive -o csv --output-file /tmp/ado-spaces-properties.csv
uv run ado get space SPACE_ID -p all -o csv --output-file /tmp/ado-space-properties.csv

# Sample Stores
uv run ado get samplestores --stats -o csv --output-file samplestores-stats.csv
uv run ado get samplestore SAMPLESTORE_ID --stats --no-trunc

# Data Containers
uv run ado get datacontainers --stats -o csv --output-file datacontainers-stats.csv
uv run ado get datacontainer DATACONTAINER_ID --stats --no-trunc
```

**Operations** extra columns: `TOTAL_MEASUREMENTS`, `SUCCESSFUL_MEASUREMENTS`,
`FAILED_MEASUREMENTS`, `SAMPLED_ENTITIES` (entities with at least one measurement,
whether successful, failed, or both).

**Discovery Spaces** extra columns: `EXPERIMENTS`, `OPERATIONS`, `EXPLORE_OPS`,
`SAMPLED_ENTITIES` (entities with at least one measurement, whether successful,
failed, or both).

**Sample Stores** extra columns: `ENTITIES`, `RESULTS`, `EXPERIMENTS`.

**Data Containers** extra columns: `TABLES`, `LOCATIONS`, `KEY_VALUES`,
`DATA_BYTES`.

### Filtering Resources

Filter resources based on metadata fields using MySQL JSON Path queries:

```bash
uv run ado get $RESOURCETYPE --filter 'path=candidate'
```

- Use single quotes around the candidate (required for strings, dictionaries,
  arrays)
- Path is dot-separated (e.g., `config.metadata.labels`)
- Candidate is a valid JSON value
- Can specify `--filter` multiple times (all filters must match)

**Examples:**

```bash
# Find operations using a specific operator
uv run ado get operations --filter 'config.operation.module.operatorName=ray_tune'

# Find spaces with a specific experiment
uv run ado get spaces --filter 'config.experiments={"experiments":{"identifier":"finetune-lora-fsdp-r-4-a-16-tm-default-v2.0.0"}}'

# Combine multiple filters
uv run ado get operations --filter 'config.operation.parameters.batchSize=1' \
  --filter 'status=[{"event": "finished", "exit_state": "success"}]'

# Project overview report
uv run ado get document -q 'config.metadata.name=project_report' --details

# Study document (see create-study-document)
uv run ado get document -q 'config.metadata.name=study-$ID' --details
```

For extensive examples, see
<https://ibm.github.io/ado/latest/resources/metastore/>

### Filtering by Labels

Filter resources by labels:

```bash
uv run ado get $RESOURCETYPE -l key=value
```

Can specify multiple times (all labels must match):

```bash
uv run ado get operations -l labelone=valueone -l label_two=value_two
```

### Matching Spaces

Find spaces matching a point or another space:

```bash
# Match spaces containing a specific entity point
uv run ado get space --matching-point point.yaml --details \
  -o csv --output-file /tmp/ado-matching-point.csv

# Match spaces similar to another space (by ID)
uv run ado get space --matching-space space-abc123-456def --details \
  -o csv --output-file /tmp/ado-matching-spaces.csv

# Match spaces similar to a space configuration (without creating it)
uv run ado get space --matching-space space.yaml --details \
  -o csv --output-file /tmp/ado-matching-spaces.csv
```

**Note**: `--matching-point` and `--matching-space` are exclusive to spaces and
override `--filter` and `--label`. `--matching-space` accepts either a space
configuration file or a space ID.

### Related Resources

#### ado show related

Get IDs of all resources related to another resource (parent or child),
traversing the full relationship graph:

```bash
uv run ado show related $RESOURCETYPE [RESOURCE_ID] [--use-latest]
```

**Supported types**: `operation` (`op`), `samplestore` (`store`),
`discoveryspace` (`space`)

**Example:**

```bash
uv run ado show related space space-abc123-456def
```

#### ado get --related-to

Filter `ado get` results to resources related to a specific source resource,
including multi-hop relationships (e.g. operations linked to a space that is
linked to a store). Specify the source as `kind=id` (shorthand aliases supported):

```bash
uv run ado get $RESOURCETYPE --related-to kind=SOURCE_ID
```

Not supported for `actuator`, `experiment`, `operator`, or `context`. Cannot be
combined with a direct resource ID or `--use-latest`. Can be combined with
`--filter`, `--label`, `--matching-point`, and `--matching-space`.

**Examples:**

```bash
# All operations related to a sample store
uv run ado get operations --related-to samplestore=STORE_ID

# All spaces related to a sample store (name only)
uv run ado get spaces --related-to samplestore=STORE_ID -o name

# Operations related to a space, narrowed by a metadata filter
uv run ado get operations --related-to discoveryspace=SPACE_ID \
  --filter config.metadata.name=my-op
```

## Querying Data

### Show Entities

Get entities and their measurements from a space, operation, or samplestore:

```bash
uv run ado show measurements RESOURCE_TYPE [RESOURCE_ID] \
                  [--use-latest] [--file | -f <file.yaml>]\
                  [--property-format {observed | target}] \
                  [--output | -o {csv | json | table}] \
                  [--output-file <path>] \
                  [--property <property-name>] \
                  [--include-properties | -p <properties>] \
                  [--include {sampled | matching | missing | \
                              unsampled | measured}] \
                  [--aggregate {mean | median | variance | std | min | max}]
```

**Resource types**: `operation` (`op`), `discoveryspace` (`space`),
`samplestore` (`store`)

**Key options:**

- `--include` (spaces only): `sampled`, `unsampled`, `matching`, `missing`
- `--include` (samplestore): only `measured` is accepted; `sampled`,
  `unsampled`, `matching`, and `missing` are rejected with an error
- `--property-format`: `observed` (one row per entity) or `target` (one row per
  entity-experiment pair)
- `--output` (or `-o`): `csv`, `json`, or `table`
- `--output-file` specifies a file path to write the output to. If not provided,
  output is written to stdout.
- `--property`: Filter specific properties (can specify multiple times).
  Output keeps `identifier` and the listed columns only; also list any input
  (constitutive) properties you need.
- `--include-properties` (or `-p`): Include experiment properties (`constitutive`,
  `parameterized`, `optional`, `all`, or comma-separated property names). Cannot
  be combined with `--property`.
- `--aggregate`: Aggregate multiple values

**Examples:**

```bash
# Show matching entities in a space as CSV
uv run ado show measurements space space-abc123-456def --include matching \
                                             --property-format target \
                                             -o csv --output-file space-abc123-456def-entities.csv

# Show entities from an operation with specific properties
uv run ado show measurements operation randomwalk-0.5.0-123abc \
                  --property my-property-1 \
                  --property my-property-2 \
                  -o csv --output-file randomwalk-0.5.0-123abc.csv

# Show measurements with experiment properties included
uv run ado show measurements space space-abc123-456def -p constitutive,parameterized
uv run ado show measurements operation randomwalk-0.5.0-123abc -p all -o csv \
  --output-file op-measurements.csv

# Show all measured entities in a samplestore
uv run ado show measurements samplestore store-abc123-456def

# Export samplestore measurements as CSV
uv run ado show measurements samplestore store-abc123-456def \
                  -o csv --output-file store-abc123-456def-entities.csv
```

### Show Trace

Get the trace of measurement requests made during an operation:

```bash
uv run ado show trace operation [RESOURCE_ID] [--use-latest] \
                         [--unroll-entities] \
                         [--output | -o <csv | json | table>] \
                         [--output-file <path>] \
                         [--filter <expr>] \
                         [--hide <field>]
```

<!-- markdownlint-disable line-length -->

| Flag                | Description                                                                 |
| ------------------- | --------------------------------------------------------------------------- |
| `--use-latest`      | Use the most recently created operation in the current context              |
| `--unroll-entities` | Include per-entity result metadata (validity, invalidity reasons, etc.)     |
| `-o` / `--output`   | Output format: `csv`, `json`, or `table`                                    |
| `--output-file`     | Write output to a file instead of stdout                                    |
| `--filter`          | Filter rows by expression                                                   |
| `--hide`            | Hide a field from the output                                                |

<!-- markdownlint-enable line-length -->

**Example — request-level view:**

```bash
uv run ado show trace operation randomwalk-0.5.0-123abc \
  -o csv --output-file randomwalk-0.5.0-123abc-trace.csv
```

**Example — per-entity result metadata:**

```bash
uv run ado show trace operation randomwalk-0.5.0-123abc --unroll-entities \
  -o csv --output-file randomwalk-0.5.0-123abc-trace-entities.csv
```

## Getting Schemas

Get JSON schemas for resource types:

```bash
uv run ado template $RESOURCETYPE --include-schema
```

**Example:**

```bash
# Get space template with schema
uv run ado template space --include-schema

# Get operation template with schema for a specific operator
uv run ado template operation --operator-name OPERATOR_NAME --include-schema
```

## Common Patterns

### Find operations that finished successfully

<!-- markdownlint-disable line-length -->
```bash
uv run ado get operations --filter 'status=[{"event": "finished", "exit_state": "success"}]'
```
<!-- markdownlint-enable line-length -->

### Find spaces containing a specific model

```bash
uv run ado get spaces --filter 'config.entitySpace={"propertyDomain":{"values":["mistral-7b-v0.1"]}}'
```

### Export operation entities to CSV

```bash
uv run ado show measurements operation OPERATION_ID -o csv --output-file OPERATION_ID_entities.csv
```

### Get all resources related to a space

```bash
uv run ado show related space SPACE_ID
```

## Advanced Filtering

The metastore class can provide more powerful querying via scripts. Inspect
the available API with:

```python
uv run python -c "from ado.metastore.sqlstore import SQLResourceStore; help(SQLResourceStore)"
```

If the source repo is available, `ado/metastore/sqlstore.py` contains the full
implementation.

## References

When modifying or creating code while using this skill, follow:

- [AGENTS.md](../../../AGENTS.md)
- [ado-develop-plugin](../ado-develop-plugin/SKILL.md) (if working with
  plugins)
