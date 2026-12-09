<!-- markdownlint-disable code-block-style -->
<!-- markdownlint-disable-next-line first-line-h1 -->
`ado` uses a SQL database to store
[resource definitions](working-with-resources.md#common-features-of-resources)
and [SQLSampleStores](sample-stores.md#sqlsamplestore). When you execute `ado`
commands like `get` or `describe` they are interacting with this metastore.

By hosting a metastore on a dedicated server, `ado` can be used by multiple
distributed users.

!!! info end

    The `ado` CLI can create local metastore instances. Shared metastores require
    [separately provisioning the database server](../user-guide/advanced/backend-services.md#using-the-distributed-mysql-backend-for-ado).

## Projects

An instance of the metastore can host one or more projects. Local metastores
use SQLite and hold a single project. Remote metastores use MySQL and can
host multiple projects. You access a project through a context. See
[Contexts and projects](../user-guide/ado-cli.md#contexts-and-projects) for
how to create, activate, and delete contexts.

## Searching the Metastore

The [`ado get`](../cli-reference/index.md#ado-get) CLI command lets you easily
retrieve and search
[resource definitions](working-with-resources.md#common-features-of-resources)
in the metastore in a variety of ways.

### Searching for similar spaces

A common use case is searching for spaces that are "similar" to a reference
space. A candidate space is returned if **both** of the following hold:

- It shares **at least one experiment** with the reference space (paired by
  actuator, base experiment identifier, and major version)
- Its **entity space** overlaps with or is hierarchically related to the
  reference space (not disjoint or undefined)

This search can be performed in two ways, both using the flag
`--matching-space`:

- Using as reference an existing discovery space identifier
- Providing a
  [DiscoverySpace configuration YAML](discovery-spaces.md#structure-of-the-discoveryspace-yaml-configuration).
  This is useful to find similar spaces without actually creating one first.

A value containing a `.` or a path separator is treated as a file path; any
other value is treated as a space identifier. The flag `--matching-space-id` is
a deprecated alias of `--matching-space`.

The output includes four match columns:

| Column | Description | Possible Values |
| --- | --- | --- |
| `ENTITY_SPACE_MATCH` | Relationship between the candidate's and reference's entity spaces | `= IDENTICAL`, `⊃ SUPERSPACE`, `⊂ SUBSPACE`, `∩ OVERLAPPING` |
| `BASE_EXPERIMENT_MATCH` | Relationship between the candidate's and reference's sets of base experiment identifiers | `= IDENTICAL`, `⊃ SUPERSPACE`, `⊂ SUBSPACE`, `∩ OVERLAPPING` |
| `VERSION_MATCH` | Version matching across paired experiments | `= IDENTICAL`, `≈ MAJOR_ONLY` |
| `PARAMETERIZATION_MATCH` | Parameterization matching across paired experiments | `= IDENTICAL`, `≠ DIFFERENT`, `N/A` |

#### How experiments are paired and evaluated

- **Pairing key:** Two experiments are paired if they share the same actuator,
  base identifier, and major version (e.g. `solve_mip@v1`). Experiments with
  different major versions or different actuators are not paired.
- **Aggregation:** For `VERSION_MATCH` and `PARAMETERIZATION_MATCH`, the
  outcome is aggregated across all paired experiments by reporting the least
  powerful result:
  - If any paired experiment has different minor/patch versions, `VERSION_MATCH`
    is `≈ MAJOR_ONLY` (otherwise `= IDENTICAL`).
  - If any paired experiment has different parameter values,
    `PARAMETERIZATION_MATCH` is `≠ DIFFERENT`. If all paired experiments lack
    parameterization on both sides, it reports `N/A`. Otherwise it reports
    `= IDENTICAL`.
- **Memoization reading:** Reusing or memoizing existing measurements from a
  candidate space is possible when `PARAMETERIZATION_MATCH` is `= IDENTICAL` or
  `N/A`, `VERSION_MATCH` is `= IDENTICAL` or `≈ MAJOR_ONLY`, and the entity
  spaces overlap.
- **Note on placement:** If one space sets an optional experiment parameter via
  `parameterization` in the experiment space while another space sets the same
  parameter as a dimension in the entity space, `PARAMETERIZATION_MATCH` reports
  `≠ DIFFERENT` even when the values are identical, because the parameter appears
  in the experiment reference of one space and not the other.

### Searching for spaces containing a point

If you're looking for discovery spaces that **contain** a specific
[entity](../concepts/entity-spaces.md#entities) and (optionally) a list of
experiments, you can use the `--matching-point` option.

This option accepts a YAML file with the following structure:

> [!IMPORTANT]
>
> The match condition is not **equals** but **contains**. That is, any entity
> that **at least** has the provided properties will match.

```yaml
entity: # A key-value dictionary of constitutive property identifiers and values
  batch_size: 8
  number_gpus: 4
experiments: # (OPTIONAL) A list of experiments
  - finetune-lora-fsdp-r-4-a-16-tm-default-v2.0.0
```

### Searching for resources with a given label

If you're using **labels** to tag your resources, you can quickly retrieve
matching resources using the `--label` option (or its shorthand `-l`), providing
each label in the format: `key=value`.

You can specify this option **multiple times** to filter resources that match
**all** the given labels. For example:

```commandline
ado get operations -l labelone=valueone -l label_two=value_two
```

will retrieve all operations that have the label `labelone` with the value
`valueone` and `label_two` with the value `value_two`.

### Searching inside resource representations

For more advanced searches, `ado` provides the `--filter` option to find
resources based on the contents of their
[stored representation](working-with-resources.md#common-features-of-resources).
This option
can be specified multiple times and in conjunction with the `-l` option to find
resources that match all the specified filters.

The syntax is:

```commandline
--filter 'path=candidate'
```

!!! warning inline end

    We suggest using single quotation marks around the candidate passed to the
    --filter option. **This is required when dealing with strings, dictionaries,
    and arrays**.

Where:

- **Path** is a dot-separated string that defines how to locate a specific field
  within a resource (represented by a dictionary or a JSON object). Each segment
  in the path represents a key at a particular level of the structure. By
  following the path from left to right, you traverse through the nested fields
  until you reach the target field. An example is `config.metadata.labels`.
- **Candidate** is a valid JSON value (dictionary, array, string, number,
  boolean).

#### Matching rules

??? tip end "The examples below will reference this example YAML"

    ```yaml
    config:
      metadata:
        description: Perform a random walk on all points in a space
        name: randomwalk-all
      operation:
        parameters:
          batchSize: 1
          numberEntities: 48
          samplerConfig:
            mode: random
            samplerType: generator
          singleMeasurement: true
      spaces:
      - space-3904a4-96dd91
    created: '2025-09-24T15:11:36.334913Z'
    identifier: randomwalk-1.0.2.dev30+a96d4d1.dirty-b54866
    metadata:
      entities_submitted: 48
      experiments_requested: 74
    operationType: explore
    operatorIdentifier: randomwalk-1.0.2.dev30+a96d4d1.dirty
    status:
    - event: created
      recorded_at: '2025-09-24T15:10:48.301104Z'
    - event: added
      recorded_at: '2025-09-24T15:11:39.692664Z'
    - event: started
      recorded_at: '2025-09-24T15:11:43.266627Z'
    - event: updated
      recorded_at: '2025-09-24T15:11:43.266640Z'
    - event: finished
      exit_state: success
      recorded_at: '2025-09-24T15:16:54.422497Z'
    - event: updated
      recorded_at: '2025-09-24T15:16:54.429667Z'
    ```

Resources are returned if they **_contain_ the candidate value at the specified
path**. The matching behavior depends on the type of the candidate value.
Examples for different value types are shown below.

##### The path points to a scalar

!!! warning inline end

    `ado` converts boolean
    [property values](discovery-spaces.md#defining-property-domains)
    to integers. For more details on how this works in practice, refer to the
    [additional examples](#additional-examples).

If the candidate is a scalar (a string in double quotes, a number, `true`,
`false`, `null`), the value at the specified path will match if it is of the
**same type** (treating integers and floats as equivalent) and has the **same
value**.

<!-- markdownlint-disable line-length -->
- ✅ `ado get operations --filter 'config.operation.parameters.batchSize=1'` (1 == 1)
- ✅ `ado get operations --filter 'config.operation.parameters.batchSize=1.0'`
  (1.0 == 1, floats and ints count as same type)
- ❌ `ado get operations --filter 'config.operation.parameters.batchSize="1"'`
  ("1" != 1, type mismatch)
- ✅ `ado get operation --filter 'config.operation.parameters.singleMeasurement=true'`
- ❌ `ado get operation --filter 'config.operation.parameters.singleMeasurement=True'`
  (`true` and `false` are the only boolean values in JSON)
<!-- markdownlint-enable line-length -->

##### The path points to an array

**If the candidate is an array**, the array at the specified path will match if
it **contains all elements of the candidate**.

- ✅
  `ado get operation --filter 'status=[{"event": "finished", "exit_state": "success"}]'`
  (all keys are contained)
- ❌
  <!-- markdownlint-disable-next-line line-length -->
  `ado get operation --filter 'status=[{"exit_state": "success"}, {"exit_state": "failure"}]'`
  (no operation can have both a `success` and a `failure` exit state)

**If the candidate is not an array**, the array at the specified path will match
if it **contains the candidate**.

- ✅ `ado get operation --filter 'status={"exit_state": "success"}'`
  (status has an element that contains the key `exit_state` and value `success`)
- ✅ `ado get operation --filter 'config.spaces=space-3904a4-96dd91'`
  (the string is part of the array)
- ❌ `ado get operation --filter 'status={"event": "fake"}'` (no element of the
  `status` array has the value `fake` for the `event` key)

##### The path points to a dictionary (JSON object)

**If the candidate is a dictionary**, the dictionary at the specified path will
match if it contains all keys and corresponding values from the candidate.

<!-- markdownlint-disable line-length -->
- ✅
  `ado get operation --filter 'config.operation.parameters={"batchSize": 1, "samplerConfig": {"mode": "random"}}'`
- ❌
  `ado get operation --filter 'config.operation.parameters={"batchSize": 1, "samplerConfig": {"mode": "smart"}}'`
  (the operation's `samplerConfig.mode` is `random`)
<!-- markdownlint-enable line-length -->

!!! tip

    The field-searching behavior described above is powered by MySQL's
    `JSON_CONTAINS` function. For a more formal and complete definition of
    containment logic, read
    [the official MySQL documentation](https://dev.mysql.com/doc/refman/8.4/en/json-search-functions.html#function_json-contains).

#### Additional examples

##### Finding operations using a certain operator

If you want to filter operations that use the RayTune operator you can do it
with:

```commandline
ado get operations --filter config.operation.module.operatorName=ray_tune
```

##### Finding spaces with a boolean parameterization

To filter all spaces parameterized with the `bf16` property with the boolean
value `true`, you will have to filter using the value `1` instead. This is
because `ado` applies a type conversion to boolean values in
[properties](discovery-spaces.md#defining-property-domains):

<!-- markdownlint-disable line-length -->
```commandline
ado get spaces --filter 'config.experiments={"experiments":{"parameterization":[{"property":{"identifier":"bf16"},"value":1}]}}
```
<!-- markdownlint-enable line-length -->

##### Finding spaces with a specific experiment

To filter all spaces that contain the
`finetune-lora-fsdp-r-4-a-16-tm-default-v2.0.0` experiment:

<!-- markdownlint-disable line-length -->
```commandline
ado get spaces --filter 'config.experiments={"experiments":{"identifier":"finetune-lora-fsdp-r-4-a-16-tm-default-v2.0.0"}}'
```
<!-- markdownlint-enable line-length -->

To also include those using `NVIDIA-A100-SXM4-80GB` for `gpu_model` and
`mistral-7b-v0.1` for `model_name`:

<!-- markdownlint-disable line-length -->
```commandline
ado get spaces --filter 'config.entitySpace={"identifier": "model_name", "propertyDomain":{"values":["mistral-7b-v0.1"]}}' \
               --filter 'config.entitySpace={"identifier": "gpu_model", "propertyDomain":{"values":["NVIDIA-A100-SXM4-80GB"]}}' \
               --filter 'config.experiments={"experiments":{"identifier":"finetune-lora-fsdp-r-4-a-16-tm-default-v2.0.0"}}'
```
<!-- markdownlint-enable line-length -->

Note, if you know a value is only used in a particular domain you can leave out
`identifier` above.

<!-- markdownlint-disable line-length -->
```commandline
ado get spaces -q 'config.entitySpace={"propertyDomain":{"values":["mistral-7b-v0.1"]}}' \
               -q 'config.entitySpace={"propertyDomain":{"values":["NVIDIA-A100-SXM4-80GB"]}}' \
               -q 'config.experiments={"experiments":{"identifier":"finetune-lora-fsdp-r-4-a-16-tm-default-v2.0.0"}}'
```
<!-- markdownlint-enable line-length -->
