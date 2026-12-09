# The ado CLI

<!-- markdownlint-disable code-block-style -->

The `ado` command-line interface (CLI) is the main way to work with `ado`.
With it, you define the spaces you want to explore, run operations on them,
and inspect the resulting data.

This page introduces what the CLI works with and how those things relate. The
[CLI reference](../cli-reference/index.md) documents every command, option,
and output format in detail.

## Command structure

Most `ado` commands follow the same pattern:

```commandline
ado VERB TYPE [IDENTIFIER] [OPTIONS]
```

The common verbs are:

<!-- markdownlint-disable line-length -->
| Verb                                                 | Purpose                                                               |
| ---------------------------------------------------- | --------------------------------------------------------------------- |
| [`get`](../cli-reference/index.md#ado-get)           | List, search, or output the representation of items of a type         |
| [`describe`](../cli-reference/index.md#ado-describe) | Print a human-readable description of an item                         |
| [`template`](../cli-reference/index.md#ado-template) | Output a starting YAML definition for an item                         |
| [`create`](../cli-reference/index.md#ado-create)     | Create an item from a YAML definition                                 |
| [`edit`](../cli-reference/index.md#ado-edit)         | Edit the metadata of a resource                                       |
| [`delete`](../cli-reference/index.md#ado-delete)     | Delete an item                                                        |
| [`show`](../cli-reference/index.md#ado-show)         | Display data related to resources, such as measurements or statistics |
<!-- markdownlint-enable line-length -->

`TYPE` names what the command acts on, for example `discoveryspace`,
`operator`, or `context`. Many types have a
[shorthand](../cli-reference/index.md#resource-type-shorthands), so
`ado get space` is equivalent to `ado get discoveryspace`.

## What the CLI works with

The CLI works with three kinds of things: **resources**, the **catalog** of
actuators and operators, and **contexts**.

### Resources

Resources are the items `ado` stores in the metastore of the active project.
You create most of them by writing a resource definition in YAML and passing
it to `ado create`. Others are produced by `ado` itself, for example an
`operation` can output `datacontainer` or `discoveryspace` resources.

The resource types are:

- `samplestore`: a database for storing entities and measurement results
- `discoveryspace`: a set of entities and the experiments to apply to them
- `operation`: an instance of applying an operator to a `discoveryspace`
- `actuatorconfiguration`: a configuration for an actuator
- `datacontainer`: a collection of data, used to store arbitrary output from
  `operation`s
- `document`: a markdown or HTML report or note, optionally linked to related
  resources

See [Working with resources](../resources/working-with-resources.md) for
details on each type.

### The catalog: actuators, experiments, and operators

The catalog contains the capabilities available to `ado`:

- **Actuators** provide **experiments** that measure properties of entities.
  You reference experiments when you define a `discoveryspace`.
- **Operators** perform operations on `discoveryspaces`, for example sampling
  and measuring entities, or analysing measurement results. You reference an
  operator when you define an `operation`.

Actuators and operators are Python plugins. You add them to the catalog by
installing their package into the Python environment where you run `ado`,
and `ado` discovers them automatically. You list and inspect them with the
CLI:

```commandline
ado get actuators --details
ado get experiments --details
ado describe experiment $EXPERIMENT_ID
ado get operators
```

The CLI also uses the catalog to help you write resources. For example,
`ado template operation --operator-name random_walk` outputs an `operation`
definition containing the parameters of the `random_walk` operator.

See [Working with actuators](actuators/working-with-actuators.md) and
[Working with operators](operators/working-with-operators.md) for details.

### Contexts

A context tells the CLI which project to work with. See
[Contexts and projects](#contexts-and-projects) below.

### Comparing resources, the catalog, and contexts

<!-- markdownlint-disable line-length -->
|                        | Resources                                                | Catalog                                         | Contexts                                     |
| ---------------------- | -------------------------------------------------------- | ----------------------------------------------- | -------------------------------------------- |
| **What it is**         | Your spaces, operations, sample stores, and related data | Actuators, experiments, and operators           | The location and credentials of a project    |
| **Where it is stored** | The metastore of the active project                      | The Python environment where `ado` is installed | `ado`'s local configuration directory        |
| **How you add to it**  | `ado create TYPE -f FILE`                                | Install the plugin package, e.g. `pip install`  | `ado create context -f FILE`                 |
| **Who can use it**     | Everyone with access to the project                      | Everyone using that Python environment          | Only you, on the machine where it is created |
<!-- markdownlint-enable line-length -->

## Contexts and projects

`ado` stores resources and measurement data in a
[metastore](../resources/metastore.md). An instance of the metastore can host
one or more **projects**. A project is a collection of resources and their
measurement data.

To access a project you create a **context**, which contains the location of
the project and, optionally, its access credentials. The name of a context is
the name of its project.

If you have no contexts when you run `ado`, it creates and activates a context
called `local` for a new local project, so you can start without any setup.

### Contexts for local projects

Local projects are stored in SQLite databases on your machine, one database
per project.

A context for a local project on macOS looks like:

```yaml
project: local-test
metadataStore:
  path: $HOME/Library/Application Support/ado/databases/local-test.db
  scheme: sqlite
  sslVerify: false
```

### Contexts for remote projects

Remote projects are stored on a MySQL server, which can host multiple
projects. Each project has its own access-controlled database, and everyone
with access to it can see and work with all its resources.

A context for a remote project looks like:

```yaml
project: ft-prod
metadataStore:
  database: ft-prod
  host: 192.168.0.1
  password: XXXXXXXXXXX
  port: 32001
  sslVerify: false
  user: ft-user
```

Remote metastores require
[separately provisioning the database server](advanced/backend-services.md#using-the-distributed-mysql-backend-for-ado).

## Working with contexts

### Creating a context

To create a context, write its YAML definition to a file and run:

```commandline
ado create context -f $YAML_FILE
```

`ado template context` outputs a starting definition for a remote project.
Add `--local-context` for a local project.

For a local project, `ado` creates the SQLite database the first time you use
the context.
For a remote project, the MySQL database must already exist.

### Listing available contexts

To see a list of contexts run:

```commandline
ado get contexts
```

This outputs something like:

```terminaloutput
┌───────┬─────────────────────────┬────────┐
│ INDEX │ CONTEXT                 │ ACTIVE │
├───────┼─────────────────────────┼────────┤
│ 0     │ algorithm-nexus         │        │
│ 1     │ cplex_mip               │        │
│ 2     │ geospatial-benchmarking │        │
│ 3     │ llm-d                   │        │
│ 4     │ local                   │ ✅     │
│ 5     │ playground              │        │
└───────┴─────────────────────────┴────────┘
```

### The active context

To use a context, activate it by passing its name to `ado context`:

```commandline
$ ado context materials-evaluation
Success! Now using context materials-evaluation
```

All `ado` commands that interact with the metastore, like `get` and `show`,
then work with the project of the active context.

To see the active context, run `ado context` with no arguments. The active
context is also marked with "✅" in the output of `ado get contexts`.

You can also override the active context for a single invocation using
`--context` or `-c`, passing either a registered context name or the path to a
`ProjectContext` file:

```commandline
ado -c materials-evaluation get spaces
```

This does not change the default context stored in the configuration, making it
safe to use in concurrent scripts or parallel terminal sessions.

!!! warning "Breaking change in ado 2.5.0"

    Starting from `ado` 2.5.0, the configuration `ado` stores on your machine
    has changed. Your existing configuration is migrated automatically the first
    time you run a command with the new version, but the migrated configuration
    cannot be read by earlier versions of `ado`. If you use an earlier version
    after upgrading, for example in a shared environment or after a downgrade,
    it will report that no context is set. Run `ado context $CONTEXT_NAME` with
    that version to set it again.

### Deleting contexts

You can delete a context using:

```commandline
ado delete context $CONTEXT_NAME
```

For a remote context, this deletes only the context definition. The MySQL
database remains and must be deleted separately.

For a local context, `ado` asks whether to also delete the SQLite database,
and with it the project's data:

- If you delete the database, the data cannot be recovered. Recreating the
  context creates a new, empty database.
- If you keep the database, recreating the context reuses it and its data.

## What's next

<!-- markdownlint-disable line-length -->
<!-- markdownlint-disable-next-line no-inline-html -->
<div class="grid cards" markdown>

- :octicons-database-24:{ .lg .middle } **Work with resources**

    ---

    Learn how to define, create, and manage `ado` resources.

    [Working with resources :octicons-arrow-right-24:](../resources/working-with-resources.md)

- :octicons-beaker-24:{ .lg .middle } **Work with actuators**

    ---

    Find the experiments available to measure your entities.

    [Working with actuators :octicons-arrow-right-24:](actuators/working-with-actuators.md)

- :octicons-workflow-24:{ .lg .middle } **Work with operators**

    ---

    Explore and analyse your spaces with operators.

    [Working with operators :octicons-arrow-right-24:](operators/working-with-operators.md)

- :octicons-terminal-24:{ .lg .middle } **CLI reference**

    ---

    See the full syntax and options of every `ado` command.

    [CLI reference :octicons-arrow-right-24:](../cli-reference/index.md)

</div>
<!-- markdownlint-enable line-length -->
