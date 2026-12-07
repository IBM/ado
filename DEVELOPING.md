# Developing ado

## Project Setup

To start developing ado, you need to set up a Python environment. We use `uv`
for project and dependency management.

> [!NOTE]
>
> Developing in this repository is not currently supported on Windows. Windows
> users who want to develop `ado` should use
> [WSL](https://learn.microsoft.com/en-us/windows/wsl/install).

### Installing uv

To install `uv`, refer to the
[official installation documentation](https://docs.astral.sh/uv/getting-started/installation/#installing-uv)
and choose your preferred method.

### Creating a development virtual environment

Create a development virtual environment by executing the following commands in
the top-level of the `ado` repository:

> [!CAUTION]
>
> If you create a development in a different location you must direct `uv sync`
> explicitly to use it with `--active` If you do not, it will default to using
> `.venv` in the project top-level directory. See the
> [using a custom location for the venv](#using-a-custom-location-for-the-venv)
> section for instructions on how to do this.

```commandline
uv sync --group test --reinstall
source .venv/bin/activate
```

<!-- markdownlint-disable no-blanks-blockquote -->

> [!NOTE]
>
> This installs `ado` in editable mode.

> [!NOTE]
>
> In line with uv's defaults, the `uv sync` command creates a `.venv` in the
> top-level of the project's repository. Note that environments created by
> `uv sync` **are intended only to be used when developing a specific project
> and should not be shared across projects.**

> [!CAUTION]
>
> `uv sync` ensures a reproducible development environment is created by using a
> lock-file, `uv.lock`. Only packages in the lockfile are installed, and other
> packages found in the virtual environment **will be deleted**. See
> [Making changes to dependencies](#making-changes-to-dependencies) for how to
> add packages to the lockfile.

<!-- markdownlint-enable no-blanks-blockquote -->

#### Using a custom location for the venv

If you want to create your development virtual environment at an alternate
location, $LOCATION, then run:

```commandline
uv venv $LOCATION
source $LOCATION/bin/activate
uv sync --active --group test --reinstall
```

## Pre-commit hooks

All style, lint, security, and commit message checks run through
[pre-commit](https://pre-commit.com/). The hooks are defined in
`.pre-commit-config.yaml`, which is the source of truth for the checks the
project enforces. Pull requests are expected to pass all of them.

### Prerequisites

> [!IMPORTANT]
>
> - A developer virtual environment
>   [created with uv](#creating-a-development-virtual-environment)
> - [Docker](https://docs.docker.com/get-started/get-docker/) installed and
>   running: the markdown linter runs in a container

pre-commit installs the remaining tools (ruff, pydoclint, copywrite, yamlfmt,
etc.) in isolated environments on first use, so you do not need to install them
yourself.

### Installing the hooks

```commandline
uv run pre-commit install
```

This configures git to run the checks before each commit and to validate the
commit message, preventing the commit if problems are found.

### Running the checks manually

To run every check against the whole repository, run:

```commandline
uv run pre-commit run -a
```

To run a single hook, pass its id from `.pre-commit-config.yaml`, for example:

```commandline
uv run pre-commit run -a ruff-check
```

### What the hooks check

- **Python formatting and linting** (`ruff-format`, `ruff-check`): `ruff-format`
  rewrites files in place, so stage them and commit again. For `ruff-check`, fix
  the reported issues; add a `# noqa` annotation only for false positives.
- **Docstrings** (`pydoclint`): update the docstring so it matches the function
  or class. See
  [how to ignore violations](https://jsh9.github.io/pydoclint/how_to_ignore.html)
  for false positives.
- **Secrets** (`detect-secrets`): commit the updated `.secrets.baseline`. If a
  secret is detected, audit it as described in [Secret scanning](#secret-scanning).
- **Commit message** (`conventional-pre-commit`): change the message to match
  [Commit style](#commit-style).
- **Copyright and license headers** (`add-headers`): commit the files the hook
  updated.
- **Spelling** (`codespell`): fix the misspellings or
  [add an inline ignore comment](https://github.com/codespell-project/codespell?tab=readme-ov-file#inline-ignore).
- **Lockfile and `requirements.txt`** (`uv-lock`, `uv-export`): commit the
  updated `uv.lock` and `requirements.txt`. See
  [Verifying lockfile integrity](#verifying-lockfile-integrity).
- **Markdown** (`markdownlint-cli2-docker`): the hook fixes most issues
  automatically, so commit again. For lines that are too long see
  [Prettier for lines too long](#prettier-for-lines-too-long).
- **YAML and TOML formatting** (`yamlfmt`, `tombi-format`): commit the files the
  hook reformatted.
- **File hygiene** (`pre-commit-hooks`: YAML/JSON syntax, merge markers, large
  files, debug statements, trailing whitespace, end of file): fix the reported
  issues or commit the files the hook fixed.

### Secret scanning

The `detect-secrets` hook uses IBM's
[detect-secrets](https://github.com/ibm/detect-secrets), which is installed as
part of the [project setup](#project-setup).

To update the secrets database manually, run:

```commandline
uv run detect-secrets scan --update .secrets.baseline
```

To audit detected secrets, use:

```commandline
uv run detect-secrets audit .secrets.baseline
```

If the hook raises an error but the audit command succeeds with just
`Nothing to audit!` then run
`uv run detect-secrets scan --update .secrets.baseline` to perform a full scan
and then repeat the `audit` command.

### Commit style

Commit messages and pull request titles must follow the conventional commits
format, with a type and one of the allowed scopes. The `conventional-pre-commit`
hook validates commit messages, and its `--scopes` argument in
`.pre-commit-config.yaml` is the list of allowed scopes. The types, the scopes,
and what each covers are documented in the
[contributing guide](https://ibm.github.io/ado/latest/developer-guide/contributing/#commit-and-pr-title-guidelines).

### Prettier for lines too long

> [!CAUTION]
>
> **Using Prettier with MkDocs / MkDocs‑Material**
>
> Some MkDocs and MkDocs‑Material features rely on Markdown behavior that isn't
> part of the standard spec. Since Prettier reformats Markdown strictly
> according to the spec, it can rewrite certain patterns in ways that break
> rendering.
>
> Common issues include:
>
> - **Nested lists** that must stay indented with 4 spaces (Prettier collapses
>   to 2).
> - **Preprocessor tags** like `{%` that must not change.
> - **Components using `---` fences** (cards, metadata blocks) that get
>   converted to `***`.
> - **Admonitions** (`!!! info`, `> [!CAUTION]`): if there's no blank line after
>   the admonition header, Prettier may reflow the first content line into the
>   header, causing it to be rendered as the title.
> - **markdownlint-cli2**: `markdownlint-disable-next-line` may break if
>   Prettier inserts a blank line below it; use `markdownlint-disable` and
>   `markdownlint-enable` instead
>
> If a page uses these patterns, consider disabling Prettier for that section.
> **NOTE**: a blank line is required before the annotations for them to be
> picked up by Prettier:
>
> ```markdown
> <!-- prettier-ignore-start -->
>
> ...content...
>
> <!-- prettier-ignore-end -->
> ```

Line-too-long errors do not get automatically fixed by `markdownlint-cli2`. We
recommend using `prettier` to autoformat markdown in that case. The official
website provides instructions to:

- [Install prettier on your machine](https://prettier.io/docs/install).
- [Integrate prettier on your editor of choice](https://prettier.io/docs/editors).

Prettier can be run as a CLI tool with:

```commandline
npx prettier -w "**/*.md"
```

## Website link checking

To make it less likely for us to push commits with broken links, we use
[linkcheck](https://github.com/filiph/linkcheck) to check if our website
contains broken links. You can install it with your preferred method from the
ones provided
[in the official documentation](https://github.com/filiph/linkcheck?tab=readme-ov-file#installation).

On one terminal, start serving the website using mkdocs (from the repo root):

```commandline
mkdocs serve --clean
```

On a different terminal, run the linkchecker:

```commandline
linkcheck http://127.0.0.1:8000/ado/ \
                --skip-file=.linkchecker_skip
```

## Making changes to dependencies

As mentioned in [Project Setup](#project-setup), we use `uv` to manage
dependencies. This means that all changes to dependencies **must** be done via
`uv`, and not by manually editing `pyproject.toml`.

<!-- markdownlint-disable descriptive-link-text -->

The relevant documentation on `uv`'s website is available
[here](https://docs.astral.sh/uv/concepts/projects/dependencies/#managing-dependencies)
, but at a glance:

<!-- markdownlint-enable descriptive-link-text -->

### Adding base dependencies

If you are adding (or updating) base dependencies for `ado`, you should use the
[`uv add` command](https://docs.astral.sh/uv/concepts/projects/dependencies/#adding-dependencies):

> [!NOTE]
>
> You can optionally add specific version selectors. By default, `uv` will add
> `>=CURRENT_VERSION`.

```commandline
uv add pydantic
```

### Adding optional dependencies

Dependencies may be optional, making them available only when using extras, such
as `ado-core[my-extra]`. To add these kind of dependencies, use the
[`uv add --optional` command](https://docs.astral.sh/uv/concepts/projects/dependencies/#optional-dependencies):

```commandline
uv add --optional validation pydantic
```

### Adding dependency groups

Sometimes we might want to include dependencies that have a specific purpose,
like testing the code, linting it, or building the documentation. This is a
perfect use case for dependency groups, sets of dependencies that do not get
published to indices like PyPI and are not installed with ado. A noteworthy
dependency group is the `dev` group, which `uv` installs by default when syncing
dependencies.

Users are highly encouraged to read the documentation available both on uv's and
Python's website:

- <https://docs.astral.sh/uv/concepts/projects/dependencies/#development-dependencies>
- <https://docs.astral.sh/uv/concepts/projects/dependencies/#dependency-groups>
- <https://packaging.python.org/en/latest/specifications/dependency-groups>

With `uv` you can add dependencies to groups using `uv add --group NAME`:

> [!NOTE]
>
> For the `dev` group there is the shorthand `--dev` that replaces
> `--group dev`.

```commandline
uv add --group dev pytest
```

## Verifying lockfile integrity

After making changes to dependencies or before committing changes, you should
verify that the `uv.lock` lockfile is synchronized with `pyproject.toml`. This
ensures that the lockfile accurately reflects the current project dependencies.

You can do this with:

```commandline
uv lock --check
```

If the check passes, no output is produced and the command exits with status
code 0.

### Fixing lockfile issues

If `uv lock --check` fails, it means the lockfile is out of sync with
`pyproject.toml`. To fix this, regenerate the lockfile by running:

```commandline
uv lock
```

After running this command, commit the updated `uv.lock` file along with your
other changes.
