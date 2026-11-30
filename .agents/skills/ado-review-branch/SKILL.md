---
name: ado-review-branch
description: >-
  Review committed changes in the current branch. Use when the user asks to
  review, audit, or critique a branch — covers code quality, test quality,
  skill quality, bugs, linting issues, and adherence to project guidelines.
  Produces a structured review report written to a markdown file.
metadata:
  user-invocable: "true"
  disable-model-invocation: "true"
---

# Review a branch

## General Rules

- Review the committed changes in the current branch
- Run mutation checks, linting, and tests in a detached worktree of `HEAD`, so
  uncommitted work is neither touched nor linted
  - create it with `git worktree add --detach "$REVIEW_DIR" HEAD`, where
    `REVIEW_DIR` is a fresh directory from `mktemp -d`
  - run `uv` commands from inside it
  - remove it with `git worktree remove --force "$REVIEW_DIR"` when finished
- Remove only the worktrees this review created, by the exact paths recorded
  when they were created. Never select worktrees to remove by listing
  `git worktree list` or by matching a pattern: every worktree of the
  repository is listed, including those of other checkouts and other reviews
  that run at the same time.
- Run shell snippets that set variables or use `$(...)`, loops, or `$?` as
  `bash -c '...'`: the agent's shell may be fish, which rejects
  `REVIEW_DIR=$(mktemp -d)`.
- Each tool call starts a fresh shell, so a variable such as `$REVIEW_DIR` does
  not persist. Write the worktree's absolute path literally into every command
  and file-tool call, which require absolute paths.
- A worktree from `mktemp -d` is outside the workspace, so a tool call with
  `cwd` set to it or a file tool pointed at it can be refused. Run
  `bash -c 'cd <worktree> && ...'` instead, and read its files with `cat` or
  `git -C <worktree> show HEAD:<path>`.
- A new worktree has no virtual environment. Run
  `uv sync --group test --group dev` from inside it, with `timeout_seconds` set
  to 270, before the first `uv run`; without it, test collection fails with
  `ModuleNotFoundError`.
- Run pytest as in [AGENTS.md](../../../AGENTS.md#running-tests): do not pipe
  its output through `tail`, `head`, or `grep`.
- Verify every claim by running it — a short script, a test, or a command that
  reproduces the behaviour — before reporting it. Reading the code is not
  verification; use it only when the claim cannot be executed.
- Validate claims against the target branch — the target is `main` unless the
  user names another. Use `git diff <target>...HEAD` for the scope,
  `git show <target>:<path>` to read the old code, and a second detached
  worktree of `<target>` (created and removed like the review worktree) to run
  the old behaviour. Use this to verify whether a behaviour or bug is new or
  pre-existing; report pre-existing ones as Observations.
- Report every deviation from the guidelines, including Minor ones
- Write the review to `branch_review_<branch_name>.md` at the root of the main
  checkout (not a review worktree, which is removed) when finished, where
  `<branch_name>` is the current branch name with `/` replaced by `-`, unless
  the user names another path

### Rules for findings

- One problem per finding — keep each finding strictly focused on a single
  distinct issue. Do not combine behavioural bugs with doc omissions or commit
  message critiques.
- For `bug` findings, focus on the problem — describe the functional and
  behavioural defect from the perspective of callers, users, or system
  contracts; do not narrate internal code mechanics or execution flow.
- For `bug` findings that are regressions, contrast behaviour — state it before
  and after: "Before this PR, [behaviour on target branch]. This PR changes it
  so that [new behaviour], which [why it is a problem]."
- Attribute mutations — when a mutation made during verification introduced a
  change or failure, state it explicitly so it is not confused with PR code.
- Provide a clear fix — propose a concrete, actionable fix for every finding.
  Issues without one are Observations.
- Limit length and formatting:
  - report only problems; do not praise or describe correct code
  - report each issue once, under one heading
  - limit each finding to three sentences: the problem, why it matters if not
    obvious, and the proposed fix
  - anchor location once per finding as a single markdown link
    (`[file:line](path:line)`); refer to additional locations as plain
    `path:line` text (for `docs/`, link the page)
  - use code formatting only for paths, commands, and ambiguous identifiers
  - do not link or code-format the same name more than once per finding
  - avoid fenced code blocks unless a short snippet is the clearest fix

## Workflow

Track the review in a progress file so no step or finding is lost between
steps. Write it to `review_progress_<branch_name>.md` at the root of the main
checkout (gitignored via `/review_progress_*.md`), where `<branch_name>` is the
branch name from `git branch --show-current` with `/` replaced by `-`. When
`ado-review-pr` calls this skill, use the PR's head branch name, prefixed with
`<number>_`. The file holds the checklist first, then the entries under a
`## Findings` heading. Do not report from memory; report from this file.

1. **Set up** — create the worktrees as described in
   [General Rules](#general-rules), unless the caller supplies the review
   worktree.
2. **Plan** — create the progress file, replacing any file left by an earlier
   run, by running [scripts/review_progress.py](scripts/review_progress.py) from
   inside the review worktree, where `<target>` is the review target:

   ```sh
   uv run python .agents/skills/ado-review-branch/scripts/review_progress.py \
     init <target> > <progress-file>
   ```

   The script lists every step, every rule group that applies, every changed
   file, and every rule that applies to it, with a `?` where a result is
   missing. Do not add, remove, merge, or reword items, and do not abbreviate
   verdicts: replace each `?` with its result, tick the item, and write notes
   only after the verdict. Record the scope (commits and size of the diff) on
   the Set up item.
3. **Rule review** — [Rule Review](#rule-review), one subagent per rule group.
4. **Plugin versioning** — [Plugin versioning](#plugin-versioning).
5. **Linting** — [Linting](#linting).
6. **Skill review** — [Skill Review](#skill-review).
7. **Collate** — see below.

The progress file numbers its items separately: it has no Plan item, and it
omits Plugin versioning and Skill review when the branch changes no plugin or
skill files. Tick the item that has the step's name, whatever its number.

After each step, and before ticking it off:

- append every finding to the progress file as one entry with a tag, severity,
  location, the problem, the proposed fix, and the command or test that
  verified it. Number entries `F1`, `F2`, and so on; issues without a fix are
  observations (`O1`, `O2`). The report renumbers them. Skill-review entries
  (`S1`, `S2`) follow the format in
  [references/skill-review.md](references/skill-review.md) instead. Each
  checklist item stays on one line, however long. For example:

  <!-- markdownlint-disable line-length -->

  ```markdown
  - [x] 2. Rule review
    - [x] Guideline script — F1; false positive: short-names ado/example/create.py:30
    - [x] rules-helpers-structure
      - subagent: spawned
      - [x] ado/example/create.py — private-helpers: F1; helpers: F1; guard-clauses: ok; structure: ok
    - [x] rules-test-value
      - subagent: spawned
      - [x] tests/example/test_create.py — test-assertions: ok; test-redundancy: ok; test-strength: ok; test-lifecycle: ok; test-scope: ok
      - [x] test-missing: ok

  ## Findings

  ### F1 design (Minor) ado/example/create.py:120

  `_format_error` wraps one call. Inline it. Verified: `grep -n _format_error`
  shows one caller.
  ```

  <!-- markdownlint-enable line-length -->

- write `no findings` for a step that produced none, and write any check that
  could not run together with the reason
- tick the step, group, or file item only after its findings are recorded and
  every rule on it has a verdict
- run the progress check from inside the review worktree and fix every problem
  it prints before starting the next step:

  ```sh
  uv run python .agents/skills/ado-review-branch/scripts/review_progress.py \
    check <progress-file> <target>
  ```

  It compares the file with the list that `init` prints, so a deleted item, an
  abbreviated verdict, a ticked item with a `?`, a group without a
  `subagent:` record, and a verdict naming a finding without an entry are all
  reported.

Collate before writing the report:

1. Re-read the whole progress file, not the conversation.
2. Run the progress check with `--final`, which also reports every unticked
   item and every `?`; finish what it reports. Do not repeat verification that
   an entry already records; run a command again only when its recorded result
   contradicts another entry.
3. Merge duplicates so each issue appears once (see
   [Rules for findings](#rules-for-findings)), marking each merged entry with a
   line `Status: merged into <id>`. Different rule groups can report the same
   issue. When an `F` entry repeats an `S` entry, merge the `F` entry into the
   `S` entry. Entries with the same root cause are one issue, even when they
   surface at several locations or in several groups. Keep one entry, anchored at
   the location where the fix is made, list the other locations in it, and merge
   the rest into it. A `test-missing` entry whose only fix is a test for
   another entry's defect is merged into that entry, whose fix names the test.
4. Mark every `F` and `O` entry that is neither reported nor merged with a line
   `Status: dropped: <reason>` (for example, not reproducible). Copy each
   skill's subsection, including its `S` entries, from the progress file into
   Skill Reviews; `S` entries are not part of the count.
5. Write the report in the [Report Format](#report-format), then run the
   progress check with `--final --report <report>`. It fails when the `F` and
   `O` entries without a `Status:` line differ in number from the numbered
   findings and observations in the report; fix the report or the entries.
6. Delete the progress file, and remove the worktrees this review created, as
   described in [General Rules](#general-rules).

## Rule Review

Evaluate changes against the guidelines in [AGENTS.md](../../../AGENTS.md) and
[ado-develop-plugin](../ado-develop-plugin/SKILL.md). The rules are split into
groups, listed in [references/rules-index.md](references/rules-index.md), which
also gives the format of a rule and of a verdict. Each group is reviewed by its
own subagent, so that no rule competes with the others for attention:

- [rules-naming-types.md](references/rules-naming-types.md)
- [rules-pydantic.md](references/rules-pydantic.md)
- [rules-helpers-structure.md](references/rules-helpers-structure.md)
- [rules-imports-yaml.md](references/rules-imports-yaml.md)
- [rules-docs-comments.md](references/rules-docs-comments.md)
- [rules-test-fixtures-mocks.md](references/rules-test-fixtures-mocks.md)
- [rules-test-value.md](references/rules-test-value.md)
- [rules-behaviour.md](references/rules-behaviour.md)

1. **Run the guideline script** once, from inside the review worktree, where
   `<target>` is the review target:

   ```sh
   uv run python \
     .agents/skills/ado-review-branch/scripts/check_guidelines.py <target>
   ```

   [scripts/check_guidelines.py](scripts/check_guidelines.py) prints one
   candidate deviation per line, as `<rule> <path>:<line> <message>`, for the
   lines that `HEAD` adds or changes relative to the merge base with
   `<target>`, and ends with the number of Python files scanned. The rule IDs
   are those of the `script` rules in the group files.
2. **Create the worktrees.** For each group that applies, create one detached
   worktree of the review worktree's `HEAD` for its subagent. For
   `rules-behaviour` and `rules-test-value`, which compare with the old
   behaviour, also create one detached worktree of `<target>`. Create them as
   described in [General Rules](#general-rules), from inside the review
   worktree, so that they also work when the caller supplies it. No two
   subagents share a worktree.
3. **Spawn one `general` subagent per group**, all in one batch so that they run
   in parallel. Spawning is required: do not review a group yourself instead.
   Do not read the diff or the changed files before spawning; the file list from
   `git diff --name-only <target>...HEAD` is enough. Do not use `explore`
   subagents: they cannot run commands. Each prompt gives the subagent:
   - the path of the review worktree, from which it reads
     `references/rules-index.md` and its group file first, and the paths of its
     own worktrees, the only places where it runs `uv`, tests, or mutations
   - the target ref and the changed files that the group applies to
   - the script lines for the group's `script` rules
   - these instructions: give every rule that applies to a file a verdict, `ok`
     or a finding, as its own line for each rule and file (no globs such as
     `tests/*`, and no `ok` shared by several files); resolve every script line
     as a finding or as a false positive with the reason; verify each finding by
     running a command and report the command; restore every mutation with
     `git restore <file>`; run commands one after another, each as
     `bash -c '...'`; write scratch scripts only inside your own worktree, never
     in `/tmp`; do not create or remove worktrees, and do not write the progress
     file or the report
   - the environment rules, written out in the prompt because the subagent does
     not read this file: the file tools cannot reach the worktrees, which are
     outside the workspace, so read files with
     `bash -c 'cd <worktree> && cat <path>'` and run every command the same way;
     use absolute paths; run `uv sync --group test --group dev` in its own
     worktree before the first `uv run`, with `timeout_seconds` set to 270
   - the format of the reply, kept short because the parent agent reads every
     reply: one verdict line per rule and file, then one entry per finding
     (three sentences and the verifying command); no transcripts, no listing of
     tests or code that passed, and no analysis of rules outside the group
   - the [Rules for findings](#rules-for-findings), for the format of each
     finding: tag, severity, location, the problem, the proposed fix, and the
     verification. The severity is the default for the tag given in the
     [Report Format](#report-format); change it only with a stated reason.
4. **Record the results.** Subagents never write to the progress file. Write
   `subagent: spawned` on each group's `subagent:` line. For each returned
   verdict and finding, append the entry to the progress file, write the
   verdicts on the file items, and tick the items. If a subagent fails or omits
   a rule, spawn it again for the missing rules, or review them yourself.
5. **Remove the subagent worktrees**, with
   `git worktree remove --force <path>` for each.

Only if the spawn call itself fails, review each group in turn yourself, in the
review worktree, in the same way, and write `subagent: spawn failed: <message>`
on each group's `subagent:` line.

## Plugin versioning

For any change under `plugins/`, check the versioning rules in
[ado-develop-plugin](../ado-develop-plugin/SKILL.md#plugin-versioning) and
report violations with these severities:

- `VERSION` not bumped for a bug fix, new feature, or breaking change: medium
- `version=` argument in `@characterize_operation` (or equivalent) differs from
  `VERSION`: critical

## Linting

Run `uv run pre-commit run -a` in the review worktree and report each failure
as a finding tagged `lint`. These issues block commits.

Several hooks rewrite files (for example `ruff-format`, `yamlfmt`, and
`markdownlint-cli2-docker --fix`). Treat those edits as mutations of the
worktree, not as branch code. The `markdownlint-cli2-docker` hook needs Docker;
if it cannot run, list it under checks not run in the report header.

## Skill Review

If the branch adds or changes anything under `.agents/skills/`, read
[references/skill-review.md](references/skill-review.md) and follow it for each
new or modified skill.

## Report Format

Write the report with these sections, omitting any that are empty:

1. **Header** (2-4 lines)
   - scope: the commits reviewed and the size of the diff
   - checks that were not run, and why
   - one or two sentences on what the change does, only if the commit messages
     do not already say it
2. **Summary of Issues** — at most two sentences naming the highest-severity
   themes; do not list individual findings
3. **Findings** — a single list ordered by severity under the headings
   Critical, Medium, and Minor
   - default severity when none is specified elsewhere: `bug` Critical,
     `lint`, `test`, and `docs` Medium, `design` Minor
   - number findings continuously (1, 2, 3, ...) so they can be referenced
   - start each finding with a bold heading of the form `tag: short title`,
     where the tag is one of `bug`, `design`, `test`, `docs`, or `lint`
   - test gaps and documentation gaps are findings with the matching tag, not
     separate sections
4. **Observations** — issues that cannot be tied to a specific location,
   concerns without a clear fix, or pre-existing bugs identified during the
   review, so that tracking issues can be opened
   - number them continuously after the findings
   - give each a title, the location if known, and why no fix is proposed
5. **Skill Reviews** — one subsection per new or modified skill, using the
   per-skill structure in [references/skill-review.md](references/skill-review.md)
6. **Verdict** (1-2 lines) — merge as is, merge after the Critical findings are
   fixed, or do not merge; do not restate the findings

Example findings (file paths and line numbers are illustrative):

```markdown
### Critical

1. **bug: duplicate identifiers silently shadow legacy experiments** —
   [experiments.py:59](ado/example/experiments.py:59) Before this PR, when a
   legacy and a new experiment shared an identifier, the legacy experiment was
   loaded. This PR makes the last decorated experiment win, so legacy
   experiments are silently replaced; restore legacy precedence or raise on
   duplicate identifiers.

### Minor

2. **design: private helper called from a single place** —
   [create.py:120](ado/example/create.py:120) `_format_error` wraps one call and
   is used only at `ado/example/create.py:98`. Inline it.
```
