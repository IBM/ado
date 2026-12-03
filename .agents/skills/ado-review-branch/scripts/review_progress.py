# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Create and validate the progress file of an ado-review-branch review.

The progress file lists every step, every rule group, every changed file, and
every rule that applies to it, with a `?` where a verdict is still missing. The
list is derived from the changed files and the rule group files, so every
review of the same branch starts from the same list.

Usage:
    uv run python review_progress.py init TARGET [--repo DIR]
        Print the progress file for HEAD compared with TARGET.
    uv run python review_progress.py check FILE TARGET [--repo DIR]
            [--final] [--report REPORT]
        Compare the progress file with the list that `init` prints, and print
        one line per problem, or `ok` when there is none. Exit 1 when there is
        any problem. `--final` also requires every item ticked and every
        placeholder replaced. `--report` also compares the number of entries to
        report with the number of numbered findings and observations in the
        report.

Both commands exit 1 with one line on stderr when git fails or a file cannot
be read.
"""

import argparse
import dataclasses
import pathlib
import re
import subprocess
import sys
from collections.abc import Callable

from check_guidelines import describe_error, is_test_path, run_git

REFERENCES_DIR = pathlib.Path(__file__).resolve().parent.parent / "references"
GROUP_TABLE_ROW = re.compile(r"^\| `(rules-[a-z-]+)\.md` \|")
RULE_LINE = re.compile(r"^- `([a-z-]+)` \(`(?:script|judged)`([^)]*)\)")
ITEM = re.compile(r"^(?P<indent> *)- \[(?P<mark>[ x])\] (?P<text>.*)$")
SUBAGENT = re.compile(r"^ *- subagent: (?P<value>.*)$")
PLACEHOLDER = re.compile(r"(?:: |— )\?(?:;|$)")
VERDICT = re.compile(r"^(ok|(?:F|O)\d+)\b")
ENTRY_HEADING = re.compile(r"^### ([FOS]\d+)\b")
ENTRY_STATUS = re.compile(
    r"^Status: (?:merged into [FOS]\d+|dropped\b.*)$", flags=re.MULTILINE
)
REPORT_ITEM = re.compile(r"^\d+\. \*\*", flags=re.MULTILINE)
SKILLS_PREFIX = ".agents/skills/"


def is_python(path: str) -> bool:
    """Check whether a path is a Python file.

    Args:
        path: The path to check.

    Returns:
        True when the path ends with `.py`.
    """
    return path.endswith(".py")


def is_test_module(path: str) -> bool:
    """Check whether a path is a ``test_*.py`` file in a tests directory.

    Args:
        path: The path to check.

    Returns:
        True when the path is in a tests directory and is a Python file whose
        name starts with `test_`.
    """
    pure_path = pathlib.PurePosixPath(path)
    return is_test_path(path) and pure_path.name.startswith("test_") and is_python(path)


def is_test_python(path: str) -> bool:
    """Check whether a path is a Python file in a tests directory.

    Args:
        path: The path to check.

    Returns:
        True when the path is in a tests directory and is a Python file.
    """
    return is_test_path(path) and is_python(path)


def is_documentation_like(path: str) -> bool:
    """Check whether a path is documentation, a skill file, or a YAML file.

    Args:
        path: The path to check.

    Returns:
        True when the path ends with `.md`, `.yaml`, or `.yml`, or lies under
        the skills directory.
    """
    return path.endswith((".md", ".yaml", ".yml")) or path.startswith(SKILLS_PREFIX)


def is_any_file(path: str) -> bool:  # noqa: ARG001
    """Accept any changed file.

    Args:
        path: The path, which is not used.

    Returns:
        Always True.
    """
    return True


GROUP_FILES: dict[str, Callable[[str], bool]] = {
    "rules-naming-types": is_python,
    "rules-pydantic": is_python,
    "rules-helpers-structure": is_python,
    "rules-imports-yaml": is_python,
    "rules-docs-comments": is_any_file,
    "rules-test-fixtures-mocks": is_test_python,
    "rules-test-value": is_test_module,
    "rules-behaviour": is_python,
}
RULE_FILES: dict[str, Callable[[str], bool]] = {
    "docstrings": is_python,
    "process-comments": is_python,
    "docstring-accuracy": is_python,
    "model-config-docstring": is_python,
    "docs-accuracy": is_documentation_like,
}
BRANCH_WIDE_TRIGGERS: dict[str, Callable[[list[str]], bool]] = {
    "test-missing": lambda paths: any(
        is_python(path) and not is_test_path(path) for path in paths
    ),
    "docs-missing": lambda paths: any(
        path.startswith(("ado/", "plugins/")) for path in paths
    ),
}


@dataclasses.dataclass
class GroupPlan:
    """The files and rules of one rule group in a review.

    Attributes:
        name: Name of the rule group.
        file_rules: Rule IDs to check, keyed by file path.
        branch_rules: Rule IDs that apply to the branch as a whole.
    """

    name: str
    file_rules: dict[str, list[str]]
    branch_rules: list[str]


def group_rules(group: str) -> list[tuple[str, bool]]:
    """List the rules of a rule group file.

    Args:
        group: The name of the rule group, which is the stem of its file in the
            references directory.

    Returns:
        One pair per rule line of the group file, in file order: the rule ID
        and whether the rule is branch-wide.
    """
    lines = (REFERENCES_DIR / f"{group}.md").read_text().splitlines()
    return [
        (match.group(1), "branch-wide" in match.group(2))
        for line in lines
        if (match := RULE_LINE.match(line))
    ]


def group_names() -> list[str]:
    """List the rule group names from the table in rules-index.md.

    Returns:
        The group names, in the order of the table.
    """
    lines = (REFERENCES_DIR / "rules-index.md").read_text().splitlines()
    return [match.group(1) for line in lines if (match := GROUP_TABLE_ROW.match(line))]


def changed_paths(repo: pathlib.Path, target: str) -> list[str]:
    """List the paths that HEAD adds or modifies relative to a target ref.

    Args:
        repo: The repository directory.
        target: The ref HEAD is compared with, through their merge base.

    Returns:
        The sorted paths that HEAD adds, copies, modifies, or renames
        compared with the target.
    """
    output = run_git(
        repo, "diff", "-z", "--name-only", "--diff-filter=ACMR", f"{target}...HEAD"
    ).stdout
    return sorted(path for path in output.split("\0") if path)


def build_plan(paths: list[str]) -> list[GroupPlan]:
    """Work out the rule groups, files, and rules that apply to changed paths.

    Args:
        paths: The paths that HEAD adds or modifies.

    Returns:
        One plan per rule group that has at least one file rule or branch-wide
        rule for the paths, in the order of the groups.
    """
    plans = []
    for name in group_names():
        rules = group_rules(name)
        file_rules = {}
        for path in filter(GROUP_FILES[name], paths):
            applicable = [
                rule
                for rule, branch_wide in rules
                if not branch_wide and RULE_FILES.get(rule, is_any_file)(path)
            ]
            if applicable:
                file_rules[path] = applicable
        branch_rules = [
            rule
            for rule, branch_wide in rules
            if branch_wide and BRANCH_WIDE_TRIGGERS[rule](paths)
        ]
        if file_rules or branch_rules:
            plans.append(GroupPlan(name, file_rules, branch_rules))
    return plans


def render(branch: str, target: str, paths: list[str]) -> str:
    """Render the progress file for a branch.

    Args:
        branch: The name of the reviewed branch.
        target: The ref HEAD is compared with.
        paths: The paths that HEAD adds or modifies.

    Returns:
        The text of the progress file, with `?` for every missing result.
    """
    skill_paths = [path for path in paths if path.startswith(SKILLS_PREFIX)]
    lines = [
        f"# Review progress: {branch} vs {target}",
        "",
        "- [ ] 1. Set up — ?",
        "- [ ] 2. Rule review",
        "  - [ ] Guideline script — ?",
    ]
    for plan in build_plan(paths):
        lines.extend([f"  - [ ] {plan.name}", "    - subagent: ?"])
        lines.extend(
            f"    - [ ] {path} — " + "; ".join(f"{rule}: ?" for rule in rules)
            for path, rules in plan.file_rules.items()
        )
        lines.extend(f"    - [ ] {rule}: ?" for rule in plan.branch_rules)

    later_steps = ["Linting — ?"]
    if any(path.startswith("plugins/") for path in paths):
        later_steps.insert(0, "Plugin versioning — ?")
    lines.extend(
        f"- [ ] {number}. {step}" for number, step in enumerate(later_steps, start=3)
    )
    number = 3 + len(later_steps)
    if skill_paths:
        lines.append(f"- [ ] {number}. Skill review")
        lines.extend(f"  - [ ] {path} — ?" for path in skill_paths)
        number += 1
    lines.extend([f"- [ ] {number}. Collate", "", "## Findings", ""])
    return "\n".join(lines)


@dataclasses.dataclass(frozen=True)
class Item:
    """A checklist item of the progress file.

    Attributes:
        line_number: Line of the item in the progress file.
        indent: Indentation of the item, in spaces.
        ticked: Whether the item's checkbox is ticked.
        text: Text of the item after the checkbox.
    """

    line_number: int
    indent: int
    ticked: bool
    text: str


def parse_items(lines: list[str]) -> list[Item]:
    """Parse the checklist items of the progress file.

    Args:
        lines: The lines of the progress file.

    Returns:
        One item per checklist line, in file order.
    """
    return [
        Item(
            line_number,
            len(match.group("indent")),
            match.group("mark") == "x",
            match.group("text"),
        )
        for line_number, line in enumerate(lines, start=1)
        if (match := ITEM.match(line))
    ]


def descendants(items: list[Item], index: int) -> list[Item]:
    """Find the items nested under the item at an index.

    Args:
        items: The checklist items of the progress file.
        index: The position in the items of the parent item.

    Returns:
        The items that follow the item at the index and are indented deeper
        than it, up to the first item that is not.
    """
    result = []
    for item in items[index + 1 :]:
        if item.indent <= items[index].indent:
            break
        result.append(item)
    return result


def rule_verdicts(text: str, rules: list[str]) -> dict[str, str]:
    """Extract the verdict written for each of the given rules in an item.

    Args:
        text: The text of the checklist item.
        rules: The IDs of the rules to look for.

    Returns:
        The verdict text, stripped of surrounding whitespace, keyed by rule ID,
        for each rule that appears in the text.
    """
    matches = list(re.finditer(rf"(?:^|; |— )({'|'.join(rules)}): ", text))
    return {
        match.group(1): text[
            match.end() : matches[position + 1].start()
            if position + 1 < len(matches)
            else len(text)
        ].strip()
        for position, match in enumerate(matches)
    }


def check_group(
    plan: GroupPlan, items: list[Item], index: int, lines: list[str], *, final: bool
) -> list[str]:
    """Check one group section of the progress file.

    Args:
        plan: The plan of the group to check.
        items: The checklist items of the progress file.
        index: The position in the items of the item of the group.
        lines: The lines of the progress file.
        final: Whether to treat every item as ticked.

    Returns:
        One message per problem found in the section.
    """
    group_item = items[index]
    children = descendants(items, index)
    group_done = group_item.ticked or final
    problems = []
    if group_done:
        value = next(
            (
                match.group("value")
                for line in lines[group_item.line_number : group_item.line_number + 1]
                if (match := SUBAGENT.match(line))
            ),
            "?",
        )
        if value.strip() in {"", "?"}:
            problems.append(
                f"line {group_item.line_number + 1}: {plan.name} has no subagent record"
            )

    for path, rules in plan.file_rules.items():
        item = next(
            (child for child in children if child.text.split(" — ")[0] == path), None
        )
        if item is None:
            problems.append(f"{plan.name}: missing item for {path}")
            continue
        if not (item.ticked or final):
            continue
        verdicts = rule_verdicts(item.text, rules)
        problems.extend(
            f"line {item.line_number}: {path} has no valid verdict for {rule}"
            for rule in rules
            if not VERDICT.match(verdicts.get(rule, ""))
        )

    for rule in plan.branch_rules:
        item = next(
            (child for child in children if child.text.startswith(f"{rule}:")), None
        )
        if item is None:
            problems.append(f"{plan.name}: missing item for {rule}")
        elif (item.ticked or final) and not VERDICT.match(
            item.text.removeprefix(f"{rule}:").strip()
        ):
            problems.append(f"line {item.line_number}: {rule} has no valid verdict")
    return problems


def check_structure(items: list[Item], *, final: bool) -> list[str]:
    """Check the ticks and placeholders of the checklist.

    Args:
        items: The checklist items of the progress file.
        final: Whether every item must be ticked.

    Returns:
        One message per problem found.
    """
    problems = []
    for index, item in enumerate(items):
        if item.ticked and PLACEHOLDER.search(item.text):
            problems.append(f"line {item.line_number}: ticked item still has a `?`")
        if item.ticked and not all(child.ticked for child in descendants(items, index)):
            problems.append(
                f"line {item.line_number}: ticked item has unticked sub-items"
            )
        if final and not item.ticked:
            problems.append(f"line {item.line_number}: item is not ticked")
    return problems


def finding_entries(text: str) -> dict[str, str]:
    """Split the Findings section of the progress file into entries.

    Args:
        text: The text of the progress file.

    Returns:
        The body of each entry under the Findings heading, keyed by entry ID.
    """
    findings = text.partition("\n## Findings")[2]
    entries: dict[str, str] = {}
    current = ""
    for line in findings.splitlines():
        if match := ENTRY_HEADING.match(line):
            current = match.group(1)
            entries[current] = ""
        elif current:
            entries[current] += line + "\n"
    return entries


def check_report(entries: dict[str, str], report: str) -> list[str]:
    """Compare the entries to report with the numbered items of the report.

    Args:
        entries: The bodies of the entries under the Findings heading, keyed by entry
            ID.
        report: The text of the report.

    Returns:
        An empty list when the counts match, otherwise one message describing
        the mismatch.
    """
    reportable = [
        entry_id
        for entry_id, body in entries.items()
        if entry_id[0] in ("F", "O") and not ENTRY_STATUS.search(body)
    ]
    numbered = len(REPORT_ITEM.findall(report.partition("Skill Reviews")[0]))
    if len(reportable) == numbered:
        return []
    return [
        (
            f"{len(reportable)} finding and observation entries have no "
            f"`Status:` line ({', '.join(reportable)}) but the report numbers "
            f"{numbered} findings and observations"
        )
    ]


def check_progress(
    text: str, paths: list[str], *, final: bool, report: str | None
) -> list[str]:
    """Check a progress file against the changed paths.

    Args:
        text: The text of the progress file.
        paths: The paths that HEAD adds or modifies.
        final: Whether to check the file as complete, with every item ticked.
        report: The text of the report to compare with the entries, or None to skip the
            comparison.

    Returns:
        One message per problem found.
    """
    lines = text.splitlines()
    items = parse_items(lines)
    problems = check_structure(items, final=final)
    for plan in build_plan(paths):
        index = next(
            (
                position
                for position, item in enumerate(items)
                if item.text.split(" — ")[0] == plan.name
            ),
            None,
        )
        if index is None:
            problems.append(f"missing group {plan.name}")
            continue
        problems.extend(check_group(plan, items, index, lines, final=final))

    entries = finding_entries(text)
    referenced = set(
        re.findall(r"\b(?:F|O)\d+\b", "\n".join(item.text for item in items))
    )
    problems.extend(
        f"verdict refers to {entry_id}, which has no entry under Findings"
        for entry_id in sorted(referenced - entries.keys())
    )
    if report is not None:
        problems.extend(check_report(entries, report))
    return problems


def main(argv: list[str] | None = None) -> int:
    """Run the `init` or `check` command.

    `init` prints the progress file. `check` prints `ok`, or prints one line
    per problem. Both print one line to stderr when git fails or a file cannot
    be read.

    Args:
        argv: The command-line arguments, or None to read them from sys.argv.

    Returns:
        The exit status: 0 when `init` succeeds or `check` finds no problem,
        1 when `check` finds a problem or git fails or a file cannot be read.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "check"):
        subparser = subparsers.add_parser(name)
        if name == "check":
            subparser.add_argument("file", type=pathlib.Path)
            subparser.add_argument("--final", action="store_true")
            subparser.add_argument("--report", type=pathlib.Path)
        subparser.add_argument("target", help="Ref that HEAD is compared with")
        subparser.add_argument("--repo", type=pathlib.Path, default=pathlib.Path())
    arguments = parser.parse_args(argv)

    try:
        paths = changed_paths(arguments.repo, arguments.target)
        if arguments.command == "init":
            branch = run_git(arguments.repo, "branch", "--show-current").stdout.strip()
            print(render(branch or "HEAD", arguments.target, paths))
            return 0

        report = arguments.report.read_text() if arguments.report else None
        problems = check_progress(
            arguments.file.read_text(), paths, final=arguments.final, report=report
        )
    except (subprocess.CalledProcessError, OSError, UnicodeDecodeError) as error:
        print(describe_error(error), file=sys.stderr)
        return 1
    print("\n".join(problems) if problems else "ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
