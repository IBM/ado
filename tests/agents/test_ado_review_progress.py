# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Tests for the progress file script of the ado-review-branch skill."""

import pathlib
import types

import pytest


def fill(text: str, verdict: str = "ok") -> str:
    """Replace every placeholder in a progress file with a verdict, and tick it.

    Args:
        text: Progress file text.
        verdict: Verdict written in place of each placeholder.

    Returns:
        The updated progress file text with placeholders replaced and items ticked.
    """
    lines = []
    for line in text.splitlines():
        line = line.replace("- [ ]", "- [x]").replace(": ?", f": {verdict}")  # noqa: PLW2901
        if line.endswith(" — ?"):
            line = line.removesuffix("?") + "no findings"  # noqa: PLW2901
        if line.endswith("subagent: ?"):
            line = line.removesuffix("?") + "spawned"  # noqa: PLW2901
        lines.append(line)
    return "\n".join(lines)


def test_init_lists_every_applicable_rule_per_file(
    review_progress: types.ModuleType, topic_repo: pathlib.Path
) -> None:
    """Each group lists the changed files it applies to with all of their rules.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
        topic_repo: Git repository with a topic branch of changes against main.
    """
    paths = review_progress.changed_paths(topic_repo, "main")
    plans = {plan.name: plan for plan in review_progress.build_plan(paths)}

    assert paths == [
        "README.md",
        "ado/module.py",
        "ado/módulo extra.py",
        "tests/conftest.py",
        "tests/test_module.py",
    ]
    assert list(plans["rules-naming-types"].file_rules) == [
        "ado/module.py",
        "ado/módulo extra.py",
        "tests/conftest.py",
        "tests/test_module.py",
    ]
    assert list(plans["rules-test-fixtures-mocks"].file_rules) == [
        "tests/conftest.py",
        "tests/test_module.py",
    ]
    assert list(plans["rules-test-value"].file_rules) == ["tests/test_module.py"]
    assert plans["rules-test-value"].branch_rules == ["test-missing"]
    assert plans["rules-docs-comments"].branch_rules == ["docs-missing"]
    assert plans["rules-docs-comments"].file_rules["README.md"] == [
        "comments",
        "docs-accuracy",
    ]
    assert "docstrings" in plans["rules-docs-comments"].file_rules["ado/module.py"]
    assert (
        "docs-accuracy" not in plans["rules-docs-comments"].file_rules["ado/module.py"]
    )


def test_check_requires_a_verdict_for_every_rule_of_a_ticked_file(
    review_progress: types.ModuleType, topic_repo: pathlib.Path
) -> None:
    """A fresh file passes, and abbreviating the verdicts of a ticked file fails.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
        topic_repo: Git repository with a topic branch of changes against main.
    """
    paths = review_progress.changed_paths(topic_repo, "main")
    fresh = review_progress.render("topic", "main", paths)

    assert review_progress.check_progress(fresh, paths, final=False, report=None) == []

    complete = fill(fresh)
    assert (
        review_progress.check_progress(complete, paths, final=True, report=None) == []
    )

    abbreviated = complete.replace(
        "annotations: ok; short-names: ok; naming: ok", "ok; ok; ok", 1
    )
    problems = review_progress.check_progress(
        abbreviated, paths, final=False, report=None
    )
    assert len(problems) == 3
    assert all("no valid verdict for" in problem for problem in problems)


def test_check_final_rejects_open_items_and_missing_subagent_record(
    review_progress: types.ModuleType, topic_repo: pathlib.Path
) -> None:
    """The final check fails on unticked items and on a group without a subagent.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
        topic_repo: Git repository with a topic branch of changes against main.
    """
    paths = review_progress.changed_paths(topic_repo, "main")
    fresh = review_progress.render("topic", "main", paths)

    problems = review_progress.check_progress(fresh, paths, final=True, report=None)

    assert any("item is not ticked" in problem for problem in problems)
    assert any("has no subagent record" in problem for problem in problems)


def test_check_rejects_verdicts_without_a_findings_entry(
    review_progress: types.ModuleType, topic_repo: pathlib.Path
) -> None:
    """A verdict naming a finding needs an entry of that ID under Findings.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
        topic_repo: Git repository with a topic branch of changes against main.
    """
    paths = review_progress.changed_paths(topic_repo, "main")
    complete = fill(review_progress.render("topic", "main", paths))
    with_finding = complete.replace("naming: ok", "naming: F1", 1)

    problems = review_progress.check_progress(
        with_finding, paths, final=True, report=None
    )
    assert problems == ["verdict refers to F1, which has no entry under Findings"]

    entry = "### F1 design (Minor) ado/module.py:1\nProblem.\n"
    assert (
        review_progress.check_progress(
            with_finding + entry, paths, final=True, report=None
        )
        == []
    )


def test_check_report_compares_entries_with_numbered_findings(
    review_progress: types.ModuleType, topic_repo: pathlib.Path
) -> None:
    """Entries merged or dropped are not counted against the report.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
        topic_repo: Git repository with a topic branch of changes against main.
    """
    paths = review_progress.changed_paths(topic_repo, "main")
    complete = fill(review_progress.render("topic", "main", paths))
    entries = (
        "### F1 bug (Critical) ado/module.py:1\nProblem.\n"
        "### F2 test (Medium) tests/test_module.py:1\nStatus: merged into F1\n"
        "### O1 design ado/module.py:2\nStatus: dropped: not reproducible\n"
        "### S1 skill\nSkill issue.\n"
    )
    progress = complete.replace("naming: ok", "naming: F1", 1) + entries
    report = (
        "### Critical\n\n1. **bug: one** — [a](a)\n\n## Skill Reviews\n\n1. **x**\n"
    )

    assert (
        review_progress.check_progress(progress, paths, final=True, report=report) == []
    )

    two_findings = report.replace(
        "\n## Skill", "\n2. **bug: two** — [b](b)\n\n## Skill"
    )
    problems = review_progress.check_progress(
        progress, paths, final=True, report=two_findings
    )
    assert len(problems) == 1
    assert "report numbers 2" in problems[0]


CORRUPTIONS = {
    "missing-group": (
        "  - [x] rules-test-value\n",
        "",
        "missing group rules-test-value",
    ),
    "missing-file-item": (
        "    - [x] README.md — comments: ok; docs-accuracy: ok\n",
        "",
        "rules-docs-comments: missing item for README.md",
    ),
    "missing-branch-rule-item": (
        "    - [x] test-missing: ok\n",
        "",
        "rules-test-value: missing item for test-missing",
    ),
    "ticked-item-with-placeholder": (
        "- [x] 1. Set up — no findings",
        "- [x] 1. Set up — ?",
        "ticked item still has a `?`",
    ),
    "ticked-item-with-open-sub-items": (
        "    - [x] README.md — comments: ok; docs-accuracy: ok",
        "    - [ ] README.md — comments: ok; docs-accuracy: ok",
        "ticked item has unticked sub-items",
    ),
    "group-without-subagent": (
        "    - subagent: ok",
        "    - subagent: ?",
        "has no subagent record",
    ),
    "item-not-ticked": (
        "- [x] 4. Collate",
        "- [ ] 4. Collate",
        "item is not ticked",
    ),
    "abbreviated-verdict": (
        "annotations: ok",
        "annotations: okay",
        "ado/module.py has no valid verdict for annotations",
    ),
    "invalid-finding-id": (
        "annotations: ok",
        "annotations: FX",
        "ado/module.py has no valid verdict for annotations",
    ),
    "invalid-branch-rule-verdict": (
        "    - [x] test-missing: ok",
        "    - [x] test-missing: fine",
        "test-missing has no valid verdict",
    ),
}


@pytest.mark.parametrize(
    ("old", "new", "expected_problem"), CORRUPTIONS.values(), ids=CORRUPTIONS.keys()
)
def test_check_reports_each_corruption_of_a_complete_progress_file(
    review_progress: types.ModuleType,
    topic_repo: pathlib.Path,
    old: str,
    new: str,
    expected_problem: str,
) -> None:
    """Each way of editing a complete progress file is reported once edited.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
        topic_repo: Git repository with a topic branch of changes against main.
        old: Text in the complete progress file that is replaced.
        new: Text that replaces the old text.
        expected_problem: Text expected in at least one reported problem.
    """
    paths = review_progress.changed_paths(topic_repo, "main")
    complete = fill(review_progress.render("topic", "main", paths))
    assert old in complete

    problems = review_progress.check_progress(
        complete.replace(old, new, 1), paths, final=True, report=None
    )

    assert any(expected_problem in problem for problem in problems)


def test_check_flags_ticked_item_with_open_sub_items(
    review_progress: types.ModuleType, topic_repo: pathlib.Path
) -> None:
    """Ticking a parent before its sub-items is reported on the parent's line.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
        topic_repo: Git repository with a topic branch of changes against main.
    """
    paths = review_progress.changed_paths(topic_repo, "main")
    fresh = review_progress.render("topic", "main", paths)

    problems = review_progress.check_progress(
        fresh.replace("- [ ] 2. Rule review", "- [x] 2. Rule review"),
        paths,
        final=False,
        report=None,
    )

    assert problems == ["line 4: ticked item has unticked sub-items"]


@pytest.mark.parametrize(
    ("paths", "expected_steps"),
    [
        (
            ["ado/module.py"],
            ["1. Set up — ?", "2. Rule review", "3. Linting — ?", "4. Collate"],
        ),
        (
            ["plugins/plugin/module.py", ".agents/skills/skill/SKILL.md"],
            [
                "1. Set up — ?",
                "2. Rule review",
                "3. Plugin versioning — ?",
                "4. Linting — ?",
                "5. Skill review",
                "6. Collate",
            ],
        ),
    ],
    ids=["code-only", "plugin-and-skill"],
)
def test_render_numbers_the_steps_that_apply(
    review_progress: types.ModuleType, paths: list[str], expected_steps: list[str]
) -> None:
    """Plugin versioning and skill review appear only when their files change.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
        paths: Changed file paths the progress file is rendered for.
        expected_steps: Review steps expected to be rendered.
    """
    lines = review_progress.render("topic", "main", paths).splitlines()

    assert [
        line.removeprefix("- [ ] ") for line in lines if line.startswith("- [ ] ")
    ] == expected_steps
    assert ("  - [ ] .agents/skills/skill/SKILL.md — ?" in lines) == (
        len(expected_steps) == 6
    )


def test_build_plan_selects_branch_wide_rules_from_changed_paths(
    review_progress: types.ModuleType,
) -> None:
    """Branch-wide rules and groups depend on the kinds of file that changed.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
    """
    tests_only = {
        plan.name: plan for plan in review_progress.build_plan(["tests/test_a.py"])
    }
    assert tests_only["rules-test-value"].branch_rules == []
    assert tests_only["rules-docs-comments"].branch_rules == []

    plugin = {
        plan.name: plan for plan in review_progress.build_plan(["plugins/p/m.py"])
    }
    assert plugin["rules-test-value"].file_rules == {}
    assert plugin["rules-test-value"].branch_rules == ["test-missing"]
    assert plugin["rules-docs-comments"].branch_rules == ["docs-missing"]

    docs_only = {
        plan.name: plan for plan in review_progress.build_plan(["docs/guide.md"])
    }
    assert list(docs_only) == ["rules-docs-comments"]
    assert docs_only["rules-docs-comments"].file_rules == {
        "docs/guide.md": ["comments", "docs-accuracy"]
    }


def test_rule_verdicts_split_an_item_by_rule(
    review_progress: types.ModuleType,
) -> None:
    """Each rule gets the text between its name and the next rule's name.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
    """
    text = "a.py — annotations: ok; naming: F1 see the note"

    assert review_progress.rule_verdicts(text, ["annotations", "naming"]) == {
        "annotations": "ok",
        "naming": "F1 see the note",
    }


@pytest.mark.parametrize(
    ("verdict", "valid"),
    [
        ("ok", True),
        ("F12", True),
        ("O3 note", True),
        ("okay", False),
        ("FX", False),
        ("?", False),
        ("", False),
    ],
)
def test_verdict_pattern_accepts_ok_and_finding_ids(
    review_progress: types.ModuleType, verdict: str, valid: bool
) -> None:
    """A verdict is ``ok`` or a finding or observation ID.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
        verdict: Verdict text to match against the verdict pattern.
        valid: Whether the verdict is expected to match the verdict pattern.
    """
    assert bool(review_progress.VERDICT.match(verdict)) is valid


def test_check_command_exit_status_reflects_problems(
    review_progress: types.ModuleType,
    topic_repo: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The check command prints ``ok`` and returns 0, or prints problems and returns 1.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
        topic_repo: Git repository with a topic branch of changes against main.
        tmp_path: Temporary directory provided by pytest.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    paths = review_progress.changed_paths(topic_repo, "main")
    fresh = review_progress.render("topic", "main", paths)
    complete = fill(fresh)
    progress_file = tmp_path / "progress.md"
    arguments = ["check", str(progress_file), "main", "--repo", str(topic_repo)]

    progress_file.write_text(complete)
    assert review_progress.main(arguments) == 0
    assert capsys.readouterr().out.strip() == "ok"

    progress_file.write_text(complete.replace("naming: ok", "naming: F1", 1))
    assert review_progress.main(arguments) == 1
    assert "verdict refers to F1" in capsys.readouterr().out

    progress_file.write_text(fresh)
    assert review_progress.main(arguments) == 0
    assert review_progress.main([*arguments, "--final"]) == 1
    assert "item is not ticked" in capsys.readouterr().out


def test_check_command_compares_the_report(
    review_progress: types.ModuleType,
    topic_repo: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The ``--report`` option fails when the report omits an entry.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
        topic_repo: Git repository with a topic branch of changes against main.
        tmp_path: Temporary directory provided by pytest.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    paths = review_progress.changed_paths(topic_repo, "main")
    complete = fill(review_progress.render("topic", "main", paths))
    progress_file = tmp_path / "progress.md"
    progress_file.write_text(
        complete.replace("naming: ok", "naming: F1", 1)
        + "### F1 bug (Critical) ado/module.py:1\nProblem.\n"
    )
    report_file = tmp_path / "report.md"
    arguments = [
        "check",
        str(progress_file),
        "main",
        "--repo",
        str(topic_repo),
        "--final",
        "--report",
        str(report_file),
    ]

    report_file.write_text("### Critical\n\n## Skill Reviews\n")
    assert review_progress.main(arguments) == 1
    assert "report numbers 0" in capsys.readouterr().out

    report_file.write_text("### Critical\n\n1. **bug: one** — [a](a)\n")
    assert review_progress.main(arguments) == 0
    assert capsys.readouterr().out.strip() == "ok"


def test_init_command_prints_the_progress_file(
    review_progress: types.ModuleType,
    topic_repo: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The init command prints the list for the current branch and returns 0.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
        topic_repo: Git repository with a topic branch of changes against main.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    assert review_progress.main(["init", "main", "--repo", str(topic_repo)]) == 0

    output = capsys.readouterr().out
    assert output.startswith("# Review progress: topic vs main\n")
    assert "- [ ] 2. Rule review" in output
    assert "ado/module.py — " in output


def test_commands_report_unreadable_input_on_one_line(
    review_progress: types.ModuleType,
    topic_repo: pathlib.Path,
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unknown target or a missing file prints one stderr line and returns 1.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
        topic_repo: Git repository with a topic branch of changes against main.
        tmp_path: Temporary directory provided by pytest.
        capsys: Pytest fixture capturing stdout and stderr.
    """
    assert review_progress.main(["init", "nonexistent", "--repo", str(topic_repo)]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: git failed:")
    assert len(captured.err.strip().splitlines()) == 1

    missing = tmp_path / "missing.md"
    assert (
        review_progress.main(["check", str(missing), "main", "--repo", str(topic_repo)])
        == 1
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: cannot read")
    assert str(missing) in captured.err

    not_utf8 = tmp_path / "not_utf8.md"
    not_utf8.write_bytes(b"\xff\xfe")
    assert (
        review_progress.main(
            ["check", str(not_utf8), "main", "--repo", str(topic_repo)]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("error: input is not valid UTF-8")
    assert len(captured.err.strip().splitlines()) == 1


def test_group_rules_match_the_rule_index(
    review_progress: types.ModuleType,
) -> None:
    """Every group in the index has a file, applicability, and at least one rule.

    Args:
        review_progress: Module of the ado-review-branch progress tracker.
    """
    names = review_progress.group_names()

    assert set(names) == set(review_progress.GROUP_FILES)
    assert [
        rule for rule, _ in review_progress.group_rules("rules-helpers-structure")
    ] == ["private-helpers", "helpers", "guard-clauses", "structure"]

    for name in names:
        rules = review_progress.group_rules(name)
        assert rules
        for rule, branch_wide in rules:
            assert not branch_wide or rule in review_progress.BRANCH_WIDE_TRIGGERS
