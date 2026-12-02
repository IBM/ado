# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Report mechanical guideline deviations in the Python files of a branch.

Each deviation is a candidate finding: it comes from a syntactic check, so a
reviewer confirms it before reporting it. A rule with no output for a file
means the file passed that rule, except for a file with a ``syntax`` line,
which no other rule checks.

Usage:
    uv run python check_guidelines.py TARGET [--repo DIR]
        Compare HEAD of the repository in DIR (default: the current
        directory) with TARGET. Python files are checked on the lines that
        HEAD adds or changes relative to the merge base with TARGET. Print one
        line per deviation, as ``<rule> <path>:<line> <message>``, then a
        count of the Python files scanned. Exit 0, or exit 1 with one line on
        stderr when git fails.
"""

import argparse
import ast
import contextlib
import dataclasses
import pathlib
import re
import subprocess
import sys

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef

FUNCTION_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)
ALLOWED_SHORT_NAMES = {"i", "j", "k", "_"}
MUTABLE_DEFAULT_CALLS = {"list", "dict", "set", "tuple"}
HUNK_HEADER = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@")
MOCK_PATTERN = re.compile(
    r"\b(MagicMock|AsyncMock|Mock|mocker|monkeypatch|patch)\b|unittest\.mock"
)
PROCESS_COMMENT_PATTERN = re.compile(
    r"(?i)\b(written|added) before (the )?implementation|expected to fail|\bTDD\b"
)


@dataclasses.dataclass(frozen=True)
class Deviation:
    """A candidate finding: a rule, where it was broken, and what is wrong.

    Attributes:
        rule: ID of the rule that was broken.
        location: Path of the file where the rule was broken.
        line: Line of the deviation, if it has one.
        message: Description of what is wrong.
    """

    rule: str
    location: str
    line: int | None
    message: str

    def __str__(self) -> str:
        """Format the deviation as ``<rule> <location>[:<line>] <message>``.

        Returns:
            The rule, the location with its line when it has one, and the
            message, separated by spaces.
        """
        position = (
            self.location if self.line is None else f"{self.location}:{self.line}"
        )
        return f"{self.rule} {position} {self.message}"


def run_git(
    repo: pathlib.Path, *arguments: str, check: bool = True
) -> subprocess.CompletedProcess[str]:
    """Run a git command in a repository.

    Args:
        repo: The repository directory.
        *arguments: The git subcommand and its arguments.
        check: Raise when git exits with a non-zero status.

    Returns:
        The completed process, with its output captured as text.
    """
    return subprocess.run(  # noqa: S603
        ["git", "-C", str(repo), *arguments],  # noqa: S607
        check=check,
        capture_output=True,
        text=True,
    )


def describe_error(
    error: subprocess.CalledProcessError | OSError | UnicodeDecodeError,
) -> str:
    """Describe a failed git call or file read in one line.

    Args:
        error: The failure to describe.

    Returns:
        The one-line message for the error, starting with ``error:``.
    """
    if isinstance(error, subprocess.CalledProcessError):
        message = (error.stderr or "").strip().splitlines()
        return f"error: git failed: {message[0] if message else error}"
    if isinstance(error, UnicodeDecodeError):
        return f"error: input is not valid UTF-8: {error.reason}"
    return f"error: cannot read {error.filename}: {error.strerror}"


def file_at(repo: pathlib.Path, ref: str, path: str) -> str | None:
    """Read the content of a file at a git ref.

    Args:
        repo: The repository directory.
        ref: The git ref to read the file from.
        path: The path of the file, relative to the repository root.

    Returns:
        The content of the file at the ref, or None when it does not exist.
    """
    result = run_git(repo, "show", f"{ref}:{path}", check=False)
    return result.stdout if result.returncode == 0 else None


def added_lines_by_file(repo: pathlib.Path, target: str) -> dict[str, set[int]]:
    """Map each added or modified file to the line numbers HEAD adds or changes.

    Args:
        repo: The repository directory.
        target: The ref HEAD is compared with, through their merge base.

    Returns:
        The line numbers, in the HEAD version of each file.
    """
    diff = run_git(
        repo,
        "-c",
        "core.quotepath=false",
        "diff",
        "-U0",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        "--diff-filter=AMR",
        f"{target}...HEAD",
    ).stdout
    added: dict[str, set[int]] = {}
    current: str | None = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            current = (
                line[len("+++ b/") :].removesuffix("\t")
                if line.startswith("+++ b/")
                else None
            )
            if current is not None:
                added.setdefault(current, set())
            continue
        match = HUNK_HEADER.match(line)
        if match is None or current is None:
            continue
        start = int(match[1])
        count = 1 if match[2] is None else int(match[2])
        added[current].update(range(start, start + count))
    return added


def touched_functions(tree: ast.Module, added: set[int]) -> list[FunctionNode]:
    """Collect the functions and methods whose lines include an added line.

    Args:
        tree: The parsed module to search.
        added: The line numbers added by HEAD.

    Returns:
        The functions and methods that span at least one added line.
    """
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, FUNCTION_TYPES)
        and not added.isdisjoint(
            range(node.lineno, (node.end_lineno or node.lineno) + 1)
        )
    ]


def bound_methods(tree: ast.Module) -> set[FunctionNode]:
    """Collect the functions defined in a class body that are not static methods.

    Args:
        tree: The parsed module to search.

    Returns:
        The functions defined directly in the body of a class, without those
        decorated with ``staticmethod``.
    """
    return {
        statement
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        for statement in node.body
        if isinstance(statement, FUNCTION_TYPES)
        and not any(
            ast.unparse(decorator) == "staticmethod"
            for decorator in statement.decorator_list
        )
    }


def function_parameters(
    function: FunctionNode, methods: set[FunctionNode]
) -> list[ast.arg]:
    """Return the parameters of a function, without the first one of a method.

    Args:
        function: The function to inspect.
        methods: The bound methods of the module, whose first parameter
            (``self`` or ``cls``) is dropped.

    Returns:
        The positional, keyword-only, variadic, and keyword variadic parameters.
    """
    arguments = function.args
    positional = [*arguments.posonlyargs, *arguments.args]
    if function in methods:
        positional = positional[1:]
    parameters = [*positional, *arguments.kwonlyargs]
    parameters.extend(
        argument for argument in (arguments.vararg, arguments.kwarg) if argument
    )
    return parameters


def check_annotations(tree: ast.Module, path: str, added: set[int]) -> list[Deviation]:
    """Report touched functions with unannotated parameters or return type.

    Args:
        tree: The parsed module to check.
        path: The path of the file, used in the deviations.
        added: The line numbers added by HEAD.

    Returns:
        One deviation per touched function that lacks a parameter annotation
        or a return annotation.
    """
    deviations = []
    methods = bound_methods(tree)
    for function in touched_functions(tree, added):
        missing = [
            parameter.arg
            for parameter in function_parameters(function, methods)
            if parameter.annotation is None
        ]
        if function.returns is None:
            missing.append("return")
        if missing:
            deviations.append(
                Deviation(
                    "annotations",
                    path,
                    function.lineno,
                    f"{function.name} lacks annotations for: {', '.join(missing)}",
                )
            )
    return deviations


def check_docstrings(tree: ast.Module, path: str, added: set[int]) -> list[Deviation]:
    """Report touched functions without a docstring.

    Args:
        tree: The parsed module to check.
        path: The path of the file, used in the deviations.
        added: The line numbers added by HEAD.

    Returns:
        One deviation per touched function that has no docstring.
    """
    return [
        Deviation(
            "docstrings", path, function.lineno, f"{function.name} has no docstring"
        )
        for function in touched_functions(tree, added)
        if ast.get_docstring(function) is None
    ]


def check_short_names(tree: ast.Module, path: str, added: set[int]) -> list[Deviation]:
    """Report single-letter parameters, variables, and exception names on added lines.

    Args:
        tree: The parsed module to check.
        path: The path of the file, used in the deviations.
        added: The line numbers added by HEAD.

    Returns:
        One deviation per single-letter name on an added line, except the
        names ``i``, ``j``, ``k``, and ``_``.
    """
    deviations = []
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            name = node.arg
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            name = node.id
        elif isinstance(node, ast.ExceptHandler) and node.name:
            name = node.name
        else:
            continue
        if node.lineno in added and len(name) == 1 and name not in ALLOWED_SHORT_NAMES:
            deviations.append(
                Deviation(
                    "short-names", path, node.lineno, f"{name} is a single letter"
                )
            )
    return deviations


def count_references(
    repo: pathlib.Path, name: str, definition_path: str, definition_line: int
) -> int:
    """Count the lines of Python files that mention a name, excluding its definition.

    Args:
        repo: The repository directory.
        name: The name to search for.
        definition_path: The path of the file that defines the name.
        definition_line: The line number of the definition in that file.

    Returns:
        The number of lines in tracked ``*.py`` files that contain the name as
        a word, other than the line of its definition.
    """
    result = run_git(repo, "grep", "-nw", "-e", name, "--", "*.py", check=False)
    definition = f"{definition_path}:{definition_line}"
    return sum(
        1
        for line in result.stdout.splitlines()
        if ":".join(line.split(":", 2)[:2]) != definition
    )


def is_single_call(function: FunctionNode) -> bool:
    """Check whether the body of a function, after its docstring, is one call.

    Args:
        function: The function or method to inspect.

    Returns:
        True if the body is a single return or expression statement whose
        value is a call, False otherwise.
    """
    body = function.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    return (
        len(body) == 1
        and isinstance(body[0], ast.Return | ast.Expr)
        and isinstance(body[0].value, ast.Call)
    )


def check_private_helpers(
    repo: pathlib.Path,
    tree: ast.Module,
    path: str,
    added: set[int],
    target_tree: ast.Module | None,
) -> list[Deviation]:
    """Report new private functions that are used at most once or wrap one call.

    Args:
        repo: The repository directory.
        tree: The parsed module to check.
        path: The path of the file, used in the deviations.
        added: The line numbers added by HEAD.
        target_tree: The parsed module at the target ref, or None when the file does not
            exist there.

    Returns:
        One deviation per private function defined on an added line, absent
        from the target version, that is mentioned on at most one other line
        or whose body is a single call.
    """
    existing = (
        {
            node.name
            for node in ast.walk(target_tree)
            if isinstance(node, FUNCTION_TYPES)
        }
        if target_tree
        else set()
    )
    deviations = []
    for function in ast.walk(tree):
        if not isinstance(function, FUNCTION_TYPES):
            continue
        name = function.name
        if (
            not name.startswith("_")
            or name.startswith("__")
            or function.lineno not in added
            or name in existing
        ):
            continue
        reasons = []
        references = count_references(repo, name, path, function.lineno)
        if references <= 1:
            reasons.append(f"it is mentioned on {references} other line(s)")
        if is_single_call(function):
            reasons.append("its body is a single call")
        if reasons:
            deviations.append(
                Deviation(
                    "private-helpers",
                    path,
                    function.lineno,
                    f"new private helper {name}: {' and '.join(reasons)}",
                )
            )
    return deviations


def check_yaml_loaders(tree: ast.Module, path: str, added: set[int]) -> list[Deviation]:
    """Report direct calls to the pure-Python yaml.safe_* functions.

    Args:
        tree: The parsed module to check.
        path: The path of the file, used in the deviations.
        added: The line numbers added by HEAD.

    Returns:
        One deviation per call to a ``yaml.safe_*`` function on an added line.
    """
    return [
        Deviation(
            "yaml-loaders",
            path,
            node.lineno,
            f"{ast.unparse(node.func)} is pure Python",
        )
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and node.lineno in added
        and ast.unparse(node.func)
        in {
            "yaml.safe_load",
            "yaml.safe_load_all",
            "yaml.safe_dump",
            "yaml.safe_dump_all",
        }
    ]


def check_pydantic_fields(
    tree: ast.Module, path: str, added: set[int]
) -> list[Deviation]:
    """Report class fields with a default inside Field or a mutable default value.

    Args:
        tree: The parsed module to check.
        path: The path of the file, used in the deviations.
        added: The line numbers added by HEAD.

    Returns:
        One deviation per annotated class field on an added line that sets its
        default inside ``Field`` or uses a mutable default value.
    """
    deviations = []
    for class_node in ast.walk(tree):
        if not isinstance(class_node, ast.ClassDef):
            continue
        for statement in class_node.body:
            if (
                not isinstance(statement, ast.AnnAssign)
                or statement.lineno not in added
            ):
                continue
            field_defaults = [
                node
                for node in ast.walk(statement.annotation)
                if isinstance(node, ast.Call)
                and ast.unparse(node.func).endswith("Field")
                and any(keyword.arg == "default" for keyword in node.keywords)
            ]
            value = statement.value
            is_mutable = isinstance(
                value, ast.List | ast.Dict | ast.Set | ast.Tuple
            ) or (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Name)
                and value.func.id in MUTABLE_DEFAULT_CALLS
            )
            if field_defaults:
                message = (
                    "default is set inside Field; assign it to the annotated variable"
                )
            elif is_mutable:
                message = "mutable default; use default_factory inside Field"
            else:
                continue
            deviations.append(
                Deviation("pydantic-fields", path, statement.lineno, message)
            )
    return deviations


def check_relative_imports(
    tree: ast.Module, path: str, added: set[int], target_tree: ast.Module | None
) -> list[Deviation]:
    """Report relative imports added to a file that did not use them before.

    Args:
        tree: The parsed module to check.
        path: The path of the file, used in the deviations.
        added: The line numbers added by HEAD.
        target_tree: The parsed module at the target ref, or None when the file does not
            exist there.

    Returns:
        One deviation per relative import on an added line, or none when the
        file already used relative imports in the target version.
    """
    if target_tree and any(
        isinstance(node, ast.ImportFrom) and node.level > 0
        for node in ast.walk(target_tree)
    ):
        return []
    return [
        Deviation("relative-imports", path, node.lineno, "relative import")
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.level > 0 and node.lineno in added
    ]


def check_process_comments(
    source_lines: list[str], path: str, added: set[int]
) -> list[Deviation]:
    """Report added lines that narrate the development process.

    Args:
        source_lines: The lines of the source file.
        path: The path of the file, used in the deviations.
        added: The line numbers added by HEAD.

    Returns:
        One deviation per added line that matches the process-comment pattern.
    """
    return [
        Deviation("process-comments", path, number, "mentions the development process")
        for number in sorted(added)
        if number <= len(source_lines)
        and PROCESS_COMMENT_PATTERN.search(source_lines[number - 1])
    ]


def is_test_path(path: str) -> bool:
    """Check whether a path is inside a ``tests`` directory.

    Args:
        path: The path to check.

    Returns:
        True if a directory component of the path is ``tests``, False
        otherwise.
    """
    return "tests" in pathlib.PurePosixPath(path).parts[:-1]


def has_assertion(function: FunctionNode) -> bool:
    """Check whether a function asserts, raises-checks, or calls an assert helper.

    Args:
        function: The function or method to inspect.

    Returns:
        True if the function contains an ``assert`` statement or a call to a
        function named ``assert*``, ``raises``, ``warns``, or ``fail``, False
        otherwise.
    """
    for node in ast.walk(function):
        if isinstance(node, ast.Assert):
            return True
        if not isinstance(node, ast.Call):
            continue
        name = ast.unparse(node.func).rsplit(".", 1)[-1]
        if name.startswith("assert") or name in {"raises", "warns", "fail"}:
            return True
    return False


def check_test_assertions(
    tree: ast.Module, path: str, added: set[int]
) -> list[Deviation]:
    """Report touched test functions that contain no assertion.

    Args:
        tree: The parsed module to check.
        path: The path of the file, used in the deviations.
        added: The line numbers added by HEAD.

    Returns:
        One deviation per touched ``test_`` function without an assertion.
    """
    return [
        Deviation(
            "test-assertions", path, function.lineno, f"{function.name} asserts nothing"
        )
        for function in touched_functions(tree, added)
        if function.name.startswith("test_") and not has_assertion(function)
    ]


def check_test_mocks(
    source_lines: list[str], path: str, added: set[int]
) -> list[Deviation]:
    """Report added lines in tests that use mocks or monkeypatching.

    Args:
        source_lines: The lines of the source file.
        path: The path of the file, used in the deviations.
        added: The line numbers added by HEAD.

    Returns:
        One deviation per added line that matches a mock or monkeypatch.
    """
    return [
        Deviation("test-mocks", path, number, "uses a mock or monkeypatch")
        for number in sorted(added)
        if number <= len(source_lines) and MOCK_PATTERN.search(source_lines[number - 1])
    ]


def check_fixture_placement(
    tree: ast.Module, path: str, added: set[int]
) -> list[Deviation]:
    """Report fixtures added to test modules instead of a conftest.py.

    Args:
        tree: The parsed module to check.
        path: The path of the file, used in the deviations.
        added: The line numbers added by HEAD.

    Returns:
        One deviation per fixture whose decorator is on an added line, or none
        for a ``conftest.py`` or a file under a ``fixtures`` directory.
    """
    pure_path = pathlib.PurePosixPath(path)
    if pure_path.name == "conftest.py" or "fixtures" in pure_path.parts:
        return []
    deviations = []
    for function in ast.walk(tree):
        if not isinstance(function, FUNCTION_TYPES):
            continue
        for decorator in function.decorator_list:
            target = decorator.func if isinstance(decorator, ast.Call) else decorator
            if decorator.lineno in added and ast.unparse(target).endswith("fixture"):
                deviations.append(
                    Deviation(
                        "fixture-placement",
                        path,
                        function.lineno,
                        f"fixture {function.name} is defined in a test module",
                    )
                )
    return deviations


def check_python_file(
    repo: pathlib.Path, target: str, path: str, added: set[int]
) -> list[Deviation]:
    """Run every Python rule on one file, restricted to the lines HEAD adds.

    Args:
        repo: The repository directory.
        target: The ref HEAD is compared with.
        path: The path of the file, relative to the repository root.
        added: The line numbers added by HEAD.

    Returns:
        The deviations of the file, or a single ``syntax`` deviation when the
        file does not parse, or none when the file does not exist at HEAD.
    """
    source = file_at(repo, "HEAD", path)
    if source is None:
        return []
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [Deviation("syntax", path, error.lineno, str(error.msg))]
    target_source = file_at(repo, target, path)
    target_tree = None
    if target_source is not None:
        with contextlib.suppress(SyntaxError):
            target_tree = ast.parse(target_source)
    source_lines = source.splitlines()

    deviations = [
        *check_annotations(tree, path, added),
        *check_docstrings(tree, path, added),
        *check_short_names(tree, path, added),
        *check_private_helpers(repo, tree, path, added, target_tree),
        *check_yaml_loaders(tree, path, added),
        *check_pydantic_fields(tree, path, added),
        *check_relative_imports(tree, path, added, target_tree),
        *check_process_comments(source_lines, path, added),
    ]
    if not is_test_path(path):
        return deviations
    deviations.extend(check_test_mocks(source_lines, path, added))
    deviations.extend(check_fixture_placement(tree, path, added))
    if pathlib.PurePosixPath(path).name.startswith("test_"):
        deviations.extend(check_test_assertions(tree, path, added))
    return deviations


def main(argv: list[str] | None = None) -> int:
    """Print the guideline deviations of the branch at HEAD.

    Args:
        argv: The command-line arguments, or None to read them from sys.argv.

    Returns:
        0 after printing the deviations, or 1 after printing one line to
        stderr when git fails.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("target", help="Ref that HEAD is compared with")
    parser.add_argument(
        "--repo",
        type=pathlib.Path,
        default=pathlib.Path(),
        help="Repository directory (default: current directory)",
    )
    arguments = parser.parse_args(argv)

    try:
        added_by_file = added_lines_by_file(arguments.repo, arguments.target)
    except subprocess.CalledProcessError as error:
        print(describe_error(error), file=sys.stderr)
        return 1
    python_files = sorted(path for path in added_by_file if path.endswith(".py"))
    deviations: list[Deviation] = []
    for path in python_files:
        deviations.extend(
            check_python_file(
                arguments.repo, arguments.target, path, added_by_file[path]
            )
        )

    for deviation in sorted(
        deviations, key=lambda item: (item.location, item.line or 0, item.rule)
    ):
        print(deviation)
    print(f"Scanned {len(python_files)} Python file(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
