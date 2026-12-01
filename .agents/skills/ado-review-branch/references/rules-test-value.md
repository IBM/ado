# Rules: test value

Applies to changed test modules; `test-missing` applies to the branch as a
whole.

Confirm a weak test by mutation: temporarily break the code under test and run
the test, and edit only files in your own worktree, restoring each with
`git restore <file>` afterwards. Do not report a test as weak on appearance
alone. A finding caused by a mutation is attributed to the mutation, not to the
branch.

- `test-assertions` (`script`, `test`) — a touched `test_*` function has no
  `assert`, `raises`, `warns`, or `assert*` call
  ([Writing Tests](../../../../AGENTS.md#writing-tests)). Verify: read the test.
  Fix: add an assertion that can fail for a meaningful reason.
- `test-redundancy` (`judged`, `test`) — an existing test already covers the
  same code path
  ([Writing Tests](../../../../AGENTS.md#writing-tests)). Verify:
  `grep -rn "<function or class name>" tests/` and name the existing test in the
  finding. Fix: remove the new test or extend the existing one.
- `test-strength` (`judged`, `test`) — an added or modified test asserts a value
  that was just set, a constant, or a default, only that a call does not raise,
  only that a mock was called, or copies the implementation's logic
  ([Writing Tests](../../../../AGENTS.md#writing-tests)). Verify: mutate the
  code under test as described above and run the test; it must fail. Fix:
  assert behaviour that can regress.
- `test-lifecycle` (`judged`, `test`) — tests of a pydantic model cover create,
  dump, and create from dump
  ([Writing Tests](../../../../AGENTS.md#writing-tests)). Verify: read the
  tests of the model. Fix: add the missing step.
- `test-scope` (`judged`, `test`) — the test covers behaviour whose regression
  would matter, not trivial code, pass-through wrappers, or framework behaviour
  ([Writing Tests](../../../../AGENTS.md#writing-tests)). Verify: for each
  function or method the test targets, read its body. It is a pass-through
  wrapper, and the test is a finding, when its body only forwards its arguments
  to one call, or renames or re-exports a value, and the test asserts only that
  forwarding. It is trivial when the body has no branch, loop, or computation.
  Any other body is `ok`. Fix: remove the test.
- `test-missing` (`judged`, `test`, branch-wide) — a changed behaviour whose
  regression would matter has no test that fails when the behaviour is
  reverted. Do not report a missing test for code AGENTS.md says not to test
  ([Writing Tests](../../../../AGENTS.md#writing-tests)). Verify: list the
  behaviour hunks of the non-test files from
  `git diff <target>...HEAD -- <files>`. Then, one hunk at a time in your
  worktree, revert the hunk, run the changed test modules and the tests found by
  `grep -rln "<changed name>" tests/`, and restore the file.
  - Some test fails: `ok` for that hunk.
  - No test fails, and the reverted code is used by other code: finding with
    tag `test` for that hunk. Fix: add a test.
  - No test fails, and nothing observable depends on the reverted code (for
    example, an argument the callee ignores): finding with tag `design` that the
    code has no effect. Fix: remove it.
