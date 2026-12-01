# Rules: test fixtures and mocks

Applies to changed test modules and `conftest.py` files.

- `test-mocks` (`script`, `test`) — an added line in a test uses a mock or
  monkeypatching
  ([Writing Tests](../../../../AGENTS.md#writing-tests)). Verify: search
  `tests/fixtures/` and `conftest.py` files for a fixture that provides the same
  functionality. Fix: use that fixture or an integration test.
- `fixture-placement` (`script`, `test`) — a fixture is defined in a test module
  instead of a `conftest.py`
  ([Writing Tests](../../../../AGENTS.md#writing-tests)). Verify: read the
  fixture and list the tests that use it. Fix: move it to the `conftest.py` of
  the narrowest directory that contains all its users.
- `test-fixtures` (`judged`, `test`) — an existing fixture in `tests/fixtures/`
  or a `conftest.py` is reused instead of a new one, and a new fixture is in the
  narrowest `conftest.py` that contains all its users, not in a parent
  `conftest.py` used only by one subdirectory
  ([Writing Tests](../../../../AGENTS.md#writing-tests)). Verify:
  `grep -rn "def <name>" tests/` for fixtures with the same purpose, and
  `grep -rn "<fixture name>" tests/` for the users. Fix: reuse or move the
  fixture.
