"""Stage-specific prompt templates + migration rules + canonical few-shots, and
the assembly of a FileContext into a single Responses-API `input` string.

The file under migration is wrapped in explicit <<<FILE_TO_MIGRATE>>> markers so
the result parser (and the offline MockModel) can locate it unambiguously.
"""

from __future__ import annotations

from . import config
from .context import FileContext


MIGRATION_RULES = """\
You are migrating a Python test file from the `unittest` style to idiomatic
`pytest`, WITHOUT changing what is tested. The suite is green today; it must stay
green. Rules:

1. Remove `import unittest`. Test classes must NOT subclass `unittest.TestCase`
   (plain `class TestFoo:` is fine; pytest collects methods named `test_*`).
2. Convert `self.assertXxx(...)` to bare `assert` statements:
     assertEqual(a, b)      -> assert a == b
     assertNotEqual(a, b)   -> assert a != b
     assertTrue(x)          -> assert x
     assertFalse(x)         -> assert not x
     assertIsNone(x)        -> assert x is None
     assertIn(a, b)         -> assert a in b
     assertRaises(E):  with -> with pytest.raises(E):
   Preserve any message argument as the assert message.
3. Replace `setUp`/`tearDown` with pytest equivalents. The simplest faithful port
   is xunit-style `setup_method`/`teardown_method` (these keep `self`). Do NOT
   leave any method literally named `setUp`/`tearDown`/`setUpClass`/`tearDownClass`.
4. KEEP THE CLASS STRUCTURE. Convert `class TestX(unittest.TestCase):` to a plain
   `class TestX:` — do NOT flatten methods into module-level functions. Flattening
   changes test node-IDs and can collide same-named tests from different classes
   (silently dropping one). Keep every class and every method.
5. Drop any `if __name__ == "__main__": unittest.main()` block.
6. `unittest.mock` is the standard mocking library and is FINE in pytest — KEEP
   `from unittest import mock` / `from unittest.mock import patch, Mock, ...` and
   all `@patch`/`mocker` usage AS-IS. Do not try to remove it. (Only the test
   *framework* parts of unittest — TestCase, main, skip — get converted.)
7. Convert skip markers: `@unittest.skip(...)`/`@unittest.skipIf(...)` ->
   `@pytest.mark.skip(...)`/`@pytest.mark.skipif(...)`; `self.skipTest(x)` ->
   `pytest.skip(x)`. A test that was skipped stays skipped — do not un-skip it.
8. SEMANTICS-PRESERVING assert conversions (these are correctness traps):
   - `assertCountEqual(a, b)` is ORDER-INSENSITIVE — convert to
     `assert Counter(a) == Counter(b)` (or sorted compare), NOT `assert a == b`.
   - `assertRaisesRegex(E, rx, ...)` -> `with pytest.raises(E, match=rx):` — `match`
     is a REGEX, so keep/escape the original pattern; don't turn it into substring.
   - `assertAlmostEqual(a, b)` -> `assert a == pytest.approx(b)`.
9. Keep `self.subTest(...)` loops AS LOOPS with plain `assert`s. Do NOT convert to
   `@pytest.mark.parametrize` — that's a riskier structural change.
10. Custom assert helpers (e.g. `self.assertURLEqual`, `self.assertFormBodyEqual`)
    are defined on a shared TestCase (its source is included in your context). When
    the class stops subclassing TestCase those `self.*` helpers vanish, so define a
    plain module-level helper IN THIS FILE reproducing the logic and rewrite the
    call sites (`self.assertURLEqual(a, b)` -> `assert_url_equal(a, b)`).
11. Keep all imports the tests actually need. Add `import pytest` only if you use
    `pytest.raises`/`pytest.mark`/`pytest.skip`/fixtures; add `from collections import
    Counter` only if you used it.
12. PRESERVE EVERY TEST. Do not drop, rename, merge, or newly-skip any test method —
    the gate checks that every original test is still present and passing.

Output ONLY the full migrated file content inside a single ```python code block.
No commentary.
"""

FEWSHOTS = """\
### Example 1 — simple assert swaps
BEFORE:
```python
import unittest
from mypkg import add

class TestAdd(unittest.TestCase):
    def setUp(self):
        self.base = 10

    def test_add(self):
        self.assertEqual(add(self.base, 5), 15)
        self.assertTrue(add(1, 1) == 2)
```
AFTER:
```python
from mypkg import add

class TestAdd:
    def setup_method(self):
        self.base = 10

    def test_add(self):
        assert add(self.base, 5) == 15
        assert add(1, 1) == 2
```

### Example 2 — exceptions and None
BEFORE:
```python
import unittest
from mypkg import parse

class TestParse(unittest.TestCase):
    def test_bad(self):
        with self.assertRaises(ValueError):
            parse("nope")
    def test_empty(self):
        self.assertIsNone(parse(""))
```
AFTER:
```python
import pytest
from mypkg import parse

class TestParse:
    def test_bad(self):
        with pytest.raises(ValueError):
            parse("nope")
    def test_empty(self):
        assert parse("") is None
```
"""

# Stage-specific framing (spec §1: prompt = the file's current gate).
STAGE_INSTRUCTIONS = {
    config.CONVERT: (
        "GOAL (gate G1 CONVERT): this file still uses `unittest`. Rewrite it to "
        "pure pytest so it contains no `import unittest`, no TestCase base, no "
        "`self.assert*`, and no setUp/tearDown methods."
    ),
    config.PASS: (
        "GOAL (gate G2 PASS): the file no longer uses unittest but `pytest` fails "
        "on it. Fix the file so `pytest <file>` passes, keeping the same coverage. "
        "Use the validation error below to see exactly what broke."
    ),
    config.LINT: (
        "GOAL (gate G4 LINT): the file passes pytest but `ruff` still reports lint "
        "errors that autofix could not resolve. Fix the remaining lint issues "
        "WITHOUT breaking any test."
    ),
}


def build_prompt(ctx: FileContext, stage: str) -> str:
    parts: list[str] = [MIGRATION_RULES, "", FEWSHOTS, ""]
    parts.append(STAGE_INSTRUCTIONS.get(stage, STAGE_INSTRUCTIONS[config.CONVERT]))
    parts.append("")

    # module(s) under test
    if ctx.module_under_test:
        parts.append("## Module(s) under test (repo source the test imports):")
        for b in ctx.module_under_test:
            parts.append(_fence(b.path, b.source))

    # tier 2/4 imports
    if ctx.imports:
        parts.append("## Additional repo source (transitive imports):")
        for b in ctx.imports:
            parts.append(_fence(b.path, b.source))

    # tier 3 done examples + fixtures
    if ctx.done_examples:
        parts.append("## Already-migrated passing tests from this package (mirror these patterns):")
        for b in ctx.done_examples:
            parts.append(_fence(b.path, b.source))
    if ctx.fixtures:
        parts.append("## Shared fixtures / conftest / test utils:")
        for b in ctx.fixtures:
            parts.append(_fence(b.path, b.source))

    # tier 1 siblings
    if ctx.siblings:
        parts.append("## Sibling test files in the same directory (for context):")
        for b in ctx.siblings:
            parts.append(_fence(b.path, b.source))

    # tier 1 last validation error
    if ctx.last_error:
        parts.append("## Last validation error (the actual failure to fix):")
        parts.append("```\n" + ctx.last_error.strip() + "\n```")

    # the file itself, in unambiguous markers
    parts.append(f"## File to migrate: {ctx.rel_path}")
    parts.append("<<<FILE_TO_MIGRATE>>>\n" + ctx.test_source.rstrip("\n") + "\n<<<END_FILE>>>")
    parts.append("\nReturn ONLY the migrated file inside one ```python code block.")
    return "\n".join(parts)


def _fence(path: str, source: str) -> str:
    return f"`{path}`:\n```python\n{source.rstrip()}\n```\n"
