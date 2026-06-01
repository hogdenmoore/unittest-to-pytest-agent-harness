"""In-box gate machine (spec §1, §4). Every gate runs against a single file so
one bad migration can't fail another's gate.

  G1 CONVERT  — AST: no `import unittest`, no TestCase base, no `self.assert*`,
                no setUp/tearDown. (content-only; parsed from the box's file)
  G2 PASS     — `pytest -q -p no:cacheprovider -x <file>` exit 0
  G3 AUTOFIX  — `ruff check --fix` + `ruff format` (free, deterministic)
  G4 LINT     — `ruff check <file>` clean AND G2 still green

run_gates() checks gates in order from the file's current stage and returns the
new stage (advanced past every gate it cleared) plus the failing gate's output.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from dataclasses import dataclass

from . import config
from .sandbox import Sandbox, _q


def _is_mock(module_or_name: str) -> bool:
    """unittest.mock (the mocking library) is idiomatic in pytest — never flag it.
    Only the test *framework* parts of unittest (TestCase, main, skip*) migrate."""
    return module_or_name == "unittest.mock" or module_or_name.startswith("unittest.mock.")


@dataclass
class GateResult:
    stage: str            # new stage after running gates
    error: str | None     # truncated validation output if it stopped, else None
    gate: str | None      # which gate produced the error (for the funnel/taxonomy)


# ── G1: unittest detector (content-only AST check) ────────────────────────────

def detect_unittest(source: str) -> list[str]:
    """Return a list of violation reasons; empty list == converted."""
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"syntax error: {e}"]

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            # `unittest.mock` is a standalone mocking lib, fine in pytest -> keep it.
            for a in node.names:
                if a.name == "unittest" or (a.name.startswith("unittest.") and not _is_mock(a.name)):
                    violations.append(f"import {a.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "unittest":
                # `from unittest import mock` is fine; flag any other name (TestCase, skip, ...)
                bad = [al.name for al in node.names if al.name != "mock"]
                if bad:
                    violations.append("from unittest import " + ", ".join(bad))
            elif mod.startswith("unittest.") and not _is_mock(mod):
                violations.append(f"from {mod} import ...")
        elif isinstance(node, ast.ClassDef):
            for b in node.bases:
                if (isinstance(b, ast.Attribute) and b.attr == "TestCase") or \
                   (isinstance(b, ast.Name) and b.id == "TestCase"):
                    violations.append(f"class {node.name} derives TestCase")
        elif isinstance(node, ast.FunctionDef):
            if node.name in ("setUp", "tearDown", "setUpClass", "tearDownClass"):
                violations.append(f"{node.name} method")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            v = node.func.value
            if isinstance(v, ast.Name) and v.id == "self" and node.func.attr in config.UNITTEST_ASSERTS:
                violations.append(f"self.{node.func.attr}()")
    # de-dup while keeping order
    seen, out = set(), []
    for x in violations:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# ── G2: pytest + test-presence (node-ID gate) ─────────────────────────────────
# Exit-0 alone is a weak signal: a migration can drop/rename a test or turn it
# into a skip and still exit 0. So we collect each test's outcome by node-ID and
# compare the multiset of *leaf* test names (last `::` component) against the
# pre-migration baseline — robust to class<->function changes, catches drops,
# renames, and new skips. "0 tests silently dropped" becomes a provable claim.

_OUTCOME_RE = re.compile(r"^(\S+\.py::\S+?)\s+(PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)\b")


def _leaf(node_id: str) -> str:
    return node_id.split("::")[-1]


def _parse_outcomes(text: str) -> list[tuple[str, str]]:
    out = []
    for line in text.splitlines():
        m = _OUTCOME_RE.match(line.strip())
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def collect_outcomes(sb: Sandbox, repo_dir: str, rel_path: str, timeout: int = 180) -> dict:
    """Run one file verbosely and bucket its tests' leaf names by outcome."""
    r = sb.exec(f"python3 -m pytest -p no:cacheprovider -v --no-header {_q(rel_path)}",
                timeout=timeout, cwd=repo_dir)
    raw = r.stdout + ("\n" + r.stderr if r.stderr else "")
    passed, skipped, failed = [], [], []
    for nid, outcome in _parse_outcomes(raw):
        if outcome in ("PASSED", "XPASS"):
            passed.append(_leaf(nid))
        elif outcome == "SKIPPED":
            skipped.append(_leaf(nid))
        elif outcome in ("FAILED", "ERROR"):
            failed.append(_leaf(nid))
    return {"passed": passed, "skipped": skipped, "failed": failed,
            "returncode": r.returncode, "raw": tail(raw)}


def collect_outcomes_all(sb: Sandbox, repo_dir: str, timeout: int = 600) -> tuple[dict, int, int, int, str]:
    """One whole-suite verbose run -> per-file {passed, skipped} baselines + totals.
    Doubles as the green-baseline check (no failures, some passes)."""
    r = sb.exec("python3 -m pytest -p no:cacheprovider -v --no-header", timeout=timeout, cwd=repo_dir)
    raw = r.stdout + ("\n" + r.stderr if r.stderr else "")
    per_file: dict[str, dict] = {}
    np = ns = nf = 0
    for nid, outcome in _parse_outcomes(raw):
        f = nid.split("::")[0]
        d = per_file.setdefault(f, {"passed": [], "skipped": []})
        if outcome in ("PASSED", "XPASS"):
            d["passed"].append(_leaf(nid)); np += 1
        elif outcome == "SKIPPED":
            d["skipped"].append(_leaf(nid)); ns += 1
        elif outcome in ("FAILED", "ERROR"):
            nf += 1
    return per_file, np, ns, nf, tail(raw)


def pass_check(sb: Sandbox, repo_dir: str, rel_path: str, baseline: dict | None) -> tuple[bool, str]:
    """G2/G4 test gate: the file must pass AND keep every baseline test present and
    not-newly-skipped."""
    oc = collect_outcomes(sb, repo_dir, rel_path)

    # Zero-test helper module: a file with NO tests of its own at baseline (e.g.
    # oauthlib's test_utils.py — pure helpers imported by other test files). It
    # can never "pass tests" because it has none, so it only needs to convert and
    # stay importable. But a migration that BREAKS its import must still fail,
    # since dependent test files import it. pytest exit 5 = clean "no tests ran";
    # exit 2/other = a collection/import error broke it.
    if baseline is not None and not baseline.get("passed") and not baseline.get("skipped"):
        if oc["failed"]:
            return False, "helper module unexpectedly has failing tests:\n" + oc["raw"]
        if oc["returncode"] in (0, 5):
            return True, None
        return False, ("helper module no longer imports/collects cleanly (dependents "
                       "rely on it):\n" + oc["raw"])

    if oc["failed"]:
        return False, "pytest failures:\n" + oc["raw"]
    if not oc["passed"] and oc["returncode"] not in (0,):
        return False, "no tests collected / collection error:\n" + oc["raw"]
    if baseline:
        base = Counter(baseline.get("passed", []))
        cand = Counter(oc["passed"])
        missing = base - cand
        new_skips = sorted(set(oc["skipped"]) & set(base.elements()))
        msgs = []
        if missing:
            msgs.append("tests dropped/renamed (gone from collected+passing): "
                        + ", ".join(sorted(missing.elements())))
        if new_skips:
            msgs.append("tests newly skipped (were passing at baseline): " + ", ".join(new_skips))
        if msgs:
            return False, ("COVERAGE LOSS — " + "; ".join(msgs)
                           + ".\nEvery original test must stay present and passing; "
                           "do not drop, rename, or skip any test.")
    return True, None


# Invoke ruff (and pytest) as a module: the console script isn't on the box's
# PATH, but `python3 -m ruff` is always reachable wherever ruff is pip-installed.
RUFF = "python3 -m ruff"


# ── G3: ruff autofix (free) ───────────────────────────────────────────────────

def ruff_autofix(sb: Sandbox, repo_dir: str, rel_path: str) -> None:
    sb.exec(f"{RUFF} check --fix {_q(rel_path)}", cwd=repo_dir)
    sb.exec(f"{RUFF} format {_q(rel_path)}", cwd=repo_dir)


# ── G4: ruff clean check ──────────────────────────────────────────────────────

def ruff_check(sb: Sandbox, repo_dir: str, rel_path: str) -> tuple[bool, str]:
    r = sb.exec(f"{RUFF} check {_q(rel_path)}", cwd=repo_dir)
    return r.returncode == 0, tail(r.stdout + ("\n" + r.stderr if r.stderr else ""))


# ── the machine ───────────────────────────────────────────────────────────────

def run_gates(sb: Sandbox, repo_dir: str, rel_path: str, from_gate: str,
              baseline: dict | None = None) -> GateResult:
    """Run gates in order starting at `from_gate`. Returns the first failing gate
    as the new stage, or DONE if all clear. `baseline` is the file's pre-migration
    {passed, skipped} test sets (for the node-ID presence check folded into G2/G4)."""
    stage = from_gate

    if stage == config.CONVERT:
        source = sb.read(_join(repo_dir, rel_path))
        violations = detect_unittest(source)
        if violations:
            return GateResult(config.CONVERT, "; ".join(violations[:8]), "G1")
        stage = config.PASS

    if stage == config.PASS:
        # G2 now means: tests pass AND none dropped/renamed/newly-skipped.
        ok, out = pass_check(sb, repo_dir, rel_path, baseline)
        if not ok:
            return GateResult(config.PASS, out, "G2")
        stage = config.LINT

    if stage == config.LINT:
        # G3 autofix is free and idempotent — always run it on the way into G4.
        ruff_autofix(sb, repo_dir, rel_path)
        lint_ok, lint_out = ruff_check(sb, repo_dir, rel_path)
        # a lint fix must not break a test OR drop one — same presence check.
        test_ok, test_out = pass_check(sb, repo_dir, rel_path, baseline)
        if lint_ok and test_ok:
            return GateResult(config.DONE, None, None)
        if not test_ok:
            return GateResult(config.LINT, "lint fix broke tests/coverage:\n" + test_out, "G4")
        return GateResult(config.LINT, lint_out, "G4")

    return GateResult(config.DONE, None, None)


# ── helpers ───────────────────────────────────────────────────────────────────

def measure_coverage(sb: Sandbox, repo_dir: str, source_pkg: str,
                     test_dir: str = "tests") -> dict | None:
    """Final stat (not a gate): line/branch coverage of the source package under
    the BEFORE (pristine) vs AFTER (migrated) test suite. Identical coverage is
    the proof a migration is faithful — no test lost its teeth.

    Measures AFTER on the current (migrated) tree, reverts the tests to pristine
    via git to measure BEFORE, then restores the migrated files so the box is left
    as it was.
    """
    cr = "python3 -m coverage"
    sb.exec("python3 -m pip install -q coverage", timeout=180, cwd=repo_dir)

    def report_for() -> dict:
        sb.exec(f"{cr} run --source={source_pkg} -m pytest -q", timeout=300, cwd=repo_dir)
        return _parse_total(sb.exec(f"{cr} report", cwd=repo_dir).stdout)

    # AFTER (current migrated tree)
    after = report_for()

    # snapshot migrated tests, revert to pristine for BEFORE
    listing = sb.exec(f"find {test_dir} -name '*.py'", cwd=repo_dir).stdout
    rels = [ln.strip() for ln in listing.splitlines() if ln.strip()]
    saved = {}
    for rel in rels:
        try:
            saved[rel] = sb.read(_join(repo_dir, rel))
        except Exception:
            pass
    sb.exec(f"git checkout -- {test_dir}", cwd=repo_dir)
    before = report_for()
    # restore migrated tree
    for rel, content in saved.items():
        sb.write(_join(repo_dir, rel), content)

    if not before or not after:
        return None
    return {"source": source_pkg, "before": before, "after": after,
            "regressed": (after["cover_pct"] is not None and before["cover_pct"] is not None
                          and after["cover_pct"] < before["cover_pct"])}


def _parse_total(report_text: str) -> dict | None:
    for line in report_text.splitlines():
        if line.strip().startswith("TOTAL"):
            parts = line.split()
            pct = next((p for p in reversed(parts) if p.endswith("%")), None)
            nums = [int(p) for p in parts[1:] if p.isdigit()]
            return {"raw": line.strip(),
                    "cover": pct,
                    "cover_pct": int(pct.rstrip("%")) if pct else None,
                    "stmts": nums[0] if nums else None,
                    "miss": nums[1] if len(nums) > 1 else None}
    return None


def tail(text: str, n: int = config.ERROR_TAIL_LINES) -> str:
    lines = text.strip().splitlines()
    return "\n".join(lines[-n:])


def _join(repo_dir: str, rel_path: str) -> str:
    return repo_dir.rstrip("/") + "/" + rel_path.lstrip("/")
