"""Context escalation ladder (spec §5) — the engine.

When a file fails we widen the context graph rather than stop. Tier rises with
stage-attempts. This module resolves the repo import graph by AST, finds sibling
tests, selects already-migrated DONE files as live few-shots, and assembles a
tiered FileContext under a token budget.

  tier 0  test + module-under-test + rules + few-shots
  tier 1  + last failing version + truncated error + sibling tests in same dir
  tier 2  + depth-1 imports (BFS depth 2 from the test)
  tier 3  + DONE examples from the same package + conftest/fixtures
  tier 4  + depth-2 transitive imports (BFS depth 3)
  tier 5+ widen further; the model escalation happens in queue (ORCH at tier 5)
"""

from __future__ import annotations

import ast
import os
import posixpath
from dataclasses import dataclass, field

from . import config


@dataclass
class CodeBlock:
    path: str
    source: str
    distance: int = 0  # graph distance from the test file, for budget trimming


@dataclass
class FileContext:
    rel_path: str
    tier: int
    test_source: str
    module_under_test: list[CodeBlock] = field(default_factory=list)
    imports: list[CodeBlock] = field(default_factory=list)        # tier>=2
    siblings: list[CodeBlock] = field(default_factory=list)       # tier>=1
    done_examples: list[CodeBlock] = field(default_factory=list)  # tier>=3
    fixtures: list[CodeBlock] = field(default_factory=list)       # tier>=3 (conftest)
    last_error: str | None = None                                 # tier>=1


class RepoIndex:
    """A snapshot of every .py file in the repo, for offline import resolution."""

    def __init__(self, repo_dir: str, rel_paths: list[str]):
        self.repo_dir = repo_dir
        self.files = set(rel_paths)

    @classmethod
    def build(cls, sb, repo_dir: str) -> "RepoIndex":
        r = sb.exec("find . -name '*.py' -not -path './.git/*'", cwd=repo_dir)
        rels = [ln[2:] if ln.startswith("./") else ln
                for ln in r.stdout.splitlines() if ln.strip()]
        return cls(repo_dir, rels)

    def resolve_module(self, mod: str) -> str | None:
        base = mod.replace(".", "/")
        for cand in (base + ".py", base + "/__init__.py"):
            if cand in self.files:
                return cand
        return None

    def repo_imports_of(self, source: str, rel_path: str) -> list[str]:
        """Repo-relative files directly imported by `source`."""
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []
        pkg_parts = posixpath.dirname(rel_path).split("/") if "/" in rel_path else []
        names: set[str] = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for a in n.names:
                    names.add(a.name)
            elif isinstance(n, ast.ImportFrom):
                if n.level and n.level > 0:
                    base = pkg_parts[: len(pkg_parts) - (n.level - 1)] if pkg_parts else []
                    mod = ".".join([p for p in base if p] + ([n.module] if n.module else []))
                else:
                    mod = n.module or ""
                if mod:
                    names.add(mod)
                    for a in n.names:
                        names.add(mod + "." + a.name)
        resolved = []
        for nm in names:
            p = self.resolve_module(nm)
            if p and p != rel_path:
                resolved.append(p)
        return sorted(set(resolved))


def _read(sb, repo_dir: str, rel: str) -> str:
    return sb.read(repo_dir.rstrip("/") + "/" + rel)


def _bfs_imports(sb, repo_dir: str, index: RepoIndex, seeds: list[str],
                 max_depth: int, skip: set[str]) -> list[CodeBlock]:
    """BFS the import graph from `seeds` out to `max_depth`, returning code blocks
    tagged with their graph distance."""
    out: list[CodeBlock] = []
    seen = set(skip)
    frontier = [(s, 1) for s in seeds if s not in seen]
    for s in seeds:
        seen.add(s)
    while frontier:
        rel, dist = frontier.pop(0)
        try:
            src = _read(sb, repo_dir, rel)
        except Exception:
            continue
        out.append(CodeBlock(rel, src, dist))
        if dist < max_depth:
            for imp in index.repo_imports_of(src, rel):
                if imp not in seen:
                    seen.add(imp)
                    frontier.append((imp, dist + 1))
    return out


def build_context(sb, repo_dir: str, index: RepoIndex, queue, rec, tier: int) -> FileContext:
    test_source = _read(sb, repo_dir, rec.path)
    ctx = FileContext(rel_path=rec.path, tier=tier, test_source=test_source)

    # tier 0: module(s) under test = direct repo imports of the test
    direct = index.repo_imports_of(test_source, rec.path)
    ctx.module_under_test = [CodeBlock(p, _safe_read(sb, repo_dir, p), 1) for p in direct]

    # tier 1: siblings in same dir + last error (the current file IS the last version)
    if tier >= 1:
        d = posixpath.dirname(rec.path)
        sibs = [p for p in index.files
                if posixpath.dirname(p) == d and p != rec.path and _looks_like_test(p)]
        ctx.siblings = [CodeBlock(p, _safe_read(sb, repo_dir, p), 1) for p in sibs[:6]]
        ctx.last_error = rec.last_error

    # tier 2 / 4: widen the import BFS
    if tier >= 2:
        depth = 2 if tier < 4 else 3
        skip = {rec.path} | {b.path for b in ctx.module_under_test}
        ctx.imports = _bfs_imports(sb, repo_dir, index, direct, depth, skip)

    # tier 3: DONE examples from the same package + conftest/fixtures
    if tier >= 3:
        pkg = rec.path.split("/")[0]
        done = [r.path for r in queue.all_records()
                if r.stage == config.DONE and r.path != rec.path and r.path.split("/")[0] == pkg]
        ctx.done_examples = [CodeBlock(p, _safe_read(sb, repo_dir, p), 0) for p in done[:3]]
        conftests = [p for p in index.files if posixpath.basename(p) in ("conftest.py",) or
                     posixpath.basename(p).endswith("_utils.py")]
        ctx.fixtures = [CodeBlock(p, _safe_read(sb, repo_dir, p), 1) for p in conftests[:3]]

    _enforce_budget(ctx, config.CONTEXT_BUDGET)
    return ctx


def _enforce_budget(ctx: FileContext, budget_tokens: int):
    """Drop the farthest-in-graph blocks first when over the token ceiling. The
    test file, error, and module-under-test are never dropped."""
    fixed = approx_tokens(ctx.test_source) + sum(approx_tokens(b.source) for b in ctx.module_under_test)
    optional: list[tuple[int, list, int]] = []
    for bucket in (ctx.imports, ctx.siblings, ctx.done_examples, ctx.fixtures):
        for i, b in enumerate(bucket):
            optional.append((b.distance, bucket, i))
    # mark survivors by distance ascending
    optional.sort(key=lambda t: t[0])
    running = fixed
    keep_ids: set[int] = set()
    for dist, bucket, i in optional:
        cost = approx_tokens(bucket[i].source)
        if running + cost <= budget_tokens:
            running += cost
            keep_ids.add(id(bucket[i]))
    for bucket in (ctx.imports, ctx.siblings, ctx.done_examples, ctx.fixtures):
        bucket[:] = [b for b in bucket if id(b) in keep_ids]


_ENC = None


def _encoder():
    """Cache a tiktoken encoder. o200k_base is the closest public match to
    gpt-oss's encoding; falls back to a chars/4 estimate if tiktoken is absent."""
    global _ENC
    if _ENC is None:
        try:
            import tiktoken
            _ENC = tiktoken.get_encoding("o200k_base")
        except Exception:
            _ENC = False
    return _ENC


def approx_tokens(text: str) -> int:
    enc = _encoder()
    if enc:
        return len(enc.encode(text))
    return max(1, len(text) // 4)


def _looks_like_test(path: str) -> bool:
    base = posixpath.basename(path)
    return base.startswith("test_") or base.startswith("Test") or base.endswith("_test.py")


def _safe_read(sb, repo_dir: str, rel: str) -> str:
    try:
        return _read(sb, repo_dir, rel)
    except Exception:
        return ""
