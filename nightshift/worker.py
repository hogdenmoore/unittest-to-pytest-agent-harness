"""Generation layer: build the request for a (file, stage, tier, model), call the
model, parse the candidate file out of the result.

Two model backends:
  * SailModel — the Responses API (background + poll, the v1 "no webhook" path),
    with the X-SailboxId header so the box can auto-sleep during inference.
  * MockModel — a deterministic AST-based unittest->pytest rewriter, so the gate
    machine and loop can be verified offline. It is intentionally imperfect: the
    hard tail it can't fully rewrite exercises the STUCK / escalation paths for
    real.
"""

from __future__ import annotations

import ast
import re
import time
from dataclasses import dataclass
from typing import Protocol

from . import config


@dataclass
class Usage:
    input: int = 0
    cached: int = 0
    output: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(self.input + other.input, self.cached + other.cached, self.output + other.output)


@dataclass
class Generation:
    text: str          # the candidate file content (fences already stripped)
    usage: Usage
    model: str


class Model(Protocol):
    def complete(self, prompt: str, model: str, sailbox_id: str | None = None) -> Generation: ...


# ── Sail Responses API backend ────────────────────────────────────────────────

class SailModel:
    """Calls Sail's OpenAI-compatible Responses API. v1 uses background=True +
    polling (no inbound webhook needed behind NAT, per spec §0)."""

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 use_autosleep: bool = False, poll_interval: float = 2.0,
                 timeout_s: float = 1200.0):
        from openai import OpenAI

        self.client = OpenAI(
            base_url=base_url or config.SAIL_BASE_URL,
            api_key=api_key or config.sail_api_key(),
        )
        self.use_autosleep = use_autosleep
        self.poll_interval = poll_interval
        self.timeout_s = timeout_s

    def complete(self, prompt: str, model: str, sailbox_id: str | None = None) -> Generation:
        # X-SailboxId tells Sail to sleep the box during inference (idle billing win).
        # Off by default in the v1 sync path so the box stays responsive for the
        # gate run that immediately follows; the big win is the v2 batch+sleep path.
        headers = {}
        if self.use_autosleep and sailbox_id:
            headers["X-SailboxId"] = sailbox_id

        resp = self.client.responses.create(
            model=model,
            input=prompt,
            # gpt-oss is a reasoning model: the budget covers reasoning + the file,
            # so keep it generous or output_text comes back empty.
            max_output_tokens=16384,
            background=True,
            # no explicit completion_window: background/async requests only allow
            # standard/flex, which gpt-oss doesn't offer — let the API default.
            extra_headers=headers or None,
        )
        deadline = time.time() + self.timeout_s
        while getattr(resp, "status", None) in ("queued", "in_progress", "pending", "running"):
            if time.time() > deadline:
                raise TimeoutError(f"response {resp.id} did not complete within {self.timeout_s}s")
            time.sleep(self.poll_interval)
            resp = self.client.responses.retrieve(resp.id)

        if getattr(resp, "status", None) not in ("completed", None):
            raise RuntimeError(f"response {resp.id} ended status={resp.status}")

        text = _extract_output_text(resp)
        return Generation(text=strip_code_fences(text), usage=_extract_usage(resp), model=model)


def _extract_output_text(resp) -> str:
    text = getattr(resp, "output_text", None)
    if text:
        return text
    # Fall back to walking the structured output array.
    out = getattr(resp, "output", None)
    if isinstance(out, str):
        return out
    chunks = []
    for item in out or []:
        for block in getattr(item, "content", None) or (item.get("content") if isinstance(item, dict) else []) or []:
            t = getattr(block, "text", None) or (block.get("text") if isinstance(block, dict) else None)
            if t:
                chunks.append(t)
    return "".join(chunks)


def _extract_usage(resp) -> Usage:
    u = getattr(resp, "usage", None)
    if u is None:
        return Usage()

    def g(obj, *names, default=0):
        for n in names:
            v = getattr(obj, n, None)
            if v is None and isinstance(obj, dict):
                v = obj.get(n)
            if v is not None:
                return v
        return default

    inp = g(u, "input_tokens", "prompt_tokens")
    out = g(u, "output_tokens", "completion_tokens")
    details = g(u, "input_tokens_details", default=None)
    cached = g(details, "cached_tokens", default=0) if details is not None else 0
    return Usage(input=int(inp) - int(cached), cached=int(cached), output=int(out))


# ── Mock backend (offline verification) ───────────────────────────────────────

class MockModel:
    """Deterministic unittest->pytest rewriter via AST. No network, no cost.

    Returns a fully-rewritten file each call (ignores tier — the real swarm uses
    tier). Files whose constructs it can't safely rewrite come back still
    containing unittest patterns, so they churn and eventually go STUCK, giving a
    realistic attempts histogram with a genuine tail.
    """

    # crude token estimate so the offline report has plausible token columns
    def complete(self, prompt: str, model: str, sailbox_id: str | None = None) -> Generation:
        src = _extract_target_source(prompt)
        try:
            new = migrate_unittest_to_pytest(src)
        except Exception:
            new = src  # leave unchanged -> gate keeps failing -> exercises the tail
        usage = Usage(input=len(prompt) // 4, cached=0, output=len(new) // 4)
        return Generation(text=new, usage=usage, model=model)


def _extract_target_source(prompt: str) -> str:
    """Pull the file-under-migration out of the assembled prompt. prompts.py wraps
    it in a labelled fence; fall back to the first python fence."""
    m = re.search(r"<<<FILE_TO_MIGRATE>>>\n(.*?)\n<<<END_FILE>>>", prompt, re.DOTALL)
    if m:
        return m.group(1)
    return strip_code_fences(prompt)


# ── Batch API backend (v2: parallel generation + box sleeps during the window) ──

@dataclass
class BatchItem:
    custom_id: str   # API-safe id (lowercase alnum/-/_, <=64); maps back to a file
    prompt: str
    model: str


class SailBatchModel:
    """Sail's Batch API. One batch == one round's worth of requests, generated in
    parallel. Split into submit/wait/fetch so the loop can sleep() the box during
    the (laptop-polled) window and resume() it only to apply results.

    POST /v1/batches  {endpoint:"/v1/responses", requests:[{custom_id, params}]}
    GET  /v1/batches/{id}             -> {request_status: {cid: {status}}}
    GET  /v1/batches/{id}/{custom_id} -> a Response object (with usage)
    """

    TERMINAL = {"COMPLETED", "FAILED", "CANCELLED"}

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 poll_interval: float = 10.0, timeout_s: float = 3600.0,
                 max_output_tokens: int = 16384):
        import httpx

        self.base_url = base_url or config.SAIL_BASE_URL
        key = api_key or config.sail_api_key()
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self.http = httpx.Client(timeout=120.0)
        self.poll_interval = poll_interval
        self.timeout_s = timeout_s
        self.max_output_tokens = max_output_tokens

    def submit(self, items: list[BatchItem], label: str = "nightshift-round") -> str:
        # NOTE: do NOT set metadata.completion_window here. Batch only accepts
        # standard/flex, but gpt-oss only offers priority/asap — the sets don't
        # overlap, so any explicit window 400s the whole batch. Sending none lets
        # the API pick its batch default (which works). stats.py prices these at
        # SWARM_WINDOW/ORCH_WINDOW as a documented estimate.
        reqs = [{"custom_id": it.custom_id,
                 "params": {"model": it.model, "input": it.prompt,
                            "max_output_tokens": self.max_output_tokens}}
                for it in items]
        r = self.http.post(f"{self.base_url}/batches", headers=self.headers,
                           json={"endpoint": "/v1/responses", "requests": reqs, "label": label})
        r.raise_for_status()
        return r.json()["id"]

    def wait(self, batch_id: str) -> None:
        deadline = time.time() + self.timeout_s
        while True:
            s = self.http.get(f"{self.base_url}/batches/{batch_id}", headers=self.headers)
            s.raise_for_status()
            rs = s.json().get("request_status", {})
            if rs and all(v.get("status") in self.TERMINAL for v in rs.values()):
                return
            if time.time() > deadline:
                raise TimeoutError(f"batch {batch_id} did not finish within {self.timeout_s}s")
            time.sleep(self.poll_interval)

    def fetch(self, batch_id: str, items: list[BatchItem]) -> dict[str, Generation]:
        out: dict[str, Generation] = {}
        for it in items:
            r = self.http.get(f"{self.base_url}/batches/{batch_id}/{it.custom_id}",
                              headers=self.headers)
            if r.status_code != 200:
                continue  # missing/failed result -> loop treats as no-candidate
            d = r.json()
            if d.get("status") not in ("completed", None):
                continue
            out[it.custom_id] = Generation(strip_code_fences(_text_from_result(d)),
                                           _usage_from_result(d), it.model)
        return out


class MockBatchModel:
    """Offline batch stand-in: maps the deterministic MockModel over the items, so
    the batch loop (sleep/resume, custom_id mapping, apply) can be verified without
    Sail."""

    def __init__(self):
        self._m = MockModel()
        self._pending: dict[str, list[BatchItem]] = {}

    def submit(self, items: list[BatchItem], label: str = "nightshift-round") -> str:
        bid = f"mockbatch-{len(self._pending)}"
        self._pending[bid] = items
        return bid

    def wait(self, batch_id: str) -> None:
        return

    def fetch(self, batch_id: str, items: list[BatchItem]) -> dict[str, Generation]:
        return {it.custom_id: self._m.complete(it.prompt, it.model) for it in items}


def _text_from_result(d: dict) -> str:
    if isinstance(d.get("output_text"), str):
        return d["output_text"]
    out = d.get("output")
    if isinstance(out, str):
        return out
    chunks = []
    for item in out or []:
        for block in (item.get("content") if isinstance(item, dict) else None) or []:
            if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                chunks.append(block.get("text", ""))
    return "".join(chunks)


def _usage_from_result(d: dict) -> Usage:
    u = d.get("usage") or {}
    inp = u.get("input_tokens", u.get("prompt_tokens", 0)) or 0
    out = u.get("output_tokens", u.get("completion_tokens", 0)) or 0
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0
    return Usage(input=int(inp) - int(cached), cached=int(cached), output=int(out))


# ── shared helpers ────────────────────────────────────────────────────────────

def strip_code_fences(text: str) -> str:
    """Return the content of the last fenced code block, or the text unchanged."""
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", text, re.DOTALL)
    if blocks:
        return blocks[-1].rstrip() + "\n"
    return text


# ── the AST rewriter used by MockModel ────────────────────────────────────────

_ASSERT_BINOP = {
    "assertEqual": ast.Eq, "assertNotEqual": ast.NotEq,
    "assertIs": ast.Is, "assertIsNot": ast.IsNot,
    "assertIn": ast.In, "assertNotIn": ast.NotIn,
    "assertGreater": ast.Gt, "assertGreaterEqual": ast.GtE,
    "assertLess": ast.Lt, "assertLessEqual": ast.LtE,
}
_ASSERT_UNARY_TRUE = {"assertTrue", "assert_"}
_ASSERT_UNARY_FALSE = {"assertFalse"}
_ASSERT_IS_NONE = {"assertIsNone"}
_ASSERT_IS_NOT_NONE = {"assertIsNotNone"}
_METHOD_RENAMES = {"setUp": "setup_method", "tearDown": "teardown_method",
                   "setUpClass": "setup_class", "tearDownClass": "teardown_class"}


def _is_self_assert(node: ast.AST):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
            and isinstance(node.func.value, ast.Name) and node.func.value.id == "self":
        return node.func.attr
    return None


class _Rewriter(ast.NodeTransformer):
    def __init__(self):
        self.needs_pytest = False

    def visit_ClassDef(self, node: ast.ClassDef):
        node.bases = [b for b in node.bases if not _is_testcase_base(b)]
        self.generic_visit(node)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef):
        if node.name in _METHOD_RENAMES:
            node.name = _METHOD_RENAMES[node.name]
            node.decorator_list = [d for d in node.decorator_list if not _is_classmethod(d)]
        self.generic_visit(node)
        return node

    def visit_Import(self, node: ast.Import):
        node.names = [n for n in node.names if n.name != "unittest"]
        return node if node.names else None

    def visit_ImportFrom(self, node: ast.ImportFrom):
        if node.module == "unittest":
            return None
        return node

    def visit_With(self, node: ast.With):
        for item in node.items:
            attr = _is_self_assert(item.context_expr)
            if attr in ("assertRaises", "assertRaisesRegex", "assertWarns"):
                fn = "raises" if attr.startswith("assertRaises") else "warns"
                item.context_expr = ast.Call(
                    func=ast.Attribute(value=ast.Name(id="pytest", ctx=ast.Load()),
                                       attr=fn, ctx=ast.Load()),
                    args=item.context_expr.args, keywords=item.context_expr.keywords)
                self.needs_pytest = True
        self.generic_visit(node)
        return node

    def visit_Expr(self, node: ast.Expr):
        attr = _is_self_assert(node.value)
        if attr is None:
            return node
        call: ast.Call = node.value
        args = call.args
        msg = None
        rewritten = self._assert_from(attr, args)
        if rewritten is None:
            return node  # leave unknown asserts; gate will catch -> tail
        test, msg = rewritten
        return ast.copy_location(ast.Assert(test=test, msg=msg), node)

    def _assert_from(self, attr, args):
        # returns (test_expr, msg_expr|None) or None if we don't handle it
        if attr in _ASSERT_BINOP and len(args) >= 2:
            test = ast.Compare(left=args[0], ops=[_ASSERT_BINOP[attr]()], comparators=[args[1]])
            return test, (args[2] if len(args) > 2 else None)
        if attr in _ASSERT_UNARY_TRUE and len(args) >= 1:
            return args[0], (args[1] if len(args) > 1 else None)
        if attr in _ASSERT_UNARY_FALSE and len(args) >= 1:
            return ast.UnaryOp(op=ast.Not(), operand=args[0]), (args[1] if len(args) > 1 else None)
        if attr in _ASSERT_IS_NONE and len(args) >= 1:
            return ast.Compare(left=args[0], ops=[ast.Is()], comparators=[ast.Constant(value=None)]), None
        if attr in _ASSERT_IS_NOT_NONE and len(args) >= 1:
            return ast.Compare(left=args[0], ops=[ast.IsNot()], comparators=[ast.Constant(value=None)]), None
        return None


def _is_testcase_base(b: ast.AST) -> bool:
    if isinstance(b, ast.Attribute) and b.attr == "TestCase":
        return True
    if isinstance(b, ast.Name) and b.id == "TestCase":
        return True
    return False


def _is_classmethod(d: ast.AST) -> bool:
    return isinstance(d, ast.Name) and d.id == "classmethod"


def migrate_unittest_to_pytest(source: str) -> str:
    tree = ast.parse(source)
    rw = _Rewriter()
    tree = rw.visit(tree)
    ast.fix_missing_locations(tree)

    # drop `if __name__ == '__main__': unittest.main()` blocks
    new_body = []
    for stmt in tree.body:
        if _is_unittest_main_guard(stmt):
            continue
        new_body.append(stmt)
    tree.body = new_body

    if rw.needs_pytest and not _imports_pytest(tree):
        tree.body.insert(0, ast.Import(names=[ast.alias(name="pytest", asname=None)]))
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) + "\n"


def _imports_pytest(tree: ast.Module) -> bool:
    for s in tree.body:
        if isinstance(s, ast.Import) and any(a.name == "pytest" for a in s.names):
            return True
    return False


def _is_unittest_main_guard(stmt: ast.AST) -> bool:
    if not isinstance(stmt, ast.If):
        return False
    src = ast.dump(stmt)
    return "'__main__'" in src.replace('"', "'") and "unittest" in src and "main" in src
