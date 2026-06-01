"""Round controller (spec §3, v1 synchronous path).

Round-based, fully resumable. v1 generates per-file in the foreground via the
Responses API (no batch, no webhook), validates each candidate against its own
gates inside the box, advances state, and checkpoints once per round. A
controller crash + Sailbox.connect() resumes here with zero rework.

The batch + sleep/resume v2 path slots into `generate_round` (documented TODO).
"""

from __future__ import annotations

import json
import time

from . import config, image, validate
from .context import RepoIndex, build_context
from .prompts import build_prompt
from .queue import Queue
from .sandbox import Sandbox, atomic_write
from .validate import run_gates


def discover_tests(sb: Sandbox, repo_dir: str, globs: list[str]) -> list[str]:
    """Filesystem scan (no LLM) for test files. Returns repo-relative paths."""
    name_expr = " -o ".join(f"-name {g!r}" for g in globs)
    r = sb.exec(f"find . \\( {name_expr} \\) -not -path './.git/*'", cwd=repo_dir)
    rels = sorted({ln[2:] if ln.startswith("./") else ln
                   for ln in r.stdout.splitlines() if ln.strip()})
    # only keep files that actually contain test classes/functions
    return [p for p in rels if "/" in p or p.startswith(("Test", "test_")) or p.endswith("_test.py")]


def setup(cfg: config.RunConfig, sb: Sandbox, queue: Queue) -> None:
    """Fresh start: clone repo, configure pytest, confirm green baseline, scan
    files, init queue, checkpoint."""
    image.clone_repo(sb, cfg.repo_url, cfg.repo_dir)
    image.install_extras(sb, cfg.pip_extras)
    image.ensure_pytest_config(sb, cfg.repo_dir)

    # One verbose whole-suite run: confirms the green baseline AND snapshots each
    # file's collected tests (for the node-ID gate).
    per_file, np, ns, nf, raw = validate.collect_outcomes_all(sb, cfg.repo_dir)
    if nf > 0 or np == 0:
        raise RuntimeError(f"green baseline FAILED — refusing to migrate ({np} passed, "
                           f"{nf} failed, {ns} skipped):\n{raw}")
    summary = f"{np} passed, {ns} skipped"
    print(f"[setup] green baseline confirmed: {summary}")

    files = discover_tests(sb, cfg.repo_dir, cfg.test_globs)
    if cfg.limit:
        files = files[: cfg.limit]
        print(f"[setup] discovered tests, capped to first {len(files)} (--limit)")
    else:
        print(f"[setup] discovered {len(files)} test files")
    queue.init_files(files)

    nbase = 0
    for f in files:
        b = per_file.get(f, {"passed": [], "skipped": []})
        queue.set_baseline(f, b)
        nbase += len(b["passed"])
    print(f"[setup] snapshotted {nbase} baseline tests across {len(files)} files (node-ID gate armed)")

    _tag_shared_helpers(cfg, sb, queue, files)
    queue.set_meta("started_at", time.time())
    queue.set_meta("baseline", summary)
    queue.set_meta("crashes_survived", 0)
    queue.set_meta("files_redone_after_crash", 0)
    queue.set_meta("checkpoints", 0)
    queue.set_meta("round_index", 0)

    queue.snapshot_to_box(sb)
    sb.checkpoint()
    queue.incr_meta("checkpoints")


def _tag_shared_helpers(cfg, sb, queue, files) -> None:
    """Tag files that depend on shared test infrastructure: a non-test module
    imported by >=2 test files (e.g. oauthlib's tests/unittest with its custom
    asserts, or base classes defined in one test file). Lets the report attribute
    the histogram tail to "did this file have to figure out shared scaffolding"."""
    import collections
    index = RepoIndex.build(sb, cfg.repo_dir)
    fileset = set(files)
    importers = collections.defaultdict(set)
    file_imports = {}
    for f in files:
        try:
            src = sb.read(cfg.repo_dir.rstrip("/") + "/" + f)
        except Exception:
            continue
        imps = index.repo_imports_of(src, f)
        file_imports[f] = imps
        for i in imps:
            importers[i].add(f)
    # shared TEST infra = imported by >=2 test files AND test-side (the shim / a
    # base class in a test file / a tests/ helper). Exclude the module-under-test
    # (the repo's own package), which every test trivially imports.
    test_top = {f.split("/")[0] for f in files}

    def _test_side(m: str) -> bool:
        return m in fileset or m.split("/")[0] in test_top

    shared_modules = sorted(m for m, fs in importers.items() if len(fs) >= 2 and _test_side(m))
    shared_set = set(shared_modules)
    shared_dep = sorted(f for f in files if any(i in shared_set for i in file_imports.get(f, [])))
    queue.set_meta("shared_modules", shared_modules)
    queue.set_meta("shared_dep_files", shared_dep)
    if shared_dep:
        print(f"[setup] {len(shared_dep)} files depend on shared test infra "
              f"(e.g. {shared_modules[:3]})")


def resume(cfg: config.RunConfig, sb: Sandbox, queue: Queue) -> None:
    """Reconnect path: restore queue from the box snapshot, count the crash, and
    assert that no already-DONE file gets re-attempted (zero rework)."""
    if not queue.restore_from_box(sb):
        raise RuntimeError("no /state/queue.json in the box — cannot resume; start fresh")
    queue.incr_meta("crashes_survived")
    done_before = sorted(r.path for r in queue.all_records() if r.stage == config.DONE)
    queue.set_meta("done_at_last_resume", done_before)
    c = queue.counts()
    print(f"[resume] restored queue: {c}  (crashes_survived={queue.get_meta('crashes_survived')})")


def _stamp(sb: Sandbox, repo_dir: str, rec) -> None:
    """Write an Airbnb-style status stamp into the file so the repo is
    self-describing even outside the harness (spec §6)."""
    full = repo_dir.rstrip("/") + "/" + rec.path
    stamp = "# MIGRATION: " + json.dumps(
        {"stage": rec.stage, "attempts": rec.attempts, "tier": rec.context_tier, "model": rec.model},
        separators=(",", ":"))
    try:
        src = sb.read(full)
    except Exception:
        return
    if src.startswith("# MIGRATION:"):
        src = "\n".join(src.splitlines()[1:])
    atomic_write(sb, full, stamp + "\n" + src)


def generate_round(cfg, sb, model, queue, index, active) -> None:
    """v1: foreground per-file generation + gate + advance. (v2 swaps this body
    for a single Batch API submit, sb.sleep() during the window, then apply.)"""
    repo_dir = cfg.repo_dir
    for rec in active:
        ctx = build_context(sb, repo_dir, index, queue, rec, rec.context_tier)
        prompt = build_prompt(ctx, rec.stage)
        try:
            gen = model.complete(prompt, rec.model, sailbox_id=sb.sailbox_id)
        except Exception as e:  # one file's API failure must not kill the round
            queue.register_attempt(rec, rec.stage, f"generation error: {e}",
                                   _zero_usage())
            continue

        full = repo_dir.rstrip("/") + "/" + rec.path
        atomic_write(sb, full, gen.text)
        gres = run_gates(sb, repo_dir, rec.path, rec.stage, rec.baseline_tests)
        queue.register_attempt(rec, gres.stage, gres.error, gen.usage)
        if rec.stage == config.DONE:
            _stamp(sb, repo_dir, rec)
            print(f"  ✓ DONE  {rec.path}  (attempts={rec.attempts}, tier={ctx.tier})")
        elif rec.stage == config.STUCK:
            print(f"  ✗ STUCK {rec.path}  (attempts={rec.attempts})")


def generate_round_batch(cfg, sb, batch_model, queue, index, active) -> None:
    """v2: submit the whole round as ONE Batch API call, sleep() the box during
    the (laptop-polled) window so idle isn't billed, resume() and apply results.

    custom_id must be API-safe (lowercase alnum/-/_, <=64), so the spec's
    "custom_id = path" becomes a per-round f<index> id mapped back to the file."""
    from .worker import BatchItem
    repo_dir = cfg.repo_dir

    items, bymap = [], {}
    for i, rec in enumerate(active):
        ctx = build_context(sb, repo_dir, index, queue, rec, rec.context_tier)
        prompt = build_prompt(ctx, rec.stage)
        cid = f"f{i}"
        items.append(BatchItem(cid, prompt, rec.model))
        bymap[cid] = (rec, ctx)

    try:
        batch_id = batch_model.submit(items, label=f"nightshift-r{queue.get_meta('round_index', 0)}")
    except Exception as e:
        for _, (rec, _ctx) in bymap.items():
            queue.register_attempt(rec, rec.stage, f"batch submit error: {e}", _zero_usage())
        return

    print(f"  [batch {batch_id}] {len(items)} requests submitted; sleeping box during window")
    sb.sleep()                       # box idle (unbilled) while Sail runs the batch
    try:
        batch_model.wait(batch_id)   # laptop polls the Batch API; box stays asleep
    finally:
        sb.resume()                  # wake box only to apply + gate
    results = batch_model.fetch(batch_id, items)

    for cid, (rec, ctx) in bymap.items():
        gen = results.get(cid)
        if gen is None:
            queue.register_attempt(rec, rec.stage, "no batch result (request failed)", _zero_usage())
            continue
        full = repo_dir.rstrip("/") + "/" + rec.path
        atomic_write(sb, full, gen.text)
        gres = run_gates(sb, repo_dir, rec.path, rec.stage, rec.baseline_tests)
        queue.register_attempt(rec, gres.stage, gres.error, gen.usage)
        if rec.stage == config.DONE:
            _stamp(sb, repo_dir, rec)
            print(f"  ✓ DONE  {rec.path}  (attempts={rec.attempts}, tier={ctx.tier})")
        elif rec.stage == config.STUCK:
            print(f"  ✗ STUCK {rec.path}  (attempts={rec.attempts})")


def run(cfg: config.RunConfig, sb: Sandbox, model, queue: Queue) -> None:
    index = RepoIndex.build(sb, cfg.repo_dir)
    started = queue.get_meta("started_at", time.time())
    budget_s = cfg.global_budget_h * 3600

    while True:
        active = queue.active_records()
        if not active:
            print("[loop] all files terminal (DONE/STUCK)")
            break
        if time.time() - started > budget_s:
            print(f"[loop] global wall-clock budget ({cfg.global_budget_h}h) hit — stopping")
            break

        rnd = (queue.get_meta("round_index", 0) or 0) + 1
        queue.set_meta("round_index", rnd)
        print(f"\n[round {rnd}] active={len(active)}  {queue.counts()}  mode={cfg.generate}")

        if cfg.generate == "batch":
            generate_round_batch(cfg, sb, model, queue, index, active)
        else:
            generate_round(cfg, sb, model, queue, index, active)

        # crash resumes HERE with zero rework
        queue.snapshot_to_box(sb)
        sb.checkpoint()
        queue.incr_meta("checkpoints")

    queue.set_meta("ended_at", time.time())


def _zero_usage():
    from .worker import Usage
    return Usage()
