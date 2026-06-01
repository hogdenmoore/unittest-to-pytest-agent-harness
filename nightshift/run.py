"""CLI entrypoint (spec §9).

Usage:
  # Cloud (real Sail): build image, create box, migrate, report
  python -m nightshift.run run

  # Resume after a controller crash (the durability demo)
  python -m nightshift.run resume <sailbox_id>

  # Offline verification: LocalSandbox + MockModel, no Sail credits, no key
  python -m nightshift.run run --backend local --model mock

  # Just (re)generate the report from an existing queue db
  python -m nightshift.run report
"""

from __future__ import annotations

import argparse
import os
import sys

from . import config, image, loop, stats
from .queue import Queue
from .sandbox import LocalSandbox, SailSandbox

APP_NAME = "nightshift"
BOX_NAME = "nightshift-1"


def _make_model(cfg: config.RunConfig):
    if cfg.generate == "batch":
        if cfg.model_backend == "mock":
            from .worker import MockBatchModel
            return MockBatchModel()
        from .worker import SailBatchModel
        return SailBatchModel()
    if cfg.model_backend == "mock":
        from .worker import MockModel
        return MockModel()
    from .worker import SailModel
    return SailModel()


def _local_db_path(cfg: config.RunConfig, sailbox_id: str) -> str:
    os.makedirs(cfg.out_dir, exist_ok=True)
    return os.path.join(cfg.out_dir, f"queue_{sailbox_id}.db")


def _create_sandbox(cfg: config.RunConfig):
    if cfg.backend == "local":
        sb = LocalSandbox.create()
        return sb
    img = image.build_sail_image(repo_url=cfg.repo_url, pip_extras=cfg.pip_extras)
    return SailSandbox.create(app_name=APP_NAME, image=img, name=BOX_NAME,
                              cpu=2, memory_mib=2048, disk_gib=8)


def _connect_sandbox(cfg: config.RunConfig, sailbox_id: str):
    if cfg.backend == "local":
        return LocalSandbox.connect(sailbox_id)
    return SailSandbox.connect(sailbox_id)


def cmd_run(cfg: config.RunConfig):
    sb = _create_sandbox(cfg)
    print(f"[run] sandbox {sb.sailbox_id}  (backend={cfg.backend}, model={cfg.model_backend})")
    print(f"[run] RESUME TOKEN: python -m nightshift.run resume {sb.sailbox_id} "
          f"--backend {cfg.backend} --model {cfg.model_backend}")
    queue = Queue(_local_db_path(cfg, sb.sailbox_id))
    model = _make_model(cfg)

    loop.setup(cfg, sb, queue)
    loop.run(cfg, sb, model, queue)
    _measure_coverage(cfg, sb, queue)
    _measure_single_pass(cfg, sb, queue)
    report = _emit(cfg, queue, sb.sailbox_id)
    _open_pr(cfg, sb, report)


def cmd_resume(cfg: config.RunConfig, sailbox_id: str):
    sb = _connect_sandbox(cfg, sailbox_id)
    print(f"[resume] reconnected to {sb.sailbox_id}")
    queue = Queue(_local_db_path(cfg, sailbox_id))
    model = _make_model(cfg)

    loop.resume(cfg, sb, queue)
    loop.run(cfg, sb, model, queue)
    _measure_coverage(cfg, sb, queue)
    _measure_single_pass(cfg, sb, queue)
    report = _emit(cfg, queue, sailbox_id)
    _open_pr(cfg, sb, report)


def cmd_report(cfg: config.RunConfig, sailbox_id: str):
    queue = Queue(_local_db_path(cfg, sailbox_id))
    _emit(cfg, queue, sailbox_id)


def _measure_coverage(cfg: config.RunConfig, sb, queue: Queue):
    """Final faithfulness stat: before/after coverage of the source package."""
    from .validate import measure_coverage
    # derive the source package from the repo URL (e.g. .../oauthlib -> "oauthlib"),
    # not a hardcoded seed name, so coverage measures the right package per repo.
    source_pkg = cfg.repo_url.rstrip("/").split("/")[-1]
    if source_pkg.endswith(".git"):
        source_pkg = source_pkg[:-4]
    try:
        cov = measure_coverage(sb, cfg.repo_dir, source_pkg)
        if cov:
            queue.set_meta("coverage", cov)
            b, a = cov["before"]["cover"], cov["after"]["cover"]
            print(f"[coverage] before={b} after={a} "
                  f"({'REGRESSED' if cov['regressed'] else 'no regression'})")
    except Exception as e:
        print(f"[coverage] skipped: {e}")


def _measure_single_pass(cfg: config.RunConfig, sb, queue: Queue):
    """Final fair-comparison stat: minimal single-pass token volume (read once)."""
    try:
        sp = stats.measure_single_pass(sb, cfg.repo_dir, queue)
        queue.set_meta("single_pass_tokens", sp)
        print(f"[single-pass] read-once input ≈ {sp['input']:,} tok "
              f"({sp['context_files']} distinct modules)")
    except Exception as e:
        print(f"[single-pass] skipped: {e}")


def _open_pr(cfg: config.RunConfig, sb, report: dict):
    """Auto-PR at run end (if --pr-repo + a GitHub token are configured)."""
    if not cfg.pr_repo:
        return
    from . import pr
    result = pr.open_pr(sb, cfg, report)
    if result and result.get("url"):
        print(f"[pr] ✓ pull request opened: {result['url']}")
    elif result and result.get("error"):
        print(f"[pr] ✗ {result['error']}: {result.get('detail', '')}")


def _emit(cfg: config.RunConfig, queue: Queue, sailbox_id: str):
    report = stats.build_report(queue, cfg)
    jpath, hpath = stats.write_report(report, cfg.out_dir)
    s = report["summary"]
    print(f"\n[report] {s['done']}/{s['files']} done ({s['done_pct']}%), "
          f"{s['stuck']} stuck, {s['total_attempts']} attempts")
    cst = report["cost"]
    rng = cst.get("frontier_multiple_range")
    rng_s = f"{rng[0]:g}×–{rng[1]:g}×" if rng else "n/a"
    print(f"[report] cost ${cst['total_usd']} — vs frontier {rng_s} cheaper "
          f"(headline {cst['frontier_multiple']}× vs {cst['frontier_headline_tier']})")
    print(f"[report] wrote {jpath}\n[report] wrote {hpath}")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(prog="nightshift")
    p.add_argument("command", choices=["run", "resume", "report"])
    p.add_argument("sailbox_id", nargs="?", help="for resume/report")
    p.add_argument("--backend", choices=["sail", "local"], default="sail")
    p.add_argument("--model", choices=["sail", "mock"], default="sail", dest="model_backend")
    p.add_argument("--max-attempts", type=int, default=config.MAX_ATTEMPTS)
    p.add_argument("--budget-h", type=float, default=config.GLOBAL_BUDGET_H)
    p.add_argument("--limit", type=int, default=None, help="cap number of files (smoke test)")
    p.add_argument("--generate", choices=["serial", "batch"], default="serial",
                   help="serial = v1 foreground responses; batch = v2 Batch API + sleep/resume")
    p.add_argument("--repo-url", default=config.SEED_REPO_URL,
                   help="target repo to clone + migrate (default: parsedatetime)")
    p.add_argument("--pip-extras", default="",
                   help="comma-separated runtime test-deps to install (e.g. cryptography,pyjwt,blinker)")
    p.add_argument("--pr-repo", default=None,
                   help="owner/repo you control: open a PR of the migration at run end "
                        "(needs GITHUB_TOKEN). Targets your repo, never the upstream project.")
    p.add_argument("--out", default="out")
    args = p.parse_args(argv)

    extras = [e.strip() for e in args.pip_extras.split(",") if e.strip()]
    cfg = config.RunConfig(backend=args.backend, model_backend=args.model_backend,
                           max_attempts=args.max_attempts, global_budget_h=args.budget_h,
                           limit=args.limit, out_dir=args.out, generate=args.generate,
                           repo_url=args.repo_url, pip_extras=extras, pr_repo=args.pr_repo)
    # let CLI override the module-level constant the queue reads
    config.MAX_ATTEMPTS = args.max_attempts

    if args.command == "run":
        cmd_run(cfg)
    elif args.command == "resume":
        if not args.sailbox_id:
            p.error("resume requires a sailbox_id")
        cmd_resume(cfg, args.sailbox_id)
    elif args.command == "report":
        if not args.sailbox_id:
            p.error("report requires a sailbox_id")
        cmd_report(cfg, args.sailbox_id)


if __name__ == "__main__":
    sys.exit(main())
