"""Durability demo (spec §6, §12): prove a controller crash resumes with zero rework.

Two phases in two *separate* OS processes so the first really dies (os._exit, no
cleanup, like kill -9):

  phase1 — setup + run ONE round, checkpoint, record the DONE set, then hard-exit.
  phase2 — a fresh process: Sailbox.connect(id) -> restore queue from the box ->
           assert every file DONE before the crash is still DONE and never gets
           another attempt -> finish the run.

Run:  python -m tools.crash_resume_demo
"""

import os
import subprocess
import sys

from nightshift import config, loop
from nightshift.queue import Queue
from nightshift.sandbox import LocalSandbox
from nightshift.worker import MockModel

BOX_ID = "crashdemo"
DB = "out_crash/queue.db"


def _cfg():
    os.makedirs("out_crash", exist_ok=True)
    return config.RunConfig(backend="local", model_backend="mock",
                            max_attempts=6, out_dir="out_crash")


def phase1():
    cfg = _cfg()
    sb = LocalSandbox.create(sailbox_id=BOX_ID)
    queue = Queue(DB)
    loop.setup(cfg, sb, queue)

    active = queue.active_records()
    loop.generate_round(cfg, sb, MockModel(), queue,
                        __import__("nightshift.context", fromlist=["RepoIndex"]).RepoIndex.build(sb, cfg.repo_dir),
                        active)
    queue.snapshot_to_box(sb)
    sb.checkpoint()
    done = sorted(r.path for r in queue.all_records() if r.stage == config.DONE)
    print(f"[phase1] after 1 round: {queue.counts()}")
    print(f"[phase1] DONE before crash: {len(done)} files")
    with open("out_crash/done_before.txt", "w") as f:
        f.write("\n".join(done))
    print("[phase1] simulating kill -9 (os._exit, no cleanup) ...")
    os._exit(137)


def phase2():
    cfg = _cfg()
    # brand-new process state: reconnect to the box and restore from its snapshot
    sb = LocalSandbox.connect(BOX_ID)
    queue = Queue(DB + ".resumed")  # a fresh DB; state must come from the box snapshot
    loop.resume(cfg, sb, queue)

    done_before = set(open("out_crash/done_before.txt").read().split("\n")) - {""}
    attempts_before = {r.path: r.attempts for r in queue.all_records()}

    loop.run(cfg, sb, MockModel(), queue)

    # invariant: no file that was DONE before the crash got another attempt
    redone = [p for p in done_before
              if queue.get(p).attempts != attempts_before.get(p)]
    still_done = all(queue.get(p).stage == config.DONE for p in done_before)
    print(f"[phase2] final: {queue.counts()}")
    print(f"[phase2] crashes_survived = {queue.get_meta('crashes_survived')}")
    print(f"[phase2] DONE-before-crash all still DONE: {still_done}")
    print(f"[phase2] files_redone_after_crash = {len(redone)}  (must be 0)")
    queue.set_meta("files_redone_after_crash", len(redone))
    assert still_done and not redone, "REGRESSION: crash caused rework!"
    print("\n✅ zero-rework resume verified")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_phase1":
        phase1()
    elif len(sys.argv) > 1 and sys.argv[1] == "_phase2":
        phase2()
    else:
        # orchestrate the two real processes
        import shutil
        shutil.rmtree("out_crash", ignore_errors=True)
        shutil.rmtree(".ns_local/" + BOX_ID, ignore_errors=True)
        shutil.rmtree(".ns_local/" + BOX_ID + ".checkpoint", ignore_errors=True)
        env = dict(os.environ)
        print("=== launching phase 1 (will hard-crash) ===")
        subprocess.run([sys.executable, "-m", "tools.crash_resume_demo", "_phase1"], env=env)
        print("\n=== launching phase 2 (fresh process, resume) ===")
        r = subprocess.run([sys.executable, "-m", "tools.crash_resume_demo", "_phase2"], env=env)
        sys.exit(r.returncode)
