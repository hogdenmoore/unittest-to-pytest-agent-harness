"""Sandbox abstraction: the box where the repo lives and every gate executes.

The controller is pure orchestration — it never runs tests locally. All execution
(pytest, ruff) and all file I/O on the repo go through a Sandbox. Two backends:

  * SailSandbox  — wraps sail.Sailbox (the real overnight target).
  * LocalSandbox — subprocess + a local working tree, so the whole harness
                   (gates, loop, checkpoint/resume) can run and be verified
                   offline without burning Sail credits. checkpoint() snapshots
                   the tree so a crash-resume can be demoed locally too.

Both honour the same tiny protocol so loop.py / validate.py / context.py depend
only on the interface.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    returncode: int


@runtime_checkable
class Sandbox(Protocol):
    sailbox_id: str

    def exec(self, cmd: str, timeout: int = 120, cwd: str | None = None) -> ExecResult: ...
    def read(self, path: str) -> str: ...
    def write(self, path: str, content: str) -> None: ...
    def exists(self, path: str) -> bool: ...
    def checkpoint(self) -> None: ...
    def sleep(self) -> None: ...
    def resume(self) -> None: ...
    def terminate(self) -> None: ...


# ── Sail backend ──────────────────────────────────────────────────────────────

class SailSandbox:
    """Thin wrapper over sail.Sailbox. Signatures match docs.sailresearch.com/sailboxes."""

    def __init__(self, sb):  # sb: sail.Sailbox
        self._sb = sb

    # -- lifecycle / construction --
    @classmethod
    def create(cls, *, app_name: str, image, name: str, cpu: int = 2,
               memory_mib: int = 2048, disk_gib: int = 8,
               ingress_ports: list[int] | None = None) -> "SailSandbox":
        import sail

        app = sail.App.find(name=app_name, mint_if_missing=True)
        kwargs = dict(app=app, image=image, name=name, cpu=cpu,
                      memory_mib=memory_mib, disk_gib=disk_gib)
        if ingress_ports:
            kwargs["ingress_ports"] = ingress_ports
        return cls(sail.Sailbox.create(**kwargs))

    @classmethod
    def connect(cls, sailbox_id: str) -> "SailSandbox":
        import sail

        return cls(sail.Sailbox.connect(sailbox_id))

    @property
    def sailbox_id(self) -> str:  # type: ignore[override]
        return self._sb.sailbox_id

    def exec(self, cmd: str, timeout: int = 120, cwd: str | None = None) -> ExecResult:
        handle = self._sb.exec(cmd, timeout=timeout, cwd=cwd) if cwd else self._sb.exec(cmd, timeout=timeout)
        r = handle.wait()
        return ExecResult(stdout=_to_str(r.stdout), stderr=_to_str(r.stderr), returncode=r.returncode)

    def read(self, path: str) -> str:
        # sail.Sailbox.read returns bytes; the rest of the harness works in str.
        return _to_str(self._sb.read(path))

    def write(self, path: str, content: str) -> None:
        self._sb.write(path, content)

    def exists(self, path: str) -> bool:
        return self.exec(f"test -e {_q(path)}").returncode == 0

    def checkpoint(self) -> None:
        self._sb.checkpoint()

    def sleep(self) -> None:
        self._sb.sleep()

    def resume(self) -> None:
        self._sb.resume()

    def terminate(self) -> None:
        self._sb.terminate()


# ── Local backend (offline dev / verification) ────────────────────────────────

class LocalSandbox:
    """Filesystem + subprocess stand-in for a Sailbox.

    Box paths are rooted under `root`: an in-box path like /repo/foo.py maps to
    {root}/repo/foo.py. checkpoint() copies the tree into a snapshot so a
    later connect() resumes exactly where it left off — enough to demo the
    kill -9 + resume story without the cloud.
    """

    def __init__(self, root: str, sailbox_id: str):
        self.root = os.path.abspath(root)
        self._sailbox_id = sailbox_id
        os.makedirs(self.root, exist_ok=True)

    @property
    def sailbox_id(self) -> str:  # type: ignore[override]
        return self._sailbox_id

    # snapshot lives next to the working tree
    @property
    def _snapshot_dir(self) -> str:
        return self.root + ".checkpoint"

    @classmethod
    def create(cls, base_dir: str = ".ns_local", sailbox_id: str | None = None) -> "LocalSandbox":
        sid = sailbox_id or f"local_{int(time.time())}"
        return cls(os.path.join(base_dir, sid), sailbox_id=sid)

    @classmethod
    def connect(cls, sailbox_id: str, base_dir: str = ".ns_local") -> "LocalSandbox":
        sb = cls(os.path.join(base_dir, sailbox_id), sailbox_id=sailbox_id)
        # Restore from the last checkpoint, mirroring Sailbox.connect resuming a snapshot.
        snap = sb._snapshot_dir
        if os.path.isdir(snap):
            if os.path.isdir(sb.root):
                shutil.rmtree(sb.root)
            shutil.copytree(snap, sb.root)
        return sb

    # Box paths are absolute ("/repo", "/state/..."); a real Sailbox stores them
    # at those paths, while LocalSandbox stores them under `root`. So we translate
    # box-absolute roots both in file I/O (_abs) and inside exec command strings.
    BOX_ROOTS = ("/repo", "/state")

    def _abs(self, path: str) -> str:
        return os.path.join(self.root, path.lstrip("/"))

    def _translate_cmd(self, cmd: str) -> str:
        for r in self.BOX_ROOTS:
            cmd = re.sub(re.escape(r) + r"(?=$|[/\s'\"])", self._abs(r), cmd)
        return cmd

    def exec(self, cmd: str, timeout: int = 120, cwd: str | None = None) -> ExecResult:
        wd = self._abs(cwd) if cwd else self.root
        os.makedirs(wd, exist_ok=True)
        cmd = self._translate_cmd(cmd)
        try:
            p = subprocess.run(
                cmd, shell=True, cwd=wd, timeout=timeout,
                capture_output=True, text=True,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )
            return ExecResult(stdout=p.stdout, stderr=p.stderr, returncode=p.returncode)
        except subprocess.TimeoutExpired as e:
            out = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")
            err = e.stderr.decode() if isinstance(e.stderr, bytes) else (e.stderr or "")
            return ExecResult(stdout=out, stderr=err + "\n[timeout]", returncode=124)

    def read(self, path: str) -> str:
        with open(self._abs(path), "r", encoding="utf-8") as f:
            return f.read()

    def write(self, path: str, content: str) -> None:
        ap = self._abs(path)
        os.makedirs(os.path.dirname(ap), exist_ok=True)
        with open(ap, "w", encoding="utf-8") as f:
            f.write(content)

    def exists(self, path: str) -> bool:
        return os.path.exists(self._abs(path))

    def checkpoint(self) -> None:
        snap = self._snapshot_dir
        tmp = snap + ".tmp"
        if os.path.isdir(tmp):
            shutil.rmtree(tmp)
        shutil.copytree(self.root, tmp)
        if os.path.isdir(snap):
            shutil.rmtree(snap)
        os.replace(tmp, snap)

    def sleep(self) -> None:  # no-op locally
        pass

    def resume(self) -> None:  # no-op locally
        pass

    def terminate(self) -> None:
        for d in (self.root, self._snapshot_dir):
            if os.path.isdir(d):
                shutil.rmtree(d)


def _to_str(data) -> str:
    if isinstance(data, (bytes, bytearray)):
        return data.decode("utf-8", "replace")
    return data or ""


def _q(s: str) -> str:
    """Minimal shell-quote for paths."""
    return "'" + s.replace("'", "'\\''") + "'"


def atomic_write(sb: Sandbox, path: str, content: str) -> None:
    """Crash-safe write: temp file + rename, so a crash mid-write never corrupts
    a source file (spec §6)."""
    tmp = path + ".ns.tmp"
    sb.write(tmp, content)
    res = sb.exec(f"mv {_q(tmp)} {_q(path)}")
    if res.returncode != 0:
        raise RuntimeError(f"atomic_write failed for {path}: {res.stderr}")
