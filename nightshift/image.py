"""Custom Sail image + repo bootstrap (spec §0, §12).

The seed repo lives in the box and is the single source of truth. We bake git +
python + pytest + ruff + the cloned repo into a custom Image so every run and
crash-recovery starts from a warm snapshot, and checkpoint() right after the
green baseline is confirmed.

bootstrap()/green_baseline() are backend-agnostic (shell over a Sandbox), so the
LocalSandbox offline path reuses them.
"""

from __future__ import annotations

from . import config
from .sandbox import Sandbox, _q

# parsedatetime files are named TestFoo.py (CamelCase) with class TestFoo, so
# pytest needs widened collection patterns (spec §0).
PYTEST_INI = """\
[pytest]
python_files = Test*.py test_*.py *_test.py
python_classes = Test* test*
python_functions = test*
addopts = -p no:cacheprovider
"""


def build_sail_image(repo_url: str | None = None, pip_extras: list[str] | None = None):
    """Build the custom debian_arm64 image with deps + repo baked in.

    Called from run.py on the Sail backend. Returns a sail.Image; the caller
    creates a Sailbox from it and then checkpoints after the green baseline.
    `pip_extras` are runtime deps the target's tests need (e.g. cryptography,
    pyjwt, blinker for oauthlib) — bake them in so the baseline is real.
    """
    import sail

    repo = repo_url or config.SEED_REPO_URL
    extras = list(pip_extras or [])
    img = (
        sail.Image.debian_arm64
        .apt_install("git", "python3", "python3-pip", "python3-venv")
        .pip_install("pytest", "ruff", *extras)
        .run_commands(
            "mkdir -p /state",
            f"git clone --depth 1 {repo} {config.REPO_DIR}",
            # editable install makes the package importable (no-op if no setup.py)
            f"cd {config.REPO_DIR} && python3 -m pip install -e . || true",
        )
    )
    return img


def install_extras(sb: Sandbox, pip_extras: list[str] | None) -> None:
    """Idempotent: ensure the target's runtime test-deps are present (no-op if the
    image already baked them; the real install for the local backend)."""
    if not pip_extras:
        return
    sb.exec("python3 -m pip install -q " + " ".join(_q(e) for e in pip_extras), timeout=600)


def clone_repo(sb: Sandbox, repo_url: str, repo_dir: str) -> None:
    """Idempotent clone. On the Sail backend the image already cloned it (no-op);
    on the local backend this does the actual clone."""
    sb.exec("mkdir -p /state")
    if sb.exists(repo_dir.rstrip("/") + "/.git"):
        return
    r = sb.exec(f"git clone --depth 1 {_q(repo_url)} {_q(repo_dir)}", timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"git clone failed: {r.stderr}")


def ensure_pytest_config(sb: Sandbox, repo_dir: str) -> None:
    """Only write the CamelCase collection config if the repo actually has
    `TestFoo.py`-style files (parsedatetime). Repos with standard `test_*.py`
    naming (oauthlib) use default discovery — writing a custom pytest.ini there
    could fight the repo's own config, so we leave it alone."""
    r = sb.exec("find . -name 'Test*.py' -not -path './.git/*' | head -1", cwd=repo_dir)
    if r.stdout.strip():
        sb.write(repo_dir.rstrip("/") + "/pytest.ini", PYTEST_INI)


def green_baseline(sb: Sandbox, repo_dir: str, timeout: int = 300) -> tuple[bool, str]:
    """Run the full suite once. The pre-migration suite already passes under
    pytest (pytest runs unittest.TestCase natively); establishing this green
    baseline first is the contract — the agent removes the unittest style while
    keeping it green."""
    r = sb.exec("python3 -m pytest -q", timeout=timeout, cwd=repo_dir)
    out = (r.stdout + "\n" + r.stderr).strip()
    summary = "\n".join(out.splitlines()[-15:])
    return r.returncode == 0, summary
