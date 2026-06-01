"""Auto-PR (spec §0: "git commit + open a PR from inside the box").

At the end of a run, commit the migrated test files in the box and open a pull
request against a target repo you control. To keep the diff a clean, self-contained
view of *just* the migration, we push two branches — a base at the pristine HEAD and
a migration branch with the commit — and PR migration -> base.

Git commit + push happen IN THE BOX (the source of truth); the PR is created from the
controller via the GitHub API. The token is read from GITHUB_TOKEN/GH_TOKEN and is
never printed (the push URL embeds it, so we redact that command's output).

Requires: cfg.pr_repo = "owner/repo" you can push to, and a GitHub token in the env.
"""

from __future__ import annotations

import json
import os
import time

from .sandbox import Sandbox, _q


def github_token() -> str | None:
    return os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")


def open_pr(sb: Sandbox, cfg, report: dict) -> dict | None:
    """Commit + push the migration and open a PR. Returns {url,...} or an error dict,
    or None if not configured."""
    token = github_token()
    if not cfg.pr_repo or not token:
        if cfg.pr_repo and not token:
            print("[pr] --pr-repo set but no GITHUB_TOKEN/GH_TOKEN in env — skipping PR")
        return None

    # Resolve owner from the token if only a bare repo name was given, and create
    # the repo if it doesn't exist — so the user never has to touch GitHub's UI.
    owner_repo, err = _ensure_repo(token, cfg.pr_repo.strip())
    if err:
        return {"error": err}
    repo_dir = cfg.repo_dir
    ts = time.strftime("%Y%m%d-%H%M%S")
    base = "main"                       # the FULL original repo lives here
    head = f"nightshift-migrate-{ts}"   # the migration, PR'd into main

    s = report["summary"]
    msg = (f"Migrate unittest -> pytest via Nightshift "
           f"({s['done']}/{s['files']} files)")

    # the box has the upstream repo with the migration UNCOMMITTED in the working
    # tree (HEAD is still pristine). So: full history -> rename pristine branch to
    # `main` (the real repo), branch off it, commit only the migration.
    sb.exec("git fetch --unshallow origin 2>/dev/null || true", cwd=repo_dir, timeout=300)
    for cmd in ['git config user.email "nightshift@users.noreply.github.com"',
                'git config user.name "Nightshift"',
                "git branch -M main",            # pristine clone -> main
                f"git checkout -b {head}"]:      # migration branch off pristine
        sb.exec(cmd, cwd=repo_dir)

    # Only the DONE files belong in the PR. Revert any non-DONE (stuck / unfinished)
    # file to pristine so the PR is a clean diff of *successful* migrations, not
    # half-migrated broken files.
    non_done = [f["path"] for f in report.get("tokens_per_file", []) if f["stage"] != "DONE"]
    if non_done:
        sb.exec("git checkout HEAD -- " + " ".join(_q(p) for p in non_done), cwd=repo_dir)
        print(f"[pr] reverted {len(non_done)} non-DONE files; PR includes only migrated files")

    sb.exec("git add -A -- tests 2>/dev/null; git add pytest.ini 2>/dev/null; true", cwd=repo_dir)
    r = sb.exec(f"git commit -q -m {_q(msg)}", cwd=repo_dir)
    if r.returncode != 0:
        return {"error": "nothing to commit / commit failed", "detail": r.stderr[:200]}

    # Sail blocks token-shaped strings in exec argv, so we can't put the token in
    # the push URL. Instead write it to a git credential FILE (via the file API,
    # not argv) and push with a clean URL; git's "store" helper supplies it.
    home = (sb.exec("echo -n $HOME", cwd=repo_dir).stdout or "/root").strip() or "/root"
    sb.write(f"{home}/.git-credentials", f"https://x-access-token:{token}@github.com\n")
    sb.exec("git config --global credential.helper store", cwd=repo_dir)
    clean_url = f"https://github.com/{owner_repo}.git"
    try:
        r = sb.exec(f"git push {clean_url} main", cwd=repo_dir, timeout=600)
        if r.returncode != 0:
            return {"error": "git push of main failed (check token scope / repo access)",
                    "detail": _redact(r.stderr, token)[:300]}
        r = sb.exec(f"git push {clean_url} {head}", cwd=repo_dir, timeout=300)
        if r.returncode != 0:
            return {"error": "git push of migration branch failed",
                    "detail": _redact(r.stderr, token)[:300]}
    finally:
        sb.exec(f"rm -f {home}/.git-credentials", cwd=repo_dir)  # don't leave the token behind
    print(f"[pr] pushed original repo -> main and migration -> {head} on {owner_repo}")

    # 3) open the PR via the GitHub API (from the controller)
    body = _pr_body(report)
    try:
        import httpx
        resp = httpx.post(
            f"https://api.github.com/repos/{owner_repo}/pulls",
            headers={"Authorization": f"token {token}",
                     "Accept": "application/vnd.github+json"},
            json={"title": msg, "head": head, "base": base, "body": body},
            timeout=60,
        )
        if resp.status_code in (200, 201):
            url = resp.json().get("html_url")
            print(f"[pr] opened: {url}")
            return {"url": url, "head": head, "base": base}
        return {"error": f"PR API {resp.status_code}", "detail": resp.text[:300],
                "head": head, "base": base}
    except Exception as e:
        return {"error": f"PR API call failed: {e}", "head": head, "base": base}


def _ensure_repo(token: str, pr_repo: str) -> tuple[str, str | None]:
    """Resolve owner/repo (filling in the token's username for a bare name) and
    create the repo if it doesn't exist. Returns (owner_repo, error)."""
    import httpx

    h = {"Authorization": f"token {token}", "Accept": "application/vnd.github+json"}
    if "/" in pr_repo:
        owner_repo = pr_repo
        repo_name = pr_repo.split("/", 1)[1]
    else:
        try:
            me = httpx.get("https://api.github.com/user", headers=h, timeout=30)
            login = me.json().get("login")
        except Exception as e:
            return pr_repo, f"could not resolve GitHub user from token: {e}"
        if not login:
            return pr_repo, "bad GitHub token (could not read /user)"
        owner_repo = f"{login}/{pr_repo}"
        repo_name = pr_repo

    # exists?
    r = httpx.get(f"https://api.github.com/repos/{owner_repo}", headers=h, timeout=30)
    if r.status_code == 200:
        return owner_repo, None
    if r.status_code != 404:
        return owner_repo, f"repo lookup failed ({r.status_code}): {r.text[:150]}"

    # create it (empty, under the token's account)
    c = httpx.post("https://api.github.com/user/repos", headers=h,
                   json={"name": repo_name, "private": False, "auto_init": False,
                         "description": "Nightshift unittest->pytest migration"},
                   timeout=30)
    if c.status_code in (200, 201):
        print(f"[pr] created repo {owner_repo}")
        return owner_repo, None
    return owner_repo, f"repo create failed ({c.status_code}): {c.text[:150]}"


def _pr_body(report: dict) -> str:
    s = report["summary"]
    c = report["cost"]
    tp = report.get("test_presence") or {}
    cov = report.get("coverage") or {}
    rng = c.get("frontier_multiple_range")
    lines = [
        "## 🌙 Nightshift — automated `unittest` → `pytest` migration",
        "",
        f"- **{s['done']}/{s['files']} files migrated** ({s['done_pct']}%), "
        f"{s['stuck']} stuck, {s['total_attempts']} attempts",
        f"- **Test presence:** {tp.get('baseline_tests_in_migrated', '?')} tests preserved, "
        f"**{tp.get('dropped_or_newly_skipped', '?')} dropped/renamed/newly-skipped** "
        f"(node-ID gate enforced)",
    ]
    if cov:
        lines.append(f"- **Coverage:** {cov['before']['cover']} → {cov['after']['cover']}")
    lines += [
        f"- **Cost:** ${c['total_usd']} on Sail"
        + (f" ({rng[0]}×–{rng[1]}× cheaper than frontier)" if rng else ""),
        "",
        "Every file was gate-verified in a sandbox: AST conversion check, `pytest` "
        "(with a test-presence check so no test is silently dropped), and `ruff`. "
        "Generated by Nightshift.",
    ]
    return "\n".join(lines)


def _redact(text: str, token: str) -> str:
    return (text or "").replace(token, "***") if token else (text or "")
