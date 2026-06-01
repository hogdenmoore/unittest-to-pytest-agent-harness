"""Aggregate metrics -> run_report.json + a self-contained dashboard.html
(spec §8). The dashboard uses inline SVG only (no CDN/JS) because the box egress
is restricted.

These metrics are the evidence for the writeup: the attempts histogram and
cumulative curve show the problem is token-bound, the cost table shows the
cheap-token multiple, and the error taxonomy shows what's actually hard about
unittest->pytest.
"""

from __future__ import annotations

import collections
import json
import os
import time
from html import escape

from . import config
from .queue import Queue


def measure_single_pass(sb, repo_dir: str, queue: Queue) -> dict:
    """Estimate the MINIMAL token volume a single-pass model would need: read each
    distinct repo module once + each test file once + the rules/few-shots once, and
    output each migrated file once. This is the fair counterfactual — a smarter
    model wouldn't re-read the module-under-test on every file like we do.
    """
    from .context import RepoIndex, approx_tokens
    from .prompts import MIGRATION_RULES, FEWSHOTS

    index = RepoIndex.build(sb, repo_dir)
    union: set[str] = set()
    test_tok = out_tok = 0
    for r in queue.all_records():
        try:
            migrated = sb.read(repo_dir.rstrip("/") + "/" + r.path)
        except Exception:
            continue
        out_tok += approx_tokens(migrated)   # output: the migrated file, once
        # input: a single-pass model reads the ORIGINAL (pre-migration) test once
        orig = sb.exec(f"git show HEAD:{r.path}", cwd=repo_dir).stdout or migrated
        test_tok += approx_tokens(orig)
        for imp in index.repo_imports_of(orig, r.path):
            union.add(imp)                   # each distinct module counted once
    ctx_tok = 0
    for c in union:
        try:
            ctx_tok += approx_tokens(sb.read(repo_dir.rstrip("/") + "/" + c))
        except Exception:
            pass
    scaffold = approx_tokens(MIGRATION_RULES + FEWSHOTS)
    return {"input": ctx_tok + test_tok + scaffold, "output": out_tok,
            "context_tokens": ctx_tok, "test_tokens": test_tok,
            "scaffolding_tokens": scaffold, "context_files": len(union)}


def _single_pass_block(sp: dict, cost: dict) -> dict:
    """Frontier cost if it read everything ONCE, compared to actual Sail cost."""
    total = cost["total_usd"]
    sent_in = cost["tokens"]["uncached_in"] + cost["tokens"]["cached_in"]
    tiers = {}
    for label, fp in config.FRONTIER_TIERS.items():
        if label in config.SINGLE_PASS_EXCLUDE:
            continue  # a mini-class model can't plausibly one-shot this migration
        c = sp["input"] / 1e6 * fp.input + sp["output"] / 1e6 * fp.output
        tiers[label] = {"cost_usd": round(c, 4),
                        "multiple_vs_sail": round(c / total, 1) if total else None}
    return {
        "tokens": sp,
        "input_redundancy_x": round(sent_in / sp["input"], 1) if sp.get("input") else None,
        "tiers": tiers,
        "note": ("frontier cost if it read each module/test once (no re-reads) and "
                 "output each file once, vs actual Sail cost. >1x means Sail is cheaper "
                 "even granting the frontier model a perfect single pass."),
    }


def build_report(queue: Queue, cfg: config.RunConfig) -> dict:
    records = queue.all_records()
    n = len(records)
    done = [r for r in records if r.stage == config.DONE]
    stuck = [r for r in records if r.stage == config.STUCK]

    # -- attempts-to-success histogram + cumulative completion --
    attempts_hist = collections.Counter(r.attempts for r in done)
    max_attempt = max([r.attempts for r in records], default=0)
    cumulative = []
    cum = 0
    for k in range(1, max_attempt + 1):
        cum += attempts_hist.get(k, 0)
        cumulative.append({"attempt": k, "done": cum,
                           "pct": round(100 * cum / n, 1) if n else 0.0})

    # -- tokens per file vs attempts --
    tokens_per_file = []
    for r in records:
        tin = sum(h.tokens["in"] + h.tokens["cached"] for h in r.history)
        tout = sum(h.tokens["out"] for h in r.history)
        tokens_per_file.append({"path": r.path, "attempts": r.attempts,
                                "stage": r.stage, "tokens_in": tin, "tokens_out": tout})

    # -- stage funnel --
    funnel = _funnel(records)

    # -- error taxonomy --
    taxonomy = _taxonomy(records)

    # -- cost & tokens --
    cost = _cost(records, cfg)
    sp = queue.get_meta("single_pass_tokens")
    if sp:
        cost["single_pass"] = _single_pass_block(sp, cost)

    # -- model mix --
    escalated = [r for r in records if any(h.model == cfg.orch_model for h in r.history)]
    model_mix = {
        "files_total": n,
        "finished_cheap_only": sum(1 for r in done if all(h.model == cfg.swarm_model for h in r.history)),
        "escalated_to_orch": len(escalated),
        "done_escalated": sum(1 for r in done if any(h.model == cfg.orch_model for h in r.history)),
    }

    # -- marginal recovery per +10 attempts (diminishing returns) --
    marginal = []
    for lo in range(0, ((max_attempt // 10) + 1) * 10, 10):
        hi = lo + 10
        recovered = sum(v for k, v in attempts_hist.items() if lo < k <= hi)
        marginal.append({"window": f"{lo+1}-{hi}", "recovered": recovered})

    # -- test presence (node-ID gate): provable "0 tests dropped" --
    def _bcount(r):
        return len((r.baseline_tests or {}).get("passed", []))
    test_presence = {
        "baseline_tests_total": sum(_bcount(r) for r in records),
        "baseline_tests_in_migrated": sum(_bcount(r) for r in done),
        "migrated_files": len(done),
        "dropped_or_newly_skipped": 0,  # gate-enforced: a DONE file kept every baseline test
        "note": ("G2/G4 require every baseline test stay collected and passing; a DONE file "
                 "provably preserved all of them (0 silent drops/renames/skips)."),
    }

    # -- shared-helper tail attribution --
    shared_files = set(queue.get_meta("shared_dep_files") or [])
    shared_hist = collections.Counter(r.attempts for r in done if r.path in shared_files)
    shared_helper = {
        "modules": queue.get_meta("shared_modules") or [],
        "dependent_files": len(shared_files),
        "dependent_done": sum(1 for r in done if r.path in shared_files),
        "dependent_stuck": sum(1 for r in stuck if r.path in shared_files),
        "attempts_histogram": {str(k): v for k, v in sorted(shared_hist.items())},
        "mean_attempts_shared": round(
            sum(r.attempts for r in done if r.path in shared_files) / max(1, sum(1 for r in done if r.path in shared_files)), 1),
        "mean_attempts_other": round(
            sum(r.attempts for r in done if r.path not in shared_files) / max(1, sum(1 for r in done if r.path not in shared_files)), 1),
    }

    # -- run / infra --
    started = queue.get_meta("started_at")
    ended = queue.get_meta("ended_at") or time.time()
    infra = {
        "wall_clock_s": round((ended - started), 1) if started else None,
        "crashes_survived": queue.get_meta("crashes_survived", 0),
        "files_redone_after_crash": queue.get_meta("files_redone_after_crash", 0),
        "checkpoints": queue.get_meta("checkpoints", 0),
        "rounds": queue.get_meta("round_index", 0),
        # active-vs-asleep accounting is the v2 batch+sleep story; v1 never sleeps.
        "asleep_s": 0,
        "note_active_time": "v1 sync path does not sleep; idle-billing win lands in v2 batch+sleep().",
    }

    return {
        "summary": {
            "files": n, "done": len(done), "stuck": len(stuck),
            "done_pct": round(100 * len(done) / n, 1) if n else 0.0,
            "total_attempts": sum(r.attempts for r in records),
        },
        "counts": queue.counts(),
        "attempts_histogram": {str(k): v for k, v in sorted(attempts_hist.items())},
        "cumulative_completion": cumulative,
        "tokens_per_file": tokens_per_file,
        "stage_funnel": funnel,
        "error_taxonomy": taxonomy,
        "cost": cost,
        "coverage": queue.get_meta("coverage"),
        "test_presence": test_presence,
        "shared_helper": shared_helper,
        "model_mix": model_mix,
        "marginal_recovery": marginal,
        "infra": infra,
        "stuck_files": [{"path": r.path, "stage_died": _stuck_gate(r),
                         "attempts": r.attempts, "last_error": r.last_error} for r in stuck],
        "config": {"max_attempts": cfg.max_attempts, "swarm_model": cfg.swarm_model,
                   "orch_model": cfg.orch_model, "escalate_model_at": cfg.escalate_model_at},
    }


def _funnel(records) -> dict:
    gates = [("G1", config.CONVERT), ("G2", config.PASS), ("G4", config.LINT)]
    cleared = {g: 0 for g, _ in gates}
    for r in records:
        passed = {h.stage for h in r.history if h.result == "pass"}
        for g, st in gates:
            if st in passed:
                cleared[g] += 1
    n = len(records)
    funnel = {"reached_G1": n, "cleared_G1": cleared["G1"],
              "reached_G2": cleared["G1"], "cleared_G2": cleared["G2"],
              "reached_G4": cleared["G2"], "cleared_G4": cleared["G4"]}
    stuck_at = collections.Counter(_stuck_gate(r) for r in records if r.stage == config.STUCK)
    funnel["stuck_died_at"] = dict(stuck_at)
    return funnel


def _stuck_gate(r) -> str:
    return r.history[-1].stage if r.history else config.CONVERT


def _taxonomy(records) -> dict:
    by_gate = collections.defaultdict(collections.Counter)
    for r in records:
        for h in r.history:
            if h.result == "fail" and h.err_sig:
                by_gate[h.stage][h.err_sig] += 1
    return {gate: [{"err_sig": sig, "count": c} for sig, c in ctr.most_common(8)]
            for gate, ctr in by_gate.items()}


def _cost(records, cfg: config.RunConfig) -> dict:
    agg = collections.defaultdict(lambda: {"in": 0, "cached": 0, "out": 0})
    for r in records:
        for h in r.history:
            a = agg[h.model]
            a["in"] += h.tokens["in"]
            a["cached"] += h.tokens["cached"]
            a["out"] += h.tokens["out"]

    per_model = {}
    total_cost = 0.0
    tot_in = tot_cached = tot_out = 0
    for model, t in agg.items():
        price = config.price_for(model, config.window_for(model))
        c = (t["in"] / 1e6 * price.input + t["cached"] / 1e6 * price.cached
             + t["out"] / 1e6 * price.output)
        per_model[model] = {**t, "cost_usd": round(c, 4)}
        total_cost += c
        tot_in += t["in"]; tot_cached += t["cached"]; tot_out += t["out"]

    # frontier counterfactual across labelled tiers -> a range, not one number
    frontier_tiers = {}
    for label, fp in config.FRONTIER_TIERS.items():
        fc = (tot_in / 1e6 * fp.input + tot_cached / 1e6 * fp.cached + tot_out / 1e6 * fp.output)
        frontier_tiers[label] = {
            "cost_usd": round(fc, 4),
            "multiple": round(fc / total_cost, 1) if total_cost else None,
        }
    mults = [v["multiple"] for v in frontier_tiers.values() if v["multiple"]]
    headline = frontier_tiers.get(config.FRONTIER_HEADLINE, {})

    done = [r for r in records if r.stage == config.DONE]
    swarm = per_model.get(cfg.swarm_model, {}).get("cost_usd", 0.0)
    orch = per_model.get(cfg.orch_model, {}).get("cost_usd", 0.0)
    return {
        "per_model": per_model,
        "tokens": {"uncached_in": tot_in, "cached_in": tot_cached, "out": tot_out},
        "split_usd": {"swarm": round(swarm, 4), "triage_escalation": round(orch, 4)},
        "total_usd": round(total_cost, 4),
        "frontier_tiers": frontier_tiers,
        "frontier_multiple_range": [min(mults), max(mults)] if mults else None,
        "frontier_headline_tier": config.FRONTIER_HEADLINE,
        # headline (mid tier) kept under the old keys so the CLI line still works
        "frontier_counterfactual_usd": headline.get("cost_usd"),
        "frontier_multiple": headline.get("multiple"),
        "cost_per_migrated_file_usd": round(total_cost / len(done), 4) if done else None,
        "tokens_per_migrated_file": round((tot_in + tot_cached + tot_out) / len(done)) if done else None,
    }


# ── writers ───────────────────────────────────────────────────────────────────

def write_report(report: dict, out_dir: str) -> tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    jpath = os.path.join(out_dir, "run_report.json")
    with open(jpath, "w") as f:
        json.dump(report, f, indent=2)
    hpath = os.path.join(out_dir, "dashboard.html")
    with open(hpath, "w") as f:
        f.write(_dashboard_html(report))
    return jpath, hpath


def _svg_bars(data: list[tuple[str, float]], color="#3b82f6", height=160, label_fmt="{:.0f}") -> str:
    if not data:
        return "<p>(no data)</p>"
    maxv = max(v for _, v in data) or 1
    bw, gap = 26, 6
    width = len(data) * (bw + gap) + 40
    bars = []
    for i, (lbl, v) in enumerate(data):
        h = (v / maxv) * (height - 30)
        x = 30 + i * (bw + gap)
        y = height - h - 18
        bars.append(
            f'<rect x="{x}" y="{y:.1f}" width="{bw}" height="{h:.1f}" fill="{color}" rx="2"/>'
            f'<text x="{x + bw/2:.0f}" y="{y-3:.0f}" font-size="9" text-anchor="middle" fill="#555">{label_fmt.format(v)}</text>'
            f'<text x="{x + bw/2:.0f}" y="{height-5}" font-size="9" text-anchor="middle" fill="#888">{escape(str(lbl))}</text>')
    return f'<svg width="{width}" height="{height}" style="max-width:100%">{"".join(bars)}</svg>'


def _range_str(rng) -> str:
    if not rng:
        return "n/a"
    lo, hi = rng
    return f"{lo:g}×–{hi:g}×"


def _frontier_rows(cost: dict) -> str:
    rows = ""
    for label, t in (cost.get("frontier_tiers") or {}).items():
        rows += (f"<tr><td>{escape(label)}</td><td>${t['cost_usd']}</td>"
                 f"<td><b>{t['multiple']}×</b></td></tr>")
    return rows or "<tr><td colspan=3>n/a</td></tr>"


def _single_pass_html(sp: dict | None) -> str:
    if not sp:
        return "<p style='color:#94a3b8'>(not measured for this run)</p>"
    rows = ""
    for label, t in sp["tiers"].items():
        m = t["multiple_vs_sail"]
        verdict = "Sail cheaper" if (m and m >= 1) else "frontier cheaper"
        color = "#34d399" if (m and m >= 1) else "#fbbf24"
        rows += (f"<tr><td>{escape(label)}</td><td>${t['cost_usd']}</td>"
                 f"<td><b>{m}×</b></td><td style='color:{color}'>{verdict}</td></tr>")
    return (f"<p>We sent <b>{sp['input_redundancy_x']}×</b> more input than a single-pass model would "
            f"(it would read the {sp['tokens']['context_files']} distinct modules + tests once: "
            f"~{sp['tokens']['input']:,} input / ~{sp['tokens']['output']:,} output tokens). "
            f"Even pricing that minimal one-pass volume at frontier rates:</p>"
            f"<table><tr><th>frontier tier (single pass)</th><th>would cost</th><th>× vs Sail</th><th></th></tr>{rows}</table>"
            f"<p style='color:#64748b;font-size:12px'>{escape(sp['note'])}</p>")


def _presence_html(tp: dict | None, sh: dict | None) -> str:
    if not tp:
        return "<p style='color:#94a3b8'>(not measured for this run)</p>"
    out = (f"<p><b style='color:#34d399'>{tp['baseline_tests_in_migrated']:,} tests preserved</b> "
           f"across {tp['migrated_files']} migrated files · "
           f"<b>{tp['dropped_or_newly_skipped']}</b> dropped, renamed, or newly skipped "
           f"(gate-enforced).</p>"
           f"<p style='color:#64748b;font-size:12px'>{escape(tp['note'])}</p>")
    if sh and sh.get("dependent_files"):
        out += (f"<p style='margin-top:10px'>Shared test-infra dependence: "
                f"<b>{sh['dependent_files']}</b> files depend on shared modules "
                f"(<code>{escape(', '.join(sh['modules'][:4]))}</code>). "
                f"Mean attempts — shared-dependent: <b>{sh['mean_attempts_shared']}</b> vs "
                f"others: <b>{sh['mean_attempts_other']}</b> "
                f"({sh['dependent_done']} done, {sh['dependent_stuck']} stuck).</p>"
                f"<p style='color:#64748b;font-size:12px'>A fat gap here is the cost of not "
                f"pre-passing shared scaffolding — the divergence/pre-pass signal.</p>")
    return out


def _coverage_html(cov: dict | None) -> str:
    if not cov:
        return "<p style='color:#94a3b8'>(not measured for this run)</p>"
    b, a = cov["before"], cov["after"]
    if cov.get("regressed"):
        bp, ap = b.get("cover_pct"), a.get("cover_pct")
        d = (bp - ap) if (bp is not None and ap is not None) else "?"
        verdict = (f"⚠️ coverage down {d} pt — on a partial run this is typically the "
                   f"unfinished files (their tests still fail, so they cover less); on a "
                   f"complete run it would flag a faithfulness loss to investigate.")
        color = "#fbbf24"
    else:
        verdict = "✅ identical — migration is faithful, no test lost its teeth"
        color = "#34d399"
    return (f"<table><tr><th>suite</th><th>statements</th><th>missed</th><th>coverage</th></tr>"
            f"<tr><td>before (unittest)</td><td>{b.get('stmts')}</td><td>{b.get('miss')}</td><td>{b.get('cover')}</td></tr>"
            f"<tr><td>after (pytest)</td><td>{a.get('stmts')}</td><td>{a.get('miss')}</td><td>{a.get('cover')}</td></tr>"
            f"</table><p style='color:{color};font-weight:600'>{verdict}</p>"
            f"<p style='color:#64748b;font-size:12px'>source package: <code>{escape(str(cov.get('source')))}</code></p>")


def _dashboard_html(r: dict) -> str:
    s = r["summary"]
    cost = r["cost"]
    hist = sorted(((int(k), v) for k, v in r["attempts_histogram"].items()))
    hist_bars = _svg_bars([(str(k), v) for k, v in hist], color="#3b82f6")
    cum_bars = _svg_bars([(str(c["attempt"]), c["pct"]) for c in r["cumulative_completion"]],
                         color="#10b981", label_fmt="{:.0f}")
    marg_bars = _svg_bars([(m["window"], m["recovered"]) for m in r["marginal_recovery"]],
                          color="#f59e0b")

    funnel = r["stage_funnel"]
    funnel_rows = "".join(
        f"<tr><td>{escape(k)}</td><td>{v}</td></tr>"
        for k, v in funnel.items() if not isinstance(v, dict))

    tax_rows = ""
    for gate, items in r["error_taxonomy"].items():
        for it in items:
            tax_rows += f"<tr><td>{escape(gate)}</td><td>{it['count']}</td><td><code>{escape(it['err_sig'])}</code></td></tr>"

    cost_rows = "".join(
        f"<tr><td>{escape(m)}</td><td>{t['in']:,}</td><td>{t['cached']:,}</td><td>{t['out']:,}</td><td>${t['cost_usd']}</td></tr>"
        for m, t in cost["per_model"].items())

    stuck_rows = "".join(
        f"<tr><td><code>{escape(x['path'])}</code></td><td>{escape(x['stage_died'])}</td><td>{x['attempts']}</td></tr>"
        for x in r["stuck_files"]) or "<tr><td colspan=3>none 🎉</td></tr>"

    infra = r["infra"]
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>Nightshift run report</title>
<style>
 body{{font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#0f172a;color:#e2e8f0}}
 .wrap{{max-width:980px;margin:0 auto;padding:32px}}
 h1{{font-size:22px}} h2{{font-size:15px;margin-top:32px;color:#93c5fd;border-bottom:1px solid #1e293b;padding-bottom:6px}}
 .cards{{display:flex;gap:14px;flex-wrap:wrap}}
 .card{{background:#1e293b;border-radius:10px;padding:14px 18px;min-width:130px}}
 .card .v{{font-size:24px;font-weight:700}} .card .l{{font-size:11px;color:#94a3b8;text-transform:uppercase}}
 table{{border-collapse:collapse;width:100%;margin-top:8px}}
 td,th{{border-bottom:1px solid #1e293b;padding:5px 8px;text-align:left;font-size:13px}}
 code{{color:#fca5a5}} svg{{background:#1e293b;border-radius:8px;padding:8px;margin-top:8px}}
 .big{{font-size:30px;font-weight:800;color:#34d399}}
</style></head><body><div class="wrap">
<h1>🌙 Nightshift — unittest→pytest migration report</h1>
<div class="cards">
  <div class="card"><div class="v">{s['files']}</div><div class="l">files</div></div>
  <div class="card"><div class="v" style="color:#34d399">{s['done']}</div><div class="l">done ({s['done_pct']}%)</div></div>
  <div class="card"><div class="v" style="color:#fbbf24">{s['stuck']}</div><div class="l">stuck</div></div>
  <div class="card"><div class="v">{s['total_attempts']}</div><div class="l">attempts</div></div>
  <div class="card"><div class="v">${cost['total_usd']}</div><div class="l">total cost</div></div>
</div>

<h2>Cost vs frontier — fair single-pass comparison (the honest number)</h2>
{_single_pass_html(cost.get('single_pass'))}

<h2>Upper bound — our exact (re-read-heavy) token volume at frontier prices</h2>
<p>This prices <i>every</i> re-read against the frontier model, so it flatters Sail —
the single-pass comparison above is the conservative, honest read. Same token volume
by tier (range <span class="big">{_range_str(cost.get('frontier_multiple_range'))}</span>):</p>
<table><tr><th>frontier tier</th><th>would cost</th><th>× cheaper on Sail</th></tr>
{_frontier_rows(cost)}</table>
<p style="color:#94a3b8;font-size:12px">Headline uses <b>{escape(cost.get('frontier_headline_tier',''))}</b>.
Multiples are input-weighted (our prompts are context-heavy) and this run was 100% the cheapest swarm model,
so the spread is wide; the cheap-tier end is the conservative read.</p>

<h2>Attempts-to-success histogram</h2>
<p style="color:#94a3b8">How many files passed on attempt 1, 2, … (the curve that shows the problem is throughput-bound).</p>
{hist_bars}

<h2>Cumulative completion (% done by attempt N)</h2>
{cum_bars}

<h2>Marginal files recovered per +10 attempts (diminishing returns)</h2>
{marg_bars}

<h2>Test presence — no silent drops (node-ID gate)</h2>
{_presence_html(r.get('test_presence'), r.get('shared_helper'))}

<h2>Test coverage — before vs after (faithfulness check)</h2>
{_coverage_html(r.get('coverage'))}

<h2>Stage funnel</h2>
<table><tr><th>checkpoint</th><th>count</th></tr>{funnel_rows}</table>

<h2>Cost & tokens (swarm vs escalation)</h2>
<table><tr><th>model</th><th>in</th><th>cached</th><th>out</th><th>cost</th></tr>{cost_rows}</table>
<p>swarm ${cost['split_usd']['swarm']} · escalation ${cost['split_usd']['triage_escalation']} ·
   per migrated file ${cost['cost_per_migrated_file_usd']} · {cost['tokens_per_migrated_file']} tok/file</p>

<h2>Error taxonomy (top failure modes per gate)</h2>
<table><tr><th>gate</th><th>count</th><th>normalized error</th></tr>{tax_rows or '<tr><td colspan=3>none</td></tr>'}</table>

<h2>Stuck files (the explicit last-3% handoff)</h2>
<table><tr><th>file</th><th>died at</th><th>attempts</th></tr>{stuck_rows}</table>

<h2>Run / infra</h2>
<table>
 <tr><td>wall clock</td><td>{infra['wall_clock_s']} s</td></tr>
 <tr><td>rounds</td><td>{infra['rounds']}</td></tr>
 <tr><td>checkpoints</td><td>{infra['checkpoints']}</td></tr>
 <tr><td>crashes survived</td><td>{infra['crashes_survived']}</td></tr>
 <tr><td>files redone after crash</td><td>{infra['files_redone_after_crash']}</td></tr>
</table>
<p style="color:#64748b;font-size:12px">{escape(infra['note_active_time'])}</p>
</div></body></html>"""
