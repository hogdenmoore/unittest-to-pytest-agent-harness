"""Triage pass (spec §3, §12 v3) — smart-model error clustering -> strategy
adjustments. Only worth running when many files share an error signature.

v1 ships the deterministic clustering half (free, no LLM); the GLM-5.1 strategy
synthesis is the v3 hook. Wiring point: loop.run() every TRIAGE_EVERY rounds.
"""

from __future__ import annotations

import collections

from . import config
from .queue import Queue


def cluster_errors(queue: Queue, min_cluster: int = 2) -> list[dict]:
    """Cluster active files by their current error signature. Returns clusters
    sorted by size — the shared failure modes worth a targeted intervention."""
    buckets: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for r in queue.active_records():
        if not r.history:
            continue
        last = r.history[-1]
        if last.result == "fail" and last.err_sig:
            buckets[(last.stage, last.err_sig)].append(r.path)
    clusters = [
        {"gate": gate, "err_sig": sig, "size": len(paths), "paths": paths}
        for (gate, sig), paths in buckets.items() if len(paths) >= min_cluster
    ]
    return sorted(clusters, key=lambda c: c["size"], reverse=True)


def adjust_strategy(cluster: dict, model) -> str:
    """v3: ask the orchestrator model to propose a targeted fix/example for a
    shared failure mode, to be injected into those files' prompts. Stubbed."""
    raise NotImplementedError(
        "triage strategy synthesis is the v3 step; cluster_errors() is live for v1 reporting")
