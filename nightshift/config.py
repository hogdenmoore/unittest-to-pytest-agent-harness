"""Config knobs (spec §10), model IDs, and pricing.

Everything tunable lives here. Pricing is embedded as a snapshot of
docs.sailresearch.com/pricing with a `fetch_pricing()` hook to refresh it live
(the spec asks for live prices so the counterfactual multiple stays honest).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


# Standard unittest.TestCase assertion/fail methods. The G1 detector keys on
# *these* names rather than any `self.assert*`, so repo-defined custom helpers
# (e.g. parsedatetime's `self.assertExpectedResult`) aren't false-flagged.
UNITTEST_ASSERTS = frozenset({
    "assertEqual", "assertNotEqual", "assertTrue", "assertFalse", "assertIs",
    "assertIsNot", "assertIsNone", "assertIsNotNone", "assertIn", "assertNotIn",
    "assertIsInstance", "assertNotIsInstance", "assertRaises", "assertRaisesRegex",
    "assertRaisesRegexp", "assertWarns", "assertWarnsRegex", "assertAlmostEqual",
    "assertNotAlmostEqual", "assertGreater", "assertGreaterEqual", "assertLess",
    "assertLessEqual", "assertRegex", "assertRegexpMatches", "assertNotRegex",
    "assertCountEqual", "assertMultiLineEqual", "assertSequenceEqual",
    "assertListEqual", "assertTupleEqual", "assertSetEqual", "assertDictEqual",
    "assertDictContainsSubset", "assert_", "fail", "failUnless", "failIf",
    "failUnlessEqual", "failIfEqual", "failUnlessRaises", "failUnlessAlmostEqual",
    "failIfAlmostEqual",
})


# ── Gate / stage names (spec §1-2). AUTOFIX is a free transition, not a stage. ──
CONVERT = "CONVERT"   # G1: file still uses unittest?
PASS = "PASS"         # G2: does this file's pytest pass?
LINT = "LINT"         # G4: ruff clean AND pytest still green?
DONE = "DONE"         # every gate green on the same final version
STUCK = "STUCK"       # hit MAX_ATTEMPTS
TERMINAL = (DONE, STUCK)
STAGE_ORDER = [CONVERT, PASS, LINT, DONE]


# ── §10 knobs ─────────────────────────────────────────────────────────────────

MAX_ATTEMPTS = 75          # per-file budget; STUCK after this
TIER_STEP = 3              # bump context tier every N stage-attempts
MAX_TIER = 6
CONTEXT_BUDGET = 120_000   # token ceiling per prompt; prefer closer-in-graph files
ESCALATE_MODEL_AT = 5      # tier at which a file moves to the orchestrator model
VALIDATE_POOL = 12         # concurrent in-box pytest runs (v2 batch path)
TRIAGE_EVERY = 5           # rounds between failure-clustering passes (v2)
GLOBAL_BUDGET_H = 12       # wall-clock seatbelt for an overnight run

# Real Sail model IDs (verified against docs.sailresearch.com/models).
# The spec wrote "GLM-5.1"; the served identifier is the FP8 variant.
SWARM_MODEL = "openai/gpt-oss-120b"
ORCH_MODEL = "zai-org/GLM-5.1-FP8"

# Completion windows (asap/priority/standard/flex) drive the pricing column.
# We do NOT send an explicit window: batch only accepts standard/flex while
# gpt-oss only offers priority/asap (no overlap -> any explicit value 400s the
# batch), so we let the API use its batch default. These constants are therefore
# stats.py *pricing estimates* of what that default bills at, not values we send:
#   - gpt-oss batch: only priority/asap exist; priority is the cheaper -> estimate.
#   - GLM batch: default is "standard if available", and GLM offers standard.
SWARM_WINDOW = "priority"   # gpt-oss-120b pricing estimate ($0.04 / $0.30)
ORCH_WINDOW = "standard"    # GLM-5.1 batch-default pricing estimate ($0.50 / $2.50)

# Sail endpoint + auth.
SAIL_BASE_URL = "https://api.sailresearch.com/v1"
# Egress-restricted target repo (GitHub is reachable from the box).
SEED_REPO_URL = "https://github.com/bear/parsedatetime"
SEED_REPO_NAME = "parsedatetime"

# Where things live inside the box.
REPO_DIR = "/repo"
STATE_DIR = "/state"
QUEUE_SNAPSHOT = "/state/queue.json"

# Token budget for feeding validation output back to the model (spec §4: last ~60 lines).
ERROR_TAIL_LINES = 60


def sail_api_key() -> str:
    """Resolve the Sail API key from the environment.

    The key is provided separately and set as SAIL_API_KEY. We deliberately do
    not hardcode it here.
    """
    key = os.environ.get("SAIL_API_KEY")
    if not key:
        raise RuntimeError(
            "SAIL_API_KEY is not set. Export it before running the cloud path "
            "(`export SAIL_API_KEY=sk_...`). The offline/local path does not need it."
        )
    return key


# ── Pricing snapshot (USD per 1M tokens), per model + completion window ────────
# Source: docs.sailresearch.com/pricing. Refresh with fetch_pricing().

@dataclass(frozen=True)
class Price:
    input: float
    cached: float
    output: float


PRICING: dict[str, dict[str, Price]] = {
    "openai/gpt-oss-120b": {
        "priority": Price(0.04, 0.02, 0.30),
        "asap": Price(0.06, 0.03, 0.40),
    },
    "zai-org/GLM-5.1-FP8": {
        "standard": Price(0.50, 0.12, 2.50),
        "priority": Price(0.70, 0.18, 3.00),
        "flex": Price(0.40, 0.08, 1.80),
        "asap": Price(1.40, 0.26, 4.40),
    },
}

# Counterfactual: "what would the SAME token volume have cost on a frontier API"
# (spec §8). A single number is misleading because it depends entirely on which
# frontier model you compare to, and our prompts are input-heavy (so the input
# price gap dominates). So we report a RANGE across labelled tiers, with a mid
# tier as the headline. Prices are USD per 1M tokens (input, cached, output).
FRONTIER_TIERS: dict[str, Price] = {
    "mini-class (GPT-4o-mini / Claude Haiku)": Price(0.15, 0.04, 0.60),
    "mid (GPT-4o / Claude Sonnet)":            Price(2.50, 0.30, 10.00),
    "premium (GPT-4 Turbo / Claude Opus)":     Price(10.00, 1.00, 30.00),
}
# tier used for the single headline multiple (a defensible mid-frontier point)
FRONTIER_HEADLINE = "mid (GPT-4o / Claude Sonnet)"

# Tiers excluded from the single-pass "fair fight" only: that comparison assumes
# the frontier model could actually do this migration in ONE pass, and a mini-class
# model realistically can't on a task this hard — so pricing a single pass at its
# rate is unrealistic. It still appears in the naive upper-bound (pure token pricing,
# no capability claim).
SINGLE_PASS_EXCLUDE = {"mini-class (GPT-4o-mini / Claude Haiku)"}


def price_for(model: str, window: str) -> Price:
    table = PRICING.get(model, {})
    if window in table:
        return table[window]
    # Fall back to any listed window for the model so cost accounting never crashes.
    if table:
        return next(iter(table.values()))
    raise KeyError(f"No pricing for model {model!r}")


def window_for(model: str) -> str:
    return SWARM_WINDOW if model == SWARM_MODEL else ORCH_WINDOW


@dataclass
class RunConfig:
    """Per-run configuration. Mostly mirrors the module constants but lets the CLI
    override them and carries runtime-only fields (sailbox id, backend choice)."""

    max_attempts: int = MAX_ATTEMPTS
    tier_step: int = TIER_STEP
    max_tier: int = MAX_TIER
    context_budget: int = CONTEXT_BUDGET
    escalate_model_at: int = ESCALATE_MODEL_AT
    global_budget_h: float = GLOBAL_BUDGET_H
    swarm_model: str = SWARM_MODEL
    orch_model: str = ORCH_MODEL
    repo_url: str = SEED_REPO_URL
    repo_dir: str = REPO_DIR
    pip_extras: list[str] = field(default_factory=list)   # runtime test-deps to install
    backend: str = "sail"          # "sail" | "local"
    model_backend: str = "sail"    # "sail" | "mock"
    generate: str = "serial"       # "serial" (v1 foreground) | "batch" (v2 Batch API)
    sailbox_id: str | None = None
    pr_repo: str | None = None      # "owner/repo" you control -> open a PR at run end
    out_dir: str = "out"
    limit: int | None = None       # cap number of files (for a bounded smoke test)
    test_globs: list[str] = field(default_factory=lambda: ["Test*.py", "test_*.py", "*_test.py"])
