# Nightshift — a `unittest` → `pytest` agent harness

A durable, long-running agent harness that migrates a codebase's tests from
`unittest` to `pytest` **file by file**, grinding the hard tail with cheap
open-model tokens and a durable [Sail](https://sailresearch.com) sandbox.

The thesis: a migration is a **distribution of difficulty, not a single task**.
Most files are mechanical and clear on a cheap model in a couple of tries; a
small tail genuinely resists. So instead of pointing one expensive model at the
whole job, the harness **right-sizes intelligence to each file** — a cheap swarm
for the bulk, a smarter model only for the sliver that earns it — and validates
every change with code that actually runs (`pytest`, `ruff`, AST checks) inside a
durable Sailbox.

## How it works

The repo lives **inside a Sailbox** for the whole run and is the single source of
truth (every gate is *executed* code that needs a real Linux env). The controller
is pure orchestration. Each round, every file that isn't yet `DONE`/`STUCK` makes
one pass through the same loop:

```
build context  →  generate a candidate  →  run the gates in the box  →  record + decide  →  checkpoint
 (context.py)        (worker.py)              (validate.py: AST/pytest/ruff)   (queue.py)        (loop.py)
```

A file advances one gate at a time — **G1** convert off `unittest`, **G2** pass
`pytest` (with a node-ID check so no test is silently dropped), **G3/G4** pass
`ruff` — and exits when all gates are green (`DONE`) or it exhausts its attempt
budget (`STUCK`). Two things change between a file's attempts, both decided by
`queue.py`: **how much context it gets** (the import-graph tier ladder) and
**which model writes it** (swarm → smart-model escalation). That escalation *is*
the right-sizing.

Durability is native, not bolted on: the queue state is snapshotted into the box
and `checkpoint()`ed after every round, so a crashed controller resumes with zero
rework (`Sailbox.connect()` → restore → skip terminal files → continue).

| module | role |
|---|---|
| `loop.py` | the round controller (batch submit, `sleep()`/`resume()`, checkpoint, resume) |
| `queue.py` | per-file state + history; **the escalation decision**; durability |
| `validate.py` | the gate machine (G1–G4) + node-ID faithfulness gate |
| `context.py` | import-graph BFS + the context tier ladder |
| `worker.py` | the model layer (`SailModel`/`SailBatchModel` + a deterministic `MockModel` codemod baseline) |
| `sandbox.py` | the Sailbox wrapper + an offline `LocalSandbox` |
| `stats.py` / `pr.py` / `run.py` | report + dashboard / auto-PR / CLI |

---

## Results — `oauthlib`

We pointed it at [`oauthlib`](https://github.com/oauthlib/oauthlib): 58 test
files built on shared scaffolding (a custom-assert shim imported by most of
them), heavy mocking, and base classes inherited across packages — exactly the
kind of suite that resists a quick fix. It came out as a real pull request,
migrated off `unittest` and still green.

📊 **[Live dashboard](https://hogdenmoore.github.io/unittest-to-pytest-agent-harness/dashboard.html)** ·
🔀 **[The migration PR](https://github.com/hogdenmoore/oauthlib-unittest-to-pytest/pull/1)**

| metric | value |
|---|---|
| files migrated | **56 / 58 (96.6%)** |
| tests preserved / dropped | **565 / 0** (node-ID gate enforced) |
| coverage before → after | **91% → 91%** (identical) |
| total attempts | 333 across 18 rounds |
| **model mix** | **55 files on the cheap swarm alone; 3 escalated to GLM-5.1, which closed 1** |
| cost | **$0.65** (≈ **30×** cheaper than a mid-frontier model at the same volume) |

The shape of the work is the point: most files finished in 1–3 attempts on the
cheap model, and the smart model was spent only on the genuine tail — it closed
`test_refresh_token.py` at tier 5 after the swarm couldn't.

### The codemod baseline — why a script isn't enough

To show *where* model intelligence stops being optional, we ran a **deterministic
AST transform** (the `MockModel`, no LLM) as a baseline:

| | deterministic codemod | swarm (+ GLM) |
|---|---|---|
| `parsedatetime` (easy) | 16/22 = **73%** | 22/22 = 100% |
| `oauthlib` (hard) | 1/58 = **1.7%** | 56/58 = 96.6% |

A script handles the easy end of the difficulty distribution and **falls off a
cliff at the hard end** (73% → 1.7%) — oauthlib's shared custom-assert scaffolding
and non-trivial assertions (`assertCountEqual`, `assertRaises`-as-call,
`assertRaisesRegex`) can't be mechanically rewritten. The escalation approach
degrades gracefully instead (100% → 96.6%). That gap is the whole argument for
right-sizing.

### Honest limits

- **2 files `STUCK`** (`test_signatures.py`, `test_hybrid.py`) — the genuinely
  hard tail, exported as a warm human handoff rather than a silent failure.
- Verifying the actual PR exposed a real gap: **per-file gates miss suite-level
  integration.** A `DONE` file renamed a shared base class, and the reverted stuck
  file broke collection — the 56 migrated files pass as a suite (`574 passed, 0
  failed`), but the PR as committed didn't collect. The fix is a whole-suite gate
  plus tracking cross-file symbols, not just test methods.

---

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export SAIL_API_KEY=sk_...

# migrate a repo on real Sail (Batch API, escalation, checkpointing) + open a PR
python -m nightshift.run run --backend sail --model sail --generate batch \
    --repo-url https://github.com/oauthlib/oauthlib \
    --pip-extras cryptography,pyjwt,blinker \
    --pr-repo your/oauthlib-unittest-to-pytest --max-attempts 18

# offline, no Sail / no key — LocalSandbox + the deterministic codemod baseline
python -m nightshift.run run --backend local --model mock --generate batch
```

`out_oauth_pr/` holds the run report (`run_report.json`) and the self-contained
dashboard (`dashboard.html`) for the oauthlib run above.
