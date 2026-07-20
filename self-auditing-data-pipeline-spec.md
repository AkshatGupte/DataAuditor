# Self-Auditing Data Pipeline Generator

A multi-agent system that cleans a messy dataset toward a stated goal — but unlike
a normal cleaning pipeline, it has a **Skeptic agent** whose job is to veto fixes
that would silently introduce bias or distortion. The output is not just a cleaned
dataset, but a **change log of accepted AND rejected fixes**, each with a reason.

---

## Core idea (don't lose this while building)

Most auto-cleaning tools apply every fix they think of. This one is designed to
say **no**. The demo-worthy moment is: "12 fixes proposed, 3 vetoed, here's why,
and here's the metric that proves the veto mattered."

If a phase's output can't show that mechanic working, it's not done yet.

---

## Architecture overview

```
Input: raw dataset (CSV) + goal statement (e.g. "prep this for a churn model")
   │
   ▼
[Profiler Agent] ──> profile report (missingness, outliers, dtype issues,
   │                  class balance, correlations)
   ▼
[Proposer Agent] ──> list of candidate fixes, each targeting a specific
   │                  profile finding
   ▼
[Skeptic Agent]  ──> for each candidate fix: APPROVE or VETO + reason
   │                  (runs real before/after stats, not just LLM opinion)
   ▼
[Executor Agent] ──> applies only approved fixes, in order, to the dataset
   │
   ▼
[Reporter]       ──> cleaned dataset + change log (accepted/rejected) +
                      before/after metrics
```

Orchestration should be a real state machine (LangGraph or a hand-rolled graph),
not a fixed linear chain — the Skeptic needs to be able to send a fix back to the
Proposer for a revised version instead of only accept/reject.

**Key design rule:** the Skeptic must never just ask "is this a good idea?" in
prose. It must run an actual computation (pandas / scipy) comparing dataset
state before vs. after the candidate fix, and base its verdict on that number.
This is what makes the system defensible instead of "an LLM asserting things."

---

## Tech stack

- **Orchestration:** LangGraph (or a simple custom graph if you want less
  framework overhead — your call, note the choice in `PROGRESS.md`)
- **Agents:** Claude via API (tool-calling agents, not just prompted personas)
- **Computation layer:** pandas, numpy, scipy.stats
- **Fairness/bias checks:** simple group-wise distribution comparisons to start
  (can add `fairlearn` later if you want to go deeper)
- **Interface:** CLI first (Phase 5 adds a minimal web UI if you want one)
- **State/logging:** JSON change log, versioned dataset snapshots per fix

---

## Phase plan

Each phase has a **Definition of Done** — a concrete, checkable output. Don't
move to the next phase until you can point at that output.

### Phase 0 — Scaffolding
**Goal:** repo skeleton, no agent logic yet.

- Set up repo structure: `agents/`, `tools/`, `data/`, `logs/`, `tests/`
- Pick and pin dependencies (pandas, anthropic SDK, langgraph if used)
- Load a sample messy dataset (find or synthesize one with: missing values,
  outliers, a categorical column with inconsistent encoding, and a class
  imbalance — you want all four issue types present so later phases have
  real things to catch)
- Write a `PROGRESS.md` that each future phase will append to

**Definition of Done:** `python main.py --dataset data/sample.csv` runs and
prints "pipeline not yet implemented" without crashing.

---

### Phase 1 — Profiler Agent + real tool calls
**Goal:** turn a raw dataset into a structured profile report.

- Build `tools/profile.py`: pure-Python functions (no LLM) that compute:
  missingness per column, outlier counts (IQR or z-score), dtype
  inconsistencies, class balance for the target column, pairwise correlations
- Build the Profiler agent as a thin wrapper that calls these tools and
  summarizes the findings in structured JSON (not free text) — this JSON is
  what downstream agents consume
- Write a schema for the profile report (e.g. a `dataclass` or `pydantic`
  model) so every later phase has a stable contract

**Definition of Done:** running the profiler on the sample dataset produces a
JSON report you can read and manually verify is correct (spot-check 2–3
numbers by hand).

---

### Phase 2 — Proposer Agent
**Goal:** turn the profile report into a list of candidate fixes.

- Proposer agent reads the profile JSON and outputs a list of candidate fixes,
  each as structured data: `{fix_id, target_column, fix_type, rationale,
  params}`
- Cover at least these fix types: imputation (mean/median/mode/drop),
  outlier handling (cap/remove/flag), encoding fix, class rebalancing
  (oversample/undersample/reweight)
- Each fix must cite which profile finding it's responding to — no
  freestanding suggestions

**Definition of Done:** on the sample dataset, Proposer outputs 8–15 candidate
fixes, each traceable to a specific line in the Phase 1 profile report.

---

### Phase 3 — Skeptic Agent (the core mechanic)
**Goal:** for every candidate fix, produce a real APPROVE/VETO verdict backed
by computation.

- Build `tools/impact_check.py`: given a candidate fix, apply it to a *copy*
  of the dataset and compute before/after deltas — class balance shift,
  distribution shift per group (e.g. KS test), variance change
- Skeptic agent calls this tool for every candidate fix, then reasons over the
  numeric result to decide APPROVE / VETO / REVISE, with a one-line reason
  citing the actual number (e.g. "vetoed: minority class representation
  drops from 12% to 4% after this imputation")
- Implement the REVISE path: if vetoed, Skeptic can send the fix back to
  Proposer with a note on what made it unsafe, for one retry

**Definition of Done:** on the sample dataset, you get a printed table of all
candidate fixes with verdicts, and at least one real veto with a defensible
numeric reason (not vibes).

---

### Phase 4 — Executor Agent + full orchestration loop
**Goal:** wire Profiler → Proposer → Skeptic → Executor into one running graph.

- Executor applies only approved fixes, in the order the Skeptic approved
  them, producing the final cleaned dataset
- Build the actual orchestration graph (state passed between nodes,
  conditional edge for the REVISE loop, terminal state when Proposer has no
  more candidates)
- Add basic run logging: every state transition written to `logs/run_<ts>.json`

**Definition of Done:** `python main.py --dataset data/sample.csv --goal
"prep for churn model"` runs end to end and produces a cleaned CSV plus a run
log, no manual steps in between.

---

### Phase 5 — Reporting
**Goal:** make the veto mechanic visible and demo-able.

- Generate a human-readable report (Markdown or simple HTML) showing:
  accepted fixes, rejected fixes with reasons, and before/after metrics
  (dataset shape, class balance, missingness) as a simple table or chart
- This is the artifact you'd screenshot for a portfolio/resume — prioritize
  clarity over polish

**Definition of Done:** you can hand the report to someone with zero context
and they understand what was changed, what wasn't, and why, in under a
minute.

---

### Phase 6 — Hardening & polish
**Goal:** make it robust enough to run on a dataset you didn't design for it.

- Test against a second, unrelated messy dataset — see what breaks
- Add error handling for edge cases (fully empty columns, single-class
  targets, non-numeric target columns)
- Write a short README: what it does, how to run it, one example output
- (Optional) minimal web UI or Streamlit front end if you want a live demo
  instead of a CLI run

**Definition of Done:** it survives a dataset you didn't hand-pick for it,
and a stranger could clone the repo and run it from the README alone.

---

## Progress tracking

Keep a `PROGRESS.md` at the repo root. After each phase, append:

```
## Phase N — <name> — DONE <date>
- What was built
- Definition of Done evidence (screenshot / output / log path)
- Anything deferred to a later phase
```

This gives you (and anyone reviewing the repo) a clear trail of what's
actually working at each stage, rather than a single "it's done" claim at
the end.
