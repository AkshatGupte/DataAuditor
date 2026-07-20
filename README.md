# Self-Auditing Data Pipeline

A multi-agent data-cleaning system that is designed to **say no**. Most
auto-cleaning tools apply every fix they can think of; this one measures the
real impact of every proposed fix on a copy of the data and **vetoes** the
ones that would silently introduce bias or distortion. The result is not just
a cleaned dataset — it's an audit trail of accepted *and rejected* fixes,
each with a measured, numeric reason.

```
12 fixes proposed, 6 applied, 4 vetoed —
"oversample vetoed: minority class share would shift 10.5% → 50%"
```

![Example report](examples/report_screenshot.png)

## Agent architecture

```
Input: raw dataset (CSV) + goal + optional user context
   │
   ▼
[Profiler Agent]  ──►  profile report: missingness, outliers, dtype issues,
   │                   encoding variants, class balance, correlations —
   │                   computed by pandas, summarized into findings by an LLM
   ▼
[Proposer Agent]  ──►  8–15 candidate fixes, each traceable to a specific
   │                   finding; alternatives proposed on purpose
   ▼                   (mean vs. median vs. drop, oversample vs. reweight)
[Skeptic Agent]   ──►  APPROVE / VETO / REVISE per fix — after applying it
   │                   to a COPY of the data and measuring what changed;
   │  ▲                every verdict must cite a measured number
   │  └── REVISE loop: unsafe fixes go back to the Proposer once
   ▼
[Executor]        ──►  applies only approved fixes, in order, with a
   │                   dataset snapshot after every step (pure code, no LLM)
   ▼
[Reporter]        ──►  HTML + Markdown report: findings, every verdict with
                       its reason, before/after tables and charts
```

The design invariant across all agents: **pandas computes, the LLM only
interprets.** Every statistic is produced deterministically; the language
models read numbers, never produce them. That's what makes a veto defensible
instead of "an LLM asserting things."

## Pipeline & how it works

Orchestration is a hand-rolled state machine — each node returns the name of
the next node, giving conditional edges without framework overhead:

```
profile ─► propose ─► review ─┬─► execute ─► report ─► done
                        │     ▲
                  (any REVISE │
                   verdicts?) │
                        ▼     │
                    revise ─► final_review
```

1. **profile** — the CSV is loaded once into a pristine DataFrame nothing
   mutates. Six pure-pandas functions measure the facts; the LLM inspects
   them through tool calls (plus the first rows and dtypes, for column
   semantics like "age 250 is impossible") and emits prioritized findings.
2. **propose** — the LLM turns findings into candidate fixes. A code-level
   validator then enforces traceability: every fix must cite a real finding,
   target a column that finding covers, use an allowed method, and (for
   encoding fixes) map every variant the profiler saw. Invalid fixes get one
   repair round, then are dropped.
3. **review** — each fix is applied to a throwaway copy and measured: row
   loss, minority-class share, imbalance ratio, mean/std shift, a KS test,
   and per-group composition shift ("did we just delete a disproportionate
   share of one group?"). The Skeptic judges only these numbers. Fixes that
   crash, change nothing, or get skipped by the model are auto-vetoed in code.
4. **revise → final_review** — taken only when the Skeptic marks a fix
   REVISE: the Proposer gets its note and one chance at a safer replacement,
   re-measured and re-judged in an approve-or-veto-only round.
5. **execute** — approved fixes applied in order, snapshot after each step.
6. **report** — the run log becomes a human-readable report; it self-checks
   that the cleaned CSV on disk actually belongs to the run being reported.

Every state transition, fix, verdict, and measurement lands in one
timestamped run log — a complete account of what was done *and refused*.

## Features

- **Vetoes with receipts** — rejections are first-class output, each citing
  a measured number, kept alongside approvals in the log and report.
- **REVISE loop** — "remove outlier rows" can come back as "cap to IQR" and
  pass; observed working end to end.
- **Traceability enforced by code, not prompts** — an LLM cannot introduce a
  freestanding fix, an invalid method, or an incomplete encoding map.
- **Bias guardrails** — class-balance and per-group composition shifts are
  measured for every fix, so "helpful" cleaning that skews who is in the
  dataset gets caught.
- **Generalizes to unseen data** — validated on Titanic with zero code
  changes: 4 fixes applied, 6 vetoed, all 891 rows kept, class balance
  byte-identical, and the 77%-missing `deck` column left alone.
- **`--context` flag** — free-text description of your dataset (column
  meanings, known quirks) injected into every agent prompt.
- **`--intent` presets** — say what the cleaned data is *for* (`training`,
  `visualization`, `analysis`, `general`); each intent injects an explicit
  policy into the agents AND restricts the allowed fix menu in code — a
  visualization run can never rebalance classes, and prefers flagging
  outliers over altering values.
- **Optional target** — datasets without a label column (dashboards, EDA)
  run first-class; class-balance logic simply switches off.
- **Web UI** — `streamlit run app.py`: upload a CSV, describe it, pick your
  intent, watch the agents work, download the report and cleaned data.
- **Degenerate-input guards** — continuous or single-class targets, empty
  columns, tiny samples, and wrong `--target` names all fail gracefully
  (the last one before any API spend).
- **Auditable execution** — per-step dataset snapshots; a failing fix is
  recorded, never fatal.
- **Cheap** — `gpt-4o-mini` on compact, structured prompts: ~1–2 cents per
  full run; models overridable per agent.

## Setup

Requires Python 3.12+ and an [OpenAI API key](https://platform.openai.com/api-keys).

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
echo "OPENAI_API_KEY=sk-your-key" > .env
```

## Run

### Web UI

```bash
.venv/bin/streamlit run app.py
```

Upload a CSV, describe it in plain language, choose what you want
(training-ready / visualization-ready / analysis-ready), optionally pick a
target column — then download the report (HTML or Markdown) and the cleaned
CSV when the agents finish.

### CLI

```bash
# bundled sample dataset (synthetic customer churn, deliberately messy)
.venv/bin/python main.py --dataset data/sample.csv \
    --target churn --intent training --goal "prep for churn model"

# a visualization dataset with no target column
.venv/bin/python main.py --dataset path/to/your.csv \
    --intent visualization \
    --goal "clean for a demographics dashboard" \
    --context "what the columns mean, known quirks"
```

## Output of one run

| Artifact | Path |
|---|---|
| Cleaned dataset | `data/<name>_cleaned.csv` |
| Human-readable report (tables + charts) | `reports/report_<ts>.html` / `.md` |
| Full audit trail (fixes, verdicts, measurements) | `logs/run_<ts>.json` |
| Dataset snapshot after each applied fix | `logs/run_<ts>_snapshots/` |

## Tests

```bash
.venv/bin/python -m unittest discover tests   # no API key needed
```

18 tests cover every fix method, the impact measurements (group-shift and
no-op detection included), and the degenerate-input guards.

## Configuration

Set `PROFILER_MODEL`, `PROPOSER_MODEL`, `SKEPTIC_MODEL` to override the
default `gpt-4o-mini` per agent — e.g. a stronger model for just the Skeptic.

## Repo map

```
main.py                  CLI entry
app.py                   Streamlit web UI (upload, describe, intent, download)
pipeline/orchestrator.py the state-machine graph
pipeline/reporter.py     HTML/Markdown report generation
agents/                  profiler, proposer, skeptic (LLM), executor (pure code)
tools/                   profile stats, fix application, impact measurement,
                         intent presets, schemas
data/                    sample datasets (+ make_sample_data.py to regenerate)
examples/                a committed showcase run: log + reports + screenshot
tests/                   unit tests for the deterministic layer
PROGRESS.md              phase-by-phase build log with evidence
```
