# Progress log

## Phase 0 — Scaffolding — DONE 2026-07-20
- Repo structure: `agents/`, `tools/`, `data/`, `logs/`, `tests/`
- Deps pinned in `requirements.txt` (pandas 3.0.3, numpy, scipy, openai 2.46, pydantic), venv at `.venv/`
- **Deviation from spec:** agents use the **OpenAI API** (`gpt-4o-mini`, ~$0.15/M input tokens) instead of Claude — running on a $5 credit budget. Model overridable via `PROFILER_MODEL` env var.
- Orchestration choice: hand-rolled graph planned (no LangGraph) to keep framework overhead low — will confirm in Phase 4.
- Sample dataset: `tools/make_sample_data.py` synthesizes `data/sample.csv` (600-row churn dataset) with all four issue types: missing values (age 8%, monthly_charges 12%), outliers (impossible ages 190–250, tenures 400–999), inconsistent encoding (gender/has_partner case+abbreviation variants), class imbalance (churn ~10.5%). Bonus dtype issue: total_charges is numeric-as-text with thousands separators and blank cells.
- DoD evidence: `python main.py --dataset data/sample.csv` runs without crashing.

## Phase 1 — Profiler Agent + real tool calls — DONE 2026-07-20
- `tools/profile.py`: pure-Python (no LLM) missingness, IQR outliers, dtype issues, encoding-variant detection, class balance, correlations.
- `tools/schema.py`: pydantic `ProfileReport` contract for all downstream agents.
- `agents/profiler.py`: raw stats computed deterministically; LLM layer exposes the same functions as OpenAI tool calls and emits structured `Finding`s via structured outputs. Degrades gracefully to findings=[] when `OPENAI_API_KEY` is unset.
- DoD evidence: profiler run on sample.csv wrote `logs/profile_20260720_172254.json`; spot-checked by hand — monthly_charges 72 missing (12.0%) ✓, age outliers 6 beyond IQR bounds ✓, churn imbalance 8.52:1 ✓, gender variants ['F','Female','M','Male','female','male'] ✓.
- LLM findings layer verified against live API 2026-07-20: gpt-4o-mini returned 5 structured findings (3 high, 2 medium), all traceable to tool-call numbers — see `logs/profile_20260720_175702.json`. Key loaded from `.env` via python-dotenv.
- Deferred: unit tests in `tests/` to be added alongside Phase 3's impact checks.

## Phase 2 — Proposer Agent — DONE 2026-07-20
- `tools/schema.py` gained `CandidateFix` (fix_id, target_column, fix_type, method, params, rationale, responds_to, source_stat) and the `FIX_TYPE_RESPONDS_TO` allow-map.
- `agents/proposer.py`: reads the ProfileReport, emits fixes via structured outputs. Traceability enforced in code, not trusted to the LLM: responds_to must be a real finding_id, target_column must be covered by that finding, fix_type must match the finding's issue_type, and encoding-fix mappings must cover every variant the report lists. Invalid fixes get one repair round, then are dropped.
- Proposes alternative fixes for the same finding (e.g. median vs drop_rows for the same column) so the Skeptic has real choices to veto.
- DoD evidence: 14 candidate fixes on sample.csv (`logs/proposals_20260720_180608.json`), every one citing a finding_id + source stat; all four required fix types covered plus dtype_conversion. Repair loop verified live: 1 fix failed validation (incomplete gender mapping) and came back complete — mappings now cover all 6 gender / 6 has_partner variants.
- Note: fix count varies run to run (9–14 observed) since gpt-4o-mini findings granularity varies; always within the 8–15 DoD band.

## Phase 3 — Skeptic Agent — DONE 2026-07-20
- `tools/apply_fix.py`: applies any CandidateFix to a COPY of the df (seeded resampling); shared with Phase 4's Executor so Skeptic measurements match final application.
- `tools/impact_check.py`: deterministic before/after measurement per fix — row counts, minority-class share, imbalance ratio, column mean/std, KS test on the fixed column, and max composition shift (pp) per categorical column ("does this change WHO is in the dataset?").
- `agents/skeptic.py`: LLM judges ONLY the measured numbers; every verdict reason must cite one. APPROVE / VETO / REVISE, alternatives for the same finding resolved to at most one approval. Fixes the LLM skips or that fail to apply get auto-vetoed in code.
- REVISE path implemented: vetoed-but-revisable fixes go back to `ProposerAgent.revise()` for one safer replacement, then a final APPROVE/VETO-only review round.
- Hardening found by live runs: revised fixes came back with invalid methods (e.g. method="imputation"), caught first by impact_check (applied_ok=false → veto) and now blocked earlier by `ALLOWED_METHODS` validation in the Proposer.
- `tests/test_apply_and_impact.py`: 13 unit tests covering every fix method + impact measurement (incl. group-shift detection on biased row removal). All pass.
- DoD evidence (`logs/verdicts_20260720_183558.json`): 13 fixes reviewed — 4 approved, 6 vetoed, 3 revised. Real numeric vetoes, e.g. oversample churn: "minority share 10.5% → 50%" and undersample: "600 → 126 rows"; REVISE loop demonstrated live: remove_rows on age came back as cap_to_iqr and was approved ("mean 49.639 → 48.449, minority share unchanged").
- Known wart: gpt-4o-mini reasoning is occasionally confused in prose (e.g. suggesting outlier capping for a missingness fix) even when the verdict itself is numerically defensible; unresolved REVISE verdicts are simply never applied. Consider trying a stronger model for the Skeptic if budget allows.

## Phase 4 — Executor + full orchestration loop — DONE 2026-07-20
- `pipeline/orchestrator.py`: hand-rolled state-machine graph (confirmed choice over LangGraph — conditional edges via each node returning the next node's name). Nodes: profile -> propose -> review -> (revise -> final_review) -> execute -> done, with the REVISE branch taken only when the Skeptic asks for it. Every enter/exit transition plus per-node payloads logged to `logs/run_<ts>.json`.
- `agents/executor.py`: pure code, no LLM — applies only APPROVEd fixes in approval order, writes a dataset snapshot per step to `logs/run_<ts>_snapshots/`, and a failing fix is recorded but doesn't abort the run.
- `main.py` reduced to a thin CLI over the graph.
- DoD evidence: `python main.py --dataset data/sample.csv --goal "prep for churn model"` ran end to end with zero manual steps -> `data/sample_cleaned.csv` + `logs/run_20260720_205138.json`. 12 fixes proposed, 6 approved and applied, 4 vetoed, 2 revisions attempted (both invalid, dropped by validation). Cleaned data verified: encodings normalized to 2 values each, total_charges numeric, 0 NaN in imputed columns, sample_weight 8.52 on minority class, missing cells 135 -> 15.
- The audit trail shows restraint working: age outliers (220–250) remain in the cleaned data because remove_rows was vetoed (mean shift 49.6 -> 47.8) and the revision attempt was invalid — visible in the run log rather than silently "fixed".
- Improvement after this run: revise() prompt now embeds the ALLOWED_METHODS list verbatim, since revisions twice invented method names (impute_mean) that validation had to reject.
- Known gaps for later phases: 15 total_charges cells become NaN after dtype conversion with no follow-up imputation proposed (single-pass profiling); could add a second profile pass in Phase 6.

## Phase 5 — Reporting — DONE 2026-07-20
- `pipeline/reporter.py`: pure code, no LLM — reads a run log + the before/after CSVs and renders `reports/report_<run>.html` and `.md`. Also runs standalone: `python -m pipeline.reporter logs/run_<ts>.json`. Wired into the graph as a `report` node after execute.
- Report layout (per user request: findings, tables, before/after charts): lede sentence + KPI stat-tile row (proposed/applied/vetoed/unresolved), profiler findings table, full verdict table with status chips (✓ Approved / ✗ Vetoed / ↻ Revise — icon + label, never color alone), dumbbell chart of missing-% per column before→after, stacked before/after class-balance bars, dataset-shape table, applied-fixes-in-order table, footer linking log + snapshots.
- Charts are dependency-free inline HTML/CSS, light + dark via prefers-color-scheme; palette taken from the dataviz reference instance and validated with its script (blue/green pair passes all checks both modes). All chart values also appear in tables (table-view accessibility rule).
- Robustness added after eyeballing a render: empty-findings fallback for old logs, and a staleness banner when the cleaned CSV on disk doesn't match the run log's final row count (caught live — an old log paired with a newer run's CSV).
- DoD evidence: `reports/report_20260720_222946.html` (screenshot-verified, dark mode) — a zero-context reader gets "15 fixes proposed — 5 applied, 8 vetoed" plus per-fix numeric reasons in under a minute. Same run demonstrated the REVISE loop succeeding end-to-end (FIX10 remove_rows -> FIX10-R1 cap_to_iqr approved and applied).
- Known warts: light-mode render not screenshot-verified (headless browser followed OS dark preference; CSS uses the validated light values). Skeptic approved a no-op this run (drop_rows on total_charges blanks that aren't NaN — 600→600 rows); impact_check could flag "fix changed nothing" in Phase 6.

## Phase 6 — Hardening & polish — DONE 2026-07-21
- Generalization ("intelligent on any dataset") made explicit per user request:
  - Fixed a real bug: the Skeptic prompt hardcoded "prep for a churn model" regardless of --goal. Goal now flows into Proposer and Skeptic prompts.
  - New `--context` CLI flag: free-text dataset description (column meanings, known quirks) injected into every agent prompt.
  - Profiler LLM now sees first 5 rows + dtypes for column-semantics reasoning (with an explicit "findings must still cite tool numbers" guard).
- Edge-case guards: missing target column → clear error listing available columns (before any API call); class_balance returns None for continuous (>20 classes) or single-class targets, handled through schema/impact/reporter/orchestrator; IQR skipped for samples <10; empty columns profile cleanly.
- No-op detection: impact_check sets no_change=true when the fix leaves the dataset byte-identical; Skeptic instructed to veto those (closes the Phase 5 wart).
- Skeptic consistency rule added after Titanic run 1 vetoed oversample but approved undersample for the identical target-distribution shift: both resampling directions judged by the same standard, reweight preferred, mild imbalance (<3:1) rarely worth resampling.
- Foreign-dataset DoD: Titanic (891x15, never seen during development) ran end to end twice with zero code changes needed. Run 2 (logs/run_20260720_232414.json): 10 proposed, 4 applied (median-impute age, cap age/sibsp/fare), 6 vetoed; all 891 rows kept, class balance byte-identical; deck (77% missing) left alone. Restraint on foreign data confirmed.
- Tests: 18 unit tests (was 13) — added no-op flag, None class-stats for continuous targets, degenerate-input guards. All pass.
- README.md written: setup, run commands (incl. --context), output map, model overrides, repo map.
- Remaining known limitations (documented, not blocking): fix vocabulary is a fixed menu (no drop-column fix, so deck-style columns can only be imputed or left); single-pass profiling (issues created by fixes get no second look); gpt-4o-mini verdict quality varies run to run — architecture contains it (numeric citations + code guards), stronger SKEPTIC_MODEL is a one-env-var upgrade. Streamlit UI skipped (optional in spec; HTML report covers the demo).

**All 6 phases complete.**

## Post-spec: intents, optional target, web UI — DONE 2026-07-21
- Repo hygiene: logs/, reports/, cleaned CSVs and uploads/ now gitignored; one showcase run committed under `examples/` (Titanic log + churn/Titanic reports + screenshot); MIT LICENSE added (copyright name "kanavromi" — user may want their real name).
- `--target` now optional across the whole stack (schema, profiler, impact_check, orchestrator, reporter) — datasets without a label column run first-class, class-balance logic switches off cleanly.
- `--intent {training, visualization, analysis, general}` presets in `tools/intents.py`: each injects an explicit policy block into Proposer + Skeptic prompts AND restricts the allowed fix menu in the Proposer's code validator (visualization/analysis cannot rebalance, period).
- Live validation (logs/run_20260721_002717.json): Titanic, no target, visualization intent — 11 proposed, 4 applied (all flag_column), 7 vetoed; 891 rows kept, values untouched, 869 missing cells left honestly visible; imputation vetoed citing KS p=0.0 "not acceptable for charting honest demographics". Intent visibly changed agent behavior.
- `app.py` Streamlit UI: CSV upload with preview, dataset description box, intent picker, target dropdown (populated from the uploaded file, "(no target)" first-class), animated gradient hero/buttons/tiles, live status while agents run, KPI metrics, embedded report preview, and download buttons for HTML report / Markdown report / cleaned CSV. Smoke-tested headless (server boots, health ok, script compiles); full click-through pending a human.
- Tests still green (18).

## Post-spec: curated report charts — DONE 2026-07-21
- Report gained before/after distribution charts (paired histograms with mean/std/skewness, shared scales) and encoding-consolidation bars, keyed off columns actually modified by applied fixes.
- Chart inclusion is CURATED, not automatic (user requirement: "charts only when absolutely necessary"): `_chart_candidates()` computes materiality metrics per candidate (skew delta, mean/std shift %, variants consolidated, missingness change, class-balance stakes); an LLM curator (`REPORTER_MODEL`, default gpt-4o-mini) decides include/exclude with a one-line caption per included chart; `_heuristic_decisions()` is the deterministic fallback without an API key. Footer states "N shown of M candidates".
- Validated both directions: churn run (big changes) → 6/6 charts with captions; Titanic visualization run (flag-only fixes, nothing material) → 0/1 charts, tables only.
