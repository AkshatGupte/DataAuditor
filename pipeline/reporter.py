"""Reporter: turns a run log into a human-readable report (HTML + Markdown).

Pure code — every number and reason already exists in the run log; this is
presentation only. Regenerate any time:

    python -m pipeline.reporter logs/run_<ts>.json
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import pandas as pd

from tools.profile import class_balance, missingness

VERDICT_CHIP = {  # status colors are reserved; icon + label, never color alone
    "APPROVE": ("chip-good", "✓ Approved"),
    "VETO": ("chip-critical", "✗ Vetoed"),
    "REVISE": ("chip-warning", "↻ Revise (unresolved)"),
}


# ---------------------------------------------------------------- metrics ---
def collect(log_path: Path) -> dict:
    log = json.loads(Path(log_path).read_text())
    log.setdefault("findings", [])
    dataset = Path(log["dataset"])
    cleaned_path = dataset.with_name(dataset.stem + "_cleaned.csv")
    before = pd.read_csv(dataset)
    after = pd.read_csv(cleaned_path)
    target = log["target"]

    miss_b = {m.column: m.missing_pct for m in missingness(before)}
    miss_a = {m.column: m.missing_pct for m in missingness(after)}
    miss_cols = sorted(set(miss_b) | set(miss_a),
                       key=lambda c: -(miss_b.get(c, 0.0)))

    fix_by_id = {f["fix_id"]: f for f in log["fixes"]}
    verdicts = [dict(v, fix=fix_by_id[v["fix_id"]]) for v in log["verdicts"]]

    # the cleaned CSV on disk may belong to a NEWER run than this log —
    # flag it rather than presenting mismatched numbers as fact
    applied = [r for r in log["execution"] if r.get("applied")]
    stale = (applied and applied[-1]["rows_after"] != len(after))

    return {
        "log": log,
        "stale_warning": stale,
        "cleaned_path": cleaned_path,
        "target": target or "(none)",
        "rows": (len(before), len(after)),
        "cols": (before.shape[1], after.shape[1]),
        "missing_cells": (int(sum(m.missing_count for m in missingness(before))),
                          int(sum(m.missing_count for m in missingness(after)))),
        "missing_by_col": [(c, miss_b.get(c, 0.0), miss_a.get(c, 0.0))
                           for c in miss_cols],
        "balance": (
            (cb := target and class_balance(before, target)) and cb.proportions,
            (ca := target and class_balance(after, target)) and ca.proportions),
        "verdicts": verdicts,
        "applied": [r for r in log["execution"] if r.get("applied")],
    }


# --------------------------------------------------------------- markdown ---
def render_md(m: dict) -> str:
    log = m["log"]
    s = log["summary"]
    lines = [
        f"# Data cleaning report — `{Path(log['dataset']).name}`",
        f"*Goal: {log['goal']} · target `{m['target']}` · run {log['run_id']}*",
        "",
        f"**{len(log['fixes'])} fixes proposed → {s['applied']} applied, "
        f"{s['VETO']} vetoed, {s['REVISE']} left unresolved.** Every verdict "
        "cites a measured before/after number; vetoed fixes were never "
        "applied to the data.",
        "",
        "## Key findings (profiler)",
        "", "| ID | Severity | Columns | Finding |", "|---|---|---|---|",
    ]
    for f in log["findings"]:
        lines.append(f"| {f['finding_id']} | {f['severity']} | "
                     f"{', '.join(f['columns'])} | {f['summary']} |")

    lines += ["", "## Verdicts", "",
              "| Fix | Action | Verdict | Reason (cites measured impact) |",
              "|---|---|---|---|"]
    for v in m["verdicts"]:
        f = v["fix"]
        _, label = VERDICT_CHIP[v["verdict"]]
        lines.append(f"| {v['fix_id']} | {f['fix_type']}/{f['method']} on "
                     f"`{f['target_column']}` | {label} | {v['reason']} |")

    rb, ra = m["rows"]
    cb_b, cb_a = m["balance"]
    balance_row = ([f"| Class balance ({m['target']}) | {cb_b} | {cb_a} |"]
                   if cb_b and cb_a else [])
    lines += ["", "## Before / after", "",
              "| Metric | Before | After |", "|---|---|---|",
              f"| Rows | {rb} | {ra} |",
              f"| Columns | {m['cols'][0]} | {m['cols'][1]} |",
              f"| Missing cells | {m['missing_cells'][0]} | "
              f"{m['missing_cells'][1]} |",
              *balance_row,
              "", "### Missing values by column (%)", "",
              "| Column | Before | After |", "|---|---|---|"]
    for col, b, a in m["missing_by_col"]:
        lines.append(f"| `{col}` | {b}% | {a}% |")

    lines += ["", "## Applied fixes (in order)", "",
              "| Step | Fix | Rows |", "|---|---|---|"]
    for r in m["applied"]:
        lines.append(f"| {r['step']} | {r['fix']} | "
                     f"{r['rows_before']} → {r['rows_after']} |")
    lines += ["", f"*Full audit trail: `logs/run_{log['run_id']}.json` · "
              f"per-step snapshots: `logs/run_{log['run_id']}_snapshots/`*"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------- html ---
CSS = """
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e;
  --muted: #898781; --grid: #e1e0d9; --baseline: #c3c2b7;
  --border: rgba(11,11,11,0.10);
  --s1: #2a78d6; --s1-light: #9ec5f4; --s2: #008300;
  --good: #0ca30c; --warning: #fab219; --critical: #d03b3b;
  --good-text: #006300;
}
@media (prefers-color-scheme: dark) {
  :root {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #ffffff; --ink-2: #c3c2b7;
    --muted: #898781; --grid: #2c2c2a; --baseline: #383835;
    --border: rgba(255,255,255,0.10);
    --s1: #3987e5; --s1-light: #184f95; --s2: #008300;
    --good-text: #0ca30c;
  }
}
* { box-sizing: border-box; margin: 0; }
body { background: var(--page); color: var(--ink); padding: 32px 16px;
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 920px; margin: 0 auto; display: grid; gap: 20px; }
.card { background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px; padding: 20px 24px; }
h1 { font-size: 22px; } h2 { font-size: 16px; margin-bottom: 12px; }
.sub { color: var(--ink-2); margin-top: 4px; font-size: 13px; }
.lede { margin-top: 12px; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
.tile { background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px; padding: 14px 16px; }
.tile .label { font-size: 12px; color: var(--ink-2); }
.tile .value { font-size: 34px; font-weight: 600; line-height: 1.2; }
.tile .note { font-size: 12px; color: var(--muted); }
table { border-collapse: collapse; width: 100%; font-size: 13.5px; }
th { text-align: left; color: var(--ink-2); font-weight: 600;
  border-bottom: 1px solid var(--baseline); padding: 6px 10px 6px 0; }
td { border-bottom: 1px solid var(--grid); padding: 7px 10px 7px 0;
  vertical-align: top; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
.tablewrap { overflow-x: auto; }
code { font-size: 12.5px; background: var(--page); padding: 1px 5px;
  border-radius: 4px; }
.chip { display: inline-block; font-size: 12px; font-weight: 600;
  padding: 1px 8px; border-radius: 99px; white-space: nowrap; }
.chip-good { color: var(--good-text); border: 1px solid var(--good); }
.chip-critical { color: var(--critical); border: 1px solid var(--critical); }
.chip-warning { color: var(--ink-2); border: 1px solid var(--warning); }
.legend { display: flex; gap: 16px; font-size: 12.5px; color: var(--ink-2);
  margin: 4px 0 14px; }
.key { display: inline-block; width: 10px; height: 10px; border-radius: 99px;
  margin-right: 5px; }
.drow { display: grid; grid-template-columns: 150px 1fr 110px;
  align-items: center; gap: 12px; margin: 10px 0; }
.dlabel { font-size: 13px; color: var(--ink-2); text-align: right;
  overflow-wrap: anywhere; }
.dvals { font-size: 13px; font-variant-numeric: tabular-nums; }
.track { position: relative; height: 18px; border-bottom: 1px solid var(--grid); }
.connector { position: absolute; top: 8px; height: 2px; background: var(--s1-light);
  border-radius: 1px; }
.dot { position: absolute; top: 4px; width: 10px; height: 10px;
  border-radius: 99px; box-shadow: 0 0 0 2px var(--surface); }
.dot.b { background: var(--s1-light); }
.dot.a { background: var(--s1); }
.axis { display: grid; grid-template-columns: 150px 1fr 110px; gap: 12px;
  font-size: 11.5px; color: var(--muted); }
.axis .ticks { display: flex; justify-content: space-between; }
.cbrow { display: grid; grid-template-columns: 60px 1fr; gap: 12px;
  align-items: center; margin: 8px 0; font-size: 13px; color: var(--ink-2); }
.cbar { display: flex; height: 22px; border-radius: 4px; overflow: hidden;
  gap: 2px; background: var(--surface); }
.seg { height: 100%; }
.seg span { font-size: 12px; line-height: 22px; padding-left: 8px;
  color: #ffffff; }
.seg.c1 { background: var(--s1); }
.seg.c2 { background: var(--s2); }
.arrow { color: var(--muted); }
footer { color: var(--muted); font-size: 12.5px; }
"""


def _dumbbell(m: dict) -> str:
    rows = m["missing_by_col"]
    if not rows:
        return "<p class='sub'>No missing values before or after.</p>"
    scale = max(max(b, a) for _, b, a in rows) or 1.0
    axis_max = round(scale)
    out = [
        "<div class='legend'>"
        "<span><span class='key' style='background:var(--s1-light)'></span>"
        "Before</span>"
        "<span><span class='key' style='background:var(--s1)'></span>"
        "After</span></div>"]
    for col, b, a in rows:
        lo, hi = sorted((b, a))
        pct = lambda v: 94 * v / scale  # leave headroom so dots never clip
        out.append(
            f"<div class='drow'><span class='dlabel'>{html.escape(col)}</span>"
            f"<div class='track'>"
            f"<div class='connector' style='left:{pct(lo):.1f}%;"
            f"width:{max(pct(hi) - pct(lo), 0.1):.1f}%'></div>"
            f"<span class='dot b' style='left:{pct(b):.1f}%' "
            f"title='{html.escape(col)} before: {b}% missing'></span>"
            f"<span class='dot a' style='left:{pct(a):.1f}%' "
            f"title='{html.escape(col)} after: {a}% missing'></span></div>"
            f"<span class='dvals'>{b}% <span class='arrow'>→</span> {a}%"
            "</span></div>")
    out.append(f"<div class='axis'><span></span><div class='ticks'>"
               f"<span>0%</span><span>{axis_max}% missing</span></div>"
               f"<span></span></div>")
    return "".join(out)


def _balance_bars(m: dict) -> str:
    cb_b, cb_a = m["balance"]
    if not (cb_b and cb_a):
        return ("<p class='sub'>Target is not a classification column — "
                "class balance not applicable.</p>")
    classes = sorted(cb_b, key=lambda k: -cb_b[k])[:2]
    target = html.escape(m["target"])
    out = [f"<div class='legend'>"]
    for i, cls in enumerate(classes, 1):
        out.append(f"<span><span class='key' style='background:var(--s{i})'>"
                   f"</span>{target} = {html.escape(cls)}</span>")
    out.append("</div>")
    for label, props in (("Before", cb_b), ("After", cb_a)):
        out.append(f"<div class='cbrow'><span>{label}</span>"
                   f"<div class='cbar'>")
        for i, cls in enumerate(classes, 1):
            w = 100 * props.get(cls, 0)
            inner = (f"<span>{w:.1f}%</span>" if w >= 15 else "")
            out.append(f"<div class='seg c{i}' style='width:{w:.1f}%' "
                       f"title='{label}: {target}={html.escape(cls)} "
                       f"{w:.1f}%'>{inner}</div>")
        out.append("</div></div>")
    return "".join(out)


def render_html(m: dict) -> str:
    log = m["log"]
    s = log["summary"]
    n_prop = len(log["fixes"])

    findings_rows = "".join(
        f"<tr><td>{f['finding_id']}</td><td>{f['severity'].upper()}</td>"
        f"<td>{html.escape(', '.join(f['columns']))}</td>"
        f"<td>{html.escape(f['summary'])}</td></tr>"
        for f in log["findings"]) or (
        "<tr><td colspan='4'>Not recorded in this run log — regenerate from "
        "a fresh run.</td></tr>")

    stale_note = ("<div class='card'><p><strong>⚠ Warning:</strong> the "
                  "cleaned CSV on disk does not match this run log (row "
                  "counts differ) — it was likely overwritten by a newer "
                  "run. Before/after numbers below may be mixed across "
                  "runs.</p></div>" if m["stale_warning"] else "")

    verdict_rows = "".join(
        f"<tr><td>{v['fix_id']}</td>"
        f"<td>{html.escape(v['fix']['fix_type'] + '/' + v['fix']['method'])}"
        f" on <code>{html.escape(v['fix']['target_column'])}</code></td>"
        f"<td><span class='chip {VERDICT_CHIP[v['verdict']][0]}'>"
        f"{VERDICT_CHIP[v['verdict']][1]}</span></td>"
        f"<td>{html.escape(v['reason'])}</td></tr>"
        for v in m["verdicts"])

    applied_rows = "".join(
        f"<tr><td class='num'>{r['step']}</td>"
        f"<td>{html.escape(r['fix'])}</td>"
        f"<td class='num'>{r['rows_before']} → {r['rows_after']}</td></tr>"
        for r in m["applied"])

    rb, ra = m["rows"]
    mb, ma = m["missing_cells"]
    return f"""<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cleaning report — {html.escape(Path(log['dataset']).name)}</title>
<style>{CSS}</style></head><body><main>

<div class="card"><h1>Self-auditing cleaning report</h1>
<p class="sub">{html.escape(Path(log['dataset']).name)} · goal:
{html.escape(log['goal'])} · target <code>{html.escape(m['target'])}</code>
· run {log['run_id']}</p>
<p class="lede"><strong>{n_prop} fixes proposed — {s['applied']} applied,
{s['VETO']} vetoed.</strong> Every verdict below cites a number measured by
applying the fix to a copy of the data first. Vetoed fixes were never
applied: this pipeline is designed to say no.</p></div>
{stale_note}
<div class="kpis">
<div class="tile"><div class="label">Fixes proposed</div>
<div class="value">{n_prop}</div><div class="note">by Proposer agent</div></div>
<div class="tile"><div class="label">Applied</div>
<div class="value">{s['applied']}</div><div class="note">approved by
Skeptic</div></div>
<div class="tile"><div class="label">Vetoed</div>
<div class="value">{s['VETO']}</div><div class="note">blocked, with measured
reason</div></div>
<div class="tile"><div class="label">Unresolved</div>
<div class="value">{s['REVISE']}</div><div class="note">revise requested, not
applied</div></div>
</div>

<div class="card"><h2>Key findings (what the profiler measured)</h2>
<div class="tablewrap"><table>
<tr><th>ID</th><th>Severity</th><th>Columns</th><th>Finding</th></tr>
{findings_rows}</table></div></div>

<div class="card"><h2>Every fix and its verdict</h2>
<div class="tablewrap"><table>
<tr><th>Fix</th><th>Action</th><th>Verdict</th>
<th>Reason (cites measured impact)</th></tr>
{verdict_rows}</table></div></div>

<div class="card"><h2>Missing values by column — before → after</h2>
{_dumbbell(m)}</div>

<div class="card"><h2>Class balance ({html.escape(m['target'])}) —
unchanged is the point</h2>
{_balance_bars(m)}
<p class="sub">Resampling fixes that would have shifted this distribution
were vetoed; rebalancing was done by sample weight instead, when approved.</p>
</div>

<div class="card"><h2>Dataset shape</h2>
<div class="tablewrap"><table>
<tr><th>Metric</th><th class="num">Before</th><th class="num">After</th></tr>
<tr><td>Rows</td><td class="num">{rb}</td><td class="num">{ra}</td></tr>
<tr><td>Columns</td><td class="num">{m['cols'][0]}</td>
<td class="num">{m['cols'][1]}</td></tr>
<tr><td>Missing cells</td><td class="num">{mb}</td>
<td class="num">{ma}</td></tr>
</table></div></div>

<div class="card"><h2>Applied fixes, in order</h2>
<div class="tablewrap"><table>
<tr><th class="num">Step</th><th>Fix</th><th class="num">Rows</th></tr>
{applied_rows}</table></div></div>

<footer>Cleaned data: <code>{html.escape(str(m['cleaned_path']))}</code> ·
full audit trail: <code>logs/run_{log['run_id']}.json</code> ·
per-step snapshots: <code>logs/run_{log['run_id']}_snapshots/</code></footer>
</main></body></html>
"""


# -------------------------------------------------------------------- api ---
def generate(log_path: str | Path) -> tuple[Path, Path]:
    m = collect(Path(log_path))
    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    run_id = m["log"]["run_id"]
    html_path = out_dir / f"report_{run_id}.html"
    md_path = out_dir / f"report_{run_id}.md"
    html_path.write_text(render_html(m))
    md_path.write_text(render_md(m))
    return html_path, md_path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m pipeline.reporter logs/run_<ts>.json")
    h, md = generate(sys.argv[1])
    print(f"report -> {h}\nreport -> {md}")
