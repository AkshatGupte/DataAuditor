"""Reporter: turns a run log into a human-readable report (HTML + Markdown).

Numbers and reasons come straight from the run log. Chart inclusion is
CURATED: code computes materiality metrics for every candidate chart, an
LLM decides which ones earn reader attention (immaterial changes get no
chart), with a deterministic threshold fallback when no API key is set.
Regenerate any time:

    python -m pipeline.reporter logs/run_<ts>.json
"""
from __future__ import annotations

import html
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from tools.impact_check import _numeric
from tools.profile import class_balance, missingness

VERDICT_CHIP = {  # status colors are reserved; icon + label, never color alone
    "APPROVE": ("chip-good", "✓ Approved"),
    "VETO": ("chip-critical", "✗ Vetoed"),
    "REVISE": ("chip-warning", "↻ Revise (unresolved)"),
}


# ---------------------------------------------------------------- metrics ---
def _col_stats(vals: pd.Series) -> dict:
    out = {"mean": round(float(vals.mean()), 3),
           "std": round(float(vals.std()), 3), "skew": None}
    if len(vals) > 2 and vals.std() > 0:
        out["skew"] = round(float(sps.skew(vals, bias=False)), 2)
    return out


def _distribution_data(before: pd.DataFrame, after: pd.DataFrame,
                       applied_fixes: list[dict]) -> tuple[list, list]:
    """Histogram + skewness data for numeric columns an applied fix actually
    modified, and variant-consolidation data for encoding fixes."""
    numeric_cols, encoding_cols = [], []
    for f in applied_fixes:
        col = f["target_column"]
        if f["fix_type"] == "encoding_fix":
            encoding_cols.append(col)
        elif f["fix_type"] in ("imputation", "dtype_conversion") or (
                f["fix_type"] == "outlier_handling"
                and f["method"] != "flag_column"):
            numeric_cols.append(col)

    dists = []
    for col in dict.fromkeys(numeric_cols):  # dedupe, keep order
        b, a = _numeric(before[col]), _numeric(after[col])
        if len(b) < 3 or len(a) < 3 or b.min() == b.max():
            continue
        lo = float(min(b.min(), a.min()))
        hi = float(max(b.max(), a.max()))
        cb, edges = np.histogram(b, bins=18, range=(lo, hi))
        ca, _ = np.histogram(a, bins=18, range=(lo, hi))
        dists.append({
            "col": col, "edges": edges.tolist(),
            "before_counts": cb.tolist(), "after_counts": ca.tolist(),
            "ymax": int(max(cb.max(), ca.max())) or 1,
            "before": _col_stats(b), "after": _col_stats(a)})

    cats = []
    for col in dict.fromkeys(encoding_cols):
        vb = before[col].value_counts().head(8)
        va = after[col].value_counts().head(8)
        cats.append({
            "col": col,
            "before": [(str(k), int(v)) for k, v in vb.items()],
            "after": [(str(k), int(v)) for k, v in va.items()],
            "max": int(max(vb.max(), va.max()))})
    return dists, cats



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

    applied_fixes = [fix_by_id[r["fix_id"]] for r in applied
                     if r["fix_id"] in fix_by_id]
    dists, cats = _distribution_data(before, after, applied_fixes)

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
        "applied": applied,
        "dists": dists,
        "cats": cats,
    }


# ------------------------------------------------------------- curation ----
def _chart_candidates(m: dict) -> list[dict]:
    """Every chart the report COULD show, with the metrics that say whether
    the change it depicts is material. The curator judges these numbers."""
    cands = []
    for d in m["dists"]:
        b, a = d["before"], d["after"]
        mean_shift = round(100 * abs(a["mean"] - b["mean"])
                           / (abs(b["mean"]) or 1), 2)
        std_shift = round(100 * abs(a["std"] - b["std"])
                          / (abs(b["std"]) or 1), 2)
        skew_delta = (None if b["skew"] is None or a["skew"] is None
                      else round(abs(a["skew"] - b["skew"]), 2))
        cands.append({
            "chart_id": f"hist:{d['col']}", "kind": "histogram_pair",
            "column": d["col"], "mean_shift_pct": mean_shift,
            "std_shift_pct": std_shift, "skew_delta": skew_delta,
            "skew_before": b["skew"], "skew_after": a["skew"]})
    for c in m["cats"]:
        cands.append({
            "chart_id": f"encoding:{c['col']}", "kind": "encoding_bars",
            "column": c["col"], "variants_before": len(c["before"]),
            "variants_after": len(c["after"])})
    if m["missing_by_col"]:
        total_b = sum(b for _, b, _ in m["missing_by_col"])
        total_a = sum(a for _, _, a in m["missing_by_col"])
        cands.append({
            "chart_id": "missingness", "kind": "dumbbell",
            "columns_affected": len(m["missing_by_col"]),
            "total_missing_pct_before": round(total_b, 2),
            "total_missing_pct_after": round(total_a, 2)})
    cb_b, cb_a = m["balance"]
    if cb_b and cb_a:
        shift = round(100 * max(abs(cb_b.get(k, 0) - cb_a.get(k, 0))
                                for k in cb_b), 2)
        rebal_fixes = [v for v in m["verdicts"]
                       if v["fix"]["fix_type"] == "class_rebalancing"]
        cands.append({
            "chart_id": "class_balance", "kind": "stacked_bars",
            "max_shift_pp": shift,
            "rebalancing_fixes_reviewed": len(rebal_fixes),
            "note": "an UNCHANGED balance is itself evidence when "
                    "rebalancing fixes were vetoed"})
    return cands


def _heuristic_decisions(cands: list[dict]) -> dict[str, str]:
    """No-LLM fallback: include only materially-changed charts."""
    out = {}
    for c in cands:
        if c["kind"] == "histogram_pair":
            if ((c["skew_delta"] or 0) >= 0.3 or c["mean_shift_pct"] >= 5
                    or c["std_shift_pct"] >= 10):
                out[c["chart_id"]] = "material distribution change"
        elif c["kind"] == "encoding_bars":
            if c["variants_before"] - c["variants_after"] >= 2:
                out[c["chart_id"]] = "several variants consolidated"
        elif c["kind"] == "dumbbell":
            if abs(c["total_missing_pct_before"]
                   - c["total_missing_pct_after"]) >= 1:
                out[c["chart_id"]] = "missingness materially reduced"
        elif c["kind"] == "stacked_bars":
            if c["rebalancing_fixes_reviewed"] > 0 or c["max_shift_pp"] >= 1:
                out[c["chart_id"]] = "target distribution was at stake"
    return out


def curate_charts(m: dict) -> dict[str, str]:
    """Return {chart_id: caption} for charts that earn their place."""
    cands = _chart_candidates(m)
    if not cands:
        return {}
    if not os.environ.get("OPENAI_API_KEY"):
        return _heuristic_decisions(cands)
    try:
        from openai import OpenAI
        from pydantic import BaseModel

        class Decision(BaseModel):
            chart_id: str
            include: bool
            caption: str

        class Curation(BaseModel):
            decisions: list[Decision]

        log = m["log"]
        resp = OpenAI().chat.completions.parse(
            model=os.environ.get("REPORTER_MODEL", "gpt-4o-mini"),
            messages=[
                {"role": "system", "content":
                    "You curate charts for a data-cleaning report. Charts "
                    "cost reader attention: include one ONLY when it shows "
                    "a change a sentence or table cannot convey as fast — "
                    "a real shape change, a meaningful consolidation, or a "
                    "deliberate non-change that proves a veto mattered. "
                    "Trivial or immaterial changes get include=false. For "
                    "included charts write a one-line caption saying what "
                    "the reader should notice, citing a number."},
                {"role": "user", "content":
                    f"Cleaning goal: {log.get('goal', '')} · intent: "
                    f"{log.get('intent', 'general')}\nCandidate charts "
                    f"with measured materiality:\n{json.dumps(cands)}"},
            ],
            response_format=Curation,
        )
        decided = {d.chart_id: d.caption
                   for d in resp.choices[0].message.parsed.decisions
                   if d.include}
        # the curator picks among real candidates only — no inventing ids
        return {cid: cap for cid, cap in decided.items()
                if any(c["chart_id"] == cid for c in cands)}
    except Exception as e:
        print(f"  (chart curation failed, using heuristic: {e})")
        return _heuristic_decisions(cands)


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

    if m["dists"]:
        lines += ["", "### Distribution changes in modified columns", "",
                  "| Column | Mean | Std | Skewness |", "|---|---|---|---|"]
        for d in m["dists"]:
            b, a = d["before"], d["after"]
            lines.append(
                f"| `{d['col']}` | {b['mean']} → {a['mean']} | "
                f"{b['std']} → {a['std']} | {b['skew']} → {a['skew']} |")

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
.histblock { margin: 18px 0 6px; }
.histblock h3 { font-size: 14px; margin-bottom: 2px; }
.histblock .skewline { font-size: 12.5px; color: var(--ink-2);
  margin-bottom: 8px; }
.histpair { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
.histpanel .cap { font-size: 12px; color: var(--muted); margin-bottom: 2px; }
.hist { width: 100%; height: auto; display: block; }
.statline { font-size: 11.5px; color: var(--muted); margin-top: 2px;
  font-variant-numeric: tabular-nums; }
.xlabels { display: flex; justify-content: space-between; font-size: 11px;
  color: var(--muted); }
.catblock { margin: 16px 0 4px; }
.catblock h3 { font-size: 14px; margin-bottom: 8px; }
.catrow { display: grid; grid-template-columns: 110px 1fr 52px; gap: 10px;
  align-items: center; margin: 4px 0; font-size: 12.5px; }
.catrow .lbl { color: var(--ink-2); text-align: right;
  overflow-wrap: anywhere; }
.catrow .bartrack { height: 14px; }
.catrow .bar { height: 100%; border-radius: 0 3px 3px 0; }
.catrow .cnt { color: var(--muted); font-variant-numeric: tabular-nums; }
.catcap { font-size: 12px; color: var(--muted); margin: 10px 0 4px; }
footer { color: var(--muted); font-size: 12.5px; }
"""


def _hist_svg(counts: list[int], edges: list[float], ymax: int,
              color: str, col: str, label: str) -> str:
    w, h, base = 320, 96, 92
    n = len(counts)
    step = w / n
    bars = []
    for i, c in enumerate(counts):
        bh = base * c / ymax
        bars.append(
            f"<rect x='{i * step + 1:.1f}' y='{base - bh:.1f}' "
            f"width='{step - 2:.1f}' height='{bh:.1f}' fill='{color}' "
            f"rx='2'><title>{html.escape(col)} {label} "
            f"[{edges[i]:.4g}–{edges[i + 1]:.4g}]: {c} rows</title></rect>")
    return (f"<svg class='hist' viewBox='0 0 {w} {h}' role='img' "
            f"aria-label='{html.escape(col)} {label} histogram'>"
            + "".join(bars)
            + f"<line x1='0' y1='{base}' x2='{w}' y2='{base}' "
              f"stroke='var(--baseline)' stroke-width='1'/></svg>")


def _histograms(m: dict) -> str:
    charts = m["charts"]
    dists = [d for d in m["dists"] if f"hist:{d['col']}" in charts]
    if not dists:
        return ""
    def statline(s):
        skew = "n/a" if s["skew"] is None else s["skew"]
        return f"mean {s['mean']} · std {s['std']} · skew {skew}"
    blocks = []
    for d in dists:
        skew_b, skew_a = d["before"]["skew"], d["after"]["skew"]
        skew_note = ("" if skew_b is None or skew_a is None else
                     f"skewness {skew_b} <span class='arrow'>→</span> "
                     f"{skew_a}")
        panels = ""
        for label, counts, color in (
                ("Before", d["before_counts"], "var(--s1-light)"),
                ("After", d["after_counts"], "var(--s1)")):
            panels += (
                f"<div class='histpanel'><div class='cap'>{label}</div>"
                + _hist_svg(counts, d["edges"], d["ymax"], color,
                            d["col"], label.lower())
                + f"<div class='xlabels'><span>{d['edges'][0]:.4g}</span>"
                  f"<span>{d['edges'][-1]:.4g}</span></div>"
                + f"<div class='statline'>"
                  f"{statline(d['before' if label == 'Before' else 'after'])}"
                  f"</div></div>")
        caption = html.escape(charts.get(f"hist:{d['col']}", ""))
        blocks.append(
            f"<div class='histblock'><h3><code>{html.escape(d['col'])}"
            f"</code></h3><div class='skewline'>{skew_note}"
            f"{' — ' + caption if caption else ''}</div>"
            f"<div class='histpair'>{panels}</div></div>")
    return ("<div class='card'><h2>Distributions of modified columns — "
            "before → after</h2><p class='sub'>Same x-scale and y-scale "
            "on both sides, so shape changes are real, not axis tricks.</p>"
            + "".join(blocks) + "</div>")


def _cat_consolidation(m: dict) -> str:
    cats = [c for c in m["cats"] if f"encoding:{c['col']}" in m["charts"]]
    if not cats:
        return ""
    blocks = []
    for c in cats:
        rows = ""
        for cap, items, color in (("Raw values before", c["before"],
                                   "var(--s1-light)"),
                                  ("After normalization", c["after"],
                                   "var(--s1)")):
            rows += f"<div class='catcap'>{cap}</div>"
            for label, count in items:
                w = 100 * count / c["max"]
                rows += (f"<div class='catrow'>"
                         f"<span class='lbl'>{html.escape(label)}</span>"
                         f"<div class='bartrack'><div class='bar' "
                         f"style='width:{w:.1f}%;background:{color}' "
                         f"title='{html.escape(label)}: {count} rows'>"
                         f"</div></div>"
                         f"<span class='cnt'>{count}</span></div>")
        blocks.append(f"<div class='catblock'><h3><code>"
                      f"{html.escape(c['col'])}</code></h3>{rows}</div>")
    return ("<div class='card'><h2>Encoding fixes — variants consolidated"
            "</h2>" + "".join(blocks) + "</div>")


def _missingness_card(m: dict) -> str:
    caption = m["charts"].get("missingness")
    if not caption:
        return ""
    return (f"<div class='card'><h2>Missing values by column — before → "
            f"after</h2><p class='sub'>{html.escape(caption)}</p>"
            + _dumbbell(m) + "</div>")


def _balance_card(m: dict) -> str:
    caption = m["charts"].get("class_balance")
    if not caption:
        return ""
    return (f"<div class='card'><h2>Class balance "
            f"({html.escape(m['target'])})</h2>"
            f"<p class='sub'>{html.escape(caption)}</p>"
            + _balance_bars(m) + "</div>")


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

{_missingness_card(m)}

{_histograms(m)}

{_cat_consolidation(m)}

{_balance_card(m)}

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

<footer>Charts are curated for materiality: {len(m['charts'])} shown of
{len(_chart_candidates(m))} candidates — immaterial changes are reported in
tables only. · Cleaned data:
<code>{html.escape(str(m['cleaned_path']))}</code> ·
full audit trail: <code>logs/run_{log['run_id']}.json</code> ·
per-step snapshots: <code>logs/run_{log['run_id']}_snapshots/</code></footer>
</main></body></html>
"""


# -------------------------------------------------------------------- api ---
def generate(log_path: str | Path) -> tuple[Path, Path]:
    m = collect(Path(log_path))
    m["charts"] = curate_charts(m)
    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    run_id = m["log"]["run_id"]
    html_path = out_dir / f"report_{run_id}.html"
    md_path = out_dir / f"report_{run_id}.md"
    html_path.write_text(render_html(m))
    md_path.write_text(render_md(m))
    return html_path, md_path


if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()
    if len(sys.argv) != 2:
        sys.exit("usage: python -m pipeline.reporter logs/run_<ts>.json")
    h, md = generate(sys.argv[1])
    print(f"report -> {h}\nreport -> {md}")
