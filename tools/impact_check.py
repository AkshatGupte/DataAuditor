"""Measure what a candidate fix would actually do, on a copy of the data.

Pure computation — the Skeptic LLM reasons over this output but never
produces any of these numbers itself.
"""
from __future__ import annotations

import pandas as pd
from pandas.api.types import is_numeric_dtype
from scipy import stats

from tools.apply_fix import apply_fix
from tools.schema import CandidateFix, ImpactReport


def _class_stats(df: pd.DataFrame, target: str
                 ) -> tuple[float | None, float | None]:
    vc = df[target].value_counts(normalize=True)
    if not (2 <= len(vc) <= 20):  # not a usable classification target
        return None, None
    return round(100 * float(vc.min()), 2), round(float(vc.max() / vc.min()), 2)


def _numeric(s: pd.Series) -> pd.Series:
    if is_numeric_dtype(s):
        return s.dropna()
    cleaned = (s.astype(str).str.strip()
               .str.replace(",", "", regex=False).replace("", None))
    return pd.to_numeric(cleaned, errors="coerce").dropna()


def impact_check(df: pd.DataFrame, fix: CandidateFix,
                 target: str | None) -> ImpactReport:
    try:
        after = apply_fix(df, fix)
    except Exception as e:
        return ImpactReport(fix_id=fix.fix_id, applied_ok=False,
                            error=f"{type(e).__name__}: {e}",
                            rows_before=len(df), rows_after=len(df))

    r = ImpactReport(fix_id=fix.fix_id, applied_ok=True,
                     rows_before=len(df), rows_after=len(after),
                     no_change=after.equals(df))

    if target is not None:
        r.minority_pct_before, r.imbalance_before = _class_stats(df, target)
        r.minority_pct_after, r.imbalance_after = _class_stats(after, target)

    # distribution shift of the fixed column itself (numeric fixes only)
    before_vals = _numeric(df[fix.target_column])
    after_vals = _numeric(after[fix.target_column])
    if len(before_vals) > 2 and len(after_vals) > 2 and before_vals.nunique() > 1:
        r.col_mean_before = round(float(before_vals.mean()), 3)
        r.col_mean_after = round(float(after_vals.mean()), 3)
        r.col_std_before = round(float(before_vals.std()), 3)
        r.col_std_after = round(float(after_vals.std()), 3)
        ks = stats.ks_2samp(before_vals, after_vals)
        r.ks_stat = round(float(ks.statistic), 4)
        r.ks_pvalue = round(float(ks.pvalue), 4)

    # group composition shift: does the fix change WHO is in the dataset?
    for col in df.columns:
        if col == fix.target_column or is_numeric_dtype(df[col]):
            continue
        if df[col].nunique() > 20:
            continue
        b = df[col].value_counts(normalize=True)
        a = after[col].value_counts(normalize=True)
        shift = 100 * float((b.reindex(b.index.union(a.index), fill_value=0)
                             - a.reindex(b.index.union(a.index), fill_value=0)
                             ).abs().max())
        if shift >= 0.5:
            r.categorical_shift_pp[col] = round(shift, 2)

    return r
