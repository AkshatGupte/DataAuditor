"""Pure-Python profiling functions — no LLM involved. Each returns plain
dicts/lists so they can double as OpenAI tool-call results."""
from __future__ import annotations

import pandas as pd
from pandas.api.types import is_numeric_dtype

from tools.schema import (
    ClassBalance,
    ColumnMissingness,
    CorrelationPair,
    DtypeIssue,
    EncodingIssue,
    OutlierStat,
)


def missingness(df: pd.DataFrame) -> list[ColumnMissingness]:
    out = []
    for col in df.columns:
        # blank/whitespace strings count as missing too
        series = df[col]
        n_missing = int(series.isna().sum())
        if not is_numeric_dtype(series):
            n_missing += int(series.astype(str).str.strip().eq("").sum())
        if n_missing:
            out.append(ColumnMissingness(
                column=col,
                missing_count=n_missing,
                missing_pct=round(100 * n_missing / len(df), 2),
            ))
    return sorted(out, key=lambda m: m.missing_pct, reverse=True)


def outliers_iqr(df: pd.DataFrame, k: float = 1.5) -> list[OutlierStat]:
    out = []
    for col in df.select_dtypes(include="number").columns:
        s = df[col].dropna()
        # skip binary/constant columns and samples too small for IQR to mean anything
        if s.nunique() <= 2 or len(s) < 10:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        mask = (s < lo) | (s > hi)
        if mask.any():
            out.append(OutlierStat(
                column=col,
                count=int(mask.sum()),
                pct=round(100 * mask.sum() / len(df), 2),
                lower_bound=round(float(lo), 2),
                upper_bound=round(float(hi), 2),
                example_values=[float(v) for v in s[mask].head(5)],
            ))
    return out


def dtype_issues(df: pd.DataFrame) -> list[DtypeIssue]:
    """Flag non-numeric columns whose values are mostly parseable as numbers."""
    out = []
    for col in df.columns:
        s = df[col]
        if is_numeric_dtype(s):
            continue
        cleaned = s.astype(str).str.strip().str.replace(",", "", regex=False)
        cleaned = cleaned.replace("", None)
        parsed = pd.to_numeric(cleaned, errors="coerce")
        non_blank = cleaned.notna().sum()
        if non_blank == 0:
            continue
        rate = float(parsed.notna().sum() / non_blank)
        if rate > 0.9:
            out.append(DtypeIssue(
                column=col,
                stored_dtype=str(s.dtype),
                issue="numeric data stored as text",
                parseable_pct=round(100 * rate, 2),
            ))
    return out


def encoding_issues(df: pd.DataFrame) -> list[EncodingIssue]:
    """Find categorical columns where values differ only by case/abbreviation."""
    ABBREV = {"m": "male", "f": "female", "y": "yes", "n": "no"}
    out = []
    for col in df.columns:
        s = df[col]
        if is_numeric_dtype(s) or s.nunique() > 20:
            continue
        groups: dict[str, list[str]] = {}
        for raw in s.dropna().unique():
            canon = str(raw).strip().lower()
            canon = ABBREV.get(canon, canon)
            groups.setdefault(canon, []).append(str(raw))
        conflicting = {c: v for c, v in groups.items() if len(v) > 1}
        if conflicting:
            out.append(EncodingIssue(column=col, variant_groups=conflicting))
    return out


def class_balance(df: pd.DataFrame, target: str) -> ClassBalance | None:
    """None when the target isn't a usable classification column:
    single-class, near-continuous (>20 classes), or entirely missing."""
    counts = df[target].value_counts()
    if not (2 <= len(counts) <= 20):
        return None
    props = df[target].value_counts(normalize=True)
    return ClassBalance(
        target=target,
        counts={str(k): int(v) for k, v in counts.items()},
        proportions={str(k): round(float(v), 4) for k, v in props.items()},
        imbalance_ratio=round(float(counts.max() / counts.min()), 2),
    )


def correlations(df: pd.DataFrame, threshold: float = 0.3) -> list[CorrelationPair]:
    num = df.select_dtypes(include="number")
    corr = num.corr(numeric_only=True)
    out = []
    cols = list(corr.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = float(corr.loc[a, b])
            if abs(r) >= threshold:
                out.append(CorrelationPair(column_a=a, column_b=b,
                                           pearson_r=round(r, 3)))
    return sorted(out, key=lambda p: abs(p.pearson_r), reverse=True)
