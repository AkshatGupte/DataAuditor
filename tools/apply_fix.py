"""Apply a CandidateFix to a DataFrame, returning a modified COPY.

Shared by the Skeptic (impact measurement on throwaway copies) and the
Executor (final application of approved fixes). Resampling is seeded so
Skeptic measurements match what the Executor later applies.
"""
from __future__ import annotations

import pandas as pd

from tools.schema import CandidateFix

RNG_SEED = 0


def _iqr_bounds(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def apply_fix(df: pd.DataFrame, fix: CandidateFix) -> pd.DataFrame:
    df = df.copy()
    col = fix.target_column
    m = fix.method

    if fix.fix_type == "imputation":
        if m == "drop_rows":
            return df.dropna(subset=[col])
        if m == "mean":
            value = df[col].mean()
        elif m == "median":
            value = df[col].median()
        elif m == "mode":
            value = df[col].mode().iloc[0]
        else:
            raise ValueError(f"unknown imputation method {m!r}")
        df[col] = df[col].fillna(value)
        return df

    if fix.fix_type == "outlier_handling":
        s = pd.to_numeric(df[col], errors="coerce")
        lo, hi = _iqr_bounds(s)
        if m == "cap_to_iqr":
            df[col] = s.clip(lo, hi)
            return df
        if m == "remove_rows":
            return df[s.isna() | ((s >= lo) & (s <= hi))]
        if m == "flag_column":
            df[f"{col}_outlier"] = (s < lo) | (s > hi)
            return df
        raise ValueError(f"unknown outlier method {m!r}")

    if fix.fix_type == "encoding_fix":
        df[col] = df[col].replace(fix.params.get("mapping", {}))
        return df

    if fix.fix_type == "dtype_conversion":
        cleaned = (df[col].astype(str).str.strip()
                   .str.replace(",", "", regex=False).replace("", None))
        df[col] = pd.to_numeric(cleaned, errors="coerce")
        return df

    if fix.fix_type == "class_rebalancing":
        counts = df[col].value_counts()
        minority, majority = counts.idxmin(), counts.idxmax()
        if m == "oversample":
            extra = df[df[col] == minority].sample(
                n=int(counts.max() - counts.min()), replace=True,
                random_state=RNG_SEED)
            return pd.concat([df, extra], ignore_index=True)
        if m == "undersample":
            majority_kept = df[df[col] == majority].sample(
                n=int(counts.min()), random_state=RNG_SEED)
            return pd.concat([majority_kept, df[df[col] != majority]],
                             ignore_index=True)
        if m == "reweight":
            df["sample_weight"] = df[col].map(counts.max() / counts)
            return df
        raise ValueError(f"unknown rebalancing method {m!r}")

    raise ValueError(f"unsupported fix_type {fix.fix_type!r}")
