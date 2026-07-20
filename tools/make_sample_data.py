"""Generate data/sample.csv — a synthetic customer-churn dataset that
deliberately contains all four issue types the pipeline must catch:

1. Missing values        -> age, monthly_charges
2. Outliers              -> age (impossible ages), tenure_months (extreme)
3. Inconsistent encoding -> gender ("Male"/"male"/"M"/...), has_partner
4. Class imbalance       -> churn target (~12% positive)

Plus a dtype issue: total_charges stored as text with blanks and thousands
separators, so it loads as a string column instead of numeric.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 600


def main() -> None:
    tenure = RNG.integers(1, 72, N).astype(float)
    monthly = np.round(RNG.normal(65, 25, N).clip(15, 160), 2)
    age = RNG.integers(18, 80, N).astype(float)

    churn = (RNG.random(N) < 0.12).astype(int)

    gender = RNG.choice(["Male", "male", "M", "Female", "female", "F"], N,
                        p=[0.30, 0.10, 0.08, 0.32, 0.12, 0.08])
    partner = RNG.choice(["Yes", "yes", "Y", "No", "no", "N"], N,
                         p=[0.25, 0.10, 0.05, 0.35, 0.15, 0.10])
    contract = RNG.choice(["Month-to-month", "One year", "Two year"], N,
                          p=[0.55, 0.25, 0.20])

    # Outliers: impossible ages and extreme tenures
    age[RNG.choice(N, 8, replace=False)] = RNG.choice([190, 220, 250, -3], 8)
    tenure[RNG.choice(N, 6, replace=False)] = RNG.choice([400, 500, 999], 6)

    # Missing values: ~8% of age, ~12% of monthly_charges
    age[RNG.choice(N, int(N * 0.08), replace=False)] = np.nan
    monthly[RNG.choice(N, int(N * 0.12), replace=False)] = np.nan

    # total_charges as messy text: thousands separators plus blank cells
    total = tenure * np.nan_to_num(monthly, nan=65.0)
    total_str = [f"{v:,.2f}" for v in total]
    for i in RNG.choice(N, 15, replace=False):
        total_str[i] = " "

    df = pd.DataFrame({
        "customer_id": [f"C{10000 + i}" for i in range(N)],
        "age": age,
        "gender": gender,
        "has_partner": partner,
        "contract_type": contract,
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "total_charges": total_str,
        "churn": churn,
    })

    out = Path(__file__).resolve().parent.parent / "data" / "sample.csv"
    df.to_csv(out, index=False)
    print(f"wrote {out} ({len(df)} rows)")
    print(df.head())


if __name__ == "__main__":
    main()
