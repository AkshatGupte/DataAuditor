"""Executor: applies ONLY Skeptic-approved fixes, in approval order.

Pure code, no LLM — by the time a fix reaches here it has been proposed,
validated, impact-measured, and approved; executing it is mechanical.
A dataset snapshot is written after every fix so any step can be audited
or rolled back.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from tools.apply_fix import apply_fix
from tools.schema import CandidateFix


class Executor:
    def __init__(self, df: pd.DataFrame, snapshot_dir: Path):
        self.df = df
        self.snapshot_dir = snapshot_dir
        snapshot_dir.mkdir(parents=True, exist_ok=True)

    def apply(self, fixes: list[CandidateFix]
              ) -> tuple[pd.DataFrame, list[dict]]:
        df = self.df
        records = []
        for step, fix in enumerate(fixes, 1):
            rec = {"step": step, "fix_id": fix.fix_id,
                   "fix": f"{fix.fix_type}/{fix.method} on {fix.target_column}",
                   "rows_before": len(df)}
            try:
                df = apply_fix(df, fix)
                snap = self.snapshot_dir / f"{step:02d}_{fix.fix_id}.csv"
                df.to_csv(snap, index=False)
                rec.update(applied=True, rows_after=len(df),
                           snapshot=str(snap))
            except Exception as e:
                # an approved fix failing to apply is a bug worth surfacing,
                # but one bad fix must not abort the rest of the run
                rec.update(applied=False, rows_after=len(df),
                           error=f"{type(e).__name__}: {e}")
            records.append(rec)
        return df, records
