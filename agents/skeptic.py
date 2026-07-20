"""Skeptic agent: the pipeline's power to say NO.

For every candidate fix, tools/impact_check.py measures real before/after
deltas on a copy of the dataset. The LLM's only job is to judge those
numbers — every verdict reason must cite one. Verdicts:
  APPROVE — safe to apply
  VETO    — would distort the data; number says why
  REVISE  — right idea, unsafe parameters; sent back to the Proposer once
"""
from __future__ import annotations

import json
import os

import pandas as pd
from pydantic import BaseModel

from tools.impact_check import impact_check
from tools.schema import CandidateFix, ImpactReport, Verdict

MODEL = os.environ.get("SKEPTIC_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = """You are the Skeptic agent in a data-cleaning pipeline.
You receive candidate fixes together with MEASURED before/after impact
numbers (computed with pandas/scipy on a copy of the data — not estimates).
Issue one verdict per fix.

Rules:
- Every reason MUST cite at least one specific number from that fix's
  impact report. Never argue from general principles alone.
- VETO a fix that distorts the data, e.g.: minority class share drops
  notably (more than ~1.5 percentage points), a group's composition shifts
  more than ~2pp (categorical_shift_pp), the column distribution changes
  significantly where it shouldn't (ks_pvalue < 0.05 alongside data loss),
  or applied_ok is false.
- REVISE when the intent is right but the parameters are unsafe — give a
  concrete revision_note (e.g. "cap outliers instead of removing rows").
- When several fixes are ALTERNATIVES for the same finding (same
  responds_to), APPROVE at most one — the safest by the numbers — and VETO
  the rest, citing the comparison.
- Harmless mechanical fixes (dtype parsing, encoding normalization with
  no composition shift) should be APPROVED.
- VETO any fix with no_change=true: it applied cleanly but left the dataset
  byte-identical — a fix that does nothing must not be reported as a fix.
- minority_pct fields are null when the target isn't a classification
  column; judge those fixes on the other metrics.
- Oversample and undersample BOTH shift the target distribution — judge
  them by the same standard, never veto one for a shift you accept in the
  other. When a reweight alternative exists it is almost always safer;
  resampling a mild imbalance (ratio under ~3:1) is rarely justified.
{final_round}"""

FINAL_ROUND = """
- This is the FINAL round for revised fixes: only APPROVE or VETO, no
  further REVISE verdicts."""


class VerdictsOutput(BaseModel):
    verdicts: list[Verdict]


class SkepticAgent:
    def __init__(self, df: pd.DataFrame, target: str | None, goal: str = "",
                 user_context: str = "", intent: str = "general"):
        from tools.intents import INTENTS
        self.df = df
        self.target = target
        self.goal = goal
        self.user_context = user_context
        self.intent = INTENTS[intent]

    def measure(self, fixes: list[CandidateFix]) -> list[ImpactReport]:
        return [impact_check(self.df, f, self.target) for f in fixes]

    def review(self, fixes: list[CandidateFix],
               final_round: bool = False
               ) -> tuple[list[Verdict], list[ImpactReport]]:
        impacts = self.measure(fixes)

        from openai import OpenAI
        client = OpenAI()

        payload = [{"fix": f.model_dump(),
                    "impact": i.model_dump(exclude_none=True)}
                   for f, i in zip(fixes, impacts)]
        resp = client.chat.completions.parse(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT.format(
                    final_round=FINAL_ROUND if final_round else "")},
                {"role": "user", "content":
                    f"Goal: {self.goal or 'general cleaning'} "
                    f"(target={self.target!r}).\n{self.intent['policy']}\n"
                    + (f"User-provided context about this dataset: "
                       f"{self.user_context}\n" if self.user_context else "")
                    + "Candidate fixes with measured impacts:\n"
                    + json.dumps(payload)},
            ],
            response_format=VerdictsOutput,
        )
        verdicts = resp.choices[0].message.parsed.verdicts

        # order verdicts to match fixes; any fix the LLM skipped gets a veto
        by_id = {v.fix_id: v for v in verdicts}
        ordered = []
        for f in fixes:
            v = by_id.get(f.fix_id)
            if v is None:
                v = Verdict(fix_id=f.fix_id, verdict="VETO",
                            reason="skeptic returned no verdict for this fix")
            if final_round and v.verdict == "REVISE":
                v = Verdict(fix_id=v.fix_id, verdict="VETO",
                            reason=f"revision exhausted: {v.reason}")
            ordered.append(v)
        return ordered, impacts
