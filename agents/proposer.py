"""Proposer agent: reads the ProfileReport and emits 8-15 candidate fixes.

Traceability is enforced in code, not trusted to the LLM: every fix must cite
a finding_id that exists in the report, target a column that finding actually
covers, and use a fix_type allowed for that finding's issue_type. Invalid
fixes are sent back once for repair; still-invalid ones are dropped.
"""
from __future__ import annotations

import json
import os

from pydantic import BaseModel

from tools.schema import (
    ALLOWED_METHODS,
    FIX_TYPE_RESPONDS_TO,
    CandidateFix,
    FixType,
    ProfileReport,
)

MODEL = os.environ.get("PROPOSER_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = """You are the Proposer agent in a data-cleaning pipeline.
Given a profile report of a dataset, propose 8-15 candidate fixes.

Rules:
- Every fix responds_to exactly one finding_id from the report's findings.
- target_column must be a column that finding covers (for class_rebalancing,
  the target column).
- Allowed fix types per issue: imputation->missingness,
  outlier_handling->outliers, encoding_fix->encoding,
  class_rebalancing->class_imbalance, dtype_conversion->dtype.
- Methods: imputation (mean|median|mode|drop_rows), outlier_handling
  (cap_to_iqr|remove_rows|flag_column), encoding_fix (map_variants),
  class_rebalancing (oversample|undersample|reweight), dtype_conversion
  (parse_numeric).
- Propose ALTERNATIVE fixes for the same finding where reasonable (e.g. both
  median-impute and drop_rows for the same column) — the Skeptic agent will
  pick between them later.
- params_json: JSON object string with the concrete parameters the executor
  needs (e.g. {"strategy": "median"} or {"mapping": {"M": "male", ...}}).
- rationale: one sentence citing the actual number from the report.
- source_stat: the specific stat line addressed, e.g.
  "missingness: monthly_charges 12.0%".
- fix_id: FIX01, FIX02, ...
"""


class ProposedFix(BaseModel):
    """LLM-facing shape: params as a JSON string (strict structured outputs
    forbid open-ended dicts)."""
    fix_id: str
    target_column: str
    fix_type: FixType
    method: str
    params_json: str
    rationale: str
    responds_to: str
    source_stat: str


class ProposalsOutput(BaseModel):
    fixes: list[ProposedFix]


class ProposerAgent:
    def __init__(self, report: ProfileReport, goal: str = "",
                 user_context: str = "", intent: str = "general"):
        from tools.intents import INTENTS
        self.report = report
        self.goal = goal
        self.user_context = user_context
        self.intent = INTENTS[intent]
        self.findings = {f.finding_id: f for f in report.findings}
        self.encoding_variants = {
            e.column: {v for group in e.variant_groups.values() for v in group}
            for e in report.encoding_issues}

    def validate(self, fix: ProposedFix) -> str | None:
        """Return an error string, or None if the fix is traceable."""
        finding = self.findings.get(fix.responds_to)
        if finding is None:
            return f"{fix.fix_id}: responds_to {fix.responds_to!r} is not a finding_id in the report"
        if fix.fix_type not in self.intent["allowed_fix_types"]:
            return (f"{fix.fix_id}: fix_type {fix.fix_type!r} is not allowed "
                    f"for this intent ({self.intent['label']})")
        if fix.fix_type not in FIX_TYPE_RESPONDS_TO:
            return f"{fix.fix_id}: unknown fix_type {fix.fix_type!r}"
        if fix.method not in ALLOWED_METHODS[fix.fix_type]:
            return (f"{fix.fix_id}: method {fix.method!r} not valid for "
                    f"{fix.fix_type!r} — allowed: "
                    f"{sorted(ALLOWED_METHODS[fix.fix_type])}")
        if finding.issue_type not in FIX_TYPE_RESPONDS_TO[fix.fix_type]:
            return (f"{fix.fix_id}: fix_type {fix.fix_type!r} cannot respond to "
                    f"a {finding.issue_type!r} finding")
        if fix.target_column not in finding.columns:
            return (f"{fix.fix_id}: target_column {fix.target_column!r} is not "
                    f"covered by {fix.responds_to} (covers {finding.columns})")
        try:
            parsed = json.loads(fix.params_json)
            if not isinstance(parsed, dict):
                return f"{fix.fix_id}: params_json must be a JSON object"
        except json.JSONDecodeError:
            return f"{fix.fix_id}: params_json is not valid JSON"
        if fix.fix_type == "encoding_fix":
            required = self.encoding_variants.get(fix.target_column, set())
            covered = set(parsed.get("mapping", {}))
            missing = required - covered
            if missing:
                return (f"{fix.fix_id}: mapping must cover every variant the "
                        f"report lists for {fix.target_column!r}; missing "
                        f"{sorted(missing)}")
        return None

    def _to_candidate(self, fix: ProposedFix) -> CandidateFix:
        return CandidateFix(
            fix_id=fix.fix_id,
            target_column=fix.target_column,
            fix_type=fix.fix_type,
            method=fix.method,
            params=json.loads(fix.params_json),
            rationale=fix.rationale,
            responds_to=fix.responds_to,
            source_stat=fix.source_stat,
        )

    def run(self) -> list[CandidateFix]:
        if not self.findings:
            raise RuntimeError(
                "Profile report has no findings — run the profiler with "
                "OPENAI_API_KEY set before proposing fixes.")

        from openai import OpenAI
        client = OpenAI()

        context = (f"User-provided context about this dataset:\n"
                   f"{self.user_context}\n" if self.user_context else "")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content":
                f"Cleaning goal: {self.goal or 'general cleaning'}\n"
                f"{self.intent['policy']}\n"
                f"Allowed fix types for this intent: "
                f"{sorted(self.intent['allowed_fix_types'])}\n{context}"
                "Profile report:\n" + self.report.model_dump_json()},
        ]
        resp = client.chat.completions.parse(
            model=MODEL, messages=messages, response_format=ProposalsOutput)
        fixes = resp.choices[0].message.parsed.fixes

        errors = [e for e in (self.validate(f) for f in fixes) if e]
        if errors:  # one repair round for the invalid ones
            print(f"  ({len(errors)} fixes failed validation, requesting repair)")
            messages += [
                {"role": "assistant",
                 "content": ProposalsOutput(fixes=fixes).model_dump_json()},
                {"role": "user", "content":
                    "These fixes failed validation — re-emit the FULL fix "
                    "list with these repaired:\n" + "\n".join(errors)},
            ]
            resp = client.chat.completions.parse(
                model=MODEL, messages=messages, response_format=ProposalsOutput)
            fixes = resp.choices[0].message.parsed.fixes

        valid = []
        for f in fixes:
            err = self.validate(f)
            if err:
                print(f"  dropped invalid fix — {err}")
            else:
                valid.append(self._to_candidate(f))
        return valid

    def revise(self, fixes_with_notes: list[tuple[CandidateFix, str]]
               ) -> list[CandidateFix]:
        """REVISE path: the Skeptic sends unsafe fixes back with a note;
        the Proposer gets one shot at safer replacements."""
        from openai import OpenAI
        client = OpenAI()

        items = [{"original_fix": f.model_dump(), "skeptic_note": note}
                 for f, note in fixes_with_notes]
        resp = client.chat.completions.parse(
            model=MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content":
                    "The Skeptic vetoed these fixes as unsafe but revisable. "
                    "Propose ONE safer replacement per fix, addressing the "
                    "skeptic_note. Keep the same responds_to and source_stat; "
                    "use fix_id '<original>-R1'. method MUST be exactly one "
                    "of these per fix_type: "
                    + json.dumps({k: sorted(v) for k, v in
                                  ALLOWED_METHODS.items()})
                    + "\n" + json.dumps(items)},
            ],
            response_format=ProposalsOutput,
        )
        revised = []
        for f in resp.choices[0].message.parsed.fixes:
            err = self.validate(f)
            if err:
                print(f"  dropped invalid revision — {err}")
            else:
                revised.append(self._to_candidate(f))
        return revised
