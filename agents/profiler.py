"""Profiler agent: computes the raw stats deterministically with
tools/profile.py, then exposes those same functions to the LLM as tool calls
so it can inspect the numbers and emit structured findings.

The raw stats sections of the report NEVER depend on the LLM — only the
`findings` summary layer does. With no OPENAI_API_KEY the report is still
produced, just with findings=[].
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from tools import profile as P
from tools.schema import Finding, ProfileReport

MODEL = os.environ.get("PROFILER_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = """You are the Profiler agent in a data-cleaning pipeline.
Call each available tool once to inspect the dataset's statistics, then
summarize the genuine data-quality issues as findings. Every finding must be
traceable to a number a tool returned — no speculation. Severity guide:
high = would clearly distort a model trained on this data,
medium = should be fixed but limited blast radius,
low = cosmetic or borderline."""


class FindingsOutput(BaseModel):
    findings: list[Finding]


class ProfilerAgent:
    def __init__(self, csv_path: str | Path, target: str | None,
                 user_context: str = ""):
        self.csv_path = Path(csv_path)
        self.target = target
        self.user_context = user_context
        self.df = pd.read_csv(self.csv_path)
        if target is not None and target not in self.df.columns:
            raise SystemExit(
                f"target column {target!r} not in dataset. "
                f"Available columns: {list(self.df.columns)}")

    # ---- deterministic layer -------------------------------------------
    def compute_stats(self) -> dict:
        return {
            "missingness": P.missingness(self.df),
            "outliers": P.outliers_iqr(self.df),
            "dtype_issues": P.dtype_issues(self.df),
            "encoding_issues": P.encoding_issues(self.df),
            "class_balance": (P.class_balance(self.df, self.target)
                              if self.target else None),
            "correlations": P.correlations(self.df),
        }

    # ---- LLM layer ------------------------------------------------------
    def _tool_specs(self) -> list[dict]:
        descs = {
            "missingness": "Missing-value counts and percentages per column.",
            "outliers": "IQR outlier counts, bounds, and example values per numeric column.",
            "dtype_issues": "Columns storing numeric data as text.",
            "encoding_issues": "Categorical columns with inconsistent value encodings.",
            "class_balance": "Target class counts, proportions, imbalance ratio.",
            "correlations": "Numeric column pairs with |pearson r| >= 0.3.",
        }
        return [{
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {"type": "object", "properties": {}},
            },
        } for name, desc in descs.items()]

    def llm_findings(self, stats: dict) -> tuple[list[Finding], str | None]:
        if not os.environ.get("OPENAI_API_KEY"):
            print("  (OPENAI_API_KEY not set — skipping LLM findings layer)")
            return [], None

        from openai import OpenAI
        client = OpenAI()

        def serialize(section):
            items = stats[section]
            if items is None:
                return json.dumps({"note": "target is not a usable "
                                   "classification column (single-class or "
                                   ">20 distinct values)"})
            if isinstance(items, list):
                return json.dumps([i.model_dump() for i in items])
            return items.model_dump_json()

        # sample rows + dtypes let the model reason about column SEMANTICS
        # (an age of 250 is impossible; an ID column shouldn't be imputed)
        sample = self.df.head(5).to_csv(index=False)[:2000]
        dtypes = {c: str(t) for c, t in self.df.dtypes.items()}
        context = (f"\nUser-provided context about this dataset:\n"
                   f"{self.user_context}" if self.user_context else "")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content":
                f"Dataset: {self.csv_path.name}, {len(self.df)} rows, "
                f"target: {self.target!r}.\nColumn dtypes: {dtypes}\n"
                f"First rows:\n{sample}{context}\n"
                "Use the sample only to understand column meanings (e.g. "
                "impossible values, ID-like columns) — every finding must "
                "still cite tool-returned numbers. Inspect the stats via "
                "the tools, then report findings."},
        ]
        tools = self._tool_specs()

        for _ in range(8):
            resp = client.chat.completions.create(
                model=MODEL, messages=messages, tools=tools)
            msg = resp.choices[0].message
            messages.append(msg)
            if not msg.tool_calls:
                break
            for tc in msg.tool_calls:
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": serialize(tc.function.name),
                })

        final = client.chat.completions.parse(
            model=MODEL,
            messages=messages + [{"role": "user", "content":
                "Now emit the structured findings list. Use finding_ids "
                "F1, F2, ... ordered by severity."}],
            response_format=FindingsOutput,
        )
        return final.choices[0].message.parsed.findings, MODEL

    # ---- entry ----------------------------------------------------------
    def run(self) -> ProfileReport:
        stats = self.compute_stats()
        findings, model = self.llm_findings(stats)
        return ProfileReport(
            dataset=self.csv_path.name,
            n_rows=len(self.df),
            n_cols=self.df.shape[1],
            target=self.target,
            findings=findings,
            llm_model=model,
            **stats,
        )
