"""Hand-rolled orchestration graph (chosen over LangGraph — see PROGRESS.md).

Nodes are methods; each returns the name of the next node, which gives us
conditional edges (the REVISE loop) without framework overhead:

    profile -> propose -> review -+-> execute -> report -> done
                            |     ^
                        (any REVISE verdicts?)
                            v     |
                        revise -> final_review

Every state transition is appended to logs/run_<ts>.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from agents.executor import Executor
from agents.profiler import ProfilerAgent
from agents.proposer import ProposerAgent
from agents.skeptic import SkepticAgent
from tools.profile import class_balance, missingness


class Pipeline:
    def __init__(self, dataset: str, target: str | None, goal: str,
                 user_context: str = "", intent: str = "general"):
        self.dataset = Path(dataset)
        self.target = target
        self.goal = goal
        self.user_context = user_context
        self.intent = intent
        self.run_id = time.strftime("%Y%m%d_%H%M%S")
        self.log_path = Path("logs") / f"run_{self.run_id}.json"
        self.transitions: list[dict] = []
        # state carried between nodes
        self.profiler: ProfilerAgent | None = None
        self.proposer: ProposerAgent | None = None
        self.skeptic: SkepticAgent | None = None
        self.report = None
        self.fixes = []
        self.verdicts = []
        self.impacts = []
        self.pending_revisions = []
        self.cleaned = None
        self.exec_records = []

    # ---- infrastructure -------------------------------------------------
    def _log(self, node: str, event: str, **detail) -> None:
        self.transitions.append({
            "ts": time.strftime("%H:%M:%S"), "node": node,
            "event": event, **detail})

    def run(self) -> Path:
        node = "profile"
        while node != "done":
            self._log(node, "enter")
            next_node = getattr(self, f"node_{node}")()
            self._log(node, "exit", next=next_node)
            node = next_node
        self._write_log()
        return self.log_path

    def _write_log(self) -> None:
        n = {k: sum(1 for v in self.verdicts if v.verdict == k)
             for k in ("APPROVE", "VETO", "REVISE")}
        self.log_path.write_text(json.dumps({
            "run_id": self.run_id,
            "dataset": str(self.dataset),
            "goal": self.goal,
            "target": self.target,
            "intent": self.intent,
            "transitions": self.transitions,
            "findings": [f.model_dump() for f in self.report.findings]
            if self.report else [],
            "fixes": [f.model_dump() for f in self.fixes],
            "verdicts": [v.model_dump() for v in self.verdicts],
            "impacts": [i.model_dump() for i in self.impacts],
            "execution": self.exec_records,
            "summary": {**n, "applied": sum(
                1 for r in self.exec_records if r.get("applied"))},
        }, indent=2))

    # ---- nodes ----------------------------------------------------------
    def node_profile(self) -> str:
        print(f"[profile] {self.dataset} (target={self.target})")
        self.profiler = ProfilerAgent(self.dataset, self.target,
                                      self.user_context)
        self.report = self.profiler.run()
        if not self.report.findings:
            raise SystemExit("no findings produced — is OPENAI_API_KEY set?")
        print(f"  {self.report.n_rows} rows, {len(self.report.findings)} findings")
        self._log("profile", "report",
                  findings=[f.model_dump() for f in self.report.findings])
        return "propose"

    def node_propose(self) -> str:
        self.proposer = ProposerAgent(self.report, self.goal,
                                      self.user_context, self.intent)
        self.fixes = self.proposer.run()
        print(f"[propose] {len(self.fixes)} candidate fixes")
        self._log("propose", "fixes", count=len(self.fixes))
        return "review"

    def node_review(self) -> str:
        self.skeptic = SkepticAgent(self.profiler.df, self.target,
                                    self.goal, self.user_context,
                                    self.intent)
        self.verdicts, self.impacts = self.skeptic.review(self.fixes)
        self._print_verdicts(self.verdicts)
        to_revise = [v for v in self.verdicts if v.verdict == "REVISE"]
        self._log("review", "verdicts",
                  counts={v.verdict: 1 for v in self.verdicts},
                  revise=len(to_revise))
        return "revise" if to_revise else "execute"

    def node_revise(self) -> str:
        fix_by_id = {f.fix_id: f for f in self.fixes}
        to_revise = [(fix_by_id[v.fix_id], v.revision_note or v.reason)
                     for v in self.verdicts if v.verdict == "REVISE"]
        print(f"[revise] {len(to_revise)} fix(es) sent back to Proposer")
        self.pending_revisions = self.proposer.revise(to_revise)
        self._log("revise", "revised",
                  ids=[f.fix_id for f in self.pending_revisions])
        return "final_review" if self.pending_revisions else "execute"

    def node_final_review(self) -> str:
        r_verdicts, r_impacts = self.skeptic.review(
            self.pending_revisions, final_round=True)
        self._print_verdicts(r_verdicts)
        self.fixes += self.pending_revisions
        self.verdicts += r_verdicts
        self.impacts += r_impacts
        self._log("final_review", "verdicts",
                  approved=sum(1 for v in r_verdicts if v.verdict == "APPROVE"))
        return "execute"

    def node_execute(self) -> str:
        fix_by_id = {f.fix_id: f for f in self.fixes}
        approved = [fix_by_id[v.fix_id] for v in self.verdicts
                    if v.verdict == "APPROVE"]
        print(f"[execute] applying {len(approved)} approved fixes "
              f"(of {len(self.fixes)} proposed)")
        snap_dir = Path("logs") / f"run_{self.run_id}_snapshots"
        self.cleaned, self.exec_records = Executor(
            self.profiler.df, snap_dir).apply(approved)
        for r in self.exec_records:
            status = "ok" if r.get("applied") else f"FAILED: {r.get('error')}"
            print(f"  {r['step']:02d} [{r['fix_id']}] {r['fix']:<45} "
                  f"{r['rows_before']}->{r['rows_after']} rows  {status}")
        self._log("execute", "applied", records=self.exec_records)

        out_path = self.dataset.with_name(self.dataset.stem + "_cleaned.csv")
        self.cleaned.to_csv(out_path, index=False)
        self._print_before_after(out_path)
        return "report"

    def node_report(self) -> str:
        from pipeline.reporter import generate
        self._write_log()  # reporter reads the run log from disk
        html_path, md_path = generate(self.log_path)
        print(f"[report] {html_path}")
        print(f"[report] {md_path}")
        self._log("report", "generated", html=str(html_path), md=str(md_path))
        return "done"

    # ---- output helpers -------------------------------------------------
    def _print_verdicts(self, verdicts) -> None:
        fix_by_id = {f.fix_id: f for f in self.fixes + self.pending_revisions}
        for v in verdicts:
            f = fix_by_id[v.fix_id]
            print(f"  [{v.fix_id}] {v.verdict:<8} "
                  f"({f.fix_type}/{f.method} on {f.target_column})")
            print(f"           {v.reason}")

    def _print_before_after(self, out_path: Path) -> None:
        before, after = self.profiler.df, self.cleaned
        miss_b = sum(m.missing_count for m in missingness(before))
        miss_a = sum(m.missing_count for m in missingness(after))
        cb_b = class_balance(before, self.target) if self.target else None
        cb_a = class_balance(after, self.target) if self.target else None
        print(f"\n[done] cleaned dataset -> {out_path}")
        print(f"  rows:            {len(before)} -> {len(after)}")
        print(f"  cols:            {before.shape[1]} -> {after.shape[1]}")
        print(f"  missing cells:   {miss_b} -> {miss_a}")
        if cb_b and cb_a:
            print(f"  class balance:   {cb_b.proportions} -> {cb_a.proportions}")
        print(f"  run log:         {self.log_path}")
