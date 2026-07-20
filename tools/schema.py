"""Stable contract for the profile report. Every downstream agent
(Proposer, Skeptic) consumes this structure — change it deliberately."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class ColumnMissingness(BaseModel):
    column: str
    missing_count: int
    missing_pct: float


class OutlierStat(BaseModel):
    column: str
    method: Literal["iqr"] = "iqr"
    count: int
    pct: float
    lower_bound: float
    upper_bound: float
    example_values: list[float] = Field(default_factory=list)


class DtypeIssue(BaseModel):
    column: str
    stored_dtype: str
    issue: str
    parseable_pct: Optional[float] = None


class EncodingIssue(BaseModel):
    column: str
    variant_groups: dict[str, list[str]]  # canonical form -> raw variants seen


class ClassBalance(BaseModel):
    target: str
    counts: dict[str, int]
    proportions: dict[str, float]
    imbalance_ratio: float  # majority / minority


class CorrelationPair(BaseModel):
    column_a: str
    column_b: str
    pearson_r: float


class Finding(BaseModel):
    """One LLM-summarized issue, traceable to the raw stats above."""
    finding_id: str
    issue_type: Literal[
        "missingness", "outliers", "dtype", "encoding", "class_imbalance",
        "correlation", "other",
    ]
    columns: list[str]
    severity: Literal["low", "medium", "high"]
    summary: str


FixType = Literal[
    "imputation", "outlier_handling", "encoding_fix", "class_rebalancing",
    "dtype_conversion",
]

ALLOWED_METHODS: dict[str, set[str]] = {
    "imputation": {"mean", "median", "mode", "drop_rows"},
    "outlier_handling": {"cap_to_iqr", "remove_rows", "flag_column"},
    "encoding_fix": {"map_variants"},
    "class_rebalancing": {"oversample", "undersample", "reweight"},
    "dtype_conversion": {"parse_numeric"},
}

# which issue types each fix type is allowed to respond to
FIX_TYPE_RESPONDS_TO: dict[str, set[str]] = {
    "imputation": {"missingness"},
    "outlier_handling": {"outliers"},
    "encoding_fix": {"encoding"},
    "class_rebalancing": {"class_imbalance"},
    "dtype_conversion": {"dtype"},
}


class CandidateFix(BaseModel):
    fix_id: str
    target_column: str
    fix_type: FixType
    method: str  # e.g. "median", "cap_to_iqr", "map_variants", "oversample"
    params: dict = Field(default_factory=dict)
    rationale: str
    responds_to: str  # finding_id from ProfileReport.findings
    source_stat: str  # the specific profile number this fix addresses


class ImpactReport(BaseModel):
    """Deterministic before/after measurement of one candidate fix,
    computed by tools/impact_check.py on a COPY of the dataset."""
    fix_id: str
    applied_ok: bool
    error: Optional[str] = None
    rows_before: int
    rows_after: int
    minority_pct_before: Optional[float] = None
    minority_pct_after: Optional[float] = None
    imbalance_before: Optional[float] = None
    imbalance_after: Optional[float] = None
    col_mean_before: Optional[float] = None
    col_mean_after: Optional[float] = None
    col_std_before: Optional[float] = None
    col_std_after: Optional[float] = None
    ks_stat: Optional[float] = None
    ks_pvalue: Optional[float] = None
    # max percentage-point composition shift per categorical column
    categorical_shift_pp: dict[str, float] = Field(default_factory=dict)
    # fix applied cleanly but the dataset is byte-identical afterward
    no_change: bool = False


class Verdict(BaseModel):
    fix_id: str
    verdict: Literal["APPROVE", "VETO", "REVISE"]
    reason: str  # must cite a number from the impact report
    revision_note: Optional[str] = None  # only for REVISE


class ProfileReport(BaseModel):
    dataset: str
    n_rows: int
    n_cols: int
    target: Optional[str] = None  # None: no target column (e.g. viz dataset)
    missingness: list[ColumnMissingness]
    outliers: list[OutlierStat]
    dtype_issues: list[DtypeIssue]
    encoding_issues: list[EncodingIssue]
    class_balance: Optional[ClassBalance] = None  # None: not a class target
    correlations: list[CorrelationPair]
    findings: list[Finding] = Field(default_factory=list)
    llm_model: Optional[str] = None
