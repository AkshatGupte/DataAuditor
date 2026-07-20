"""Intent presets: what the user wants the cleaned data FOR.

Each intent carries (1) a policy block injected into the Proposer and
Skeptic prompts and (2) a fix-type allowlist enforced in code by the
Proposer's validator — intent-inappropriate fixes never reach the Skeptic,
regardless of what the LLM proposes.
"""
from __future__ import annotations

ALL_FIX_TYPES = {"imputation", "outlier_handling", "encoding_fix",
                 "class_rebalancing", "dtype_conversion"}

INTENTS: dict[str, dict] = {
    "training": {
        "label": "Training-ready dataset (ML model)",
        "allowed_fix_types": ALL_FIX_TYPES,
        "policy": (
            "INTENT: the cleaned data will train a machine-learning model. "
            "Preserve the real-world distributions the model must learn. "
            "Prefer reweighting over resampling; cap or flag outliers "
            "rather than deleting rows; impute missing values rather than "
            "dropping rows unless loss is tiny."),
    },
    "visualization": {
        "label": "Visualization-ready dataset (charts, dashboards)",
        "allowed_fix_types": ALL_FIX_TYPES - {"class_rebalancing"},
        "policy": (
            "INTENT: the cleaned data will be charted for humans. NEVER "
            "rebalance classes — charts must show the true distribution. "
            "Prefer flagging outliers over altering them: an extreme value "
            "may be the story, so cap/remove only clearly-impossible "
            "values. Encoding and dtype fixes are high priority (labels "
            "appear in legends and axes). Impute only when gaps would "
            "break a chart; a visible gap can be honest."),
    },
    "analysis": {
        "label": "Analysis-ready dataset (statistics, EDA)",
        "allowed_fix_types": ALL_FIX_TYPES - {"class_rebalancing"},
        "policy": (
            "INTENT: the cleaned data feeds statistical analysis / EDA. "
            "NEVER rebalance classes. Preserve variance and distributions; "
            "prefer flag over cap over remove for outliers. Encoding and "
            "dtype normalization are safe and valuable."),
    },
    "general": {
        "label": "General cleaning",
        "allowed_fix_types": ALL_FIX_TYPES,
        "policy": (
            "INTENT: general-purpose cleaning with no single downstream "
            "use. Be conservative: prefer the least-destructive variant of "
            "any fix."),
    },
}
