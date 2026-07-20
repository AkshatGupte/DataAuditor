"""Unit tests for the deterministic layer the Skeptic's verdicts rest on."""
import unittest

import numpy as np
import pandas as pd

from tools.apply_fix import apply_fix
from tools.impact_check import impact_check
from tools.schema import CandidateFix


def fix(**kw):
    base = dict(fix_id="T1", target_column="x", fix_type="imputation",
                method="median", params={}, rationale="test",
                responds_to="F1", source_stat="test")
    base.update(kw)
    return CandidateFix(**base)


def sample_df():
    return pd.DataFrame({
        "x": [1.0, 2.0, 3.0, np.nan, 100.0, 2.0, 3.0, 2.0],
        "g": ["a", "a", "b", "b", "b", "a", "a", "b"],
        "y": [0, 0, 0, 0, 0, 0, 1, 1],
    })


class TestApplyFix(unittest.TestCase):
    def test_median_imputation_fills_all_nans(self):
        out = apply_fix(sample_df(), fix(method="median"))
        self.assertEqual(out["x"].isna().sum(), 0)
        self.assertEqual(out.loc[3, "x"], 2.0)  # median of [1,2,2,2,3,3,100]

    def test_drop_rows_removes_only_nan_rows(self):
        out = apply_fix(sample_df(), fix(method="drop_rows"))
        self.assertEqual(len(out), 7)

    def test_cap_to_iqr_bounds_outlier(self):
        out = apply_fix(sample_df(), fix(fix_type="outlier_handling",
                                         method="cap_to_iqr"))
        self.assertLess(out["x"].max(), 100.0)

    def test_flag_column_adds_bool_col_same_rows(self):
        out = apply_fix(sample_df(), fix(fix_type="outlier_handling",
                                         method="flag_column"))
        self.assertIn("x_outlier", out.columns)
        self.assertEqual(len(out), 8)
        self.assertEqual(out["x_outlier"].sum(), 1)

    def test_encoding_map_variants(self):
        df = sample_df()
        out = apply_fix(df, fix(target_column="g", fix_type="encoding_fix",
                                method="map_variants",
                                params={"mapping": {"a": "A", "b": "A"}}))
        self.assertEqual(set(out["g"]), {"A"})

    def test_dtype_conversion_parses_commas_and_blanks(self):
        df = pd.DataFrame({"x": ["1,234.5", " ", "10"], "y": [0, 1, 0]})
        out = apply_fix(df, fix(fix_type="dtype_conversion",
                                method="parse_numeric"))
        self.assertEqual(out.loc[0, "x"], 1234.5)
        self.assertTrue(pd.isna(out.loc[1, "x"]))

    def test_oversample_balances_classes(self):
        out = apply_fix(sample_df(), fix(target_column="y",
                                         fix_type="class_rebalancing",
                                         method="oversample"))
        counts = out["y"].value_counts()
        self.assertEqual(counts[0], counts[1])

    def test_undersample_balances_classes(self):
        out = apply_fix(sample_df(), fix(target_column="y",
                                         fix_type="class_rebalancing",
                                         method="undersample"))
        counts = out["y"].value_counts()
        self.assertEqual(counts[0], counts[1])

    def test_reweight_adds_weights_without_row_change(self):
        out = apply_fix(sample_df(), fix(target_column="y",
                                         fix_type="class_rebalancing",
                                         method="reweight"))
        self.assertEqual(len(out), 8)
        self.assertAlmostEqual(out.loc[7, "sample_weight"], 3.0)  # 6/2

    def test_original_df_never_mutated(self):
        df = sample_df()
        apply_fix(df, fix(method="median"))
        self.assertEqual(df["x"].isna().sum(), 1)


class TestImpactCheck(unittest.TestCase):
    def test_class_balance_shift_measured_on_drop(self):
        # dropping the NaN row removes a majority-class row
        r = impact_check(sample_df(), fix(method="drop_rows"), target="y")
        self.assertTrue(r.applied_ok)
        self.assertEqual(r.rows_before, 8)
        self.assertEqual(r.rows_after, 7)
        self.assertEqual(r.minority_pct_before, 25.0)
        self.assertAlmostEqual(r.minority_pct_after, 28.57, places=2)

    def test_failed_fix_reported_not_raised(self):
        r = impact_check(sample_df(), fix(method="bogus"), target="y")
        self.assertFalse(r.applied_ok)
        self.assertIn("bogus", r.error)

    def test_group_shift_detected_on_biased_removal(self):
        # remove_rows on x kills the 100.0 row, which is in group "b"
        r = impact_check(sample_df(), fix(fix_type="outlier_handling",
                                          method="remove_rows"), target="y")
        self.assertIn("g", r.categorical_shift_pp)
        self.assertGreater(r.categorical_shift_pp["g"], 5)

    def test_noop_fix_flagged(self):
        # imputing a column with no NaNs changes nothing
        df = sample_df().fillna({"x": 2.0})
        r = impact_check(df, fix(method="median"), target="y")
        self.assertTrue(r.no_change)

    def test_class_stats_none_for_continuous_target(self):
        df = pd.DataFrame({"x": [1.0, 2.0, np.nan] + list(range(30)),
                           "t": np.linspace(0, 1, 33)})  # 33 distinct values
        r = impact_check(df, fix(method="median"), target="t")
        self.assertIsNone(r.minority_pct_before)


class TestEdgeGuards(unittest.TestCase):
    def test_class_balance_none_for_continuous_and_single_class(self):
        from tools.profile import class_balance
        cont = pd.DataFrame({"y": np.arange(100, dtype=float)})
        self.assertIsNone(class_balance(cont, "y"))
        single = pd.DataFrame({"y": [1] * 50})
        self.assertIsNone(class_balance(single, "y"))

    def test_outliers_skip_tiny_samples(self):
        from tools.profile import outliers_iqr
        tiny = pd.DataFrame({"a": [1.0, 2.0, 300.0]})
        self.assertEqual(outliers_iqr(tiny), [])

    def test_fully_empty_column_profiles_cleanly(self):
        from tools.profile import dtype_issues, encoding_issues, missingness
        df = pd.DataFrame({"a": [np.nan] * 20, "y": [0, 1] * 10})
        self.assertEqual(missingness(df)[0].missing_pct, 100.0)
        self.assertEqual(dtype_issues(df), [])
        self.assertEqual(encoding_issues(df), [])


if __name__ == "__main__":
    unittest.main()
