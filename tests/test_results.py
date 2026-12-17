"""Cross-check the reported contrasts against the distributed per-person tables."""

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class ReportResults(unittest.TestCase):
    def test_matched_trials_agree_across_experiments(self):
        own = pd.read_csv(ROOT / "hmp_analyses/alignment_comparison/results/participants.csv")
        general = pd.read_csv(ROOT / "hmp_analyses/general_hmp/results/participants.csv")
        cols = ["subject", "n_matched", "n_yes", "n_no", "status"]
        pd.testing.assert_frame_equal(own[cols], general[cols])
        self.assertEqual(len(general), 112)
        self.assertTrue((general.n_matched == general.n_yes + general.n_no).all())

    def test_paired_contrasts_use_the_entire_time_grid(self):
        for folder in ("hmp_analyses/general_hmp/results/real", "hmp_analyses/alignment_comparison/results"):
            with self.subTest(folder=folder):
                path = ROOT / folder
                detail = pd.read_csv(path / "curves_detail.csv")
                auc = detail.pivot(index=["subject", "time_ms"], columns="alignment", values="auc")
                self.assertEqual(auc.shape, (112 * 38, 3))
                self.assertTrue(np.isfinite(auc.values).all())
                tests = pd.read_csv(path / "paired_tests.csv").set_index("comparison")
                for baseline in ["prompt", "response"]:
                    delta = (auc.hmp3 - auc[baseline]).mean()
                    expected = tests.loc["hmp3_minus_" + baseline, "mean_delta_auc"]
                    # The detailed scores are rounded to four decimals.
                    self.assertAlmostEqual(delta, expected, delta=0.000101)

    def test_general_shuffle_summary(self):
        path = ROOT / "hmp_analyses/general_hmp/results"
        summary = pd.read_csv(path / "real_vs_shuffled_summary.csv").set_index("alignment")
        for condition, column in (("real", "mean_auc"), ("shuffled", "mean_shuffled_auc")):
            detail = pd.read_csv(path / condition / "curves_detail.csv")
            means = detail.groupby("alignment").auc.mean().reindex(summary.index)
            np.testing.assert_allclose(means, summary[column], rtol=0, atol=0.000101)
        counts = pd.read_csv(path / "valid_folds.csv")
        self.assertEqual(counts.subject.nunique(), 112)
        self.assertTrue(counts[["real", "shuffled"]].isin(range(1, 51)).all().all())
