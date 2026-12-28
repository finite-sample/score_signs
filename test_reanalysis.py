"""Independent checks for score ties, reused prompts and published artifacts."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from reanalyze_pairwise_cje import compute_random_pair_metrics, write_tables_tex


class TestPairwise(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {
                "prompt_id": list("abcdef"),
                "oracle_label": [0.1, 0.4, 0.95, 0.8, 0.2, 0.2],
                "judge_score": [0.7, 0.3, 0.8, 0.2, 0.3, 0.7],
            }
        )

    def test_strict_decimal_threshold(self):
        # 0.4 - 0.1 exceeds 0.3 only in floating point.
        metrics = compute_random_pair_metrics(self.data)
        oracle = np.array([10, 40, 95, 80, 20, 20])
        difference = np.subtract.outer(oracle, oracle)
        judge = self.data.judge_score.to_numpy()
        calls = np.subtract.outer(judge, judge)
        large = (difference > 30) & (calls != 0)
        self.assertAlmostEqual(
            metrics["random_pair_non_tie_accuracy_oracle_gap_gt_0.3"],
            (calls[large] > 0).mean(),
        )

    def test_prompt_interval_matches_full_recalculation(self):
        def accuracy(frame):
            judge, oracle = frame.judge_score.to_numpy(), frame.oracle_label.to_numpy()
            order = np.subtract.outer(judge, judge) * np.subtract.outer(oracle, oracle)
            return (order[order != 0] > 0).mean()

        data = self.data
        leave = [accuracy(data.drop(i)) for i in data.index]
        se = np.std(leave) * np.sqrt(len(data) - 1)
        limits = accuracy(data) + t.ppf([0.025, 0.975], len(data) - 1) * se
        metrics = compute_random_pair_metrics(data)
        np.testing.assert_allclose(
            [metrics[f"random_pair_non_tie_accuracy_ci_{k}"] for k in ("low", "high")],
            np.clip(limits, 0, 1),
        )

    def test_latex_rows_terminate(self):
        path = Path(__file__).resolve().parent / "test_outputs"
        metrics = pd.read_csv(path / "pairwise_cje_reanalysis_metrics.csv")
        policies = pd.read_csv(path / "pairwise_cje_reanalysis_per_policy.csv")
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "rows.tex"
            write_tables_tex(dict(zip(metrics.metric, metrics.value)), policies, output)
            rows = [row for row in output.read_text().splitlines() if "&" in row]
            self.assertTrue(rows)
            for row in rows:
                self.assertTrue(row.endswith("\\\\"), row)


class TestBundle(unittest.TestCase):
    def test_duplicate_prompt_is_rejected(self):
        from reanalyze_pairwise_cje import labeled_responses

        row = {"prompt_id": "a", "oracle_label": 0.7, "judge_score": 0.8}
        with self.assertRaises(ValueError):
            labeled_responses([row, row])

    def test_invalid_bundle_cells_and_duplicate_rows(self):
        import shutil

        from verify_against_bundle import verify

        bundle = Path(__file__).resolve().parent / "test_outputs"
        with tempfile.TemporaryDirectory() as folder:
            files = shutil.copytree(bundle, Path(folder) / "outputs")
            verify(files, bundle)
            for path in files.glob("*.csv"):
                original = pd.read_csv(path)
                for bad in [pd.concat([original, original.iloc[[0]]]), original.iloc[1:]]:
                    bad.to_csv(path, index=False)
                    with self.assertRaises((ValueError, AssertionError)):
                        verify(files, bundle)
                original.iloc[0, -1] = np.nan
                original.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    verify(files, bundle)
                shutil.copyfile(bundle / path.name, path)
