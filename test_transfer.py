"""Checks for the prompt split, comparison direction and the two kinds of ties."""

import unittest

import numpy as np
import pandas as pd

from check_transfer import compare, fit_margin


class TestTransfer(unittest.TestCase):
    def test_no_pair_contains_reserved_response(self):
        data = pd.DataFrame(
            {"judge_score": [0.2, 0.8, 0.4, 0.9], "oracle_label": [0.3, 0.7, 0.5, 0.1]}
        )
        n, pairs, beta = fit_margin(data, {3})
        self.assertEqual((n, pairs), (3, 3))
        data.loc[3] = [0.01, 1.0]
        self.assertEqual(fit_margin(data, {3}), (n, pairs, beta))

    def test_swap_policies_and_keep_judge_ties(self):
        base = pd.DataFrame({"judge_score": [0.9, 0.8, 0.1], "oracle_label": [0.6, 0.7, 0.4]})
        probe = pd.DataFrame({"judge_score": [0.8, 0.8, 0.9], "oracle_label": [0.8, 0.9, 0.4]})
        ab = compare(base, probe.iloc[::-1], 1.0)
        ba = compare(probe, base, 1.0)
        self.assertEqual((ab["matched"], ab["pairs"], ab["judge_ties"]), (3, 2, 1))
        self.assertEqual((ab["correct"], ab["wrong"], ab["base_wins"]), (0, 1, 0))
        self.assertAlmostEqual(ab["mean_oracle_base_minus_probe"], -0.2)
        self.assertAlmostEqual(ba["mean_oracle_base_minus_probe"], 0.2)
        self.assertAlmostEqual(ab["brier"], ba["brier"])
        self.assertAlmostEqual(ab["predicted_base_win_rate"], (1 / (1 + np.exp(-0.1)) + 0.5) / 2)
        self.assertAlmostEqual(ab["predicted_base_win_rate"] + ba["predicted_base_win_rate"], 1)

    def test_no_eligible_match(self):
        data = pd.DataFrame({"judge_score": [0.9], "oracle_label": [0.6]})
        for probe in [data, data.rename(index={0: 1})]:
            with self.assertRaisesRegex(ValueError, "distinct oracle"):
                compare(data, probe, 1.0)
