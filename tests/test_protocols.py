"""Regression checks for the split boundaries and preprocessing."""
import unittest

import numpy as np
import pandas as pd

from experiments.temporal import partitions, proximity
from src.evaluation import QuantileClipper, development


class ProtocolTests(unittest.TestCase):
    def test_partitions(self):
        y = pd.Series(np.arange(14980) % 2)
        splits = {name: (train, test, gap) for name, train, test, gap in partitions(y)}
        train_dev, assessment = development(len(y))
        final = splits["Chronological"][1]
        self.assertLess(train_dev.max(), assessment.min())
        self.assertLess(assessment.max(), final.min())
        for name, (train, test, gap) in splits.items():
            self.assertEqual(len(np.intersect1d(train, test)), 0)
            self.assertEqual(len(test), 2996)
            if name != "Random":
                np.testing.assert_array_equal(test, final)
                self.assertEqual(test[0] - train[-1] - 1, gap)
        for gap in (128, 640):
            self.assertEqual(len(splits[f"Gap {gap}"][0]), len(splits[f"Control {gap}"][0]))

    def test_training_bounds_are_fixed_at_prediction(self):
        train = np.arange(100).reshape(-1, 1)
        clip = QuantileClipper().fit(train)
        extreme = np.array([[-1000], [1000]])
        expected = np.quantile(train, [.005, .995]).reshape(-1, 1)
        np.testing.assert_allclose(clip.transform(extreme), expected)

    def test_nearest_timestamp_only_uses_training_labels(self):
        labels = pd.Series([0, 0, 1, 1, 1])
        audit = proximity(np.array([1, 3]), np.array([0, 2, 4]), labels)
        self.assertEqual(audit["adjacent_share"], 1)
        self.assertAlmostEqual(audit["time_only_ba"], .75)


if __name__ == "__main__":
    unittest.main()
