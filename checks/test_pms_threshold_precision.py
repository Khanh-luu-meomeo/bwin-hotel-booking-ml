"""Regression test: preserve the actual PMS threshold used by downstream calculations."""
import unittest
import numpy as np
from T05_evaluation_framework import simulate_decision_thresholds

class ThresholdPrecisionTest(unittest.TestCase):
    def test_threshold_and_counts_consistent(self):
        y = np.array([0, 1, 0, 1, 1])
        p = np.array([0.358, 0.359, 0.360, 0.356, 0.800])
        result = simulate_decision_thresholds("test", y, p, thresholds=[0.357, 0.360])
        self.assertEqual(result["Threshold"].tolist(), [0.357, 0.360])
        for row in result.itertuples():
            flag = p >= row.Threshold
            self.assertEqual(row.TP_Caught, int(np.sum(flag & (y == 1))))
            self.assertEqual(row.FP_False_Alarms, int(np.sum(flag & (y == 0))))
        self.assertNotEqual(result.iloc[0].TP_Caught, result.iloc[1].TP_Caught)

if __name__ == "__main__":
    unittest.main()
