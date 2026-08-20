from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import (
    chronological_train_validation_test_split,
    make_lagged,
    select_alert_threshold,
    warning_counts,
)


class SequenceTests(unittest.TestCase):
    def test_three_way_split_keeps_strict_time_order(self):
        frame = pd.DataFrame({"value": range(100)})
        train, validation, test = chronological_train_validation_test_split(frame)
        self.assertLess(train.index.max(), validation.index.min())
        self.assertLess(validation.index.max(), test.index.min())
        self.assertEqual((len(train), len(validation), len(test)), (60, 20, 20))

    def test_current_hour_predicts_next_hour_without_future_feature(self):
        frame = pd.DataFrame(
            {
                "timestamp": pd.date_range("2026-01-01", periods=200, freq="h"),
                "global_active_power": list(range(200)),
            }
        )
        lagged = make_lagged(frame)
        first = lagged.iloc[0]
        self.assertEqual(first["current_power"], 168)
        self.assertEqual(first["lag_1"], 167)
        self.assertEqual(first["lag_168"], 0)
        self.assertEqual(first["target_next"], 169)
        self.assertEqual(first["rolling_mean_24"], 156.5)

    def test_warning_metrics_separate_demand_and_alert_thresholds(self):
        actual = pd.Series([1.0, 4.0, 5.0, 1.0])
        predicted = np.array([1.0, 2.5, 3.5, 2.6])
        metrics = warning_counts(actual, predicted, 4.0, 2.4)
        self.assertEqual(metrics["true_positive"], 2)
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 0)

    def test_alert_threshold_is_selected_from_validation_predictions(self):
        actual = pd.Series([0.0, 0.0, 4.0, 5.0])
        predicted = np.array([0.2, 1.0, 2.0, 3.0])
        selected = select_alert_threshold(actual, predicted, 4.0)
        self.assertLess(float(selected["alert_threshold_kw"]), 4.0)
        self.assertEqual(float(selected["recall_high_demand"]), 1.0)


if __name__ == "__main__":
    unittest.main()
