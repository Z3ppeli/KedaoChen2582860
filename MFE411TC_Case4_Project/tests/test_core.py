"""Core unit tests that do not depend on the course data files."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from te_monitoring.features import aggregate_contributions, build_lagged_features  # noqa: E402
from te_monitoring.data import (  # noqa: E402
    EXPECTED_COLUMNS,
    build_split_overlap,
    build_variable_summary,
)
from te_monitoring.monitoring import (  # noqa: E402
    ScoreResult,
    ThresholdResult,
    evaluate_fault,
)


def make_frame(rows: int, seed: int) -> pd.DataFrame:
    """Create a deterministic TE-shaped frame for unit tests."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(size=(rows, len(EXPECTED_COLUMNS))),
        columns=EXPECTED_COLUMNS,
    )


class AuditTests(unittest.TestCase):
    """Tests for duplicate-row detection and variable-summary coverage."""

    def test_split_overlap_detects_an_exact_row(self) -> None:
        """A copied row should be found only in the train/test pair that contains it."""
        train = make_frame(4, seed=1)
        test = make_frame(4, seed=2)
        test.iloc[0] = train.iloc[1]
        loaded = {
            "d00_train.csv": train,
            "d00_test.csv": test,
            "d01_train.csv": make_frame(4, seed=3),
            "d01_test.csv": make_frame(4, seed=4),
        }
        overlap = build_split_overlap(loaded, (1,)).set_index("train_file")
        self.assertEqual(int(overlap.loc["d00_train.csv", "identical_rows"]), 1)
        self.assertEqual(int(overlap.loc["d01_train.csv", "identical_rows"]), 0)

    def test_variable_summary_covers_all_columns(self) -> None:
        """Every expected process column should appear in both audit tables."""
        loaded = {
            "d00_train.csv": make_frame(20, seed=5),
            "d00_test.csv": make_frame(20, seed=6),
        }
        summary, shift = build_variable_summary(loaded)
        self.assertEqual(len(summary), len(EXPECTED_COLUMNS))
        self.assertEqual(len(shift), len(EXPECTED_COLUMNS))
        self.assertTrue(np.isfinite(shift["absolute_smd"]).all())


class FeatureTests(unittest.TestCase):
    """Tests for lag construction and lag-aware contribution aggregation."""

    def test_lagged_features_drop_incomplete_rows(self) -> None:
        """A one-step lag should remove the first row and preserve its source index."""
        frame = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [10.0, 20.0, 30.0]})
        lagged, original_index = build_lagged_features(frame, lags=1)
        self.assertEqual(lagged.shape, (2, 4))
        np.testing.assert_array_equal(original_index, np.array([1, 2]))
        self.assertEqual(lagged.loc[0, "A"], 2.0)
        self.assertEqual(lagged.loc[0, "A__lag1"], 1.0)

    def test_contributions_are_summed_by_base_variable(self) -> None:
        """Current and lagged copies of a variable should be summed together."""
        frame = pd.DataFrame(
            {
                "XMEAS_1": [1.0, 2.0],
                "XMEAS_1__lag1": [3.0, 4.0],
                "XMEAS_2": [5.0, 6.0],
            }
        )
        aggregated = aggregate_contributions(frame)
        np.testing.assert_array_equal(aggregated["XMEAS_1"], np.array([4.0, 6.0]))
        np.testing.assert_array_equal(aggregated["XMEAS_2"], np.array([5.0, 6.0]))


class MetricTests(unittest.TestCase):
    """Tests for the detection-delay convention used in the report."""

    def test_detection_delay(self) -> None:
        """An alarm on the onset sample should be reported as a one-sample delay."""
        scores = pd.DataFrame(
            {
                "original_index": [1, 2, 3, 4, 5, 6],
                "t2": [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
                "q": [0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
            }
        )
        result = ScoreResult(
            scores=scores,
            contributions=pd.DataFrame({"original_index": scores["original_index"]}),
        )
        thresholds = ThresholdResult(
            t2_threshold=1.0,
            q_threshold=1.0,
            calibration_far=0.0,
            calibration_samples=10,
        )
        metrics = evaluate_fault(
            score_result=result,
            thresholds=thresholds,
            fault_id=1,
            fault_name="test",
            onset=4,
            sampling_interval_seconds=180,
            model_name="PCA",
        )
        self.assertAlmostEqual(metrics["fdr"], 0.6666666667, places=6)
        self.assertEqual(metrics["first_alarm_sample"], 4)
        self.assertEqual(metrics["delay_samples"], 1)
        self.assertEqual(metrics["delay_seconds"], 180)


if __name__ == "__main__":
    unittest.main()
