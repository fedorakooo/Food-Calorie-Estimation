import numpy as np
import pytest

from food_calorie_estimation.calorie_model import evaluate_estimates


def test_evaluate_estimates_reports_point_and_interval_metrics() -> None:
    metrics = evaluate_estimates(
        np.array([100.0, 200.0]),
        np.array([110.0, 190.0]),
        np.array([90.0, 170.0]),
        np.array([120.0, 210.0]),
    )

    assert metrics == {
        "mae_kcal": 10.0,
        "median_absolute_error_kcal": 10.0,
        "rmse_kcal": 10.0,
        "mean_error_kcal": 0.0,
        "interval_coverage": 1.0,
        "mean_interval_width_kcal": 35.0,
        "median_interval_width_kcal": 35.0,
        "mean_interval_score_kcal": 35.0,
    }


def test_evaluate_estimates_rejects_invalid_intervals() -> None:
    with pytest.raises(ValueError, match="lower bounds"):
        evaluate_estimates(np.array([100.0]), np.array([100.0]), np.array([110.0]), np.array([90.0]))
