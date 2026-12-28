import numpy as np
import pytest

from food_calorie_estimation.portion_model import group_folds, mass_features, view_pairs
from food_calorie_estimation.vision.calibration import classification_metrics, expected_calibration_error
from food_calorie_estimation.vision.geometry import (
    COIN_DIAMETER_MM,
    SCALED_FEATURES,
    scaled_geometry,
    unscaled_geometry,
)


def test_coin_sets_the_metric_scale_and_missing_coin_is_nan() -> None:
    food = np.array([[100.0, 100.0, 200.0, 150.0], [0.0, 0.0, 10.0, 10.0]])
    coin = np.array([[0.0, 0.0, 50.0, 40.0], [np.nan] * 4])

    features = scaled_geometry(food, coin)

    millimetres_per_pixel = COIN_DIAMETER_MM / 50.0
    assert features[0, SCALED_FEATURES.index("log_width_mm")] == pytest.approx(np.log(100 * millimetres_per_pixel))
    assert features[0, SCALED_FEATURES.index("coin_flatness")] == pytest.approx(0.8)
    assert np.isnan(features[1, :5]).all()
    with pytest.raises(ValueError, match="positive width"):
        scaled_geometry(np.array([[5.0, 5.0, 5.0, 9.0]]), coin[:1])
    assert unscaled_geometry(food[:1], np.array([[400.0, 200.0]]))[0].tolist() == pytest.approx(
        [np.log(0.25), np.log(0.25), np.log(2.0)]
    )


def test_group_folds_never_split_a_source_group() -> None:
    groups = np.repeat(np.array([f"g{index}" for index in range(10)]), 3)

    folds = group_folds(groups, 5, seed=4)

    assert all(len(set(folds[groups == group])) == 1 for group in np.unique(groups))
    assert sorted(np.unique(folds).tolist()) == [0, 1, 2, 3, 4]
    assert np.array_equal(folds, group_folds(groups, 5, seed=4))
    with pytest.raises(ValueError, match="fewer source groups"):
        group_folds(groups[:6], 5, seed=4)


def test_view_pairs_only_join_frames_of_the_same_item() -> None:
    units = np.array(["a", "a", "a", "b", "b", "c"])

    pairs = view_pairs(units, seed=1)

    assert pairs.shape == (2, 2)
    assert all(units[first] == units[second] and first != second for first, second in pairs)
    assert np.array_equal(pairs, view_pairs(units, seed=1))


def test_mass_features_reject_wrong_geometry_width() -> None:
    with pytest.raises(ValueError, match="expects 6 geometry"):
        mass_features("scaled", np.ones((2, 2)), np.ones((2, 3)), np.ones((2, 4)))
    assert mass_features("image", np.ones((2, 2)), np.zeros((2, 0)), np.ones((2, 4))).shape == (2, 6)


def test_classification_metrics_reward_calibrated_confidence() -> None:
    targets = np.array([0, 0, 1, 1])
    perfect = np.eye(2)[targets]
    overconfident = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])

    assert classification_metrics(perfect, targets)["macro_f1"] == 1.0
    assert expected_calibration_error(perfect, targets) == 0.0
    assert expected_calibration_error(overconfident, targets) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="one probability row"):
        classification_metrics(perfect[:2], targets)


def test_group_folds_balance_classes_without_separating_related_views() -> None:
    groups = np.repeat(np.arange(18).astype(str), 3)
    targets = np.repeat([0, 1], 27)
    assignment = group_folds(groups, 3, 5, targets)
    for i in range(3):
        assert np.bincount(targets[assignment == i]).tolist() == [9, 9]
    reverse = group_folds(groups[::-1], 3, 5, targets[::-1])
    np.testing.assert_array_equal(assignment, reverse[::-1])
