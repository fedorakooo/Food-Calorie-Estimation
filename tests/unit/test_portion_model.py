from pathlib import Path

import numpy as np
import pytest

from food_calorie_estimation.portion_model import (
    Hyperparameters,
    PortionModel,
    fit_mode,
    group_folds,
    mass_features,
    view_pairs,
)
from food_calorie_estimation.vision.calibration import classification_metrics, expected_calibration_error
from food_calorie_estimation.vision.geometry import (
    COIN_DIAMETER_MM,
    SCALED_FEATURES,
    scaled_geometry,
    unscaled_geometry,
)
from food_calorie_estimation.vision.heads import fit_ridge_head, fit_softmax_head

_HYPER = Hyperparameters(1.0, 1e-4, 1e-3, 0.1, folds=3, residual_prior_groups=5.0)
_LABELS = ("apple", "bread")


def _synthetic(rows_per_group: int = 4, groups_per_class: int = 9):
    rng = np.random.default_rng(0)
    targets, groups, log_mass, embeddings, geometry = [], [], [], [], []
    for label in range(2):
        for group in range(groups_per_class):
            log_volume = rng.normal(12.0, 0.4)
            for _ in range(rows_per_group):
                targets.append(label)
                groups.append(f"{_LABELS[label]}{group:03d}")
                log_mass.append(0.9 * log_volume - 6.0 + 0.5 * label)
                embeddings.append(rng.normal(3.0 * label, 1.0, size=8))
                noisy = log_volume + rng.normal(0, 0.02)
                geometry.append([noisy / 3, noisy / 3, 2 * noisy / 3, noisy, 0.9, 0.0])
    groups_array = np.array(groups)
    held_out_groups = set(np.unique(groups_array)[::4].tolist())
    held_out = np.array([group in held_out_groups for group in groups])
    return np.array(embeddings), np.array(geometry), np.array(targets), np.array(log_mass), groups_array, ~held_out


def _fit(data):
    embeddings, geometry, targets, log_mass, groups, fit = data
    return fit_mode("scaled", _LABELS, embeddings, geometry, targets, log_mass, groups, groups, fit, _HYPER, seed=0)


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


def test_heads_recover_separable_classes_and_a_linear_target() -> None:
    rng = np.random.default_rng(1)
    features = rng.normal(size=(200, 3))
    targets = (features[:, 0] > 0).astype(int)

    head = fit_softmax_head(features, targets, _LABELS, 10.0)
    ridge = fit_ridge_head(features, 2.0 * features[:, 1] + 1.0, 1e-8)

    probabilities = head.probabilities(features)
    assert probabilities.shape == (200, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0)
    assert (probabilities.argmax(axis=1) == targets).mean() > 0.97
    assert ridge.predict(np.array([[0.0, 1.0, 0.0]]))[0] == pytest.approx(3.0, abs=1e-4)
    with pytest.raises(ValueError, match="finite"):
        ridge.predict(np.array([[np.nan, 0.0, 0.0]]))


def test_group_folds_never_split_a_source_group() -> None:
    groups = np.repeat(np.array([f"g{index}" for index in range(10)]), 3)

    folds = group_folds(groups, 5, seed=4)

    assert all(len(set(folds[groups == group])) == 1 for group in np.unique(groups))
    assert sorted(np.unique(folds).tolist()) == [0, 1, 2, 3, 4]
    assert np.array_equal(folds, group_folds(groups, 5, seed=4))
    with pytest.raises(ValueError, match="fewer source groups"):
        group_folds(groups[:6], 5, seed=4)


def test_fit_mode_learns_class_and_mass_and_cross_fits_its_calibration() -> None:
    data = _synthetic()
    embeddings, geometry, targets, log_mass, groups, fit = data

    model, diagnostics = _fit(data)
    probabilities, predicted = model.predict("scaled", embeddings[~fit], geometry[~fit])

    assert (probabilities.argmax(axis=1) == targets[~fit]).mean() > 0.9
    assert np.abs(predicted - log_mass[~fit]).mean() < 0.1
    # One out-of-fold residual per fitted row, and one per pair of frames of the same item.
    assert len(model.residuals.values) == fit.sum() == len(diagnostics.oof_log_mass)
    assert len(model.pair_residuals.values) == fit.sum() // 2
    assert model.pair_residuals.values.std() <= model.residuals.values.std()
    assert model.classifier.temperature > 0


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


def test_portion_model_round_trips_without_pickle(tmp_path: Path) -> None:
    data = _synthetic()
    embeddings, geometry = data[0], data[1]
    model, _ = _fit(data)
    artifact = tmp_path / "portion.json"

    PortionModel(_LABELS, {"scaled": model}, {"model_version": "test-v1"}).save(artifact.with_suffix(".npz"), artifact)
    loaded = PortionModel.load(artifact)

    first = model.predict("scaled", embeddings, geometry)
    second = loaded.modes["scaled"].predict("scaled", embeddings, geometry)
    assert loaded.labels == _LABELS
    assert loaded.metadata["model_version"] == "test-v1"
    assert np.allclose(first[0], second[0]) and np.allclose(first[1], second[1])
    assert np.array_equal(loaded.modes["scaled"].pair_residuals.values, model.pair_residuals.values)
    assert np.array_equal(loaded.modes["scaled"].residuals.class_weights, model.residuals.class_weights)
    artifact.with_suffix(".npz").unlink()
    with pytest.raises(ValueError, match="weights do not exist"):
        PortionModel.load(artifact)


def test_classification_metrics_reward_calibrated_confidence() -> None:
    targets = np.array([0, 0, 1, 1])
    perfect = np.eye(2)[targets]
    overconfident = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]])

    assert classification_metrics(perfect, targets)["macro_f1"] == 1.0
    assert expected_calibration_error(perfect, targets) == 0.0
    assert expected_calibration_error(overconfident, targets) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="one probability row"):
        classification_metrics(perfect[:2], targets)
