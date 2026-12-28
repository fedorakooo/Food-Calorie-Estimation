from pathlib import Path

import numpy as np
import pytest

from food_calorie_estimation.portion_model import ClassifierRows, Hyperparameters, PortionModel, fit_mode, mass_features
from food_calorie_estimation.vision.classifier import softmax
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


def test_classifier_only_rows_add_a_class_weighed_from_the_image(tmp_path: Path) -> None:
    embeddings, geometry, targets, log_mass, groups, fit = _synthetic()
    labels = (*_LABELS, "sushi")
    rng = np.random.default_rng(5)
    extra = ClassifierRows(
        rng.normal(-4.0, 1.0, size=(30, embeddings.shape[1])),
        np.full(30, 2),
        np.array([f"sushi{index}" for index in range(30)]),
    )

    model, diagnostics = fit_mode(
        "box",
        labels,
        embeddings,
        geometry[:, -3:],
        targets,
        log_mass,
        groups,
        groups,
        fit,
        _HYPER,
        seed=0,
        class_domains=np.array([0, 0, 0]),
        extra=extra,
    )

    assert diagnostics.extra_oof_logits is not None and diagnostics.extra_oof_logits.shape == (30, 3)
    assert (diagnostics.extra_oof_logits.argmax(axis=1) == 2).mean() > 0.9
    # Weighed rows alone set the residual pools; the new class has none of its own.
    assert len(model.residuals.values) == fit.sum()
    assert model.residuals.class_weights[2] == 0
    sushi = rng.normal(-4.0, 1.0, size=(5, embeddings.shape[1]))
    probabilities, predicted = model.predict("box", sushi, np.zeros((5, 3)))
    assert (probabilities.argmax(axis=1) == 2).all()
    # The mass of the never-weighed class comes from the image regressor, as for any other class.
    raw = softmax(model.classifier.logits(sushi))
    assert predicted == pytest.approx(model.mass.heads[0].predict(mass_features("box", raw, np.zeros((5, 3)), sushi)))
    # Its spread comes from leave-class-out residuals: the regressor's error on a class it never saw weighed.
    assert diagnostics.leave_class_out_log_mass is not None
    unseen = model.residuals.unseen
    assert unseen is not None and unseen.classes.tolist() == [False, False, True]
    expected = log_mass[fit] - diagnostics.leave_class_out_log_mass
    assert np.allclose(np.sort(unseen.values), np.sort(expected))
    draws = model.residuals.sample(np.random.default_rng(1), np.full(500, 2))
    assert set(draws.tolist()) <= set(unseen.values.tolist())

    artifact = tmp_path / "portion.json"
    PortionModel(labels, {"box": model}, {}).save(artifact.with_suffix(".npz"), artifact)
    loaded = PortionModel.load(artifact).modes["box"]
    assert loaded.residuals.unseen is not None and loaded.pair_residuals.unseen is not None
    assert np.array_equal(loaded.residuals.unseen.values, unseen.values)
    assert np.allclose(loaded.predict("box", sushi, np.zeros((5, 3)))[1], predicted)
