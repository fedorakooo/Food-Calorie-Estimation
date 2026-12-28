import numpy as np
import pytest

from food_calorie_estimation.portion_model import ClassifierRows, Hyperparameters, fit_mode, group_folds


def test_oof_excludes_shared_images_from_mass_and_classifier_training() -> None:
    rng = np.random.default_rng(42)
    groups = np.array([f"group{i}" for i in range(32)])
    targets = np.arange(len(groups)) % 2
    folds = group_folds(groups, 3, 5, targets)
    conflicting = np.flatnonzero((folds == folds[-1]) & (targets != targets[0]))[0]
    extra_row = len(groups) - 1
    assert folds[0] != folds[extra_row]
    hashes = np.array([f"{i:064x}" for i in range(len(groups))])
    hashes[extra_row] = hashes[conflicting] = hashes[0]
    embeddings = rng.normal(size=(len(groups), 4))
    mass = rng.normal(size=extra_row)

    def evaluate() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        _, report = fit_mode(
            "image",
            ("apple", "bread"),
            embeddings[:-1],
            np.empty((extra_row, 0)),
            targets[:-1],
            mass,
            groups[:-1],
            groups[:-1],
            np.ones(extra_row, dtype=bool),
            Hyperparameters(1.0, 1e-4, 1e-3, 0.1, 3, 5.0),
            5,
            extra=ClassifierRows(embeddings[-1:], targets[-1:], groups[-1:], hashes[-1:]),
            image_hashes=hashes[:-1],
        )
        assert report.leave_class_out_log_mass is not None
        assert report.extra_oof_logits is not None
        return report.oof_logits, report.oof_log_mass, report.leave_class_out_log_mass, report.extra_oof_logits

    logits, oof, unseen, extra = evaluate()
    mass[conflicting] += 5.0
    _, changed, changed_unseen, _ = evaluate()
    assert oof[0] == pytest.approx(changed[0])
    assert unseen[0] == pytest.approx(changed_unseen[0])
    assert not np.allclose(oof, changed)
    embeddings[extra_row] += 10.0
    updated_logits, updated_mass, _, _ = evaluate()
    np.testing.assert_allclose(logits[0], updated_logits[0])
    np.testing.assert_allclose(changed[0], updated_mass[0])
    embeddings[extra_row] -= 10.0
    embeddings[0] -= 10.0
    np.testing.assert_allclose(extra, evaluate()[-1])


def test_oof_fails_before_fitting_if_all_groups_share_one_image() -> None:
    groups = np.array(["a", "b", "c", "d"])
    with pytest.raises(ValueError, match="MLS005"):
        fit_mode(
            "image",
            ("apple", "bread"),
            np.ones((4, 2)),
            np.empty((4, 0)),
            np.array([0, 1, 0, 1]),
            np.ones(4),
            groups,
            groups,
            np.ones(4, dtype=bool),
            Hyperparameters(1.0, 1e-4, 1e-3, 0.1, 2, 5.0),
            5,
            image_hashes=np.array(["0" * 64] * 4),
        )


def test_classifier_rows_require_one_hash_per_embedding() -> None:
    with pytest.raises(ValueError, match="MLS001"):
        ClassifierRows(np.ones((2, 4)), np.array([0, 1]), np.array(["a", "b"]), np.array(["0" * 64]))
