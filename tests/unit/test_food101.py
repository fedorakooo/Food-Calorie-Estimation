import numpy as np

from food_calorie_estimation.data.food101 import recognition_split, sample_rows


def test_sample_rows_caps_every_class_and_is_seeded() -> None:
    labels = np.array([0, 0, 0, 1, 1, 2])

    chosen = sample_rows(labels, 2, seed=3)

    assert np.bincount(labels[chosen]).tolist() == [2, 2, 1]
    assert chosen.tolist() == sample_rows(labels, 2, seed=3).tolist()


def test_recognition_split_keeps_test_and_hashes_train() -> None:
    assert recognition_split("test", "anything", 1) == "test"
    splits = {recognition_split("train", str(key), 1) for key in range(200)}
    assert splits == {"train", "validation"}
