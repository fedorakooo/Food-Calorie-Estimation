from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from food_calorie_estimation.data.fpb import portion_group, read_yolo_labels, recognition_splits, scene_key
from food_calorie_estimation.portion_model import ResidualPool, UnseenResiduals


def test_read_yolo_labels_treats_non_positive_weight_as_unknown(tmp_path: Path) -> None:
    path = tmp_path / "label.txt"
    path.write_text("3 0.5 0.4 0.2 0.1 120.5\n\n7 0.1 0.2 0.3 0.4 -1\n", encoding="utf-8")

    assert read_yolo_labels(path) == [(3, 0.5, 0.4, 0.2, 0.1, 120.5), (7, 0.1, 0.2, 0.3, 0.4, None)]


def test_read_yolo_labels_rejects_rows_without_a_weight_column(tmp_path: Path) -> None:
    path = tmp_path / "label.txt"
    path.write_text("3 0.5 0.4 0.2 0.1\n", encoding="utf-8")

    with pytest.raises(ValueError, match="expected 6 columns"):
        read_yolo_labels(path)


def test_portion_group_is_the_weighed_dish() -> None:
    assert portion_group("plov", 446.9, "a") == portion_group("plov", 446.9, "b") == "fpb:plov:446.9"
    assert portion_group("plov", None, "a") != portion_group("plov", None, "b")


def test_residual_pool_falls_back_to_the_domain_of_the_class() -> None:
    values = np.concatenate([np.full(50, -1.0), np.full(50, 5.0)])
    classes = np.concatenate([np.zeros(50, dtype=int), np.ones(50, dtype=int)])
    groups = np.array([f"g{index}" for index in range(100)])
    # Class 2 has no residuals of its own; it belongs to the domain of class 1.
    pool = ResidualPool.build(values, classes, groups, 3, prior_groups=np.inf, class_domains=np.array([0, 1, 1]))

    draws = pool.sample(np.random.default_rng(0), np.array([0] * 200 + [2] * 200))

    assert set(draws[:200]) == {-1.0}
    assert set(draws[200:]) == {5.0}
    single = ResidualPool.build(values, classes, groups, 3, prior_groups=np.inf)
    assert set(single.sample(np.random.default_rng(0), np.array([2] * 200))) == {-1.0, 5.0}


def test_unweighed_items_inherit_the_split_of_their_frame_or_are_dropped() -> None:
    observations = pd.DataFrame(
        {
            "image_path": [
                "a.jpg",
                "a.jpg",
                "b.jpg",
                "b.jpg",
                "b.jpg",
                "IMG_1.jpg",
                "d.jpg",
                "toast_big_RGB_IMG_1.jpg",
                "x/toast_big_depth_no_ref_Color.jpg",
                "toast_big_RGB_IMG_2.jpg",
            ],
            "food_class": ["plov", "tea", "plov", "rice", "tea", "tea", "plov", "toast", "toast", "tea"],
            "split": ["test", None, "train", "validation", None, None, "train", "test", None, None],
            "has_portion_label": [True, False, True, True, False, False, True, True, False, False],
            "bbox_xmin": [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, None, 0.0, 1.0, 1.0],
        }
    )

    splits = recognition_splits(observations)

    # Frame a holds a test portion; frame b mixes splits; IMG_1 has no scene and nothing weighed.
    # The unweighed toast frame belongs to the scene of a weighed test toast; the tea there has no weighed twin.
    assert splits.tolist() == [None, "test", None, None, None, "train", None, None, "test", "train"]
    assert scene_key("data/raw/toast_big_RGB_IMG_1.jpg") == scene_key(r"C:\raw\toast_big_RGB_IMG_1.jpg") == "toast_big"
    assert scene_key("IMG_20240513_145232_jpg.rf.c55f.jpg") is None


def test_never_weighed_classes_draw_leave_class_out_residuals_of_their_domain() -> None:
    unseen = UnseenResiduals(np.array([7.0, 7.0, -9.0]), np.array([1, 1, 0]), np.array([False, False, True]))
    pool = ResidualPool.build(
        np.zeros(10),
        np.zeros(10, dtype=int),
        np.array([f"g{index}" for index in range(10)]),
        3,
        prior_groups=5.0,
        class_domains=np.array([0, 1, 1]),
        unseen=unseen,
    )

    draws = pool.sample(np.random.default_rng(0), np.array([0] * 50 + [2] * 50))

    # A weighed class keeps its own residuals; the never-weighed class 2 (domain 1) takes domain 1's unseen ones.
    assert set(draws[:50]) == {0.0}
    assert set(draws[50:]) == {7.0}
    with pytest.raises(ValueError, match="one entry per class"):
        ResidualPool.build(np.zeros(2), np.zeros(2, dtype=int), np.array(["a", "b"]), 2, 5.0, unseen=unseen)


def test_unweighed_frame_keeps_only_the_protected_scene_assignment() -> None:
    observations = pd.DataFrame(
        {
            "image_path": [
                "mix_big_1.jpg",
                "mix_big_2.jpg",
                "mix_big_3.jpg",
                "mix_big_3.jpg",
                "mix_big_4.jpg",
                "mix_big_5.jpg",
                "mix_big_5.jpg",
            ],
            "food_class": ["tea", "rice", "tea", "rice", "plov", "plov", "apple"],
            "split": ["train", "test", None, None, "validation", None, None],
            "has_portion_label": [True, True, False, False, True, False, False],
            "bbox_xmin": [1.0] * 7,
        }
    )
    expected = [None, None, None, "test", None, "validation", None]
    assert recognition_splits(observations).tolist() == expected
    assert recognition_splits(observations.iloc[::-1]).sort_index().tolist() == expected
