from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from food_calorie_estimation.config import FpbSourceConfig
from food_calorie_estimation.data.fpb import build_fpb_observations, portion_group, read_yolo_labels
from food_calorie_estimation.portion_model import ResidualPool

_REVISION = "0" * 40


def _write_fpb(root: Path) -> None:
    (root / "data.yaml").write_text("nc: 3\nnames: ['plov', 'bread', 'water']\n", encoding="utf-8")
    labels = {
        # Two frames of one weighed plov portion land in different published splits.
        ("train", "plov_big_1"): "0 0.5 0.5 0.4 0.2 446.9\n",
        ("test", "plov_big_2"): "0 0.5 0.5 0.2 0.2 446.9\n",
        # A set: the same plov portion again, bread, and a drink that was never weighed.
        ("val", "set_lunch_1"): "0 0.25 0.25 0.5 0.5 446.9\n1 0.75 0.75 0.2 0.2 45\n2 0.1 0.9 0.1 0.1 -1\n",
        ("train", "empty_1"): "",
    }
    for (split, stem), text in labels.items():
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels" / f"{stem}.txt").write_text(text, encoding="utf-8")
        shade = 40 * len(list(root.glob("*/images/*.jpg")))
        Image.new("RGB", (200, 100), color=(shade, 90, 60)).save(root / split / "images" / f"{stem}.jpg")
    # A byte-identical copy of a frame in another published split must be dropped.
    (root / "val" / "labels" / "plov_big_1_copy.txt").write_text("0 0.5 0.5 0.4 0.2 446.9\n", encoding="utf-8")
    copy = root / "val" / "images" / "plov_big_1_copy.jpg"
    copy.write_bytes((root / "train" / "images" / "plov_big_1.jpg").read_bytes())
    # A label without its image must be reported, not silently dropped.
    (root / "train" / "labels" / "orphan.txt").write_text("1 0.5 0.5 0.2 0.2 30\n", encoding="utf-8")


def _config(root: Path) -> FpbSourceConfig:
    return FpbSourceConfig(
        raw_root=root,
        revision=_REVISION,
        processed_path=root / "fpb.parquet",
        class_aliases={"bread": "rye_bread"},
    )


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


def test_build_fpb_observations_maps_boxes_groups_and_eligibility(tmp_path: Path) -> None:
    _write_fpb(tmp_path)

    observations, audit = build_fpb_observations(_config(tmp_path), {"plov": 150.0})

    assert len(observations) == 5
    assert set(observations.source_dataset) == {"fpb"}
    plov = observations.loc[observations.food_class.eq("plov")]
    # The same weighed dish is one group even across published splits and inside a set.
    assert plov.group_id.nunique() == 1
    assert set(plov.source_split) == {"train", "val", "test"}
    first = observations.loc[observations.sample_id.eq("fpb:plov_big_1:food-0")].iloc[0]
    assert [first.bbox_xmin, first.bbox_ymin, first.bbox_xmax, first.bbox_ymax] == pytest.approx([60, 40, 140, 60])
    assert first.calories_kcal == pytest.approx(446.9 * 1.5)
    assert first.is_eligible and first.has_portion_label and first.n_food_objects == 1
    bread = observations.loc[observations.raw_label.eq("bread")].iloc[0]
    assert bread.food_class == "rye_bread"
    assert bread.has_portion_label and not bread.is_eligible
    assert bread.exclusion_reason == "missing_energy_density"
    water = observations.loc[observations.food_class.eq("water")].iloc[0]
    assert not water.has_portion_label and water.exclusion_reason == "missing_mass_record"
    assert observations.coin_xmin.isna().all()
    assert audit["label_files_seen"] == 6
    assert audit["exclusion_counts"]["duplicate_image"] == 1
    assert audit["missing_images"] == ["orphan.txt"]
    assert audit["rows_with_box_and_mass"] == 4
    assert audit["source_groups"] == 2
    assert list(audit["duplicate_image_hashes"].values()) == [["plov_big_1.jpg", "plov_big_1_copy.jpg"]]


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
