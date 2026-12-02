import io
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from food_calorie_estimation.config import Food101SourceConfig
from food_calorie_estimation.data.food101 import (
    build_food101_observations,
    class_names,
    recognition_split,
    sample_rows,
)

_REVISION = "0" * 40
_CARD = """---
license:
- unknown
dataset_info:
  features:
  - name: image
    dtype: image
  - name: label
    dtype:
      class_label:
        names:
          '0': apple_pie
          '1': donuts
          '2': sushi
---
# Food-101
"""


def _jpeg(shade: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), color=(shade, 100, 50)).save(buffer, format="JPEG")
    return buffer.getvalue()


def _write_shard(path: Path, labels: list[int], first_shade: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [{"bytes": _jpeg(first_shade + 9 * index), "path": f"{1000 + index}.jpg"} for index in range(len(labels))]
    pq.write_table(pa.table({"image": images, "label": labels}), path)


def _config(root: Path, train_cap: int = 3) -> Food101SourceConfig:
    (root / "README.md").write_text(_CARD, encoding="utf-8")
    # Shards are ordered by class, as on the hub: a per-class cap must span shards.
    _write_shard(root / "data" / "train-0.parquet", [0, 0, 0, 0, 1, 1], 0)
    _write_shard(root / "data" / "train-1.parquet", [1, 1, 2, 2], 80)
    _write_shard(root / "data" / "test-0.parquet", [0, 1, 2, 2], 160)
    return Food101SourceConfig(
        raw_root=root,
        revision=_REVISION,
        processed_path=root / "food101.parquet",
        images_dir=root / "images",
        train_shards=("data/train-0.parquet", "data/train-1.parquet"),
        test_shards=("data/test-0.parquet",),
        max_train_images_per_class=train_cap,
        max_test_images_per_class=1,
        class_aliases={"donuts": "doughnut"},
    )


def test_class_names_come_from_the_dataset_card(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text(_CARD, encoding="utf-8")

    assert class_names(tmp_path / "README.md") == ["apple_pie", "donuts", "sushi"]
    (tmp_path / "README.md").write_text("no front matter", encoding="utf-8")
    with pytest.raises(ValueError, match="front matter"):
        class_names(tmp_path / "README.md")


def test_sample_rows_caps_every_class_and_is_seeded() -> None:
    labels = np.array([0, 0, 0, 1, 1, 2])

    chosen = sample_rows(labels, 2, seed=3)

    assert np.bincount(labels[chosen]).tolist() == [2, 2, 1]
    assert chosen.tolist() == sample_rows(labels, 2, seed=3).tolist()


def test_recognition_split_keeps_test_and_hashes_train() -> None:
    assert recognition_split("test", "anything", 1) == "test"
    splits = {recognition_split("train", str(key), 1) for key in range(200)}
    assert splits == {"train", "validation"}


def test_build_food101_observations_samples_aliases_and_marks_rows_class_only(tmp_path: Path) -> None:
    config = _config(tmp_path)

    observations, audit = build_food101_observations(config, {"doughnut": 434.0}, seed=7)

    assert audit["class_counts"] == {"apple_pie": 4, "doughnut": 4, "sushi": 3}
    assert audit["classes_without_energy_density"] == ["apple_pie", "sushi"]
    test = observations.loc[observations.recognition_split.eq("test")]
    assert len(test) == 3 and set(test.source_split) == {"test"}
    assert set(observations.loc[observations.source_split.eq("train"), "recognition_split"]) <= {"train", "validation"}
    assert not observations.has_portion_label.any() and observations.portion_mass_g.isna().all()
    # The whole photo is the food box.
    assert (observations.bbox_xmax == observations.image_width).all()
    assert observations.n_food_objects.eq(1).all()
    assert observations.loc[observations.food_class.eq("doughnut"), "raw_label"].eq("donuts").all()
    assert observations.sample_id.is_unique and observations.group_id.is_unique
    # A second run reuses the written files and yields the same table.
    again, _ = build_food101_observations(config, {"doughnut": 434.0}, seed=7)
    assert again.sample_id.tolist() == observations.sample_id.tolist()
