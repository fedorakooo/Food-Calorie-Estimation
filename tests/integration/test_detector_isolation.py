from pathlib import Path

import pandas as pd
import pytest

from food_calorie_estimation.config import DataConfig, ModelConfig, load_yaml_config
from food_calorie_estimation.pipelines.train_detector import (
    detection_frames,
    detector_split_fingerprint,
    train_detector,
)

from .portion_helpers import _configs, _write_dataset


def test_detector_honors_recognition_and_protects_aliases(tmp_path: Path) -> None:
    data, model, _ = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    rows = pd.read_parquet(data.processed_path).iloc[:8].copy()
    rows["has_portion_label"] = [True, True, False, False, False, False, True, False]
    rows["split"] = ["train", "validation", None, None, None, None, "train", None]
    rows["recognition_split"] = [None, None, "test", "validation", None, "train", None, "test"]
    rows.loc[:1, "image_sha256"] = rows.at[2, "image_sha256"]
    for column in ("image_path", "image_sha256"):
        rows.at[7, column] = rows.at[6, column]
    rows.to_parquet(data.processed_path, index=False)
    frames = detection_frames(data)
    assert frames.set_index("image_path").split.to_dict() == {
        rows.at[2, "image_path"]: "test",
        rows.at[3, "image_path"]: "validation",
        rows.at[5, "image_path"]: "train",
        rows.at[6, "image_path"]: "test",
    }
    assert not frames.pure_split.any()


def test_detector_rejects_empty_fit_before_loading_tokens(tmp_path: Path) -> None:
    data, model, _ = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    rows = pd.read_parquet(data.processed_path)
    rows["split"] = "test"
    rows.to_parquet(data.processed_path, index=False)
    with pytest.raises(ValueError, match="MLS005"):
        train_detector(
            data,
            load_yaml_config("configs/model.yaml", ModelConfig),
            42,
            tmp_path / "detector.json",
            tmp_path / "metrics.json",
        )


def test_detector_split_fingerprint_is_independent_of_order_and_local_paths(tmp_path: Path) -> None:
    data, model, _ = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    expected = detector_split_fingerprint(detection_frames(data))
    rows = pd.read_parquet(data.processed_path).iloc[::-1].copy()
    rows["image_path"] = "elsewhere/" + rows.image_path
    rows.to_parquet(data.processed_path, index=False)
    assert detector_split_fingerprint(detection_frames(data).iloc[::-1]) == expected
    rows.at[0, "split"] = "test"
    rows.to_parquet(data.processed_path, index=False)
    assert detector_split_fingerprint(detection_frames(data)) != expected


def test_detector_protects_external_classifier_test_hashes(tmp_path: Path) -> None:
    data, model, _ = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    digest = pd.read_parquet(data.processed_path).image_sha256.iloc[0]
    external = tmp_path / "food101.parquet"
    pd.DataFrame({"image_sha256": [digest], "recognition_split": ["test"]}).to_parquet(external, index=False)
    configured = load_yaml_config("configs/data.yaml", DataConfig)
    assert configured.food101 is not None
    data = data.model_copy(update={"food101": configured.food101.model_copy(update={"processed_path": external})})
    assert digest not in set(detection_frames(data).image_sha256)
