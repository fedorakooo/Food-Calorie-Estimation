import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw

from food_calorie_estimation.config import DataConfig, ModelConfig
from food_calorie_estimation.pipelines.evaluate_photo import evaluate_photo
from food_calorie_estimation.pipelines.extract_features import backbone_spec
from food_calorie_estimation.pipelines.predict_portion import predict_portion
from food_calorie_estimation.pipelines.train_detector import detection_frames, select_frames, train_detector
from food_calorie_estimation.pipelines.train_portion import train_portion
from food_calorie_estimation.vision.detector import FoodDetector, box_iou

from .portion_helpers import _configs, _FakeBackbone, _write_dataset, _write_features

_COLOURS = {"apple": (200, 40, 40), "bread": (190, 150, 60)}
_PATCH = 7


class _PatchBackbone(_FakeBackbone):
    """Fake frozen network whose patch tokens are the mean colour of every patch."""

    patch_size = _PATCH
    hidden_size = 3

    def patch_tokens(self, images: list[Image.Image]) -> np.ndarray:
        pixels = np.stack([np.asarray(image, dtype=np.float32) / 255.0 for image in images])
        grid = pixels.shape[1] // _PATCH
        return pixels.reshape(len(images), grid, _PATCH, grid, _PATCH, 3).mean(axis=(2, 4)) - 0.5


def _with_detector(tmp_path: Path, model: ModelConfig, epochs: int = 40) -> ModelConfig:
    settings = {
        "version": "detector-test-v1",
        "input_size": 112,
        "width": 8,
        "tokens_path": str(tmp_path / "detector-tokens.npy"),
        "max_train_frames": 40,
        "max_validation_frames": 18,
        "epochs": epochs,
        "batch_size": 8,
        "learning_rate": 0.01,
        "nms_iou": 0.5,
    }
    return ModelConfig.model_validate({**model.model_dump(mode="json"), "detector": settings})


def _write_images(tmp_path: Path, data: DataConfig, model: ModelConfig) -> None:
    """Draw every observation: a class-coloured food rectangle and a blue coin on a grey table."""

    observations = pd.read_parquet(data.processed_path)
    observations["image_path"] = [str(tmp_path / name) for name in observations.image_path]
    # Cover the full size range during threshold calibration, with separate intermediate test sizes.
    sizes = {
        "train": (62, 73, 84, 96, 107, 118),
        "validation": (60, 90, 120),
        "test": (70, 88, 110),
    }
    for (split, _), rows in observations.groupby(["split", "food_class"]):
        side = np.repeat(sizes[str(split)], 3)
        observations.loc[rows.index, "bbox_ymax"] = rows.bbox_ymin + side
        observations.loc[rows.index, "bbox_xmax"] = rows.bbox_xmin + side + np.tile([0, -2, 2], len(side) // 3)
        observations.loc[rows.index, "portion_mass_g"] = 0.02 * side**2 * (1 + rows.food_class.eq("bread").astype(int))
    observations["calories_kcal"] = observations.portion_mass_g * observations.calories_per_100g / 100
    observations["coin_ymax"] = observations.coin_ymin + np.where(observations.index % 3 == 0, 50, 48)
    for row in observations.itertuples():
        image = Image.new("RGB", (int(row.image_width), int(row.image_height)), (120, 120, 120))
        draw = ImageDraw.Draw(image)
        draw.rectangle((row.bbox_xmin, row.bbox_ymin, row.bbox_xmax, row.bbox_ymax), fill=_COLOURS[row.food_class])
        draw.rectangle((row.coin_xmin, row.coin_ymin, row.coin_xmax, row.coin_ymax), fill=(40, 40, 220))
        image.save(row.image_path, format="PNG")
    observations["image_sha256"] = observations.image_path.map(
        lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    )
    observations.to_parquet(data.processed_path, index=False)
    assert model.portion_model is not None
    with np.load(model.portion_model.features_path) as stored:
        embeddings = stored["crop_embeddings"]
    _write_features(model, observations, embeddings)


def test_detection_frames_keep_test_portions_out_of_training(tmp_path: Path) -> None:
    data, model, _ = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    observations = pd.read_parquet(data.processed_path)
    # Put a test item and a train item on one frame: the frame must become a test frame.
    shared = observations[observations.split == "train"].iloc[[0]].copy()
    shared["image_path"] = observations[observations.split == "test"].image_path.iloc[0]
    shared["image_sha256"] = observations[observations.split == "test"].image_sha256.iloc[0]
    shared["sample_id"] = "extra:food-1"
    pd.concat([observations, shared]).to_parquet(data.processed_path, index=False)

    frames = detection_frames(data)
    mixed = frames[frames.n_items == 2].iloc[0]

    assert mixed.split == "test" and not mixed.pure_split
    assert frames.split.value_counts().to_dict() == {"train": 36, "validation": 18, "test": 18}
    assert len(mixed.food_boxes) == 2 and len(mixed.coin_box) == 4
    chosen = select_frames(frames, "train", 10, seed=1)
    assert len(chosen) == 10 and set(chosen.split) == {"train"}


def test_detector_trains_and_drives_whole_photo_prediction_and_evaluation(tmp_path: Path) -> None:
    data, model, experiment = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    _write_images(tmp_path, data, model)
    model = _with_detector(tmp_path, model)
    assert model.portion_model is not None
    backbone = _PatchBackbone(backbone_spec(model.portion_model.backbone))
    portion, detector = tmp_path / "portion.json", tmp_path / "detector.json"
    train_portion(data, model, experiment, portion, tmp_path / "probabilities.parquet", tmp_path / "validation.json")

    train_detector(data, model, 3, detector, tmp_path / "detector-validation.json", backbone=backbone)  # type: ignore[arg-type]

    metadata = json.loads(detector.read_text(encoding="utf-8"))
    assert metadata["train_frames"] == 36 and metadata["validation_frames"] == 18
    assert metadata["validation"]["food"]["average_precision"] > 0.8
    assert metadata["validation"]["coin"]["recall"] > 0.8
    loaded = FoodDetector.load(detector, backbone)  # type: ignore[arg-type]
    test_row = pd.read_parquet(data.processed_path).query("split == 'test'").iloc[0]
    found = loaded.detect(Image.open(test_row.image_path))
    truth = np.array([[test_row.bbox_xmin, test_row.bbox_ymin, test_row.bbox_xmax, test_row.bbox_ymax]])
    foods = [item for item in found if item.label == "food"]
    assert len(foods) == 1 and box_iou(np.array([foods[0].box]), truth)[0, 0] > 0.5
    assert sum(item.label == "coin" for item in found) == 1

    result = predict_portion(
        Path(test_row.image_path), portion, 300, 0.9, 7, backbone=backbone, detector_path=detector  # type: ignore[arg-type]
    )
    assert result["food_boxes_from"] == "detector" and result["mode"] == "scaled"
    assert result["n_items"] == 1 and result["detector_version"] == "detector-test-v1"
    total = result["total_calories_kcal"]
    assert total["items_included"] == 1 and total["items_without_calories"] == 0  # type: ignore[index]
    low, high = result["total_mass_g"]["interval"]  # type: ignore[index]
    assert low <= result["total_mass_g"]["estimate"] <= high  # type: ignore[index]

    metrics_path = tmp_path / "photo-metrics.json"
    evaluate_photo(
        data, experiment, portion, detector, tmp_path / "photo.parquet", metrics_path, backbone=backbone  # type: ignore[arg-type]
    )
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert report["portion_split_status"] == report["detector_split_status"] == "verified"
    scores = report["sources"]["test"]
    assert scores["detection"]["frames"] == 18 and scores["detection"]["recall"] > 0.8
    assert scores["coin"]["recall"] > 0.8
    assert scores["detected_test_items"]["n"] >= 15
    assert scores["photo_totals"]["frames"] == 18
    assert scores["photo_totals"]["calories_kcal"]["mae"] >= 0
    assert scores["photo_totals"]["annotated_boxes"]["calories_kcal"]["n"] == 18


def test_blank_photo_falls_back_to_the_whole_frame(tmp_path: Path) -> None:
    data, model, experiment = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    _write_images(tmp_path, data, model)
    model = _with_detector(tmp_path, model)
    assert model.portion_model is not None
    backbone = _PatchBackbone(backbone_spec(model.portion_model.backbone))
    portion, detector = tmp_path / "portion.json", tmp_path / "detector.json"
    train_portion(data, model, experiment, portion, tmp_path / "probabilities.parquet", tmp_path / "validation.json")
    train_detector(data, model, 3, detector, tmp_path / "detector-validation.json", backbone=backbone)  # type: ignore[arg-type]
    blank = tmp_path / "blank.png"
    Image.new("RGB", (800, 600), (120, 120, 120)).save(blank)

    result = predict_portion(blank, portion, 300, 0.9, 7, backbone=backbone, detector_path=detector)  # type: ignore[arg-type]

    assert result["mode"] == "image" and result["n_items"] == 1
    assert "no_food_detected" in result["items"][0]["warnings"]  # type: ignore[index]


def test_detector_reports_only_sources_with_validation_frames(tmp_path: Path) -> None:
    data, model, _ = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    _write_images(tmp_path, data, model)
    observations = pd.read_parquet(data.processed_path)
    observations.loc[observations.split == "train", "source_dataset"] = "train_only"
    observations.to_parquet(data.processed_path, index=False)

    model = _with_detector(tmp_path, model, epochs=1)
    assert model.portion_model is not None
    backbone = _PatchBackbone(backbone_spec(model.portion_model.backbone))
    metrics = tmp_path / "metrics.json"
    train_detector(data, model, 3, tmp_path / "detector.json", metrics, backbone=backbone)  # type: ignore[arg-type]

    report = json.loads(metrics.read_text(encoding="utf-8"))
    assert report["validation_frames"] == 18
    assert report["validation_by_source"] == {"test": report["validation"]}


def test_detector_preflight_checks_exported_shapes(tmp_path: Path) -> None:
    from scripts.check_environment import check_detector_weights

    from food_calorie_estimation.vision.detector import DETECTOR_CLASSES, build_head

    path = tmp_path / "detector.json"
    config = {
        "classes": DETECTOR_CLASSES,
        "thresholds": dict.fromkeys(DETECTOR_CLASSES, 0.5),
        "input_size": 112,
        "width": 8,
        "hidden_size": 3,
        "nms_iou": 0.5,
    }
    FoodDetector.save(build_head(3, 8), config, path)
    check_detector_weights(path.with_suffix(".npz"), config)

    with pytest.raises(SystemExit, match="ENV008"):
        check_detector_weights(path.with_suffix(".npz"), {**config, "hidden_size": 4})
