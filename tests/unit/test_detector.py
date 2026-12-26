import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw
from test_portion_pipelines import _configs, _FakeBackbone, _write_dataset

from food_calorie_estimation.config import DataConfig, ModelConfig
from food_calorie_estimation.pipelines.evaluate_photo import evaluate_photo
from food_calorie_estimation.pipelines.extract_features import backbone_spec
from food_calorie_estimation.pipelines.predict_portion import predict_portion
from food_calorie_estimation.pipelines.train_detector import (
    build_targets,
    detection_frames,
    detection_summary,
    match_detections,
    select_frames,
    train_detector,
)
from food_calorie_estimation.pipelines.train_portion import train_portion
from food_calorie_estimation.vision.detector import (
    FoodDetector,
    box_iou,
    decode_boxes,
    letterbox,
    non_maximum_suppression,
)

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
    observations.to_parquet(data.processed_path, index=False)
    assert model.portion_model is not None
    with np.load(model.portion_model.features_path) as stored:
        arrays = {name: stored[name] for name in stored.files}
    arrays["image_paths"] = observations.image_path.to_numpy().astype(str)
    np.savez_compressed(model.portion_model.features_path, **arrays)
    for row in observations.itertuples():
        image = Image.new("RGB", (int(row.image_width), int(row.image_height)), (120, 120, 120))
        draw = ImageDraw.Draw(image)
        draw.rectangle((row.bbox_xmin, row.bbox_ymin, row.bbox_xmax, row.bbox_ymax), fill=_COLOURS[row.food_class])
        draw.rectangle((row.coin_xmin, row.coin_ymin, row.coin_xmax, row.coin_ymax), fill=(40, 40, 220))
        image.save(row.image_path, format="PNG")


def test_box_helpers_overlap_suppress_and_letterbox() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], dtype=float)

    assert box_iou(boxes[:1], boxes)[0] == pytest.approx([1.0, 81 / 119, 0.0])
    assert non_maximum_suppression(boxes, np.array([0.6, 0.9, 0.5]), 0.5).tolist() == [1, 2]
    canvas = letterbox(Image.new("RGB", (200, 100), (255, 0, 0)), 56)
    assert canvas.size == (56, 56)
    assert canvas.getpixel((10, 10)) == (255, 0, 0) and canvas.getpixel((10, 40)) != (255, 0, 0)


def test_targets_mark_cells_near_the_centre_and_decode_back_to_the_box() -> None:
    boxes = np.array([[0.25, 0.25, 0.75, 0.5], [0.05, 0.8, 0.07, 0.82]])
    classes, targets, positive = build_targets(boxes, np.array([0, 1]), grid=16)

    assert classes[0].sum() == 16 and classes[1].sum() == 1  # 4 x 4 centre cells; a tiny box keeps one cell
    assert positive.sum() == 17 and bool(classes[1, 12, 0])
    centres = (np.arange(16) + 0.5) / 16
    distances = np.stack(
        [
            centres[None, :] - targets[0],
            centres[:, None] - targets[1],
            targets[2] - centres[None, :],
            targets[3] - centres[:, None],
        ]
    )
    decoded = decode_boxes(np.log(np.maximum(distances * 16, 1e-6)))
    assert np.allclose(decoded[:, 6, 8], boxes[0], atol=1e-5)


def test_matching_is_one_to_one_and_average_precision_counts_hits() -> None:
    truth = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], dtype=float)
    detections = np.array([[0, 0, 10, 9], [1, 0, 10, 10], [50, 50, 60, 60]], dtype=float)
    scores = np.array([0.9, 0.8, 0.7])

    matched = match_detections(detections, scores, truth)
    summary = detection_summary(scores, matched >= 0, n_truth=2)

    assert matched.tolist() == [0, -1, -1]  # the duplicate of an already matched object is a false positive
    assert summary["average_precision"] == pytest.approx(0.5)
    assert summary["recall"] == pytest.approx(0.5) and summary["precision"] == pytest.approx(1.0)


def test_detection_frames_keep_test_portions_out_of_training(tmp_path: Path) -> None:
    data, model, _ = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    observations = pd.read_parquet(data.processed_path)
    # Put a test item and a train item on one frame: the frame must become a test frame.
    shared = observations[observations.split == "train"].iloc[[0]].copy()
    shared["image_path"] = observations[observations.split == "test"].image_path.iloc[0]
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
    scores = json.loads(metrics_path.read_text(encoding="utf-8"))["sources"]["test"]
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
