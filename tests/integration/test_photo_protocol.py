import hashlib
import json
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from food_calorie_estimation.pipelines.evaluate_photo import evaluate_photo
from food_calorie_estimation.pipelines.extract_features import backbone_spec
from food_calorie_estimation.pipelines.predict_portion import predict_portion
from food_calorie_estimation.portion_model import PortionModel, ResidualPool
from food_calorie_estimation.vision.detector import Detection, FoodDetector
from food_calorie_estimation.vision.embeddings import FrozenBackbone

from .portion_helpers import _configs, _FakeBackbone, _write_dataset


@pytest.mark.parametrize(
    "foods,coin,classes,state",
    [
        (0, False, ["apple"], "complete"),
        (0, True, ["apple"], "complete"),
        (1, True, ["apple"], "complete"),
        (1, False, ["water"], "complete"),
        (1, False, ["unknown"], "unavailable"),
        (1, False, ["unsupported"], "unavailable"),
        (2, False, ["unknown", "apple"], "partial"),
        (2, False, ["unknown", "unsupported"], "unavailable"),
    ],
)
def test_inference_and_photo_totals_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, foods: int, coin: bool, classes: list[str], state: str
) -> None:
    data, settings, experiment = _configs(tmp_path)
    _write_dataset(tmp_path, data, settings)
    image = tmp_path / "test.jpg"
    Image.new("RGB", (800, 600), "pink").save(image)
    frame = pd.read_parquet(data.processed_path).query("split == 'test'").iloc[:1].copy()
    frame["image_path"] = str(image)
    frame["image_sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
    frame.to_parquet(data.processed_path, index=False)
    detections = [
        Detection((100, 100, 200, 200), "food", 0.9),
        Detection((300, 100, 400, 200), "food", 0.8),
    ][:foods]
    if coin:
        detections.append(Detection((500, 300, 550, 350), "coin", 0.9))
    detector = Mock(spec=FoodDetector, metadata={})
    detector.detect.return_value = detections
    monkeypatch.setattr(FoodDetector, "load", Mock(return_value=detector))
    pool = ResidualPool(np.array([-0.2, 0.2]), np.array([0, 0]), np.zeros(3), np.zeros(3, dtype=int))
    head = Mock(residuals=pool)
    probabilities = {"apple": [1, 0, 0], "water": [0, 1, 0], "unknown": [0.2, 0, 0.8], "unsupported": [0, 0, 1]}

    def predict(mode: str, embeddings: np.ndarray, geometry: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return np.array([probabilities[k] for k in classes[: len(embeddings)]]), np.full(len(embeddings), np.log(100.0))

    head.predict.side_effect = predict
    model = PortionModel(
        ("apple", "water", "unknown"),
        dict.fromkeys(("image", "box", "scaled"), head),
        {
            "energy_density_kcal_per_100g": {"apple": 50, "water": 0},
            "hyperparameters": {"energy_density_cv": 0.1},
        },
    )
    monkeypatch.setattr(PortionModel, "load", Mock(return_value=model))
    assert settings.portion_model
    backbone = cast(FrozenBackbone, _FakeBackbone(backbone_spec(settings.portion_model.backbone)))
    artifact = tmp_path / "model.json"
    preds, metrics = tmp_path / "preds.parquet", tmp_path / "metrics.json"
    evaluate_photo(data, experiment, artifact, tmp_path / "detector.json", preds, metrics, backbone=backbone)
    detector.detect.assert_called_once()
    moved = tmp_path / "copy.jpg"
    moved.write_bytes(image.read_bytes())
    result = predict_portion(
        moved,
        artifact,
        experiment.n_simulations,
        experiment.interval_level,
        experiment.seed,
        backbone=backbone,
        detector=detector,
    )
    row = pd.read_parquet(tmp_path / "preds-frames.parquet").iloc[0].to_dict()
    mass = result["total_mass_g"]
    assert isinstance(mass, dict) and row["predicted_mass"] == mass["estimate"]
    assert row["inference_mode"] == result["mode"] == ("image" if not foods else "scaled" if coin else "box")
    assert row["calorie_status"] == state
    total = result["total_calories_kcal"]
    if isinstance(total, dict):
        assert row["predicted_calories"] == total["mean"]
        assert [row["calories_lower"], row["calories_upper"]] == total["interval"]
    else:
        assert state == "unavailable" and pd.isna(row["predicted_calories"])
    report = json.loads(metrics.read_text())
    assert report["evaluation_protocol_version"] == 2
    assert report["portion_split_status"] == report["detector_split_status"] == "legacy_unverified"
    scores = report["sources"]["test"]
    if state == "partial":
        assert isinstance(total, dict)
        assert total["items_without_calories"] == total["items_included"] == 1
        probabilities["unknown"] = probabilities["water"]
        complete = predict_portion(
            image,
            artifact,
            experiment.n_simulations,
            experiment.interval_level,
            experiment.seed,
            backbone=backbone,
            detector=detector,
        )["total_calories_kcal"]
        assert isinstance(complete, dict)
        # Replacing the first item with water must preserve the second item's random stream.
        assert complete["mean"] == total["mean"]
        assert complete["interval"] == total["interval"]
    if classes == ["water"]:
        assert isinstance(total, dict) and total["mean"] == 0.0
    totals = scores["photo_totals"]
    assert totals["calorie_availability"][f"{state}_frames"] == 1
    assert totals["calories_kcal"]["n"] == int(state == "complete")
    assert totals["annotated_boxes"]["calories_kcal"]["n"] == int(classes[0] in ("apple", "water"))
    assert totals["mass_g"]["n"] == 1
    assert scores["detection"]["detections"] == foods
    assert len(pd.read_parquet(preds)) == foods
    if not foods:
        assert scores["detection"]["recall"] == 0 and scores["fallback_frames"] == 1
        assert totals["zero_on_miss"]["mass_g"]["mae"] == pytest.approx(frame.portion_mass_g.iloc[0])
