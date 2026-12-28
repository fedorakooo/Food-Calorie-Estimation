import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from food_calorie_estimation.config import DataConfig, Food101SourceConfig, FpbSourceConfig, ModelConfig
from food_calorie_estimation.pipelines import extract_features as extract_features_module
from food_calorie_estimation.pipelines.evaluate_portion import evaluate_portion
from food_calorie_estimation.pipelines.extract_features import backbone_spec, load_feature_store
from food_calorie_estimation.pipelines.predict_portion import predict_portion
from food_calorie_estimation.pipelines.train_portion import train_portion
from food_calorie_estimation.portion_model import PortionModel
from food_calorie_estimation.vision.embeddings import BackboneSpec

from .portion_helpers import (
    _DENSITY,
    _EMBEDDING_SIZE,
    _REVISION,
    _configs,
    _FakeBackbone,
    _synthetic_hash,
    _write_dataset,
    _write_features,
)


def test_portion_pipeline_trains_evaluates_and_predicts(tmp_path: Path) -> None:
    data, model, experiment = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    artifact = tmp_path / "models" / "portion.json"
    metrics_path = tmp_path / "runs" / "test-metrics.json"

    train_portion(data, model, experiment, artifact, tmp_path / "probabilities.parquet", tmp_path / "validation.json")
    evaluate_portion(data, model, experiment, artifact, tmp_path / "predictions.parquet", metrics_path)

    metadata = json.loads(artifact.read_text(encoding="utf-8"))
    assert metadata["model_version"] == "portion-test-v1"
    assert metadata["energy_density_kcal_per_100g"] == _DENSITY
    assert metadata["modes"] == ["scaled", "box", "image"]
    assert metadata["fitted_splits"] == ["train", "validation"]
    probabilities = pd.read_parquet(tmp_path / "probabilities.parquet")
    assert set(probabilities.class_name) == {"apple", "bread", "other_or_unknown"}
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metadata["energy_density_fingerprint"] == metrics["energy_density_fingerprint"]
    test = metrics["test"]
    assert metrics["evaluation_split"] == "test"
    assert test["source_groups"] == 6
    assert test["classification"]["scaled"]["accuracy"] > 0.9
    scaled = test["calories_kcal"]["portion_scaled"]
    prior = test["calories_kcal"]["class_prior"]
    # The portion is visible through the coin-scaled box, so it must beat the class-prior baseline.
    assert scaled["mae"] < prior["mae"]
    assert 0 <= scaled["interval_coverage"] <= 1
    assert scaled["bootstrap_95_ci"]["mae"]["lower"] <= scaled["mae"] <= scaled["bootstrap_95_ci"]["mae"]["upper"]
    assert metrics["grouped_cross_validation"]["folds"] == 3
    assert sum(test["portion_scaled_mean_variance_shares"].values()) == pytest.approx(1.0)
    predictions = pd.read_parquet(tmp_path / "predictions.parquet")
    assert set(predictions.model_name) >= {"class_prior", "portion_scaled", "portion_box", "portion_image"}
    # Averaging views of one portion cannot be scored on more rows than there are frames.
    pair = test["calories_kcal"]["portion_scaled_pair"]
    assert pair["rows"] < scaled["rows"]
    assert test["calories_kcal"]["portion_scaled_all_frames"]["rows"] == 6
    assert "portion_scaled_pair" in metrics["grouped_cross_validation"]["calories_kcal"]


def test_predict_portion_uses_the_best_available_mode_and_is_seeded(tmp_path: Path) -> None:
    data, model, experiment = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    artifact = tmp_path / "portion.json"
    train_portion(data, model, experiment, artifact, tmp_path / "probabilities.parquet", tmp_path / "validation.json")
    data.energy_density_path.unlink()
    # The fake backbone emits 6 colour statistics, matching the synthetic embedding width.
    image_path = tmp_path / "meal.png"
    Image.new("RGB", (800, 600), color=(200, 40, 40)).save(image_path)
    assert model.portion_model is not None
    backbone = _FakeBackbone(backbone_spec(model.portion_model.backbone))
    food, coin = (100.0, 100.0, 190.0, 190.0), (500.0, 300.0, 550.0, 350.0)

    scaled = predict_portion(image_path, artifact, 500, 0.9, 7, [food], coin, backbone=backbone)  # type: ignore[arg-type]
    repeat = predict_portion(image_path, artifact, 500, 0.9, 7, [food], coin, backbone=backbone)  # type: ignore[arg-type]
    legacy = json.loads(artifact.read_text())
    for key in ("energy_density_schema_version", "energy_density_fingerprint", "energy_density_cv_by_class"):
        del legacy[key]
    artifact.write_text(json.dumps(legacy))
    legacy_result = predict_portion(image_path, artifact, 500, 0.9, 7, [food], coin, backbone=backbone)  # type: ignore[arg-type]
    boxed = predict_portion(image_path, artifact, 500, 0.9, 7, [food], backbone=backbone)  # type: ignore[arg-type]
    whole = predict_portion(image_path, artifact, 500, 0.9, 7, backbone=backbone)  # type: ignore[arg-type]

    assert scaled == repeat == legacy_result
    assert [scaled["mode"], boxed["mode"], whole["mode"]] == ["scaled", "box", "image"]
    item = scaled["items"][0]  # type: ignore[index]
    low, high = item["calories_kcal"]["interval"]
    assert low <= item["calories_kcal"]["median"] <= high
    assert item["warnings"][0] == "research_only"
    assert "no_scale_reference" in boxed["items"][0]["warnings"]  # type: ignore[index]
    assert "no_food_localization" in whole["items"][0]["warnings"]  # type: ignore[index]
    assert scaled["total_calories_kcal"] is not None
    second_view = tmp_path / "meal-side.png"
    Image.new("RGB", (800, 600), color=(190, 50, 50)).save(second_view)
    views = predict_portion([image_path, second_view], artifact, 500, 0.9, 7, backbone=backbone)  # type: ignore[arg-type]
    assert views["views"] == 2 and views["mode"] == "image"
    with pytest.raises(ValueError, match="explicit boxes describe a single image"):
        predict_portion([image_path, second_view], artifact, 500, 0.9, 7, [food], coin, backbone=backbone)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="does not exist"):
        predict_portion(tmp_path / "missing.png", artifact, 500, 0.9, 7, backbone=backbone)  # type: ignore[arg-type]


def test_feature_store_rejects_a_different_backbone(tmp_path: Path) -> None:
    data, model, _ = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    assert model.portion_model is not None

    with pytest.raises(ValueError, match="was built with"):
        load_feature_store(model.portion_model.features_path, BackboneSpec("other/backbone", _REVISION, 28, 0.1))
    with pytest.raises(ValueError, match="does not exist"):
        load_feature_store(tmp_path / "missing.npz", backbone_spec(model.portion_model.backbone))


def _add_coinless_source(tmp_path: Path, data: DataConfig, model: ModelConfig) -> DataConfig:
    """Append a second source with boxes and masses but no coin, as the Food Portion Benchmark has."""

    rng = np.random.default_rng(1)
    rows: list[dict[str, object]] = []
    embeddings: list[np.ndarray] = []
    splits = ["train"] * 6 + ["validation"] * 3 + ["test"] * 3
    for class_index, food_class in enumerate(("plov", "rice")):
        for group_index, split in enumerate(splits):
            side = float(rng.uniform(60, 240))
            mass = 0.01 * side**2
            for frame in range(3):
                rows.append(
                    {
                        "sample_id": f"fpb:{food_class}{group_index:03d}-{frame}:food-0",
                        "image_path": f"{food_class}{group_index:03d}-{frame}.jpg",
                        "source_dataset": "fpb",
                        "food_class": food_class,
                        "portion_mass_g": mass,
                        "calories_kcal": None,
                        "split": split,
                        "group_id": f"fpb:{food_class}:{mass:g}",
                        "is_eligible": False,
                        "has_portion_label": True,
                        "n_food_objects": 1,
                        "image_width": 800,
                        "image_height": 600,
                        "bbox_xmin": 100.0,
                        "bbox_ymin": 100.0,
                        "bbox_xmax": 100.0 + side + float(rng.normal(0, 1.0)),
                        "bbox_ymax": 100.0 + side,
                        "coin_xmin": None,
                        "coin_ymin": None,
                        "coin_xmax": None,
                        "coin_ymax": None,
                    }
                )
                embeddings.append(rng.normal(4.0 * (class_index + 2), 1.0, size=_EMBEDDING_SIZE))
    extra = pd.DataFrame(rows)
    extra["image_sha256"] = extra.image_path.map(_synthetic_hash)
    fpb = FpbSourceConfig(raw_root=tmp_path, revision=_REVISION, processed_path=tmp_path / "fpb.parquet")
    extra["calories_per_100g"] = np.nan
    extra.to_parquet(fpb.processed_path, index=False)
    assert model.portion_model is not None
    with np.load(model.portion_model.features_path) as stored:
        original = stored["crop_embeddings"]
    new = np.array(embeddings, dtype=np.float32)
    _write_features(model, pd.concat([pd.read_parquet(data.processed_path), extra]), np.concatenate([original, new]))
    return data.model_copy(update={"fpb": fpb})


def test_portion_pipeline_reports_every_data_source(tmp_path: Path) -> None:
    data, model, experiment = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    data = _add_coinless_source(tmp_path, data, model)
    artifact = tmp_path / "portion.json"
    metrics_path = tmp_path / "metrics.json"

    train_portion(data, model, experiment, artifact, tmp_path / "probabilities.parquet", tmp_path / "validation.json")
    evaluate_portion(data, model, experiment, artifact, tmp_path / "predictions.parquet", metrics_path)

    metadata = json.loads(artifact.read_text(encoding="utf-8"))
    assert metadata["labels"] == ["apple", "bread", "plov", "rice"]
    assert metadata["source_datasets"] == ["fpb", "test"]
    validation = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    # Only the source with a coin can fit the metric mode; the box mode sees both.
    assert set(validation["modes"]["scaled"]["out_of_fold_by_source"]) == {"test"}
    assert set(validation["modes"]["box"]["out_of_fold_by_source"]) == {"fpb", "test"}
    probabilities = pd.read_parquet(tmp_path / "probabilities.parquet")
    assert not probabilities.sample_id.str.startswith("fpb:").any()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert metrics["test"]["primary_mode"] == "scaled"
    assert metrics["test"]["classification"]["scaled"]["accuracy"] > 0.9
    other = metrics["test_other_sources"]["fpb"]
    assert other["primary_mode"] == "box"
    assert "scaled" not in other["classification"]
    assert other["classification"]["box"]["accuracy"] > 0.9
    assert other["source_groups"] == 6
    assert other["mass_g"]["box_all_frames"]["rows"] == 6
    # No energy density is configured for the second source, so it reports mass only.
    assert other["calories_kcal"] is None
    folds = metrics["grouped_cross_validation_other_sources"]["fpb"]
    assert folds["primary_mode"] == "box" and folds["rows"] == 54
    assert folds["protocol"] == "development"
    assert metrics["split_status"] == "verified"
    assert "calories_kcal" not in folds
    assert "portion_scaled_pair" in metrics["grouped_cross_validation"]["calories_kcal"]


def test_shared_mass_head_fits_one_regressor_for_every_source(tmp_path: Path) -> None:
    data, model, experiment = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    data = _add_coinless_source(tmp_path, data, model)
    assert model.portion_model is not None
    model = model.model_copy(update={"portion_model": model.portion_model.model_copy(update={"mass_heads": "shared"})})
    artifact = tmp_path / "portion.json"

    train_portion(data, model, experiment, artifact, tmp_path / "probabilities.parquet", tmp_path / "validation.json")
    evaluate_portion(data, model, experiment, artifact, tmp_path / "predictions.parquet", tmp_path / "metrics.json")

    loaded = PortionModel.load(artifact)
    assert loaded.metadata["mass_heads"] == "shared"
    for mode in loaded.modes.values():
        assert list(mode.mass.heads) == [0] and not mode.mass.class_domains.any()
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["test_other_sources"]["fpb"]["mass_g"]["box_all_frames"]["rows"] == 6


def test_extract_features_resumes_and_skips_whole_frames_of_multi_item_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data, model, _ = _configs(tmp_path)
    rows = []
    for name, items in (("one", 1), ("two", 2), ("three", 1)):
        Image.new("RGB", (80, 60), color=(200, 40, 40)).save(tmp_path / f"{name}.png")
        for index in range(items):
            rows.append(
                {
                    "sample_id": f"{name}:food-{index}",
                    "image_path": str(tmp_path / f"{name}.png"),
                    "image_sha256": hashlib.sha256((tmp_path / f"{name}.png").read_bytes()).hexdigest(),
                    "source_dataset": "test",
                    "food_class": "apple",
                    "portion_mass_g": 100.0,
                    "calories_kcal": 50.0,
                    "split": "train",
                    "group_id": name,
                    "is_eligible": True,
                    "has_portion_label": True,
                    "n_food_objects": items,
                    "image_width": 80,
                    "image_height": 60,
                    "bbox_xmin": 10.0 + 20 * index,
                    "bbox_ymin": 10.0,
                    "bbox_xmax": 30.0 + 20 * index,
                    "bbox_ymax": 40.0,
                    "coin_xmin": None,
                    "coin_ymin": None,
                    "coin_xmax": None,
                    "coin_ymax": None,
                }
            )
    observations = pd.DataFrame(rows)
    embedded: list[int] = []

    class _CountingBackbone(_FakeBackbone):
        embedding_size = _EMBEDDING_SIZE

        def embed_crops(self, crops: list[tuple[str, object]], batch_size: int = 32) -> np.ndarray:
            embedded.append(len(crops))
            return np.full((len(crops), _EMBEDDING_SIZE), float(len(embedded)), dtype=np.float32)

    monkeypatch.setattr(extract_features_module, "FrozenBackbone", _CountingBackbone)
    observations.iloc[:1].to_parquet(data.processed_path, index=False)
    path = extract_features_module.extract_features(data, model)
    observations.to_parquet(data.processed_path, index=False)
    extract_features_module.extract_features(data, model)
    extract_features_module.extract_features(data, model)

    assert model.portion_model is not None
    store = load_feature_store(path, backbone_spec(model.portion_model.backbone))
    # First run: one crop and one frame. Second run: only the three new crops and one new frame. Third: nothing.
    assert embedded == [1, 1, 3, 1]
    assert sorted(store.sample_ids.tolist()) == sorted(observations.sample_id.tolist())
    assert sorted(Path(p).stem for p in store.image_paths.tolist()) == ["one", "three"]
    # Embeddings from the first run are kept, not recomputed.
    assert store.crops_for(observations.sample_id.iloc[:1])[0, 0] == 1.0


class _SushiBackbone(_FakeBackbone):
    """Embeds every crop where the synthetic classifier-only class lives."""

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        return np.full((len(images), _EMBEDDING_SIZE), -8.0, dtype=np.float32)


def _add_classifier_only_source(tmp_path: Path, data: DataConfig, model: ModelConfig) -> tuple[DataConfig, ModelConfig]:
    """Append Food-101-like rows: a class label and a whole-frame box, no mass."""

    rng = np.random.default_rng(2)
    splits = ["train"] * 20 + ["validation"] * 5 + ["test"] * 10
    rows = [
        {
            "sample_id": f"food101:{food_class}-{index}:food-0",
            "image_path": f"{food_class}-{index}.jpg",
            "source_dataset": "food101",
            "food_class": food_class,
            "recognition_split": split,
            "group_id": f"food101:{food_class}-{index}",
            "has_portion_label": False,
            "image_width": 512,
            "image_height": 384,
            "n_food_objects": 1,
            "bbox_xmin": 0.0,
            "bbox_ymin": 0.0,
            "bbox_xmax": 512.0,
            "bbox_ymax": 384.0,
        }
        for food_class in ("sushi", "apple")
        for index, split in enumerate(splits)
    ]
    extra = pd.DataFrame(rows)
    extra["image_sha256"] = extra.image_path.map(_synthetic_hash)
    food101 = Food101SourceConfig(
        raw_root=tmp_path,
        revision=_REVISION,
        processed_path=tmp_path / "food101.parquet",
        images_dir=tmp_path / "food101",
        train_shards=("unused.parquet",),
        test_shards=("unused.parquet",),
        max_train_images_per_class=10,
        max_test_images_per_class=5,
    )
    extra["calories_per_100g"] = extra.food_class.map({**_DENSITY, "sushi": 150.0})
    extra["is_eligible"] = False
    extra["calories_kcal"] = extra["portion_mass_g"] = np.nan
    extra.to_parquet(food101.processed_path, index=False)
    centres = extra.food_class.map({"sushi": -8.0, "apple": 0.0}).to_numpy()
    new = (centres[:, None] + rng.normal(0, 1.0, size=(len(extra), _EMBEDDING_SIZE))).astype(np.float32)
    assert model.portion_model is not None
    with np.load(model.portion_model.features_path) as stored:
        original = stored["crop_embeddings"]
    _write_features(model, pd.concat([pd.read_parquet(data.processed_path), extra]), np.concatenate([original, new]))
    with data.energy_density_path.open("a", encoding="utf-8") as stream:
        stream.write("  sushi:\n    kcal_per_100g: 150\n    source: test\n    approximate: true\n")
    portion = model.portion_model.model_copy(update={"unweighed_class_mass_source": data.dataset_name})
    return data.model_copy(update={"food101": food101}), model.model_copy(update={"portion_model": portion})


def test_classifier_only_rows_widen_the_vocabulary_and_are_weighed_from_the_photo(tmp_path: Path) -> None:
    data, model, experiment = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    data, model = _add_classifier_only_source(tmp_path, data, model)
    artifact = tmp_path / "portion.json"
    metrics_path = tmp_path / "metrics.json"

    train_portion(data, model, experiment, artifact, tmp_path / "probabilities.parquet", tmp_path / "validation.json")
    evaluate_portion(data, model, experiment, artifact, tmp_path / "predictions.parquet", metrics_path)

    metadata = json.loads(artifact.read_text(encoding="utf-8"))
    assert metadata["labels"] == ["apple", "bread", "sushi"]
    assert metadata["unweighed_mass_classes"] == ["sushi"]
    assert metadata["unweighed_mass_source"] == "test"
    assert metadata["classifier_only_source_datasets"] == ["food101"]
    validation = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    assert validation["modes"]["box"]["classifier_only_rows"] == 50
    assert "classifier_only_rows" not in validation["modes"]["scaled"]
    assert validation["modes"]["box"]["out_of_fold_classifier_only_by_source"]["food101"]["accuracy"] > 0.9
    unseen = validation["modes"]["box"]["leave_class_out_by_source"]["test"]
    assert unseen["classes"] == 2 and unseen["mass_mae_g"] > 0
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    recognition = metrics["test_classifier_only"]["food101"]
    assert recognition["box"]["rows"] == 20 and recognition["box"]["classes"] == 2
    assert recognition["box"]["accuracy"] > 0.9 and recognition["box"]["top5_accuracy"] == 1.0
    assert metrics["test"]["classification"]["scaled"]["accuracy"] > 0.9

    assert model.portion_model is not None
    backbone = _SushiBackbone(backbone_spec(model.portion_model.backbone))
    image_path = tmp_path / "plate.png"
    Image.new("RGB", (800, 600), color=(20, 20, 200)).save(image_path)
    result = predict_portion(image_path, artifact, 2000, 0.9, 7, [(100.0, 100.0, 400.0, 300.0)], backbone=backbone)  # type: ignore[arg-type]
    item = result["items"][0]  # type: ignore[index]
    assert item["food_class"] == "sushi"
    assert "class_never_weighed" in item["warnings"] and "approximate_energy_density" in item["warnings"]
    mass = item["mass_g"]["estimate"]
    assert np.isfinite(mass) and mass > 0
    low, high = item["calories_kcal"]["interval"]
    assert low < item["calories_kcal"]["median"] < high


def test_training_rejects_stale_crop_before_writing_artifacts(tmp_path: Path) -> None:
    data, model, experiment = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    observations = pd.read_parquet(data.processed_path)
    observations.loc[0, "bbox_xmin"] = 101.0
    observations.to_parquet(data.processed_path, index=False)
    artifact = tmp_path / "portion.json"
    with pytest.raises(ValueError, match="MLC004"):
        train_portion(
            data, model, experiment, artifact, tmp_path / "probabilities.parquet", tmp_path / "validation.json"
        )
    assert not artifact.exists()
