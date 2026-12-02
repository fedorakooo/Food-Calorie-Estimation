import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from food_calorie_estimation.config import (
    DataConfig,
    ExperimentConfig,
    Food101SourceConfig,
    FpbSourceConfig,
    ModelConfig,
)
from food_calorie_estimation.data.ingest import read_annotation_objects
from food_calorie_estimation.pipelines import extract_features as extract_features_module
from food_calorie_estimation.pipelines.evaluate_portion import evaluate_portion
from food_calorie_estimation.pipelines.extract_features import backbone_spec, load_feature_store
from food_calorie_estimation.pipelines.predict_portion import predict_portion
from food_calorie_estimation.pipelines.train_portion import train_portion
from food_calorie_estimation.portion_model import PortionModel
from food_calorie_estimation.vision.embeddings import BackboneSpec, square_crop

_REVISION = "0" * 40
_DENSITY = {"apple": 50.0, "bread": 250.0}
_EMBEDDING_SIZE = 6


class _FakeBackbone:
    """Stands in for the frozen network: embeds a crop as colour statistics."""

    def __init__(self, spec: BackboneSpec) -> None:
        self.spec = spec

    def embed(self, images: list[Image.Image]) -> np.ndarray:
        pixels = [np.asarray(image, dtype=float) / 255.0 for image in images]
        return np.array([[*p.mean(axis=(0, 1)), *p.std(axis=(0, 1))] for p in pixels], dtype=np.float32)


def _configs(tmp_path: Path) -> tuple[DataConfig, ModelConfig, ExperimentConfig]:
    density_path = tmp_path / "density.yaml"
    density_path.write_text(
        "version: test-density-v1\nclasses:\n"
        + "".join(f"  {name}:\n    kcal_per_100g: {value}\n    source: test\n" for name, value in _DENSITY.items()),
        encoding="utf-8",
    )
    data = DataConfig(
        dataset_name="test",
        raw_root=tmp_path,
        images_dir=Path("images"),
        annotations_dir=Path("annotations"),
        energy_density_path=density_path,
        processed_path=tmp_path / "observations.parquet",
        seed=1,
        minimum_class_size=2,
    )
    model = ModelConfig.model_validate(
        {
            "classifier": {
                "name": "test",
                "version": "v1",
                "input_size": 16,
                "unknown_class_policy": "retain_unknown_mass",
            },
            "calorie_model": {"distribution": "empirical", "small_class_policy": "exclude", "minimum_class_size": 2},
            "portion_model": {
                "version": "portion-test-v1",
                "backbone": {"name": "fake/backbone", "revision": _REVISION, "input_size": 28, "crop_margin": 0.1},
                "features_path": str(tmp_path / "features.npz"),
                "classifier_inverse_regularization": 1.0,
                "geometry_penalty": 0.0001,
                "class_penalty": 0.001,
                "embedding_penalty": 0.1,
                "cross_validation_folds": 3,
                "energy_density_cv": 0.05,
                "fit_splits": ["train", "validation"],
                "class_residual_prior_groups": 5.0,
            },
        }
    )
    experiment = ExperimentConfig.model_validate(
        {
            "run_name": "portion-test",
            "seed": 5,
            "interval_level": 0.9,
            "n_simulations": 400,
            "splits": {"train": 0.6, "validation": 0.2, "test": 0.2},
        }
    )
    return data, model, experiment


def _write_dataset(tmp_path: Path, data: DataConfig, model: ModelConfig) -> None:
    rng = np.random.default_rng(0)
    rows: list[dict[str, object]] = []
    embeddings: list[np.ndarray] = []
    splits = ["train"] * 6 + ["validation"] * 3 + ["test"] * 3
    for class_index, food_class in enumerate(_DENSITY):
        for group_index, split in enumerate(splits):
            side = float(rng.uniform(60, 120))
            mass = 0.02 * side**2 * (1 + class_index)
            for frame in range(3):
                jitter = float(rng.normal(0, 1.0))
                sample_id = f"{food_class}{group_index:03d}T({frame}):food-0"
                rows.append(
                    {
                        "sample_id": sample_id,
                        "image_path": f"{food_class}{group_index:03d}T({frame}).JPG",
                        "source_dataset": "test",
                        "food_class": food_class,
                        "portion_mass_g": mass,
                        "calories_kcal": mass * _DENSITY[food_class] / 100,
                        "split": split,
                        "group_id": f"{food_class}{group_index:03d}",
                        "is_eligible": True,
                        "has_portion_label": True,
                        "n_food_objects": 1,
                        "image_width": 800,
                        "image_height": 600,
                        "bbox_xmin": 100.0,
                        "bbox_ymin": 100.0,
                        "bbox_xmax": 100.0 + side + jitter,
                        "bbox_ymax": 100.0 + side,
                        "coin_xmin": 500.0,
                        "coin_ymin": 300.0,
                        "coin_xmax": 550.0,
                        "coin_ymax": 548.0 if frame else 350.0,
                    }
                )
                embeddings.append(rng.normal(4.0 * class_index, 1.0, size=_EMBEDDING_SIZE))
    observations = pd.DataFrame(rows)
    observations.to_parquet(data.processed_path, index=False)
    assert model.portion_model is not None
    spec = backbone_spec(model.portion_model.backbone)
    np.savez_compressed(
        model.portion_model.features_path,
        backbone=np.array(f"{spec.name}@{spec.revision}:{spec.input_size}:{spec.crop_margin}"),
        sample_ids=observations.sample_id.to_numpy().astype(str),
        crop_embeddings=np.array(embeddings, dtype=np.float32),
        image_paths=observations.image_path.to_numpy().astype(str),
        image_embeddings=np.array(embeddings, dtype=np.float32) + 0.1,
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
    # The fake backbone emits 6 colour statistics, matching the synthetic embedding width.
    image_path = tmp_path / "meal.png"
    Image.new("RGB", (800, 600), color=(200, 40, 40)).save(image_path)
    assert model.portion_model is not None
    backbone = _FakeBackbone(backbone_spec(model.portion_model.backbone))
    food, coin = (100.0, 100.0, 190.0, 190.0), (500.0, 300.0, 550.0, 350.0)

    scaled = predict_portion(image_path, artifact, 500, 0.9, 7, [food], coin, backbone=backbone)  # type: ignore[arg-type]
    repeat = predict_portion(image_path, artifact, 500, 0.9, 7, [food], coin, backbone=backbone)  # type: ignore[arg-type]
    boxed = predict_portion(image_path, artifact, 500, 0.9, 7, [food], backbone=backbone)  # type: ignore[arg-type]
    whole = predict_portion(image_path, artifact, 500, 0.9, 7, backbone=backbone)  # type: ignore[arg-type]

    assert scaled == repeat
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


def test_annotation_objects_keep_boxes_and_separate_the_coin(tmp_path: Path) -> None:
    annotation = tmp_path / "apple001T(1).xml"
    annotation.write_text(
        "<annotation><filename>apple001T(1).JPG</filename>"
        "<object><name>apple</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>110</xmax><ymax>90</ymax></bndbox></object>"
        "<object><name>coin</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>31</xmax><ymax>30</ymax></bndbox></object>"
        "<object><name>pear</name><bndbox><xmin>5</xmin><ymin>5</ymin><xmax>5</xmax><ymax>9</ymax></bndbox></object>"
        "</annotation>",
        encoding="utf-8",
    )

    foods, coins = read_annotation_objects(annotation)

    assert foods == [("apple", (10.0, 20.0, 110.0, 90.0)), ("pear", None)]
    assert coins == [(1.0, 2.0, 31.0, 30.0)]


def test_square_crop_preserves_aspect_and_rejects_degenerate_boxes() -> None:
    image = Image.new("RGB", (200, 100), color=(10, 20, 30))

    assert square_crop(image, (50.0, 20.0, 150.0, 60.0), 0.2, 28).size == (28, 28)
    assert square_crop(image, None, 0.2, 28).size == (28, 28)
    with pytest.raises(ValueError, match="degenerate"):
        square_crop(image, (10.0, 10.0, 10.0, 20.0), 0.1, 28)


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
    fpb = FpbSourceConfig(raw_root=tmp_path, revision=_REVISION, processed_path=tmp_path / "fpb.parquet")
    extra.to_parquet(fpb.processed_path, index=False)
    assert model.portion_model is not None
    with np.load(model.portion_model.features_path) as stored:
        arrays = {name: stored[name] for name in stored.files}
    new = np.array(embeddings, dtype=np.float32)
    arrays["sample_ids"] = np.concatenate([arrays["sample_ids"], extra.sample_id.to_numpy().astype(str)])
    arrays["crop_embeddings"] = np.concatenate([arrays["crop_embeddings"], new])
    arrays["image_paths"] = np.concatenate([arrays["image_paths"], extra.image_path.to_numpy().astype(str)])
    arrays["image_embeddings"] = np.concatenate([arrays["image_embeddings"], new + 0.1])
    np.savez_compressed(model.portion_model.features_path, **arrays)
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
    assert folds["primary_mode"] == "box" and folds["rows"] == 72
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
    extra.to_parquet(food101.processed_path, index=False)
    centres = extra.food_class.map({"sushi": -8.0, "apple": 0.0}).to_numpy()
    new = (centres[:, None] + rng.normal(0, 1.0, size=(len(extra), _EMBEDDING_SIZE))).astype(np.float32)
    assert model.portion_model is not None
    with np.load(model.portion_model.features_path) as stored:
        arrays = {name: stored[name] for name in stored.files}
    arrays["sample_ids"] = np.concatenate([arrays["sample_ids"], extra.sample_id.to_numpy().astype(str)])
    arrays["crop_embeddings"] = np.concatenate([arrays["crop_embeddings"], new])
    arrays["image_paths"] = np.concatenate([arrays["image_paths"], extra.image_path.to_numpy().astype(str)])
    arrays["image_embeddings"] = np.concatenate([arrays["image_embeddings"], new + 0.1])
    np.savez_compressed(model.portion_model.features_path, **arrays)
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
