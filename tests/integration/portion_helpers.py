import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from food_calorie_estimation.config import DataConfig, ExperimentConfig, ModelConfig
from food_calorie_estimation.pipelines.extract_features import backbone_spec
from food_calorie_estimation.vision.embeddings import BackboneSpec
from food_calorie_estimation.vision.fingerprints import crop_fingerprint, image_fingerprint

_REVISION = "0" * 40
_DENSITY = {"apple": 50.0, "bread": 250.0}
_EMBEDDING_SIZE = 6


class _FakeBackbone:
    """Use six features per crop for the RGB channel means and standard deviations."""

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
                        "calories_per_100g": _DENSITY[food_class],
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
    observations["image_sha256"] = observations.image_path.map(_synthetic_hash)
    observations.to_parquet(data.processed_path, index=False)
    _write_features(model, observations, np.array(embeddings, dtype=np.float32))


def _synthetic_hash(path: str) -> str:
    return hashlib.sha256(path.encode()).hexdigest()


def _write_features(model: ModelConfig, observations: pd.DataFrame, embeddings: np.ndarray) -> None:
    assert model.portion_model is not None
    spec = backbone_spec(model.portion_model.backbone)
    crops = [
        crop_fingerprint(digest, (x0, y0, x1, y1), spec)
        for digest, x0, y0, x1, y1 in observations[
            ["image_sha256", "bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"]
        ].itertuples(index=False, name=None)
    ]
    np.savez_compressed(
        model.portion_model.features_path,
        schema_version=2,
        backbone=np.array(f"{spec.name}@{spec.revision}:{spec.input_size}"),
        sample_ids=observations.sample_id.to_numpy().astype(str),
        crop_fingerprints=np.array(crops),
        crop_embeddings=embeddings,
        image_paths=observations.image_path.to_numpy().astype(str),
        image_fingerprints=np.array([image_fingerprint(digest, spec) for digest in observations.image_sha256]),
        image_embeddings=embeddings + 0.1,
    )
