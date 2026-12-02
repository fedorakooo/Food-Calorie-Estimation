from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from food_calorie_estimation.config import BackboneSettings, DataConfig, ModelConfig, PortionModelSettings
from food_calorie_estimation.vision.embeddings import BackboneSpec, FrozenBackbone

BOX_COLUMNS = ["bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"]
COIN_COLUMNS = ["coin_xmin", "coin_ymin", "coin_xmax", "coin_ymax"]
OBSERVATION_COLUMNS = [
    "sample_id",
    "image_path",
    "source_dataset",
    "food_class",
    "calories_kcal",
    "portion_mass_g",
    "split",
    "group_id",
    "is_eligible",
    "image_width",
    "image_height",
    "n_food_objects",
    *BOX_COLUMNS,
    *COIN_COLUMNS,
]


@dataclass(frozen=True)
class FeatureStore:
    """Cached frozen-backbone embeddings keyed by sample (crops) and by image (whole frames)."""

    sample_ids: np.ndarray
    crop_embeddings: np.ndarray
    image_paths: np.ndarray
    image_embeddings: np.ndarray

    def crops_for(self, sample_ids: pd.Series) -> np.ndarray:
        return _aligned(self.sample_ids, self.crop_embeddings, sample_ids, "sample_id")

    def images_for(self, image_paths: pd.Series, required: np.ndarray) -> np.ndarray:
        """Whole-frame embeddings; rows that are not `required` may be absent and are zero."""

        result = np.zeros((len(image_paths), self.image_embeddings.shape[1]))
        result[required] = _aligned(self.image_paths, self.image_embeddings, image_paths[required], "image_path")
        return result


def _aligned(keys: np.ndarray, values: np.ndarray, wanted: pd.Series, name: str) -> np.ndarray:
    positions = pd.Series(np.arange(len(keys)), index=keys).reindex(wanted.astype(str).to_numpy())
    if positions.isna().any():
        raise ValueError(
            f"feature store is missing {int(positions.isna().sum())} {name} values; re-run extract-features"
        )
    return np.asarray(values[positions.to_numpy(dtype=int)], dtype=float)


def backbone_spec(settings: BackboneSettings) -> BackboneSpec:
    return BackboneSpec(settings.name, settings.revision, settings.input_size, settings.crop_margin)


def portion_settings(model_config: ModelConfig) -> PortionModelSettings:
    if model_config.portion_model is None:
        raise ValueError("model configuration has no portion_model section")
    return model_config.portion_model


def load_labelled_observations(data_config: DataConfig) -> pd.DataFrame:
    """Return every row with a box and a measured mass from all configured sources."""

    frames = [pd.read_parquet(data_config.processed_path)]
    if data_config.fpb is not None:
        if not data_config.fpb.processed_path.is_file():
            raise ValueError(f"{data_config.fpb.processed_path} does not exist; run prepare-data first")
        frames.append(pd.read_parquet(data_config.fpb.processed_path))
    labelled = [frame.loc[frame.has_portion_label, OBSERVATION_COLUMNS] for frame in frames]
    observations = pd.concat(labelled, ignore_index=True)
    if observations.empty:
        raise ValueError("processed observations contain no rows with a box and a measured mass")
    if observations.sample_id.duplicated().any():
        raise ValueError("sample ids must be unique across data sources")
    return observations


RECOGNITION_COLUMNS = [
    "sample_id",
    "image_path",
    "source_dataset",
    "food_class",
    "recognition_split",
    "group_id",
    "image_width",
    "image_height",
    "n_food_objects",
    *BOX_COLUMNS,
]


def load_recognition_observations(data_config: DataConfig) -> pd.DataFrame:
    """Return food items with a class and a box but no measured mass (classifier-only rows).

    Only rows that `prepare-data` gave a `recognition_split` are returned; items from frames
    whose weighed portions sit in different splits have none and stay out.
    """

    paths = [data_config.processed_path]
    if data_config.fpb is not None:
        paths.append(data_config.fpb.processed_path)
    if data_config.food101 is not None:
        if not data_config.food101.processed_path.is_file():
            raise ValueError(f"{data_config.food101.processed_path} does not exist; run prepare-data first")
        paths.append(data_config.food101.processed_path)
    frames: list[pd.DataFrame] = []
    for path in paths:
        if not path.is_file():
            continue
        frame = pd.read_parquet(path)
        if "recognition_split" not in frame.columns:
            continue
        chosen = frame.recognition_split.notna() & ~frame.has_portion_label.astype(bool)
        chosen &= frame[BOX_COLUMNS].notna().all(axis=1)
        frames.append(frame.loc[chosen, RECOGNITION_COLUMNS])
    if not frames:
        return pd.DataFrame(columns=RECOGNITION_COLUMNS)
    observations = pd.concat(frames, ignore_index=True)
    if observations.sample_id.duplicated().any():
        raise ValueError("sample ids must be unique across data sources")
    return observations


def _spec_key(spec: BackboneSpec) -> str:
    return f"{spec.name}@{spec.revision}:{spec.input_size}:{spec.crop_margin}"


def load_feature_store(path: Path, spec: BackboneSpec) -> FeatureStore:
    """Load cached embeddings and refuse a cache produced by a different backbone or crop."""

    if not path.is_file():
        raise ValueError(f"feature store does not exist: {path}; run extract-features first")
    with np.load(path, allow_pickle=False) as stored:
        if str(stored["backbone"]) != _spec_key(spec):
            raise ValueError(f"feature store {path} was built with {stored['backbone']}, expected {_spec_key(spec)}")
        return FeatureStore(
            stored["sample_ids"], stored["crop_embeddings"], stored["image_paths"], stored["image_embeddings"]
        )


def _save(path: Path, spec: BackboneSpec, store: FeatureStore) -> None:
    temporary = path.with_name(f"{path.stem}.partial.npz")
    np.savez_compressed(
        temporary,
        backbone=np.array(_spec_key(spec)),
        sample_ids=store.sample_ids.astype(str),
        crop_embeddings=store.crop_embeddings,
        image_paths=store.image_paths.astype(str),
        image_embeddings=store.image_embeddings,
    )
    temporary.replace(path)


def _chunks(items: Sequence[Any], size: int) -> list[Sequence[Any]]:
    return [items[start : start + size] for start in range(0, len(items), size)]


def extract_features(
    data_config: DataConfig, model_config: ModelConfig, batch_size: int = 32, checkpoint_rows: int = 2_000
) -> Path:
    """Embed every labelled or classifier-only food crop, and every single-item frame, once with the backbone.

    Embeddings already in the feature store are kept, and the store is rewritten after
    every `checkpoint_rows` new embeddings, so an interrupted run resumes where it stopped.
    """

    settings = portion_settings(model_config)
    spec = backbone_spec(settings.backbone)
    columns = ["sample_id", "image_path", "n_food_objects", *BOX_COLUMNS]
    labelled = pd.concat(
        [load_labelled_observations(data_config)[columns], load_recognition_observations(data_config)[columns]],
        ignore_index=True,
    )
    path = settings.features_path
    store = FeatureStore(np.zeros(0, dtype=str), np.zeros((0, 0), np.float32), np.zeros(0, dtype=str), np.zeros((0, 0)))
    if path.is_file():
        store = load_feature_store(path, spec)
    known_crops, known_images = set(store.sample_ids.tolist()), set(store.image_paths.tolist())
    boxes = labelled[BOX_COLUMNS].to_numpy(dtype=float)
    crops = sorted(
        (str(image), (box[0], box[1], box[2], box[3]), str(sample))
        for image, box, sample in zip(labelled.image_path, boxes, labelled.sample_id, strict=True)
        if str(sample) not in known_crops
    )
    # A whole frame cannot tell two foods apart, so only single-item frames feed the image mode.
    single_item = sorted(set(labelled.loc[labelled.n_food_objects.eq(1), "image_path"].astype(str)))
    frames = [(image, None, image) for image in single_item if image not in known_images]
    if not crops and not frames:
        return path
    backbone = FrozenBackbone(spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    width = backbone.embedding_size
    crop_ids, crop_values = store.sample_ids, store.crop_embeddings.reshape(-1, width)
    image_ids, image_values = store.image_paths, store.image_embeddings.reshape(-1, width)
    for chunk in _chunks(crops, checkpoint_rows):
        new = backbone.embed_crops([(image, box) for image, box, _ in chunk], batch_size)
        crop_ids = np.concatenate([crop_ids, np.array([key for *_, key in chunk])])
        crop_values = np.concatenate([crop_values, new])
        _save(path, spec, FeatureStore(crop_ids, crop_values, image_ids, image_values))
    for chunk in _chunks(frames, checkpoint_rows):
        new = backbone.embed_crops([(image, box) for image, box, _ in chunk], batch_size)
        image_ids = np.concatenate([image_ids, np.array([key for *_, key in chunk])])
        image_values = np.concatenate([image_values, new])
        _save(path, spec, FeatureStore(crop_ids, crop_values, image_ids, image_values))
    return path
