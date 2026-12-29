from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from food_calorie_estimation.config import BackboneSettings, DataConfig, ModelConfig, PortionModelSettings
from food_calorie_estimation.data.energy_density import EnergyDensitySnapshot, validate_observations
from food_calorie_estimation.vision.embeddings import BackboneSpec, Box, FrozenBackbone
from food_calorie_estimation.vision.fingerprints import crop_fingerprint, image_fingerprint, verify_images

BOX_COLUMNS = ["bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"]
COIN_COLUMNS = ["coin_xmin", "coin_ymin", "coin_xmax", "coin_ymax"]
OBSERVATION_COLUMNS = [
    "sample_id",
    "image_path",
    "image_sha256",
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

    crop_fingerprints: np.ndarray
    image_fingerprints: np.ndarray

    def validate(self, observations: pd.DataFrame, spec: BackboneSpec) -> None:
        crops, frames = _pending(observations, spec, self)
        if crops or frames:
            first = (crops or frames)[0]
            raise ValueError(
                f"MLC004: missing or stale features for {first.key}: {len(crops)} crops, "
                f"{len(frames)} frames; re-run extract-features"
            )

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


def load_labelled_observations(data_config: DataConfig, snapshot: EnergyDensitySnapshot | None = None) -> pd.DataFrame:
    """Return every row with a box and a measured mass from all configured sources."""

    frames = [pd.read_parquet(data_config.processed_path)]
    if data_config.fpb is not None:
        if not data_config.fpb.processed_path.is_file():
            raise ValueError(f"{data_config.fpb.processed_path} does not exist; run prepare-data first")
        frames.append(pd.read_parquet(data_config.fpb.processed_path))
    for frame in frames:
        _require_digest(frame)
        if snapshot is not None:
            validate_observations(frame, snapshot)
    # A source with no coin or calorie labels can store these numeric columns as Parquet nulls.
    nullable_measurements = {column: float for column in ["calories_kcal", *COIN_COLUMNS]}
    labelled = [
        frame.loc[frame.has_portion_label, OBSERVATION_COLUMNS].astype(nullable_measurements) for frame in frames
    ]
    observations = pd.concat(labelled, ignore_index=True)
    if observations.empty:
        raise ValueError("processed observations contain no rows with a box and a measured mass")
    if observations.sample_id.duplicated().any():
        raise ValueError("sample ids must be unique across data sources")
    return observations


RECOGNITION_COLUMNS = [
    "sample_id",
    "image_path",
    "image_sha256",
    "source_dataset",
    "food_class",
    "recognition_split",
    "group_id",
    "image_width",
    "image_height",
    "n_food_objects",
    *BOX_COLUMNS,
]


def load_recognition_observations(
    data_config: DataConfig, snapshot: EnergyDensitySnapshot | None = None
) -> pd.DataFrame:
    """Load classifier-only rows with a complete box and an assigned recognition split."""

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
        if snapshot is not None and data_config.food101 is not None and path == data_config.food101.processed_path:
            validate_observations(frame, snapshot)
        if "recognition_split" not in frame.columns:
            continue
        _require_digest(frame)
        chosen = frame.recognition_split.notna() & ~frame.has_portion_label.astype(bool)
        chosen &= frame[BOX_COLUMNS].notna().all(axis=1)
        frames.append(frame.loc[chosen, RECOGNITION_COLUMNS])
    if not frames:
        return pd.DataFrame(columns=RECOGNITION_COLUMNS)
    observations = pd.concat(frames, ignore_index=True)
    if observations.sample_id.duplicated().any():
        raise ValueError("sample ids must be unique across data sources")
    return observations


_SCHEMA_VERSION = 2


def _require_digest(frame: pd.DataFrame) -> None:
    if "image_sha256" not in frame.columns:
        raise ValueError("MLC001: processed observations lack image_sha256; re-run prepare-data")


def _spec_key(spec: BackboneSpec) -> str:
    # The margin only affects crop fingerprints. Whole frames can be reused across margins.
    return f"{spec.name}@{spec.revision}:{spec.input_size}"


def _validate_rows(keys: np.ndarray, fingerprints: np.ndarray, values: np.ndarray, name: str) -> None:
    if keys.ndim != 1 or keys.dtype.kind != "U" or not all(keys) or len(set(keys)) != len(keys):
        raise ValueError(f"invalid or duplicate {name} keys")
    if (
        fingerprints.shape != keys.shape
        or fingerprints.dtype.kind != "U"
        or not all(re.fullmatch("[0-9a-f]{64}", digest) for digest in fingerprints)
    ):
        raise ValueError(f"invalid {name} fingerprints")
    if (
        values.ndim != 2
        or values.shape[0] != len(keys)
        or values.shape[1] == 0
        or values.dtype != np.float32
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"invalid {name} embeddings")


def load_feature_store(path: Path, spec: BackboneSpec) -> FeatureStore:
    if not path.is_file():
        raise ValueError(f"feature store does not exist: {path}; run extract-features first")
    try:
        stored = np.load(path, allow_pickle=False)
        if not isinstance(stored, np.lib.npyio.NpzFile):
            raise ValueError("expected NPZ")
        with stored:
            if "schema_version" not in stored:
                raise ValueError("missing schema version")
            version = stored["schema_version"]
            if version.ndim != 0 or version.dtype.kind not in "iu" or version.item() != _SCHEMA_VERSION:
                raise ValueError("unsupported schema version")
            backbone = stored["backbone"]
            if backbone.ndim != 0 or str(backbone) != _spec_key(spec):
                raise ValueError(f"was built with {backbone}, expected {_spec_key(spec)}")
            store = FeatureStore(
                stored["sample_ids"],
                stored["crop_embeddings"],
                stored["image_paths"],
                stored["image_embeddings"],
                stored["crop_fingerprints"],
                stored["image_fingerprints"],
            )
        _validate_rows(store.sample_ids, store.crop_fingerprints, store.crop_embeddings, "crop")
        _validate_rows(store.image_paths, store.image_fingerprints, store.image_embeddings, "image")
        if store.crop_embeddings.shape[1] != store.image_embeddings.shape[1]:
            raise ValueError("embedding widths differ")
        return store
    except (KeyError, ValueError, OSError, EOFError, BadZipFile) as exc:
        raise ValueError(f"MLC003: feature store {path}: {exc}; run extract-features --rebuild-cache") from exc


def _save(path: Path, spec: BackboneSpec, store: FeatureStore) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream,
                schema_version=np.array(_SCHEMA_VERSION),
                backbone=np.array(_spec_key(spec)),
                sample_ids=store.sample_ids,
                crop_embeddings=store.crop_embeddings,
                image_paths=store.image_paths,
                image_embeddings=store.image_embeddings,
                crop_fingerprints=store.crop_fingerprints,
                image_fingerprints=store.image_fingerprints,
            )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class _Request:
    path: str
    box: Box | None
    key: str
    fingerprint: str


def _pending(
    frame: pd.DataFrame, spec: BackboneSpec, store: FeatureStore | None
) -> tuple[list[_Request], list[_Request]]:
    if frame.sample_id.astype(str).duplicated().any():
        raise ValueError("MLC002: sample ids must be unique across labelled and classifier-only observations")
    if frame.groupby("image_path").image_sha256.nunique(dropna=False).gt(1).any():
        raise ValueError("MLC001: inconsistent image_sha256 for image_path; re-run prepare-data")
    known_crops = {} if store is None else dict(zip(store.sample_ids, store.crop_fingerprints, strict=True))
    known_images = {} if store is None else dict(zip(store.image_paths, store.image_fingerprints, strict=True))
    crops = []
    frames = {}
    columns = ["sample_id", "image_path", "image_sha256", "n_food_objects", *BOX_COLUMNS]
    for sample, image, digest, count, x0, y0, x1, y1 in frame[columns].itertuples(index=False, name=None):
        image, sample = str(image), str(sample)
        box = (float(x0), float(y0), float(x1), float(y1))
        fingerprint = crop_fingerprint(digest, box, spec)
        if known_crops.get(sample) != fingerprint:
            crops.append(_Request(image, box, sample, fingerprint))
        if count == 1:
            fingerprint = image_fingerprint(digest, spec)
            if known_images.get(image) != fingerprint:
                frames[image] = _Request(image, None, image, fingerprint)
    crops.sort(key=lambda item: (item.path, item.box, item.key))
    return crops, [frames[key] for key in sorted(frames)]


def _update(store: FeatureStore, chunk: list[_Request], values: np.ndarray, width: int) -> FeatureStore:
    if values.shape != (len(chunk), width) or values.dtype != np.float32 or not np.isfinite(values).all():
        raise ValueError("MLC003: invalid backbone embeddings")
    is_crop = chunk[0].box is not None
    if is_crop:
        keys, fp, embeddings = store.sample_ids, store.crop_fingerprints, store.crop_embeddings
    else:
        keys, fp, embeddings = store.image_paths, store.image_fingerprints, store.image_embeddings
    new_keys = np.array([item.key for item in chunk])
    keep = ~np.isin(keys, new_keys)
    keys = np.concatenate([keys[keep], new_keys])
    fp = np.concatenate([fp[keep], np.array([item.fingerprint for item in chunk])])
    embeddings = np.concatenate([embeddings[keep], values])
    if is_crop:
        return FeatureStore(keys, embeddings, store.image_paths, store.image_embeddings, fp, store.image_fingerprints)
    return FeatureStore(store.sample_ids, store.crop_embeddings, keys, embeddings, store.crop_fingerprints, fp)


def extract_features(
    data_config: DataConfig,
    model_config: ModelConfig,
    batch_size: int = 32,
    checkpoint_rows: int = 2_000,
    *,
    rebuild_cache: bool = False,
) -> Path:
    if batch_size <= 0 or checkpoint_rows <= 0:
        raise ValueError("batch_size and checkpoint_rows must be positive")
    settings = portion_settings(model_config)
    spec = backbone_spec(settings.backbone)
    columns = ["sample_id", "image_path", "image_sha256", "n_food_objects", *BOX_COLUMNS]
    labelled = load_labelled_observations(data_config)[columns]
    extra = load_recognition_observations(data_config)[columns]
    if not extra.empty:
        labelled = pd.concat([labelled, extra], ignore_index=True)
    path = settings.features_path
    store = load_feature_store(path, spec) if path.is_file() and not rebuild_cache else None
    verify_images(labelled)
    crops, frames = _pending(labelled, spec, store)
    if not crops and not frames:
        return path
    backbone = FrozenBackbone(spec)
    width = backbone.embedding_size
    if store is None:
        empty = np.empty(0, dtype=str)
        values = np.empty((0, width), np.float32)
        store = FeatureStore(empty, values, empty, values, empty, empty)
    elif store.crop_embeddings.shape[1] != width:
        raise ValueError(f"MLC003: feature store {path} has incompatible width; run extract-features --rebuild-cache")
    path.parent.mkdir(parents=True, exist_ok=True)
    for requests in (crops, frames):
        for start in range(0, len(requests), checkpoint_rows):
            chunk = requests[start : start + checkpoint_rows]
            new = backbone.embed_crops([(item.path, item.box) for item in chunk], batch_size)
            store = _update(store, chunk, new, width)
            if not rebuild_cache:
                _save(path, spec, store)
    if rebuild_cache:
        _save(path, spec, store)
    return path
