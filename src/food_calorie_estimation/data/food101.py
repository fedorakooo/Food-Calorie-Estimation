from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from PIL import Image, UnidentifiedImageError

from food_calorie_estimation.config import Food101SourceConfig

SOURCE_NAME = "food101"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
# Food-101 train split -> our train/validation (both fitted); Food-101 test split -> our test.
_VALIDATION_SHARE = 0.15 / 0.85


def class_names(readme: Path) -> list[str]:
    """Read the label names from the dataset card's YAML front matter (`class_label.names`)."""

    text = readme.read_text(encoding="utf-8")
    parts = text.split("---")
    if len(parts) < 3:
        raise ValueError(f"{readme} has no YAML front matter")
    card = yaml.safe_load(parts[1]) or {}
    for feature in card.get("dataset_info", {}).get("features", []):
        dtype = feature.get("dtype") if isinstance(feature, dict) else None
        names = dtype.get("class_label", {}).get("names") if isinstance(dtype, dict) else None
        if isinstance(names, dict) and names:
            ordered = [str(names[key]) for key in sorted(names, key=lambda key: int(key))]
            if any(not _SAFE_NAME.match(name) for name in ordered):
                raise ValueError("Food-101 class names must be plain identifiers")
            return ordered
    raise ValueError(f"{readme} lists no class names")


def sample_rows(labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    """Pick at most `per_class` row positions per label, deterministically for a seed."""

    rng = np.random.default_rng(seed)
    chosen = [np.sort(rng.permutation(np.flatnonzero(labels == label))[:per_class]) for label in np.unique(labels)]
    return np.sort(np.concatenate(chosen)) if chosen else np.zeros(0, dtype=int)


def _shard_labels(path: Path) -> np.ndarray:
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    return np.asarray(pq.read_table(path, columns=["label"]).column("label").to_numpy(), dtype=int)


def materialize_images(config: Food101SourceConfig, seed: int) -> list[tuple[Path, str, int]]:
    """Write a per-class sample of each shard's JPEG bytes to disk once; return (path, source split, label).

    Files already on disk are kept, so a repeated run only re-reads the label columns.
    """

    import pyarrow.parquet as pq

    written: list[tuple[Path, str, int]] = []
    plans = [("train", shard, config.max_train_images_per_class) for shard in config.train_shards]
    plans += [("test", shard, config.max_test_images_per_class) for shard in config.test_shards]
    # Shards are ordered by class, so per-class caps are applied over all shards of a split together.
    for source_split in ("train", "test"):
        shards = [(shard, cap) for split, shard, cap in plans if split == source_split]
        labels = [_shard_labels(config.raw_root / shard) for shard, _ in shards]
        offsets = np.cumsum([0, *[len(values) for values in labels]])
        everything = np.concatenate(labels) if labels else np.zeros(0, dtype=int)
        cap = shards[0][1]
        selected = set(sample_rows(everything, cap, seed + (0 if source_split == "train" else 1)).tolist())
        for (shard, _), start in zip(shards, offsets[:-1], strict=True):
            path = config.raw_root / shard
            stem = Path(shard).name.split(".")[0]
            position = int(start)
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=["image", "label"]):
                for record in batch.to_pylist():
                    if position in selected:
                        label = int(record["label"])
                        original = Path(str(record["image"].get("path") or f"{position}.jpg")).stem
                        target = config.images_dir / source_split / f"{stem}-{position:06d}-{original}.jpg"
                        if not target.is_file():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_bytes(record["image"]["bytes"])
                        elif target.read_bytes() != record["image"]["bytes"]:
                            raise ValueError(
                                f"MLC001: {target} differs from Food-101 shard; move it aside and rerun prepare-data"
                            )
                        written.append((target, source_split, label))
                    position += 1
    return written


def _image_metadata(image_path: Path) -> tuple[int, int, str]:
    with Image.open(image_path) as image:
        width, height = image.size
        image.verify()
    return width, height, hashlib.sha256(image_path.read_bytes()).hexdigest()


def recognition_split(source_split: str, key: str, seed: int) -> str:
    """Food-101 test stays test; Food-101 train goes to train or validation by a seeded hash of the key."""

    if source_split == "test":
        return "test"
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return "validation" if int.from_bytes(digest[:8], "big") / 2**64 < _VALIDATION_SHARE else "train"


def build_food101_observations(
    config: Food101SourceConfig, densities: dict[str, float], seed: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """One row per sampled Food-101 photo: the whole frame is the food box, the mass is unknown."""

    names = class_names(config.raw_root / "README.md")
    images = materialize_images(config, seed)
    rows: list[dict[str, Any]] = []
    unreadable: list[str] = []
    hashes: dict[str, str] = {}
    duplicates: list[str] = []
    class_counts: Counter[str] = Counter()
    for image_path, source_split, label in images:
        try:
            width, height, digest = _image_metadata(image_path)
        except (OSError, UnidentifiedImageError, SyntaxError):
            unreadable.append(image_path.name)
            continue
        if digest in hashes:
            duplicates.append(image_path.name)
            continue
        hashes[digest] = image_path.name
        raw_label = names[label]
        food_class = config.class_aliases.get(raw_label, raw_label)
        class_counts[food_class] += 1
        rows.append(
            {
                "sample_id": f"{SOURCE_NAME}:{image_path.stem}:food-0",
                "image_path": str(image_path),
                "source_dataset": SOURCE_NAME,
                "raw_label": raw_label,
                "food_class": food_class,
                "calories_kcal": None,
                "portion_mass_g": None,
                "calories_per_100g": densities.get(food_class),
                "split": None,
                "group_id": f"{SOURCE_NAME}:{digest[:16]}",
                "label_quality": "class_only",
                "is_eligible": False,
                "exclusion_reason": "missing_mass_record",
                "view": None,
                "frame": None,
                "image_width": width,
                "image_height": height,
                "image_sha256": digest,
                "has_portion_label": False,
                "n_food_objects": 1,
                "bbox_xmin": 0.0,
                "bbox_ymin": 0.0,
                "bbox_xmax": float(width),
                "bbox_ymax": float(height),
                "coin_xmin": None,
                "coin_ymin": None,
                "coin_xmax": None,
                "coin_ymax": None,
                "source_split": source_split,
                "recognition_split": recognition_split(source_split, digest, seed),
            }
        )
    observations = pd.DataFrame(rows)
    if observations.empty:
        raise ValueError("Food-101 produced no usable images")
    audit: dict[str, Any] = {
        "revision": config.revision,
        "images_sampled": len(images),
        "images_used": int(len(observations)),
        "classes": len(class_counts),
        "raw_classes": len(names),
        "class_aliases": dict(sorted(config.class_aliases.items())),
        "class_counts": dict(sorted(class_counts.items())),
        "recognition_split_rows": {
            str(key): int(value) for key, value in observations.recognition_split.value_counts().items()
        },
        "classes_without_energy_density": sorted(set(class_counts) - set(densities)),
        "unreadable_images": unreadable,
        "duplicate_images": duplicates,
    }
    return observations, audit
