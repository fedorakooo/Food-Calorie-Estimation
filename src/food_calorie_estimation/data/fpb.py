from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image, UnidentifiedImageError

from food_calorie_estimation.config import FpbSourceConfig

SOURCE_NAME = "fpb"
_SOURCE_SPLITS = ("train", "val", "test")
_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

# (class id, x centre, y centre, width, height) in image fractions, and grams or None.
YoloItem = tuple[int, float, float, float, float, float | None]


def read_yolo_labels(path: Path) -> list[YoloItem]:
    """Parse FPB's YOLO rows with a sixth column for grams; a non-positive weight means unknown."""

    items: list[YoloItem] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 6:
            raise ValueError(f"{path.name}:{line_number}: expected 6 columns, got {len(fields)}")
        class_id = int(fields[0])
        x_centre, y_centre, width, height, weight = (float(value) for value in fields[1:])
        items.append((class_id, x_centre, y_centre, width, height, weight if weight > 0 else None))
    return items


def portion_group(food_class: str, grams: float | None, fallback: str) -> str:
    """Name the physical portion behind one food item.

    FPB file names do not identify the portion reliably, but every frame of one weighed
    dish carries the same (class, grams) pair, also when the dish reappears inside a
    multi-dish set. That pair is therefore the leakage unit. Two portions of one class
    that weigh exactly the same share a group, which only makes splits more conservative.
    Items without a measured weight have a per-image id and can train only the classifier.
    """

    if grams is None:
        return f"{SOURCE_NAME}:unweighed:{fallback}"
    return f"{SOURCE_NAME}:{food_class}:{grams:g}"


def recognition_splits(observations: pd.DataFrame) -> pd.Series:
    """Split for items with a box but no measured weight, which train the classifier only.

    Such an item has no portion id, but it sits in a frame next to weighed portions whose
    split is locked. It inherits that split when the frame's weighed items agree; frames
    that mix splits are dropped, so a test frame never trains the classifier. A frame
    without any weighed item may still show a weighed dish photographed without its label,
    so it inherits the split of weighed portions of the same class in the same scene
    (file-name prefix up to the portion size), is dropped if they disagree, and goes to
    train only when the scene has no weighed portion of that class.
    """

    required = {"image_path", "split", "has_portion_label", "bbox_xmin", "food_class"}
    missing = required.difference(observations.columns)
    if missing:
        raise ValueError(f"observations missing columns: {sorted(missing)}")
    weighed = observations.loc[observations.has_portion_label.astype(bool) & observations.split.notna()]
    frame_splits = weighed.groupby("image_path").split.agg(lambda values: sorted(set(values)))
    scenes = observations.image_path.map(scene_key)
    scene_splits = (
        weighed.assign(scene=scenes.loc[weighed.index])
        .dropna(subset=["scene"])
        .groupby(["scene", "food_class"])
        .split.agg(lambda values: sorted(set(values)))
    )
    candidates = ~observations.has_portion_label.astype(bool) & observations.bbox_xmin.notna()
    result = pd.Series([None] * len(observations), index=observations.index, dtype=object, name="recognition_split")
    for index in observations.index[candidates]:
        splits = frame_splits.get(observations.at[index, "image_path"], [])
        if not splits and scenes.at[index] is not None:
            splits = scene_splits.get((scenes.at[index], observations.at[index, "food_class"]), [])
        if len(splits) == 1:
            result.at[index] = splits[0]
        elif not splits:
            result.at[index] = "train"
    # Unweighed objects in one frame may inherit different scene assignments.
    # Preserve the protected objects without converting their neighbours to test labels.
    for indices in observations.loc[candidates].groupby("image_path").groups.values():
        if len(indices) < 2:
            continue
        assignments = result.loc[indices]
        protected = next((role for role in ("test", "validation") if assignments.eq(role).any()), None)
        if protected is not None:
            result.loc[assignments.index[assignments.ne(protected)]] = None
        elif assignments.isna().any():
            result.loc[indices] = None
    return result


_SCENE = re.compile(r"^(.+?_(?:small|average|big))(?:_|$)")


def scene_key(image_path: str) -> str | None:
    """FPB scene name: the file name up to the portion size, e.g. `toast_big`; None for camera-numbered files."""

    match = _SCENE.match(Path(str(image_path).replace("\\", "/")).name)
    return match.group(1).lower() if match else None


def _class_names(root: Path) -> list[str]:
    with (root / "data.yaml").open(encoding="utf-8") as stream:
        names = (yaml.safe_load(stream) or {}).get("names")
    if not isinstance(names, list) or not names:
        raise ValueError(f"{root / 'data.yaml'} has no class names")
    return [str(name) for name in names]


def _image_for(label_path: Path, images_dir: Path) -> Path | None:
    for suffix in _IMAGE_SUFFIXES:
        candidate = images_dir / f"{label_path.stem}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def _image_metadata(image_path: Path) -> tuple[int, int, str]:
    with Image.open(image_path) as image:
        width, height = image.size
        image.verify()
    return width, height, hashlib.sha256(image_path.read_bytes()).hexdigest()


def build_fpb_observations(config: FpbSourceConfig, densities: dict[str, float]) -> tuple[pd.DataFrame, dict[str, Any]]:
    root = config.raw_root
    names = _class_names(root)
    exclusions: Counter[str] = Counter()
    missing_images: list[str] = []
    unreadable_images: list[str] = []
    malformed_labels: list[str] = []
    hash_paths: dict[str, list[str]] = {}
    images: list[tuple[Path, str, int, int, str, list[YoloItem]]] = []
    labels_seen = 0
    for source_split in _SOURCE_SPLITS:
        labels_dir = root / source_split / "labels"
        if not labels_dir.is_dir():
            continue
        for label_path in sorted(labels_dir.glob("*.txt")):
            labels_seen += 1
            try:
                items = read_yolo_labels(label_path)
                if any(not 0 <= item[0] < len(names) for item in items):
                    raise ValueError("class id out of range")
            except ValueError:
                malformed_labels.append(label_path.name)
                continue
            image_path = _image_for(label_path, root / source_split / "images")
            if image_path is None:
                missing_images.append(label_path.name)
                exclusions["missing_image"] += len(items)
                continue
            try:
                width, height, digest = _image_metadata(image_path)
            except (OSError, UnidentifiedImageError, SyntaxError):
                unreadable_images.append(image_path.name)
                exclusions["unreadable_image"] += len(items)
                continue
            hash_paths.setdefault(digest, []).append(image_path.name)
            if len(hash_paths[digest]) > 1:
                # FPB repeats some frames byte for byte, sometimes on both sides of its split; keep the first.
                exclusions["duplicate_image"] += len(items)
                continue
            images.append((image_path, source_split, width, height, digest, items))
    if not labels_seen:
        raise ValueError(f"no FPB label files found under {root}")

    def canonical(class_id: int) -> str:
        return config.class_aliases.get(names[class_id], names[class_id])

    rows: list[dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    eligible_rows = 0
    for image_path, source_split, width, height, digest, items in images:
        for index, (class_id, x_centre, y_centre, box_width, box_height, mass_g) in enumerate(items):
            food_class = canonical(class_id)
            xmin = max(0.0, (x_centre - box_width / 2) * width)
            ymin = max(0.0, (y_centre - box_height / 2) * height)
            xmax = min(float(width), (x_centre + box_width / 2) * width)
            ymax = min(float(height), (y_centre + box_height / 2) * height)
            has_box = xmax - xmin >= 1 and ymax - ymin >= 1
            density = densities.get(food_class)
            if not has_box:
                reason: str | None = "missing_bounding_box"
            elif mass_g is None:
                reason = "missing_mass_record"
            elif density is None:
                reason = "missing_energy_density"
            else:
                reason = None
            if reason is None:
                eligible_rows += 1
            else:
                exclusions[reason] += 1
            class_counts[food_class] += 1
            box = (xmin, ymin, xmax, ymax) if has_box else (None, None, None, None)
            rows.append(
                {
                    "sample_id": f"{SOURCE_NAME}:{image_path.stem}:food-{index}",
                    "image_path": str(image_path),
                    "source_dataset": SOURCE_NAME,
                    "raw_label": names[class_id],
                    "food_class": food_class,
                    "calories_kcal": (
                        mass_g * density / 100 if mass_g is not None and density is not None and has_box else None
                    ),
                    "portion_mass_g": mass_g,
                    "calories_per_100g": density,
                    "split": None,
                    "group_id": portion_group(food_class, mass_g, image_path.stem),
                    "label_quality": "derived" if reason is None else "unknown",
                    "is_eligible": reason is None,
                    "exclusion_reason": reason,
                    "view": None,
                    "frame": None,
                    "image_width": width,
                    "image_height": height,
                    "image_sha256": digest,
                    "has_portion_label": has_box and mass_g is not None,
                    "n_food_objects": len(items),
                    "bbox_xmin": box[0],
                    "bbox_ymin": box[1],
                    "bbox_xmax": box[2],
                    "bbox_ymax": box[3],
                    "coin_xmin": None,
                    "coin_ymin": None,
                    "coin_xmax": None,
                    "coin_ymax": None,
                    "source_split": source_split,
                }
            )
    observations = pd.DataFrame(rows)
    labelled = observations.loc[observations.has_portion_label]
    audit: dict[str, Any] = {
        "revision": config.revision,
        "label_files_seen": labels_seen,
        "images_used": len(images),
        "food_objects_seen": len(observations),
        "rows_with_box_and_mass": int(len(labelled)),
        "eligible_rows": eligible_rows,
        "classes": len(class_counts),
        "source_groups": int(labelled.group_id.nunique()),
        "largest_source_group_rows": int(labelled.group_id.value_counts().max()) if len(labelled) else 0,
        "exclusion_counts": dict(sorted(exclusions.items())),
        "class_counts": dict(sorted(class_counts.items())),
        "missing_images": missing_images,
        "unreadable_images": unreadable_images,
        "malformed_labels": malformed_labels,
        "duplicate_image_hashes": {digest: paths for digest, paths in hash_paths.items() if len(paths) > 1},
    }
    return observations, audit
