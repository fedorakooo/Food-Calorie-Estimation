from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as element_tree
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image, UnidentifiedImageError

from food_calorie_estimation.config import DataConfig

_FILENAME_PATTERN = re.compile(
    r"^(?P<portion_id>.+?)(?P<view>[TS])\((?P<frame>\d+)\)\.(?P<extension>jpe?g)$",
    re.IGNORECASE,
)
_NON_FOOD_LABELS = frozenset({"coin"})
_BOX_COLUMNS = ("bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax")
_COIN_COLUMNS = ("coin_xmin", "coin_ymin", "coin_xmax", "coin_ymax")


@dataclass
class AuditReport:
    """Counts and exceptions from one raw-data preparation run."""

    annotations_seen: int = 0
    food_objects_seen: int = 0
    eligible_rows: int = 0
    exclusion_counts: Counter[str] = field(default_factory=Counter)
    class_counts: Counter[str] = field(default_factory=Counter)
    split_counts: Counter[str] = field(default_factory=Counter)
    split_group_counts: dict[str, int] = field(default_factory=dict)
    missing_images: list[str] = field(default_factory=list)
    unreadable_images: list[str] = field(default_factory=list)
    duplicate_image_hashes: dict[str, list[str]] = field(default_factory=dict)
    coin_count_exceptions: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-compatible audit details with deterministic ordering."""

        return {
            "annotations_seen": self.annotations_seen,
            "food_objects_seen": self.food_objects_seen,
            "eligible_rows": self.eligible_rows,
            "exclusion_counts": dict(sorted(self.exclusion_counts.items())),
            "class_counts": dict(sorted(self.class_counts.items())),
            "split_counts": dict(sorted(self.split_counts.items())),
            "split_group_counts": dict(sorted(self.split_group_counts.items())),
            "missing_images": self.missing_images,
            "unreadable_images": self.unreadable_images,
            "duplicate_image_hashes": self.duplicate_image_hashes,
            "coin_count_exceptions": dict(sorted(self.coin_count_exceptions.items())),
        }


def load_energy_density_cv(path: Path, reviewed_cv: float, approximate_cv: float) -> dict[str, float]:
    """Return the simulated energy-density spread per class: wider for entries marked approximate."""

    with path.open(encoding="utf-8") as stream:
        classes = (yaml.safe_load(stream) or {}).get("classes", {})
    return {
        str(food_class): approximate_cv if entry.get("approximate") else reviewed_cv
        for food_class, entry in classes.items()
        if isinstance(entry, dict) and entry.get("kcal_per_100g") is not None
    }


def parse_ecustfd_filename(filename: str) -> tuple[str, str, int]:
    """Return source portion ID, view, and frame from an ECUSTFD filename."""

    match = _FILENAME_PATTERN.match(Path(filename).name)
    if match is None:
        raise ValueError(f"Unsupported ECUSTFD filename: {filename}")
    return match["portion_id"], match["view"].upper(), int(match["frame"])


def load_energy_density(path: Path) -> dict[str, float]:
    """Load only reviewed non-negative kcal-per-100-g entries from a YAML mapping."""

    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    classes = data.get("classes", {})
    if not isinstance(classes, dict):
        raise ValueError("energy-density classes must be a YAML mapping")

    densities: dict[str, float] = {}
    for food_class, entry in classes.items():
        if not isinstance(entry, dict):
            raise ValueError(f"energy density for {food_class!r} must be a mapping")
        value = entry.get("kcal_per_100g")
        if value is None:
            continue
        density = float(value)
        if density < 0:
            raise ValueError(f"energy density for {food_class!r} must not be negative")
        if not entry.get("source"):
            raise ValueError(f"energy density for {food_class!r} requires a source")
        densities[str(food_class)] = density
    return densities


def load_mass_records(workbook: Path) -> dict[tuple[str, str], float]:
    """Load ECUSTFD's portion/class mass records keyed by source ID and label."""

    records: dict[tuple[str, str], float] = {}
    for sheet_name in pd.ExcelFile(workbook).sheet_names:
        sheet = pd.read_excel(workbook, sheet_name=sheet_name)
        expected = {"id", "type", "weight(g)"}
        if not expected.issubset(sheet.columns):
            raise ValueError(f"{sheet_name} is missing required mass columns")
        records_frame = sheet.loc[:, ["id", "type", "weight(g)"]]
        for portion_id, food_class, mass_g in records_frame.itertuples(index=False, name=None):
            portion_id = str(portion_id).strip()
            food_class = str(food_class).strip()
            mass_g = float(mass_g)
            if mass_g <= 0:
                raise ValueError(f"Non-positive mass for {portion_id}/{food_class}")
            key = (portion_id, food_class)
            if key in records:
                raise ValueError(f"Duplicate mass record for {portion_id}/{food_class}")
            records[key] = mass_g
    return records


def _image_metadata(image_path: Path) -> tuple[int, int, str]:
    """Verify an image can be decoded, then return its dimensions and hash."""

    with Image.open(image_path) as image:
        image.verify()
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    return width, height, digest


Box = tuple[float, float, float, float]


def _object_box(node: element_tree.Element) -> Box | None:
    """Return a VOC bounding box, or None when it is absent, malformed, or degenerate."""

    try:
        xmin, ymin, xmax, ymax = (
            float(node.findtext(f"bndbox/{tag}") or "") for tag in ("xmin", "ymin", "xmax", "ymax")
        )
    except ValueError:
        return None
    if xmax <= xmin or ymax <= ymin:
        return None
    return xmin, ymin, xmax, ymax


def read_annotation_objects(annotation_path: Path) -> tuple[list[tuple[str, Box | None]], list[Box]]:
    """Return (food label, box) pairs and the boxes of reference coins from one VOC file."""

    root = element_tree.parse(annotation_path).getroot()
    foods: list[tuple[str, Box | None]] = []
    coins: list[Box] = []
    for node in root.findall("object"):
        label = (node.findtext("name") or "").strip()
        if not label:
            continue
        box = _object_box(node)
        if label.lower() in _NON_FOOD_LABELS:
            if box is not None:
                coins.append(box)
        else:
            foods.append((label, box))
    return foods, coins


def build_observations(config: DataConfig) -> tuple[pd.DataFrame, AuditReport]:
    """Build one row per source image/food item without hiding validation errors."""

    raw_root = config.raw_root
    images_root = raw_root / config.images_dir
    annotations_root = raw_root / config.annotations_dir
    mass_records = load_mass_records(raw_root / "density.xls")
    densities = load_energy_density(config.energy_density_path)
    report = AuditReport()
    rows: list[dict[str, Any]] = []
    image_hash_paths: dict[str, list[str]] = {}

    for annotation_path in sorted(annotations_root.glob("*.xml")):
        report.annotations_seen += 1
        try:
            filename = element_tree.parse(annotation_path).findtext("filename")
            if not filename:
                raise ValueError("annotation_missing_filename")
            portion_id, view, frame = parse_ecustfd_filename(filename)
        except (element_tree.ParseError, ValueError) as error:
            report.exclusion_counts[f"annotation_error:{error}"] += 1
            continue

        image_path = images_root / filename
        labels, coins = read_annotation_objects(annotation_path)
        report.food_objects_seen += len(labels)
        if len(coins) != 1:
            report.coin_count_exceptions[filename] = len(coins)
        coin_box = coins[0] if coins else (None, None, None, None)
        if not image_path.is_file():
            report.missing_images.append(filename)
            report.exclusion_counts["missing_image"] += len(labels)
            continue
        try:
            width, height, image_hash = _image_metadata(image_path)
        except (OSError, UnidentifiedImageError):
            report.unreadable_images.append(filename)
            report.exclusion_counts["unreadable_image"] += len(labels)
            continue
        image_hash_paths.setdefault(image_hash, []).append(filename)

        for object_index, (raw_label, box) in enumerate(labels):
            food_class = raw_label.lower().replace(" ", "_")
            mass_g = mass_records.get((portion_id, food_class))
            density = densities.get(food_class)
            if box is None:
                exclusion_reason = "missing_bounding_box"
            elif mass_g is None:
                exclusion_reason = "missing_mass_record"
            elif density is None:
                exclusion_reason = "missing_energy_density"
            else:
                exclusion_reason = None
            if exclusion_reason is None:
                assert mass_g is not None
                assert density is not None
                calories = mass_g * density / 100
                eligible = True
                report.eligible_rows += 1
            else:
                calories = None
                eligible = False
                report.exclusion_counts[exclusion_reason] += 1
            report.class_counts[food_class] += 1
            rows.append(
                {
                    "sample_id": f"{Path(filename).stem}:food-{object_index}",
                    "image_path": str(image_path),
                    "source_dataset": "ecustfd",
                    "raw_label": raw_label,
                    "food_class": food_class,
                    "calories_kcal": calories,
                    "portion_mass_g": mass_g,
                    "calories_per_100g": density,
                    "split": None,
                    "group_id": portion_id,
                    "label_quality": "derived" if eligible else "unknown",
                    "is_eligible": eligible,
                    "exclusion_reason": exclusion_reason,
                    "view": view,
                    "frame": frame,
                    "image_width": width,
                    "image_height": height,
                    "image_sha256": image_hash,
                    "has_portion_label": box is not None and mass_g is not None,
                    "n_food_objects": len(labels),
                    **dict(zip(_BOX_COLUMNS, box or (None, None, None, None), strict=True)),
                    **dict(zip(_COIN_COLUMNS, coin_box, strict=True)),
                }
            )
    report.duplicate_image_hashes = {
        image_hash: paths for image_hash, paths in image_hash_paths.items() if len(paths) > 1
    }
    return pd.DataFrame(rows), report
