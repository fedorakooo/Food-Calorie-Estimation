from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from food_calorie_estimation.data.ingest import read_annotation_objects
from food_calorie_estimation.pipelines.evaluate_portion import mass_interval
from food_calorie_estimation.portion_model import PortionModel
from food_calorie_estimation.portion_simulation import VARIANCE_COMPONENTS, DensityCv, simulate_portion_calories
from food_calorie_estimation.vision.detector import FoodDetector
from food_calorie_estimation.vision.embeddings import BackboneSpec, Box, FrozenBackbone, load_rgb, square_crop
from food_calorie_estimation.vision.geometry import scaled_geometry, unscaled_geometry

_LOW_CONFIDENCE = 0.5
_UNSUPPORTED_MASS = 0.01


def _interval(samples: np.ndarray, interval_level: float) -> list[float]:
    alpha = (1 - interval_level) / 2
    return [float(np.quantile(samples, alpha)), float(np.quantile(samples, 1 - alpha))]


def _backbone_spec(metadata: dict[str, Any]) -> BackboneSpec:
    try:
        backbone = metadata["backbone"]
        return BackboneSpec(
            str(backbone["name"]),
            str(backbone["revision"]),
            int(backbone["input_size"]),
            float(backbone["crop_margin"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("portion model artifact has no valid backbone specification") from error


def _energy_density(metadata: dict[str, Any]) -> tuple[dict[str, float], DensityCv]:
    try:
        densities = {str(label): float(value) for label, value in metadata["energy_density_kcal_per_100g"].items()}
        density_cv: DensityCv = float(metadata["hyperparameters"]["energy_density_cv"])
        if "energy_density_cv_by_class" in metadata:
            density_cv = {str(label): float(value) for label, value in metadata["energy_density_cv_by_class"].items()}
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError("portion model artifact has no valid energy-density table") from error
    if not densities or any(value < 0 for value in densities.values()):
        raise ValueError("portion model artifact energy densities must not be negative")
    return densities, density_cv


def _summary(samples: np.ndarray, interval_level: float) -> dict[str, object]:
    return {
        "mean": float(samples.mean()),
        "median": float(np.median(samples)),
        "interval": _interval(samples, interval_level),
    }


def infer_items(
    model: PortionModel, extractor: FrozenBackbone, image: Image.Image, boxes: Sequence[Box | None], coin: Box | None
) -> tuple[str, np.ndarray, np.ndarray]:
    """Return the mode used, class probabilities and predicted log mass for the food items of one image.

    The most informative available mode is used: food boxes plus a reference-coin box
    ("scaled"), food boxes only ("box"), or the whole frame ("image", a single `None` box).
    """

    mode = "image" if boxes[0] is None else ("scaled" if coin is not None else "box")
    if mode not in model.modes:
        raise ValueError(f"portion model artifact has no {mode!r} mode")
    spec = extractor.spec
    embeddings = extractor.embed([square_crop(image, box, spec.crop_margin, spec.input_size) for box in boxes])
    if mode == "scaled":
        geometry = scaled_geometry(np.array(boxes, dtype=float), np.tile(np.array(coin, dtype=float), (len(boxes), 1)))
        if not np.all(np.isfinite(geometry)):
            raise ValueError("the coin box is degenerate")
    elif mode == "box":
        sizes = np.tile([image.width, image.height], (len(boxes), 1))
        geometry = unscaled_geometry(np.array(boxes, dtype=float), sizes)
    else:
        geometry = np.zeros((1, 0))
    probabilities, log_mass = model.modes[mode].predict(mode, embeddings.astype(float), geometry)
    return mode, probabilities, log_mass


def _view_inputs(
    image: Image.Image,
    food_boxes: list[Box] | None,
    coin_box: Box | None,
    annotation_path: Path | None,
    detector: FoodDetector | None,
) -> tuple[list[Box | None], Box | None, list[float | None], bool]:
    """Resolve food boxes, the coin box and detection scores for one image; flag an empty detection."""

    if annotation_path is not None:
        annotated, coins = read_annotation_objects(annotation_path)
        food_boxes = [box for _, box in annotated if box is not None]
        coin_box = coins[0] if coins else None
    if food_boxes:
        return list(food_boxes), coin_box, [None] * len(food_boxes), False
    if detector is None:
        return [None], None, [None], False
    detections = detector.detect(image)
    foods = [item for item in detections if item.label == "food"]
    if not foods:
        return [None], None, [None], True
    coin = next((item.box for item in detections if item.label == "coin"), None)
    return [item.box for item in foods], coin, [item.score for item in foods], False


def predict_portion(
    image_paths: Path | Sequence[Path],
    artifact_path: Path,
    n_simulations: int,
    interval_level: float,
    seed: int,
    food_boxes: list[Box] | None = None,
    coin_box: Box | None = None,
    annotation_paths: Path | Sequence[Path] | None = None,
    top_k: int = 3,
    backbone: FrozenBackbone | None = None,
    detector_path: Path | None = None,
    detector: FoodDetector | None = None,
) -> dict[str, object]:
    """List the foods on a photo with class, mass and calories per item and for the whole photo.

    Food boxes come from the caller, from annotation files, or - when neither is given and
    a detector artifact is available - from the food / coin detector. Without any of them
    the whole frame is treated as one food item. Several images are views of the same
    single food item: their predictions are averaged and the multi-view residual pool
    applies.
    """

    paths = [image_paths] if isinstance(image_paths, Path) else list(image_paths)
    annotations = [annotation_paths] if isinstance(annotation_paths, Path) else list(annotation_paths or [])
    if not paths:
        raise ValueError("at least one input image is required")
    if n_simulations < 1:
        raise ValueError("n_simulations must be positive")
    if not 0 < interval_level < 1:
        raise ValueError("interval_level must be between 0 and 1")
    if seed < 0 or top_k < 1:
        raise ValueError("seed must be non-negative and top_k positive")
    if annotations and (food_boxes or coin_box):
        raise ValueError("pass either annotation files or explicit boxes, not both")
    if annotations and len(annotations) != len(paths):
        raise ValueError("pass one annotation file per image")
    multi_view = len(paths) > 1
    if multi_view and (food_boxes or coin_box):
        raise ValueError("explicit boxes describe a single image; use annotation files for several views")
    for path in paths:
        if not path.is_file():
            raise ValueError(f"input image does not exist: {path}")

    model = PortionModel.load(artifact_path)
    energy_density, density_cv = _energy_density(model.metadata)
    approximate = set(model.metadata.get("approximate_energy_density_classes", []))
    never_weighed = set(model.metadata.get("unweighed_mass_classes", []))
    extractor = backbone or FrozenBackbone(_backbone_spec(model.metadata))
    if detector is None and detector_path is not None and not annotations and not food_boxes:
        detector = FoodDetector.load(detector_path, extractor)

    view_probabilities: list[np.ndarray] = []
    view_log_mass: list[np.ndarray] = []
    view_boxes: list[list[Box | None]] = []
    scores: list[float | None] = []
    modes: set[str] = set()
    nothing_detected = False
    for index, path in enumerate(paths):
        image = load_rgb(path)
        boxes, coin, scores, empty = _view_inputs(
            image, food_boxes, coin_box, annotations[index] if annotations else None, detector
        )
        nothing_detected |= empty
        if multi_view and len(boxes) != 1:
            raise ValueError("every view of a multi-view input must contain exactly one food item")
        mode, probabilities, log_mass = infer_items(model, extractor, image, boxes, coin)
        view_probabilities.append(probabilities)
        view_log_mass.append(log_mass)
        view_boxes.append(boxes)
        modes.add(mode)
    if len(modes) != 1:
        raise ValueError(f"all views must offer the same information, got modes {sorted(modes)}")
    mode = modes.pop()
    mode_model = model.modes[mode]
    if multi_view:
        probabilities = np.mean(view_probabilities, axis=0)
        log_mass_mean = np.mean(view_log_mass, axis=0)
        residuals = mode_model.pair_residuals
    else:
        probabilities, log_mass_mean, residuals = view_probabilities[0], view_log_mass[0], mode_model.residuals

    digest = hashlib.sha256(b"".join(path.read_bytes() for path in paths)).hexdigest()
    supported = np.array([label in energy_density for label in model.labels])
    common_warnings = ["research_only"]
    if mode != "scaled":
        common_warnings.append("no_scale_reference")
    if mode == "image":
        common_warnings.append("no_food_detected" if nothing_detected else "no_food_localization")
    mass_low, mass_high = mass_interval(probabilities, log_mass_mean, residuals, interval_level, seed)

    items: list[dict[str, object]] = []
    calorie_samples = np.zeros(n_simulations)
    mass_samples: np.ndarray | None = np.zeros(n_simulations)
    with_calories = 0
    for index, row in enumerate(probabilities):
        ranked = np.argsort(row)[::-1][: min(top_k, len(model.labels))]
        top_class = model.labels[int(row.argmax())]
        warnings = list(common_warnings)
        if float(row.max()) < _LOW_CONFIDENCE:
            warnings.append("low_classifier_confidence")
        if top_class in never_weighed:
            # The mass still comes from this photo, but no weighed portion of this food was ever seen.
            warnings.append("class_never_weighed")
        box = view_boxes[0][index]
        item: dict[str, object] = {
            "food_class": top_class,
            "box": None if box is None or multi_view else [float(value) for value in box],
            "detection_score": None if multi_view else scores[index],
            "top_classes": [
                {
                    "class": model.labels[position],
                    "probability": float(row[position]),
                    "has_energy_density": bool(supported[position]),
                }
                for position in ranked
            ],
            "mass_g": {
                "estimate": float(np.exp(log_mass_mean[index])),
                "interval": [float(mass_low[index]), float(mass_high[index])],
            },
        }
        if not supported[int(row.argmax())]:
            # Never report calories borrowed from a different food than the one recognised.
            warnings.append("top_class_has_no_energy_density")
            item["calories_kcal"] = None
            mass_samples = None
        else:
            simulation = simulate_portion_calories(
                row[None, :],
                model.labels,
                energy_density,
                log_mass_mean[index : index + 1],
                residuals,
                density_cv,
                n_simulations,
                seed,
                row_keys=(f"{digest}:{index}",),
            )
            samples = simulation.calories_kcal[0]
            if simulation.supported_probability_mass[0] < 1 - _UNSUPPORTED_MASS:
                warnings.append("unsupported_class_probability_discarded")
            if top_class in approximate:
                warnings.append("approximate_energy_density")
            item["calories_kcal"] = _summary(samples, interval_level)
            item["energy_density_kcal_per_100g"] = energy_density[top_class]
            item["supported_probability_mass"] = float(simulation.supported_probability_mass[0])
            item["uncertainty_breakdown"] = {
                name: float(simulation.variance_shares[0, position])
                for position, name in enumerate(VARIANCE_COMPONENTS)
            }
            calorie_samples = calorie_samples + samples
            with_calories += 1
            if mass_samples is not None:
                mass_samples = mass_samples + simulation.mass_g[0]
        item["warnings"] = warnings
        items.append(item)

    total: dict[str, object] | None = None
    if with_calories:
        # The sum covers the items with calories; the two counters say whether that is the whole photo.
        total = {
            **_summary(calorie_samples, interval_level),
            "items_included": with_calories,
            "items_without_calories": len(items) - with_calories,
        }
    return {
        "input_images": [str(path) for path in paths],
        "input_sha256": digest,
        "mode": mode,
        "views": len(paths),
        "food_boxes_from": (
            "annotation" if annotations else "caller" if food_boxes else "detector" if detector else "whole_frame"
        ),
        "n_items": len(items),
        "items": items,
        "total_calories_kcal": total,
        "total_mass_g": {
            "estimate": float(np.exp(log_mass_mean).sum()),
            "interval": None if mass_samples is None else _interval(mass_samples, interval_level),
        },
        "interval_level": interval_level,
        "n_simulations": n_simulations,
        "seed": seed,
        "model_version": model.metadata.get("model_version"),
        "detector_version": None if detector is None else detector.metadata.get("detector_version"),
        "energy_density_version": model.metadata.get("energy_density_version"),
    }
