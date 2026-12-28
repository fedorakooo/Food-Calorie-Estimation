from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from food_calorie_estimation.data.energy_density import energy_density_from_metadata
from food_calorie_estimation.data.ingest import read_annotation_objects
from food_calorie_estimation.pipelines.portion_inference import (
    artifact_backbone,
    image_digest,
    infer_items,
    resolve_detections,
    sample_interval,
    simulate_items,
)
from food_calorie_estimation.portion_model import PortionModel
from food_calorie_estimation.portion_simulation import VARIANCE_COMPONENTS, mass_interval
from food_calorie_estimation.vision.detector import FoodDetector
from food_calorie_estimation.vision.embeddings import Box, FrozenBackbone, load_rgb

_LOW_CONFIDENCE = 0.5
_UNSUPPORTED_MASS = 0.01


def _summary(samples: np.ndarray, interval_level: float) -> dict[str, object]:
    return {
        "mean": float(samples.mean()),
        "median": float(np.median(samples)),
        "interval": sample_interval(samples, interval_level),
    }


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
    return resolve_detections(detector.detect(image))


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
    snapshot = energy_density_from_metadata(model.metadata)
    energy_density = dict(snapshot.kcal_per_100g)
    approximate = snapshot.approximate_classes
    never_weighed = set(model.metadata.get("unweighed_mass_classes", []))
    extractor = backbone or FrozenBackbone(artifact_backbone(model.metadata))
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

    digest = image_digest(paths)
    supported = np.array([label in energy_density for label in model.labels])
    common_warnings = ["research_only"]
    if mode != "scaled":
        common_warnings.append("no_scale_reference")
    if mode == "image":
        common_warnings.append("no_food_detected" if nothing_detected else "no_food_localization")
    mass_low, mass_high = mass_interval(probabilities, log_mass_mean, residuals, interval_level, seed)

    items: list[dict[str, object]] = []
    draws = simulate_items(probabilities, model.labels, snapshot, log_mass_mean, residuals, n_simulations, seed, digest)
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
        simulation = draws.items[index]
        if simulation is None:
            warnings.append("top_class_has_no_energy_density")
            item["calories_kcal"] = None
        else:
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
        item["warnings"] = warnings
        items.append(item)

    total: dict[str, object] | None = None
    if draws.calories is not None:
        # The sum covers the items with calories; the two counters say whether that is the whole photo.
        total = {
            **_summary(draws.calories, interval_level),
            "items_included": draws.included,
            "items_without_calories": len(items) - draws.included,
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
            "interval": None if draws.mass is None else sample_interval(draws.mass, interval_level),
        },
        "interval_level": interval_level,
        "n_simulations": n_simulations,
        "seed": seed,
        "model_version": model.metadata.get("model_version"),
        "detector_version": None if detector is None else detector.metadata.get("detector_version"),
        "energy_density_version": model.metadata.get("energy_density_version"),
    }
