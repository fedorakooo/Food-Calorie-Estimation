from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from food_calorie_estimation.data.energy_density import EnergyDensitySnapshot
from food_calorie_estimation.portion_model import PortionModel, ResidualPool
from food_calorie_estimation.portion_simulation import PortionSimulation, simulate_portion_calories
from food_calorie_estimation.vision.detector import Detection
from food_calorie_estimation.vision.embeddings import BackboneSpec, Box, FrozenBackbone, square_crop
from food_calorie_estimation.vision.geometry import scaled_geometry, unscaled_geometry


def image_digest(paths: Sequence[Path]) -> str:
    return hashlib.sha256(b"".join(path.read_bytes() for path in paths)).hexdigest()


def sample_interval(samples: np.ndarray, interval_level: float) -> list[float]:
    alpha = (1 - interval_level) / 2
    return [float(np.quantile(samples, alpha)), float(np.quantile(samples, 1 - alpha))]


def artifact_backbone(metadata: dict[str, Any]) -> BackboneSpec:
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


def resolve_detections(
    detections: Sequence[Detection],
) -> tuple[list[Box | None], Box | None, list[float | None], bool]:
    foods = [item for item in detections if item.label == "food"]
    if not foods:
        return [None], None, [None], True
    coin = next((item.box for item in detections if item.label == "coin"), None)
    return [item.box for item in foods], coin, [item.score for item in foods], False


@dataclass(frozen=True)
class ItemSimulations:
    items: list[PortionSimulation | None]
    calories: np.ndarray | None
    mass: np.ndarray | None
    included: int

    @property
    def status(self) -> str:
        if not self.included:
            return "unavailable"
        return "complete" if self.included == len(self.items) else "partial"


def simulate_items(
    probabilities: np.ndarray,
    labels: tuple[str, ...],
    snapshot: EnergyDensitySnapshot,
    log_mass: np.ndarray,
    residuals: ResidualPool,
    n_simulations: int,
    seed: int,
    digest: str,
) -> ItemSimulations:
    densities = dict(snapshot.kcal_per_100g)
    items: list[PortionSimulation | None] = []
    calories = np.zeros(n_simulations)
    mass = np.zeros(n_simulations)
    included = 0
    for index, row in enumerate(probabilities):
        # Never borrow calories from another class when the recognised food lacks a density.
        if labels[int(row.argmax())] not in densities:
            items.append(None)
            continue
        simulation = simulate_portion_calories(
            row[None, :],
            labels,
            densities,
            log_mass[index : index + 1],
            residuals,
            snapshot.cv_by_class,
            n_simulations,
            seed,
            row_keys=(f"{digest}:{index}",),
        )
        items.append(simulation)
        calories += simulation.calories_kcal[0]
        mass += simulation.mass_g[0]
        included += 1
    return ItemSimulations(items, calories if included else None, mass if included == len(items) else None, included)
