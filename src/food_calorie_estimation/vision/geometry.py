from __future__ import annotations

import numpy as np

# ECUSTFD places a one-yuan coin (25.0 mm diameter) next to every portion as the scale reference.
COIN_DIAMETER_MM = 25.0

SCALED_FEATURES = (
    "log_width_mm",
    "log_height_mm",
    "log_area_mm2",
    "log_equivalent_volume_mm3",
    "coin_flatness",
    "log_aspect_ratio",
)
UNSCALED_FEATURES = ("log_width_fraction", "log_height_fraction", "log_aspect_ratio")


def scaled_geometry(food_boxes: np.ndarray, coin_boxes: np.ndarray) -> np.ndarray:
    """Return metric box features using the coin as a millimetres-per-pixel reference.

    Boxes are (xmin, ymin, xmax, ymax) in pixels. A tilted camera turns the round coin
    into an ellipse whose major axis still spans the true diameter, so the longer coin
    side sets the scale and the short/long ratio encodes the camera elevation
    (about 1 for a top view, small for a side view). Rows without a coin are NaN.
    """

    food = np.asarray(food_boxes, dtype=float).reshape(-1, 4)
    coin = np.asarray(coin_boxes, dtype=float).reshape(-1, 4)
    if len(food) != len(coin):
        raise ValueError("food and coin boxes must have matching rows")
    width = food[:, 2] - food[:, 0]
    height = food[:, 3] - food[:, 1]
    if np.any(width <= 0) or np.any(height <= 0):
        raise ValueError("food boxes must have positive width and height")
    coin_width = coin[:, 2] - coin[:, 0]
    coin_height = coin[:, 3] - coin[:, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        coin_major = np.maximum(coin_width, coin_height)
        coin_minor = np.minimum(coin_width, coin_height)
        valid = np.isfinite(coin_major) & (coin_minor > 0)
        mm_per_pixel = np.where(valid, COIN_DIAMETER_MM / coin_major, np.nan)
        width_mm, height_mm = width * mm_per_pixel, height * mm_per_pixel
        features = np.column_stack(
            [
                np.log(width_mm),
                np.log(height_mm),
                np.log(width_mm * height_mm),
                np.log(width_mm * height_mm * np.minimum(width_mm, height_mm)),
                np.where(valid, coin_minor / coin_major, np.nan),
                np.log(width / height),
            ]
        )
    return features


def unscaled_geometry(food_boxes: np.ndarray, image_sizes: np.ndarray) -> np.ndarray:
    """Return scale-free box features for images that have no usable coin."""

    food = np.asarray(food_boxes, dtype=float).reshape(-1, 4)
    sizes = np.asarray(image_sizes, dtype=float).reshape(-1, 2)
    if len(food) != len(sizes):
        raise ValueError("food boxes and image sizes must have matching rows")
    width = food[:, 2] - food[:, 0]
    height = food[:, 3] - food[:, 1]
    if np.any(width <= 0) or np.any(height <= 0) or np.any(sizes <= 0):
        raise ValueError("boxes and image sizes must be positive")
    return np.column_stack([np.log(width / sizes[:, 0]), np.log(height / sizes[:, 1]), np.log(width / height)])
