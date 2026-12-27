from pathlib import Path
from typing import Any

import numpy as np
import pytest

from food_calorie_estimation.pipelines.extract_features import load_feature_store
from food_calorie_estimation.vision.embeddings import BackboneSpec


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 1),
        ("schema_version", 2.0),
        ("sample_ids", ["a", "a"]),
        ("image_paths", ["duplicate", "duplicate"]),
        ("crop_fingerprints", ["invalid"] * 2),
        ("image_fingerprints", ["a" * 64]),
        ("image_embeddings", np.zeros((2, 2), dtype=np.float64)),
        ("crop_embeddings", np.zeros((2, 3), dtype=np.float32)),
        ("image_embeddings", np.full((2, 2), np.nan, dtype=np.float32)),
    ],
)
def test_rejects_malformed_feature_store(tmp_path: Path, field: str, value: object) -> None:
    path = tmp_path / "features.npz"
    arrays: dict[str, Any] = dict(
        schema_version=2,
        backbone="fake@rev:28",
        sample_ids=["a", "b"],
        image_paths=["x", "y"],
        crop_fingerprints=["0" * 64] * 2,
        image_fingerprints=["1" * 64] * 2,
        crop_embeddings=np.zeros((2, 2), dtype=np.float32),
        image_embeddings=np.zeros((2, 2), dtype=np.float32),
    )
    arrays[field] = value
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="--rebuild-cache"):
        load_feature_store(path, BackboneSpec("fake", "rev", 28, 0.1))
