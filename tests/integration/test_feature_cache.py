import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from food_calorie_estimation.pipelines import extract_features as features
from food_calorie_estimation.vision.embeddings import Box

from .portion_helpers import _configs, _FakeBackbone, _write_dataset


class _Counter(_FakeBackbone):
    embedding_size = 2
    calls: list[Box | None] = []
    fail_at: int | None = None

    def embed_crops(self, crops: Sequence[tuple[str | Path, Box | None]], batch_size: int = 32) -> np.ndarray:
        if len(self.calls) == self.fail_at:
            raise RuntimeError("interrupted")
        self.calls.extend(box for _, box in crops)
        return np.full((len(crops), 2), len(self.calls), np.float32)


def _observations(path: Path, tmp_path: Path) -> pd.DataFrame:
    rows = pd.read_parquet(path).iloc[:2].copy()
    for i in rows.index:
        image = tmp_path / f"{i}.jpg"
        image.write_bytes(str(i).encode())
        rows.loc[i, "image_path"] = str(image)
        rows.loc[i, "image_sha256"] = hashlib.sha256(image.read_bytes()).hexdigest()
    rows.to_parquet(path, index=False)
    return rows


def test_selective_cache_refresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data, model, _ = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    rows = _observations(data.processed_path, tmp_path)
    assert model.portion_model is not None
    spec = features.backbone_spec(model.portion_model.backbone)
    monkeypatch.setattr(features, "FrozenBackbone", _Counter)
    monkeypatch.setattr(_Counter, "calls", [])
    path = features.extract_features(data, model, rebuild_cache=True)
    assert len(_Counter.calls) == 4
    _Counter.calls.clear()
    rows.loc[0, "bbox_xmin"] = 101.0
    rows.to_parquet(data.processed_path, index=False)
    with pytest.raises(ValueError, match="stale"):
        features.load_feature_store(path, spec).validate(rows, spec)
    features.extract_features(data, model)
    assert len(_Counter.calls) == 1 and _Counter.calls[0] is not None
    _Counter.calls.clear()
    backbone = model.portion_model.backbone.model_copy(update={"crop_margin": 0.25})
    settings = model.portion_model.model_copy(update={"backbone": backbone})
    model = model.model_copy(update={"portion_model": settings})
    features.extract_features(data, model)
    assert len(_Counter.calls) == 2 and None not in _Counter.calls
    _Counter.calls.clear()
    Path(str(rows.loc[0, "image_path"])).write_bytes(b"changed")
    with pytest.raises(ValueError, match="MLC001"):
        features.extract_features(data, model)
    rows.loc[0, "image_sha256"] = hashlib.sha256(b"changed").hexdigest()
    rows.to_parquet(data.processed_path, index=False)
    features.extract_features(data, model)
    assert len(_Counter.calls) == 2 and _Counter.calls[-1] is None
    monkeypatch.setattr(features, "FrozenBackbone", lambda spec: pytest.fail("hot cache loaded the model"))
    features.extract_features(data, model)
    rows.loc[1, "sample_id"] = rows.loc[0, "sample_id"]
    with pytest.raises(ValueError, match="unique"):
        features.load_feature_store(path, spec).validate(rows, spec)


def test_checkpoint_and_failed_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data, model, _ = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    _observations(data.processed_path, tmp_path)
    assert model.portion_model is not None
    path = model.portion_model.features_path
    np.savez_compressed(path, backbone="legacy")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="--rebuild-cache"):
        features.extract_features(data, model)
    monkeypatch.setattr(features, "FrozenBackbone", _Counter)
    monkeypatch.setattr(_Counter, "calls", [])
    monkeypatch.setattr(_Counter, "fail_at", 1)
    with pytest.raises(RuntimeError, match="interrupted"):
        features.extract_features(data, model, checkpoint_rows=1, rebuild_cache=True)
    assert path.read_bytes() == before
    path.unlink()
    _Counter.calls.clear()
    with pytest.raises(RuntimeError, match="interrupted"):
        features.extract_features(data, model, checkpoint_rows=1)
    _Counter.calls.clear()
    monkeypatch.setattr(_Counter, "fail_at", None)
    features.extract_features(data, model)
    assert len(_Counter.calls) == 3
