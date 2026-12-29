import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from food_calorie_estimation.pipelines.train_detector import extract_detector_tokens
from food_calorie_estimation.vision.embeddings import BackboneSpec, FrozenBackbone

_SPEC = BackboneSpec("fake", "a", 16, 0.1)


class _Extractor(FrozenBackbone):
    def __init__(self, spec: BackboneSpec = _SPEC) -> None:
        self.spec = spec
        self.patch_size = 8
        self.hidden_size = 3
        self.batches: list[int] = []
        self.fail_at: int | None = None

    def patch_tokens(self, images: Sequence[Image.Image]) -> np.ndarray:
        self.batches.append(len(images))
        if self.fail_at == len(self.batches):
            raise RuntimeError("interrupted")
        return np.stack([np.asarray(image.resize((2, 2)), dtype=np.float32) for image in images])


def _frames(root: Path, middle: int = 2) -> pd.DataFrame:
    rows = []
    for i, colour in enumerate([1, middle, 3, 4]):
        path = root / f"{i}.png"
        Image.new("RGB", (16, 16), (colour, 0, 0)).save(path)
        rows.append({"image_path": str(path), "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return pd.DataFrame(rows)


def test_tokens_follow_image_bytes_and_ignore_boxes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "tokens.npy"
    frames = _frames(tmp_path)
    extractor = _Extractor()
    cold = extract_detector_tokens(frames, path, _SPEC, 16, extractor).copy()
    frames["bbox_xmin"] = 10
    monkeypatch.setattr("food_calorie_estimation.pipelines.train_detector.FrozenBackbone", lambda spec: pytest.fail())
    np.testing.assert_array_equal(extract_detector_tokens(frames, path, _SPEC, 16), cold)
    changed = _frames(tmp_path, 9)
    with pytest.raises(ValueError, match="MLC001"):
        extract_detector_tokens(frames, path, _SPEC, 16)
    updated = extract_detector_tokens(changed, path, _SPEC, 16, extractor)
    assert extractor.batches == [4, 1]
    assert updated[:, 0, 0, 0].tolist() == [1, 9, 3, 4]


def test_checkpoint_boundaries_and_interrupted_refresh(tmp_path: Path) -> None:
    path = tmp_path / "tokens.npy"
    frames = _frames(tmp_path)
    extractor = _Extractor()
    extractor.fail_at = 3
    with pytest.raises(RuntimeError, match="interrupted"):
        extract_detector_tokens(frames, path, _SPEC, 16, extractor, batch_size=2, checkpoint_frames=3)
    extract_detector_tokens(frames, path, _SPEC, 16, extractor)
    assert extractor.batches == [2, 1, 1, 1]
    extractor.fail_at = 5
    with pytest.raises(RuntimeError, match="interrupted"):
        extract_detector_tokens(_frames(tmp_path, 8), path, _SPEC, 16, extractor)
    extract_detector_tokens(_frames(tmp_path), path, _SPEC, 16, extractor)
    assert extractor.batches[-2:] == [1, 1]


@pytest.mark.parametrize("problem", ["legacy", "shape", "dtype", "done", "order", "missing", "malformed", "nan"])
def test_invalid_cache_needs_explicit_rebuild(tmp_path: Path, problem: str) -> None:
    path = tmp_path / "tokens.npy"
    index = path.with_suffix(".frames.json")
    frames = _frames(tmp_path)
    extractor = _Extractor()
    tokens = extract_detector_tokens(frames, path, _SPEC, 16, extractor).copy()
    if problem == "legacy":
        index.write_text('{"done": 4}')
    elif problem == "shape":
        np.save(path, tokens[:-1])
    elif problem == "dtype":
        np.save(path, tokens.astype(np.float32))
    elif problem == "done":
        index.write_text(json.dumps({**json.loads(index.read_text()), "done": 3}))
    elif problem == "order":
        frames = frames.iloc[::-1]
    elif problem == "missing":
        index.unlink()
    elif problem == "malformed":
        index.write_text("{")
    else:
        tokens[0] = np.nan
        np.save(path, tokens)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="--rebuild-cache"):
        extract_detector_tokens(frames, path, _SPEC, 16, extractor)
    assert path.read_bytes() == before
    extractor.fail_at = 2
    with pytest.raises(RuntimeError, match="interrupted"):
        extract_detector_tokens(frames, path, _SPEC, 16, extractor, rebuild_cache=True)
    assert path.read_bytes() == before
    rebuilt = extract_detector_tokens(frames, path, _SPEC, 16, extractor, rebuild_cache=True)
    assert np.isfinite(rebuilt).all()
    assert json.loads(index.read_text())["schema_version"] == 2


def test_detector_invalidates_only_detector_inputs(tmp_path: Path) -> None:
    path = tmp_path / "tokens.npy"
    frames = _frames(tmp_path)
    extractor = _Extractor()
    extract_detector_tokens(frames, path, _SPEC, 16, extractor)
    extract_detector_tokens(frames, path, BackboneSpec("fake", "a", 32, 0.3), 16, extractor)
    with pytest.raises(ValueError, match="--rebuild-cache"):
        extract_detector_tokens(frames, path, BackboneSpec("fake", "b", 16, 0.1), 16, extractor)
    with pytest.raises(ValueError, match="--rebuild-cache"):
        extract_detector_tokens(frames, path, _SPEC, 32, extractor)
    assert extractor.batches == [4]
