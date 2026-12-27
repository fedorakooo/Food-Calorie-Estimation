import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from food_calorie_estimation.vision.embeddings import BackboneSpec, Box


def _fingerprint(kind: str, digest: str, spec: BackboneSpec, size: int, *geometry: object) -> str:
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("MLC001: invalid image_sha256; rerun prepare-data")
    payload = (kind, digest, spec.name, spec.revision, size, *geometry)
    return hashlib.sha256(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def crop_fingerprint(image_sha256: str, box: Box, spec: BackboneSpec) -> str:
    return _fingerprint(
        "square-crop-v1", image_sha256, spec, spec.input_size, tuple(map(float, box)), float(spec.crop_margin)
    )


def image_fingerprint(image_sha256: str, spec: BackboneSpec) -> str:
    return _fingerprint("whole-frame-v1", image_sha256, spec, spec.input_size)


def detector_fingerprint(image_sha256: str, spec: BackboneSpec, input_size: int) -> str:
    return _fingerprint("detector-tokens-v1", image_sha256, spec, input_size)


def verify_images(frame: pd.DataFrame) -> None:
    seen: dict[str, str] = {}
    for path, digest in frame[["image_path", "image_sha256"]].itertuples(index=False, name=None):
        if not isinstance(path, str) or not path or not isinstance(digest, str):
            raise ValueError(f"MLC001: missing image path or SHA-256 for {path}; rerun prepare-data")
        if path not in seen:
            try:
                with Path(path).open("rb") as stream:
                    seen[path] = hashlib.file_digest(stream, "sha256").hexdigest()
            except OSError as error:
                raise ValueError(f"MLC001: cannot read {path}; restore image or rerun prepare-data") from error
        if seen[path] != digest:
            raise ValueError(f"MLC001: image_sha256 mismatch for {path}; rerun prepare-data")
