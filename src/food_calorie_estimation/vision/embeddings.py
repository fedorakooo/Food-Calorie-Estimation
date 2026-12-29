from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

Box = tuple[float, float, float, float]


def load_rgb(path: str | Path) -> Image.Image:
    """Decode an image, apply EXIF orientation, and return RGB pixels."""

    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def square_crop(image: Image.Image, box: Box | None, margin: float, size: int) -> Image.Image:
    """Crop a square region around a box (context kept, aspect preserved) and resize it."""

    if box is None:
        xmin, ymin, xmax, ymax = 0.0, 0.0, float(image.width), float(image.height)
        margin = 0.0
    else:
        xmin, ymin, xmax, ymax = box
    if xmax <= xmin or ymax <= ymin:
        raise ValueError(f"degenerate crop box: {box}")
    side = max(xmax - xmin, ymax - ymin) * (1.0 + margin)
    center_x, center_y = (xmin + xmax) / 2, (ymin + ymax) / 2
    region = (
        int(round(center_x - side / 2)),
        int(round(center_y - side / 2)),
        int(round(center_x + side / 2)),
        int(round(center_y + side / 2)),
    )
    return image.crop(region).resize((size, size), Image.Resampling.BICUBIC)


def to_model_input(images: Sequence[Image.Image]) -> np.ndarray:
    """Return an ImageNet-normalized float32 NCHW batch."""

    batch = np.stack([np.asarray(image, dtype=np.float32) / 255.0 for image in images])
    return np.ascontiguousarray(((batch - _IMAGENET_MEAN) / _IMAGENET_STD).transpose(0, 3, 1, 2))


@dataclass(frozen=True)
class BackboneSpec:
    """Identity of a frozen pretrained backbone; every field is stored in model artifacts."""

    name: str
    revision: str
    input_size: int
    crop_margin: float


class FrozenBackbone:
    """Frozen DINOv2 feature extractor; torch is imported lazily so the numpy stages stay light."""

    def __init__(self, spec: BackboneSpec, threads: int | None = None) -> None:
        import torch
        from transformers import AutoModel

        if threads is not None:
            torch.set_num_threads(threads)
        self.spec = spec
        self._torch = torch
        self._model: Any = AutoModel.from_pretrained(spec.name, revision=spec.revision).eval()
        self.patch_size = int(self._model.config.patch_size)
        self.hidden_size = int(self._model.config.hidden_size)
        if spec.input_size % self.patch_size:
            raise ValueError(f"input_size must be a multiple of the patch size {self.patch_size}")

    @property
    def embedding_size(self) -> int:
        return 2 * self.hidden_size

    def _tokens(self, images: Sequence[Image.Image]) -> np.ndarray:
        with self._torch.inference_mode():
            output = self._model(pixel_values=self._torch.from_numpy(to_model_input(images)))
        tokens: np.ndarray = output.last_hidden_state.numpy()
        return tokens

    def embed(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Return [CLS, mean patch token] embeddings for already-cropped square images."""

        tokens = self._tokens(images)
        return np.concatenate([tokens[:, 0], tokens[:, 1:].mean(axis=1)], axis=1).astype(np.float32)

    def patch_tokens(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Return patch tokens with shape (batch, grid, grid, hidden) for square inputs."""

        tokens = self._tokens(images)[:, 1:]
        grid = int(round(tokens.shape[1] ** 0.5))
        return tokens.reshape(len(tokens), grid, grid, -1).astype(np.float32)

    def embed_crops(self, crops: Sequence[tuple[str | Path, Box | None]], batch_size: int = 32) -> np.ndarray:
        """Reuse the decoded image for consecutive crops of the same path within each batch."""

        outputs: list[np.ndarray] = []
        for batch in _batched(list(crops), batch_size):
            images: list[Image.Image] = []
            cached_path: str | None = None
            cached_image: Image.Image | None = None
            for path, box in batch:
                if cached_image is None or str(path) != cached_path:
                    cached_path, cached_image = str(path), load_rgb(path)
                images.append(square_crop(cached_image, box, self.spec.crop_margin, self.spec.input_size))
            outputs.append(self.embed(images))
        if not outputs:
            return np.zeros((0, self.embedding_size), dtype=np.float32)
        return np.concatenate(outputs)


def _batched[T](items: list[T], size: int) -> Iterator[list[T]]:
    if size < 1:
        raise ValueError("batch size must be positive")
    for start in range(0, len(items), size):
        yield items[start : start + size]
