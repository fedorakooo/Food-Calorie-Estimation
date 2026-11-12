from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from food_calorie_estimation.vision.embeddings import BackboneSpec, Box, FrozenBackbone

DETECTOR_CLASSES = ("food", "coin")
# The head predicts on a grid twice as fine as the backbone's patch grid.
UPSAMPLE = 2
_PAD_COLOR = (124, 116, 104)  # ImageNet mean, i.e. zero after normalisation
_MAX_CANDIDATES = 300
_MAX_LOG_DISTANCE = 6.0


@dataclass(frozen=True)
class Detection:
    """One detected object; the box is in pixels of the image passed to the detector."""

    box: Box
    label: str
    score: float


def letterbox(image: Image.Image, size: int) -> Image.Image:
    """Resize the longer side to `size` and pad the bottom/right to a square canvas."""

    scale = size / max(image.width, image.height)
    resized = image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.BICUBIC
    )
    canvas = Image.new("RGB", (size, size), _PAD_COLOR)
    canvas.paste(resized, (0, 0))
    return canvas


def box_iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Pairwise intersection over union of (n, 4) and (m, 4) xyxy boxes."""

    first, second = np.asarray(first, dtype=float).reshape(-1, 4), np.asarray(second, dtype=float).reshape(-1, 4)
    left_top = np.maximum(first[:, None, :2], second[None, :, :2])
    right_bottom = np.minimum(first[:, None, 2:], second[None, :, 2:])
    intersection = np.clip(right_bottom - left_top, 0, None).prod(axis=2)
    area_first = np.clip(first[:, 2:] - first[:, :2], 0, None).prod(axis=1)
    area_second = np.clip(second[:, 2:] - second[:, :2], 0, None).prod(axis=1)
    union = area_first[:, None] + area_second[None, :] - intersection
    return np.where(union > 0, intersection / np.maximum(union, 1e-12), 0.0)


def non_maximum_suppression(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Return indices of the boxes kept by greedy NMS, best score first."""

    order = np.argsort(scores)[::-1]
    kept: list[int] = []
    while len(order):
        best = int(order[0])
        kept.append(best)
        if len(order) == 1:
            break
        overlap = box_iou(boxes[best : best + 1], boxes[order[1:]])[0]
        order = order[1:][overlap <= iou_threshold]
    return np.array(kept, dtype=int)


def decode_boxes(log_distances: np.ndarray) -> np.ndarray:
    """Turn (4, grid, grid) log left/top/right/bottom distances in cells into canvas-fraction xyxy boxes."""

    grid = log_distances.shape[-1]
    centres = (np.arange(grid) + 0.5) / grid
    distances = np.exp(np.clip(log_distances, -_MAX_LOG_DISTANCE, _MAX_LOG_DISTANCE)) / grid
    return np.stack(
        [
            centres[None, :] - distances[0],
            centres[:, None] - distances[1],
            centres[None, :] + distances[2],
            centres[:, None] + distances[3],
        ]
    )


def decode_detections(
    class_logits: np.ndarray, log_distances: np.ndarray, minimum_score: float, nms_iou: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return per class (boxes in canvas fractions, scores), after NMS, for one image."""

    boxes = decode_boxes(log_distances).reshape(4, -1).T
    results: list[tuple[np.ndarray, np.ndarray]] = []
    for logits in class_logits:
        scores = 1.0 / (1.0 + np.exp(-logits.reshape(-1)))
        candidates = np.flatnonzero(scores >= minimum_score)
        candidates = candidates[np.argsort(scores[candidates])[::-1][:_MAX_CANDIDATES]]
        kept = candidates[non_maximum_suppression(boxes[candidates], scores[candidates], nms_iou)]
        results.append((np.clip(boxes[kept], 0.0, 1.0), scores[kept]))
    return results


def build_head(hidden_size: int, width: int) -> Any:
    """Small convolutional head on frozen patch tokens: class heat-maps and box distances per cell."""

    from torch import nn

    class Head(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(hidden_size, width * UPSAMPLE**2, 1), nn.PixelShuffle(UPSAMPLE))
            self.body = nn.Sequential(
                nn.GroupNorm(8, width),
                nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=1),
                nn.GroupNorm(8, width),
                nn.ReLU(),
                nn.Conv2d(width, width, 3, padding=1),
                nn.GroupNorm(8, width),
                nn.ReLU(),
            )
            classes: Any = nn.Conv2d(width, len(DETECTOR_CLASSES), 3, padding=1)
            distances: Any = nn.Conv2d(width, 4, 3, padding=1)
            nn.init.constant_(classes.bias, -4.6)  # start at a 1 % foreground prior
            nn.init.constant_(distances.bias, 1.0)
            self.classes, self.distances = classes, distances

        def forward(self, tokens: Any) -> tuple[Any, Any]:
            features = self.body(self.stem(tokens.permute(0, 3, 1, 2)))
            return self.classes(features), self.distances(features)

    return Head()


class FoodDetector:
    """Food and reference-coin detector: a frozen DINOv2 backbone plus a small trained head."""

    def __init__(self, head: Any, metadata: dict[str, Any], backbone: FrozenBackbone) -> None:
        import torch

        spec = metadata["backbone"]
        if (backbone.spec.name, backbone.spec.revision) != (spec["name"], spec["revision"]):
            raise ValueError("the detector was trained on a different backbone than the one supplied")
        self._torch = torch
        self.head = head.eval()
        self.metadata = metadata
        self.backbone = backbone
        self.input_size = int(metadata["input_size"])
        self.thresholds = {label: float(metadata["thresholds"][label]) for label in DETECTOR_CLASSES}
        self.nms_iou = float(metadata["nms_iou"])

    @staticmethod
    def save(head: Any, metadata: dict[str, Any], path: Path) -> None:
        """Write metadata as JSON and the head weights as plain arrays (no pickle)."""

        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path.with_suffix(".npz"), **{name: value.numpy() for name, value in head.state_dict().items()})
        path.write_text(f"{json.dumps(metadata, indent=2, sort_keys=True)}\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path, backbone: FrozenBackbone | None = None) -> FoodDetector:
        import torch

        weights_path = path.with_suffix(".npz")
        if not path.is_file() or not weights_path.is_file():
            raise ValueError(f"detector artifact is incomplete: {path}")
        metadata = json.loads(path.read_text(encoding="utf-8"))
        try:
            if tuple(metadata["classes"]) != DETECTOR_CLASSES:
                raise ValueError("detector artifact has unexpected classes")
            spec = BackboneSpec(
                str(metadata["backbone"]["name"]), str(metadata["backbone"]["revision"]), int(metadata["input_size"]), 0
            )
            head = build_head(int(metadata["hidden_size"]), int(metadata["width"]))
        except (KeyError, TypeError) as error:
            raise ValueError("detector artifact metadata is invalid") from error
        with np.load(weights_path, allow_pickle=False) as arrays:
            head.load_state_dict({name: torch.from_numpy(arrays[name]) for name in arrays.files})
        return cls(head, metadata, backbone or FrozenBackbone(spec))

    def predict_maps(self, tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Run the head on (batch, grid, grid, hidden) patch tokens."""

        with self._torch.inference_mode():
            logits, distances = self.head(self._torch.from_numpy(np.ascontiguousarray(tokens, dtype=np.float32)))
        return logits.numpy(), distances.numpy()

    def detect(self, image: Image.Image) -> list[Detection]:
        """Detect food items (best score first) and at most one coin."""

        tokens = self.backbone.patch_tokens([letterbox(image, self.input_size)])
        logits, distances = self.predict_maps(tokens)
        side = float(max(image.width, image.height))
        limits = np.array([image.width, image.height, image.width, image.height], dtype=float)
        detections: list[Detection] = []
        per_class = decode_detections(logits[0], distances[0], min(self.thresholds.values()), self.nms_iou)
        for label, (boxes, scores) in zip(DETECTOR_CLASSES, per_class, strict=True):
            keep = scores >= self.thresholds[label]
            if label == "coin":
                keep &= scores >= scores.max(initial=0.0)
            for box, score in zip(np.minimum(boxes[keep] * side, limits), scores[keep], strict=True):
                if box[2] - box[0] >= 1 and box[3] - box[1] >= 1:
                    detections.append(
                        Detection((float(box[0]), float(box[1]), float(box[2]), float(box[3])), label, float(score))
                    )
        return detections
