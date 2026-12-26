from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from food_calorie_estimation.config import DataConfig, DetectorSettings, ModelConfig
from food_calorie_estimation.pipelines.extract_features import backbone_spec, portion_settings
from food_calorie_estimation.vision.detector import (
    DETECTOR_CLASSES,
    UPSAMPLE,
    FoodDetector,
    box_iou,
    build_head,
    decode_detections,
    letterbox,
)
from food_calorie_estimation.vision.embeddings import BackboneSpec, FrozenBackbone

_SPLIT_ORDER = ("test", "validation", "train")
_CENTRE_RADIUS = 1.5
_MATCH_IOU = 0.5
_CANDIDATE_SCORE = 0.05
_SINGLE_ITEM_SHARE_PRIMARY = 0.2
_FOCAL_ALPHA, _FOCAL_GAMMA = 0.25, 2.0


def detector_settings(model_config: ModelConfig) -> DetectorSettings:
    if model_config.detector is None:
        raise ValueError("model configuration has no detector section")
    return model_config.detector


def detection_frames(data_config: DataConfig) -> pd.DataFrame:
    """One row per frame: boxes as fractions of the frame, and a leak-safe detector split.

    A frame showing any test portion is a test frame, otherwise any validation portion
    makes it a validation frame; only the remaining frames train the detector. Frames
    with an unusable food box are dropped, because their annotation is incomplete.
    """

    tables = [pd.read_parquet(data_config.processed_path)]
    if data_config.fpb is not None:
        tables.append(pd.read_parquet(data_config.fpb.processed_path))
    rows: list[dict[str, object]] = []
    for table in tables:
        for image_path, items in table.groupby("image_path", sort=True):
            size = np.array([items.image_width.iloc[0], items.image_height.iloc[0]] * 2, dtype=float)
            boxes = items[["bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"]].to_numpy(dtype=float) / size
            if not np.all(np.isfinite(boxes)) or np.any(boxes[:, 2:] <= boxes[:, :2]):
                continue
            coin = items[["coin_xmin", "coin_ymin", "coin_xmax", "coin_ymax"]].iloc[0].to_numpy(dtype=float) / size
            splits = set(items.split.dropna())
            rows.append(
                {
                    "image_path": str(image_path),
                    "source_dataset": str(items.source_dataset.iloc[0]),
                    "split": next((name for name in _SPLIT_ORDER if name in splits), "train"),
                    "pure_split": len(splits) == 1 and bool(items.split.notna().all()),
                    "n_items": len(items),
                    "aspect": float(size[0] / size[1]),
                    "food_boxes": boxes.round(6).tolist(),
                    "coin_box": coin.round(6).tolist() if np.all(np.isfinite(coin)) else None,
                }
            )
    return pd.DataFrame(rows)


def select_frames(frames: pd.DataFrame, split: str, limit: int, seed: int) -> pd.DataFrame:
    """Pick up to `limit` frames of one split: a fixed share of the first source, then multi-item frames."""

    rng = np.random.default_rng(seed)
    candidates = frames[frames.split == split]

    def sample(table: pd.DataFrame, count: int) -> pd.DataFrame:
        return table.iloc[np.sort(rng.choice(len(table), min(count, len(table)), replace=False))]

    first_source = frames.source_dataset.iloc[0]
    single = candidates[candidates.n_items == 1]
    primary = sample(single[single.source_dataset == first_source], int(round(_SINGLE_ITEM_SHARE_PRIMARY * limit)))
    crowded = sample(candidates[candidates.n_items > 1], limit - len(primary))
    other = sample(single[single.source_dataset != first_source], limit - len(primary) - len(crowded))
    chosen = pd.concat([crowded, primary, other])
    # With a single source, or too few frames elsewhere, fill up from whatever is left.
    rest = candidates[~candidates.image_path.isin(chosen.image_path)]
    return pd.concat([chosen, sample(rest, limit - len(chosen))]).reset_index(drop=True)


def load_reduced_rgb(path: str | Path, size: int) -> Image.Image:
    """Decode an image at reduced JPEG scale (at least `size` on the longer side when available)."""

    with Image.open(path) as image:
        image.draft("RGB", (2 * size, 2 * size))
        return ImageOps.exif_transpose(image).convert("RGB")


def _index_path(tokens_path: Path) -> Path:
    return tokens_path.with_suffix(".frames.json")


def extract_detector_tokens(
    frames: pd.DataFrame,
    tokens_path: Path,
    spec: BackboneSpec,
    input_size: int,
    backbone: FrozenBackbone | None = None,
    batch_size: int = 4,
    checkpoint_frames: int = 200,
) -> np.ndarray:
    """Cache patch tokens of letterboxed frames in a float16 memory map; resumable."""

    index_path = _index_path(tokens_path)
    key = {"backbone": f"{spec.name}@{spec.revision}", "input_size": input_size, "frames": frames.image_path.tolist()}
    done = 0
    if index_path.is_file() and tokens_path.is_file():
        stored = json.loads(index_path.read_text(encoding="utf-8"))
        if {name: stored.get(name) for name in key} == key:
            done = int(stored["done"])
    if done == len(frames):
        return np.load(tokens_path, mmap_mode="r")
    extractor = backbone or FrozenBackbone(spec)
    grid = input_size // extractor.patch_size
    shape = (len(frames), grid, grid, extractor.hidden_size)
    tokens_path.parent.mkdir(parents=True, exist_ok=True)
    tokens = np.lib.format.open_memmap(tokens_path, mode="r+" if done else "w+", dtype=np.float16, shape=shape)
    paths = frames.image_path.tolist()
    while done < len(paths):
        stop = min(done + checkpoint_frames, len(paths))
        for start in range(done, stop, batch_size):
            batch = [
                letterbox(load_reduced_rgb(path, input_size), input_size) for path in paths[start : start + batch_size]
            ]
            tokens[start : start + len(batch)] = extractor.patch_tokens(batch)
        tokens.flush()
        done = stop
        temporary = index_path.with_suffix(".partial.json")
        temporary.write_text(json.dumps({**key, "done": done}), encoding="utf-8")
        os.replace(temporary, index_path)
        print(f"detector tokens: {done}/{len(paths)} frames", flush=True)
    del tokens
    return np.load(tokens_path, mmap_mode="r")


def canvas_boxes(frame: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return a frame's boxes in letterbox-canvas fractions and their detector class indices."""

    boxes = [*frame.food_boxes]
    labels = [0] * len(boxes)
    if frame.coin_box is not None:
        boxes.append(frame.coin_box)
        labels.append(1)
    scale = np.array([min(frame.aspect, 1.0), min(1.0 / frame.aspect, 1.0)] * 2)
    return np.array(boxes, dtype=float).reshape(-1, 4) * scale, np.array(labels, dtype=int)


def build_targets(boxes: np.ndarray, labels: np.ndarray, grid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assign grid cells near each box centre to that box (smaller boxes win overlaps)."""

    centres = (np.arange(grid) + 0.5) / grid
    classes = np.zeros((len(DETECTOR_CLASSES), grid, grid), dtype=np.float32)
    targets = np.zeros((4, grid, grid), dtype=np.float32)
    positive = np.zeros((grid, grid), dtype=bool)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for index in np.argsort(areas)[::-1]:
        xmin, ymin, xmax, ymax = boxes[index]
        centre_x, centre_y = (xmin + xmax) / 2, (ymin + ymax) / 2
        columns = (centres >= xmin) & (centres <= xmax) & (np.abs(centres - centre_x) <= _CENTRE_RADIUS / grid)
        rows = (centres >= ymin) & (centres <= ymax) & (np.abs(centres - centre_y) <= _CENTRE_RADIUS / grid)
        mask = rows[:, None] & columns[None, :]
        if not mask.any():
            mask[min(int(centre_y * grid), grid - 1), min(int(centre_x * grid), grid - 1)] = True
        classes[:, mask] = 0.0
        classes[labels[index]][mask] = 1.0
        targets[:, mask] = boxes[index][:, None]
        positive |= mask
    return classes, targets, positive


def _loss(torch: Any, logits: Any, log_distances: Any, classes: Any, targets: Any, positive: Any) -> Any:
    """Focal loss on the class maps plus GIoU loss on the boxes of positive cells."""

    functional = torch.nn.functional
    probability = torch.sigmoid(logits)
    cross_entropy = functional.binary_cross_entropy_with_logits(logits, classes, reduction="none")
    modulation = (1 - (probability * classes + (1 - probability) * (1 - classes))) ** _FOCAL_GAMMA
    alpha = _FOCAL_ALPHA * classes + (1 - _FOCAL_ALPHA) * (1 - classes)
    n_positive = positive.sum().clamp(min=1)
    focal = (alpha * modulation * cross_entropy).sum() / n_positive

    grid = logits.shape[-1]
    centres = (torch.arange(grid, dtype=logits.dtype) + 0.5) / grid
    distances = torch.exp(log_distances.clamp(-6.0, 6.0)) / grid
    predicted = torch.stack(
        [
            centres[None, None, :] - distances[:, 0],
            centres[None, :, None] - distances[:, 1],
            centres[None, None, :] + distances[:, 2],
            centres[None, :, None] + distances[:, 3],
        ],
        dim=1,
    )
    first, second = predicted.permute(0, 2, 3, 1)[positive], targets.permute(0, 2, 3, 1)[positive]
    if not len(first):
        return focal
    intersection = (torch.minimum(first[:, 2], second[:, 2]) - torch.maximum(first[:, 0], second[:, 0])).clamp(
        min=0
    ) * (torch.minimum(first[:, 3], second[:, 3]) - torch.maximum(first[:, 1], second[:, 1])).clamp(min=0)
    area_first = (first[:, 2] - first[:, 0]) * (first[:, 3] - first[:, 1])
    area_second = (second[:, 2] - second[:, 0]) * (second[:, 3] - second[:, 1])
    union = area_first + area_second - intersection
    hull = (torch.maximum(first[:, 2], second[:, 2]) - torch.minimum(first[:, 0], second[:, 0])) * (
        torch.maximum(first[:, 3], second[:, 3]) - torch.minimum(first[:, 1], second[:, 1])
    )
    giou = intersection / union.clamp(min=1e-9) - (hull - union) / hull.clamp(min=1e-9)
    return focal + 2.0 * (1 - giou).mean()


def fit_head(tokens: np.ndarray, frames: pd.DataFrame, rows: np.ndarray, settings: DetectorSettings, seed: int) -> Any:
    """Train the detection head on cached patch tokens of the given frame rows."""

    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    grid = tokens.shape[1] * UPSAMPLE
    head = build_head(tokens.shape[-1], settings.width).train()
    optimizer = torch.optim.AdamW(head.parameters(), lr=settings.learning_rate, weight_decay=1e-4)
    steps = settings.epochs * int(np.ceil(len(rows) / settings.batch_size))
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=settings.learning_rate, total_steps=steps)
    records = list(frames.itertuples())
    for epoch in range(settings.epochs):
        total, batches = 0.0, 0
        order = rng.permutation(rows)
        for start in range(0, len(order), settings.batch_size):
            batch = np.sort(order[start : start + settings.batch_size])
            built = [build_targets(*canvas_boxes(records[index]), grid) for index in batch]
            logits, log_distances = head(torch.from_numpy(np.asarray(tokens[batch], dtype=np.float32)))
            loss = _loss(
                torch,
                logits,
                log_distances,
                torch.from_numpy(np.stack([item[0] for item in built])),
                torch.from_numpy(np.stack([item[1] for item in built])),
                torch.from_numpy(np.stack([item[2] for item in built])),
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total, batches = total + loss.item(), batches + 1
        print(f"detector epoch {epoch + 1}/{settings.epochs}: loss {total / batches:.4f}", flush=True)
    return head.eval()


def match_detections(boxes: np.ndarray, scores: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Greedy one-to-one matching, best score first; returns the matched truth index or -1 per detection."""

    matched = np.full(len(boxes), -1, dtype=int)
    if not len(boxes) or not len(truth):
        return matched
    overlap = box_iou(boxes, truth)
    taken = np.zeros(len(truth), dtype=bool)
    for index in np.argsort(scores)[::-1]:
        candidates = np.where(taken, -1.0, overlap[index])
        best = int(candidates.argmax())
        if candidates[best] >= _MATCH_IOU:
            matched[index], taken[best] = best, True
    return matched


def detection_summary(scores: np.ndarray, hits: np.ndarray, n_truth: int) -> dict[str, float]:
    """Average precision at IoU 0.5 and the score threshold with the best F1."""

    if not n_truth:
        return {"n_objects": 0, "average_precision": float("nan"), "threshold": 0.5}
    order = np.argsort(scores)[::-1]
    true_positive = np.cumsum(hits[order])
    precision = true_positive / np.arange(1, len(order) + 1)
    recall = true_positive / n_truth
    envelope = np.maximum.accumulate(precision[::-1])[::-1] if len(order) else precision
    average_precision = float(np.sum(np.diff(np.concatenate([[0.0], recall])) * envelope))
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(f1.argmax()) if len(order) else 0
    return {
        "n_objects": int(n_truth),
        "average_precision": average_precision,
        "threshold": float(scores[order][best]) if len(order) else 0.5,
        "precision": float(precision[best]) if len(order) else 0.0,
        "recall": float(recall[best]) if len(order) else 0.0,
        "f1": float(f1[best]) if len(order) else 0.0,
    }


def score_head(
    head: Any, tokens: np.ndarray, frames: pd.DataFrame, rows: np.ndarray, nms_iou: float, batch_size: int = 32
) -> dict[str, dict[str, float]]:
    """Validation metrics per detector class for the given frame rows."""

    import torch

    records = list(frames.itertuples())
    scores: list[list[np.ndarray]] = [[] for _ in DETECTOR_CLASSES]
    hits: list[list[np.ndarray]] = [[] for _ in DETECTOR_CLASSES]
    n_truth = [0] * len(DETECTOR_CLASSES)
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        with torch.inference_mode():
            logits, distances = head(torch.from_numpy(np.asarray(tokens[batch], dtype=np.float32)))
        for position, index in enumerate(batch):
            truth, labels = canvas_boxes(records[index])
            decoded = decode_detections(
                logits[position].numpy(), distances[position].numpy(), _CANDIDATE_SCORE, nms_iou
            )
            for label, (boxes, values) in enumerate(decoded):
                scores[label].append(values)
                hits[label].append(match_detections(boxes, values, truth[labels == label]) >= 0)
                n_truth[label] += int((labels == label).sum())
    return {
        name: detection_summary(np.concatenate(scores[label]), np.concatenate(hits[label]), n_truth[label])
        for label, name in enumerate(DETECTOR_CLASSES)
    }


def train_detector(
    data_config: DataConfig,
    model_config: ModelConfig,
    seed: int,
    artifact_path: Path,
    metrics_path: Path,
    backbone: FrozenBackbone | None = None,
) -> Path:
    """Fit the food / coin detection head and write its artifact with validation metrics."""

    settings = detector_settings(model_config)
    spec = backbone_spec(portion_settings(model_config).backbone)
    frames = detection_frames(data_config)
    selected = pd.concat(
        [
            select_frames(frames, "train", settings.max_train_frames, seed),
            select_frames(frames, "validation", settings.max_validation_frames, seed),
        ],
        ignore_index=True,
    )
    tokens = extract_detector_tokens(selected, settings.tokens_path, spec, settings.input_size, backbone)
    train_rows = np.flatnonzero(selected.split == "train")
    validation_rows = np.flatnonzero(selected.split == "validation")
    head = fit_head(tokens, selected, train_rows, settings, seed)
    validation = score_head(head, tokens, selected, validation_rows, settings.nms_iou) if len(validation_rows) else {}
    validation_sources = selected.source_dataset.to_numpy()[validation_rows]
    by_source = {
        str(source): score_head(
            head,
            tokens,
            selected,
            validation_rows[validation_sources == source],
            settings.nms_iou,
        )
        for source in pd.unique(validation_sources)
    }
    metadata: dict[str, Any] = {
        "detector_version": settings.version,
        "classes": list(DETECTOR_CLASSES),
        "backbone": {"name": spec.name, "revision": spec.revision},
        "input_size": settings.input_size,
        "hidden_size": int(tokens.shape[-1]),
        "width": settings.width,
        "nms_iou": settings.nms_iou,
        "thresholds": {name: float(validation.get(name, {}).get("threshold", 0.5)) for name in DETECTOR_CLASSES},
        "match_iou": _MATCH_IOU,
        "train_frames": int(len(train_rows)),
        "validation_frames": int(len(validation_rows)),
        "validation": validation,
        "validation_by_source": by_source,
        "seed": seed,
    }
    FoodDetector.save(head, metadata, artifact_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(f"{json.dumps(metadata, indent=2, sort_keys=True)}\n", encoding="utf-8")
    return artifact_path
