from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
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
from food_calorie_estimation.vision.fingerprints import detector_fingerprint, verify_images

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


def detector_split_fingerprint(frames: pd.DataFrame) -> str:
    assignments = sorted(
        frames[["source_dataset", "image_sha256", "split", "split_members"]].itertuples(index=False, name=None)
    )
    return hashlib.sha256(json.dumps(assignments, separators=(",", ":")).encode()).hexdigest()


def _frame_roles(table: pd.DataFrame) -> pd.Series:
    if "image_sha256" not in table or not table.image_sha256.astype(str).str.fullmatch("[0-9a-f]{64}").all():
        raise ValueError("MLC001: missing detector image identity; run make prepare-data")
    roles = pd.Series(0, index=table.index)
    for field in ("split", "recognition_split"):
        if field not in table:
            continue
        if not table[field].dropna().isin(_SPLIT_ORDER).all():
            raise ValueError(f"MLS004: invalid {field}; run make prepare-data")
        for priority, role in enumerate(reversed(_SPLIT_ORDER), start=1):
            roles.loc[table[field].eq(role) & roles.lt(priority)] = priority
    return roles


def detection_frames(data_config: DataConfig) -> pd.DataFrame:
    """Assign detector frames by the most protected object, including unweighed objects."""

    tables = [pd.read_parquet(data_config.processed_path)]
    if data_config.fpb is not None:
        tables.append(pd.read_parquet(data_config.fpb.processed_path))
    priorities = []
    for table in tables:
        table["_priority"] = _frame_roles(table)
        priorities.append(table.groupby("image_sha256")["_priority"].max())
    if data_config.food101 is not None:
        external = pd.read_parquet(data_config.food101.processed_path, columns=["image_sha256", "recognition_split"])
        priorities.append(_frame_roles(external).groupby(external.image_sha256).max())
    protected = pd.concat(priorities).groupby(level=0).max()
    rows: list[dict[str, object]] = []
    for table in tables:
        if table.image_path.isna().any():
            raise ValueError("MLC001: missing detector image path; run make prepare-data")
        identity = ["sample_id", "group_id", "split"]
        if "recognition_split" in table:
            identity.append("recognition_split")
        table["_member"] = list(table[identity].fillna("").itertuples(index=False, name=None))
        for image_path, items in table.groupby("image_path", sort=True):
            digest = items.image_sha256.iloc[0]
            if items.image_sha256.nunique() != 1:
                raise ValueError(f"MLC001: inconsistent image_sha256 for {image_path}; run make prepare-data")
            priority = int(items["_priority"].max())
            # Drop aliases in less protected pools rather than relabelling them as held-out.
            if not priority or priority < protected.at[digest]:
                continue
            if priority == 1 and items["_priority"].eq(0).any():
                continue
            role = _SPLIT_ORDER[-priority]
            size = np.array([items.image_width.iloc[0], items.image_height.iloc[0]] * 2, dtype=float)
            boxes = items[["bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"]].to_numpy(dtype=float) / size
            if not np.all(np.isfinite(boxes)) or np.any(boxes[:, 2:] <= boxes[:, :2]):
                continue
            coin = items[["coin_xmin", "coin_ymin", "coin_xmax", "coin_ymax"]].iloc[0].to_numpy(dtype=float) / size
            rows.append(
                {
                    "image_path": str(image_path),
                    "image_sha256": digest,
                    "split_members": tuple(sorted(items["_member"])),
                    "source_dataset": str(items.source_dataset.iloc[0]),
                    "split": role,
                    "pure_split": bool(items.split.notna().all() and items.split.eq(role).all()),
                    "n_items": len(items),
                    "aspect": float(size[0] / size[1]),
                    "food_boxes": boxes.round(6).tolist(),
                    "coin_box": coin.round(6).tolist() if np.all(np.isfinite(coin)) else None,
                }
            )
    if not rows:
        raise ValueError("MLS005: no eligible detector frames; check boxes and split assignments")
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


def _publish_index(path: Path, key: dict[str, Any], fingerprints: list[str | None]) -> None:
    temporary = path.with_suffix(".partial.json")
    done = len(fingerprints) - fingerprints.count(None)
    temporary.write_text(json.dumps({**key, "done": done, "fingerprints": fingerprints}), encoding="utf-8")
    os.replace(temporary, path)


def _cached_tokens(path: Path, key: dict[str, Any]) -> tuple[np.ndarray, list[str | None]]:
    try:
        index = json.loads(_index_path(path).read_text(encoding="utf-8"))
        if not isinstance(index, dict) or any(index.get(k) != v for k, v in key.items()):
            raise ValueError("incompatible schema, backbone, input size or frame order")
        n = len(key["frames"])
        fingerprints = index["fingerprints"]
        if (
            not isinstance(fingerprints, list)
            or len(fingerprints) != n
            or any(
                v is not None and (not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v)) for v in fingerprints
            )
            or type(index["done"]) is not int
            or index["done"] != n - fingerprints.count(None)
        ):
            raise ValueError("invalid checkpoint")
        tokens = np.load(path, mmap_mode="r")
        if (
            not isinstance(tokens, np.memmap)
            or tokens.ndim != 4
            or tokens.shape[0] != n
            or tokens.shape[1] != tokens.shape[2]
            or min(tokens.shape) < 1
            or list(tokens.shape) != index["shape"]
            or tokens.dtype != np.float16
        ):
            raise ValueError("invalid token shape or dtype")
        for start in range(0, n, 16):
            block = tokens[start : start + 16]
            valid = np.isfinite(block).all(axis=(1, 2, 3))
            if any(not ok and fingerprints[start + i] is not None for i, ok in enumerate(valid)):
                raise ValueError("nonfinite tokens")
        return tokens, fingerprints
    except (OSError, ValueError, KeyError, EOFError, OverflowError) as error:
        raise ValueError(f"MLC005: {path}: {error}; use --rebuild-cache") from error


def extract_detector_tokens(
    frames: pd.DataFrame,
    tokens_path: Path,
    spec: BackboneSpec,
    input_size: int,
    backbone: FrozenBackbone | None = None,
    batch_size: int = 4,
    checkpoint_frames: int = 200,
    *,
    rebuild_cache: bool = False,
) -> np.ndarray:
    """Resume token extraction, invalidating changed frames before writing their rows."""

    if (
        frames.empty
        or not {"image_path", "image_sha256"}.issubset(frames.columns)
        or frames.image_path.duplicated().any()
    ):
        raise ValueError("MLC001: expected unique frames with image_sha256; run make prepare-data")
    if min(checkpoint_frames, batch_size) < 1:
        raise ValueError("checkpoint_frames and batch_size must be positive")
    index_path = _index_path(tokens_path)
    tokens_path.parent.mkdir(parents=True, exist_ok=True)
    if rebuild_cache:
        with TemporaryDirectory(dir=tokens_path.parent) as directory:
            staged = Path(directory) / tokens_path.name
            extract_detector_tokens(frames, staged, spec, input_size, backbone, batch_size, checkpoint_frames)
            # If promotion is interrupted, a missing index prevents reusing mismatched rows.
            index_path.unlink(missing_ok=True)
            os.replace(staged, tokens_path)
            os.replace(_index_path(staged), index_path)
        return np.load(tokens_path, mmap_mode="r")

    verify_images(frames)
    paths = frames.image_path.tolist()
    key: dict[str, Any] = {
        "schema_version": 2,
        "backbone": f"{spec.name}@{spec.revision}",
        "input_size": input_size,
        "frames": paths,
        "dtype": "float16",
    }
    expected = [detector_fingerprint(digest, spec, input_size) for digest in frames.image_sha256]
    existing = index_path.exists() or tokens_path.exists()
    fingerprints: list[str | None] = [None] * len(paths)
    if existing:
        cached, fingerprints = _cached_tokens(tokens_path, key)
        if fingerprints == expected:
            return cached
    extractor = backbone or FrozenBackbone(spec)
    grid = input_size // extractor.patch_size
    shape = (len(paths), grid, grid, extractor.hidden_size)
    if existing and cached.shape != shape:
        raise ValueError(f"MLC005: {tokens_path}: backbone shape mismatch; use --rebuild-cache")
    key["shape"] = shape
    pending = [i for i, fp in enumerate(expected) if fp != fingerprints[i]]
    for i in pending:
        fingerprints[i] = None
    tokens = np.lib.format.open_memmap(tokens_path, mode="r+" if existing else "w+", dtype=np.float16, shape=shape)
    _publish_index(index_path, key, fingerprints)
    for offset in range(0, len(pending), checkpoint_frames):
        chunk = pending[offset : offset + checkpoint_frames]
        for start in range(0, len(chunk), batch_size):
            rows = chunk[start : start + batch_size]
            batch = [letterbox(load_reduced_rgb(paths[i], input_size), input_size) for i in rows]
            values = extractor.patch_tokens(batch).astype(np.float16)
            if values.shape != (len(rows), *shape[1:]) or not np.isfinite(values).all():
                raise ValueError("MLC005: invalid backbone patch tokens")
            tokens[rows] = values
        tokens.flush()
        for i in chunk:
            fingerprints[i] = expected[i]
        _publish_index(index_path, key, fingerprints)
        print(f"detector tokens: {len(paths)-fingerprints.count(None)}/{len(paths)} frames", flush=True)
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
    *,
    rebuild_cache: bool = False,
) -> Path:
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
    if not selected.split.eq("train").any():
        raise ValueError("MLS005: no training frames remain; check detector split assignments")
    test_hashes = set(frames.loc[frames.split.eq("test"), "image_sha256"])
    shared = test_hashes.intersection(selected.image_sha256)
    if shared or selected.groupby("image_sha256").split.nunique().gt(1).any():
        raise ValueError("MLS003: detector frame overlap; check training and validation selection")
    tokens = extract_detector_tokens(
        selected, settings.tokens_path, spec, settings.input_size, backbone, rebuild_cache=rebuild_cache
    )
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
        "split_protocol_version": 1,
        "split_protocol": "grouped_with_image_exclusion",
        "split_fingerprint": detector_split_fingerprint(frames),
        "split_audit": {
            "shared_fit_test_images": len(shared),
            "eligible_frames": {name: int(frames.split.eq(name).sum()) for name in _SPLIT_ORDER},
        },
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
