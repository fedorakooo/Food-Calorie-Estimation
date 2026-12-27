from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from food_calorie_estimation.config import DataConfig, ExperimentConfig
from food_calorie_estimation.data.energy_density import energy_density_from_metadata, validate_observations
from food_calorie_estimation.pipelines.compare_models import _cluster_bootstrap
from food_calorie_estimation.pipelines.predict_portion import _backbone_spec, infer_items
from food_calorie_estimation.pipelines.train_detector import detection_frames, match_detections
from food_calorie_estimation.portion_model import PortionModel
from food_calorie_estimation.portion_simulation import DensityCv, simulate_portion_calories
from food_calorie_estimation.vision.detector import FoodDetector, box_iou
from food_calorie_estimation.vision.embeddings import Box, FrozenBackbone, load_rgb

_BOX_COLUMNS = ["bbox_xmin", "bbox_ymin", "bbox_xmax", "bbox_ymax"]
_COIN_COLUMNS = ["coin_xmin", "coin_ymin", "coin_xmax", "coin_ymax"]
_MATCH_IOU = 0.5
_ITEM_COLUMNS = [
    "image_path",
    "source_dataset",
    "detection_score",
    "matched",
    "iou",
    "predicted_class",
    "predicted_mass",
    "predicted_calories",
    "sample_id",
    "truth_class",
    "truth_split",
    "truth_mass",
    "truth_calories",
]


def _as_box(values: np.ndarray) -> Box:
    return float(values[0]), float(values[1]), float(values[2]), float(values[3])


def _simulate_items(
    model: PortionModel,
    extractor: FrozenBackbone,
    image: Any,
    boxes: list[Box],
    coin: Box | None,
    energy_density: dict[str, float],
    density_cv: DensityCv,
    experiment: ExperimentConfig,
    key: str,
) -> dict[str, np.ndarray]:
    mode, probabilities, log_mass = infer_items(model, extractor, image, boxes, coin)
    simulation = simulate_portion_calories(
        probabilities,
        model.labels,
        energy_density,
        log_mass,
        model.modes[mode].residuals,
        density_cv,
        experiment.n_simulations,
        experiment.seed,
        tuple(f"{key}:{index}" for index in range(len(boxes))),
    )
    return {
        "top": probabilities.argmax(axis=1),
        "mass": np.exp(log_mass),
        "calories": simulation.calories_kcal,
        "mass_draws": simulation.mass_g,
    }


def _error_summary(
    predicted: np.ndarray, actual: np.ndarray, groups: np.ndarray | None = None, seed: int = 0
) -> dict[str, object]:
    """Absolute and relative error of a quantity; zero-valued truths are left out of the relative error."""

    if not len(actual):
        return {"n": 0}
    error = predicted - actual
    positive = actual > 0
    summary: dict[str, object] = {
        "n": int(len(actual)),
        "mae": float(np.abs(error).mean()),
        "mean_error": float(error.mean()),
        "mean_actual": float(actual.mean()),
        "median_absolute_percentage_error": (
            float(np.median(np.abs(error[positive]) / actual[positive])) if positive.any() else None
        ),
    }
    if groups is not None and len(set(groups.tolist())) > 1:
        interval = _cluster_bootstrap(groups, seed, lambda rows: float(np.abs(error[rows]).mean()))
        summary["mae_bootstrap_95_ci"] = interval
    return summary


def _detection_summary(frames: pd.DataFrame) -> dict[str, object]:
    detected, truth, matched = int(frames.n_detected.sum()), int(frames.n_truth.sum()), int(frames.n_matched.sum())
    precision, recall = matched / max(detected, 1), matched / max(truth, 1)
    return {
        "frames": int(len(frames)),
        "food_items": truth,
        "detections": detected,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "exact_count_share": float((frames.n_detected == frames.n_truth).mean()),
        "nothing_detected_share": float((frames.n_detected == 0).mean()),
    }


def _totals_summary(frames: pd.DataFrame, interval_level: float, seed: int) -> dict[str, object]:
    """Whole-photo totals on frames whose every annotated item is a weighed test portion with calories."""

    if frames.empty:
        return {"frames": 0}
    groups = frames.group_id.to_numpy().astype(str)
    actual = frames.truth_calories.to_numpy(dtype=float)
    covered = (actual >= frames.calories_lower) & (actual <= frames.calories_upper)
    return {
        "frames": int(len(frames)),
        "portions": int(len(set(groups.tolist()))),
        "interval_level": interval_level,
        "mass_g": _error_summary(
            frames.predicted_mass.to_numpy(float), frames.truth_mass.to_numpy(float), groups, seed
        ),
        "calories_kcal": {
            **_error_summary(frames.predicted_calories.to_numpy(float), actual, groups, seed + 1),
            "interval_coverage": float(covered.mean()),
        },
        "annotated_boxes": {
            "mass_g": _error_summary(frames.oracle_mass.to_numpy(float), frames.truth_mass.to_numpy(float)),
            "calories_kcal": _error_summary(frames.oracle_calories.to_numpy(float), actual),
        },
    }


def summarize_photo_evaluation(
    frames: pd.DataFrame, items: pd.DataFrame, interval_level: float, seed: int
) -> dict[str, dict[str, object]]:
    metrics: dict[str, dict[str, object]] = {}
    for source, table in frames.groupby("source_dataset"):
        rows = items[items.source_dataset == source]
        scored = rows[rows.matched & (rows.truth_split == "test") & rows.truth_mass.notna()]
        with_calories = scored[scored.truth_calories.notna()]
        coins_truth, coins_found = int(table.coin_truth.sum()), int(table.coin_detected.sum())
        totals = table[table.totals_eligible]
        metrics[str(source)] = {
            "detection": _detection_summary(table),
            "detection_single_item_frames": _detection_summary(table[table.n_truth == 1]),
            "detection_multi_item_frames": _detection_summary(table[table.n_truth > 1]),
            "mean_matched_iou": float(rows.loc[rows.matched, "iou"].mean()) if rows.matched.any() else None,
            "coin": {
                "annotated": coins_truth,
                "detected": coins_found,
                "recall": int(table.coin_matched.sum()) / max(coins_truth, 1),
                "precision": int(table.coin_matched.sum()) / max(coins_found, 1),
            },
            "detected_test_items": {
                "n": int(len(scored)),
                "accuracy": float((scored.predicted_class == scored.truth_class).mean()) if len(scored) else None,
                "mass_g": _error_summary(scored.predicted_mass.to_numpy(float), scored.truth_mass.to_numpy(float)),
                "calories_kcal": _error_summary(
                    with_calories.predicted_calories.to_numpy(float), with_calories.truth_calories.to_numpy(float)
                ),
            },
            "photo_totals": _totals_summary(totals, interval_level, seed),
            "photo_totals_single_item_frames": _totals_summary(totals[totals.n_truth == 1], interval_level, seed),
            "photo_totals_multi_item_frames": _totals_summary(totals[totals.n_truth > 1], interval_level, seed),
        }
    return metrics


def evaluate_photo(
    data_config: DataConfig,
    experiment: ExperimentConfig,
    portion_artifact: Path,
    detector_artifact: Path,
    predictions_path: Path,
    output_path: Path,
    max_frames: int | None = None,
    backbone: FrozenBackbone | None = None,
) -> None:
    """Score the whole photo pipeline (detector, classifier, mass, calories) on frames the detector never saw.

    Held-out frames are those showing at least one test portion. Detection is scored on all
    of them; class, mass and calories on detected test items; photo totals only on frames
    whose every annotated item is a weighed test portion.
    """

    model = PortionModel.load(portion_artifact)
    snapshot = energy_density_from_metadata(model.metadata)
    energy_density = dict(snapshot.kcal_per_100g)
    density_cv = snapshot.cv_by_class
    held_out = detection_frames(data_config)
    held_out = held_out[held_out.split == "test"].reset_index(drop=True)
    if held_out.empty:
        raise ValueError("no held-out frames: processed observations need a test split")
    if max_frames is not None and len(held_out) > max_frames:
        chosen = np.random.default_rng(experiment.seed).choice(len(held_out), max_frames, replace=False)
        held_out = held_out.iloc[np.sort(chosen)].reset_index(drop=True)
    tables = [pd.read_parquet(data_config.processed_path)]
    if data_config.fpb is not None:
        tables.append(pd.read_parquet(data_config.fpb.processed_path))
    for table in tables:
        validate_observations(table, snapshot)
    extractor = backbone or FrozenBackbone(_backbone_spec(model.metadata))
    detector = FoodDetector.load(detector_artifact, extractor)
    observations = {str(path): rows for path, rows in pd.concat(tables, ignore_index=True).groupby("image_path")}

    frame_records: list[dict[str, object]] = []
    item_records: list[dict[str, object]] = []
    for position, frame in enumerate(held_out.itertuples()):
        path = str(frame.image_path)
        truth = observations[path]
        truth_boxes = truth[_BOX_COLUMNS].to_numpy(dtype=float)
        truth_coin = truth[_COIN_COLUMNS].iloc[0].to_numpy(dtype=float)
        has_coin = bool(np.all(np.isfinite(truth_coin)))
        image = load_rgb(path)
        detections = detector.detect(image)
        foods = [item for item in detections if item.label == "food"]
        coin = next((item.box for item in detections if item.label == "coin"), None)
        boxes = np.array([item.box for item in foods], dtype=float).reshape(-1, 4)
        scores = np.array([item.score for item in foods], dtype=float)
        matches = match_detections(boxes, scores, truth_boxes)
        overlap = box_iou(boxes, truth_boxes)
        record: dict[str, object] = {
            "image_path": path,
            "source_dataset": frame.source_dataset,
            "group_id": str(truth.group_id.iloc[0]),
            "n_truth": len(truth),
            "n_detected": len(foods),
            "n_matched": int((matches >= 0).sum()),
            "coin_truth": has_coin,
            "coin_detected": coin is not None,
            "coin_matched": bool(
                has_coin and coin is not None and box_iou(np.array([coin]), truth_coin[None, :])[0, 0] >= _MATCH_IOU
            ),
            "totals_eligible": bool(
                frame.pure_split and truth.has_portion_label.all() and truth.calories_kcal.notna().all()
            ),
            "truth_mass": float(truth.portion_mass_g.sum()),
            "truth_calories": float(truth.calories_kcal.sum()),
            "predicted_mass": 0.0,
            "predicted_calories": 0.0,
            "calories_lower": 0.0,
            "calories_upper": 0.0,
            "oracle_mass": float("nan"),
            "oracle_calories": float("nan"),
        }
        if foods:
            result = _simulate_items(
                model,
                extractor,
                image,
                [item.box for item in foods],
                coin,
                energy_density,
                density_cv,
                experiment,
                path,
            )
            total = result["calories"].sum(axis=0)
            alpha = (1 - experiment.interval_level) / 2
            record.update(
                predicted_mass=float(result["mass"].sum()),
                predicted_calories=float(total.mean()),
                calories_lower=float(np.quantile(total, alpha)),
                calories_upper=float(np.quantile(total, 1 - alpha)),
            )
            for index, item in enumerate(foods):
                matched = int(matches[index])
                row = truth.iloc[matched] if matched >= 0 else None
                item_records.append(
                    {
                        "image_path": path,
                        "source_dataset": frame.source_dataset,
                        "detection_score": item.score,
                        "matched": row is not None,
                        "iou": float(overlap[index, matched]) if row is not None else float("nan"),
                        "predicted_class": model.labels[int(result["top"][index])],
                        "predicted_mass": float(result["mass"][index]),
                        "predicted_calories": float(result["calories"][index].mean()),
                        "sample_id": None if row is None else str(row.sample_id),
                        "truth_class": None if row is None else str(row.food_class),
                        "truth_split": None if row is None else row.split,
                        "truth_mass": float("nan") if row is None else float(row.portion_mass_g),
                        "truth_calories": float("nan") if row is None else float(row.calories_kcal),
                    }
                )
        if record["totals_eligible"]:
            oracle = _simulate_items(
                model,
                extractor,
                image,
                [_as_box(box) for box in truth_boxes],
                _as_box(truth_coin) if has_coin else None,
                energy_density,
                density_cv,
                experiment,
                f"oracle:{path}",
            )
            record["oracle_mass"] = float(oracle["mass"].sum())
            record["oracle_calories"] = float(oracle["calories"].sum(axis=0).mean())
        frame_records.append(record)
        if (position + 1) % 100 == 0:
            print(f"evaluate-photo: {position + 1}/{len(held_out)} frames", flush=True)

    frames = pd.DataFrame(frame_records)
    items = pd.DataFrame(item_records, columns=_ITEM_COLUMNS)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    items.to_parquet(predictions_path, index=False)
    frames.to_parquet(predictions_path.with_name(f"{predictions_path.stem}-frames.parquet"), index=False)
    metrics: dict[str, object] = {
        "model_version": model.metadata.get("model_version"),
        "detector_version": detector.metadata.get("detector_version"),
        "energy_density_version": snapshot.version,
        "energy_density_fingerprint": snapshot.fingerprint(model.labels),
        "held_out_frames": "frames showing at least one test portion; none was used to train the detector",
        "match_iou": _MATCH_IOU,
        "n_simulations": experiment.n_simulations,
        "seed": experiment.seed,
        "sources": summarize_photo_evaluation(frames, items, experiment.interval_level, experiment.seed),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(f"{json.dumps(metrics, indent=2, sort_keys=True)}\n", encoding="utf-8")
