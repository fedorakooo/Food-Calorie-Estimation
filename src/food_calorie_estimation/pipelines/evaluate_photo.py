from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from food_calorie_estimation.config import DataConfig, ExperimentConfig
from food_calorie_estimation.data.energy_density import energy_density_from_metadata, validate_observations
from food_calorie_estimation.data.isolation import protocol_status, split_plan
from food_calorie_estimation.pipelines.compare_models import _cluster_bootstrap
from food_calorie_estimation.pipelines.extract_features import load_labelled_observations, load_recognition_observations
from food_calorie_estimation.pipelines.portion_inference import (
    artifact_backbone,
    image_digest,
    infer_items,
    resolve_detections,
    sample_interval,
    simulate_items,
)
from food_calorie_estimation.pipelines.train_detector import (
    detection_frames,
    detector_split_fingerprint,
    match_detections,
)
from food_calorie_estimation.portion_model import PortionModel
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
        "exact_count_share": float((frames.n_detected == frames.n_truth).mean()) if len(frames) else None,
        "nothing_detected_share": float((frames.n_detected == 0).mean()) if len(frames) else None,
    }


def _totals_summary(frames: pd.DataFrame, interval_level: float, seed: int) -> dict[str, object]:
    groups = frames.group_id.to_numpy().astype(str)
    eligible = frames[frames.totals_eligible]
    complete = eligible[eligible.calorie_status == "complete"]
    actual = complete.truth_calories.to_numpy(dtype=float)
    covered = (actual >= complete.calories_lower) & (actual <= complete.calories_upper)
    oracle = eligible[eligible.oracle_status == "complete"]
    diagnostic = eligible[eligible.fallback_used | (eligible.calorie_status == "complete")]
    return {
        "frames": int(len(frames)),
        "portions": int(len(set(groups.tolist()))),
        "interval_level": interval_level,
        "mass_g": _error_summary(
            frames.predicted_mass.to_numpy(float), frames.truth_mass.to_numpy(float), groups, seed
        ),
        "calorie_availability": {
            "eligible_frames": len(eligible),
            "complete_frames": len(complete),
            "partial_frames": int((eligible.calorie_status == "partial").sum()),
            "unavailable_frames": int((eligible.calorie_status == "unavailable").sum()),
            "complete_share": len(complete) / len(eligible) if len(eligible) else None,
        },
        "calories_kcal": {
            **_error_summary(
                complete.predicted_calories.to_numpy(float), actual, complete.group_id.to_numpy().astype(str), seed + 1
            ),
            "interval_coverage": float(covered.mean()) if len(complete) else None,
        },
        "annotated_boxes": {
            "mass_g": _error_summary(frames.oracle_mass.to_numpy(float), frames.truth_mass.to_numpy(float)),
            "calories_kcal": _error_summary(
                oracle.oracle_calories.to_numpy(float), oracle.truth_calories.to_numpy(float)
            ),
        },
        "zero_on_miss": {
            "mass_g": _error_summary(
                frames.predicted_mass.mask(frames.fallback_used, 0).to_numpy(float), frames.truth_mass.to_numpy(float)
            ),
            "calories_kcal": _error_summary(
                diagnostic.predicted_calories.mask(diagnostic.fallback_used, 0).to_numpy(float),
                diagnostic.truth_calories.to_numpy(float),
            ),
        },
    }


def summarize_photo_evaluation(
    frames: pd.DataFrame, items: pd.DataFrame, interval_level: float, seed: int
) -> dict[str, dict[str, object]]:
    metrics: dict[str, dict[str, object]] = {}
    for source, table in frames.groupby("source_dataset"):
        rows = items[items.source_dataset == source]
        scored = rows[rows.matched & (rows.truth_split == "test") & rows.truth_mass.notna()]
        with_calories = scored[scored.truth_calories.notna() & scored.predicted_calories.notna()]
        coins_truth, coins_found = int(table.coin_truth.sum()), int(table.coin_detected.sum())
        totals = table[table.mass_eligible]
        metrics[str(source)] = {
            "fallback_frames": int(table.fallback_used.sum()),
            "fallback_share": float(table.fallback_used.mean()),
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
    """Score detections on test frames and totals on fully weighed test frames."""

    model = PortionModel.load(portion_artifact)
    snapshot = energy_density_from_metadata(model.metadata)
    held_out = detection_frames(data_config)
    detector_fingerprint = detector_split_fingerprint(held_out)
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
    fingerprint = ""
    if "split_fingerprint" in model.metadata:
        plan = split_plan(
            load_labelled_observations(data_config),
            load_recognition_observations(data_config),
            model.metadata.get("fitted_splits", []),
        )
        fingerprint = plan.fingerprint()
    portion_status = protocol_status(model.metadata, fingerprint)
    extractor = backbone or FrozenBackbone(artifact_backbone(model.metadata))
    detector = FoodDetector.load(detector_artifact, extractor)
    detector_status = protocol_status(detector.metadata, detector_fingerprint)
    observations = {str(path): rows for path, rows in pd.concat(tables, ignore_index=True).groupby("image_path")}

    frame_records: list[dict[str, object]] = []
    item_records: list[dict[str, object]] = []
    for position, frame in enumerate(held_out.itertuples()):
        path = str(frame.image_path)
        truth = observations[path]
        truth_boxes = truth[_BOX_COLUMNS].to_numpy(dtype=float)
        truth_coin = truth[_COIN_COLUMNS].iloc[0].to_numpy(dtype=float)
        has_coin = bool(np.all(np.isfinite(truth_coin)))
        digest = image_digest([Path(path)])
        if digest != frame.image_sha256:
            raise ValueError(f"MLC001: image_sha256 mismatch for {path}; rerun prepare-data")
        image = load_rgb(path)
        detections = detector.detect(image)
        resolved_boxes, reference, confidence, fallback = resolve_detections(detections)
        mode, probabilities, log_mass = infer_items(model, extractor, image, resolved_boxes, reference)
        draws = simulate_items(
            probabilities,
            model.labels,
            snapshot,
            log_mass,
            model.modes[mode].residuals,
            experiment.n_simulations,
            experiment.seed,
            digest,
        )
        mass = np.exp(log_mass)
        total = draws.calories
        lower, upper = sample_interval(total, experiment.interval_level) if total is not None else (None, None)
        mass_eligible = bool(frame.pure_split and truth.has_portion_label.all())

        coin = next((item.box for item in detections if item.label == "coin"), None)
        boxes = np.array([] if fallback else resolved_boxes, dtype=float).reshape(-1, 4)
        scores = np.array([] if fallback else confidence, dtype=float)
        matches = match_detections(boxes, scores, truth_boxes)
        overlap = box_iou(boxes, truth_boxes)
        record: dict[str, object] = {
            "image_path": path,
            "source_dataset": frame.source_dataset,
            "group_id": str(truth.group_id.iloc[0]),
            "n_truth": len(truth),
            "n_detected": len(boxes),
            "n_matched": int((matches >= 0).sum()),
            "coin_truth": has_coin,
            "coin_detected": coin is not None,
            "coin_matched": bool(
                has_coin and coin is not None and box_iou(np.array([coin]), truth_coin[None, :])[0, 0] >= _MATCH_IOU
            ),
            "mass_eligible": mass_eligible,
            "totals_eligible": mass_eligible and bool(truth.calories_kcal.notna().all()),
            "truth_mass": float(truth.portion_mass_g.sum()),
            "truth_calories": float(truth.calories_kcal.sum()) if truth.calories_kcal.notna().all() else None,
            "inference_mode": mode,
            "fallback_used": fallback,
            "fallback_reason": "no_food_detected" if fallback else None,
            "calorie_status": draws.status,
            "items_included": draws.included,
            "items_without_calories": len(draws.items) - draws.included,
            "predicted_mass": float(mass.sum()),
            "predicted_calories": float(total.mean()) if total is not None else None,
            "calories_lower": lower,
            "calories_upper": upper,
            "oracle_mass": None,
            "oracle_calories": None,
            "oracle_status": None,
        }
        for index, score in enumerate(scores):
            simulation = draws.items[index]
            matched = int(matches[index])
            row = truth.iloc[matched] if matched >= 0 else None
            item_records.append(
                {
                    "image_path": path,
                    "source_dataset": frame.source_dataset,
                    "detection_score": float(score),
                    "matched": row is not None,
                    "iou": float(overlap[index, matched]) if row is not None else float("nan"),
                    "predicted_class": model.labels[int(probabilities[index].argmax())],
                    "predicted_mass": float(mass[index]),
                    "predicted_calories": float(simulation.calories_kcal[0].mean()) if simulation is not None else None,
                    "sample_id": None if row is None else str(row.sample_id),
                    "truth_class": None if row is None else str(row.food_class),
                    "truth_split": None if row is None else row.split,
                    "truth_mass": None if row is None or pd.isna(row.portion_mass_g) else float(row.portion_mass_g),
                    "truth_calories": None if row is None or pd.isna(row.calories_kcal) else float(row.calories_kcal),
                }
            )
        if mass_eligible:
            oracle_mode, oracle_probabilities, oracle_log_mass = infer_items(
                model,
                extractor,
                image,
                [_as_box(box) for box in truth_boxes],
                _as_box(truth_coin) if has_coin else None,
            )
            oracle = simulate_items(
                oracle_probabilities,
                model.labels,
                snapshot,
                oracle_log_mass,
                model.modes[oracle_mode].residuals,
                experiment.n_simulations,
                experiment.seed,
                digest,
            )
            record["oracle_mass"] = float(np.exp(oracle_log_mass).sum())
            record["oracle_status"] = oracle.status
            record["oracle_calories"] = float(oracle.calories.mean()) if oracle.calories is not None else None
        frame_records.append(record)
        if (position + 1) % 100 == 0:
            print(f"evaluate-photo: {position + 1}/{len(held_out)} frames", flush=True)

    frames = pd.DataFrame(frame_records)
    items = pd.DataFrame(item_records, columns=_ITEM_COLUMNS)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    items.to_parquet(predictions_path, index=False)
    frames.to_parquet(predictions_path.with_name(f"{predictions_path.stem}-frames.parquet"), index=False)
    metrics: dict[str, object] = {
        "evaluation_protocol_version": 2,
        "prediction_policy": "inference_aligned",
        "empty_detection_policy": "whole_frame",
        "unsupported_density_policy": "abstain",
        "partial_total_policy": "report_separately",
        "simulation_key_policy": "image_sha256",
        "model_version": model.metadata.get("model_version"),
        "detector_version": detector.metadata.get("detector_version"),
        "energy_density_version": snapshot.version,
        "energy_density_fingerprint": snapshot.fingerprint(model.labels),
        "held_out_frames": "frames with at least one test portion or test recognition item",
        "portion_split_status": portion_status,
        "detector_split_status": detector_status,
        "match_iou": _MATCH_IOU,
        "n_simulations": experiment.n_simulations,
        "seed": experiment.seed,
        "sources": summarize_photo_evaluation(frames, items, experiment.interval_level, experiment.seed),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(f"{json.dumps(metrics, indent=2, sort_keys=True,allow_nan=False)}\n", encoding="utf-8")
