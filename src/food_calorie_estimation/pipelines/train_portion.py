from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from food_calorie_estimation.config import DataConfig, ExperimentConfig, ModelConfig, PortionModelSettings
from food_calorie_estimation.data.energy_density import EnergyDensitySnapshot, load_energy_density_snapshot
from food_calorie_estimation.data.isolation import SplitPlan, split_plan
from food_calorie_estimation.pipelines.extract_features import (
    BOX_COLUMNS,
    COIN_COLUMNS,
    backbone_spec,
    load_feature_store,
    load_labelled_observations,
    load_recognition_observations,
    portion_settings,
)
from food_calorie_estimation.pipelines.train_vision import _records
from food_calorie_estimation.portion_model import (
    MODES,
    ClassifierRows,
    FitDiagnostics,
    Hyperparameters,
    PortionModel,
    fit_mode,
    group_folds,
)
from food_calorie_estimation.vision.calibration import classification_metrics
from food_calorie_estimation.vision.classifier import softmax
from food_calorie_estimation.vision.geometry import (
    COIN_DIAMETER_MM,
    SCALED_FEATURES,
    UNSCALED_FEATURES,
    scaled_geometry,
    unscaled_geometry,
)


@dataclass(frozen=True)
class RecognitionRows:
    """Food items with a class and a box but no measured mass; they train the classifier only."""

    observations: pd.DataFrame
    targets: np.ndarray
    groups: np.ndarray
    sources: np.ndarray
    embeddings: dict[str, np.ndarray]
    usable: dict[str, np.ndarray]

    def split(self, name: str) -> np.ndarray:
        mask: np.ndarray = self.observations.recognition_split.eq(name).to_numpy()
        return mask

    def rows(self, mode: str, chosen: np.ndarray) -> np.ndarray:
        usable = self.usable.get(mode, np.zeros(len(self.targets), dtype=bool))
        return np.flatnonzero(chosen & usable)


@dataclass(frozen=True)
class PortionDataset:
    """Labelled food items with per-mode embeddings, geometry and usability masks."""

    observations: pd.DataFrame
    labels: tuple[str, ...]
    targets: np.ndarray
    log_mass: np.ndarray
    groups: np.ndarray
    sources: np.ndarray
    units: np.ndarray
    embeddings: dict[str, np.ndarray]
    geometry: dict[str, np.ndarray]
    usable: dict[str, np.ndarray]
    recognition: RecognitionRows | None = None

    def split(self, name: str) -> np.ndarray:
        mask: np.ndarray = self.observations.split.eq(name).to_numpy()
        return mask


def hyperparameters(settings: PortionModelSettings) -> Hyperparameters:
    return Hyperparameters(
        settings.classifier_inverse_regularization,
        settings.geometry_penalty,
        settings.class_penalty,
        settings.embedding_penalty,
        settings.cross_validation_folds,
        settings.class_residual_prior_groups,
    )


def configured_densities(data_config: DataConfig, settings: PortionModelSettings) -> EnergyDensitySnapshot:
    return load_energy_density_snapshot(
        data_config.energy_density_path, settings.energy_density_cv, settings.approximate_energy_density_cv
    )


def load_portion_dataset(
    data_config: DataConfig, model_config: ModelConfig, snapshot: EnergyDensitySnapshot | None = None
) -> PortionDataset:
    """Join processed observations with cached embeddings and derive geometry features."""

    settings = portion_settings(model_config)
    snapshot = snapshot or configured_densities(data_config, settings)
    observations = load_labelled_observations(data_config, snapshot)
    extra = load_recognition_observations(data_config, snapshot)
    spec = backbone_spec(settings.backbone)
    store = load_feature_store(settings.features_path, spec)
    combined = pd.concat([observations, extra], ignore_index=True) if len(extra) else observations
    store.validate(combined, spec)
    crops = store.crops_for(observations.sample_id)
    food_boxes = observations[BOX_COLUMNS].to_numpy(dtype=float)
    scaled = scaled_geometry(food_boxes, observations[COIN_COLUMNS].to_numpy(dtype=float))
    has_scale = np.isfinite(scaled).all(axis=1)
    # A whole frame cannot tell two foods apart, so the image mode covers single-item frames only.
    single_item = observations.n_food_objects.eq(1).to_numpy()
    labels = tuple(sorted(set(observations.food_class) | set(extra.food_class)))
    label_index = {label: index for index, label in enumerate(labels)}
    recognition: RecognitionRows | None = None
    if len(extra):
        extra = extra.reset_index(drop=True)
        extra_single = extra.n_food_objects.eq(1).to_numpy()
        recognition = RecognitionRows(
            observations=extra,
            targets=extra.food_class.map(label_index).to_numpy(dtype=int),
            groups=extra.group_id.to_numpy().astype(str),
            sources=extra.source_dataset.to_numpy().astype(str),
            embeddings={
                "box": store.crops_for(extra.sample_id),
                "image": store.images_for(extra.image_path, extra_single),
            },
            usable={"box": np.ones(len(extra), dtype=bool), "image": extra_single},
        )
    return PortionDataset(
        observations=observations,
        labels=labels,
        targets=observations.food_class.map(label_index).to_numpy(dtype=int),
        log_mass=np.log(observations.portion_mass_g.to_numpy(dtype=float)),
        groups=observations.group_id.to_numpy().astype(str),
        sources=observations.source_dataset.to_numpy().astype(str),
        # One physical food item: all frames of a portion that show the same class.
        units=(observations.group_id.astype(str) + "/" + observations.food_class.astype(str)).to_numpy(),
        embeddings={"scaled": crops, "box": crops, "image": store.images_for(observations.image_path, single_item)},
        geometry={
            "scaled": np.where(has_scale[:, None], scaled, 0.0),
            "box": unscaled_geometry(food_boxes, observations[["image_width", "image_height"]].to_numpy(dtype=float)),
            "image": np.zeros((len(observations), 0)),
        },
        usable={
            "scaled": has_scale,
            "box": np.ones(len(observations), dtype=bool),
            "image": single_item,
        },
        recognition=recognition,
    )


def class_domains(dataset: PortionDataset, fit: np.ndarray, unweighed_source: str | None = None) -> np.ndarray:
    """Index of the data source that contributes most weighed rows to each class.

    A class without any weighed row is weighed by the regressor of `unweighed_source`;
    without one such classes get -1, which fitting rejects.
    """

    names = sorted(set(dataset.sources[fit].tolist()))
    counts = np.zeros((len(dataset.labels), len(names)), dtype=int)
    np.add.at(counts, (dataset.targets[fit], np.searchsorted(names, dataset.sources[fit])), 1)
    fallback = -1
    if unweighed_source is not None:
        if unweighed_source not in names:
            raise ValueError(f"unweighed_class_mass_source {unweighed_source!r} has no weighed rows; known: {names}")
        fallback = names.index(unweighed_source)
    domains: np.ndarray = np.where(counts.sum(axis=1) > 0, counts.argmax(axis=1), fallback)
    return domains


def unweighed_classes(dataset: PortionDataset, fit: np.ndarray) -> list[str]:
    """Classes known from photos only: no weighed portion is fitted."""

    weighed = np.bincount(dataset.targets[fit], minlength=len(dataset.labels)) > 0
    return [label for label, flag in zip(dataset.labels, weighed, strict=True) if not flag]


def classifier_rows(dataset: PortionDataset, mode: str, chosen: np.ndarray | None) -> ClassifierRows | None:
    """The classifier-only rows usable by `mode` among `chosen` (None when there are none)."""

    if dataset.recognition is None or chosen is None:
        return None
    recognition = dataset.recognition
    rows = recognition.rows(mode, chosen)
    if not len(rows):
        return None
    return ClassifierRows(
        recognition.embeddings[mode][rows],
        recognition.targets[rows],
        recognition.groups[rows],
        recognition.observations.image_sha256.to_numpy()[rows],
    )


def fit_portion_model(
    dataset: PortionDataset,
    fit: np.ndarray,
    hyper: Hyperparameters,
    seed: int,
    metadata: dict[str, object] | None = None,
    modes: tuple[str, ...] = MODES,
    recognition_fit: np.ndarray | None = None,
    unweighed_source: str | None = None,
    shared_mass_head: bool = False,
) -> tuple[PortionModel, dict[str, dict[str, object]]]:
    """Fit the requested modes on the `fit` rows and report cross-fitted (out-of-fold) diagnostics.

    `recognition_fit` selects classifier-only rows; they join every mode that can use them.
    Classes never weighed are weighed from the image by the regressor of `unweighed_source`,
    or by the single regressor of all sources when `shared_mass_head` is set.
    """

    fitted_modes = {}
    diagnostics: dict[str, dict[str, object]] = {}
    if shared_mass_head:
        domains = np.zeros(len(dataset.labels), dtype=int)
    else:
        domains = class_domains(dataset, fit, unweighed_source)
    if np.any(domains < 0):
        raise ValueError("MLS005: classes without weighed portions need portion_model.unweighed_class_mass_source")
    for mode in modes:
        extra = classifier_rows(dataset, mode, recognition_fit)
        model, oof = fit_mode(
            mode,
            dataset.labels,
            dataset.embeddings[mode],
            dataset.geometry[mode],
            dataset.targets,
            dataset.log_mass,
            dataset.groups,
            dataset.units,
            fit & dataset.usable[mode],
            hyper,
            seed,
            domains,
            extra,
            image_hashes=dataset.observations.image_sha256.to_numpy(),
        )
        fitted_modes[mode] = model
        targets = dataset.targets[oof.rows]
        error = oof.oof_log_mass - dataset.log_mass[oof.rows]
        diagnostics[mode] = {
            "fit_rows": int(len(oof.rows)),
            "fit_source_groups": int(len(np.unique(dataset.groups[oof.rows]))),
            "temperature": model.classifier.temperature,
            "out_of_fold_uncalibrated": classification_metrics(softmax(oof.oof_logits), targets),
            "out_of_fold_calibrated": classification_metrics(
                softmax(oof.oof_logits, model.classifier.temperature), targets
            ),
            "out_of_fold_log_mass_mae": float(np.abs(error).mean()),
            "out_of_fold_mass_median_absolute_percentage_error": float(np.median(np.abs(np.expm1(error)))),
            "residual_pool_p05_p50_p95": [float(np.quantile(model.residuals.values, q)) for q in (0.05, 0.5, 0.95)],
            "pair_residual_pool_p05_p50_p95": [
                float(np.quantile(model.pair_residuals.values, q)) for q in (0.05, 0.5, 0.95)
            ],
            "class_residual_weights": {
                label: float(weight)
                for label, weight in zip(dataset.labels, model.residuals.class_weights, strict=True)
            },
            "out_of_fold_by_source": {
                source: {
                    "rows": int(chosen.sum()),
                    "accuracy": float((oof.oof_logits[chosen].argmax(axis=1) == targets[chosen]).mean()),
                    "log_mass_mae": float(np.abs(error[chosen]).mean()),
                    "mass_median_absolute_percentage_error": float(np.median(np.abs(np.expm1(error[chosen])))),
                }
                for source in sorted(set(dataset.sources[oof.rows].tolist()))
                for chosen in [dataset.sources[oof.rows] == source]
            },
        }
        if oof.leave_class_out_log_mass is not None:
            # How well this regressor weighs a dish it never saw on a scale (classes held out as wholes).
            diagnostics[mode]["leave_class_out_by_source"] = _leave_class_out_summary(dataset, oof)
        if extra is not None and oof.extra_oof_logits is not None and dataset.recognition is not None:
            assert recognition_fit is not None
            extra_sources = dataset.recognition.sources[dataset.recognition.rows(mode, recognition_fit)]
            correct = oof.extra_oof_logits.argmax(axis=1) == extra.targets
            diagnostics[mode]["classifier_only_rows"] = int(len(extra.targets))
            diagnostics[mode]["out_of_fold_classifier_only_by_source"] = {
                source: {"rows": int(chosen.sum()), "accuracy": float(correct[chosen].mean())}
                for source in sorted(set(extra_sources.tolist()))
                for chosen in [extra_sources == source]
            }
    return PortionModel(dataset.labels, fitted_modes, dict(metadata or {})), diagnostics


def _leave_class_out_summary(dataset: PortionDataset, oof: FitDiagnostics) -> dict[str, dict[str, float]]:
    """Mass error per source when the row's class was held out of the regressor, next to the usual error."""

    assert oof.leave_class_out_log_mass is not None
    sources = dataset.sources[oof.rows]
    grams = np.exp(dataset.log_mass[oof.rows])
    unseen = np.exp(oof.leave_class_out_log_mass)
    seen = np.exp(oof.oof_log_mass)
    summary: dict[str, dict[str, float]] = {}
    for source in sorted(set(sources.tolist())):
        chosen = sources == source
        summary[source] = {
            "rows": int(chosen.sum()),
            "classes": int(len(np.unique(dataset.targets[oof.rows][chosen]))),
            "mass_mae_g": float(np.abs(unseen[chosen] - grams[chosen]).mean()),
            "seen_class_mass_mae_g": float(np.abs(seen[chosen] - grams[chosen]).mean()),
            "mass_median_absolute_percentage_error": float(np.median(np.abs(unseen[chosen] / grams[chosen] - 1))),
        }
    return summary


def dataset_splits(dataset: PortionDataset, settings: PortionModelSettings) -> SplitPlan:
    recognition = dataset.recognition.observations if dataset.recognition is not None else None
    return split_plan(dataset.observations, recognition, settings.fit_splits)


def outer_assignments(plan: SplitPlan, folds: int, seed: int, all_data: bool = False) -> np.ndarray:
    pool = np.ones(plan.weighed, dtype=bool) if all_data else plan.fitted
    assignment = np.full(plan.weighed, -1, dtype=int)
    groups = plan.rows.group_id.to_numpy()[: plan.weighed][pool]
    if len(np.unique(groups)) < folds:
        raise ValueError("MLS005: fewer independent groups than requested folds")
    labels = plan.rows.food_class.to_numpy()[: plan.weighed][pool]
    strata = None if all_data else np.unique(labels, return_inverse=True)[1]
    assignment[pool] = group_folds(groups, folds, seed + 1, strata)
    return assignment


def audit_splits(data: DataConfig, settings: PortionModelSettings, seed: int) -> dict[str, object]:
    observations = load_labelled_observations(data)
    extra = load_recognition_observations(data)
    plan = split_plan(observations, extra, settings.fit_splits)
    assignments = outer_assignments(plan, settings.cross_validation_folds, seed)
    folds = []
    for i in range(settings.cross_validation_folds):
        fit, held, recognition = plan.fold(assignments, i)
        folds.append(
            {
                "fold": i,
                "fit_rows": int(fit.sum()),
                "held_out_rows": int(held.sum()),
                "excluded_rows": int((plan.fitted & ~fit & ~held).sum()),
                "recognition_fit_rows": int(recognition.sum()) if recognition is not None else 0,
                "lost_weighed_classes": sorted(
                    set(observations.food_class[plan.fitted]) - set(observations.food_class[fit])
                ),
            }
        )
    return {**plan.audit(), "split_fingerprint": plan.fingerprint(), "development_folds": folds}


def train_portion(
    data_config: DataConfig,
    model_config: ModelConfig,
    experiment: ExperimentConfig,
    artifact_path: Path,
    probability_path: Path,
    metrics_path: Path,
) -> None:
    """Fit on the configured splits with cross-fitted calibration and freeze the artifact."""

    settings = portion_settings(model_config)
    snapshot = configured_densities(data_config, settings)
    dataset = load_portion_dataset(data_config, model_config, snapshot)
    plan = dataset_splits(dataset, settings)
    recognition_sources = (
        sorted(set(dataset.recognition.sources[plan.recognition_fit].tolist()))
        if dataset.recognition is not None and plan.recognition_fit is not None
        else []
    )
    metadata: dict[str, object] = {
        "model_version": settings.version,
        "split_protocol_version": 1,
        "split_protocol": "grouped_with_image_exclusion",
        "split_fingerprint": plan.fingerprint(),
        "split_audit": plan.audit(),
        "backbone": settings.backbone.model_dump(),
        "hyperparameters": settings.model_dump(mode="json", exclude={"version", "backbone", "features_path"}),
        "energy_density_schema_version": 1,
        "energy_density_version": snapshot.version,
        "energy_density_fingerprint": snapshot.fingerprint(dataset.labels),
        "energy_density_kcal_per_100g": dict(snapshot.kcal_per_100g),
        "energy_density_cv_by_class": dict(snapshot.cv_by_class),
        "approximate_energy_density_classes": sorted(snapshot.approximate_classes.intersection(dataset.labels)),
        "coin_diameter_mm": COIN_DIAMETER_MM,
        "geometry_features": {"scaled": list(SCALED_FEATURES), "box": list(UNSCALED_FEATURES), "image": []},
        "fitted_splits": list(settings.fit_splits),
        "calibration": "group-wise cross-fitting inside the fitted splits (temperature and residual pools)",
        "seed": experiment.seed,
        "source_dataset": data_config.dataset_name,
        "source_datasets": sorted(set(dataset.sources.tolist())),
        "classifier_only_source_datasets": recognition_sources,
        # Weighed from the image by the regressor of `unweighed_mass_source`, with leave-class-out spread.
        "unweighed_mass_classes": unweighed_classes(dataset, plan.fitted),
        "unweighed_mass_source": settings.unweighed_class_mass_source if settings.mass_heads == "per_source" else None,
        "mass_heads": settings.mass_heads,
    }
    model, diagnostics = fit_portion_model(
        dataset,
        plan.fitted,
        hyperparameters(settings),
        experiment.seed,
        metadata,
        recognition_fit=plan.recognition_fit,
        unweighed_source=settings.unweighed_class_mass_source,
        shared_mass_head=settings.mass_heads == "shared",
    )
    model.save(artifact_path.with_suffix(".npz"), artifact_path)

    # Export crop-classifier probabilities in the baseline's schema so compare-models can reuse them.
    # Only the primary source is exported: the baseline pipelines know no other data.
    primary = dataset.sources == data_config.dataset_name
    box = model.modes["box"]
    logits = box.classifier.logits(dataset.embeddings["box"][primary])
    raw = np.column_stack([softmax(logits), np.zeros(len(logits))])
    calibrated = np.column_stack([softmax(logits, box.classifier.temperature), np.zeros(len(logits))])
    padded_logits = np.column_stack([logits, np.full(len(logits), -np.inf)])
    records = _records(
        dataset.observations.loc[primary],
        padded_logits,
        raw,
        calibrated,
        (*model.labels, "other_or_unknown"),
        settings.version,
    )
    probability_path.parent.mkdir(parents=True, exist_ok=True)
    records.to_parquet(probability_path, index=False)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps({"model_version": settings.version, "modes": diagnostics}, indent=2, sort_keys=True),
        encoding="utf-8",
    )
