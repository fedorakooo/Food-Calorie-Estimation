from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from food_calorie_estimation.calorie_model import (
    empirical_crps,
    fit_empirical_distributions,
    row_generator,
    simulate_mixture,
)
from food_calorie_estimation.config import DataConfig, ExperimentConfig, ModelConfig
from food_calorie_estimation.data.energy_density import (
    energy_density_from_metadata,
    validate_energy_density_compatibility,
)
from food_calorie_estimation.pipelines.compare_models import _cluster_bootstrap
from food_calorie_estimation.pipelines.extract_features import portion_settings
from food_calorie_estimation.pipelines.train_portion import (
    PortionDataset,
    configured_densities,
    fit_mask,
    fit_portion_model,
    hyperparameters,
    load_portion_dataset,
    recognition_fit_mask,
)
from food_calorie_estimation.portion_model import MODES, PortionModel, ResidualPool, group_folds, view_pairs
from food_calorie_estimation.portion_simulation import VARIANCE_COMPONENTS, DensityCv, simulate_portion_calories
from food_calorie_estimation.vision.calibration import classification_metrics
from food_calorie_estimation.vision.classifier import softmax

_CHUNK_ROWS = 256
_MASS_DRAWS = 2_000
Statistic = Callable[[np.ndarray], float]


def summarize_samples(actual: np.ndarray, samples: np.ndarray, interval_level: float) -> pd.DataFrame:
    """Reduce Monte Carlo draws to per-row point, interval and proper-score summaries."""

    alpha = (1 - interval_level) / 2
    return pd.DataFrame(
        {
            "actual": actual,
            "estimated": samples.mean(axis=1),
            "median": np.median(samples, axis=1),
            "interval_lower": np.quantile(samples, alpha, axis=1),
            "interval_upper": np.quantile(samples, 1 - alpha, axis=1),
            "crps": empirical_crps(actual, samples),
            "pit": (samples <= actual[:, None]).mean(axis=1),
        }
    )


def _statistics(frame: pd.DataFrame, interval_level: float) -> dict[str, Statistic]:
    actual = frame.actual.to_numpy()
    error = frame.estimated.to_numpy() - actual
    relative = np.where(actual > 0, np.abs(error) / np.maximum(actual, 1e-9), np.nan)
    lower, upper = frame.interval_lower.to_numpy(), frame.interval_upper.to_numpy()
    covered = (actual >= lower) & (actual <= upper)
    width = upper - lower
    score = width + (2 / (1 - interval_level)) * (np.maximum(lower - actual, 0) + np.maximum(actual - upper, 0))
    crps = frame.crps.to_numpy()
    return {
        "mae": lambda rows: float(np.abs(error[rows]).mean()),
        "median_absolute_error": lambda rows: float(np.median(np.abs(error[rows]))),
        "rmse": lambda rows: float(np.sqrt(np.mean(error[rows] ** 2))),
        "mean_error": lambda rows: float(error[rows].mean()),
        "mean_absolute_percentage_error": lambda rows: float(np.nanmean(relative[rows])),
        "median_absolute_percentage_error": lambda rows: float(np.nanmedian(relative[rows])),
        "interval_coverage": lambda rows: float(covered[rows].mean()),
        "mean_interval_width": lambda rows: float(width[rows].mean()),
        "mean_interval_score": lambda rows: float(score[rows].mean()),
        "mean_crps": lambda rows: float(crps[rows].mean()),
    }


def probabilistic_metrics(
    frame: pd.DataFrame, groups: np.ndarray, interval_level: float, seed: int, with_crps: bool = True
) -> dict[str, object]:
    """Return metrics with percentile cluster-bootstrap intervals over source groups."""

    statistics = _statistics(frame, interval_level)
    if not with_crps:
        del statistics["mean_crps"]
    everything = np.arange(len(frame))
    result: dict[str, object] = {
        "rows": int(len(frame)),
        "source_groups": int(len(np.unique(groups))),
        **{name: statistic(everything) for name, statistic in statistics.items()},
        "bootstrap_95_ci": {
            name: _cluster_bootstrap(groups, seed + offset, statistic)
            for offset, (name, statistic) in enumerate(statistics.items())
        },
    }
    if "pit" in frame:
        counts, _ = np.histogram(frame.pit.to_numpy(), bins=np.linspace(0, 1, 11))
        result["pit_histogram_counts"] = counts.tolist()
    return result


def paired_difference(first: pd.DataFrame, second: pd.DataFrame, groups: np.ndarray, seed: int) -> dict[str, object]:
    """Bootstrap the paired improvement of `first` over `second` (negative = first is better)."""

    first_error = np.abs((first.estimated - first.actual).to_numpy())
    deltas = {
        "mae": first_error - np.abs((second.estimated - second.actual).to_numpy()),
        "mean_crps": first.crps.to_numpy() - second.crps.to_numpy(),
    }
    result: dict[str, object] = {}
    for offset, (name, delta) in enumerate(deltas.items()):
        interval = _cluster_bootstrap(groups, seed + offset, lambda rows, delta=delta: float(delta[rows].mean()))
        result[name] = {"difference": float(delta.mean()), "bootstrap_95_ci": interval}
    return result


def simulate_summary(
    probabilities: np.ndarray,
    log_mass_mean: np.ndarray,
    residuals: ResidualPool,
    actual: np.ndarray,
    keys: np.ndarray,
    labels: tuple[str, ...],
    energy_density: dict[str, float],
    density_cv: DensityCv,
    experiment: ExperimentConfig,
) -> pd.DataFrame:
    """Simulate calories in bounded-memory chunks and keep per-row summaries only."""

    frames: list[pd.DataFrame] = []
    for start in range(0, len(keys), _CHUNK_ROWS):
        chunk = slice(start, start + _CHUNK_ROWS)
        simulation = simulate_portion_calories(
            probabilities[chunk],
            labels,
            energy_density,
            log_mass_mean[chunk],
            residuals,
            density_cv,
            experiment.n_simulations,
            experiment.seed,
            tuple(keys[chunk].tolist()),
        )
        frame = summarize_samples(actual[chunk], simulation.calories_kcal, experiment.interval_level)
        frame["supported_probability_mass"] = simulation.supported_probability_mass
        for index, component in enumerate(VARIANCE_COMPONENTS):
            frame[f"variance_share_{component}"] = simulation.variance_shares[:, index]
        frames.append(frame)
    summary = pd.concat(frames, ignore_index=True)
    summary.insert(0, "sample_id", keys)
    summary["predicted_class"] = np.array(labels)[probabilities.argmax(axis=1)]
    summary["predicted_mass_g"] = np.exp(log_mass_mean)
    return summary


def class_prior_summary(
    probabilities: np.ndarray,
    dataset: PortionDataset,
    rows: np.ndarray,
    fitted: np.ndarray,
    minimum_class_size: int,
    experiment: ExperimentConfig,
) -> pd.DataFrame:
    """Baseline: same classifier, but calories drawn from the fitted-split distribution of the class."""

    eligible = fitted & dataset.observations.is_eligible.to_numpy()
    distributions = fit_empirical_distributions(
        dataset.observations.calories_kcal.to_numpy(dtype=float)[eligible],
        dataset.observations.food_class.to_numpy()[eligible],
        minimum_class_size,
    )
    actual = dataset.observations.calories_kcal.to_numpy(dtype=float)[rows]
    sample_ids = dataset.observations.sample_id.to_numpy().astype(str)[rows]
    frames = [
        summarize_samples(
            actual[start : start + _CHUNK_ROWS],
            simulate_mixture(
                probabilities[start : start + _CHUNK_ROWS],
                dataset.labels,
                distributions,
                experiment.n_simulations,
                experiment.seed,
                tuple(sample_ids[start : start + _CHUNK_ROWS]),
            ),
            experiment.interval_level,
        )
        for start in range(0, len(rows), _CHUNK_ROWS)
    ]
    summary = pd.concat(frames, ignore_index=True)
    summary.insert(0, "sample_id", sample_ids)
    return summary


def mass_interval(
    probabilities: np.ndarray, log_mass_mean: np.ndarray, residuals: ResidualPool, interval_level: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the central mass interval (grams) implied by the class-aware residual pool."""

    alpha = (1 - interval_level) / 2
    lower, upper = np.empty(len(log_mass_mean)), np.empty(len(log_mass_mean))
    for row, weights in enumerate(probabilities):
        rng = row_generator(seed, row, None)
        chosen = rng.choice(len(weights), size=_MASS_DRAWS, p=weights / weights.sum())
        draws = log_mass_mean[row] + residuals.sample(rng, chosen)
        lower[row], upper[row] = np.exp(np.quantile(draws, [alpha, 1 - alpha]))
    return lower, upper


def mass_metrics(
    probabilities: np.ndarray,
    log_mass_mean: np.ndarray,
    residuals: ResidualPool,
    actual_log_mass: np.ndarray,
    groups: np.ndarray,
    interval_level: float,
    seed: int,
) -> dict[str, object]:
    lower, upper = mass_interval(probabilities, log_mass_mean, residuals, interval_level, seed)
    frame = pd.DataFrame(
        {
            "actual": np.exp(actual_log_mass),
            "estimated": np.exp(log_mass_mean),
            "interval_lower": lower,
            "interval_upper": upper,
            "crps": np.nan,
        }
    )
    return probabilistic_metrics(frame, groups, interval_level, seed, with_crps=False)


def _class_mean_mass_baseline(dataset: PortionDataset, rows: np.ndarray, fitted: np.ndarray) -> dict[str, float]:
    """Oracle-class geometric-mean mass: what a per-class portion table would predict."""

    means = pd.Series(dataset.log_mass[fitted]).groupby(dataset.targets[fitted]).mean()
    predicted = means.reindex(dataset.targets[rows]).to_numpy()
    usable = np.isfinite(predicted)
    actual, estimated = np.exp(dataset.log_mass[rows][usable]), np.exp(predicted[usable])
    return {
        "rows": int(usable.sum()),
        "mae": float(np.abs(estimated - actual).mean()),
        "median_absolute_percentage_error": float(np.median(np.abs(estimated - actual) / actual)),
    }


def _unit_positions(units: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero(units == unit) for unit in np.unique(units)]


def _aggregate(values: np.ndarray, positions: list[np.ndarray] | np.ndarray) -> np.ndarray:
    return np.array([values[index].mean(axis=0) for index in positions])


def primary_mode(dataset: PortionDataset, rows: np.ndarray) -> str:
    """Most informative mode a set of rows supports: metric scale if any row has a coin."""

    return "scaled" if (rows & dataset.usable["scaled"]).any() else "box"


def _calorie_summaries(
    model: PortionModel,
    dataset: PortionDataset,
    held_out: np.ndarray,
    energy_density: dict[str, float],
    density_cv: DensityCv,
    experiment: ExperimentConfig,
    modes: tuple[str, ...],
    primary: str = "scaled",
) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], np.ndarray]:
    """Simulate calories per frame, per random pair of frames, and per whole portion item.

    The pair, all-frames and oracle-class variants are produced for the `primary` mode.
    `common` (the third result) holds the rows scored by every box-based model; it is
    empty when no held-out row has an energy density.
    """

    eligible = dataset.observations.is_eligible.to_numpy()
    actual = dataset.observations.calories_kcal.to_numpy(dtype=float)
    sample_ids = dataset.observations.sample_id.to_numpy().astype(str)
    common = np.flatnonzero(held_out & eligible & dataset.usable[primary])
    summaries: dict[str, pd.DataFrame] = {}
    groups: dict[str, np.ndarray] = {}
    if not len(common):
        return summaries, groups, common

    def simulate(
        name: str, probabilities: np.ndarray, log_mass: np.ndarray, pool: ResidualPool, first: np.ndarray
    ) -> None:
        summaries[name] = simulate_summary(
            probabilities,
            log_mass,
            pool,
            actual[first],
            sample_ids[first],
            dataset.labels,
            energy_density,
            density_cv,
            experiment,
        )
        groups[name] = dataset.groups[first]

    for mode in modes:
        rows = common if mode != "image" else np.flatnonzero(held_out & eligible & dataset.usable["image"])
        if not len(rows):
            continue
        mode_model = model.modes[mode]
        probabilities, log_mass = mode_model.predict(mode, dataset.embeddings[mode][rows], dataset.geometry[mode][rows])
        simulate(f"portion_{mode}", probabilities, log_mass, mode_model.residuals, rows)
        if mode != primary:
            continue
        oracle = np.eye(len(dataset.labels))[dataset.targets[rows]]
        simulate(f"portion_{mode}_oracle_class", oracle, log_mass, mode_model.residuals, rows)
        pairs = view_pairs(dataset.units[rows], experiment.seed)
        if len(pairs):
            simulate(
                f"portion_{mode}_pair",
                _aggregate(probabilities, pairs),
                _aggregate(log_mass, pairs),
                mode_model.pair_residuals,
                rows[pairs[:, 0]],
            )
        items = _unit_positions(dataset.units[rows])
        simulate(
            f"portion_{mode}_all_frames",
            _aggregate(probabilities, items),
            _aggregate(log_mass, items),
            mode_model.pair_residuals,
            rows[[int(index[0]) for index in items]],
        )
    return summaries, groups, common


def _add_reported(
    summaries: dict[str, pd.DataFrame],
    groups: dict[str, np.ndarray],
    name: str,
    energy_density: dict[str, float],
    always: bool = False,
) -> float:
    """Add the subset of `name` that predict-portion would report, and return its share.

    predict-portion gives no calories when the most probable class has no energy density,
    because the remaining probability would be spread over unrelated foods. Scoring only
    the reported rows shows the accuracy a caller actually receives.
    """

    reported = summaries[name].predicted_class.isin(list(energy_density)).to_numpy()
    if reported.any() and (always or not reported.all()):
        summaries[f"{name}_reported"] = summaries[name].loc[reported].reset_index(drop=True)
        groups[f"{name}_reported"] = groups[name][reported]
    return float(reported.mean())


def _evaluate_holdout(
    model: PortionModel,
    dataset: PortionDataset,
    held_out: np.ndarray,
    fitted: np.ndarray,
    energy_density: dict[str, float],
    density_cv: DensityCv,
    minimum_class_size: int,
    experiment: ExperimentConfig,
    primary: str = "scaled",
) -> tuple[dict[str, object], pd.DataFrame]:
    seed, level = experiment.seed, experiment.interval_level
    modes = tuple(mode for mode in MODES if (held_out & dataset.usable[mode]).any())
    classification: dict[str, object] = {}
    mass: dict[str, object] = {}
    for mode in modes:
        rows = np.flatnonzero(held_out & dataset.usable[mode])
        mode_model = model.modes[mode]
        probabilities, log_mass = mode_model.predict(mode, dataset.embeddings[mode][rows], dataset.geometry[mode][rows])
        classification[mode] = {"rows": int(len(rows)), **classification_metrics(probabilities, dataset.targets[rows])}
        mass[mode] = mass_metrics(
            probabilities, log_mass, mode_model.residuals, dataset.log_mass[rows], dataset.groups[rows], level, seed
        )
        if mode == primary:
            items = _unit_positions(dataset.units[rows])
            first = np.array([int(index[0]) for index in items])
            mass[f"{mode}_all_frames"] = mass_metrics(
                _aggregate(probabilities, items),
                _aggregate(log_mass, items),
                mode_model.pair_residuals,
                dataset.log_mass[rows][first],
                dataset.groups[rows][first],
                level,
                seed,
            )
    mass["class_mean_oracle_class_baseline"] = _class_mean_mass_baseline(
        dataset, np.flatnonzero(held_out & dataset.usable[primary]), fitted
    )
    metrics: dict[str, object] = {
        "rows": int(held_out.sum()),
        "source_groups": int(len(np.unique(dataset.groups[held_out]))),
        "primary_mode": primary,
        "classification": classification,
        "mass_g": mass,
    }

    summaries, groups, common = _calorie_summaries(
        model, dataset, held_out, energy_density, density_cv, experiment, modes, primary
    )
    if not len(common):
        metrics["calories_kcal"] = None
        return metrics, pd.DataFrame()
    box_probabilities, _ = model.modes["box"].predict(
        "box", dataset.embeddings["box"][common], dataset.geometry["box"][common]
    )
    summaries = {
        "class_prior": class_prior_summary(box_probabilities, dataset, common, fitted, minimum_class_size, experiment),
        **summaries,
    }
    groups["class_prior"] = dataset.groups[common]
    metrics["calories_reported_share"] = _add_reported(summaries, groups, f"portion_{primary}", energy_density)
    calories: dict[str, object] = {
        name: probabilistic_metrics(summary, groups[name], level, seed + 100 * offset)
        for offset, (name, summary) in enumerate(summaries.items())
    }
    actual = dataset.observations.calories_kcal.to_numpy(dtype=float)
    eligible = dataset.observations.is_eligible.to_numpy()
    global_mean = float(actual[fitted & eligible].mean())
    calories["global_mean"] = {
        "rows": int(len(common)),
        "mae": float(np.abs(global_mean - actual[common]).mean()),
        "rmse": float(np.sqrt(np.mean((global_mean - actual[common]) ** 2))),
    }
    name = f"portion_{primary}"
    shares = summaries[name][[f"variance_share_{component}" for component in VARIANCE_COMPONENTS]].mean()
    metrics["calories_kcal"] = calories
    metrics[f"{name}_vs_class_prior"] = paired_difference(
        summaries[name], summaries["class_prior"], groups["class_prior"], seed + 900
    )
    metrics[f"{name}_mean_variance_shares"] = {
        component: float(shares[f"variance_share_{component}"]) for component in VARIANCE_COMPONENTS
    }
    predictions = pd.concat(
        [summary.assign(model_name=key, group_id=groups[key]) for key, summary in summaries.items()],
        ignore_index=True,
    )
    return metrics, predictions


def cross_validate(
    dataset: PortionDataset,
    model_config: ModelConfig,
    energy_density: dict[str, float],
    experiment: ExperimentConfig,
    density_cv: DensityCv | None = None,
) -> dict[str, dict[str, object]]:
    """Grouped K-fold over all portions, reported per data source.

    Every source group is held out exactly once. Each fold refits the full procedure
    (heads, temperature, residual pools) on the other groups of all sources, so the pooled
    numbers use far more independent portions than the locked test splits.
    Hyper-parameters stay fixed at the configured values.
    """

    settings = portion_settings(model_config)
    hyper = hyperparameters(settings)
    spread: DensityCv = settings.energy_density_cv if density_cv is None else density_cv
    outer = group_folds(dataset.groups, hyper.folds, experiment.seed + 1)
    sources = sorted(set(dataset.sources.tolist()))
    primaries = {source: primary_mode(dataset, dataset.sources == source) for source in sources}
    frames: dict[str, dict[str, list[pd.DataFrame]]] = {source: {} for source in sources}
    groups: dict[str, dict[str, list[np.ndarray]]] = {source: {} for source in sources}
    correct: dict[str, list[np.ndarray]] = {source: [] for source in sources}
    mass_error: dict[str, list[np.ndarray]] = {source: [] for source in sources}
    mass_groups: dict[str, list[np.ndarray]] = {source: [] for source in sources}
    mass_relative: dict[str, list[np.ndarray]] = {source: [] for source in sources}
    for fold in range(hyper.folds):
        fitted = outer != fold
        model, _ = fit_portion_model(
            dataset,
            fitted,
            hyper,
            experiment.seed,
            modes=tuple(sorted(set(primaries.values()))),
            recognition_fit=recognition_fit_mask(dataset, settings),
            unweighed_source=settings.unweighed_class_mass_source,
            shared_mass_head=settings.mass_heads == "shared",
        )
        for source in sources:
            primary = primaries[source]
            held_out = ~fitted & (dataset.sources == source)
            rows = np.flatnonzero(held_out & dataset.usable[primary])
            if not len(rows):
                continue
            mode_model = model.modes[primary]
            probabilities, log_mass = mode_model.predict(
                primary, dataset.embeddings[primary][rows], dataset.geometry[primary][rows]
            )
            correct[source].append(probabilities.argmax(axis=1) == dataset.targets[rows])
            mass_error[source].append(np.exp(log_mass) - np.exp(dataset.log_mass[rows]))
            mass_groups[source].append(dataset.groups[rows])
            mass_relative[source].append(np.abs(np.expm1(log_mass - dataset.log_mass[rows])))
            summaries, fold_groups, common = _calorie_summaries(
                model, dataset, held_out, energy_density, spread, experiment, (primary,), primary
            )
            if not len(common):
                continue
            eligible = np.isin(rows, common)
            summaries["class_prior"] = class_prior_summary(
                probabilities[eligible],
                dataset,
                common,
                fitted,
                model_config.calorie_model.minimum_class_size,
                experiment,
            )
            fold_groups["class_prior"] = dataset.groups[common]
            _add_reported(summaries, fold_groups, f"portion_{primary}", energy_density, always=True)
            for name, summary in summaries.items():
                if name.endswith("_oracle_class"):
                    continue
                frames[source].setdefault(name, []).append(summary)
                groups[source].setdefault(name, []).append(fold_groups[name])
    level, seed = experiment.interval_level, experiment.seed
    results: dict[str, dict[str, object]] = {}
    for source in sources:
        if not correct[source]:
            continue
        error = np.concatenate(mass_error[source])
        actual_mass = np.exp(dataset.log_mass[(dataset.sources == source) & dataset.usable[primaries[source]]])
        result: dict[str, object] = {
            "folds": hyper.folds,
            "protocol": "grouped K-fold over source portions; calibration cross-fitted inside each training part",
            "primary_mode": primaries[source],
            "rows": int(len(error)),
            "source_groups": int(len(np.unique(np.concatenate(mass_groups[source])))),
            "classification_accuracy": float(np.concatenate(correct[source]).mean()),
            "mass_mae_g": float(np.abs(error).mean()),
            "mass_mean_g": float(actual_mass.mean()),
            "mass_median_absolute_percentage_error": float(np.median(np.concatenate(mass_relative[source]))),
        }
        joined = {name: pd.concat(parts, ignore_index=True) for name, parts in frames[source].items()}
        joined_groups = {name: np.concatenate(parts) for name, parts in groups[source].items()}
        if joined:
            name = f"portion_{primaries[source]}"
            result["calories_kcal"] = {
                key: probabilistic_metrics(joined[key], joined_groups[key], level, seed + 2000 + 100 * offset)
                for offset, key in enumerate(sorted(joined))
            }
            result["calories_reported_share"] = float(joined[name].predicted_class.isin(list(energy_density)).mean())
            result[f"{name}_vs_class_prior"] = paired_difference(
                joined[name], joined["class_prior"], joined_groups["class_prior"], seed + 2900
            )
        results[source] = result
    return results


def recognition_metrics(model: PortionModel, dataset: PortionDataset, split: str = "test") -> dict[str, object]:
    """Classification on classifier-only rows of one split, per source and mode (no mass is known there).

    Accuracy counts the exact class among all labels; `top5_accuracy` whether it is among the five likeliest.
    """

    recognition = dataset.recognition
    if recognition is None:
        return {}
    chosen = recognition.split(split)
    result: dict[str, object] = {}
    for source in sorted(set(recognition.sources[chosen].tolist())):
        per_mode: dict[str, object] = {}
        for mode in ("box", "image"):
            if mode not in model.modes:
                continue
            rows = recognition.rows(mode, chosen & (recognition.sources == source))
            if not len(rows):
                continue
            logits = model.modes[mode].classifier.logits(recognition.embeddings[mode][rows])
            probabilities = softmax(logits, model.modes[mode].classifier.temperature)
            targets = recognition.targets[rows]
            top5 = np.argsort(probabilities, axis=1)[:, ::-1][:, :5]
            per_mode[mode] = {
                "rows": int(len(rows)),
                "classes": int(len(np.unique(targets))),
                **classification_metrics(probabilities, targets),
                "top5_accuracy": float((top5 == targets[:, None]).any(axis=1).mean()),
            }
        if per_mode:
            result[source] = per_mode
    return result


def evaluate_portion(
    data_config: DataConfig,
    model_config: ModelConfig,
    experiment: ExperimentConfig,
    artifact_path: Path,
    prediction_path: Path,
    metrics_path: Path,
    cross_validation: bool = True,
) -> None:
    """Evaluate the frozen portion model once on the locked test split of every source, then cross-validate."""

    settings = portion_settings(model_config)
    model = PortionModel.load(artifact_path)
    snapshot = energy_density_from_metadata(model.metadata)
    validate_energy_density_compatibility(snapshot, configured_densities(data_config, settings), model.labels)
    if model.metadata.get("fitted_splits") != list(settings.fit_splits):
        raise ValueError("MLD007: fitted_splits mismatch; use the training split configuration")
    dataset = load_portion_dataset(data_config, model_config, snapshot)
    if model.labels != dataset.labels:
        raise ValueError("portion model labels do not match the processed observations")
    energy_density = dict(snapshot.kcal_per_100g)
    density_cv = dict(snapshot.cv_by_class)
    test = dataset.split("test")
    if not test.any():
        raise ValueError("processed observations require a non-empty test split")
    fitted = fit_mask(dataset, settings)
    holdouts: dict[str, dict[str, object]] = {}
    predictions: list[pd.DataFrame] = []
    for source in sorted(set(dataset.sources.tolist())):
        rows = test & (dataset.sources == source)
        if not rows.any():
            continue
        holdouts[source], frame = _evaluate_holdout(
            model,
            dataset,
            rows,
            fitted,
            energy_density,
            density_cv,
            model_config.calorie_model.minimum_class_size,
            experiment,
            primary_mode(dataset, dataset.sources == source),
        )
        predictions.append(frame.assign(source_dataset=source))
    primary_source = data_config.dataset_name
    if primary_source not in holdouts:
        raise ValueError(f"the test split has no rows from the primary source {primary_source!r}")
    metrics: dict[str, object] = {
        "model_version": model.metadata.get("model_version"),
        "energy_density_version": snapshot.version,
        "energy_density_fingerprint": snapshot.fingerprint(model.labels),
        "evaluation_split": "test",
        "fitted_splits": list(settings.fit_splits),
        "interval_level": experiment.interval_level,
        "n_simulations": experiment.n_simulations,
        "seed": experiment.seed,
        "energy_density_cv": model.metadata.get("hyperparameters", {}).get("energy_density_cv"),
        "approximate_energy_density_cv": model.metadata.get("hyperparameters", {}).get("approximate_energy_density_cv"),
        "approximate_energy_density_classes": sorted(snapshot.approximate_classes.intersection(dataset.labels)),
        "calorie_classes": sorted(set(dataset.labels) & set(energy_density)),
        "classes_without_energy_density": sorted(set(dataset.labels) - set(energy_density)),
        "bootstrap": "percentile cluster bootstrap over source groups, 2000 resamples, 95 % level",
        "test": holdouts[primary_source],
        "test_other_sources": {source: value for source, value in holdouts.items() if source != primary_source},
        "test_classifier_only": recognition_metrics(model, dataset),
        "unweighed_mass_classes": model.metadata.get("unweighed_mass_classes", []),
    }
    if cross_validation:
        folds = cross_validate(dataset, model_config, energy_density, experiment, density_cv)
        metrics["grouped_cross_validation"] = folds.get(primary_source)
        metrics["grouped_cross_validation_other_sources"] = {
            source: value for source, value in folds.items() if source != primary_source
        }
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(predictions, ignore_index=True).to_parquet(prediction_path, index=False)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8")
