from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from food_calorie_estimation.vision.calibration import fit_temperature
from food_calorie_estimation.vision.classifier import softmax
from food_calorie_estimation.vision.geometry import SCALED_FEATURES, UNSCALED_FEATURES
from food_calorie_estimation.vision.heads import RidgeHead, SoftmaxHead, fit_ridge_head, fit_softmax_head

# What the caller knows about the food item, from most to least informative:
#   scaled - food box and reference-coin box (metric size is observable)
#   box    - food box only (shape, no scale)
#   image  - nothing but the whole frame
MODES = ("scaled", "box", "image")
_GEOMETRY_WIDTH = {"scaled": len(SCALED_FEATURES), "box": len(UNSCALED_FEATURES), "image": 0}
_VOLUME_COLUMN = SCALED_FEATURES.index("log_equivalent_volume_mm3")
# Size is centred on a 60 mm cube so the class x size terms stay small for typical portions.
_REFERENCE_LOG_VOLUME = float(np.log(60.0**3))


@dataclass(frozen=True)
class Hyperparameters:
    classifier_inverse_regularization: float
    geometry_penalty: float
    class_penalty: float
    embedding_penalty: float
    folds: int
    residual_prior_groups: float


@dataclass(frozen=True)
class ResidualPool:
    """Held-out log-mass residuals with the true class of each, for class-aware resampling.

    Portion sizes vary far more in some classes than in others, so a draw for class k
    comes from the residuals of class k with probability n_k / (n_k + prior), where n_k
    counts the independent source groups behind them, and from the pooled residuals
    otherwise. Classes with little evidence therefore fall back to the pooled spread.
    The fallback pool is restricted to the classes of the same domain (data source):
    weighed whole fruit and plated cooked dishes have very different error spreads.
    """

    values: np.ndarray
    classes: np.ndarray
    class_weights: np.ndarray
    class_domains: np.ndarray

    @classmethod
    def build(
        cls,
        values: np.ndarray,
        classes: np.ndarray,
        groups: np.ndarray,
        n_classes: int,
        prior_groups: float,
        class_domains: np.ndarray | None = None,
    ) -> ResidualPool:
        if prior_groups < 0:
            raise ValueError("residual_prior_groups must be non-negative")
        if not len(values) or not np.all(np.isfinite(values)):
            raise ValueError("a residual pool needs finite held-out residuals")
        domains = np.zeros(n_classes, dtype=int) if class_domains is None else np.asarray(class_domains, dtype=int)
        if domains.shape != (n_classes,):
            raise ValueError("class_domains needs one entry per class")
        weights = np.zeros(n_classes)
        for index in range(n_classes):
            count = len(np.unique(groups[classes == index]))
            weights[index] = count / (count + prior_groups) if count and np.isfinite(prior_groups) else 0.0
        order = np.argsort(values, kind="stable")
        return cls(np.asarray(values, dtype=float)[order], np.asarray(classes, dtype=int)[order], weights, domains)

    def sample(self, rng: np.random.Generator, chosen: np.ndarray) -> np.ndarray:
        """Draw one residual per simulated class index in `chosen`."""

        draws = rng.choice(self.values, size=len(chosen), replace=True)
        own = rng.random(len(chosen)) < self.class_weights[chosen]
        chosen_domains = self.class_domains[chosen]
        value_domains = self.class_domains[self.classes]
        if len(np.unique(self.class_domains)) > 1:
            for domain in np.unique(chosen_domains[~own]):
                pool = self.values[value_domains == domain]
                selected = ~own & (chosen_domains == domain)
                if len(pool):
                    draws[selected] = rng.choice(pool, size=int(selected.sum()), replace=True)
        for index in np.unique(chosen[own]):
            selected = own & (chosen == index)
            draws[selected] = rng.choice(self.values[self.classes == index], size=int(selected.sum()), replace=True)
        return draws


@dataclass(frozen=True)
class MassExperts:
    """One log-mass regressor per domain (data source), blended by the class probabilities.

    Sources differ in camera distance, tableware and what a box encloses, so one shared
    regressor fits each of them worse than its own. A row's prediction weighs every
    domain's regressor by the probability that the food belongs to a class of that domain.
    """

    heads: dict[int, RidgeHead]
    class_domains: np.ndarray

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        log_mass: np.ndarray,
        targets: np.ndarray,
        class_domains: np.ndarray,
        penalties: np.ndarray,
        standardize: np.ndarray,
    ) -> MassExperts:
        row_domains = class_domains[targets]
        heads = {
            int(domain): fit_ridge_head(
                features[row_domains == domain], log_mass[row_domains == domain], penalties, standardize
            )
            for domain in np.unique(row_domains)
        }
        return cls(heads, np.asarray(class_domains, dtype=int))

    def predict(self, features: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
        domains = sorted(self.heads)
        if len(domains) == 1:
            return self.heads[domains[0]].predict(features)
        weights = np.column_stack([probabilities[:, self.class_domains == domain].sum(axis=1) for domain in domains])
        total = weights.sum(axis=1, keepdims=True)
        weights = np.where(total > 1e-12, weights / np.maximum(total, 1e-12), 1.0 / len(domains))
        predictions = np.column_stack([self.heads[domain].predict(features) for domain in domains])
        blended: np.ndarray = (weights * predictions).sum(axis=1)
        return blended


@dataclass(frozen=True)
class ModeModel:
    """Calibrated classifier, log-mass regressor and held-out residual pools for one mode.

    `residuals` describes one frame; `pair_residuals` describes the mean prediction of
    two frames of the same portion and is the (conservative) pool for any multi-view input.
    """

    classifier: SoftmaxHead
    mass: MassExperts
    residuals: ResidualPool
    pair_residuals: ResidualPool

    def predict(self, mode: str, embeddings: np.ndarray, geometry: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return calibrated class probabilities and the predicted mean of log mass (grams)."""

        logits = self.classifier.logits(embeddings)
        raw = softmax(logits)
        features = mass_features(mode, raw, geometry, embeddings)
        return softmax(logits, self.classifier.temperature), self.mass.predict(features, raw)


@dataclass(frozen=True)
class FitDiagnostics:
    """Out-of-fold quantities for the fitted rows; each comes from a model that never saw the row's group."""

    rows: np.ndarray
    oof_logits: np.ndarray
    oof_log_mass: np.ndarray


def view_pairs(units: np.ndarray, seed: int) -> np.ndarray:
    """Pair up frames of the same portion item at random; returns (n_pairs, 2) row positions."""

    rng = np.random.default_rng(seed)
    pairs: list[np.ndarray] = []
    for unit in np.unique(units):
        positions = rng.permutation(np.flatnonzero(units == unit))
        usable = len(positions) - len(positions) % 2
        if usable:
            pairs.append(positions[:usable].reshape(-1, 2))
    return np.concatenate(pairs) if pairs else np.zeros((0, 2), dtype=int)


def mass_features(mode: str, probabilities: np.ndarray, geometry: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """Assemble regressor inputs: geometry, class probabilities, class x size, embedding."""

    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    geometry = np.asarray(geometry, dtype=float).reshape(len(embeddings), -1)
    if geometry.shape[1] != _GEOMETRY_WIDTH[mode]:
        raise ValueError(f"mode {mode!r} expects {_GEOMETRY_WIDTH[mode]} geometry features")
    blocks = [geometry, probabilities]
    if mode == "scaled":
        # A class-specific slope on metric size: a centimetre of banana and of bun weigh differently.
        blocks.append(probabilities * (geometry[:, [_VOLUME_COLUMN]] - _REFERENCE_LOG_VOLUME))
    blocks.append(embeddings)
    return np.hstack(blocks)


def _regularization(
    mode: str, n_classes: int, n_embedding: int, hyper: Hyperparameters
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-feature ridge penalties and which columns to standardize (not the probabilities)."""

    class_terms = n_classes * (2 if mode == "scaled" else 1)
    widths = (_GEOMETRY_WIDTH[mode], class_terms, n_embedding)
    values = (hyper.geometry_penalty, hyper.class_penalty, hyper.embedding_penalty)
    penalties = np.concatenate([np.full(width, value) for width, value in zip(widths, values, strict=True)])
    standardize = np.concatenate(
        [np.full(width, flag) for width, flag in zip(widths, (True, False, True), strict=True)]
    )
    return penalties, standardize


def group_folds(groups: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Assign rows to folds so that every source group lands in exactly one fold."""

    unique = np.unique(groups)
    if len(unique) < folds:
        raise ValueError("fewer source groups than cross-validation folds")
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of_group = dict(zip(unique[order].tolist(), (np.arange(len(unique)) % folds).tolist(), strict=True))
    return np.array([fold_of_group[group] for group in groups.tolist()])


def _fit_classifier(
    embeddings: np.ndarray, targets: np.ndarray, labels: tuple[str, ...], inverse: float
) -> SoftmaxHead:
    """Fit on the classes present; absent classes get a -inf-like logit instead of failing a fold."""

    present = np.unique(targets)
    if len(present) == len(labels):
        return fit_softmax_head(embeddings, targets, labels, inverse)
    if len(present) < 2:
        raise ValueError("a classifier needs at least two classes")
    remap = {int(old): new for new, old in enumerate(present)}
    head = fit_softmax_head(
        embeddings, np.array([remap[int(t)] for t in targets]), tuple(labels[i] for i in present), inverse
    )
    weights = np.zeros((len(labels), head.weights.shape[1]))
    bias = np.full(len(labels), -1e9)
    weights[present], bias[present] = head.weights, head.bias
    return SoftmaxHead(labels, head.mean, head.scale, weights, bias)


def fit_mode(
    mode: str,
    labels: tuple[str, ...],
    embeddings: np.ndarray,
    geometry: np.ndarray,
    targets: np.ndarray,
    log_mass: np.ndarray,
    groups: np.ndarray,
    units: np.ndarray,
    fit: np.ndarray,
    hyper: Hyperparameters,
    seed: int,
    class_domains: np.ndarray | None = None,
) -> tuple[ModeModel, FitDiagnostics]:
    """Fit heads on all `fit` rows and calibrate them by group-wise cross-fitting.

    Every fit row gets out-of-fold logits and an out-of-fold log-mass prediction from
    models that never saw its source group. Those drive the temperature and the residual
    pools, so no data has to be set aside for calibration and the final heads use it all.
    The regressor is trained on out-of-fold class probabilities to match inference.
    """

    rows = np.flatnonzero(fit)
    if not len(rows):
        raise ValueError("fitting requires at least one row")
    inverse = hyper.classifier_inverse_regularization
    penalties, standardize = _regularization(mode, len(labels), embeddings.shape[1], hyper)
    folds = group_folds(groups[rows], hyper.folds, seed)

    oof_logits = np.zeros((len(rows), len(labels)))
    for fold in range(hyper.folds):
        fold_head = _fit_classifier(embeddings[rows[folds != fold]], targets[rows[folds != fold]], labels, inverse)
        oof_logits[folds == fold] = fold_head.logits(embeddings[rows[folds == fold]])
    oof_probabilities = softmax(oof_logits)
    features = mass_features(mode, oof_probabilities, geometry[rows], embeddings[rows])
    domains = np.zeros(len(labels), dtype=int) if class_domains is None else np.asarray(class_domains, dtype=int)
    oof_log_mass = np.zeros(len(rows))
    for fold in range(hyper.folds):
        inside = folds != fold
        fold_mass = MassExperts.fit(
            features[inside], log_mass[rows][inside], targets[rows][inside], domains, penalties, standardize
        )
        oof_log_mass[~inside] = fold_mass.predict(features[~inside], oof_probabilities[~inside])

    classifier = _fit_classifier(embeddings[rows], targets[rows], labels, inverse)
    mass = MassExperts.fit(features, log_mass[rows], targets[rows], domains, penalties, standardize)
    temperature = fit_temperature(oof_logits, targets[rows])
    calibrated = SoftmaxHead(
        labels, classifier.mean, classifier.scale, classifier.weights, classifier.bias, temperature
    )
    residual = log_mass[rows] - oof_log_mass
    prior = hyper.residual_prior_groups
    single = ResidualPool.build(residual, targets[rows], groups[rows], len(labels), prior, class_domains)
    pairs = view_pairs(units[rows], seed)
    if len(pairs):
        first = pairs[:, 0]
        paired = ResidualPool.build(
            residual[pairs].mean(axis=1), targets[rows][first], groups[rows][first], len(labels), prior, class_domains
        )
    else:
        paired = single
    return ModeModel(calibrated, mass, single, paired), FitDiagnostics(rows, oof_logits, oof_log_mass)


@dataclass(frozen=True)
class PortionModel:
    """Frozen-backbone portion model: one ModeModel per level of available localisation."""

    labels: tuple[str, ...]
    modes: dict[str, ModeModel]
    metadata: dict[str, Any]

    def save(self, weights_path: Path, metadata_path: Path) -> None:
        """Write weights as a pickle-free .npz and human-readable metadata as JSON."""

        arrays: dict[str, np.ndarray] = {}
        for mode, model in self.modes.items():
            arrays.update(
                {
                    f"{mode}/classifier_mean": model.classifier.mean,
                    f"{mode}/classifier_scale": model.classifier.scale,
                    f"{mode}/classifier_weights": model.classifier.weights,
                    f"{mode}/classifier_bias": model.classifier.bias,
                    f"{mode}/temperature": np.array(model.classifier.temperature),
                    f"{mode}/mass_domains": np.array(sorted(model.mass.heads), dtype=int),
                    f"{mode}/mass_class_domains": model.mass.class_domains,
                    **{
                        f"{mode}/mass{domain}_{field}": np.asarray(getattr(head, field))
                        for domain, head in model.mass.heads.items()
                        for field in ("mean", "scale", "weights", "bias")
                    },
                    **{
                        f"{mode}/{name}_{field}": getattr(pool, field)
                        for name, pool in (("residuals", model.residuals), ("pair_residuals", model.pair_residuals))
                        for field in ("values", "classes", "class_weights", "class_domains")
                    },
                }
            )
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(weights_path, **arrays)  # type: ignore[arg-type]
        metadata = {
            **self.metadata,
            "labels": list(self.labels),
            "modes": list(self.modes),
            "weights": weights_path.name,
        }
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, metadata_path: Path) -> PortionModel:
        """Load and validate a saved model; the weights file sits next to the metadata."""

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except FileNotFoundError as error:
            raise ValueError(f"portion model artifact does not exist: {metadata_path}") from error
        except json.JSONDecodeError as error:
            raise ValueError(f"portion model artifact is not valid JSON: {metadata_path}") from error
        try:
            labels = tuple(str(label) for label in metadata["labels"])
            mode_names = [str(mode) for mode in metadata["modes"]]
            weights_path = metadata_path.parent / str(metadata["weights"])
        except (KeyError, TypeError) as error:
            raise ValueError("portion model artifact has invalid or missing fields") from error
        if not labels or len(set(labels)) != len(labels) or not set(mode_names) <= set(MODES):
            raise ValueError("portion model artifact has invalid labels or modes")
        if not weights_path.is_file():
            raise ValueError(f"portion model weights do not exist: {weights_path}")
        modes: dict[str, ModeModel] = {}
        with np.load(weights_path, allow_pickle=False) as arrays:
            for mode in mode_names:
                classifier = SoftmaxHead(
                    labels,
                    arrays[f"{mode}/classifier_mean"],
                    arrays[f"{mode}/classifier_scale"],
                    arrays[f"{mode}/classifier_weights"],
                    arrays[f"{mode}/classifier_bias"],
                    float(arrays[f"{mode}/temperature"]),
                )
                if f"{mode}/mass_domains" in arrays:
                    prefixes = {int(domain): f"{mode}/mass{int(domain)}" for domain in arrays[f"{mode}/mass_domains"]}
                    mass_class_domains = np.asarray(arrays[f"{mode}/mass_class_domains"], dtype=int)
                else:
                    # Artifacts written before per-domain regressors hold one shared head.
                    prefixes, mass_class_domains = {0: f"{mode}/mass"}, np.zeros(len(labels), dtype=int)
                mass = MassExperts(
                    {
                        domain: RidgeHead(
                            arrays[f"{prefix}_mean"],
                            arrays[f"{prefix}_scale"],
                            arrays[f"{prefix}_weights"],
                            float(arrays[f"{prefix}_bias"]),
                        )
                        for domain, prefix in prefixes.items()
                    },
                    mass_class_domains,
                )
                pools = [
                    ResidualPool(
                        np.asarray(arrays[f"{mode}/{name}_values"], dtype=float),
                        np.asarray(arrays[f"{mode}/{name}_classes"], dtype=int),
                        np.asarray(arrays[f"{mode}/{name}_class_weights"], dtype=float),
                        # Artifacts written before domains existed hold a single domain.
                        (
                            np.asarray(arrays[f"{mode}/{name}_class_domains"], dtype=int)
                            if f"{mode}/{name}_class_domains" in arrays
                            else np.zeros(len(labels), dtype=int)
                        ),
                    )
                    for name in ("residuals", "pair_residuals")
                ]
                if classifier.weights.shape != (len(labels), len(classifier.mean)) or classifier.temperature <= 0:
                    raise ValueError(f"portion model classifier for mode {mode!r} is malformed")
                if (
                    not mass.heads
                    or mass.class_domains.shape != (len(labels),)
                    or any(head.weights.shape != head.mean.shape for head in mass.heads.values())
                ):
                    raise ValueError(f"portion model mass head for mode {mode!r} is malformed")
                for pool in pools:
                    if (
                        not len(pool.values)
                        or pool.values.shape != pool.classes.shape
                        or pool.class_weights.shape != (len(labels),)
                        or pool.class_domains.shape != (len(labels),)
                        or not np.all(np.isfinite(pool.values))
                    ):
                        raise ValueError(f"portion model residual pool for mode {mode!r} is malformed")
                modes[mode] = ModeModel(classifier, mass, pools[0], pools[1])
        return cls(labels, modes, metadata)
