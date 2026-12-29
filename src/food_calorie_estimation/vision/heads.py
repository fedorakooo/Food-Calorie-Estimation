from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from food_calorie_estimation.vision.classifier import softmax


def _standardization(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    return mean, np.where(scale > 1e-12, scale, 1.0)


def _validated(features: np.ndarray, width: int) -> np.ndarray:
    values = np.asarray(features, dtype=float)
    if values.ndim != 2 or values.shape[1] != width:
        raise ValueError(f"features must be a (rows, {width}) matrix")
    if not np.all(np.isfinite(values)):
        raise ValueError("features must be finite")
    return values


@dataclass(frozen=True)
class SoftmaxHead:
    """Multinomial logistic regression on standardized features, stored as plain arrays."""

    labels: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    temperature: float = 1.0

    def logits(self, features: np.ndarray) -> np.ndarray:
        values = _validated(features, len(self.mean))
        result: np.ndarray = ((values - self.mean) / self.scale) @ self.weights.T + self.bias
        return result

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        return softmax(self.logits(features), self.temperature)


@dataclass(frozen=True)
class RidgeHead:
    """Ridge regression on standardized features with a per-feature penalty."""

    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    bias: float

    def predict(self, features: np.ndarray) -> np.ndarray:
        values = _validated(features, len(self.mean))
        result: np.ndarray = ((values - self.mean) / self.scale) @ self.weights + self.bias
        return result


def fit_softmax_head(
    features: np.ndarray, targets: np.ndarray, labels: tuple[str, ...], inverse_regularization: float
) -> SoftmaxHead:
    """Fit a class-balanced L2 multinomial logistic regression."""

    from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

    values = _validated(features, np.shape(features)[1])
    target_indices = np.asarray(targets)
    if set(np.unique(target_indices).tolist()) != set(range(len(labels))):
        raise ValueError("every label needs at least one training row")
    mean, scale = _standardization(values)
    model = LogisticRegression(C=inverse_regularization, class_weight="balanced", max_iter=2_000)
    model.fit((values - mean) / scale, target_indices)
    weights, bias = np.asarray(model.coef_, dtype=float), np.asarray(model.intercept_, dtype=float)
    if len(labels) == 2:
        # scikit-learn stores one logit for binary problems; expand to one row per label.
        weights, bias = np.vstack([-weights[0] / 2, weights[0] / 2]), np.array([-bias[0] / 2, bias[0] / 2])
    return SoftmaxHead(labels, mean, scale, weights, bias)


def fit_ridge_head(
    features: np.ndarray,
    targets: np.ndarray,
    penalties: np.ndarray | float,
    standardize: np.ndarray | None = None,
) -> RidgeHead:
    """Solve ridge regression in closed form; `penalties` may differ per feature.

    Columns where `standardize` is False are only centred. Use that for bounded inputs
    such as class probabilities: dividing a rarely active column by its tiny training
    spread would let one confident held-out row extrapolate without limit.
    """

    values = _validated(features, np.shape(features)[1])
    target_values = np.asarray(targets, dtype=float)
    if target_values.shape != (len(values),) or not np.all(np.isfinite(target_values)):
        raise ValueError("targets must be one finite value per row")
    penalty = np.broadcast_to(np.asarray(penalties, dtype=float), (values.shape[1],))
    if np.any(penalty < 0):
        raise ValueError("ridge penalties must be non-negative")
    mean, scale = _standardization(values)
    if standardize is not None:
        scale = np.where(np.asarray(standardize, dtype=bool), scale, 1.0)
    standardized = (values - mean) / scale
    bias = float(target_values.mean())
    gram = standardized.T @ standardized + np.diag(penalty * len(values))
    weights = np.linalg.solve(gram + 1e-10 * np.eye(len(gram)), standardized.T @ (target_values - bias))
    return RidgeHead(mean, scale, weights, bias)
