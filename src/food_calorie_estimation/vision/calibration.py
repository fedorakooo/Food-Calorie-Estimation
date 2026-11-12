from __future__ import annotations

import numpy as np

from food_calorie_estimation.vision.classifier import softmax


def negative_log_likelihood(logits: np.ndarray, target_indices: np.ndarray, temperature: float) -> float:
    probabilities = softmax(logits, temperature)
    target_probabilities = probabilities[np.arange(len(target_indices)), target_indices]
    return float(-np.log(np.clip(target_probabilities, 1e-12, 1)).mean())


def fit_temperature(logits: np.ndarray, target_indices: np.ndarray) -> float:
    """Choose a frozen temperature solely by validation negative log likelihood."""

    if len(logits) == 0:
        raise ValueError("validation logits cannot be empty")
    candidates = np.geomspace(0.05, 20.0, 401)
    losses = [negative_log_likelihood(logits, target_indices, float(value)) for value in candidates]
    return float(candidates[int(np.argmin(losses))])


def calibration_metrics(logits: np.ndarray, target_indices: np.ndarray, temperature: float) -> dict[str, float]:
    """Compute reproducible validation classification/calibration diagnostics."""

    probabilities = softmax(logits, temperature)
    one_hot = np.eye(probabilities.shape[1])[target_indices]
    return {
        "accuracy": float((probabilities.argmax(axis=1) == target_indices).mean()),
        "negative_log_likelihood": negative_log_likelihood(logits, target_indices, temperature),
        "brier_score": float(((probabilities - one_hot) ** 2).sum(axis=1).mean()),
    }


def expected_calibration_error(probabilities: np.ndarray, target_indices: np.ndarray, bins: int = 15) -> float:
    """Return top-label ECE with equal-width confidence bins."""

    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == target_indices
    edges = np.linspace(0.0, 1.0, bins + 1)
    bin_index = np.clip(np.digitize(confidence, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for index in range(bins):
        selected = bin_index == index
        if selected.any():
            error += selected.mean() * abs(correct[selected].mean() - confidence[selected].mean())
    return float(error)


def macro_f1(predicted: np.ndarray, target_indices: np.ndarray, n_classes: int) -> float:
    """Return the unweighted mean F1 over classes that occur in the targets."""

    scores: list[float] = []
    for index in range(n_classes):
        actual = target_indices == index
        if not actual.any():
            continue
        true_positive = float((actual & (predicted == index)).sum())
        denominator = float(actual.sum() + (predicted == index).sum())
        scores.append(2 * true_positive / denominator)
    return float(np.mean(scores))


def classification_metrics(probabilities: np.ndarray, target_indices: np.ndarray) -> dict[str, float]:
    """Compute accuracy, macro-F1 and calibration diagnostics from probabilities."""

    if probabilities.ndim != 2 or len(probabilities) != len(target_indices) or not len(target_indices):
        raise ValueError("classification metrics need one probability row per target")
    one_hot = np.eye(probabilities.shape[1])[target_indices]
    target_probabilities = probabilities[np.arange(len(target_indices)), target_indices]
    predicted = probabilities.argmax(axis=1)
    return {
        "accuracy": float((predicted == target_indices).mean()),
        "macro_f1": macro_f1(predicted, target_indices, probabilities.shape[1]),
        "negative_log_likelihood": float(-np.log(np.clip(target_probabilities, 1e-12, 1)).mean()),
        "brier_score": float(((probabilities - one_hot) ** 2).sum(axis=1).mean()),
        "expected_calibration_error": expected_calibration_error(probabilities, target_indices),
    }
