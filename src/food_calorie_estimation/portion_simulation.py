from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from food_calorie_estimation.calorie_model import row_generator
from food_calorie_estimation.portion_model import ResidualPool


@dataclass(frozen=True)
class PortionSimulation:
    """Monte Carlo draws for a batch of food items plus a variance attribution per item."""

    calories_kcal: np.ndarray
    mass_g: np.ndarray
    supported_probability_mass: np.ndarray
    normalized_probabilities: np.ndarray
    variance_shares: np.ndarray


_MASS_DRAWS = 2_000
VARIANCE_COMPONENTS = ("class", "mass", "density")
# One coefficient of variation for every class, or one per class name.
DensityCv = float | Mapping[str, float]


def _lognormal_sigma(coefficient_of_variation: float) -> float:
    if coefficient_of_variation < 0:
        raise ValueError("coefficient of variation must be non-negative")
    return float(np.sqrt(np.log1p(coefficient_of_variation**2)))


def _variance_shares(calories: np.ndarray, noiseless: np.ndarray, chosen: np.ndarray) -> tuple[float, float, float]:
    """Attribute the simulated variance by the law of total variance.

    class   = variance of the per-class mean (what would vanish if the class were known),
    density = variance added by the energy-density noise,
    mass    = the remaining within-class spread of mass.
    """

    total = float(calories.var())
    if total <= 1e-12 * float(calories.mean()) ** 2:
        return 0.0, 0.0, 0.0
    overall = float(noiseless.mean())
    between = 0.0
    for index in np.unique(chosen):
        selected = chosen == index
        between += float(selected.mean()) * (float(noiseless[selected].mean()) - overall) ** 2
    density = max(total - float(noiseless.var()), 0.0)
    mass = max(float(noiseless.var()) - between, 0.0)
    scale = between + density + mass
    return between / scale, mass / scale, density / scale


def simulate_portion_calories(
    probabilities: np.ndarray,
    labels: tuple[str, ...],
    energy_density: dict[str, float],
    log_mass_mean: np.ndarray,
    residuals: ResidualPool,
    density_cv: DensityCv,
    n_simulations: int,
    seed: int,
    row_keys: tuple[str, ...] | None = None,
) -> PortionSimulation:
    """Draw calories = mass x energy density with class, mass and density uncertainty.

    Per draw: class ~ calibrated probabilities renormalized over classes that have an
    energy density; log mass = image-conditional mean + a held-out residual resampled
    for that class; density ~ mean-preserving lognormal around the class value.
    """

    values = np.asarray(probabilities, dtype=float)
    means = np.asarray(log_mass_mean, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(labels):
        raise ValueError("probabilities must be a (rows, labels) matrix")
    if means.shape != (len(values),):
        raise ValueError("log_mass_mean must have one value per probability row")
    if not len(residuals.values) or residuals.class_weights.shape != (len(labels),):
        raise ValueError("the residual pool must be non-empty and match the labels")
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(means))):
        raise ValueError("simulation inputs must be finite")
    if np.any(values < 0):
        raise ValueError("probabilities must be non-negative")
    if n_simulations < 1:
        raise ValueError("n_simulations must be positive")
    if row_keys is not None and len(row_keys) != len(values):
        raise ValueError("row_keys must match the number of probability rows")

    supported = np.array([label in energy_density for label in labels])
    densities = np.array([energy_density.get(label, 0.0) for label in labels], dtype=float)
    if np.any(densities[supported] < 0):
        raise ValueError("energy densities must not be negative")
    usable = values * supported
    supported_mass = usable.sum(axis=1)
    if np.any(supported_mass <= 0):
        raise ValueError("every item needs probability mass on a class with an energy density")
    normalized = usable / supported_mass[:, None]
    if isinstance(density_cv, Mapping):
        sigmas = np.array([_lognormal_sigma(density_cv[label]) if label in energy_density else 0.0 for label in labels])
    else:
        sigmas = np.full(len(labels), _lognormal_sigma(density_cv))

    calories = np.empty((len(values), n_simulations), dtype=float)
    mass = np.empty_like(calories)
    shares = np.empty((len(values), len(VARIANCE_COMPONENTS)), dtype=float)
    for row, weights in enumerate(normalized):
        rng = row_generator(seed, row, row_keys)
        chosen = rng.choice(len(labels), size=n_simulations, p=weights)
        mass[row] = np.exp(means[row] + residuals.sample(rng, chosen))
        noiseless = mass[row] * densities[chosen] / 100.0
        sigma = sigmas[chosen]
        noise = np.exp(sigma * rng.standard_normal(n_simulations) - sigma**2 / 2)
        calories[row] = noiseless * noise
        shares[row] = _variance_shares(calories[row], noiseless, chosen)
    return PortionSimulation(calories, mass, supported_mass, normalized, shares)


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
