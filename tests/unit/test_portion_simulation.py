import numpy as np
import pytest

from food_calorie_estimation.portion_model import ResidualPool
from food_calorie_estimation.portion_simulation import simulate_portion_calories

_LABELS = ("apple", "bread", "mooncake")
_DENSITY = {"apple": 50.0, "bread": 250.0}


def _pool(residuals: tuple[float, ...], classes: tuple[int, ...] | None = None, prior: float = float("inf")):
    values = np.array(residuals, dtype=float)
    labels = np.zeros(len(values), dtype=int) if classes is None else np.array(classes)
    groups = np.array([f"g{index}" for index in range(len(values))])
    return ResidualPool.build(values, labels, groups, len(_LABELS), prior)


def _simulate(probabilities: list[list[float]], density_cv: float = 0.0, residuals: tuple[float, ...] = (0.0,)):
    return simulate_portion_calories(
        np.array(probabilities),
        _LABELS,
        _DENSITY,
        np.full(len(probabilities), np.log(200.0)),
        _pool(residuals),
        density_cv,
        20_000,
        seed=3,
        row_keys=tuple(f"row-{index}" for index in range(len(probabilities))),
    )


def test_certain_class_and_exact_mass_reproduce_the_label() -> None:
    result = _simulate([[1.0, 0.0, 0.0]])

    assert np.allclose(result.calories_kcal, 100.0)
    assert np.allclose(result.mass_g, 200.0)
    assert result.variance_shares.tolist() == [[0.0, 0.0, 0.0]]


def test_class_mixture_matches_the_analytic_mean_and_is_seeded() -> None:
    first = _simulate([[0.5, 0.5, 0.0]])
    second = _simulate([[0.5, 0.5, 0.0]])

    assert np.array_equal(first.calories_kcal, second.calories_kcal)
    assert first.calories_kcal.mean() == pytest.approx(300.0, rel=0.02)
    assert sorted(np.unique(first.calories_kcal.round(6)).tolist()) == [100.0, 500.0]
    assert first.variance_shares[0].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)


def test_unsupported_class_mass_is_reported_not_silently_used() -> None:
    result = _simulate([[0.6, 0.0, 0.4]])

    assert result.supported_probability_mass[0] == pytest.approx(0.6)
    assert np.allclose(result.calories_kcal, 100.0)
    with pytest.raises(ValueError, match="energy density"):
        _simulate([[0.0, 0.0, 1.0]])


def test_density_noise_is_mean_preserving_and_variance_shares_sum_to_one() -> None:
    result = _simulate([[0.7, 0.3, 0.0]], density_cv=0.1, residuals=(-0.2, 0.0, 0.2))

    expected_mass = 200.0 * np.mean(np.exp([-0.2, 0.0, 0.2]))
    assert result.calories_kcal.mean() == pytest.approx(expected_mass * (0.7 * 50 + 0.3 * 250) / 100, rel=0.02)
    assert result.variance_shares[0].sum() == pytest.approx(1.0)
    assert np.all(result.variance_shares > 0)


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite held-out residuals"):
        _simulate([[1.0, 0.0, 0.0]], residuals=())
    with pytest.raises(ValueError, match="non-negative"):
        _simulate([[1.0, 0.0, 0.0]], density_cv=-0.1)


def test_class_aware_pool_uses_class_residuals_when_groups_support_it() -> None:
    # apple residuals are tight, bread residuals are wide; four groups each.
    values = (0.0, 0.0, 0.0, 0.0, -1.0, 1.0, -1.0, 1.0)
    classes = (0, 0, 0, 0, 1, 1, 1, 1)
    rng = np.random.default_rng(0)

    own = _pool(values, classes, prior=0.0).sample(rng, np.zeros(2_000, dtype=int))
    pooled = _pool(values, classes, prior=float("inf")).sample(rng, np.zeros(2_000, dtype=int))
    shrunk = _pool(values, classes, prior=4.0)

    assert np.all(own == 0.0)
    assert set(np.unique(pooled).tolist()) == {-1.0, 0.0, 1.0}
    assert shrunk.class_weights.tolist() == pytest.approx([0.5, 0.5, 0.0])


def test_zero_energy_density_and_a_wider_spread_for_approximate_classes() -> None:
    result = simulate_portion_calories(
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        _LABELS,
        {"apple": 0.0, "bread": 250.0},
        np.full(2, np.log(200.0)),
        _pool((0.0,)),
        {"apple": 0.05, "bread": 0.25},
        20_000,
        seed=3,
    )

    assert np.allclose(result.calories_kcal[0], 0.0)  # water-like foods carry no calories
    bread = result.calories_kcal[1]
    assert bread.mean() == pytest.approx(500.0, rel=0.02)
    assert bread.std() / bread.mean() == pytest.approx(0.25, rel=0.05)
