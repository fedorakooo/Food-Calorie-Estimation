from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from food_calorie_estimation.data.energy_density import (
    energy_density_from_metadata,
    load_energy_density_snapshot,
    validate_energy_density_compatibility,
    validate_observations,
)

_TABLE = """version: v1
classes:
  water: {kcal_per_100g: 0, source: test}
  rice: {kcal_per_100g: 130, source: test, approximate: true}
  mystery: {kcal_per_100g: null}
"""


@pytest.mark.parametrize(
    "text",
    [
        _TABLE.replace("v1", "''"),
        _TABLE.replace("rice:", "water:"),
        _TABLE.replace("130", "130, kcal_per_100g: 20"),
        _TABLE.replace("130", ".nan"),
        _TABLE.replace("130", ".inf"),
        _TABLE.replace("130", "-1"),
        _TABLE.replace("130", "true"),
        _TABLE.replace("true", "'false'"),
        _TABLE.replace("test", "' '"),
    ],
)
def test_snapshot_rejects_invalid_density_tables(tmp_path: Path, text: str) -> None:
    path = tmp_path / "density.yaml"
    path.write_text(text)
    with pytest.raises(ValueError, match="MLD001"):
        load_energy_density_snapshot(path, 0.05, 0.25)


@pytest.mark.parametrize("cv", [1, -0.01, float("nan"), float("inf")])
def test_snapshot_rejects_invalid_approximate_cv(tmp_path: Path, cv: float) -> None:
    path = tmp_path / "density.yaml"
    path.write_text(_TABLE)
    with pytest.raises(ValueError, match="MLD002"):
        load_energy_density_snapshot(path, 0.05, cv)


def test_effective_fingerprint_ignores_provenance_and_unrelated_values(tmp_path: Path) -> None:
    path = tmp_path / "density.yaml"
    path.write_text(_TABLE)
    expected = load_energy_density_snapshot(path, 0.05, 0.25)
    assert expected.kcal_per_100g == {"water": 0, "rice": 130}
    assert expected.cv_by_class == {"water": 0.05, "rice": 0.25}
    path.write_text(_TABLE.replace("test", "new").replace("v1", "v2").replace("130", "129"))
    actual = load_energy_density_snapshot(path, 0.05, 0.25)
    assert expected.fingerprint(["water", "mystery"]) == actual.fingerprint(["mystery", "water"])
    with pytest.warns(UserWarning, match="v1.*v2"):
        validate_energy_density_compatibility(expected, actual, ["water"])
    with pytest.raises(ValueError, match="MLD004.*rice"):
        validate_energy_density_compatibility(expected, actual, ["rice"])


def test_effective_fingerprint_includes_approximation_cv_and_missing_classes(tmp_path: Path) -> None:
    path = tmp_path / "density.yaml"
    path.write_text(_TABLE)
    expected = load_energy_density_snapshot(path, 0.05, 0.05)
    with pytest.raises(ValueError, match="MLD004.*rice"):
        validate_energy_density_compatibility(expected, load_energy_density_snapshot(path, 0.05, 0.25), ["rice"])
    path.write_text(_TABLE.replace("true", "false").replace("null", "0, source: test"))
    actual = load_energy_density_snapshot(path, 0.05, 0.05)
    for label in ["rice", "mystery"]:
        with pytest.raises(ValueError, match=f"MLD004.*{label}"):
            validate_energy_density_compatibility(expected, actual, [label])


def test_scalar_legacy_cv_and_fingerprint_validation() -> None:
    metadata: dict[str, Any] = {
        "labels": ["water", "mystery"],
        "energy_density_kcal_per_100g": {"water": 0},
        "hyperparameters": {"energy_density_cv": 0.1},
    }
    snapshot = energy_density_from_metadata(metadata)
    assert snapshot.cv_by_class == {"water": 0.1}
    metadata.update(
        energy_density_schema_version=1,
        energy_density_fingerprint=snapshot.fingerprint(metadata["labels"]),
        energy_density_version="v1",
        energy_density_cv_by_class={"water": 0.1},
        approximate_energy_density_classes=[],
    )
    assert energy_density_from_metadata(metadata).kcal_per_100g == {"water": 0}
    metadata["energy_density_cv_by_class"]["water"] = 0.2
    with pytest.raises(ValueError, match="MLD006"):
        energy_density_from_metadata(metadata)
    metadata["energy_density_cv_by_class"] = {}
    with pytest.raises(ValueError, match="MLD005"):
        energy_density_from_metadata(metadata)


@pytest.mark.parametrize(
    ("column", "value"), [("is_eligible", False), ("calories_per_100g", 129), ("calories_kcal", 12)]
)
def test_validation_rejects_observation_drift(tmp_path: Path, column: str, value: int | bool) -> None:
    path = tmp_path / "density.yaml"
    path.write_text(_TABLE)
    snapshot = load_energy_density_snapshot(path, 0.05, 0.25)
    frame = pd.DataFrame(
        {
            "food_class": ["rice", "mystery", "water", "rice"],
            "portion_mass_g": [10, 20, 30, None],
            "has_portion_label": [True, True, True, False],
            "is_eligible": [True, False, True, False],
            "calories_per_100g": [130, None, 0, 130],
            "calories_kcal": [13, None, 0, None],
        }
    )
    validate_observations(frame, snapshot)
    frame.loc[0, column] = value
    with pytest.raises(ValueError, match="MLD003.*rice"):
        validate_observations(frame, snapshot)
