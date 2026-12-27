from __future__ import annotations

import hashlib
import json
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import yaml


class _DensityLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        mapping = super().construct_mapping(node, deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"duplicate key in mapping starting at line {node.start_mark.line+1}")
        return mapping


@dataclass(frozen=True)
class EnergyDensitySnapshot:
    version: str
    kcal_per_100g: Mapping[str, float]
    cv_by_class: Mapping[str, float]
    approximate_classes: frozenset[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "kcal_per_100g", MappingProxyType(dict(self.kcal_per_100g)))
        object.__setattr__(self, "cv_by_class", MappingProxyType(dict(self.cv_by_class)))

    def _values(self, label: str) -> tuple[float | None, float | None, bool]:
        return self.kcal_per_100g.get(label), self.cv_by_class.get(label), label in self.approximate_classes

    def fingerprint(self, labels: Sequence[str]) -> str:
        effective = {label: self._values(label) for label in sorted(set(labels))}
        payload = json.dumps(effective, allow_nan=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()


def _text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"expected a non-empty string for {field}")
    return value


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    return float(value) or 0.0


def _cv(value: Any) -> float:
    spread = _number(value, "energy density CV")
    if spread >= 1:
        raise ValueError("energy density CV must be below 1")
    return spread


def load_energy_density_snapshot(
    path: Path, reviewed_cv: float, approximate_cv: float, *, require_version: bool = True
) -> EnergyDensitySnapshot:
    try:
        reviewed_cv, approximate_cv = _cv(reviewed_cv), _cv(approximate_cv)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"MLD002: {error}") from error

    densities: dict[str, float] = {}
    approximate: set[str] = set()
    try:
        with path.open(encoding="utf-8") as stream:
            data = yaml.load(stream, Loader=_DensityLoader)
        if not isinstance(data, dict) or not isinstance(data.get("classes"), dict):
            raise ValueError("energy-density classes must be a YAML mapping")
        version = _text(data.get("version", None if require_version else "unknown"), "version")
        for label, entry in data["classes"].items():
            _text(label, "class")
            if not isinstance(entry, dict):
                raise ValueError(f"energy density for {label!r} must be a mapping")
            flag = entry.get("approximate", False)
            if not isinstance(flag, bool):
                raise ValueError(f"approximate must be a boolean for {label!r}")
            value = entry.get("kcal_per_100g")
            if value is None:
                continue
            if not isinstance(entry.get("source"), str) or not entry["source"].strip():
                raise ValueError(f"energy density for {label!r} requires a source")
            densities[label] = _number(value, f"kcal_per_100g for {label!r}")
            if flag:
                approximate.add(label)
    except (ValueError, OverflowError, yaml.YAMLError) as error:
        raise ValueError(f"MLD001: invalid energy-density table {path}: {error}") from error
    spreads = {label: approximate_cv if label in approximate else reviewed_cv for label in densities}
    return EnergyDensitySnapshot(version, densities, spreads, frozenset(approximate))


def _labels(value: Any, field: str) -> list[str]:
    if not isinstance(value, list | tuple):
        raise ValueError(f"invalid {field}")
    labels = [_text(label, field) for label in value]
    if len(set(labels)) != len(labels):
        raise ValueError(f"duplicate {field}")
    return labels


def energy_density_from_metadata(metadata: Mapping[str, Any]) -> EnergyDensitySnapshot:
    try:
        current = "energy_density_schema_version" in metadata
        if current:
            schema = metadata["energy_density_schema_version"]
            if type(schema) is not int or schema != 1:
                raise ValueError("unsupported energy density schema version")
        version = _text(
            metadata["energy_density_version"] if current else metadata.get("energy_density_version", "unknown"),
            "version",
        )
        table = metadata["energy_density_kcal_per_100g"]
        if not isinstance(table, dict) or not table:
            raise ValueError("missing energy-density table")
        densities = {
            _text(label, "class"): _number(value, f"kcal_per_100g for {label!r}") for label, value in table.items()
        }
        if current or "energy_density_cv_by_class" in metadata:
            cv_table = metadata["energy_density_cv_by_class"]
            if not isinstance(cv_table, dict) or cv_table.keys() != densities.keys():
                raise ValueError("density and CV tables have different labels")
            spreads = {label: _cv(value) for label, value in cv_table.items()}
        else:
            scalar = _cv(metadata["hyperparameters"]["energy_density_cv"])
            spreads = {label: scalar for label in densities}
        key = "approximate_energy_density_classes"
        approximate = frozenset(_labels(metadata[key] if current else metadata.get(key, []), key))
        if not approximate.issubset(densities):
            raise ValueError("approximate classes must have a density")
        snapshot = EnergyDensitySnapshot(version, densities, spreads, approximate)
        verify = current or "energy_density_fingerprint" in metadata
        if verify:
            labels = _labels(metadata["labels"], "labels")
    except (KeyError, ValueError, TypeError, OverflowError) as error:
        raise ValueError(f"MLD005: portion model artifact has no valid energy-density table: {error}") from error
    if verify and snapshot.fingerprint(labels) != metadata.get("energy_density_fingerprint"):
        raise ValueError("MLD006: energy-density fingerprint mismatch; restore the original model artifact")
    return snapshot


def validate_energy_density_compatibility(
    expected: EnergyDensitySnapshot, actual: EnergyDensitySnapshot, labels: Sequence[str]
) -> None:
    changed = sorted(label for label in set(labels) if expected._values(label) != actual._values(label))
    if changed:
        raise ValueError(
            f"MLD004: energy density mismatch for {', '.join(changed)}; use the training table and CV settings"
        )
    if expected.version != actual.version:
        warnings.warn(
            f"Equivalent energy densities have different versions: {expected.version} vs {actual.version}", stacklevel=2
        )


def validate_observations(observations: pd.DataFrame, snapshot: EnergyDensitySnapshot) -> None:
    required = {
        "food_class",
        "has_portion_label",
        "is_eligible",
        "calories_per_100g",
        "portion_mass_g",
        "calories_kcal",
    }
    missing = required.difference(observations.columns)
    if missing:
        raise ValueError(f"MLD003: missing {sorted(missing)}; run make prepare-data")
    if observations.empty:
        return
    for field in ("has_portion_label", "is_eligible"):
        if observations[field].isna().any() or not pd.api.types.is_bool_dtype(observations[field]):
            raise ValueError(f"MLD003: invalid {field}; run make prepare-data")
    density = observations.food_class.map(dict(snapshot.kcal_per_100g)).to_numpy(dtype=float, na_value=np.nan)
    eligible = observations.has_portion_label.to_numpy(dtype=bool) & np.isfinite(density)
    try:
        mass = observations.portion_mass_g.to_numpy(dtype=float, na_value=np.nan)
        recorded = observations.calories_per_100g.to_numpy(dtype=float, na_value=np.nan)
        calories = observations.calories_kcal.to_numpy(dtype=float, na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError("MLD003: invalid calories or mass; run make prepare-data") from error
    expected = np.where(eligible, mass * density / 100, np.nan)
    valid = (
        (observations.is_eligible.to_numpy(dtype=bool) == eligible)
        & (~eligible | np.isfinite(expected))
        & np.isclose(recorded, density, rtol=1e-9, atol=1e-8, equal_nan=True)
        & np.isclose(calories, expected, rtol=1e-9, atol=1e-8, equal_nan=True)
    )
    if not valid.all():
        labels = observations.food_class[~valid].unique()
        raise ValueError(
            f"MLD003: stale calories or eligibility for {', '.join(map(str, labels))}; run make prepare-data"
        )
