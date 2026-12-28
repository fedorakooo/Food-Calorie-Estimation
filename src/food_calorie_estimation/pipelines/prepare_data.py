from __future__ import annotations

import json
from pathlib import Path

from food_calorie_estimation.config import DataConfig, ExperimentConfig
from food_calorie_estimation.data.food101 import build_food101_observations
from food_calorie_estimation.data.fpb import build_fpb_observations, recognition_splits
from food_calorie_estimation.data.ingest import build_observations, load_energy_density
from food_calorie_estimation.data.isolation import split_plan
from food_calorie_estimation.data.split import assign_group_safe_splits
from food_calorie_estimation.pipelines.extract_features import load_labelled_observations, load_recognition_observations


def prepare_data(
    config: DataConfig,
    experiment: ExperimentConfig,
    audit_path: Path,
    split_path: Path,
) -> None:
    observations, report = build_observations(config)
    # Split every row that has a box and a measured mass, so classes without a reviewed
    # energy density still train the classifier and mass model in the same locked split.
    labelled = observations.has_portion_label
    if labelled.any():
        observations.loc[labelled, "split"] = assign_group_safe_splits(
            observations.loc[labelled], experiment.splits, experiment.seed
        )
        eligible = observations.is_eligible
        report.split_counts.update(observations.loc[eligible, "split"])
        for split, groups in observations.loc[labelled].groupby("split").group_id.nunique().items():
            report.split_group_counts[str(split)] = int(groups)
        split_path.parent.mkdir(parents=True, exist_ok=True)
        observations.loc[labelled, ["sample_id", "group_id", "split"]].to_csv(split_path, index=False)
    config.processed_path.parent.mkdir(parents=True, exist_ok=True)
    observations.to_parquet(config.processed_path, index=False)
    audit = report.to_dict()
    if config.fpb is not None:
        audit["fpb"] = _prepare_fpb(config, experiment, split_path.with_name(f"fpb-{split_path.name}"))
    if config.food101 is not None:
        audit["food101"] = _prepare_food101(config, experiment)
    if labelled.any() or config.fpb is not None:
        audit["holdout_isolation"] = split_plan(
            load_labelled_observations(config), load_recognition_observations(config), ("train", "validation")
        ).audit()
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding="utf-8")


def _prepare_fpb(config: DataConfig, experiment: ExperimentConfig, split_path: Path) -> dict[str, object]:
    """Prepare the FPB table with its own group-safe split; the ECUSTFD split is left untouched."""

    assert config.fpb is not None
    observations, audit = build_fpb_observations(config.fpb, load_energy_density(config.energy_density_path))
    labelled = observations.has_portion_label
    if not labelled.any():
        raise ValueError("FPB has no rows with a box and a measured mass")
    # FPB's published split puts frames of one portion on both sides, so it is not reused.
    observations.loc[labelled, "split"] = assign_group_safe_splits(
        observations.loc[labelled], experiment.splits, experiment.seed
    )
    observations["recognition_split"] = recognition_splits(observations)
    audit["split_rows"] = {str(k): int(v) for k, v in observations.loc[labelled, "split"].value_counts().items()}
    audit["recognition_split_rows"] = {
        str(k): int(v) for k, v in observations.recognition_split.value_counts(dropna=False).items()
    }
    audit["split_group_counts"] = {
        str(k): int(v) for k, v in observations.loc[labelled].groupby("split").group_id.nunique().items()
    }
    split_path.parent.mkdir(parents=True, exist_ok=True)
    observations.loc[labelled, ["sample_id", "group_id", "split"]].to_csv(split_path, index=False)
    config.fpb.processed_path.parent.mkdir(parents=True, exist_ok=True)
    observations.to_parquet(config.fpb.processed_path, index=False)
    return audit


def _prepare_food101(config: DataConfig, experiment: ExperimentConfig) -> dict[str, object]:
    """Sample Food-101 photos into a recognition-only table; they carry a class and no mass."""

    assert config.food101 is not None
    observations, audit = build_food101_observations(
        config.food101, load_energy_density(config.energy_density_path), experiment.seed
    )
    config.food101.processed_path.parent.mkdir(parents=True, exist_ok=True)
    observations.to_parquet(config.food101.processed_path, index=False)
    return audit
