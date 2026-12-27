import json
from pathlib import Path

import pandas as pd
import pytest

from food_calorie_estimation.pipelines.evaluate_photo import evaluate_photo
from food_calorie_estimation.pipelines.evaluate_portion import evaluate_portion
from food_calorie_estimation.pipelines.train_portion import train_portion

from .portion_helpers import _configs, _write_dataset


def test_stale_processed_calories_block_training(tmp_path: Path) -> None:
    data, model, experiment = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    frame = pd.read_parquet(data.processed_path)
    frame.loc[0, "calories_kcal"] = -1.0
    frame.to_parquet(data.processed_path, index=False)
    artifact = tmp_path / "model.json"
    with pytest.raises(ValueError, match="MLD003"):
        train_portion(
            data, model, experiment, artifact, tmp_path / "probabilities.parquet", tmp_path / "validation.json"
        )
    assert not artifact.exists()


def test_evaluation_rejects_drift_before_writing_predictions(tmp_path: Path) -> None:
    data, model, experiment = _configs(tmp_path)
    _write_dataset(tmp_path, data, model)
    artifact = tmp_path / "model.json"
    predictions, metrics = tmp_path / "predictions.parquet", tmp_path / "metrics.json"
    train_portion(data, model, experiment, artifact, tmp_path / "probabilities.parquet", tmp_path / "validation.json")
    metadata = json.loads(artifact.read_text())
    assert metadata["energy_density_schema_version"] == 1
    assert len(metadata["energy_density_fingerprint"]) == 64
    table = data.energy_density_path.read_text()
    data.energy_density_path.write_text(table.replace(" 50.0", " 51.0"))
    with pytest.raises(ValueError, match="MLD004.*apple"):
        evaluate_portion(data, model, experiment, artifact, predictions, metrics)
    data.energy_density_path.write_text(table)
    artifact.write_text(json.dumps({**metadata, "fitted_splits": ["train"]}))
    with pytest.raises(ValueError, match="MLD007"):
        evaluate_portion(data, model, experiment, artifact, predictions, metrics)
    artifact.write_text(json.dumps(metadata))
    frame = pd.read_parquet(data.processed_path)
    frame.loc[frame.split == "test", "is_eligible"] = False
    frame.to_parquet(data.processed_path, index=False)
    data.energy_density_path.unlink()
    with pytest.raises(ValueError, match="MLD003"):
        evaluate_photo(data, experiment, artifact, tmp_path / "absent.json", predictions, metrics)
    assert not predictions.exists() and not metrics.exists()
