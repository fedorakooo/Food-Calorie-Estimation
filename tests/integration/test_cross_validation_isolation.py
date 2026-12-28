import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from food_calorie_estimation.data.isolation import split_plan
from food_calorie_estimation.pipelines.train_portion import audit_splits, outer_assignments

from .portion_helpers import _configs, _write_dataset


def test_audit_and_folds_exclude_shared_images_without_reassigning_rows(tmp_path: Path) -> None:
    data, model, experiment = _configs(tmp_path)
    assert model.portion_model
    _write_dataset(tmp_path, data, model)
    rows = pd.read_parquet(data.processed_path)
    test = rows.split.eq("test")
    rows.loc[0, "image_sha256"] = rows.loc[test, "image_sha256"].iloc[0]
    rows.loc[3, "image_sha256"] = rows.loc[6, "image_sha256"]
    rows.to_parquet(data.processed_path, index=False)
    model.portion_model.features_path.unlink()
    audit = audit_splits(data, model.portion_model, experiment.seed)
    assert audit["raw_shared_images"] == 1 and audit["shared_fit_test_images"] == 0
    assert audit["excluded_fit_rows"] == 1
    assert json.dumps(audit, allow_nan=False)
    extra = rows.loc[[3, 6]].copy()
    extra["recognition_split"] = "train"
    extra["group_id"] = ["extra1", "extra2"]
    extra["sample_id"] = ["extra1", "extra2"]
    plan = split_plan(rows, extra, model.portion_model.fit_splits)
    for all_data in [False, True]:
        assignments = outer_assignments(plan, 3, experiment.seed, all_data)
        visits = np.zeros(len(rows), int)
        for i in range(3):
            fitted, held, recognition = plan.fold(assignments, i, all_data)
            assert recognition is not None
            visits += held
            protected = set(rows.loc[held, "image_sha256"])
            assert not protected.intersection(rows.loc[fitted, "image_sha256"])
            assert not protected.intersection(extra.loc[recognition, "image_sha256"])
            assert not set(rows.group_id[fitted]).intersection(rows.group_id[held])
            if not all_data:
                assert not (test & (held | fitted)).any()
                assert not fitted[0] and not held[0]
        np.testing.assert_array_equal(visits, np.ones(len(rows)) if all_data else plan.fitted)
    with pytest.raises(ValueError, match="MLS006"):
        plan.fold(np.zeros(len(rows), int), 0)


def test_prepare_and_cli_audit_agree_without_feature_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    from food_calorie_estimation.cli import main
    from food_calorie_estimation.data.ingest import AuditReport
    from food_calorie_estimation.pipelines.prepare_data import prepare_data

    data, model, experiment = _configs(tmp_path)
    assert model.portion_model
    _write_dataset(tmp_path, data, model)
    observations = pd.read_parquet(data.processed_path)
    model.portion_model.features_path.unlink()
    monkeypatch.setattr(
        "food_calorie_estimation.pipelines.prepare_data.build_observations", lambda _: (observations, AuditReport())
    )
    report = tmp_path / "audit.json"
    prepare_data(data, experiment, report, tmp_path / "split.csv")
    args = ["food-calorie", "audit-splits"]
    for name, value in (("data", data), ("model", model), ("experiment", experiment)):
        path = tmp_path / f"{name}.yaml"
        path.write_text(value.model_dump_json())
        args.extend([f"--{name}", str(path)])
    monkeypatch.setattr(sys, "argv", args)
    main()
    audit = json.loads(capsys.readouterr().out)
    assert audit["shared_fit_test_images"] == 0
    assert audit["raw_shared_images"] == json.loads(report.read_text())["holdout_isolation"]["raw_shared_images"]
    broken = pd.read_parquet(data.processed_path)
    broken.loc[broken.split == "train", "group_id"] = broken.loc[broken.split == "test", "group_id"].iloc[0]
    broken.to_parquet(data.processed_path, index=False)
    with pytest.raises(SystemExit, match="MLS002"):
        main()
