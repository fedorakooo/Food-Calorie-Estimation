import numpy as np
import pytest

from food_calorie_estimation.data.isolation import isolated_fit_mask, validate_isolation


def test_exclusion_is_not_a_holdout_assignment() -> None:
    hashes = np.array(["a", "b", "a", "c"])
    fit = np.array([True, True, False, False])
    held = np.array([False, False, True, False])
    safe = isolated_fit_mask(hashes, fit, held)
    assert safe.tolist() == [False, True, False, False]
    assert fit.tolist() == [True, True, False, False]
    with pytest.raises(ValueError, match="MLS003"):
        validate_isolation(np.arange(4), hashes, fit, held)
    with pytest.raises(ValueError, match="MLS002"):
        validate_isolation(np.array(["x", "a", "a", "c"]), hashes, safe, held)
    with pytest.raises(ValueError, match="MLS001"):
        isolated_fit_mask(hashes, fit[:-1], held)


def test_split_plan_is_stable_and_protects_both_kinds_of_test_rows() -> None:
    import pandas as pd

    from food_calorie_estimation.data.isolation import protocol_status, split_plan

    rows = pd.DataFrame(
        {
            "sample_id": list("abcde"),
            "group_id": list("abcde"),
            "source_dataset": "test",
            "food_class": "apple",
            "image_sha256": [key * 64 for key in "abaca"],
            "split": ["train", "train", "test", "test", "train"],
        }
    )
    extra = rows.iloc[3:].rename(columns={"split": "recognition_split"})
    plan = split_plan(rows.iloc[:3], extra, ["train"])
    assert plan.fit.tolist() == [False, True, False, False, False]
    assert plan.fingerprint() == split_plan(rows.iloc[:3].iloc[::-1], extra, ["train"]).fingerprint()
    assert plan.audit()["excluded_recognition_rows"] == 1
    assert protocol_status({}, plan.fingerprint()) == "legacy_unverified"
    with pytest.raises(ValueError, match="MLS007"):
        protocol_status({"split_protocol_version": 1}, plan.fingerprint())
    with pytest.raises(ValueError, match="MLS005"):
        split_plan(rows.iloc[[0, 2]], None, ["train"])
