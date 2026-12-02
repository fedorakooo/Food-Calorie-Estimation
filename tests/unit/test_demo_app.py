from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from food_calorie_estimation.demo.app import (
    _format,
    _headline,
    _pick_cases,
    _simple_rows,
    _tips,
    _Truth,
    _truth_index,
    _vocabulary_text,
)

_ROW_WIDTH = 8


def _result(**overrides: Any) -> dict[str, Any]:
    item = {
        "food_class": "apple",
        "box": [1.0, 2.0, 3.0, 4.0],
        "detection_score": 0.64,
        "top_classes": [
            {"class": "apple", "probability": 0.9, "has_energy_density": True},
            {"class": "mystery", "probability": 0.1, "has_energy_density": False},
        ],
        "mass_g": {"estimate": 253.4, "interval": [215.0, 312.0]},
        "calories_kcal": {"mean": 161.0, "median": 159.0, "interval": [128.0, 199.0]},
        "energy_density_kcal_per_100g": 62.0,
        "uncertainty_breakdown": {"class": 0.0, "mass": 0.87, "density": 0.13},
        "warnings": ["research_only", "unknown_code"],
    }
    result = {
        "mode": "scaled",
        "views": 1,
        "food_boxes_from": "detector",
        "n_items": 1,
        "items": [item],
        "total_calories_kcal": {
            "mean": 161.0,
            "median": 159.0,
            "interval": [128.0, 199.0],
            "items_included": 1,
            "items_without_calories": 0,
        },
        "total_mass_g": {"estimate": 253.4, "interval": [212.0, 316.0]},
        "interval_level": 0.9,
        "model_version": "m",
        "detector_version": "d",
        "energy_density_version": "e",
    }
    result.update(overrides)
    return result


def test_format_full_result() -> None:
    summary, rows = _format(_result())
    assert "**159 kcal** (90% interval: 128-199)" in summary
    assert "total mass: 253 (212-316) g" in summary
    assert "energy density: `e`" in summary
    assert "unknown_code" in summary
    assert len(rows[0]) == _ROW_WIDTH
    assert rows[0][1:4] == ["apple", "apple 90%, mystery 10% (no kcal data)", "64%"]
    assert rows[0][5:] == ["62", "159 (128-199)", "class 0%, mass 87%, density 13%"]


def test_format_item_without_calories() -> None:
    result = _result()
    item = result["items"][0]
    item.update(calories_kcal=None, detection_score=None)
    del item["energy_density_kcal_per_100g"], item["uncertainty_breakdown"]
    result.update(total_calories_kcal=None, total_mass_g={"estimate": 253.4, "interval": None})
    summary, rows = _format(result)
    assert "Total calories: not available" in summary
    assert "total mass: 253 g" in summary
    assert rows[0][3:] == ["-", "253 (215-312)", "n/a", "n/a", "-"]


def test_photo_only_class_is_marked_and_explained() -> None:
    result = _result()
    result["items"][0]["warnings"] = ["class_never_weighed"]
    summary, rows = _format(result)
    assert rows[0][1] == "apple (photo-only)"
    assert "mass comes from the photo alone" in summary


def test_dataset_label_is_compared_with_the_estimate() -> None:
    weighed = _Truth("fpb", "test", ("apple", "rice"), 230.0, 175.0)
    summary, _ = _format(_result(), weighed)
    assert "### Dataset label (FPB, split: test)" in summary
    assert "named by the model: 1 of 2" in summary
    assert "mass +23 g (+10%), calories -16 kcal (-9%)" in summary
    assert "optimistic" not in summary

    class_only = _Truth("food101", "train", ("apple",), None, None)
    summary, _ = _format(_result(), class_only)
    assert "used for fitting" in summary and "only the food class can be checked" in summary


def test_headline_shows_total_range_and_known_answer() -> None:
    result = _result()
    result["items"][0]["food_class"] = "fried_<rice>"
    card = _headline(result, _Truth("fpb", "test", ("rice",), 230.0, 175.0))
    assert '<div class="fce-total">159 <span>kcal</span></div>' in card
    assert "90% likely between 128 and 199 kcal" in card
    assert "About 253 g &middot; 1 food item: Fried &lt;rice&gt;" in card
    assert "Known answer for this sample photo: 175 kcal, 230 g" in card

    card = _headline(_result(total_calories_kcal=None, n_items=2))
    assert "Calories are not available" in card and "2 food items" in card and "Known answer" not in card


def test_simple_rows_and_tips_use_plain_language() -> None:
    result = _result()
    assert _simple_rows(result) == [[1, "Apple", "253", "159", "128-199", "High"]]
    assert _tips(result) == ""

    item = result["items"][0]
    item.update(calories_kcal=None, top_classes=[{"class": "apple", "probability": 0.3}])
    item["warnings"] = ["research_only", "class_never_weighed", "no_scale_reference"]
    assert _simple_rows(result)[0][3:] == ["n/a", "n/a", "Low"]
    tips = _tips(result)
    assert tips.startswith("**Good to know**") and tips.count("\n- ") == 2


def _observations(tmp_path: Path) -> pd.DataFrame:
    rows = []
    for name, source, food, split, mass in [
        ("a", "fpb", "rice", "test", 100.0),
        ("a", "fpb", "beef", "test", 50.0),
        ("b", "fpb", "rice", "test", 80.0),
        ("c", "fpb", "rice", "train", 90.0),
        ("d", "food101", "pho", "test", None),
        ("e", "food101", "rice", "test", None),
    ]:
        image = tmp_path / f"{name}.jpg"
        image.write_bytes(name.encode())
        calories = None if mass is None else mass * 2
        rows.append([str(image), f"sha-{name}", source, food, split, mass, calories])
    columns = ["image_path", "image_sha256", "source_dataset", "food_class", "split", "portion_mass_g", "calories_kcal"]
    return pd.DataFrame(rows, columns=columns)


def test_truth_index_sums_the_foods_of_one_photo(tmp_path: Path) -> None:
    index = _truth_index(_observations(tmp_path))
    assert index["sha-a"] == _Truth("fpb", "test", ("beef", "rice"), 150.0, 300.0)
    assert index["sha-d"] == _Truth("food101", "test", ("pho",), None, None)


def test_cases_come_from_the_test_split_with_several_foods_first(tmp_path: Path) -> None:
    observations = _observations(tmp_path)
    cases = _pick_cases(observations, "fpb", 5, multi_item=1)
    assert [case.label for case in cases] == ["beef + rice", "rice"]
    assert all(Path(case.path).stem in {"a", "b"} for case in cases)
    assert [case.label for case in _pick_cases(observations, "food101", 5, classes={"pho"})] == ["pho"]

    text = _vocabulary_text(["beef", "pho", "rice"], {"pho"}, observations)
    assert "**3 classes**" in text and "Weighed plates (FPB): 2**" in text and "never weighed: 1**" in text
