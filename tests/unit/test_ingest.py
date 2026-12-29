from pathlib import Path

import pandas as pd
import pytest

from food_calorie_estimation.config import SplitConfig
from food_calorie_estimation.data.ingest import load_energy_density, parse_ecustfd_filename
from food_calorie_estimation.data.split import assign_group_safe_splits


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("fired_dough_twist001T(12).JPG", ("fired_dough_twist001", "T", 12)),
        ("images/apple001s(002).jpeg", ("apple001", "S", 2)),
        ("mix(apple)001T(0).jpg", ("mix(apple)001", "T", 0)),
    ],
)
def test_parse_ecustfd_filename(filename: str, expected: tuple[str, str, int]) -> None:
    assert parse_ecustfd_filename(filename) == expected


@pytest.mark.parametrize(
    "filename",
    [
        "apple001.JPG",
        "apple001X(1).JPG",
        "apple001T(x).JPG",
        "apple001T().jpg",
        "apple001T(-1).jpg",
        "apple001T(1).png",
        "apple001T(1.jpg",
        "apple001T(1)).jpg",
        "T(1).jpg",
    ],
)
def test_invalid_ecustfd_filename_is_rejected(filename: str) -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        parse_ecustfd_filename(filename)


def test_energy_density_requires_source(tmp_path: Path) -> None:
    path = tmp_path / "density.yaml"
    path.write_text("classes:\n  apple:\n    kcal_per_100g: 52\n", encoding="utf-8")

    with pytest.raises(ValueError, match="requires a source"):
        load_energy_density(path)


def test_repository_energy_mapping_validates() -> None:
    root = Path(__file__).parents[2]
    densities = load_energy_density(root / "configs/energy_density.yaml")

    assert densities["apple"] == 62
    assert densities["water"] == 0  # zero-calorie foods are valid entries
    assert densities["bun"] == 267  # an approximate proxy, flagged in the YAML


def test_group_safe_split_keeps_each_group_together() -> None:
    observations = pd.DataFrame(
        {
            "group_id": ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e", "f", "f"],
            "food_class": [
                "apple",
                "apple",
                "apple",
                "apple",
                "apple",
                "apple",
                "banana",
                "banana",
                "banana",
                "banana",
                "banana",
                "banana",
            ],
        }
    )
    splits = assign_group_safe_splits(observations, SplitConfig(train=0.5, validation=0.25, test=0.25), seed=7)

    assert splits.groupby(observations.group_id).nunique().eq(1).all()
    assert set(splits).issubset({"train", "validation", "test"})


def test_energy_density_allows_zero_and_marks_approximate_entries(tmp_path: Path) -> None:
    from food_calorie_estimation.data.ingest import load_energy_density, load_energy_density_cv

    path = tmp_path / "density.yaml"
    path.write_text(
        "classes:\n"
        "  water:\n    kcal_per_100g: 0\n    source: test\n"
        "  plov:\n    kcal_per_100g: 146\n    source: test\n    approximate: true\n"
        "  unknown:\n    source: test\n",
        encoding="utf-8",
    )

    assert load_energy_density(path) == {"water": 0.0, "plov": 146.0}
    assert load_energy_density_cv(path, 0.05, 0.25) == {"water": 0.05, "plov": 0.25}
