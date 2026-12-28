import subprocess
import sys
from pathlib import Path

import pytest

CHECKER = Path(__file__).resolve().parents[2] / "scripts" / "check_architecture.py"


def run_check(root: Path, files: dict[str, str]) -> subprocess.CompletedProcess[str]:
    for name, content in files.items():
        path = root / "food_calorie_estimation" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return subprocess.run([sys.executable, str(CHECKER), str(root)], capture_output=True, text=True, check=False)


@pytest.mark.parametrize(
    ("source", "statement", "rule"),
    [
        ("config.py", "import food_calorie_estimation as app", "ARCH002"),
        ("config.py", "from .data import split", "ARCH002"),
        ("data/load.py", "from .. import vision as v", "ARCH003"),
        ("data/__init__.py", "from ..portion_model import fit", "ARCH003"),
        ("data/load.py", "import food_calorie_estimation.pipelines.train", "ARCH003"),
        ("vision/model.py", "from food_calorie_estimation import cli", "ARCH004"),
        ("vision/model.py", "from ..demo import app", "ARCH004"),
        ("portion_model.py", "from . import pipelines", "ARCH005"),
        ("portion_simulation.py", "import food_calorie_estimation.cli", "ARCH005"),
        ("calorie_model.py", "from .demo.app import run", "ARCH005"),
        ("pipelines/train.py", "from .. import cli", "ARCH006"),
        ("pipelines/train.py", "import food_calorie_estimation.demo as demo", "ARCH006"),
        ("cli.py", "import os, tests.helpers as helpers", "ARCH007"),
        ("demo/app.py", "from scripts import check_architecture", "ARCH007"),
    ],
)
def test_forbidden_import(tmp_path: Path, source: str, statement: str, rule: str) -> None:
    result = run_check(tmp_path, {source: f"def run():\n    {statement}\n"})
    assert result.returncode == 1
    assert result.stderr.startswith(f"{rule} {tmp_path / 'food_calorie_estimation' / source}:2 ")
    assert "cannot import" in result.stderr
    assert "Move" in result.stderr


def test_allowed_dependencies(tmp_path: Path) -> None:
    result = run_check(
        tmp_path,
        {
            "__init__.py": "raise AssertionError('must never import the application')",
            "config.py": "import pathlib",
            "data/load.py": "from ..config import Settings",
            "vision/model.py": "from ..data import load",
            "portion_model.py": "from .vision import model",
            "pipelines/train.py": "import food_calorie_estimation.portion_model",
            "cli.py": "from .pipelines import train",
            "demo/app.py": "import testsupport, scripts_extra",
        },
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


def test_cycle_locations(tmp_path: Path) -> None:
    result = run_check(
        tmp_path,
        {
            "data/a.py": "from . import b as other",
            "data/b.py": "\nfrom food_calorie_estimation.data.c import helper",
            "data/c.py": "\ndef helper():\n    import food_calorie_estimation.data.a",
        },
    )
    assert result.returncode == 1
    folder = tmp_path / "food_calorie_estimation/data"
    for line, name in enumerate("abc", start=1):
        assert f"ARCH001 {folder / name}.py:{line} Import cycle" in result.stderr
    assert "Break the cycle" in result.stderr
