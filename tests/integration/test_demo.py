import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from food_calorie_estimation.demo import app


def test_demo_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "food_calorie_estimation.demo.app", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--artifact" in result.stdout
    assert "--port" in result.stdout


def test_build_demo_without_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    gr = pytest.importorskip("gradio", exc_type=ModuleNotFoundError)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app, "_Predictor", Mock())
    model = Mock(metadata={"labels": ["apple"]})
    monkeypatch.setattr(app.PortionModel, "load", Mock(return_value=model))

    demo = app.build_app()

    assert isinstance(demo, gr.Blocks)
    assert demo.title == "Food Calorie Estimation"
