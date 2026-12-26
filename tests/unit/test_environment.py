import json
import shutil
import socket
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from scripts import check_environment as env


def test_port_check_rejects_busy_port() -> None:
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        with pytest.raises(SystemExit, match="ENV009"):
            env.check_port(busy.getsockname()[1])


@pytest.mark.parametrize(
    ("content", "error"),
    [(None, "ENV004"), ("{", "ENV008"), ("[]", "ENV008"), ('{"weights": "custom.npz"}', "ENV005")],
)
def test_invalid_portion_files(tmp_path: Path, content: str | None, error: str) -> None:
    artifact = tmp_path / "model.json"
    if content is not None:
        artifact.write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit, match=error):
        env.check_artifacts(artifact, tmp_path / "detector.json")


def test_detector_is_optional_but_must_match_backbone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    portion = tmp_path / "model.json"
    detector = tmp_path / "detector.json"
    backbone = {"name": "fake/model", "revision": "a" * 40, "input_size": 224, "crop_margin": 0.15}
    portion.write_text(json.dumps({"weights": "custom.npz", "backbone": backbone}), encoding="utf-8")
    (tmp_path / "custom.npz").touch()
    with pytest.raises(SystemExit, match="ENV008"):
        env.check_artifacts(portion, detector)
    monkeypatch.setattr(
        "food_calorie_estimation.portion_model.PortionModel.load", Mock(return_value=Mock(modes=["image"]))
    )
    monkeypatch.setattr(env, "check_cache", lambda name, revision: None)
    env.check_artifacts(portion, detector)
    detector.write_text(json.dumps({"backbone": backbone}), encoding="utf-8")
    with pytest.raises(SystemExit, match="ENV005"):
        env.check_artifacts(portion, detector)
    detector.with_suffix(".npz").touch()
    with pytest.raises(SystemExit, match="ENV008"):
        env.check_artifacts(portion, detector)
    np.savez(detector.with_suffix(".npz"), weights=np.ones(1))
    with pytest.raises(SystemExit, match="ENV008"):
        env.check_artifacts(portion, detector)
    detector.write_text('{"backbone": {"name": "other", "revision": "other"}}', encoding="utf-8")
    with pytest.raises(SystemExit, match="ENV008"):
        env.check_artifacts(portion, detector)


def test_missing_cache_is_reported_without_downloading(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("huggingface_hub.try_to_load_from_cache", lambda *args, **kwargs: None)
    with pytest.raises(SystemExit, match="ENV007"):
        env.check_cache("fake/model", "b" * 40)


def test_training_requires_prepared_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    shutil.copytree(Path(__file__).resolve().parents[2] / "configs", tmp_path / "configs")
    with pytest.raises(SystemExit, match="ENV010.*observations.parquet"):
        env.check_config("portion")


def test_cli_rejects_missing_image(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.argv", ["check_environment.py", "--mode", "inference"])
    monkeypatch.setattr(env, "find_spec", lambda name: True)
    monkeypatch.setattr(env.shutil, "which", lambda name: name)
    with pytest.raises(SystemExit, match="ENV010"):
        env.main()
