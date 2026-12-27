import subprocess
import sys
from pathlib import Path

import pytest

from food_calorie_estimation.data.ingest import load_energy_density


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "food_calorie_estimation.cli", *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cli_help() -> None:
    result = _run_cli("--help")
    assert result.returncode == 0, result.stderr
    assert "validate-config" in result.stdout
    assert "predict-portion" in result.stdout


@pytest.mark.parametrize("kind", ["data", "experiment", "model"])
def test_validate_repository_config(kind: str) -> None:
    path = f"configs/{kind}.yaml"
    result = _run_cli("validate-config", path, "--kind", kind)
    assert result.returncode == 0, result.stderr
    assert f"Valid {kind} configuration: {path}" in result.stdout


def test_repository_energy_density() -> None:
    # Energy density has its own loader and is not a validate-config kind.
    assert load_energy_density(Path("configs/energy_density.yaml"))


def test_validate_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "missing.yaml"
    result = _run_cli("validate-config", str(path), "--kind", "model")
    assert result.returncode != 0
    assert str(path) in result.stderr


def test_validate_requires_kind() -> None:
    result = _run_cli("validate-config", "configs/data.yaml")
    assert result.returncode == 2
    assert "--kind" in result.stderr


@pytest.mark.parametrize("command", ["extract-features", "fit-detector", "evaluate-portion", "fit-portion"])
def test_cache_rebuild_is_only_available_to_cache_writers(command: str) -> None:
    result = _run_cli(command, "--help")
    assert result.returncode == 0, result.stderr
    assert ("--rebuild-cache" in result.stdout) == (command in {"extract-features", "fit-detector"})
