import subprocess
import sys
from pathlib import Path

import pytest

_CHECKER = Path(__file__).resolve().parents[2] / "scripts" / "check_conventions.py"


def run_checker(*paths: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, _CHECKER, *paths], capture_output=True, text=True, check=False)


@pytest.mark.parametrize(
    ("filename", "source", "rule"),
    [
        ("model.py", '# SPDX-License-Identifier: MIT\n"""Model."""', "CONV001"),
        ("__init__.py", '# Copyright 2025\n"Package."', "CONV002"),
        ("model.py", "x = 0\n# ----------", "CONV003"),
        ("model.py", "x = 0\n# === Metrics ===", "CONV003"),
    ],
)
def test_violation_reports_rule_and_line(tmp_path: Path, filename: str, source: str, rule: str) -> None:
    path = tmp_path / filename
    path.write_text(source, encoding="utf-8")
    result = run_checker(path)
    assert result.returncode == 1, result.stderr
    assert result.stdout.splitlines() == [result.stdout.strip()]
    assert result.stdout.startswith(f"{rule} {path}:2 ")


@pytest.mark.parametrize(
    ("filename", "source"),
    [
        ("__init__.py", ""),
        ("__init__.py", "# SPDX-License-Identifier: MIT\nfrom .model import Model  # noqa: F401"),
        ("model.py", 'def compute() -> None:\n    """Compute metrics."""'),
        ("model.py", "x = 1  # type: ignore[assignment]\n# y = x ** 2 - 3 * x + 1"),
        ("model.py", 'divider = "# --------"\nlabel = """\n# === Metrics ===\n"""'),
    ],
)
def test_allowed_source_passes_without_output(tmp_path: Path, filename: str, source: str) -> None:
    path = tmp_path / filename
    path.write_text(source, encoding="utf-8")
    result = run_checker(tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


def test_reports_unique_files_in_source_order(tmp_path: Path) -> None:
    nested = tmp_path / "nested"
    nested.mkdir()
    second = nested / "z.py"
    first = nested / "a.py"
    second.write_text("# =====\n", encoding="utf-8")
    first.write_text('# -----\n"Module."\n', encoding="utf-8")
    result = run_checker(second, tmp_path)
    assert result.returncode == 1, result.stderr
    assert [line.split(" ", 2)[:2] for line in result.stdout.splitlines()] == [
        ["CONV003", f"{first}:1"],
        ["CONV001", f"{first}:2"],
        ["CONV003", f"{second}:1"],
    ]
