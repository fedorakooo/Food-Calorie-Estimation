import argparse
import ast
import io
import re
import tokenize
from collections.abc import Iterator
from pathlib import Path

_SEPARATOR = re.compile(r"([-=_*#~─━])\1{2,}(?:\s+.+?\s+\1{3,})?")


def check_file(path: Path) -> Iterator[tuple[int, str, str]]:
    with tokenize.open(path) as stream:
        source = stream.read()
    module = ast.parse(source, filename=str(path))
    if ast.get_docstring(module, clean=False) is not None:
        line = module.body[0].lineno
        if path.name == "__init__.py":
            yield line, "CONV002", "Package docstring in __init__.py. Remove the package docstring."
        else:
            yield line, "CONV001", "Module docstring. Remove the module docstring."

    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and _SEPARATOR.fullmatch(token.string[1:].strip()):
            yield token.start[0], "CONV003", "Decorative separator comment. Replace it with a blank line."


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Python source conventions.")
    parser.add_argument("paths", nargs="+", type=Path)
    paths: list[Path] = parser.parse_args().paths
    files: set[Path] = set()
    for path in paths:
        if path.is_dir():
            files.update(path.rglob("*.py"))
        elif path.is_file() and path.suffix == ".py":
            files.add(path)
        else:
            parser.error(f"Expected a Python file or directory: {path}")

    failed = False
    for path in sorted(files):
        for line, rule, reason in sorted(check_file(path)):
            print(f"{rule} {path}:{line} {reason}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
