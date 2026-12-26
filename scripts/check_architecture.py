import argparse
import ast
import sys
from collections.abc import Iterator
from importlib.util import resolve_name
from pathlib import Path

PACKAGE = "food_calorie_estimation"
ENTRY_POINTS = {"demo", "cli"}
ORCHESTRATION = ENTRY_POINTS | {"pipelines"}
MODELS = {"calorie_model", "portion_model", "portion_simulation"}
LAYERS = ORCHESTRATION | MODELS | {"vision", "models", "tests", "scripts", "config", "data"}
RULES = {
    "data": ("ARCH003", ORCHESTRATION | MODELS | {"vision", "models"}),
    "vision": ("ARCH004", ORCHESTRATION),
    **{model: ("ARCH005", ORCHESTRATION) for model in MODELS},
    "pipelines": ("ARCH006", ENTRY_POINTS),
}


def module_name(path: Path) -> str:
    module = path.with_suffix("")
    if module.name == "__init__":
        module = module.parent
    return ".".join(module.parts)


def imports(path: Path, source: str, modules: set[str]) -> Iterator[tuple[str, int]]:
    package = source if path.name == "__init__.py" else source.rpartition(".")[0]
    tree = ast.parse(path.read_bytes(), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, node.lineno
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                candidate = f"{base}.{alias.name}"
                # A from-import can name either a submodule or an attribute.
                is_layer = base == PACKAGE and alias.name in LAYERS
                target = candidate if candidate in modules or is_layer else base
                yield target, node.lineno


def violation(source: str, target: str) -> str | None:
    root, _, rest = target.partition(".")
    layer = rest.partition(".")[0]
    if root in {"tests", "scripts"} or (root == PACKAGE and layer in {"tests", "scripts"}):
        return "ARCH007"
    if root != PACKAGE:
        return None
    origin = source.removeprefix(PACKAGE + ".").partition(".")[0]
    if origin == "config":
        return "ARCH002"
    rule = RULES.get(origin)
    if rule and layer in rule[1]:
        return rule[0]
    return None


def cycles(graph: dict[str, dict[str, int]]) -> Iterator[list[str]]:
    visited: set[str] = set()
    active: list[str] = []

    def visit(source: str) -> Iterator[list[str]]:
        if source in active:
            yield active[active.index(source) :] + [source]
        elif source not in visited:
            visited.add(source)
            active.append(source)
            for target in graph[source]:
                yield from visit(target)
            active.pop()

    for source in graph:
        yield from visit(source)


def check(root: Path) -> Iterator[str]:
    paths = {module_name(p.relative_to(root)): p for p in sorted((root / PACKAGE).rglob("*.py"))}
    if not paths:
        raise SystemExit(f"No Python modules found under {root / PACKAGE}")
    modules = set(paths)
    graph: dict[str, dict[str, int]] = {name: {} for name in paths}
    for source, path in paths.items():
        for target, line in imports(path, source, modules):
            if rule := violation(source, target):
                yield (
                    f"{rule} {path}:{line} {source} cannot import {target}. "
                    "Move the dependency to the caller or extract a shared helper."
                )
            if target in modules:
                graph[source].setdefault(target, line)

    for cycle in cycles(graph):
        for source, target in zip(cycle[:-1], cycle[1:], strict=True):
            yield (
                f"ARCH001 {paths[source]}:{graph[source][target]} Import cycle: {' -> '.join(cycle)}. "
                "Break the cycle by moving shared code to an independent module."
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Check static import boundaries.")
    parser.add_argument("src", type=Path)
    problems = list(check(parser.parse_args().src))
    for problem in problems:
        print(problem, file=sys.stderr)
    return int(bool(problems))


if __name__ == "__main__":
    sys.exit(main())
