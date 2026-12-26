"""Static ownership contracts for pytest's configured default roots."""

from __future__ import annotations

import ast
import tomllib
from itertools import combinations
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).parents[2]
SPECIALIST_ROOTS = (
    PurePosixPath("tests/process"),
    PurePosixPath("tests/mcp"),
)
ORDINARY_OWNERS = frozenset(
    {"catalog", "cli", "dispatch", "integration", "math", "tooling"}
)


def _configured_testpaths() -> tuple[PurePosixPath, ...]:
    with (ROOT / "pyproject.toml").open("rb") as project_file:
        project = tomllib.load(project_file)
    configured = project["tool"]["pytest"]["ini_options"]["testpaths"]
    assert isinstance(configured, list)
    assert all(isinstance(path, str) for path in configured)
    return tuple(PurePosixPath(path) for path in configured)


def _overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    return left == right or left in right.parents or right in left.parents


def test_default_testpaths_are_normalized_existing_ordinary_roots() -> None:
    for relative in _configured_testpaths():
        assert not relative.is_absolute()
        assert relative.parts[:1] == ("tests",)
        assert "." not in relative.parts and ".." not in relative.parts
        assert (ROOT / relative).is_dir()

        owner = relative.parts[1:2]
        assert owner and owner[0] in ORDINARY_OWNERS


def test_default_testpaths_do_not_overlap_specialist_roots() -> None:
    configured = _configured_testpaths()

    assert all(
        not _overlap(default_root, specialist_root)
        for default_root in configured
        for specialist_root in SPECIALIST_ROOTS
    )


def test_default_testpaths_do_not_overlap_each_other() -> None:
    assert all(
        not _overlap(left, right)
        for left, right in combinations(_configured_testpaths(), 2)
    )


def _ownership_violations(tree: ast.Module, *, math: bool) -> list[str]:
    """Find uncollectable tests and imports that boot the product in the math lane."""
    forbidden = (
        # `jacobian.catalog.builtins` walks every owner-local `._tools` module
        # and compiles the whole declaration set, so importing it is exactly
        # the catalog boot this gate exists to keep out of the math lane.
        "jacobian.catalog.builtins",
        "jacobian.catalog.catalog",
        "jacobian.cli",
        "jacobian.dispatch",
        "jacobian.mcp",
    )
    violations: list[str] = []

    def visit(node: ast.AST, nested: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if nested and node.name.startswith("test_"):
                violations.append(f"{node.lineno}: nested test")
            nested = True
        if math and isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.Import):
                modules = tuple(alias.name for alias in node.names)
            elif node.module is not None:
                modules = (
                    node.module,
                    *(f"{node.module}.{alias.name}" for alias in node.names),
                )
            else:
                return
            if any(module.startswith(forbidden) for module in modules):
                violations.append(f"{node.lineno}: product import")
        # Neither an import statement nor a function definition can be inside
        # an expression. Keep exception handlers and match cases in the walk.
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, ast.expr):
                visit(child, nested)

    visit(tree, False)
    return violations


def test_math_tests_do_not_boot_complete_product_boundaries() -> None:
    """Check math imports and uncollectable nested tests across all lanes in one pass."""
    violations = []
    for path in sorted((ROOT / "tests").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        math = path.is_relative_to(ROOT / "tests/math")
        for detail in _ownership_violations(tree, math=math):
            violations.append(f"{path.relative_to(ROOT)}:{detail}")
    assert violations == []


def test_nested_test_function_check_rejects_an_uncollected_definition() -> None:
    tree = ast.parse("def helper():\n    def test_never_collected(): pass")
    assert _ownership_violations(tree, math=False) == ["2: nested test"]


@pytest.mark.parametrize(
    "statement",
    [
        "import jacobian.catalog.builtins",
        "import jacobian.catalog.builtins as builtins",
        "from jacobian.catalog.builtins import BUILTIN_TOOLS",
        "from jacobian.catalog import builtins",
        "from jacobian.catalog import builtins as all_tools",
        "from jacobian.catalog import models, builtins",
        "from jacobian.catalog import catalog",
        "from jacobian import cli",
        "from jacobian import dispatch as runtime",
        "from jacobian import mcp",
    ],
)
def test_product_boundary_check_rejects_all_import_forms(statement: str) -> None:
    assert _ownership_violations(ast.parse(statement), math=True) == [
        "1: product import"
    ]


@pytest.mark.parametrize(
    "statement",
    [
        "from jacobian.catalog import models",
        "from jacobian.catalog.models import OperationResourceAdmissionError",
        "from jacobian.math.topology import links",
    ],
)
def test_product_boundary_check_allows_contract_and_kernel_imports(
    statement: str,
) -> None:
    assert _ownership_violations(ast.parse(statement), math=True) == []
