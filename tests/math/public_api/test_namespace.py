"""Root domain compatibility and unique owners across the native math tree."""

from __future__ import annotations

import importlib
from pathlib import Path

from tests.math.public_api._exports import assert_public_exports

import jacobian
from jacobian import math as math_namespace

ROOT_MATH_DOMAINS = (
    "analysis",
    "cluster_algebras",
    "coalgebras",
    "combinatorics",
    "crossed_products",
    "dynamics",
    "finite_categories",
    "finite_dim_algebras",
    "finite_fields",
    "finite_semigroups",
    "function_fields",
    "gauge",
    "geometry",
    "graphs",
    "groups",
    "lattices",
    "logic",
    "matrices",
    "number_theory",
    "optimization",
    "polynomials",
    "probability",
    "quaternions",
    "topology",
    "universal_algebra",
)


def test_root_namespace_stays_minimal() -> None:
    assert jacobian.__all__ == []
    assert not hasattr(jacobian, "VerificationResult")


def test_advertised_domains_resolve_to_their_packages() -> None:
    assert_public_exports(math_namespace, ROOT_MATH_DOMAINS)
    assert set(math_namespace.__all__) == math_namespace._SUBMODULES
    for domain in math_namespace.__all__:
        module = importlib.import_module(f"jacobian.math.{domain}")
        assert getattr(math_namespace, domain) is module
        assert hasattr(module, "__all__"), domain


def test_native_exports_are_public_resolvable_and_uniquely_owned() -> None:
    math_root = Path(__file__).parents[3] / "src" / "jacobian" / "math"
    owners: dict[object, str] = {}
    for path in sorted(math_root.rglob("__init__.py")):
        if path.parent == math_root:
            continue
        module = importlib.import_module(
            "jacobian.math." + ".".join(path.parent.relative_to(math_root).parts)
        )
        names = getattr(module, "__all__", ())
        assert len(names) == len(set(names)), module.__name__
        for name in names:
            location = f"{module.__name__}.{name}"
            assert not name.startswith("_"), location
            assert not name.endswith(("Request", "Input")), location
            value = getattr(module, name)
            if callable(value):
                assert value not in owners, (location, owners[value])
                owners[value] = location
