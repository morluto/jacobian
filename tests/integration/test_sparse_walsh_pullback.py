"""Independent finite-assignment checks for sparse character pullback."""

from fractions import Fraction
from typing import Any

import pytest

from jacobian.catalog.catalog import Catalog
from jacobian.dispatch import invoke_operation


def _q(n: int, d: int = 1) -> dict[str, str]:
    return {"num": str(n), "den": str(d)}


def _pullback(
    polynomial: dict[str, Any], dimension: int, rows: list[list[int]], offset: list[int]
) -> list[dict[str, Any]]:
    result = invoke_operation(
        "boolean.walsh_polynomial.affine_pullback.compute",
        {
            "polynomial": polynomial,
            "affine_map": {
                "target_dimension": dimension,
                "rows": rows,
                "offset": offset,
            },
        },
        Catalog.open(),
    ).output
    assert set(result) == {"variable_count", "terms", "convention"}
    assert result["variable_count"] == dimension
    assert result["convention"] == "BOOLEAN_CHARACTERS"
    terms = result["terms"]
    assert isinstance(terms, list)
    return terms


@pytest.mark.parametrize("target_dimension", [2, 512])
def test_pullback_combines_phases_and_colliding_characters(
    target_dimension: int,
) -> None:
    terms = [((), 3, 1), ((0,), 1, 2), ((0, 1), 1, 1), ((0, 2), 2, 1), ((2, 3), 1, 1)]
    polynomial = {
        "variable_count": 4,
        "terms": [{"character": list(c), "coefficient": _q(n, d)} for c, n, d in terms],
    }
    last = target_dimension - 1
    output = _pullback(
        polynomial, target_dimension, [[last], [0], [last], [0]], [0, 0, 1, 0]
    )
    assert output == [
        {"character": [], "coefficient": _q(1)},
        {"character": [last], "coefficient": _q(1, 2)},
    ]
    # Enumerate the two active target bits (last, 0), low bit first.
    for y in range(4):
        x = [y & 1, y >> 1, (y & 1) ^ 1, y >> 1]
        source = sum(Fraction(n, d) * (-1) ** sum(x[i] for i in c) for c, n, d in terms)
        assignment = {last: y & 1, 0: y >> 1}
        assert source == sum(
            Fraction(int(t["coefficient"]["num"]), int(t["coefficient"]["den"]))
            * (-1) ** sum(assignment[i] for i in t["character"])
            for t in output
        )


def test_pullback_to_point_and_zero_polynomial_retain_zero_axes() -> None:
    polynomial = {
        "variable_count": 1,
        "terms": [
            {"character": [], "coefficient": _q(1)},
            {"character": [0], "coefficient": _q(1)},
        ],
    }
    assert _pullback(polynomial, 0, [[]], [1]) == []


@pytest.mark.parametrize("permuted", [False, True])
def test_256_coordinate_sparse_pullback(permuted: bool) -> None:
    n = 256
    polynomial = {
        "variable_count": n,
        "terms": [{"character": [], "coefficient": _q(1)}]
        + [{"character": [i], "coefficient": _q(1)} for i in range(n)],
    }
    rows = [[(i + 1) % n if permuted else i] for i in range(n)]
    offset = [i % 2 if permuted else 0 for i in range(n)]
    # The cyclic shift moves odd source indices to even destinations, including 0.
    assert _pullback(polynomial, n, rows, offset) == [
        {"character": [], "coefficient": _q(1)},
        *[
            {"character": [j], "coefficient": _q(-1 if permuted and j % 2 == 0 else 1)}
            for j in range(n)
        ],
    ]
