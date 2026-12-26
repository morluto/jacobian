"""Required public API for jacobian.math.number_theory.diophantine_approximation."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.number_theory import diophantine_approximation


def test_required_public_api_symbols() -> None:
    expected = (
        "continued_fraction",
        "convergents",
        "nearest_integer_distance",
        "range_profile",
        "record_minima",
        "scaled_floor",
        "simultaneous_product",
        "solve_pell",
    )
    assert_public_exports(diophantine_approximation, expected)
