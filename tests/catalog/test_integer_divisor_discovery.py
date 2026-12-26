"""Divisor search must respect the requested result and coefficient domain."""

from __future__ import annotations

import pytest

from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import OperationMatchRequest


@pytest.mark.parametrize(
    ("need", "expected"),
    (
        ("greatest common divisor of two exact integers", "integer.compute.gcd"),
        ("greatest common divisor of two signed integers", "integer.compute.gcd"),
        ("compute integer gcd", "integer.compute.gcd"),
        ("extended gcd with Bezout coefficients", "integer.compute.extended_gcd"),
        (
            "greatest common divisor of two univariate polynomials",
            "polynomial.compute.gcd",
        ),
        (
            "greatest common divisor of integer polynomials with integer coefficients",
            "polynomial.integer.compute.gcd",
        ),
        (
            "greatest common divisor of two multivariate polynomials over QQ",
            "polynomial.multivariate.gcd.compute",
        ),
        ("greatest common right divisor of Ore operators", "ore.operator.gcrd.compute"),
        *(
            (f"{verb} {noun}", f"integer.compute.{operation}")
            for verb, operation in (
                ("list", "divisors"),
                ("enumerate", "divisors"),
                ("count", "divisor_count"),
                ("sum", "divisor_sum"),
            )
            for noun in ("positive divisors", "the positive divisors")
        ),
        ("positive divisors", "integer.compute.divisors"),
        ("return every positive divisor of an integer", "integer.compute.divisors"),
        ("return the sum of all positive divisors", "integer.compute.divisor_sum"),
    ),
)
def test_divisor_discovery_respects_result_and_domain(need: str, expected: str) -> None:
    result = Catalog.open().match(OperationMatchRequest(need=need, limit=1))
    assert [match.operation_id for match in result.matches] == [expected]


def test_aliquot_sum_does_not_select_the_complete_divisor_sum() -> None:
    result = Catalog.open().match(OperationMatchRequest(need="aliquot sum"))
    assert "integer.compute.divisor_sum" not in {m.operation_id for m in result.matches}


def test_prime_field_system_discovery_surfaces_applicable_primitives() -> None:
    matches = (
        Catalog.open()
        .match(
            OperationMatchRequest(
                need="Solve Ax=b over GF(2), returning a particular solution and nullspace basis, or a left-nullspace inconsistency certificate.",
                limit=5,
            )
        )
        .matches
    )
    ids = [match.operation_id for match in matches]
    assert set(ids[:2]) == {
        "prime_field.matrix.nullspace.compute",
        "prime_field.matrix.rref.compute",
    }
