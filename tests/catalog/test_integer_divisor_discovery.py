from __future__ import annotations

import pytest

from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import OperationMatchRequest


def test_positive_divisor_search_distinguishes_the_requested_result() -> None:
    catalog = Catalog.open()
    for verb, expected in (
        ("list", "integer.compute.divisors"),
        ("enumerate", "integer.compute.divisors"),
        ("sum", "integer.compute.divisor_sum"),
        ("count", "integer.compute.divisor_count"),
    ):
        for noun in ("positive divisors", "the positive divisors"):
            result = catalog.match(
                OperationMatchRequest(need=f"{verb} {noun}", limit=1)
            )
            assert [match.operation_id for match in result.matches] == [expected], (
                verb,
                noun,
            )


@pytest.mark.parametrize(
    ("need", "expected"),
    (
        ("positive divisors", "integer.compute.divisors"),
        ("return every positive divisor of an integer", "integer.compute.divisors"),
        ("return the sum of all positive divisors", "integer.compute.divisor_sum"),
    ),
)
def test_complete_divisor_names_select_the_requested_postcondition(
    need: str, expected: str
) -> None:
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
    assert "prime_field.matrix.rref.compute" in ids[:3]
