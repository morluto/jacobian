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
    ),
)
def test_gcd_discovery_distinguishes_the_requested_ring(
    need: str, expected: str
) -> None:
    result = Catalog.open().match(OperationMatchRequest(need=need, limit=1))
    assert [match.operation_id for match in result.matches] == [expected]
