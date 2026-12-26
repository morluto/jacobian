import pytest

from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.dynamics.arithmetic import polynomial_from_coefficients
from jacobian.math.dynamics.arithmetic._models import (
    DynatomicPolynomialRequest,
    MapIterateRequest,
)
from jacobian.math.dynamics.arithmetic._tools import (
    compute_dynatomic_polynomial,
    compute_map_iterate,
)


@pytest.mark.parametrize(
    ("coefficients", "n"),
    [((0, 0, 10**127), 10), ((10**127,) * 3, 9)],
    ids=["monomial", "dense"],
)
def test_iterate_height_rejects_oversized_coefficients(
    coefficients: tuple[int, ...], n: int
) -> None:
    request = MapIterateRequest(
        polynomial=polynomial_from_coefficients(coefficients), n=n
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compute_map_iterate(request)
    assert (
        exc_info.value.errors()[0]["type"]
        == "arithmetic_dynamics.iterate_coefficient_growth_exceeds_bound"
    )


def test_near_boundary_monomial_remains_admitted() -> None:
    source = polynomial_from_coefficients((0, 0, 10**30))
    result = compute_map_iterate(MapIterateRequest(polynomial=source, n=10))
    # Iterating cx² gives c^(2^n-1) x^(2^n).
    (term,) = result.polynomial.polynomial.terms
    assert result.degree == 1024
    assert term.exponents == (1024,)
    assert term.coefficient.as_fraction() == 10 ** (30 * 1023)


def test_dynatomic_request_checks_each_required_iterate() -> None:
    source = polynomial_from_coefficients((0, 0, 10**127))
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compute_dynatomic_polynomial(DynatomicPolynomialRequest(polynomial=source, n=9))
    assert (
        exc_info.value.errors()[0]["type"]
        == "arithmetic_dynamics.iterate_coefficient_growth_exceeds_bound"
    )
