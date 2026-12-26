"""Exact Gaussian polynomial moment operation contracts."""

import json
from fractions import Fraction

import pytest

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.number_theory.number_fields import GaussianRational
from jacobian.math.probability._gaussian import (
    MAX_GAUSSIAN_EXPANSION_PATHS,
    GaussianPolynomial,
    GaussianPolynomialTerm,
)
from jacobian.math.probability._gaussian import (
    GaussianPolynomialMomentResult as Moment,
)
from jacobian.math.probability._gaussian_inputs import (
    CanonicalGaussianPolynomialMomentRequest as Request,
)
from jacobian.math.probability._tools import finite_probability_operations

_OPERATION = next(
    operation
    for operation in finite_probability_operations()
    if operation.operation_id == "probability.gaussian_polynomial.moment.compute"
)


def _term(exponents: tuple[int, ...], imag: int = 0) -> GaussianPolynomialTerm:
    return GaussianPolynomialTerm(
        coefficient=GaussianRational(
            real=CanonicalRational(num=1, den=1),
            imaginary=CanonicalRational(num=imag, den=1),
        ),
        exponents=exponents,
    )


def test_gaussian_moment_example_round_trips_as_trusted_result() -> None:
    request = Request.model_validate_json(json.dumps(_OPERATION.examples[0].input))
    result: Moment = _OPERATION.run(request)
    assert result.moment.as_fractions() == (Fraction(2), Fraction(0))
    assert [r.gaussian_moment_factor for r in result.contractions] == [1, 0, 1]
    assert Moment.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize(
    ("order", "expected"), [(2, (1, 2)), (16, (-527 * 2027025, 336 * 2027025))]
)
def test_complex_linear_form_moment(order: int, expected: tuple[int, int]) -> None:
    # X + (1+i)Y has second moment 1+2i and sixteenth moment 15!! (1+2i)^8.
    polynomial = GaussianPolynomial(
        variable_count=2, terms=(_term((0, 1), 1), _term((1, 0)))
    )
    result: Moment = _OPERATION.run(Request(polynomial=polynomial, order=order))
    assert result.moment.as_fractions() == tuple(map(Fraction, expected))
    assert result.expansion_path_count == 2**order
    assert result.expanded_monomial_count == order + 1


def test_expansion_bound_is_admitted_at_operation_time() -> None:
    polynomial = GaussianPolynomial(
        variable_count=2,
        terms=(_term((0, 0)), _term((0, 1)), *(_term((i, 0)) for i in range(1, 9))),
    )
    request = Request(polynomial=polynomial, order=6)

    assert len(polynomial.terms) ** request.order > MAX_GAUSSIAN_EXPANSION_PATHS
    with pytest.raises(OperationDomainValidationError) as exc_info:
        _OPERATION.run(request)
    assert (
        exc_info.value.errors()[0]["type"]
        == "probability.gaussian.expansion_path_bound"
    )
