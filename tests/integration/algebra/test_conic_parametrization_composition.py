"""Cross-owner composition for rational conic coordinate functions."""

import json

import pytest

from jacobian._exact import CanonicalRational
from jacobian.math.geometry.algebraic_curves._models import (
    RationalConicParametrizationRequest,
    RationalConicParametrizationResult,
)
from jacobian.math.geometry.algebraic_curves._tools import (
    compute_rational_conic_parametrization,
)
from jacobian.math.matrices.symbolic._models import (
    SymbolicDeterminantRequest,
)
from jacobian.math.matrices.symbolic.operations import symbolic_determinant
from jacobian.math.polynomials.maps._models import EvalRequest, VariablePoint
from jacobian.math.polynomials.maps.operations import evaluate_polynomial
from jacobian.math.polynomials.values import (
    RationalPolynomial,
    RationalPolynomialTerm,
    SparseRationalPolynomial,
)


def _integer(value: int) -> CanonicalRational:
    return CanonicalRational.from_integer_ratio(value, 1)


@pytest.fixture(scope="module")
def circle_chart() -> RationalConicParametrizationResult:
    source = RationalPolynomial(
        variables=("x", "y"),
        polynomial=SparseRationalPolynomial(
            terms=(
                RationalPolynomialTerm(coefficient=_integer(1), exponents=(2, 0)),
                RationalPolynomialTerm(coefficient=_integer(1), exponents=(0, 2)),
                RationalPolynomialTerm(coefficient=_integer(-1), exponents=(0, 0)),
            )
        ),
    )
    point = VariablePoint(variables=source.variables, values=(_integer(1), _integer(0)))
    typed = RationalConicParametrizationRequest(
        polynomial=source, point=point, parameter="t"
    )
    request = RationalConicParametrizationRequest.model_validate_json(
        typed.model_dump_json()
    )
    assert request == typed
    chart = compute_rational_conic_parametrization(request)
    assert chart.source_polynomial == source
    return chart


def test_conic_coordinate_serialization_is_a_symbolic_matrix_entry(
    circle_chart: RationalConicParametrizationResult,
) -> None:
    payload = circle_chart.model_dump(mode="json")
    for wire, coordinate in zip(
        payload["coordinates"], circle_chart.coordinates, strict=True
    ):
        request = SymbolicDeterminantRequest.model_validate_json(
            json.dumps({"matrix": {"variables": ["t"], "entries": [[wire]]}})
        )
        assert request.matrix.entries[0][0] == coordinate
        assert (
            symbolic_determinant(request.matrix.entries, request.matrix.variables)
            == coordinate
        )


def test_exceptional_point_serialization_evaluates_on_its_source_conic(
    circle_chart: RationalConicParametrizationResult,
) -> None:
    payload = circle_chart.model_dump(mode="json")
    request = EvalRequest.model_validate_json(
        json.dumps(
            {
                "polynomial": payload["source_polynomial"],
                "point": payload["exceptional_point"],
            }
        )
    )
    assert request.point == circle_chart.exceptional_point
    assert request.point.variables == ("x", "y")
    assert request.point.values == (_integer(1), _integer(0))
    assert request.polynomial == circle_chart.source_polynomial
    assert evaluate_polynomial(request.polynomial, request.point).value == _integer(0)
