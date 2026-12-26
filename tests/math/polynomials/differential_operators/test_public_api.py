"""Native public API contract for differential operators."""

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.polynomials import differential_operators


def test_required_public_api_symbols() -> None:
    expected = (
        "ConstantCoefficientDifferentialOperator",
        "DifferentialOperatorTerm",
        "apply_constant_coefficient_differential_operator",
    )
    assert_public_exports(differential_operators, expected)
