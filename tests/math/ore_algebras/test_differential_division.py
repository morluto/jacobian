import json
from collections.abc import Callable
from typing import Any

import pytest
import sympy as sp

from jacobian.catalog.models import MathTool, OperationDomainValidationError
from jacobian.math.ore_algebras._models import DifferentialOreOperator
from jacobian.math.ore_algebras.differential_left_division._models import (
    DifferentialLeftDivisionRequest,
    DifferentialLeftDivisionResult,
)
from jacobian.math.ore_algebras.differential_left_division._tools import (
    TOOLS as LEFT_TOOLS,
)
from jacobian.math.ore_algebras.differential_left_division.operations import (
    differential_operator_left_divide_monic,
)
from jacobian.math.ore_algebras.differential_right_division._models import (
    DifferentialRightDivisionRequest,
    DifferentialRightDivisionResult,
)
from jacobian.math.ore_algebras.differential_right_division._tools import (
    TOOLS as RIGHT_TOOLS,
)
from jacobian.math.ore_algebras.differential_right_division.operations import (
    differential_operator_right_divide_monic,
)
from jacobian.math.ore_algebras.operations import (
    differential_operator_add,
    differential_operator_multiply,
)
from jacobian.math.polynomials._conversions import rational_function_to_sympy


def _coefficient(terms: list[tuple[int, int]]) -> dict[str, object]:
    return {
        "domain": "QQ",
        "variables": ["x"],
        "numerator": {
            "terms": [
                {
                    "coefficient": {"num": value, "den": 1},
                    "exponents": [degree],
                }
                for degree, value in sorted(terms, reverse=True)
                if value
            ]
        },
        "denominator": {
            "terms": [{"coefficient": {"num": 1, "den": 1}, "exponents": [0]}]
        },
    }


def _operator(*terms: tuple[int, list[tuple[int, int]]]) -> DifferentialOreOperator:
    return DifferentialOreOperator.model_validate(
        {
            "variable": "x",
            "terms": [
                {"order": order, "coefficient": _coefficient(coefficient)}
                for order, coefficient in terms
            ],
        }
    )


def _action(
    operator: DifferentialOreOperator, function: sp.Expr, x: sp.Symbol
) -> sp.Expr:
    return sum(
        rational_function_to_sympy(term.coefficient, symbols=(x,))
        * sp.diff(function, x, term.order)
        for term in operator.terms
    )


type Divide = Callable[
    [DifferentialOreOperator, DifferentialOreOperator | dict[str, Any]],
    DifferentialLeftDivisionResult | DifferentialRightDivisionResult,
]

both_sides = pytest.mark.parametrize(
    "divide",
    (differential_operator_left_divide_monic, differential_operator_right_divide_monic),
)


@both_sides
def test_published_division_reconstructs_in_the_declared_order(divide: Divide) -> None:
    x = sp.Symbol("x")
    divisor = _operator((0, [(1, 1)]), (1, [(0, 1)]))
    left = divide is differential_operator_left_divide_monic
    if left:
        (tool,) = LEFT_TOOLS
        assert tool.operation_id == "ore.differential.operator.left_division.compute"
        assert tool.request_type is DifferentialLeftDivisionRequest
        assert tool.result_type is DifferentialLeftDivisionResult
        dividend = _operator(
            (0, [(1, 1), (0, 1)]), (1, [(2, 1), (0, 2)]), (2, [(1, 1)])
        )
        quotient = _operator((0, [(0, 1)]), (1, [(1, 1)]))
        remainder = _operator((0, [(0, 1)]))
    else:
        (tool,) = RIGHT_TOOLS
        assert tool.operation_id == "ore.differential.operator.right_division.compute"
        assert tool.request_type is DifferentialRightDivisionRequest
        assert tool.result_type is DifferentialRightDivisionResult
        dividend = _operator((0, [(1, 1)]), (2, [(0, 1)]))
        quotient = _operator((0, [(1, -1)]), (1, [(0, 1)]))
        remainder = _operator((0, [(0, -1), (1, 1), (2, 1)]))
    assert isinstance(tool, MathTool)
    result = divide(dividend, divisor)
    request = tool.request_type.model_validate_json(json.dumps(tool.examples[0].input))
    assert tool.run(request) == result
    assert (result.dividend, result.divisor) == (dividend, divisor)
    assert (result.quotient, result.remainder) == (quotient, remainder)

    outer, inner = (divisor, quotient) if left else (quotient, divisor)
    product = differential_operator_multiply(outer, inner).product
    assert differential_operator_add(product, remainder).sum == dividend
    assert differential_operator_multiply(inner, outer).product != product
    for degree in range(9):
        polynomial = x**degree
        assert (
            sp.expand(
                _action(dividend, polynomial, x)
                - _action(outer, _action(inner, polynomial, x), x)
                - _action(remainder, polynomial, x)
            )
            == 0
        )


def test_right_orientation_differs_from_left_factor_order() -> None:
    x = sp.Symbol("x")
    derivative = _operator((1, [(0, 1)]))
    divisor = _operator((0, [(1, 1)]), (1, [(0, 1)]))
    dividend = _operator((0, [(0, 1)]), (1, [(1, 1)]), (2, [(0, 1)]))

    result = differential_operator_right_divide_monic(dividend, divisor)

    assert result.quotient == derivative
    assert result.remainder.terms == ()
    left_product = differential_operator_multiply(divisor, derivative).product
    assert left_product != dividend
    assert (
        sp.expand(
            _action(dividend, x**3, x)
            - _action(result.quotient, _action(divisor, x**3, x), x)
        )
        == 0
    )


def test_identity_division_at_carrier_degree_bound_is_admitted() -> None:
    identity = _operator((0, [(64, 1)]), (5, [(0, 1)]))
    result = differential_operator_right_divide_monic(identity, identity)
    assert result.quotient == _operator((0, [(0, 1)]))
    assert result.remainder == _operator()


def test_inexpensive_divisions_are_not_rejected_by_ambient_input_ceilings() -> None:
    fifth_order = _operator((5, [(0, 1)]))
    divided = differential_operator_right_divide_monic(fifth_order, fifth_order)
    assert divided.quotient == _operator((0, [(0, 1)]))
    assert divided.remainder == _operator()

    cubic_coefficient = _operator((0, [(3, 1)]))
    divided = differential_operator_right_divide_monic(
        cubic_coefficient, _operator((0, [(0, 1)]))
    )
    assert divided.quotient == cubic_coefficient
    assert divided.remainder == _operator()


@both_sides
def test_zero_lower_order_and_order_zero_divisors_compose(divide: Divide) -> None:
    dividend = _operator((0, [(2, 1)]), (1, [(0, 1)]))
    lower_order_divisor = _operator((2, [(0, 1)]))
    one = _operator((0, [(0, 1)]))
    zero = _operator()

    lower = divide(dividend, lower_order_divisor)
    assert lower.quotient == zero
    assert lower.remainder == dividend
    by_one = divide(dividend, one)
    assert by_one.quotient == dividend
    assert by_one.remainder == zero
    zero_dividend = divide(zero, lower_order_divisor)
    assert zero_dividend.quotient == zero_dividend.remainder == zero


@both_sides
def test_divisor_and_coefficient_contracts_are_explicit(divide: Divide) -> None:
    dividend = _operator((1, [(0, 1)]))
    with pytest.raises(OperationDomainValidationError):
        divide(
            dividend,
            _operator((0, [(1, 1)]), (1, [(0, 2)])),
        )
    rational_coefficient = {
        "domain": "QQ",
        "variables": ["x"],
        "numerator": {
            "terms": [{"coefficient": {"num": 1, "den": 2}, "exponents": [0]}]
        },
        "denominator": {
            "terms": [{"coefficient": {"num": 1, "den": 1}, "exponents": [0]}]
        },
    }
    with pytest.raises(OperationDomainValidationError):
        divide(
            DifferentialOreOperator.model_validate(
                {"terms": [{"order": 1, "coefficient": rational_coefficient}]}
            ),
            _operator((1, [(0, 1)])),
        )
    with pytest.raises(OperationDomainValidationError):
        divide(dividend, {"terms": []})
