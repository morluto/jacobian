import json
from collections.abc import Mapping

import pytest
import sympy as sp

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.ore_algebras._models import DifferentialOreOperator
from jacobian.math.ore_algebras.first_order_lclm._tools import TOOLS
from jacobian.math.ore_algebras.first_order_lclm.operations import (
    differential_first_order_lclm,
)
from jacobian.math.ore_algebras.operations import differential_operator_multiply
from jacobian.math.polynomials._conversions import rational_function_to_sympy


def _coefficient(
    terms: list[tuple[int, int]],
    *,
    denominator: Mapping[str, object] | None = None,
) -> dict[str, object]:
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
        "denominator": denominator
        or {"terms": [{"coefficient": {"num": 1, "den": 1}, "exponents": [0]}]},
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


@pytest.mark.parametrize("swap", [False, True])
def test_absent_constant_coefficient_is_zero(swap: bool) -> None:
    derivative = _operator((1, [(0, 1)]))
    plus_one = _operator((0, [(0, 1)]), (1, [(0, 1)]))
    left, right = (plus_one, derivative) if swap else (derivative, plus_one)
    result = differential_first_order_lclm(left, right)
    expected = _operator((1, [(0, 1)]), (2, [(0, 1)]))
    assert (result.left, result.right) == (left, right)
    assert result.common_left_multiple == expected
    assert (
        differential_operator_multiply(result.left_multiplier, left).product == expected
    )
    assert (
        differential_operator_multiply(result.right_multiplier, right).product
        == expected
    )


def test_weyl_relation_xd_equals_dx_minus_one() -> None:
    x = sp.Symbol("x")
    f = sp.Function("f")(x)
    multiplication_by_x = _operator((0, [(1, 1)]))
    derivative = _operator((1, [(0, 1)]))

    dx = differential_operator_multiply(derivative, multiplication_by_x).product
    xd = differential_operator_multiply(multiplication_by_x, derivative).product

    assert [term.order for term in dx.terms] == [0, 1]
    assert [term.order for term in xd.terms] == [1]
    assert sp.simplify(_action(xd, f, x) - _action(dx, f, x) + f) == 0


def test_first_order_lclm_witnesses_both_products_and_is_minimal() -> None:
    left = _operator((0, [(1, -1)]), (1, [(0, 1)]))
    right = _operator((0, [(1, 1)]), (1, [(0, 1)]))

    result = differential_first_order_lclm(left, right)
    left_product = differential_operator_multiply(
        result.left_multiplier, result.left
    ).product
    right_product = differential_operator_multiply(
        result.right_multiplier, result.right
    ).product

    assert left_product == right_product == result.common_left_multiple
    x = sp.Symbol("x")
    # Apply both compositions to an arbitrary function, including
    # derivatives of the inner coefficients.
    f = sp.Function("f")(x)
    common = _action(result.common_left_multiple, f, x)
    for multiplier, source in (
        (result.left_multiplier, left),
        (result.right_multiplier, right),
    ):
        assert sp.simplify(_action(multiplier, _action(source, f, x), x) - common) == 0
    assert result.common_left_multiple.order == 2
    assert sp.simplify(_action(result.common_left_multiple, sp.exp(x**2 / 2), x)) == 0
    assert (
        sp.simplify(_action(result.common_left_multiple, sp.exp(-(x**2) / 2), x)) == 0
    )
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_proportional_inputs_have_order_one_lclm() -> None:
    left = _operator((0, [(1, -1)]), (1, [(0, 1)]))
    right = _operator((0, [(1, -2)]), (1, [(0, 2)]))

    result = differential_first_order_lclm(left, right)

    assert result.common_left_multiple == left
    assert result.common_left_multiple.order == 1
    assert (
        differential_operator_multiply(result.left_multiplier, left).product
        == differential_operator_multiply(result.right_multiplier, right).product
        == left
    )


def test_first_order_lclm_rejects_nonpolynomial_coefficients_and_wrong_order() -> None:
    rational_denominator = {
        "terms": [
            {"coefficient": {"num": 1, "den": 1}, "exponents": [1]},
            {"coefficient": {"num": 1, "den": 1}, "exponents": [0]},
        ]
    }
    first_order = _operator((0, [(0, -1)]), (1, [(0, 1)]))
    payload = first_order.model_dump()
    payload["terms"][0]["coefficient"] = _coefficient(
        [(0, -1)], denominator=rational_denominator
    )
    rational = DifferentialOreOperator.model_validate(payload)
    with pytest.raises(OperationDomainValidationError) as exc_info:
        differential_first_order_lclm(rational, first_order)
    assert (
        exc_info.value.errors()[0]["type"]
        == "ore_algebra.first_order_lclm_polynomial_domain"
    )

    # A common factor is noncanonical even though the quotient is 1.
    payload["terms"][0]["coefficient"] = _coefficient(
        [(1, 1), (0, 1)], denominator=rational_denominator
    )
    malformed = DifferentialOreOperator.model_validate(payload)
    with pytest.raises(OperationDomainValidationError) as exc_info:
        differential_first_order_lclm(malformed, first_order)
    assert (
        exc_info.value.errors()[0]["type"]
        == "ore_algebra.first_order_lclm_noncanonical_coefficient"
    )

    second_order = _operator((0, [(0, 1)]), (2, [(0, 1)]))
    with pytest.raises(OperationDomainValidationError) as exc_info:
        differential_first_order_lclm(second_order, second_order)
    assert exc_info.value.errors()[0]["type"] == "ore_algebra.first_order_lclm_request"


def test_catalog_example_returns_its_declared_lclm_value() -> None:
    tool = next(
        item
        for item in TOOLS
        if item.operation_id == "ore.differential.operator.first_order_lclm.compute"
    )
    request = tool.request_type.model_validate_json(json.dumps(tool.examples[0].input))
    result = tool.run(request)
    assert result.common_left_multiple.order == 2


def test_lclm_product_preflight_does_not_repeat_generic_multiply_admission() -> None:
    left = _operator(
        (0, [(2, -71), (4, -83)]),
        (1, [(1, -97), (3, -61)]),
    )
    right = _operator(
        (0, [(0, -89), (1, -67), (4, 67)]),
        (1, [(1, -89), (3, -83), (4, 73)]),
    )
    # Integer fixture uses the reported coefficient pattern and stays in the
    # declared two-digit input envelope; operation preflight owns admission.
    result = differential_first_order_lclm(left, right)
    assert result.common_left_multiple.order == 2
