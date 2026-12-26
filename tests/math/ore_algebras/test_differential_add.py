import json
from fractions import Fraction

import pytest

from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.ore_algebras._models import (
    DifferentialOperatorAddRequest,
    DifferentialOreOperator,
)
from jacobian.math.ore_algebras._tools import TOOLS
from jacobian.math.ore_algebras.operations import (
    differential_operator_add,
    differential_operator_apply,
)
from jacobian.math.polynomials.values import RationalFunction


def _rf(
    numerator: tuple[tuple[int | Fraction, int], ...],
    denominator: tuple[tuple[int, int], ...] = ((1, 0),),
) -> RationalFunction:
    def _part(terms: tuple[tuple[int | Fraction, int], ...]) -> dict[str, object]:
        return {
            "terms": [
                {
                    "coefficient": {
                        "num": Fraction(coefficient).numerator,
                        "den": Fraction(coefficient).denominator,
                    },
                    "exponents": [exponent],
                }
                for coefficient, exponent in sorted(
                    terms, key=lambda term: term[1], reverse=True
                )
            ]
        }

    return RationalFunction.model_validate(
        {
            "domain": "QQ",
            "variables": ["x"],
            "numerator": _part(numerator),
            "denominator": _part(denominator),
        }
    )


def _operator(
    terms: tuple[tuple[int, RationalFunction], ...],
) -> DifferentialOreOperator:
    return DifferentialOreOperator.model_validate(
        {
            "variable": "x",
            "terms": [
                {"order": order, "coefficient": coefficient}
                for order, coefficient in terms
            ],
        }
    )


def test_differential_sum_matches_independent_action_and_serializes() -> None:
    left = _operator(((0, _rf(((1, 0),), ((1, 1), (1, 0)))), (1, _rf(((1, 1),)))))
    right = _operator(((0, _rf(((1, 0),), ((1, 2), (1, 0)))), (2, _rf(((2, 0),)))))
    function = _rf(((1, 0),), ((1, 2), (1, 0)))

    result = differential_operator_add(left, right)

    assert (result.left, result.right) == (left, right)
    combined = _rf(((1, 2), (1, 1), (2, 0)), ((1, 3), (1, 2), (1, 1), (1, 0)))
    assert result.sum == _operator(
        ((0, combined), (1, _rf(((1, 1),))), (2, _rf(((2, 0),))))
    )
    restored = type(result).model_validate_json(result.model_dump_json())
    assert restored == result
    # For f = 1/u, u = x²+1, f' = -2x/u² and f'' = (6x²-2)/u³.
    # The action is f/(x+1) + f² + x f' + 2 f''.
    applied = differential_operator_apply(restored.sum, function)
    assert applied.result == _rf(
        ((-2, 5), (-1, 4), (11, 3), (13, 2), (-3, 1), (-2, 0)),
        ((1, 7), (1, 6), (3, 5), (3, 4), (3, 3), (3, 2), (1, 1), (1, 0)),
    )


def test_differential_sum_cancels_equal_orders_and_keeps_canonical_zero() -> None:
    coefficient = _rf(((1, 0),), ((1, 1), (1, 0)))
    left = _operator(((0, coefficient), (2, _rf(((3, 0),)))))
    right = _operator(((0, _rf(((-1, 0),), ((1, 1), (1, 0)))), (1, _rf(((1, 0),)))))

    result = differential_operator_add(left, right).sum

    assert result == _operator(((1, _rf(((1, 0),))), (2, _rf(((3, 0),)))))
    zero = differential_operator_add(_operator(()), _operator(())).sum
    assert zero.terms == ()


def test_differential_addition_accepts_degree_128_output_boundary() -> None:
    left_coefficient = _rf(((1, 0),), ((1, 64), (1, 0)))
    right_coefficient = _rf(((1, 0),), ((1, 64), (2, 0)))

    result = differential_operator_add(
        _operator(((0, left_coefficient),)), _operator(((0, right_coefficient),))
    ).sum

    assert result == _operator(
        ((0, _rf(((2, 64), (3, 0)), ((1, 128), (3, 64), (2, 0)))),)
    )


def test_differential_addition_rejects_digit_growth_before_expansion() -> None:
    numerator = 10**64 - 1
    first = _rf(((Fraction(numerator, 10**64 - 2), 0),))
    second = _rf(((Fraction(numerator, 10**64 - 3), 0),))

    with pytest.raises(OperationResourceAdmissionError) as exc:
        differential_operator_add(_operator(((0, first),)), _operator(((0, second),)))
    assert (
        exc.value.errors()[0]["type"] == "ore_algebra.differential_addition_coefficient"
    )


def test_differential_addition_has_typed_request_and_catalog_example() -> None:
    operation = next(
        tool
        for tool in TOOLS
        if tool.operation_id == "ore.differential.operator.add.compute"
    )
    example = operation.examples[0]
    request = DifferentialOperatorAddRequest.model_validate_json(
        json.dumps(example.input)
    )

    result = operation.run(request)

    assert result.sum == _operator(((0, _rf(((1, 1),))), (1, _rf(((1, 0),)))))
