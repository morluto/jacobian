from __future__ import annotations

import json
from fractions import Fraction
from itertools import product
from typing import Literal

import pytest
from flint import arb
from jsonschema import Draft202012Validator
from pydantic import ValidationError
from tests.math.analysis._analysis_support import analysis_validation_error

from jacobian._flint import flint_workprec
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.analysis._arb import dyadic_endpoints, finite_ball_bounds
from jacobian.math.analysis._expression_enclosure import (
    IntervalExpressionEnclosureRequest,
    IntervalExpressionEnclosureResult,
)
from jacobian.math.analysis._models import (
    MAX_DYADIC_EXPONENT,
    MAX_DYADIC_MANTISSA_DIGITS,
    ExactDyadic,
    IntervalExpressionNode,
)
from jacobian.math.analysis._point_enclosure import ArbPointEnclosureResult
from jacobian.math.analysis.operations import expression_enclosure


@pytest.mark.parametrize("mode", ["validation", "serialization"])
@pytest.mark.parametrize("sign", [1, -1])
def test_dyadic_signed_mantissa_boundary(
    mode: Literal["validation", "serialization"], sign: int
) -> None:
    digits = MAX_DYADIC_MANTISSA_DIGITS - int(sign < 0)
    accepted = sign * (10**digits - 1)
    rejected = sign * (10**digits + 1)
    native = ExactDyadic(mantissa=accepted, exponent=0)
    assert ExactDyadic.model_validate_json(native.model_dump_json()) == native
    validator = Draft202012Validator(ExactDyadic.model_json_schema(mode=mode))
    assert validator.is_valid(native.model_dump(mode="json"))
    wire = {"mantissa": str(rejected), "exponent": 0}
    assert not validator.is_valid(wire)
    with pytest.raises(ValidationError):
        ExactDyadic(mantissa=rejected, exponent=0)
    with pytest.raises(ValidationError):
        ExactDyadic.model_validate_json(json.dumps(wire))


def _run(
    expression: dict[str, object], argument: str = "0"
) -> IntervalExpressionEnclosureResult:
    request = IntervalExpressionEnclosureRequest.model_validate_json(
        json.dumps(
            {
                "expression": expression,
                "argument": {"num": argument, "den": "1"},
                "precision_bits": 128,
            }
        )
    )
    return expression_enclosure(
        request.expression, request.argument, request.precision_bits
    )


def test_trusted_constant_without_value_is_rejected_before_arb() -> None:
    malformed = IntervalExpressionNode.model_construct(
        op="const",
        value=None,
        variable=None,
        exponent=None,
        children=(),
    )

    request = IntervalExpressionEnclosureRequest.model_validate(
        {
            "expression": {"op": "var"},
            "argument": {"num": 0, "den": 1},
            "precision_bits": 128,
        }
    )
    with pytest.raises(OperationDomainValidationError) as raised:
        expression_enclosure(malformed, request.argument, request.precision_bits)

    assert raised.value.errors() == (
        {
            "type": "analysis.expression.missing_value",
            "loc": ("expression",),
            "msg": "constant expression nodes must carry a rational value",
        },
    )


@pytest.mark.parametrize(
    ("op", "num", "den"),
    [("log", "137", "80"), ("sqrt", "2", "1"), ("exp", "1", "1"), ("sin", "1", "1")],
)
def test_transcendental_known_answers_are_rigorously_enclosed(
    op: str, num: str, den: str
) -> None:
    result = _run(
        {"op": op, "children": [{"op": "const", "value": {"num": num, "den": den}}]}
    )

    assert result.status == "ENCLOSED"
    assert result.lower is not None and result.upper is not None
    assert result.lower.as_fraction() <= result.upper.as_fraction()
    assert result.exact is False


def test_exact_polynomial_preserves_its_defining_value() -> None:
    result = _run(
        {
            "op": "pow",
            "exponent": 2,
            "children": [
                {
                    "op": "add",
                    "children": [
                        {"op": "var"},
                        {"op": "const", "value": {"num": "1", "den": "1"}},
                    ],
                }
            ],
        },
        "3",
    )

    assert result.status == "ENCLOSED"
    assert result.lower is not None and result.upper is not None
    assert result.lower.as_fraction() == Fraction(16)
    assert result.upper.as_fraction() == Fraction(16)
    assert result.exact is True


@pytest.mark.parametrize(
    "expression",
    [
        {
            "op": "div",
            "children": [
                {"op": "const", "value": {"num": "1", "den": "1"}},
                {"op": "const", "value": {"num": "0", "den": "1"}},
            ],
        },
        {
            "op": "log",
            "children": [{"op": "const", "value": {"num": "-1", "den": "1"}}],
        },
        {
            "op": "sqrt",
            "children": [{"op": "const", "value": {"num": "-1", "den": "1"}}],
        },
    ],
)
def test_real_domain_failures_return_typed_results(
    expression: dict[str, object],
) -> None:
    assert _run(expression).status == "DOMAIN_ERROR"


def test_nested_domain_failure_propagates_as_a_typed_result() -> None:
    result = _run(
        {
            "op": "add",
            "children": [
                {
                    "op": "log",
                    "children": [{"op": "const", "value": {"num": "-1", "den": "1"}}],
                },
                {"op": "const", "value": {"num": "1", "den": "1"}},
            ],
        }
    )
    assert result.status == "DOMAIN_ERROR"


def test_uncertain_denominator_reports_precision_instead_of_domain_error() -> None:
    exp_one = {
        "op": "exp",
        "children": [{"op": "const", "value": {"num": "1", "den": "1"}}],
    }
    request = IntervalExpressionEnclosureRequest.model_validate_json(
        json.dumps(
            {
                "expression": {
                    "op": "div",
                    "children": [
                        {"op": "const", "value": {"num": "1", "den": "1"}},
                        {
                            "op": "add",
                            "children": [
                                {
                                    "op": "const",
                                    "value": {"num": "1", "den": str(2**100)},
                                },
                                {"op": "sub", "children": [exp_one, exp_one]},
                            ],
                        },
                    ],
                },
                "argument": {"num": "0", "den": "1"},
                "precision_bits": 32,
            }
        )
    )
    result = expression_enclosure(
        request.expression, request.argument, request.precision_bits
    )
    assert result.status == "PRECISION_INSUFFICIENT"


def test_nonfinite_intermediate_is_not_consumed_by_parent_arithmetic() -> None:
    result = _run(
        {
            "op": "div",
            "children": [
                {"op": "const", "value": {"num": "1", "den": "1"}},
                {
                    "op": "exp",
                    "children": [
                        {
                            "op": "exp",
                            "children": [
                                {
                                    "op": "const",
                                    "value": {
                                        "num": "100000000000000000000",
                                        "den": "1",
                                    },
                                }
                            ],
                        }
                    ],
                },
            ],
        }
    )
    assert result.status == "NONFINITE"


def test_expression_depth_is_rejected_before_arb() -> None:
    expression: dict[str, object] = {"op": "var"}
    for _ in range(16):
        expression = {"op": "neg", "children": [expression]}
    with analysis_validation_error():
        IntervalExpressionEnclosureRequest.model_validate(
            {"expression": expression, "argument": {"num": "0", "den": "1"}}
        )


def test_operation_payloads_are_structurally_typed() -> None:
    with analysis_validation_error():
        IntervalExpressionEnclosureRequest.model_validate(
            {
                "expression": {"op": "var", "value": {"num": "1", "den": "1"}},
                "argument": {"num": "0", "den": "1"},
            }
        )


def test_dyadic_enclosure_order_avoids_expanding_huge_binary_exponents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_expanded(self: ExactDyadic) -> Fraction:
        raise AssertionError("endpoint comparison must not materialize a power of two")

    monkeypatch.setattr(ExactDyadic, "as_fraction", fail_if_expanded)
    result = IntervalExpressionEnclosureResult(
        status="ENCLOSED",
        precision_bits=128,
        lower=ExactDyadic(mantissa=1, exponent=MAX_DYADIC_EXPONENT),
        upper=ExactDyadic(mantissa=3, exponent=MAX_DYADIC_EXPONENT - 1),
        relative_accuracy_bits=100,
        detail="synthetic compact dyadic enclosure",
    )
    assert result.lower is not None and result.upper is not None


@pytest.mark.parametrize("sign", [-1, 1])
def test_exact_arb_midpoints_survive_lower_working_precision(sign: int) -> None:
    with flint_workprec(32):
        for exponent in (-53, 0, 71):
            mantissa = sign * (2**64 + 1)
            lower, upper, accuracy = finite_ball_bounds(arb((mantissa, exponent)))
            assert lower == upper == ExactDyadic(mantissa=mantissa, exponent=exponent)
            assert accuracy is None


@pytest.mark.parametrize(
    "status", ["NONFINITE", "DOMAIN_ERROR", "PRECISION_INSUFFICIENT"]
)
def test_unsuccessful_expression_results_have_no_partial_endpoints(status: str) -> None:
    endpoint = {"mantissa": "1", "exponent": 0}
    for lower, upper in product((None, endpoint), repeat=2):
        raw = json.dumps(
            {
                "status": status,
                "lower": lower,
                "upper": upper,
                "precision_bits": 32,
                "detail": "test",
            }
        )
        if lower is None and upper is None:
            assert (
                IntervalExpressionEnclosureResult.model_validate_json(raw).status
                == status
            )
        else:
            with analysis_validation_error():
                IntervalExpressionEnclosureResult.model_validate_json(raw)


@pytest.mark.parametrize("point_result", [False, True], ids=["expression", "point"])
def test_enclosure_accuracy_agrees_with_the_encoded_interval(
    point_result: bool,
) -> None:
    source = {
        "function": "SIN",
        "argument": {"num": "0", "den": "1"},
        "precision_bits": 32,
    }
    for left, right, exact, bits in product(
        (-1, 0, 1), (-1, 0, 1), (False, True), (None, -1, 0)
    ):
        bounds = {
            "lower": {"mantissa": str(left), "exponent": 0},
            "upper": {"mantissa": str(right), "exponent": 0},
        }
        data = (
            {**source, "enclosure": {**source, **bounds}}
            if point_result
            else {"precision_bits": 32, **bounds}
        )
        raw = json.dumps(
            {
                **data,
                "status": "ENCLOSED",
                "detail": "test",
                "exact": exact,
                "relative_accuracy_bits": bits,
            }
        )
        result_type = (
            ArbPointEnclosureResult
            if point_result
            else IntervalExpressionEnclosureResult
        )
        if left <= right and (left == right) == exact and (bits is None) == exact:
            assert result_type.model_validate_json(raw).exact == exact
        else:
            with analysis_validation_error():
                result_type.model_validate_json(raw)


def test_non_interoperable_dyadic_exponents_are_not_materialized() -> None:
    assert dyadic_endpoints(1, MAX_DYADIC_EXPONENT + 1, 3, 0) is None


def test_unrepresentable_expression_enclosure_is_an_execution_failure() -> None:
    with pytest.raises(RuntimeError, match="outside the interoperable dyadic"):
        _run({"op": "exp", "children": [{"op": "var"}]}, str(10**17))


def _run_at(
    expression: dict[str, object], argument: str, precision_bits: int
) -> IntervalExpressionEnclosureResult:
    request = IntervalExpressionEnclosureRequest.model_validate_json(
        json.dumps(
            {
                "expression": expression,
                "argument": {"num": argument, "den": "1"},
                "precision_bits": precision_bits,
            }
        )
    )
    return expression_enclosure(
        request.expression, request.argument, request.precision_bits
    )


def test_sqrt_two_enclosure_contains_true_value_by_squaring() -> None:
    result = _run(
        {"op": "sqrt", "children": [{"op": "const", "value": {"num": "2", "den": "1"}}]}
    )
    assert result.status == "ENCLOSED"
    assert result.lower is not None and result.upper is not None
    lower = result.lower.as_fraction()
    upper = result.upper.as_fraction()
    assert lower <= upper
    assert lower >= 0
    # l <= sqrt(2) <= u  <=>  l^2 <= 2 <= u^2 for nonnegative endpoints.
    assert lower * lower <= 2 <= upper * upper
    # Independently rule out a trivially wide enclosure.
    assert upper - lower < Fraction(1, 10**6)


def test_higher_precision_nests_inside_lower_precision() -> None:
    expression: dict[str, object] = {
        "op": "sqrt",
        "children": [{"op": "const", "value": {"num": "2", "den": "1"}}],
    }
    low = _run_at(expression, "0", 32)
    high = _run_at(expression, "0", 256)
    assert low.status == "ENCLOSED" and high.status == "ENCLOSED"
    assert low.lower is not None and low.upper is not None
    assert high.lower is not None and high.upper is not None
    assert low.lower.as_fraction() <= high.lower.as_fraction()
    assert high.upper.as_fraction() <= low.upper.as_fraction()
    assert (high.upper.as_fraction() - high.lower.as_fraction()) <= (
        low.upper.as_fraction() - low.lower.as_fraction()
    )


def test_branch_endpoints_enclose_their_exact_values() -> None:
    sqrt_zero = _run(
        {"op": "sqrt", "children": [{"op": "const", "value": {"num": "0", "den": "1"}}]}
    )
    assert sqrt_zero.status == "ENCLOSED"
    assert sqrt_zero.lower is not None and sqrt_zero.upper is not None
    assert sqrt_zero.lower.as_fraction() <= 0 <= sqrt_zero.upper.as_fraction()

    log_one = _run(
        {"op": "log", "children": [{"op": "const", "value": {"num": "1", "den": "1"}}]}
    )
    assert log_one.status == "ENCLOSED"
    assert log_one.lower is not None and log_one.upper is not None
    assert log_one.lower.as_fraction() <= 0 <= log_one.upper.as_fraction()

    exp_zero = _run(
        {"op": "exp", "children": [{"op": "const", "value": {"num": "0", "den": "1"}}]}
    )
    assert exp_zero.status == "ENCLOSED"
    assert exp_zero.lower is not None and exp_zero.upper is not None
    assert exp_zero.lower.as_fraction() <= 1 <= exp_zero.upper.as_fraction()


def test_affine_evaluation_matches_exact_rational_arithmetic() -> None:
    expression: dict[str, object] = {
        "op": "add",
        "children": [
            {
                "op": "mul",
                "children": [
                    {"op": "var"},
                    {"op": "const", "value": {"num": "2", "den": "1"}},
                ],
            },
            {"op": "const", "value": {"num": "1", "den": "2"}},
        ],
    }
    for argument, expected in (
        ("0", Fraction(1, 2)),
        ("1", Fraction(5, 2)),
        ("-3", Fraction(-11, 2)),
    ):
        result = _run(expression, argument)
        assert result.status == "ENCLOSED"
        assert result.lower is not None and result.upper is not None
        assert result.lower.as_fraction() == expected
        assert result.upper.as_fraction() == expected
        assert result.exact is True
