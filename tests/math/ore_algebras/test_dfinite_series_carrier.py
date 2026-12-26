import json
from collections.abc import Sequence
from fractions import Fraction
from math import factorial
from unittest.mock import patch

import pytest

import jacobian.math.ore_algebras.operations as ore_operations
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.number_theory.sequences.core._models import FiniteRationalSequence
from jacobian.math.ore_algebras._models import (
    DFinitePowerSeries,
    DifferentialOreOperator,
)
from jacobian.math.ore_algebras._tools import TOOLS
from jacobian.math.ore_algebras.operations import (
    differential_series_construct,
    differential_series_generate_prefix,
)
from jacobian.math.polynomials.values import RationalFunction


def _rf(
    terms: Sequence[tuple[Fraction | int, int]],
    *,
    denominator: tuple[tuple[int, int], ...] = ((1, 0),),
) -> RationalFunction:
    return RationalFunction.model_validate(
        {
            "domain": "QQ",
            "variables": ["x"],
            "numerator": {
                "terms": [
                    {
                        "coefficient": {
                            "num": Fraction(coefficient).numerator,
                            "den": Fraction(coefficient).denominator,
                        },
                        "exponents": [degree],
                    }
                    for coefficient, degree in terms
                ]
            },
            "denominator": {
                "terms": [
                    {
                        "coefficient": {"num": coefficient, "den": 1},
                        "exponents": [degree],
                    }
                    for coefficient, degree in denominator
                ]
            },
        }
    )


def _sinh_operator() -> DifferentialOreOperator:
    return DifferentialOreOperator.model_validate(
        {
            "terms": [
                {"order": 0, "coefficient": _rf([(-1, 0)]).model_dump()},
                {"order": 2, "coefficient": _rf([(1, 0)]).model_dump()},
            ]
        }
    )


def test_sinh_carrier_preserves_the_initial_value_problem() -> None:
    carrier = differential_series_construct(
        _sinh_operator(),
        FiniteRationalSequence.model_validate({"values": [0, 1]}),
    )

    assert carrier.center == 0
    assert carrier.operator == _sinh_operator()
    assert [value.as_fraction() for value in carrier.initial_derivatives.values] == [
        Fraction(0),
        Fraction(1),
    ]
    assert DFinitePowerSeries.model_validate_json(carrier.model_dump_json()) == carrier


def test_series_carrier_accepts_representation_degree_above_arithmetic_cap() -> None:
    operator = DifferentialOreOperator.model_validate(
        {
            "terms": [
                {"order": 0, "coefficient": _rf([(1, 65)]).model_dump()},
                {"order": 1, "coefficient": _rf([(1, 0)]).model_dump()},
            ]
        }
    )
    carrier = differential_series_construct(operator, {"values": [1]})
    assert carrier.operator == operator


def test_catalog_operation_returns_the_dfinite_target_value() -> None:
    tool = next(
        tool
        for tool in TOOLS
        if tool.operation_id == "holonomic.differential_series.construct"
    )
    request = tool.request_type.model_validate_json(json.dumps(tool.examples[0].input))
    result = tool.run(request)
    assert isinstance(result, DFinitePowerSeries)
    assert result.operator == _sinh_operator()


def test_singular_ode_center_is_not_misrepresented_as_unique_series() -> None:
    operator = DifferentialOreOperator.model_validate(
        {
            "terms": [
                {"order": 0, "coefficient": _rf([(1, 0)]).model_dump()},
                {"order": 2, "coefficient": _rf([(1, 1)]).model_dump()},
            ]
        }
    )
    with pytest.raises(OperationDomainValidationError, match="ordinary center"):
        differential_series_construct(operator, {"values": [0, 0]})


def test_coefficient_pole_at_center_is_rejected() -> None:
    pole = _rf([(1, 0)], denominator=((1, 1),))
    with pytest.raises(OperationDomainValidationError, match="ordinary center"):
        differential_series_construct(
            DifferentialOreOperator.model_validate(
                {
                    "terms": [
                        {"order": 0, "coefficient": pole.model_dump()},
                        {"order": 1, "coefficient": _rf([(1, 0)]).model_dump()},
                    ]
                }
            ),
            {"values": [0]},
        )


def test_rational_unit_with_common_pole_preserves_ordinary_point() -> None:
    pole = _rf([(1, 0)], denominator=((1, 1),))
    operator = DifferentialOreOperator.model_validate(
        {
            "terms": [
                {"order": 0, "coefficient": pole.model_dump()},
                {"order": 1, "coefficient": pole.model_dump()},
            ]
        }
    )
    carrier = differential_series_construct(operator, {"values": [1]})
    assert carrier.operator == operator


def test_series_value_decoding_does_not_repeat_ordinary_point_admission() -> None:
    operator = DifferentialOreOperator.model_validate(
        {
            "terms": [
                {"order": 0, "coefficient": _rf([(1, 0)]).model_dump()},
                {"order": 1, "coefficient": _rf([(1, 1)]).model_dump()},
            ]
        }
    )
    value = DFinitePowerSeries.model_validate(
        {"operator": operator, "initial_derivatives": {"values": [0]}}
    )
    assert DFinitePowerSeries.model_validate_json(value.model_dump_json()) == value


def test_sinh_prefix_matches_factorial_oracle_and_catalog_example() -> None:
    carrier = differential_series_construct(
        _sinh_operator(), FiniteRationalSequence.model_validate({"values": [0, 1]})
    )
    result = differential_series_generate_prefix(carrier, 10)
    assert [value.as_fraction() for value in result.values] == [
        Fraction(i % 2, factorial(i)) for i in range(10)
    ]

    tool = next(
        tool
        for tool in TOOLS
        if tool.operation_id
        == "holonomic.differential_series.generate_finite_prefix.compute"
    )
    request = tool.request_type.model_validate_json(json.dumps(tool.examples[0].input))
    assert [value.as_fraction() for value in tool.run(request).values] == [
        value.as_fraction() for value in result.values[:6]
    ]


def test_initial_derivatives_are_converted_to_taylor_coefficients() -> None:
    carrier = differential_series_construct(
        DifferentialOreOperator.model_validate(
            {"terms": [{"order": 3, "coefficient": _rf([(1, 0)]).model_dump()}]}
        ),
        {"values": [0, 0, 2]},
    )
    # Both initial-only and recurrence paths must convert f''(0) to a_2.
    for count in (3, 5):
        result = differential_series_generate_prefix(carrier, count)
        assert [value.as_fraction() for value in result.values] == [0, 0, 1, 0, 0][
            :count
        ]


def test_order_zero_and_empty_prefix_have_exact_sequence_semantics() -> None:
    carrier = differential_series_construct(
        DifferentialOreOperator.model_validate(
            {"terms": [{"order": 0, "coefficient": _rf([(1, 0)]).model_dump()}]}
        ),
        {"values": []},
    )
    assert carrier.operator.order == 0
    assert carrier.initial_derivatives.values == ()
    assert [
        value.as_fraction()
        for value in differential_series_generate_prefix(carrier, 4).values
    ] == [Fraction(0)] * 4
    assert differential_series_generate_prefix(carrier, 0).values == ()


def test_polynomial_coefficients_required_even_for_degenerate_prefixes() -> None:
    rational_coefficient = _rf([(1, 0)], denominator=((1, 1), (-1, 0)))
    for order, count in ((1, 0), (0, 3), (1, 4)):
        series = differential_series_construct(
            DifferentialOreOperator.model_validate(
                {
                    "terms": [
                        {
                            "order": order,
                            "coefficient": rational_coefficient.model_dump(),
                        }
                    ]
                }
            ),
            {"values": [1] * order},
        )
        with pytest.raises(OperationDomainValidationError) as exc_info:
            differential_series_generate_prefix(series, count)
        assert (
            exc_info.value.errors()[0]["type"]
            == "ore_algebra.dfinite_prefix_polynomial_coefficients"
        )


def test_large_prefix_is_rejected_by_admission() -> None:
    carrier = differential_series_construct(
        _sinh_operator(), FiniteRationalSequence.model_validate({"values": [0, 1]})
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        differential_series_generate_prefix(carrier, 100_000)
    assert exc_info.value.errors()[0]["type"] == "ore_algebra.dfinite_prefix_work"


def test_prefix_admission_runs_before_coefficient_scaling() -> None:
    carrier = differential_series_construct(
        DifferentialOreOperator.model_validate(
            {
                "terms": [
                    {"order": 0, "coefficient": _rf([(-1, 0)]).model_dump()},
                    {"order": 1, "coefficient": _rf([(1, 0)]).model_dump()},
                ]
            }
        ),
        {"values": [1]},
    )
    with (
        patch.object(ore_operations, "lcm", side_effect=AssertionError("scaled early")),
        pytest.raises(OperationResourceAdmissionError),
    ):
        differential_series_generate_prefix(carrier, 100_000)


def test_initial_only_prefix_skips_unneeded_operator_scale_admission() -> None:
    polynomial_terms = [(1, degree) for degree in reversed(range(64))]
    operator = DifferentialOreOperator.model_validate(
        {
            "terms": [
                {"order": order, "coefficient": _rf(polynomial_terms).model_dump()}
                for order in range(8)
            ]
        }
    )
    carrier = differential_series_construct(operator, {"values": [0] * 7})
    result = differential_series_generate_prefix(carrier, 1)
    assert [value.as_fraction() for value in result.values] == [Fraction(0)]


def test_recurrence_admission_uses_the_actual_common_denominator() -> None:
    operator = DifferentialOreOperator.model_validate(
        {
            "terms": [
                {
                    "order": 0,
                    "coefficient": _rf([(Fraction(1, 2), 0)]).model_dump(),
                },
                {"order": 1, "coefficient": _rf([(1, 0)]).model_dump()},
            ]
        }
    )
    carrier = differential_series_construct(operator, {"values": [1]})
    result = differential_series_generate_prefix(carrier, 2)
    assert [value.as_fraction() for value in result.values] == [
        Fraction(1),
        Fraction(-1, 2),
    ]


def test_prefix_count_respects_existing_finite_sequence_length() -> None:
    from jacobian.math.number_theory.sequences.core.values import MAX_SEQUENCE_LENGTH

    carrier = differential_series_construct(_sinh_operator(), {"values": [0, 1]})
    with pytest.raises(OperationDomainValidationError) as exc_info:
        differential_series_generate_prefix(carrier, MAX_SEQUENCE_LENGTH + 1)
    assert exc_info.value.errors()[0]["type"] == "ore_algebra.dfinite_prefix_request"


def test_zero_operator_cannot_define_a_dfinite_series() -> None:
    with pytest.raises(OperationDomainValidationError, match="nonzero"):
        differential_series_construct(
            DifferentialOreOperator.model_validate({"terms": []}),
            {"values": []},
        )


def test_incomplete_initial_derivatives_are_rejected_before_kernel_construction() -> (
    None
):
    with pytest.raises(OperationDomainValidationError, match="exactly order"):
        differential_series_construct(_sinh_operator(), {"values": [0]})


def test_prefix_rejects_a_non_ordinary_series_supplied_as_a_value() -> None:
    """The ordinary-point condition belongs to the prefix boundary too.

    `DFinitePowerSeries` validates only that the operator is nonzero and that
    the initial list matches the order, so a series supplied as JSON or via
    `model_validate` never established regularity. The prefix path then took
    its initial-only fast path and returned `f(0) = 1` for `f + x f' = 0`,
    whose x^0 row forces `f(0) = 0`. No such series exists.
    """
    operator = DifferentialOreOperator.model_validate(
        {
            "terms": [
                {"order": 0, "coefficient": _rf([(1, 0)]).model_dump()},
                {"order": 1, "coefficient": _rf([(1, 1)]).model_dump()},
            ]
        }
    )
    value = DFinitePowerSeries.model_validate(
        {"operator": operator, "initial_derivatives": {"values": [1]}}
    )

    # the carrier itself does not establish regularity
    assert value.initial_derivatives.values[0].as_fraction() == Fraction(1)

    with pytest.raises(OperationDomainValidationError, match="ordinary center"):
        differential_series_generate_prefix(value, 1)
