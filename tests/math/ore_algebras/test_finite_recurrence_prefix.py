import json
from fractions import Fraction

import pytest
from tests.error_assertions import error_code

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.number_theory.sequences.core._models import FiniteRationalSequence
from jacobian.math.ore_algebras._models import (
    PolynomialRecurrencePrefixRequest,
    ShiftOreOperator,
)
from jacobian.math.ore_algebras._tools import TOOLS
from jacobian.math.ore_algebras.operations import polynomial_recurrence_generate_prefix


def _rf(terms: list[tuple[int, int]]) -> dict[str, object]:
    return {
        "domain": "QQ",
        "variables": ["n"],
        "numerator": {
            "terms": [
                {
                    "coefficient": {"num": coefficient, "den": 1},
                    "exponents": [degree],
                }
                for coefficient, degree in terms
            ]
        },
        "denominator": {
            "terms": [{"coefficient": {"num": 1, "den": 1}, "exponents": [0]}]
        },
    }


def _op(terms: list[tuple[int, list[tuple[int, int]]]]) -> ShiftOreOperator:
    return ShiftOreOperator.model_validate(
        {
            "terms": [
                {"exponent": exponent, "coefficient": _rf(coefficient)}
                for exponent, coefficient in terms
            ]
        }
    )


def test_fibonacci_prefix_obeys_finite_declared_recurrence() -> None:
    result = polynomial_recurrence_generate_prefix(
        _op([(0, [(-1, 0)]), (1, [(-1, 0)]), (2, [(1, 0)])]),
        0,
        FiniteRationalSequence.model_validate({"values": [0, 1]}),
        5,
    )
    values = [item.as_fraction() for item in result.values.values]
    assert values == [0, 1, 1, 2, 3, 5, 8]
    assert result.recurrence_indices == (0, 1, 2, 3, 4)
    assert all(
        values[n + 2] - values[n + 1] - values[n] == 0
        for n in result.recurrence_indices
    )
    assert type(result).model_validate_json(result.model_dump_json()) == result

    payload = result.model_dump()
    payload["recurrence_indices"] = [0, 1, 2, 3, 99]
    with pytest.raises(ValueError) as exc_info:
        type(result).model_validate(payload)
    assert error_code(exc_info.value) == "ore_algebra.recurrence_indices"
    payload = result.model_dump()
    payload["values"]["values"] = [0, 1, 1, 2, 3, 5]
    with pytest.raises(ValueError) as exc_info:
        type(result).model_validate(payload)
    assert error_code(exc_info.value) == "ore_algebra.prefix_value_count"


def test_rationally_scaled_fibonacci_has_linear_height_bound() -> None:
    result = polynomial_recurrence_generate_prefix(
        _op([(0, [(-1, 0)]), (1, [(-1, 0)]), (2, [(1, 0)])]),
        0,
        FiniteRationalSequence.model_validate({"values": [0, {"num": 1, "den": 2}]}),
        11,
    )
    assert [value.as_fraction() for value in result.values.values][-1] == Fraction(
        72, 1
    )


def test_joint_initial_denominator_is_admitted_before_recurrence_expansion() -> None:
    from math import ceil, log10

    # Powers of distinct primes are pairwise coprime. Check their size
    # exactly without repeatedly converting thousands of digits to text.
    denominators = [
        p ** ceil(2499 / log10(p))
        for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47)
    ]
    assert all(10**2499 <= d < 10**2501 for d in denominators)
    operator = _op([(exponent, [(1, 0)]) for exponent in (*range(15), 16)])
    initial_values = FiniteRationalSequence.model_validate(
        {"values": [{"num": 1, "den": value} for value in denominators] + [0]}
    )

    with pytest.raises(OperationResourceAdmissionError) as error:
        polynomial_recurrence_generate_prefix(operator, 0, initial_values, 1)
    assert (
        error.value.errors()[0]["type"] == "ore_algebra.recurrence_coefficient_growth"
    )
    assert error.value.errors()[0]["loc"] == ("steps",)


def test_prefix_deserialization_rejects_nonrecurrence_operator() -> None:
    payload = {
        "operator": {"terms": []},
        "start_index": 0,
        "recurrence_indices": [0],
        "values": {"values": []},
    }
    with pytest.raises(ValueError) as exc_info:
        from jacobian.math.ore_algebras._models import PolynomialRecurrencePrefix

        PolynomialRecurrencePrefix.model_validate(payload)
    assert error_code(exc_info.value) == "ore_algebra.polynomial_recurrence_shape"


def test_alternating_recurrence_preserves_rational_values() -> None:
    result = polynomial_recurrence_generate_prefix(
        _op([(0, [(1, 0)]), (1, [(1, 0)])]),
        -2,
        FiniteRationalSequence.model_validate({"values": [{"num": 2, "den": 3}]}),
        4,
    )
    assert [value.as_fraction() for value in result.values.values] == [
        Fraction(2, 3),
        Fraction(-2, 3),
        Fraction(2, 3),
        Fraction(-2, 3),
        Fraction(2, 3),
    ]
    assert result.recurrence_indices == (-2, -1, 0, 1)


def test_nonconstant_coefficient_uses_declared_index() -> None:
    # f(n+1) = n f(n), starting at n = 2.
    result = polynomial_recurrence_generate_prefix(
        _op([(0, [(-1, 1)]), (1, [(1, 0)])]),
        2,
        FiniteRationalSequence.model_validate({"values": [1]}),
        3,
    )
    assert [v.as_fraction() for v in result.values.values] == [1, 2, 6, 24]


def test_singular_leading_coefficient_rejected_for_whole_finite_interval() -> None:
    # (n - 1) S + 1 is solvable at n=0 but singular at the second requested index.
    with pytest.raises(OperationDomainValidationError) as exc_info:
        polynomial_recurrence_generate_prefix(
            _op([(0, [(1, 0)]), (1, [(1, 1), (-1, 0)])]),
            0,
            FiniteRationalSequence.model_validate({"values": [1]}),
            3,
        )
    assert (
        exc_info.value.errors()[0]["type"] == "ore_algebra.singular_leading_coefficient"
    )


def test_catalog_example_executes_as_finite_recurrence_value() -> None:
    operation = next(
        tool
        for tool in TOOLS
        if tool.operation_id == "ore.shift.recurrence.generate_finite_prefix.compute"
    )
    request = PolynomialRecurrencePrefixRequest.model_validate_json(
        json.dumps(operation.examples[0].input)
    )
    result = operation.run(request)
    assert [value.as_fraction() for value in result.values.values] == [
        0,
        1,
        1,
        2,
        3,
        5,
        8,
    ]
