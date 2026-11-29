"""Native and wire parity for P-recursive table residuals."""

import json
from fractions import Fraction

import pytest

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.combinatorics.recurrence_tables import (
    PolynomialCoefficientRecurrenceTableRequest,
    _compute_recurrence_table_residuals,
    recurrence_table_residuals,
)


def test_native_recurrence_table_residuals_accepts_canonical_rationals() -> None:
    """Native callers pass values, while MCP retains its strict wire request."""

    coefficients = ((Fraction(1),), (Fraction(), Fraction(-1)))
    values = tuple(Fraction(value) for value in (1, 1, 2, 6, 24, 120))

    native = recurrence_table_residuals(coefficients, values)
    wire = _compute_recurrence_table_residuals(
        PolynomialCoefficientRecurrenceTableRequest.model_validate_json(
            json.dumps(
                {
                    "coefficient_polynomials": [
                        [{"num": "1", "den": "1"}],
                        [{"num": "0", "den": "1"}, {"num": "-1", "den": "1"}],
                    ],
                    "values": [
                        {"num": str(value), "den": "1"}
                        for value in (1, 1, 2, 6, 24, 120)
                    ],
                    "coefficient_convention": (
                        "SUM_P_J_OF_N_TIMES_A_N_MINUS_J_EQUALS_ZERO_FOR_J_FROM_0"
                    ),
                    "polynomial_convention": "ASCENDING_POWERS_OF_N",
                    "table_convention": "VALUES_A_0_THROUGH_A_N_IN_ORDER",
                }
            )
        )
    )

    assert native == wire
    assert native.satisfies_recurrence is True
    assert all(residual.value.as_fraction() == 0 for residual in native.residuals)


def test_native_recurrence_table_admission_is_typed() -> None:
    """Semantic table bounds are reported by the operation, not its parser."""

    with pytest.raises(OperationDomainValidationError) as caught:
        recurrence_table_residuals(((Fraction(1),), (Fraction(-1),)), (Fraction(1),))

    assert caught.value.errors() == (
        {
            "loc": ("values",),
            "type": "combinatorics.result_bound",
            "msg": "table length is outside the bound",
        },
    )


def test_perturbing_a_periodic_table_changes_only_two_lagged_residuals() -> None:
    for lag in range(1, 6):
        coefficients = ((Fraction(1),), *((Fraction(0),),) * (lag - 1), (Fraction(-1),))
        for position in range(3 * lag + 1):
            for delta in (Fraction(0), Fraction(-3, 2)):
                table = tuple(
                    Fraction(i % lag - 2) + (delta if i == position else 0)
                    for i in range(3 * lag + 1)
                )
                result = recurrence_table_residuals(coefficients, table)
                expected = {
                    i: delta * (int(i == position) - int(i == position + lag))
                    for i in range(lag, len(table))
                }
                assert {
                    r.index: r.value.as_fraction() for r in result.residuals
                } == expected
                assert result.satisfies_recurrence == (not any(expected.values()))
