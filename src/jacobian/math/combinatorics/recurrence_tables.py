"""Exact residuals for caller-supplied P-recursive tables."""

from __future__ import annotations

from fractions import Fraction
from typing import Literal, Self

from pydantic import Field, StrictBool, StrictInt, model_validator
from pydantic_core import PydanticCustomError

from jacobian._exact import CanonicalRational, require_bounded_rational
from jacobian._models import StrictModel
from jacobian.canonical import format_canonical_integer
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.combinatorics._recurrence_models import (
    MAX_COMBINATORICS_INPUT_RATIONAL_DIGITS,
    MAX_COMBINATORICS_RESULT_RATIONAL_DIGITS,
    MAX_LINEAR_RECURRENCE_INDEX,
    MAX_LINEAR_RECURRENCE_ORDER,
    MAX_P_RECURSIVE_POLYNOMIAL_DEGREE,
    RecurrencePolynomial,
)


def _validation_error(reason: str, message: str) -> PydanticCustomError:
    return PydanticCustomError(f"combinatorics.{reason}", message)


def _admit_bounded_rational(
    value: Fraction,
    *,
    max_digits: int,
    label: str,
    location: tuple[str | int, ...],
) -> None:
    """Apply a rational bound before exposing a canonical result value."""

    try:
        require_bounded_rational(
            CanonicalRational.from_fraction(value),
            max_digits=max_digits,
            label=label,
        )
    except PydanticCustomError as exc:
        raise OperationDomainValidationError(
            location=location, code=exc.type, message=exc.message()
        ) from exc
    except ValueError as exc:
        raise OperationDomainValidationError(
            location=location, code="combinatorics.admission", message=str(exc)
        ) from exc


class IndexedRecurrenceResidual(StrictModel):
    index: StrictInt = Field(ge=1, le=MAX_LINEAR_RECURRENCE_INDEX)
    value: CanonicalRational


def _require_table_admission(
    coefficient_polynomials: tuple[tuple[Fraction, ...], ...],
    values: tuple[Fraction, ...],
) -> None:
    """Apply the recurrence-table envelope to canonical rational values."""

    order = len(coefficient_polynomials) - 1
    if not 1 <= order <= MAX_LINEAR_RECURRENCE_ORDER:
        raise OperationDomainValidationError(
            location=("coefficient_polynomials",),
            code="combinatorics.recurrence_invariant",
            message="recurrence order is outside the bound",
        )
    if not 2 <= len(values) <= MAX_LINEAR_RECURRENCE_INDEX + 1:
        raise OperationDomainValidationError(
            location=("values",),
            code="combinatorics.result_bound",
            message="table length is outside the bound",
        )
    if len(values) <= order:
        raise OperationDomainValidationError(
            location=("values",),
            code="combinatorics.recurrence_invariant",
            message=(
                "values must include the initial range and at least one checked step"
            ),
        )
    for polynomial_index, polynomial in enumerate(coefficient_polynomials):
        if not polynomial or len(polynomial) > MAX_P_RECURSIVE_POLYNOMIAL_DEGREE + 1:
            raise OperationDomainValidationError(
                location=("coefficient_polynomials", polynomial_index),
                code="combinatorics.polynomial_invariant",
                message="coefficient polynomial degree is outside the bound",
            )
        if len(polynomial) > 1 and polynomial[-1] == 0:
            raise OperationDomainValidationError(
                location=("coefficient_polynomials", polynomial_index),
                code="combinatorics.polynomial_invariant",
                message="coefficient polynomial must omit trailing zero terms",
            )
        for coefficient_index, coefficient in enumerate(polynomial):
            _admit_bounded_rational(
                coefficient,
                max_digits=MAX_COMBINATORICS_INPUT_RATIONAL_DIGITS,
                label="recurrence polynomial coefficient",
                location=(
                    "coefficient_polynomials",
                    polynomial_index,
                    coefficient_index,
                ),
            )
    for index, value in enumerate(values):
        _admit_bounded_rational(
            value,
            max_digits=MAX_COMBINATORICS_INPUT_RATIONAL_DIGITS,
            label="submitted recurrence table value",
            location=("values", index),
        )


class PolynomialCoefficientRecurrenceTableRequest(StrictModel):
    """One complete finite table and one polynomial-coefficient recurrence."""

    coefficient_polynomials: tuple[RecurrencePolynomial, ...] = Field(
        min_length=2, max_length=MAX_LINEAR_RECURRENCE_ORDER + 1
    )
    values: tuple[CanonicalRational, ...] = Field(
        min_length=2, max_length=MAX_LINEAR_RECURRENCE_INDEX + 1
    )
    coefficient_convention: Literal[
        "SUM_P_J_OF_N_TIMES_A_N_MINUS_J_EQUALS_ZERO_FOR_J_FROM_0"
    ]
    polynomial_convention: Literal["ASCENDING_POWERS_OF_N"]
    table_convention: Literal["VALUES_A_0_THROUGH_A_N_IN_ORDER"]


class PolynomialCoefficientRecurrenceTableResult(StrictModel):
    """Complete exact residual ledger for the supplied finite table."""

    coefficient_convention: Literal[
        "SUM_P_J_OF_N_TIMES_A_N_MINUS_J_EQUALS_ZERO_FOR_J_FROM_0"
    ]
    polynomial_convention: Literal["ASCENDING_POWERS_OF_N"]
    table_convention: Literal["VALUES_A_0_THROUGH_A_N_IN_ORDER"]
    recurrence_order: StrictInt = Field(ge=1, le=MAX_LINEAR_RECURRENCE_ORDER)
    term_count: StrictInt = Field(ge=2, le=MAX_LINEAR_RECURRENCE_INDEX + 1)
    residuals: tuple[IndexedRecurrenceResidual, ...] = Field(
        min_length=1, max_length=MAX_LINEAR_RECURRENCE_INDEX
    )
    satisfies_recurrence: StrictBool
    first_failure_index: StrictInt | None = Field(
        default=None, ge=1, le=MAX_LINEAR_RECURRENCE_INDEX
    )

    @model_validator(mode="after")
    def require_complete_consistent_ledger(self) -> Self:
        expected = tuple(range(self.recurrence_order, self.term_count))
        if tuple(item.index for item in self.residuals) != expected:
            raise ValueError("residuals must cover every checked table index")
        failures = tuple(
            item.index for item in self.residuals if item.value.as_fraction() != 0
        )
        if self.satisfies_recurrence != (not failures):
            raise ValueError("satisfies_recurrence must agree with residuals")
        if self.first_failure_index != (failures[0] if failures else None):
            raise ValueError("first_failure_index must identify the first failure")
        return self


def _evaluate(polynomial: tuple[Fraction, ...], index: int) -> Fraction:
    return sum(
        (coefficient * index**power for power, coefficient in enumerate(polynomial)),
        Fraction(),
    )


def _fraction_digit_count(value: Fraction) -> tuple[int, int]:
    """Measure exact components before constructing a canonical wire value."""

    return (
        len(format_canonical_integer(value.numerator).lstrip("-")),
        len(format_canonical_integer(value.denominator).lstrip("-")),
    )


def _recurrence_table_residuals(
    coefficient_polynomials: tuple[tuple[Fraction, ...], ...],
    values: tuple[Fraction, ...],
) -> PolynomialCoefficientRecurrenceTableResult:
    """Evaluate the bounded residual ledger after request admission."""

    order = len(coefficient_polynomials) - 1
    residuals = []
    failures = []
    for index in range(order, len(values)):
        residual = sum(
            (
                _evaluate(coefficient_polynomials[offset], index)
                * values[index - offset]
                for offset in range(order + 1)
            ),
            Fraction(),
        )
        if any(
            digits > MAX_COMBINATORICS_RESULT_RATIONAL_DIGITS
            for digits in _fraction_digit_count(residual)
        ):
            raise OperationDomainValidationError(
                location=("residuals", index),
                code="combinatorics.rational_bound",
                message=(
                    "submitted recurrence residual exceeds the "
                    f"{MAX_COMBINATORICS_RESULT_RATIONAL_DIGITS}-digit bound"
                ),
            )
        wire = CanonicalRational.from_fraction(residual)
        _admit_bounded_rational(
            residual,
            max_digits=MAX_COMBINATORICS_RESULT_RATIONAL_DIGITS,
            label="submitted recurrence residual",
            location=("residuals", index),
        )
        residuals.append(IndexedRecurrenceResidual(index=index, value=wire))
        if residual:
            failures.append(index)
    return PolynomialCoefficientRecurrenceTableResult(
        coefficient_convention=(
            "SUM_P_J_OF_N_TIMES_A_N_MINUS_J_EQUALS_ZERO_FOR_J_FROM_0"
        ),
        polynomial_convention="ASCENDING_POWERS_OF_N",
        table_convention="VALUES_A_0_THROUGH_A_N_IN_ORDER",
        recurrence_order=order,
        term_count=len(values),
        residuals=tuple(residuals),
        satisfies_recurrence=not failures,
        first_failure_index=failures[0] if failures else None,
    )


def recurrence_table_residuals(
    coefficient_polynomials: tuple[tuple[Fraction, ...], ...],
    values: tuple[Fraction, ...],
) -> PolynomialCoefficientRecurrenceTableResult:
    """Return exact residuals for canonical rational P-recursive table data."""

    _require_table_admission(coefficient_polynomials, values)
    return _recurrence_table_residuals(coefficient_polynomials, values)


def _compute_recurrence_table_residuals(
    request: PolynomialCoefficientRecurrenceTableRequest,
) -> PolynomialCoefficientRecurrenceTableResult:
    """Catalog/MCP adapter for the recurrence-table residual kernel."""

    return recurrence_table_residuals(
        tuple(
            tuple(value.as_fraction() for value in polynomial)
            for polynomial in request.coefficient_polynomials
        ),
        tuple(value.as_fraction() for value in request.values),
    )


__all__ = [
    "IndexedRecurrenceResidual",
    "PolynomialCoefficientRecurrenceTableResult",
    "recurrence_table_residuals",
]
