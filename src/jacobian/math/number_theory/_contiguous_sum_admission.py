"""One request-scoped admission plan for contiguous-sum profiles."""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt

from jacobian._execution import execution_deadline
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.number_theory._contiguous_sum_models import (
    MAX_FACTORING_INTERVAL_WIDTH,
    MAX_FACTORING_WORK_SECONDS,
    MAX_INTERVAL_WIDTH,
    MAX_INTERVAL_WORK,
    MAX_PROFILE_INTEGER_DIGITS,
    MAX_SEGMENTED_SIEVE_UPPER,
)


@dataclass(frozen=True, slots=True)
class DirectFactorizationInterval:
    values: range
    deadline: float


def require_contiguous_sum_profile_admission(
    lower: int, upper: int
) -> range | DirectFactorizationInterval:
    """Admit an interval before allocating sieve storage or starting a worker."""
    if (
        type(lower) is not int
        or type(upper) is not int
        or max(lower, upper) >= 10**MAX_PROFILE_INTEGER_DIGITS
    ):
        raise OperationDomainValidationError(
            location=("lower_bound", "upper_bound"),
            code="number_theory.contiguous_sum_endpoint",
            message="interval endpoints must be integers of at most 20 digits",
        )
    if lower < 1 or upper < 1:
        raise OperationDomainValidationError(
            location=("lower_bound", "upper_bound"),
            code="number_theory.contiguous_sum_positive_interval",
            message="interval endpoints must be positive",
        )
    if upper < lower:
        raise OperationDomainValidationError(
            location=("upper_bound",),
            code="number_theory.contiguous_sum_ordered_interval",
            message="upper_bound must be >= lower_bound",
        )

    width = upper - lower + 1
    if width > MAX_INTERVAL_WIDTH:
        raise OperationDomainValidationError(
            location=("lower_bound", "upper_bound"),
            code="number_theory.contiguous_sum_interval_width",
            message="interval width exceeds maximum supported width",
        )

    upper_digits = len(str(upper))
    if upper > MAX_SEGMENTED_SIEVE_UPPER:
        if width > MAX_FACTORING_INTERVAL_WIDTH:
            raise OperationDomainValidationError(
                location=("lower_bound", "upper_bound"),
                code="number_theory.contiguous_sum_factoring_width",
                message=(
                    "high-magnitude intervals exceed the direct-factorization "
                    "width bound"
                ),
            )
        estimated_work = width * upper_digits * 1_000
    else:
        estimated_work = 3 * isqrt(upper) + width * (upper_digits + 1)

    if estimated_work > MAX_INTERVAL_WORK:
        raise OperationDomainValidationError(
            location=("lower_bound", "upper_bound"),
            code="number_theory.contiguous_sum_interval_work",
            message="interval work exceeds the maximum supported budget",
        )
    values = range(lower, upper + 1)
    if upper > MAX_SEGMENTED_SIEVE_UPPER:
        return DirectFactorizationInterval(
            values, execution_deadline(MAX_FACTORING_WORK_SECONDS)
        )
    return values
