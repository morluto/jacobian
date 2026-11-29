"""Bounded contiguous-sum profile execution kernel."""

from __future__ import annotations

from math import isqrt, prod
from time import monotonic
from typing import NoReturn

from jacobian._execution import (
    BackendFailureReason,
    ExecutionResource,
    OperationBackendError,
    OperationExecutionCancelledError,
    OperationExecutionTimeoutError,
    OperationResourceExhaustedError,
    require_execution_deadline,
)
from jacobian.math.number_theory._contiguous_sum_admission import (
    DirectFactorizationInterval,
)
from jacobian.math.number_theory._contiguous_sum_models import (
    ContiguousSumProfileResult,
)
from jacobian.math.number_theory._factorization_kernels import (
    BoundedFactorizationFailure,
    _bounded_direct_factorization,
)


def _raise_factorization_failure(failure: BoundedFactorizationFailure) -> NoReturn:
    if failure.kind == "WORKER_CANCELLED":
        raise OperationExecutionCancelledError("contiguous-sum factorization cancelled")
    if failure.kind in ("WORKER_TIMEOUT", "REQUEST_DEADLINE_EXPIRED"):
        raise OperationExecutionTimeoutError(
            "contiguous-sum factorization deadline expired",
            configured_seconds=failure.timeout_seconds,
            elapsed_seconds=failure.elapsed_seconds,
        )
    if failure.kind in ("STDOUT_LIMIT_EXCEEDED", "STDERR_LIMIT_EXCEEDED"):
        raise OperationResourceExhaustedError(ExecutionResource.OUTPUT)
    if failure.kind == "WORKER_RESOURCE_LIMIT":
        raise OperationResourceExhaustedError(ExecutionResource.MEMORY)
    reason = {
        "WORKER_START_FAILED": BackendFailureReason.STARTUP,
        "WORKER_EXITED": BackendFailureReason.ABNORMAL_EXIT,
        "MALFORMED_OUTPUT": BackendFailureReason.MALFORMED_RESPONSE,
    }.get(failure.kind, BackendFailureReason.INVALID_OUTPUT)
    raise OperationBackendError(reason)


def _odd_primes_up_to(limit: int) -> list[int]:
    """Return odd primes up to ``limit`` with a bounded segmented regime."""

    sieve = bytearray(b"\x01") * (limit + 1)
    if limit >= 0:
        sieve[0] = 0
    if limit >= 1:
        sieve[1] = 0
    if limit >= 4:
        even_composites = (limit - 4) // 2 + 1
        sieve[4 : limit + 1 : 2] = b"\x00" * even_composites

    candidate = sieve.find(b"\x01", 3)
    square_root = isqrt(limit)
    while candidate != -1 and candidate <= square_root:
        first_composite = candidate * candidate
        composite_count = (limit - first_composite) // (2 * candidate) + 1
        sieve[first_composite : limit + 1 : 2 * candidate] = b"\x00" * composite_count
        candidate = sieve.find(b"\x01", candidate + 1)

    primes: list[int] = []
    candidate = sieve.find(b"\x01", 3)
    while candidate != -1:
        primes.append(candidate)
        candidate = sieve.find(b"\x01", candidate + 1)
    return primes


def _segmented_odd_divisor_counts(
    interval: range,
) -> tuple[int, ...]:
    """Count odd divisors over a dense interval without prefix allocation."""

    residuals = list(interval)
    width = len(interval)
    counts = [1] * width
    for prime in _odd_primes_up_to(isqrt(interval.stop - 1)):
        first_multiple = ((interval.start + prime - 1) // prime) * prime
        for multiple in range(first_multiple, interval.stop, prime):
            index = multiple - interval.start
            residual = residuals[index]
            exponent = 0
            while residual % prime == 0:
                residual //= prime
                exponent += 1
            if exponent:
                residuals[index] = residual
                counts[index] *= exponent + 1
    for index, residual in enumerate(residuals):
        while residual % 2 == 0:
            residual //= 2
        if residual > 1:
            counts[index] *= 2
    return tuple(counts)


def _factored_odd_divisor_count(
    value: int,
    *,
    timeout_seconds: float,
    failure: list[BoundedFactorizationFailure],
) -> int | None:
    """Count odd divisors through the bounded factorization worker."""

    factors = _bounded_direct_factorization(
        value, timeout_seconds=timeout_seconds, failure=failure
    )
    if factors is None:
        return None
    return prod(factor.power + 1 for factor in factors if factor.prime % 2)


def run_contiguous_sum_profile(
    admission: range | DirectFactorizationInterval,
) -> ContiguousSumProfileResult:
    """Count consecutive positive sums via the odd divisors of each integer."""
    if isinstance(admission, range):
        return ContiguousSumProfileResult._complete_from_kernel(
            interval=admission, counts=_segmented_odd_divisor_counts(admission)
        )

    counts: list[int] = []
    for value in admission.values:
        require_execution_deadline(admission.deadline)
        failures: list[BoundedFactorizationFailure] = []
        count = _factored_odd_divisor_count(
            value,
            timeout_seconds=max(0.0, admission.deadline - monotonic()),
            failure=failures,
        )
        if count is None:
            if not failures:
                raise RuntimeError("factorization failed without a classified reason")
            _raise_factorization_failure(failures[0])
        counts.append(count)
    require_execution_deadline(admission.deadline)
    result = ContiguousSumProfileResult._complete_from_kernel(
        interval=admission.values, counts=tuple(counts)
    )
    require_execution_deadline(admission.deadline)
    return result


__all__ = ["run_contiguous_sum_profile"]
