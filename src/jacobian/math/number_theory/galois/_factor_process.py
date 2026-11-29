"""Bounded deterministic dense finite-field factorization through SymPy."""

import json
import math
import sys
import time
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from jacobian._execution import (
    BackendFailureReason,
    OperationBackendError,
    OperationExecutionTimeoutError,
    OperationPhaseLease,
    current_request_execution,
    lease_operation_phases,
    request_checkpoint,
    request_execution,
)
from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.number_theory.galois._models import (
    MAX_FACTOR_DEGREE,
    MAX_FIELD_ORDER,
    FiniteFieldFactor,
    GaloisFactorResult,
)
from jacobian.process import (
    ProcessResourceLimits,
    run_checked_worker_process,
    worker_environment,
)

MAX_FACTOR_WORK = 1_000_000_000
FACTOR_WALL_SECONDS = 60.0
_FACTOR_WORKER = Path(__file__).resolve().with_name("_factor_worker.py")
_RESPONSE_BYTES = 16_384


def factor_mod_prime(prime: int, coefficients: tuple[int, ...]) -> GaloisFactorResult:
    """Admit once, then retain units and square-free multiplicities.

    SymPy's deterministic Berlekamp implementation scans at most d kernel
    vectors and p residues. Across the current disjoint factors, reduction
    and Euclidean gcd cost O(d^2) scalar updates per vector/residue. Matrix
    construction costs O(p*d^2), elimination O(d^3); square-free stages have
    total degree at most d. 32*(p+1)*d^3 reserves these classical updates,
    including square-free decomposition and conversion. Residues and scalar
    products stay below p and p^2; storage is O(d^2), and factor output has
    at most 2*d coefficients (multiplicities do not expand the output).

    FLINT's faster splitter uses unbounded random retries. The maintained
    deterministic path retains a finite work bound. A supervised worker
    makes both square-free decomposition and Berlekamp splitting killable;
    the shared 60-second deadline is a safety limit, not the work bound.
    """
    degree = len(coefficients) - 1
    work = 32 * (prime + 1) * degree**3
    if (
        not 1 <= degree <= MAX_FACTOR_DEGREE
        or not 2 <= prime <= MAX_FIELD_ORDER
        or work > MAX_FACTOR_WORK
    ):
        raise OperationResourceAdmissionError(
            location=("coefficients",),
            code="galois_theory.factor_work_bound",
            message=f"factor degree={degree}, prime={prime}, work={work}; limits: degree {MAX_FACTOR_DEGREE}, prime {MAX_FIELD_ORDER}, work {MAX_FACTOR_WORK}",
        )
    if current_request_execution() is None:
        with request_execution(time.monotonic()):
            return _factor_polynomial(prime, coefficients)
    return _factor_polynomial(prime, coefficients)


def _factor_polynomial(prime: int, coefficients: tuple[int, ...]) -> GaloisFactorResult:
    degree = len(coefficients) - 1
    # Reconstruction stays within degree d. The distinct-degree tests work on
    # factors whose total degree is at most d, each with bounded modular
    # composition and gcd over a one-word prime.
    lease = lease_operation_phases(
        FACTOR_WALL_SECONDS,
        admitted_response_bytes=_RESPONSE_BYTES,
        validation_work=degree**3,
    )
    input_bytes = json.dumps([prime, coefficients]).encode("utf-8")
    try:
        with TemporaryDirectory(prefix="jacobian-finite-field-") as directory:
            request_checkpoint("before finite-field worker startup", lease=lease)
            remaining = lease.backend_deadline - time.monotonic()
            if remaining <= 0:
                raise OperationExecutionTimeoutError(
                    "finite-field factorization expired"
                )
            result = run_checked_worker_process(
                [sys.executable, str(_FACTOR_WORKER)],
                input_bytes=input_bytes,
                timeout_seconds=remaining,
                environment=worker_environment(locale="C.UTF-8"),
                # At most 2*d residue coefficients plus d multiplicities.
                stdout_limit=_RESPONSE_BYTES,
                stderr_limit=16_384,
                resource_limits=ProcessResourceLimits(
                    cpu_seconds=math.ceil(FACTOR_WALL_SECONDS) + 1,
                    address_space_bytes=1024 * 1024 * 1024,
                    file_size_bytes=1024 * 1024,
                ),
                cwd=directory,
                decode_result=partial(
                    _decode_factorization,
                    prime=prime,
                    coefficients=coefficients,
                    lease=lease,
                ),
            )
    except OperationExecutionTimeoutError as error:
        lease.attribute_timeout(error)
        raise
    except OSError as error:
        request_checkpoint("during finite-field factorization", lease=lease)
        raise OperationBackendError(BackendFailureReason.STARTUP) from error
    request_checkpoint("after finite-field factorization", lease=lease)
    return result


def _decode_factorization(
    payload: object,
    *,
    prime: int,
    coefficients: tuple[int, ...],
    lease: OperationPhaseLease,
) -> GaloisFactorResult:
    if not isinstance(payload, list) or len(payload) != 2:
        raise ValueError("expected unit and factors")
    unit, entries = payload
    degree = len(coefficients) - 1
    if not isinstance(entries, list) or not 1 <= len(entries) <= degree:
        raise ValueError("invalid factor count")
    factors = []
    for entry in entries:
        if not isinstance(entry, list) or len(entry) != 2:
            raise ValueError("invalid factor entry")
        factor, multiplicity = entry
        if (
            not isinstance(factor, list)
            or not 2 <= len(factor) <= degree + 1
            or any(type(value) is not int for value in factor)
        ):
            raise ValueError("invalid factor coefficient array")
        factors.append(
            FiniteFieldFactor(coefficients=tuple(factor), multiplicity=multiplicity)
        )
    result = GaloisFactorResult(
        field_order=prime,
        source_coefficients=coefficients,
        unit=unit,
        factors=tuple(factors),
    )
    _require_factorization(result, lease)
    return result


def _require_factorization(
    result: GaloisFactorResult, lease: OperationPhaseLease
) -> None:
    from flint import fmpz_mod_poly_ctx

    ring = fmpz_mod_poly_ctx(result.field_order)
    product = ring(result.unit)
    for factor in result.factors:
        request_checkpoint("during finite-field response validation", lease=lease)
        polynomial = ring(list(factor.coefficients))
        if not polynomial.is_irreducible():
            raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)
        product *= polynomial**factor.multiplicity
    if product != ring(list(result.source_coefficients)):
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)
    request_checkpoint("after finite-field response validation", lease=lease)
