"""Killable exact coprimality recognition for rational functions."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from jacobian._execution import (
    BackendFailureReason,
    OperationBackendError,
    OperationExecutionTimeoutError,
    require_execution_deadline,
)
from jacobian.canonical import encode_strict_json, format_canonical_integer
from jacobian.math.polynomials.values import (
    RationalFunction,
    SparseRationalPolynomial,
)

_WORKER_PATH = Path(__file__).resolve().with_name("_recognition_worker.py")
_RECOGNITION_STDOUT_BYTES = 64 * 1024
_RECOGNITION_STDERR_BYTES = 64 * 1024
_RECOGNITION_ADDRESS_SPACE_BYTES = 1024 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class RationalFunctionRecognitionCandidate:
    owner: str
    component: int
    value: RationalFunction


@dataclass(frozen=True, slots=True)
class RationalFunctionRecognitionResult:
    recognized_candidates: int
    non_coprime: RationalFunctionRecognitionCandidate | None = None


def _is_unit_polynomial(
    polynomial: SparseRationalPolynomial, variable_count: int
) -> bool:
    return (
        len(polynomial.terms) == 1
        and polynomial.terms[0].coefficient.as_fraction() == 1
        and polynomial.terms[0].exponents == (0,) * variable_count
    )


def _is_nonzero_constant(polynomial: SparseRationalPolynomial) -> bool:
    return len(polynomial.terms) == 1 and not any(polynomial.terms[0].exponents)


def needs_coprimality_check(value: RationalFunction) -> bool:
    """Zero, a constant numerator, or a unit denominator establishes coprimality."""
    return bool(value.numerator.terms and value.variables) and not (
        _is_nonzero_constant(value.numerator)
        or _is_unit_polynomial(value.denominator, len(value.variables))
    )


def gcd_recognition_values(
    values: tuple[RationalFunction, ...],
) -> tuple[RationalFunction, ...]:
    """Return authored fractions whose coprimality is not a constant witness."""

    return tuple(
        value for value in dict.fromkeys(values) if needs_coprimality_check(value)
    )


def _polynomial_payload(polynomial: SparseRationalPolynomial) -> list[list[Any]]:
    return [
        [
            *term.exponents,
            format_canonical_integer(term.coefficient.num),
            format_canonical_integer(term.coefficient.den),
        ]
        for term in polynomial.terms
    ]


def _worker_payload(
    candidates: tuple[RationalFunctionRecognitionCandidate, ...],
) -> bytes:
    return encode_strict_json(
        {
            "candidates": [
                {
                    "owner": candidate.owner,
                    "component": candidate.component,
                    "variable_count": len(candidate.value.variables),
                    "numerator": _polynomial_payload(candidate.value.numerator),
                    "denominator": _polynomial_payload(candidate.value.denominator),
                }
                for candidate in candidates
            ]
        }
    )


def _decode_recognition_result(
    value: object, candidates: tuple[RationalFunctionRecognitionCandidate, ...]
) -> RationalFunctionRecognitionResult:
    if not isinstance(value, dict):
        raise ValueError("recognition worker result must be an object")
    count = value.get("recognized_candidates")
    if type(count) is not int:
        raise ValueError("recognition worker result requires an integer count")
    if (
        value.get("status") == "CANONICAL"
        and set(value) == {"status", "recognized_candidates"}
        and count == len(candidates)
    ):
        return RationalFunctionRecognitionResult(count)
    if (
        value.get("status") == "NOT_COPRIME"
        and set(value) == {"status", "recognized_candidates", "owner", "component"}
        and 1 <= count <= len(candidates)
    ):
        candidate = candidates[count - 1]
        if (
            value["owner"] == candidate.owner
            and type(value["component"]) is int
            and value["component"] == candidate.component
        ):
            return RationalFunctionRecognitionResult(count, candidate)
    raise ValueError("recognition worker result does not match the inspected prefix")


def recognize_canonical_rational_functions(
    candidates: tuple[RationalFunctionRecognitionCandidate, ...],
    *,
    deadline: float,
) -> RationalFunctionRecognitionResult:
    """Recognize one admitted component batch under the request deadline."""

    if not candidates:
        return RationalFunctionRecognitionResult(recognized_candidates=0)

    from time import monotonic

    from jacobian.process import (
        ProcessResourceLimits,
        run_checked_worker_process,
        worker_environment,
    )

    require_execution_deadline(deadline)
    payload = _worker_payload(candidates)
    require_execution_deadline(deadline)
    try:
        with TemporaryDirectory(prefix="jacobian-coprimality-") as worker_directory:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise OperationExecutionTimeoutError(
                    "operation deadline expired before coprimality recognition"
                )
            response = run_checked_worker_process(
                [sys.executable, str(_WORKER_PATH)],
                input_bytes=payload,
                timeout_seconds=remaining,
                environment=worker_environment(locale="C.UTF-8"),
                stdout_limit=_RECOGNITION_STDOUT_BYTES,
                stderr_limit=_RECOGNITION_STDERR_BYTES,
                resource_limits=ProcessResourceLimits(
                    cpu_seconds=max(1, math.ceil(remaining)),
                    address_space_bytes=_RECOGNITION_ADDRESS_SPACE_BYTES,
                    file_size_bytes=_RECOGNITION_STDOUT_BYTES,
                ),
                cwd=worker_directory,
                decode_result=lambda value: _decode_recognition_result(
                    value, candidates
                ),
            )
    except OperationExecutionTimeoutError:
        raise
    except OSError as exc:
        raise OperationBackendError(BackendFailureReason.STARTUP) from exc
    require_execution_deadline(deadline)
    return response


__all__ = [
    "RationalFunctionRecognitionCandidate",
    "RationalFunctionRecognitionResult",
    "gcd_recognition_values",
    "needs_coprimality_check",
    "recognize_canonical_rational_functions",
]
