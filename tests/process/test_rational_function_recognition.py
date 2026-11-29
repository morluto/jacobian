"""Process-boundary tests for rational-function coprimality recognition."""

from __future__ import annotations

from time import monotonic
from typing import Any

import pytest

from jacobian._exact import CanonicalRational
from jacobian._execution import (
    BackendFailureReason,
    OperationBackendError,
    OperationExecutionTimeoutError,
    request_execution,
)
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.math.polynomials.rational_functions._recognition_process import (
    RationalFunctionRecognitionCandidate,
    recognize_canonical_rational_functions,
)
from jacobian.math.polynomials.values import (
    RationalFunction,
    RationalPolynomialTerm,
    SparseRationalPolynomial,
)
from jacobian.process import BoundedProcessResult, ProcessResourceLimits


def _polynomial(*terms: tuple[int, tuple[int, ...]]) -> SparseRationalPolynomial:
    return SparseRationalPolynomial(
        terms=tuple(
            RationalPolynomialTerm(
                coefficient=CanonicalRational(num=coefficient, den=1),
                exponents=exponents,
            )
            for coefficient, exponents in terms
        )
    )


def _candidate() -> RationalFunctionRecognitionCandidate:
    return RationalFunctionRecognitionCandidate(
        owner="vector_field",
        component=0,
        value=RationalFunction(
            variables=("x",),
            numerator=_polynomial((1, (1,))),
            denominator=_polynomial((1, (1,)), (1, (0,))),
        ),
    )


def test_recognition_worker_timeout_uses_the_remaining_request_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jacobian import process

    observed: dict[str, Any] = {}

    def timed_out(*args: Any, **kwargs: Any) -> BoundedProcessResult:
        observed.update(kwargs)
        return BoundedProcessResult(
            returncode=None,
            stdout=b"",
            stderr=b"",
            stdout_exceeded=False,
            stderr_exceeded=False,
            timed_out=True,
        )

    monkeypatch.setattr(process, "run_bounded_process", timed_out)
    started = monotonic()
    deadline = started + 5.0

    with (
        request_execution(started),
        pytest.raises(
            OperationExecutionTimeoutError,
            match="worker deadline expired",
        ),
    ):
        recognize_canonical_rational_functions((_candidate(),), deadline=deadline)

    assert 0 < observed["timeout_seconds"] <= 5.0
    resource_limits = observed["resource_limits"]
    assert isinstance(resource_limits, ProcessResourceLimits)
    assert resource_limits.cpu_seconds is not None
    assert resource_limits.address_space_bytes is not None
    assert resource_limits.file_size_bytes is not None
    assert str(observed["cwd"]).split("/")[-1].startswith("jacobian-coprimality-")


@pytest.mark.parametrize("first_common_factor", [None, 0, 1, 2])
def test_recognition_reports_the_first_non_coprime_fraction(
    first_common_factor: int | None,
) -> None:
    coprime = _candidate().value
    not_coprime = RationalFunction(
        variables=("x",),
        numerator=_polynomial((1, (2,))),
        denominator=_polynomial((1, (1,))),
    )
    candidates = tuple(
        RationalFunctionRecognitionCandidate(
            owner="scalar",
            component=index,
            value=not_coprime
            if first_common_factor is not None and index >= first_common_factor
            else coprime,
        )
        for index in range(3)
    )
    result = recognize_canonical_rational_functions(
        candidates, deadline=monotonic() + 30
    )
    if first_common_factor is None:
        assert result.non_coprime is None
        assert result.recognized_candidates == len(candidates)
    else:
        assert result.non_coprime is candidates[first_common_factor]
        assert result.recognized_candidates == first_common_factor + 1


@pytest.mark.parametrize(
    "report",
    [
        {
            "status": "CANONICAL",
            "recognized_candidates": 2,
            "owner": "vector_field",
            "component": 0,
        },
        {
            "status": "NOT_COPRIME",
            "recognized_candidates": 0,
            "owner": "vector_field",
            "component": 0,
        },
        {
            "status": "NOT_COPRIME",
            "recognized_candidates": 1,
            "owner": "tensor",
            "component": 1,
        },
        {
            "status": "NOT_COPRIME",
            "recognized_candidates": 1,
            "owner": "vector_field",
            "component": False,
        },
    ],
)
def test_contradictory_worker_prefix_is_a_backend_failure(
    monkeypatch: pytest.MonkeyPatch, report: dict[str, object]
) -> None:
    from jacobian import process

    def completed(*args: Any, **kwargs: Any) -> BoundedProcessResult:
        return BoundedProcessResult(
            returncode=0,
            stdout=encode_worker_result_frame(report),
            stderr=b"",
            stdout_exceeded=False,
            stderr_exceeded=False,
            timed_out=False,
        )

    monkeypatch.setattr(process, "run_bounded_process", completed)
    first = _candidate()
    second = RationalFunctionRecognitionCandidate(
        owner="tensor", component=1, value=first.value
    )
    with pytest.raises(OperationBackendError) as caught:
        recognize_canonical_rational_functions(
            (first, second), deadline=monotonic() + 30
        )
    assert caught.value.reason is BackendFailureReason.MALFORMED_RESPONSE


def test_launch_failure_is_a_backend_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from jacobian import process

    failure = OSError("cannot launch worker")

    def unavailable(*args: Any, **kwargs: Any) -> BoundedProcessResult:
        raise failure

    monkeypatch.setattr(process, "run_bounded_process", unavailable)
    with pytest.raises(OperationBackendError) as caught:
        recognize_canonical_rational_functions(
            (_candidate(),), deadline=monotonic() + 30
        )
    assert caught.value.reason is BackendFailureReason.STARTUP
    assert caught.value.__cause__ is failure
