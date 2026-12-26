"""Process-boundary behavior for number-field integral-basis workers."""

from __future__ import annotations

import hashlib
import time
from fractions import Fraction
from pathlib import Path

import pytest
from tests.support.worker_results import CANCELLED, TIMED_OUT, completed_process

from jacobian import process as process_runtime
from jacobian._execution import (
    OperationExecutionCancelledError,
    OperationExecutionTimeoutError,
    request_execution,
)
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.canonical import loads_strict_json
from jacobian.math.number_theory.number_fields._models import (
    NumberFieldRingOfIntegersRequest,
)
from jacobian.math.number_theory.number_fields._ring_of_integers_process import (
    compute_nf_ring_of_integers,
)
from jacobian.math.number_theory.number_fields.values import (
    SimpleNumberFieldPresentation,
)
from jacobian.process import BoundedProcessResult, ProcessResourceLimits


def _request() -> NumberFieldRingOfIntegersRequest:
    return NumberFieldRingOfIntegersRequest(
        field=SimpleNumberFieldPresentation(coefficients_descending=(1, 0, -5))
    )


def test_ring_worker_golden_field_returns_canonical_basis_members() -> None:
    result = compute_nf_ring_of_integers(_request())

    assert result.field_discriminant == 5
    assert [
        [coefficient.as_fraction() for coefficient in element.coefficients_ascending]
        for element in result.basis
    ] == [[Fraction(1), Fraction(0)], [Fraction(1, 2), Fraction(1, 2)]]
    assert all(element.presentation is result.field for element in result.basis)


@pytest.mark.parametrize(
    ("result", "error"),
    [
        (CANCELLED, OperationExecutionCancelledError),
        (TIMED_OUT, OperationExecutionTimeoutError),
    ],
)
def test_ring_worker_stop_reason(
    monkeypatch: pytest.MonkeyPatch,
    result: BoundedProcessResult,
    error: type[Exception],
) -> None:
    monkeypatch.setattr(
        process_runtime, "run_bounded_process", lambda *_args, **_kwargs: result
    )
    with pytest.raises(error):
        compute_nf_ring_of_integers(_request())


def test_ring_worker_shares_prior_request_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_to_launch(*_args: object, **_kwargs: object) -> BoundedProcessResult:
        raise AssertionError("expired request must not launch a worker")

    monkeypatch.setattr(process_runtime, "run_bounded_process", fail_to_launch)

    with (
        request_execution(time.monotonic() - 61),
        pytest.raises(OperationExecutionTimeoutError),
    ):
        compute_nf_ring_of_integers(_request())


def test_ring_worker_uses_private_cwd_and_os_resource_limits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: dict[str, object] = {}

    def complete_worker(command: object, **kwargs: object) -> BoundedProcessResult:
        recorded["command"] = command
        recorded.update(kwargs)
        input_bytes = kwargs["input_bytes"]
        assert isinstance(input_bytes, bytes)
        response = {
            "basis": [
                [
                    {"num": "1", "den": "1"},
                    {"num": "0", "den": "1"},
                ],
                [
                    {"num": "1", "den": "2"},
                    {"num": "1", "den": "2"},
                ],
            ],
            "discriminant": "5",
            "kind": "complete",
            "request_digest": hashlib.sha256(input_bytes).hexdigest(),
        }
        return completed_process(stdout=encode_worker_result_frame(response))

    monkeypatch.setattr(process_runtime, "run_bounded_process", complete_worker)

    result = compute_nf_ring_of_integers(_request())

    assert result.field_discriminant == 5
    command = recorded["command"]
    assert isinstance(command, list)
    assert command[-1] == "--basis"
    raw_input = recorded["input_bytes"]
    assert isinstance(raw_input, bytes)
    payload = loads_strict_json(raw_input)
    assert isinstance(payload, dict)
    # Admission algebra now runs inside the worker, so the parent sends only
    # the source field.
    assert set(payload) == {"field"}
    assert recorded["resource_limits"] == ProcessResourceLimits(
        cpu_seconds=60,
        address_space_bytes=1024 * 1024 * 1024,
        file_size_bytes=1024 * 1024,
    )
    assert Path(str(recorded["cwd"])).name.startswith("jacobian-number-field-")
