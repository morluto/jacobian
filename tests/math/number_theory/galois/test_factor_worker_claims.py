"""The parent authenticates factor claims against the admitted polynomial."""

import json
from dataclasses import replace
from typing import Any

import pytest

from jacobian import process
from jacobian._execution import BackendFailureReason, OperationBackendError
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.math.number_theory.galois.operations import galois_factor


@pytest.mark.parametrize(
    ("source", "reported", "reason"),
    [
        pytest.param(
            (1, 0, 1),
            [[[1, 0, 1], 1]],
            BackendFailureReason.INVALID_OUTPUT,
            id="reducible-factor",
        ),
        pytest.param(
            (2, 0, 1),
            [[[1, 1], 2]],
            BackendFailureReason.INVALID_OUTPUT,
            id="different-product",
        ),
        pytest.param(
            (1, 2, 1),
            [[[1, 1], 1], [[1, 1], 1]],
            BackendFailureReason.MALFORMED_RESPONSE,
            id="duplicate-factor",
        ),
    ],
)
def test_worker_rejects_false_finite_field_factorizations(
    source: tuple[int, ...],
    reported: list[Any],
    reason: BackendFailureReason,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_worker = process.run_bounded_process

    def replace_claim(*args: Any, **kwargs: Any) -> process.BoundedProcessResult:
        completed = run_worker(*args, **kwargs)
        claim = [1, reported]
        assert json.loads(completed.stdout)["result"] != claim
        return replace(completed, stdout=encode_worker_result_frame(claim))

    monkeypatch.setattr(process, "run_bounded_process", replace_claim)
    with pytest.raises(OperationBackendError) as error:
        galois_factor(5, source)
    assert error.value.reason is reason
