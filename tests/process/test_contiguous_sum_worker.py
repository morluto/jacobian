"""Process-boundary behavior for contiguous-sum profiling."""

from pathlib import Path

import pytest
from tests.support.worker_results import CANCELLED, TIMED_OUT, completed_process

from jacobian import process as process_runtime
from jacobian._execution import (
    BackendFailureReason,
    ExecutionResource,
    OperationBackendError,
    OperationExecutionCancelledError,
    OperationExecutionTimeoutError,
    OperationResourceExhaustedError,
)
from jacobian.math.number_theory._contiguous_sum import compute_contiguous_sum_profile
from jacobian.math.number_theory._contiguous_sum_models import (
    ContiguousSumProfileRequest,
)
from jacobian.math.number_theory._factorization_kernels import (
    _FACTORIZATION_WORKER_ADDRESS_SPACE_BYTES,
    _FACTORIZATION_WORKER_FILE_SIZE_BYTES,
)
from jacobian.process import BoundedProcessResult, ProcessResourceLimits


def test_timed_out_high_magnitude_profile_is_an_operational_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: dict[str, object] = {}

    def timed_out_worker(*_args: object, **kwargs: object) -> BoundedProcessResult:
        recorded.update(kwargs)
        return TIMED_OUT

    monkeypatch.setattr(process_runtime, "run_bounded_process", timed_out_worker)

    with pytest.raises(OperationExecutionTimeoutError):
        compute_contiguous_sum_profile(
            ContiguousSumProfileRequest(
                lower_bound=1099511627776,
                upper_bound=1099511627776,
            )
        )
    assert recorded["resource_limits"] == ProcessResourceLimits(
        cpu_seconds=60,
        address_space_bytes=_FACTORIZATION_WORKER_ADDRESS_SPACE_BYTES,
        file_size_bytes=_FACTORIZATION_WORKER_FILE_SIZE_BYTES,
    )
    assert Path(str(recorded["cwd"])).name.startswith("jacobian-direct-factor-")


@pytest.mark.parametrize(
    ("completed", "error_type", "detail"),
    [
        (
            CANCELLED,
            OperationExecutionCancelledError,
            None,
        ),
        (
            completed_process(returncode=None, stdout_exceeded=True),
            OperationResourceExhaustedError,
            ExecutionResource.OUTPUT,
        ),
        (
            completed_process(returncode=-9),
            OperationResourceExhaustedError,
            ExecutionResource.MEMORY,
        ),
        (
            completed_process(returncode=0xC0000005),
            OperationBackendError,
            BackendFailureReason.ABNORMAL_EXIT,
        ),
        (
            completed_process(stdout=b"not json"),
            OperationBackendError,
            BackendFailureReason.MALFORMED_RESPONSE,
        ),
    ],
)
def test_worker_stop_reason_maps_to_operational_error(
    monkeypatch: pytest.MonkeyPatch,
    completed: BoundedProcessResult,
    error_type: type[Exception],
    detail: object,
) -> None:
    monkeypatch.setattr(
        process_runtime, "run_bounded_process", lambda *_args, **_kwargs: completed
    )

    with pytest.raises(error_type) as raised:
        compute_contiguous_sum_profile(
            ContiguousSumProfileRequest(
                lower_bound=1099511627776,
                upper_bound=1099511627776,
            )
        )
    if isinstance(raised.value, OperationResourceExhaustedError):
        assert raised.value.resource == detail
    if isinstance(raised.value, OperationBackendError):
        assert raised.value.reason == detail
