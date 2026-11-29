"""Tests for contiguous-sum representation profiles."""

from time import monotonic

import pytest
from pydantic import ValidationError
from tests.error_assertions import error_code

from jacobian._execution import OperationExecutionTimeoutError, request_execution
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.number_theory._contiguous_sum import (
    CONTIGUOUS_SUM_OPERATION,
    compute_contiguous_sum_profile,
)
from jacobian.math.number_theory._contiguous_sum_models import (
    ContiguousSumProfileRequest,
    ContiguousSumProfileResult,
)
from jacobian.math.number_theory.operations import contiguous_sum_profile


def test_profiles_count_positive_consecutive_sums() -> None:
    maximum = 512
    counts = [0] * (maximum + 1)
    for start in range(1, maximum + 1):
        total = 0
        for end in range(start, maximum + 1):
            total += end
            if total > maximum:
                break
            counts[total] += 1
    result = contiguous_sum_profile(1, maximum)
    assert [(r.n, r.representation_count) for r in result.rows] == list(
        enumerate(counts[1:], 1)
    )


@pytest.mark.parametrize("value", [True, "01"])
def test_request_endpoints_are_strict_integers(value: object) -> None:
    with pytest.raises(ValidationError):
        ContiguousSumProfileRequest.model_validate(
            {"lower_bound": value, "upper_bound": value}
        )


def test_high_magnitude_singleton_does_not_allocate_to_upper_bound() -> None:
    result = compute_contiguous_sum_profile(
        ContiguousSumProfileRequest(
            lower_bound=1099511627776, upper_bound=1099511627776
        )
    )
    assert result.rows[0].representation_count == 1


@pytest.mark.parametrize("n", [True, 10**20])
def test_invalid_native_endpoints_are_domain_errors(n: int) -> None:
    with pytest.raises(OperationDomainValidationError):
        contiguous_sum_profile(n, n)


def test_high_magnitude_width_is_admitted_at_request_parse_but_rejected_before_kernel() -> (
    None
):
    request = ContiguousSumProfileRequest(
        lower_bound=1000000000001, upper_bound=1000000000129
    )

    with pytest.raises(ValueError) as exc_info:
        compute_contiguous_sum_profile(request)
    assert error_code(exc_info.value) == "number_theory.contiguous_sum_factoring_width"


def test_large_endpoint_uses_canonical_strings_and_immutable_rows() -> None:
    result = compute_contiguous_sum_profile(
        ContiguousSumProfileRequest(
            lower_bound=9007199254740992,
            upper_bound=9007199254740992,
        )
    )

    assert result.lower_bound == 9007199254740992
    assert result.upper_bound == 9007199254740992
    assert result.rows[0].n == 9007199254740992
    assert isinstance(result.rows, tuple)
    with pytest.raises(AttributeError):
        result.rows.append(result.rows[0])  # type: ignore[attr-defined]


def test_unknown_profile_rejects_rows() -> None:
    with pytest.raises(ValidationError):
        ContiguousSumProfileResult.model_validate(
            {
                "status": "UNKNOWN",
                "lower_bound": "1000000000001",
                "upper_bound": "1000000000001",
                "rows": [{"n": "1000000000001", "representation_count": 1}],
                "detail": "worker did not finish",
            }
        )


def test_complete_profile_rejects_legacy_worker_diagnostics() -> None:
    with pytest.raises(ValidationError):
        ContiguousSumProfileResult.model_validate(
            {
                "status": "COMPLETE",
                "lower_bound": 1,
                "upper_bound": 1,
                "rows": [{"n": 1, "representation_count": 1}],
                "diagnostic": {
                    "failure": "WORKER_TIMEOUT",
                    "timeout_layer": "WORKER_WALL",
                    "elapsed_ms": 1,
                    "worker_timeout_ms": 60_000,
                    "budget_seconds": 60,
                    "operation_version": "1",
                    "repository_revision": "unknown",
                },
            }
        )


def test_expired_direct_profile_is_an_operational_timeout() -> None:
    with (
        request_execution(started_at=monotonic() - 61),
        pytest.raises(OperationExecutionTimeoutError),
    ):
        contiguous_sum_profile(1_000_000_000_001, 1_000_000_000_001)


def test_request_schema_publishes_coupled_bounds() -> None:
    schema = ContiguousSumProfileRequest.model_json_schema()
    description = schema["description"]
    bounds = schema["x-jacobian-bounds"]

    assert "100,000" in description
    assert "direct factorization" in description
    assert schema["properties"]["lower_bound"]["type"] == "string"
    assert bounds["max_interval_width"] == 100_000
    assert CONTIGUOUS_SUM_OPERATION.examples[0].description.endswith(
        "interval must contain at most 100,000 integers."
    )
