from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic

import pytest
from flint import arb, ctx

from jacobian._execution import (
    OperationExecutionCancelledError,
    OperationExecutionStage,
    OperationExecutionTimeoutError,
    TimeoutOwner,
    bind_request_deadline,
    request_execution,
    request_stage,
)
from jacobian._flint import flint_workprec
from jacobian.process import bounded_process_cancellation


def _exp_one_interval() -> tuple[tuple[int, int], tuple[int, int]]:
    value = arb(1).exp()
    lower_mantissa, lower_exponent = value.lower().man_exp()
    upper_mantissa, upper_exponent = value.upper().man_exp()
    return (
        (int(lower_mantissa), int(lower_exponent)),
        (int(upper_mantissa), int(upper_exponent)),
    )


def test_flint_workprec_serializes_real_arb_precision_and_restores_context() -> None:
    original_precision = ctx.prec
    with flint_workprec(32):
        expected_low_precision = _exp_one_interval()
    with flint_workprec(512):
        expected_high_precision = _exp_one_interval()

    second_attempting = Event()
    second_entered = Event()

    def high_precision_worker() -> tuple[tuple[int, int], tuple[int, int]]:
        second_attempting.set()
        with flint_workprec(512):
            second_entered.set()
            assert ctx.prec == 512
            return _exp_one_interval()

    with ThreadPoolExecutor(max_workers=1) as workers:
        with flint_workprec(32):
            high_future = workers.submit(high_precision_worker)
            assert second_attempting.wait(timeout=2)
            assert not second_entered.wait(timeout=0.25)
            assert ctx.prec == 32
            low_precision = _exp_one_interval()
        high_precision = high_future.result(timeout=2)

    assert low_precision == expected_low_precision
    assert high_precision == expected_high_precision
    assert ctx.prec == original_precision


def test_flint_workprec_is_reentrant_and_restores_nested_precision() -> None:
    original_precision = ctx.prec

    with flint_workprec(64):
        outer_interval = _exp_one_interval()
        assert ctx.prec == 64
        with flint_workprec(256, deadline=monotonic() + 0.25):
            inner_interval = _exp_one_interval()
            assert ctx.prec == 256
        assert ctx.prec == 64

    assert outer_interval != inner_interval
    assert ctx.prec == original_precision


def test_flint_workprec_rejects_an_expired_native_deadline() -> None:
    original_precision = ctx.prec

    with flint_workprec(64):
        with (
            pytest.raises(
                OperationExecutionTimeoutError,
                match="python-flint precision context",
            ),
            flint_workprec(256, deadline=monotonic() - 1.0),
        ):
            raise AssertionError("expired native deadline entered the context")
        assert ctx.prec == 64

    assert ctx.prec == original_precision


def test_flint_workprec_restores_precision_after_body_failure() -> None:
    original_precision = ctx.prec

    with pytest.raises(RuntimeError, match="test body failed"), flint_workprec(80):
        assert ctx.prec == 80
        _exp_one_interval()
        raise RuntimeError("test body failed")

    assert ctx.prec == original_precision


def test_flint_workprec_lock_wait_uses_the_request_deadline() -> None:
    original_precision = ctx.prec

    def wait_for_context() -> None:
        started = monotonic()
        with request_execution(started):
            bind_request_deadline(started + 0.05)
            with flint_workprec(128):
                pytest.fail("expired lock wait entered the context")

    with ThreadPoolExecutor(max_workers=1) as workers, flint_workprec(96):
        waiter = workers.submit(wait_for_context)
        with pytest.raises(
            OperationExecutionTimeoutError, match="python-flint precision context"
        ):
            waiter.result(timeout=2)

    assert ctx.prec == original_precision


def test_flint_workprec_queued_wait_observes_request_cancellation() -> None:
    original_precision = ctx.prec
    first_check = Event()
    cancelled = Event()

    class Cancellation:
        def is_set(self) -> bool:
            observed = cancelled.is_set()
            first_check.set()
            return observed

    def wait_for_context() -> None:
        with (
            bounded_process_cancellation(Cancellation()),
            flint_workprec(256, deadline=monotonic() + 3),
        ):
            pytest.fail("cancelled waiter entered the context")

    with ThreadPoolExecutor(max_workers=1) as workers, flint_workprec(96):
        waiter = workers.submit(wait_for_context)
        assert first_check.wait(timeout=2)
        cancelled.set()
        with pytest.raises(
            OperationExecutionCancelledError, match="python-flint precision context"
        ):
            waiter.result(timeout=2)

    assert ctx.prec == original_precision


def test_flint_workprec_rechecks_cancellation_after_lock_acquisition() -> None:
    first_check = Event()
    allow_return = Event()
    cancelled = Event()

    class GatedCancellation:
        def is_set(self) -> bool:
            observed = cancelled.is_set()
            first_check.set()
            assert allow_return.wait(timeout=2)
            return observed

    def wait_for_context() -> None:
        with (
            bounded_process_cancellation(GatedCancellation()),
            flint_workprec(256, deadline=monotonic() + 3),
        ):
            pytest.fail("cancelled waiter entered the context")

    original_precision = ctx.prec
    with ThreadPoolExecutor(max_workers=1) as workers:
        with flint_workprec(96):
            waiter = workers.submit(wait_for_context)
            assert first_check.wait(timeout=2)
            cancelled.set()
        # Let the waiter return its stale False only once the lock is free.
        allow_return.set()
        with pytest.raises(
            OperationExecutionCancelledError, match="python-flint precision context"
        ):
            waiter.result(timeout=2)

    assert ctx.prec == original_precision


def test_precision_lock_observes_earliest_cutoff_and_current_stage() -> None:
    now = monotonic()
    original = ctx.prec
    for owner in TimeoutOwner:
        for local_offset, bound_offset, expected_owner in (
            (None, None, owner),
            (0, None, owner),
            (1, None, owner),
            (-1, None, TimeoutOwner.OPERATION_WALL),
            (1, -1, TimeoutOwner.OPERATION_WALL),
        ):
            for stage in OperationExecutionStage:
                with (
                    request_execution(
                        now - 10, outer_deadline=now - 2, timeout_owner=owner
                    ),
                    request_stage(stage),
                ):
                    if bound_offset is not None:
                        bind_request_deadline(now - 2 + bound_offset)
                    deadline = (
                        now - 2 + local_offset if local_offset is not None else None
                    )
                    with (
                        pytest.raises(OperationExecutionTimeoutError) as caught,
                        flint_workprec(128, deadline=deadline),
                    ):
                        pytest.fail("expired wait changed precision")
                assert caught.value.timeout_owner is expected_owner
                assert caught.value.stage is stage
                assert ctx.prec == original
