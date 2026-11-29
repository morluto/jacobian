"""Backend phase leases retain reserves inside the effective request deadline."""

from __future__ import annotations

import time
from contextlib import nullcontext
from contextvars import copy_context
from itertools import product
from threading import Event

import pytest

from jacobian._execution import (
    OperationExecutionCancelledError,
    OperationExecutionStage,
    OperationExecutionTimeoutError,
    TimeoutOwner,
    bind_request_deadline,
    lease_operation_phases,
    request_cancellation,
    request_checkpoint,
    request_execution,
    request_stage,
)


def test_request_handles_observe_only_their_own_wall_in_each_context() -> None:
    for outer, first, second in product((None, 5.0), (3.0, 7.0), (2.0, 10.0)):
        with request_execution(0, outer_deadline=outer) as parent:
            unbound_copy = copy_context()
            bind_request_deadline(first)
            expected = first if outer is None else min(first, outer)
            with request_execution(0, outer_deadline=11.0) as child:
                assert parent.deadline == expected
                bind_request_deadline(second)
                assert (parent.deadline, child.deadline) == (expected, second)
            assert (parent.deadline, child.deadline) == (expected, 11.0)

            assert unbound_copy.run(lambda: parent.deadline) == outer
            unbound_copy.run(bind_request_deadline, second)
            assert unbound_copy.run(lambda: parent.deadline) == (
                second if outer is None else min(second, outer)
            )
            assert parent.deadline == expected


def test_repeated_leases_keep_the_enclosing_allowance_and_original_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    with request_execution(100.0) as execution:
        first = lease_operation_phases(
            10.0, admitted_response_bytes=0, validation_work=0
        )
        now = 101.0
        local = lease_operation_phases(
            2.0, admitted_response_bytes=0, validation_work=0
        )
        assert local.operation_deadline == 102.0
        assert execution.deadline == 110.0
        now = 102.0
        later = lease_operation_phases(
            30.0, admitted_response_bytes=0, validation_work=0
        )
        assert later.operation_deadline == first.operation_deadline
        assert later.backend_deadline == first.backend_deadline
        assert first.configured_seconds == 10.0
        assert later.configured_seconds is None
        assert execution.deadline == 110.0


def test_phase_lease_without_an_envelope_uses_the_current_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(time, "monotonic", lambda: 101.0)
    lease = lease_operation_phases(10.0, admitted_response_bytes=0, validation_work=0)
    assert lease.operation_deadline == 111.0
    assert lease.backend_deadline == pytest.approx(110.96)


def test_exhausted_enclosing_reserves_raise_an_operational_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(time, "monotonic", lambda: 101.0)
    with request_execution(100.0) as execution:
        bind_request_deadline(101.08)
        with pytest.raises(OperationExecutionTimeoutError) as error:
            lease_operation_phases(
                10.0, admitted_response_bytes=400_000, validation_work=300_000
            )
        assert execution.deadline == 101.08
    assert error.value.timeout_owner is TimeoutOwner.OPERATION_WALL
    assert error.value.configured_seconds is None
    assert error.value.elapsed_seconds == 1.0


@pytest.mark.parametrize("envelope_signal", [False, True])
def test_cancellation_precedes_exhausted_reserves_in_the_current_stage(
    monkeypatch: pytest.MonkeyPatch, envelope_signal: bool
) -> None:
    monkeypatch.setattr(time, "monotonic", lambda: 101.0)
    signal = Event()
    signal.set()
    with (
        request_execution(
            100.0, cancellation_signal=signal if envelope_signal else None
        ),
        nullcontext() if envelope_signal else request_cancellation(signal),
        request_stage(OperationExecutionStage.RESULT_PROJECTION),
    ):
        bind_request_deadline(101.02)
        with pytest.raises(OperationExecutionCancelledError) as error:
            lease_operation_phases(10.0, admitted_response_bytes=0, validation_work=0)
    assert error.value.stage is OperationExecutionStage.RESULT_PROJECTION


def test_phase_lease_preserves_the_earliest_budget_through_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Selection depends only on order and equality among at most three finite
    # cutoffs. Mapping distinct values to their ranks preserves every comparison.
    # Three ranks therefore cover every possible ordering, including all ties.
    clock = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: clock)
    ranks = (1, 2, 3)
    for wall, outer, bound, outer_owner in product(
        ranks, (None, *ranks), (None, *ranks), TimeoutOwner
    ):
        budgets: list[tuple[float, TimeoutOwner, int | None]] = []
        outer_deadline = 100.0 + outer if outer is not None else None
        if outer_deadline is not None:
            budgets.append((outer_deadline, outer_owner, None))
        if bound is not None:
            budgets.append((100.0 + bound, TimeoutOwner.OPERATION_WALL, None))
        budgets.append((100.0 + wall, TimeoutOwner.OPERATION_WALL, wall))
        cutoff, owner, configured = min(budgets, key=lambda budget: budget[0])

        clock = 100.0
        with request_execution(
            100.0, outer_deadline=outer_deadline, timeout_owner=outer_owner
        ) as execution:
            if bound is not None:
                bind_request_deadline(100.0 + bound)
            enclosing = execution.deadline
            lease = lease_operation_phases(
                wall, admitted_response_bytes=400_000, validation_work=300_000
            )
            assert (
                lease.operation_deadline,
                lease.timeout_owner,
                lease.configured_seconds,
            ) == (cutoff, owner, configured)
            assert lease.delivery_reserve_seconds == pytest.approx(0.04)
            assert lease.teardown_reserve_seconds == pytest.approx(0.05)
            assert lease.backend_deadline == pytest.approx(cutoff - 0.09)
            assert execution.deadline == (enclosing if bound is not None else cutoff)
            clock = cutoff - 0.01
            request_checkpoint("during result validation", lease=lease)
            for observation in (cutoff, cutoff + 3):
                clock = observation
                with pytest.raises(OperationExecutionTimeoutError) as caught:
                    request_checkpoint("after result validation", lease=lease)
                assert caught.value.timeout_owner is owner

        # Exercise initial admission independently, before it can bind a deadline.
        clock = cutoff - 0.01
        with request_execution(
            100.0, outer_deadline=outer_deadline, timeout_owner=outer_owner
        ):
            if bound is not None:
                bind_request_deadline(100.0 + bound)
            with pytest.raises(OperationExecutionTimeoutError) as caught:
                lease_operation_phases(
                    wall, admitted_response_bytes=400_000, validation_work=300_000
                )
            assert (caught.value.timeout_owner, caught.value.configured_seconds) == (
                owner,
                configured,
            )
