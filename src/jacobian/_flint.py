"""Process-wide ownership of python-flint's mutable global context."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from threading import RLock
from time import monotonic

from jacobian._execution import (
    OperationExecutionCancelledError,
    OperationExecutionStage,
    OperationExecutionTimeoutError,
    TimeoutOwner,
    current_request_execution,
    current_request_stage,
    request_cancelled,
)

_CONTEXT_LOCK_POLL_SECONDS = 0.1
_CONTEXT_LOCK = RLock()


@contextmanager
def flint_workprec(
    precision_bits: int, *, deadline: float | None = None
) -> Iterator[None]:
    """Own python-flint's global precision context for one bounded scope.

    ``deadline`` is an absolute ``time.monotonic`` instant. The earliest caller
    or request deadline bounds lock acquisition. A bound request cancellation
    interrupts a queued acquisition; callers without a deadline wait until the
    context is available while continuing to poll cancellation.
    """

    execution = current_request_execution()
    wait_deadline = deadline
    owner = TimeoutOwner.OPERATION_WALL
    if execution is not None:
        enclosing = execution.deadline
        if enclosing is not None and (deadline is None or enclosing <= deadline):
            wait_deadline = enclosing
            owner = execution.owner_of(enclosing)

    def remaining_wait() -> float | None:
        stage = current_request_stage() or OperationExecutionStage.OPERATION_EXECUTION
        if request_cancelled():
            raise OperationExecutionCancelledError(
                "operation cancelled waiting for the python-flint precision context",
                stage=stage,
            )
        if wait_deadline is None:
            return None
        now = monotonic()
        remaining = wait_deadline - now
        if remaining <= 0.0:
            raise OperationExecutionTimeoutError(
                "execution deadline expired waiting for the python-flint precision context",
                stage=stage,
                timeout_owner=owner,
                elapsed_seconds=max(0.0, now - execution.started_at)
                if execution is not None
                else None,
            )
        return remaining

    while True:
        remaining = remaining_wait()
        poll_seconds = (
            min(_CONTEXT_LOCK_POLL_SECONDS, remaining)
            if remaining is not None
            else _CONTEXT_LOCK_POLL_SECONDS
        )
        if _CONTEXT_LOCK.acquire(timeout=poll_seconds):
            break
    try:
        from flint import ctx

        remaining_wait()
        with ctx.workprec(precision_bits):
            yield
    finally:
        _CONTEXT_LOCK.release()


__all__ = ["flint_workprec"]
