"""Request-scoped execution envelope context."""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol


class RequestCancellationSignal(Protocol):
    """Minimal cooperative cancellation signal bound to one request."""

    def is_set(self) -> bool: ...


class ProgressSink(Protocol):
    """Transport-neutral receiver for truthful monotone operation progress."""

    def report(
        self, progress: int, *, total: int | None = None, message: str | None = None
    ) -> None: ...


class TimeoutOwner(StrEnum):
    CALLER_DEADLINE = "caller_deadline"
    OPERATION_WALL = "operation_wall"
    BACKEND_TIMEOUT = "backend_timeout"


@dataclass(frozen=True, slots=True)
class _SourceWall:
    seconds: float


@dataclass(frozen=True, slots=True)
class OperationPhaseLease:
    """One admitted backend window with delivery and teardown time reserved."""

    operation_deadline: float
    backend_deadline: float
    delivery_reserve_seconds: float
    teardown_reserve_seconds: float
    _origin: _SourceWall | TimeoutOwner

    @property
    def timeout_owner(self) -> TimeoutOwner:
        if isinstance(self._origin, _SourceWall):
            return TimeoutOwner.OPERATION_WALL
        return self._origin

    @property
    def configured_seconds(self) -> float | None:
        return self._origin.seconds if isinstance(self._origin, _SourceWall) else None

    def attribute_timeout(self, error: OperationExecutionTimeoutError) -> None:
        """Attribute expiration of this lease, preserving independently authored details."""
        error.timeout_owner = self.timeout_owner
        if self.configured_seconds is None:
            error.configured_seconds = None
            error.adjustable_field_path = None


def lease_operation_phases(
    wall_seconds: float,
    *,
    admitted_response_bytes: int,
    validation_work: int,
) -> OperationPhaseLease:
    """Reserve calibrated mandatory post-backend phases before assigning its deadline."""

    if wall_seconds <= 0 or admitted_response_bytes < 0 or validation_work < 0:
        raise ValueError(
            "phase-lease inputs must be nonnegative with positive wall time"
        )
    execution = current_request_execution()
    started = execution.started_at if execution is not None else time.monotonic()
    operation_deadline = started + wall_seconds
    origin: TimeoutOwner | _SourceWall = _SourceWall(wall_seconds)
    if execution is not None:
        enclosing = execution.deadline
        if enclosing is not None and enclosing <= operation_deadline:
            operation_deadline = enclosing
            origin = execution.owner_of(enclosing)
    delivery_reserve = 0.02 + admitted_response_bytes / 20_000_000
    teardown_reserve = 0.02 + validation_work / 10_000_000
    backend_deadline = operation_deadline - delivery_reserve - teardown_reserve
    lease = OperationPhaseLease(
        operation_deadline=operation_deadline,
        backend_deadline=backend_deadline,
        delivery_reserve_seconds=delivery_reserve,
        teardown_reserve_seconds=teardown_reserve,
        _origin=origin,
    )
    bind_request_deadline(operation_deadline)
    if backend_deadline <= time.monotonic():
        if request_cancelled():
            request_checkpoint("before backend phase lease")
        raise OperationExecutionTimeoutError(
            "operation has no remaining admitted backend lease",
            timeout_owner=lease.timeout_owner,
            configured_seconds=lease.configured_seconds,
            elapsed_seconds=max(0.0, time.monotonic() - started),
        )
    return lease


@dataclass(frozen=True, slots=True)
class RequestExecutionEnvelope:
    """Immutable transport-neutral context for one complete request."""

    started_at: float
    outer_deadline: float | None = None
    timeout_owner: TimeoutOwner = TimeoutOwner.CALLER_DEADLINE
    cancellation_signal: RequestCancellationSignal | None = None
    progress_sink: ProgressSink | None = None

    # Each request owns its wall binding. Context copies may bind independently,
    # and nested requests cannot change the deadline observed through this handle.
    _operation_deadline: ContextVar[float | None] = field(
        default_factory=lambda: ContextVar("jacobian_operation_deadline", default=None),
        init=False,
        repr=False,
        compare=False,
    )

    @property
    def deadline(self) -> float | None:
        """Return the effective deadline for legacy owner reads."""

        operation_deadline = self._operation_deadline.get()
        if self.outer_deadline is None:
            return operation_deadline
        if operation_deadline is None:
            return self.outer_deadline
        return min(self.outer_deadline, operation_deadline)

    def owner_of(self, effective_deadline: float) -> TimeoutOwner:
        """The outer bound wins ties with the request's write-once operation wall."""
        if effective_deadline == self.outer_deadline:
            return self.timeout_owner
        return TimeoutOwner.OPERATION_WALL


_REQUEST_EXECUTION: ContextVar[RequestExecutionEnvelope | None] = ContextVar(
    "jacobian_request_execution", default=None
)
_REQUEST_CANCELLATION: ContextVar[RequestCancellationSignal | None] = ContextVar(
    "jacobian_request_cancellation", default=None
)
_REQUEST_STAGE: ContextVar[OperationExecutionStage | None] = ContextVar(
    "jacobian_request_stage", default=None
)


@contextmanager
def request_execution(
    started_at: float,
    *,
    outer_deadline: float | None = None,
    timeout_owner: TimeoutOwner = TimeoutOwner.CALLER_DEADLINE,
    cancellation_signal: RequestCancellationSignal | None = None,
    progress_sink: ProgressSink | None = None,
) -> Iterator[RequestExecutionEnvelope]:
    """Bind one execution envelope across parsing, admission, and projection."""

    context = RequestExecutionEnvelope(
        started_at=started_at,
        outer_deadline=outer_deadline,
        timeout_owner=timeout_owner,
        cancellation_signal=cancellation_signal,
        progress_sink=progress_sink,
    )
    token: Token[RequestExecutionEnvelope | None] = _REQUEST_EXECUTION.set(context)
    deadline_token = context._operation_deadline.set(None)
    try:
        yield context
    finally:
        context._operation_deadline.reset(deadline_token)
        _REQUEST_EXECUTION.reset(token)


def current_request_execution() -> RequestExecutionEnvelope | None:
    """Return the current request envelope, if dispatch established one."""

    return _REQUEST_EXECUTION.get()


@contextmanager
def request_cancellation(event: RequestCancellationSignal) -> Iterator[None]:
    """Bind cooperative cancellation to the current request context."""

    token = _REQUEST_CANCELLATION.set(event)
    try:
        yield
    finally:
        _REQUEST_CANCELLATION.reset(token)


def current_request_cancellation() -> RequestCancellationSignal | None:
    """Return the current request cancellation signal, if one is bound."""

    return _REQUEST_CANCELLATION.get()


def request_cancelled() -> bool:
    """Report whether the current request has been cancelled."""

    envelope = current_request_execution()
    event = current_request_cancellation()
    if event is None and envelope is not None:
        event = envelope.cancellation_signal
    return event is not None and event.is_set()


def report_request_progress(
    progress: int, *, total: int | None = None, message: str | None = None
) -> None:
    """Report absolute truthful progress when the active transport requested it."""

    execution = current_request_execution()
    if execution is not None and execution.progress_sink is not None:
        execution.progress_sink.report(progress, total=total, message=message)


class OperationExecutionStage(StrEnum):
    """Bounded public phase for timeout and cancellation recovery."""

    REQUEST_PARSING = "request_parsing"
    OPERATION_EXECUTION = "operation_execution"
    RESULT_PROJECTION = "result_projection"


@contextmanager
def request_stage(stage: OperationExecutionStage) -> Iterator[None]:
    """Bind the public phase that owns checkpoints in this lexical region.

    Request parsing runs model validators that call shared admission helpers;
    without an explicit phase those checkpoints would be reported by message
    text alone as operation execution. Owning the phase here keeps
    cancellation and timeout diagnostics truthful for every helper reached
    during parsing, including future ones.
    """

    token = _REQUEST_STAGE.set(stage)
    try:
        yield
    finally:
        _REQUEST_STAGE.reset(token)


def current_request_stage() -> OperationExecutionStage | None:
    """Return the phase bound by the caller, if any."""

    return _REQUEST_STAGE.get()


def request_checkpoint(
    stage: str,
    *,
    public_stage: OperationExecutionStage | None = None,
    lease: OperationPhaseLease | None = None,
) -> None:
    """Reject a cancelled or expired request at one documented execution stage."""

    resolved_stage = public_stage or current_request_stage() or _public_stage(stage)
    if request_cancelled():
        raise OperationExecutionCancelledError(
            f"request cancelled {stage}", stage=resolved_stage
        )
    execution = current_request_execution()
    deadline = execution.deadline if execution is not None else None
    if lease is not None and (deadline is None or lease.operation_deadline <= deadline):
        deadline = lease.operation_deadline
        owner = lease.timeout_owner
    elif execution is not None and deadline is not None:
        owner = execution.owner_of(deadline)
    else:
        return
    now = time.monotonic()
    if now < deadline:
        return
    raise OperationExecutionTimeoutError(
        f"request deadline expired {stage}",
        stage=resolved_stage,
        timeout_owner=owner,
        elapsed_seconds=(
            max(0.0, now - execution.started_at) if execution is not None else None
        ),
    )


def _public_stage(stage: str) -> OperationExecutionStage:
    if stage == "before parsing":
        return OperationExecutionStage.REQUEST_PARSING
    if "projection" in stage or "result construction" in stage:
        return OperationExecutionStage.RESULT_PROJECTION
    return OperationExecutionStage.OPERATION_EXECUTION


class OperationExecutionTimeoutError(TimeoutError):
    """The request-scoped owner envelope expired."""

    def __init__(
        self,
        message: str,
        *,
        stage: OperationExecutionStage = OperationExecutionStage.OPERATION_EXECUTION,
        timeout_owner: TimeoutOwner = TimeoutOwner.OPERATION_WALL,
        configured_seconds: float | None = None,
        elapsed_seconds: float | None = None,
        adjustable_field_path: tuple[str | int, ...] | None = None,
        maximum_seconds: float | None = None,
        deterministic_work_remains_fixed: bool = False,
    ) -> None:
        self.stage = stage
        self.timeout_owner = timeout_owner
        self.configured_seconds = configured_seconds
        self.elapsed_seconds = elapsed_seconds
        self.adjustable_field_path = adjustable_field_path
        self.maximum_seconds = maximum_seconds
        self.deterministic_work_remains_fixed = deterministic_work_remains_fixed
        super().__init__(message)


class OperationExecutionCancelledError(Exception):
    """The caller cancelled the request during a killable backend."""

    def __init__(
        self,
        message: str,
        *,
        stage: OperationExecutionStage = OperationExecutionStage.OPERATION_EXECUTION,
    ) -> None:
        self.stage = stage
        super().__init__(message)


class ExecutionResource(StrEnum):
    WORK = "work"
    MEMORY = "memory"
    OUTPUT = "output"


class BackendFailureReason(StrEnum):
    INITIALIZATION = "initialization"
    STARTUP = "startup"
    ABNORMAL_EXIT = "abnormal_exit"
    MALFORMED_RESPONSE = "malformed_response"
    INVALID_OUTPUT = "invalid_output"


class OperationResourceExhaustedError(Exception):
    """An admitted execution exhausted an operational capacity."""

    def __init__(
        self,
        resource: ExecutionResource,
        *,
        stage: OperationExecutionStage = OperationExecutionStage.OPERATION_EXECUTION,
    ) -> None:
        self.resource = resource
        self.stage = stage
        super().__init__(f"operation exhausted its {resource.value} allowance")


@dataclass(slots=True)
class OperationWorkLedger:
    """Charge deterministic kernel work before each bounded unit executes."""

    limit: int
    consumed: int = 0

    def charge(self, units: int = 1) -> None:
        if units < 0:
            raise ValueError("work charge must be nonnegative")
        if units > self.limit - self.consumed:
            raise OperationResourceExhaustedError(ExecutionResource.WORK)
        self.consumed += units


class OperationBackendError(Exception):
    """A backend failed to establish a usable mathematical result."""

    def __init__(
        self,
        reason: BackendFailureReason,
        *,
        stage: OperationExecutionStage = OperationExecutionStage.OPERATION_EXECUTION,
    ) -> None:
        self.reason = reason
        self.stage = stage
        super().__init__(f"operation backend failed ({reason.value})")


def bind_request_deadline(deadline: float) -> None:
    """Bind the operation deadline once without mutating its request envelope.

    Nested producers retain local backend deadlines; they cannot shorten or
    later widen the enclosing operation's deadline.
    """

    execution = current_request_execution()
    if execution is not None and execution._operation_deadline.get() is None:
        execution._operation_deadline.set(deadline)


def execution_deadline(seconds: float) -> float:
    """Bind the owner's allowance once, including earlier dispatch phases."""
    execution = current_request_execution()
    start = execution.started_at if execution is not None else time.monotonic()
    deadline = start + seconds
    if execution is not None and execution.deadline is not None:
        deadline = min(deadline, execution.deadline)
    bind_request_deadline(deadline)
    require_execution_deadline(deadline)
    return deadline


def require_execution_deadline(deadline: float) -> None:
    request_checkpoint("during operation execution")
    if time.monotonic() >= deadline:
        execution = current_request_execution()
        raise OperationExecutionTimeoutError(
            "operation deadline expired",
            configured_seconds=(
                max(0.0, deadline - execution.started_at)
                if execution is not None
                else None
            ),
            elapsed_seconds=(
                max(0.0, time.monotonic() - execution.started_at)
                if execution is not None
                else None
            ),
        )


def remaining_timeout_ms(timeout_ms: int) -> int:
    """Give a mandatory solver phase only the unspent request allowance."""
    request_checkpoint("before solver phase")
    execution = current_request_execution()
    if execution is None or execution.deadline is None:
        return timeout_ms
    return min(timeout_ms, max(1, int((execution.deadline - time.monotonic()) * 1000)))


__all__ = [
    "BackendFailureReason",
    "ExecutionResource",
    "OperationBackendError",
    "OperationExecutionCancelledError",
    "OperationExecutionStage",
    "OperationExecutionTimeoutError",
    "OperationPhaseLease",
    "OperationResourceExhaustedError",
    "OperationWorkLedger",
    "ProgressSink",
    "RequestCancellationSignal",
    "RequestExecutionEnvelope",
    "TimeoutOwner",
    "bind_request_deadline",
    "current_request_cancellation",
    "current_request_execution",
    "execution_deadline",
    "lease_operation_phases",
    "remaining_timeout_ms",
    "report_request_progress",
    "request_cancellation",
    "request_cancelled",
    "request_checkpoint",
    "request_execution",
    "require_execution_deadline",
]
