"""Coalesce progress from a synchronous operation for one MCP request."""

from __future__ import annotations

import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import anyio

from jacobian._execution import ProgressSink

type ReportProgress = Callable[[int, int | None, str | None], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class _Idle:
    progress: int


@dataclass(frozen=True, slots=True)
class _Pending:
    progress: int
    total: int | None
    message: str | None


@dataclass(frozen=True, slots=True)
class _Closed:
    final: _Pending | None


class _CoalescingProgressSink(ProgressSink):
    """One worker-to-pump slot. Closing preserves its last undelivered update."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._event = anyio.Event()
        self._state: _Idle | _Pending | _Closed = _Idle(-1)

    def report(
        self, progress: int, *, total: int | None = None, message: str | None = None
    ) -> None:
        with self._lock:
            state = self._state
            if isinstance(state, _Closed) or progress <= state.progress:
                return
            self._state = _Pending(progress, total, message)
            event = self._event
        anyio.from_thread.run_sync(event.set)

    async def close(self) -> None:
        with self._lock:
            state = self._state
            if isinstance(state, _Closed):
                return
            self._state = _Closed(state if isinstance(state, _Pending) else None)
            event = self._event
        event.set()

    async def pump(self, report_progress: ReportProgress) -> None:
        while True:
            # Only the pump replaces the event, after consuming its update.
            await self._event.wait()
            with self._lock:
                state = self._state
                if isinstance(state, _Closed):
                    update = state.final
                    self._state = _Closed(None)
                elif isinstance(state, _Pending):
                    update = state
                    self._state = _Idle(state.progress)
                    self._event = anyio.Event()
                else:
                    raise RuntimeError("idle progress slot received a wakeup")
            if update is not None:
                await report_progress(update.progress, update.total, update.message)
            if isinstance(state, _Closed):
                return


async def run_with_mcp_progress[T](
    function: Callable[[ProgressSink], T], report_progress: ReportProgress
) -> T:
    """Run synchronous dispatch in a worker while pumping opt-in MCP progress."""

    sink = _CoalescingProgressSink()
    async with anyio.create_task_group() as tasks:
        tasks.start_soon(sink.pump, report_progress)
        try:
            return await anyio.to_thread.run_sync(
                function, sink, abandon_on_cancel=True
            )
        except BaseException as exc:
            # Re-raise outside the task group so callers receive the worker error directly.
            worker_error = exc
        finally:
            await sink.close()
    raise worker_error
