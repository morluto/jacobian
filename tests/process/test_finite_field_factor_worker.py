"""Backend calls are interruptible, including square-free decomposition."""

import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from typing import Any

import pytest

from jacobian._execution import (
    OperationExecutionCancelledError,
    OperationExecutionTimeoutError,
    bind_request_deadline,
    request_cancellation,
    request_execution,
)
from jacobian.math.number_theory.galois import _factor_process
from jacobian.math.number_theory.galois.operations import galois_factor


@pytest.mark.parametrize("phase", ["gf_sqf_list", "gf_berlekamp"])
def test_cancellation_stops_and_reaps_a_blocked_backend_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    marker = tmp_path / "backend-started"
    worker = tmp_path / "blocked_worker.py"
    worker.write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "import sympy.polys.galoistools as backend\n"
        "from jacobian.math.number_theory.galois._factor_worker import main\n"
        "def blocked(*args, **kwargs):\n"
        f"    ready = Path({str(marker)!r})\n"
        "    temporary = ready.with_suffix('.tmp')\n"
        "    temporary.write_text(str(os.getpid()))\n"
        "    temporary.replace(ready)\n"
        "    time.sleep(30)\n"
        f"backend.{phase} = blocked\n"
        "raise SystemExit(main())\n"
    )
    monkeypatch.setattr(_factor_process, "_FACTOR_WORKER", worker)
    cancellation = Event()
    stop = Event()
    cancelled_at: float | None = None

    def cancel_after_backend_starts() -> None:
        nonlocal cancelled_at
        while not stop.wait(0.01):
            if marker.exists():
                cancelled_at = time.monotonic()
                cancellation.set()
                return

    thread = Thread(target=cancel_after_backend_starts)
    thread.start()
    started = time.monotonic()
    try:
        with request_execution(started), request_cancellation(cancellation):
            bind_request_deadline(started + 20)
            with pytest.raises(OperationExecutionCancelledError):
                galois_factor(5, (1, 0, 1))
    finally:
        stop.set()
        thread.join(timeout=1)
    assert cancelled_at is not None
    assert time.monotonic() - cancelled_at < 8
    _assert_reaped(marker)


def test_caller_deadline_stops_and_reaps_the_factor_worker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = tmp_path / "worker-ready"
    worker = tmp_path / "blocked_worker.py"
    worker.write_text(
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "sys.stdin.buffer.read()\n"
        f"Path({str(marker)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(30)\n"
    )
    monkeypatch.setattr(_factor_process, "_FACTOR_WORKER", worker)
    started = time.monotonic()
    with request_execution(started):
        # The caller's deadline precedes the factor owner's 60-second cap.
        bind_request_deadline(started + 5)
        with pytest.raises(OperationExecutionTimeoutError):
            _factor_process.factor_mod_prime(5, (1, 0, 1))
    assert time.monotonic() - started < 8
    _assert_reaped(marker)


def _assert_reaped(marker: Path) -> None:
    assert marker.exists(), "the worker must reach the blocked phase"
    if os.name == "posix":
        with pytest.raises(ProcessLookupError):
            os.kill(int(marker.read_text()), 0)


def test_cancellation_during_directory_setup_does_not_start_a_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = TemporaryDirectory
    cancellation = Event()

    @contextmanager
    def expired_directory(*args: Any, **kwargs: Any) -> Iterator[str]:
        with original(*args, **kwargs) as directory:
            cancellation.set()
            yield directory

    def unexpected(*_args: object, **_kwargs: object) -> None:
        pytest.fail("an expired request must not start the factorization worker")

    monkeypatch.setattr(_factor_process, "TemporaryDirectory", expired_directory)
    monkeypatch.setattr(_factor_process, "run_checked_worker_process", unexpected)
    with (
        request_cancellation(cancellation),
        pytest.raises(OperationExecutionCancelledError),
    ):
        galois_factor(5, (1, 0, 1))
