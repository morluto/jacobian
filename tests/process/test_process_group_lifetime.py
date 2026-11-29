"""A supervisor may signal its owned POSIX process group once during teardown."""

import os
import signal
import sys
from pathlib import Path
from threading import Event

import pytest
from tools.command_runner import ToolCommandRequest, ToolCommandStatus, run_tool_command

from jacobian.process import run_bounded_process


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
@pytest.mark.parametrize("natural_exit", [False, True], ids=["timeout", "natural-exit"])
@pytest.mark.parametrize("supervisor", ["worker", "repository command"])
def test_group_signal_precedes_reaping_and_is_sent_only_once(
    supervisor: str, natural_exit: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    killpg = os.killpg
    signals = []

    def observe(group: int, sig: int) -> None:
        if sig == signal.SIGKILL:
            try:
                os.kill(group, 0)  # An unreaped child still reserves its PID.
                reserved = True
            except ProcessLookupError:
                reserved = False
            signals.append((sig, reserved))
        killpg(group, sig)

    monkeypatch.setattr(os, "killpg", observe)
    program = "import os, time; os.write(1, b'!')"
    if not natural_exit:
        program += "; time.sleep(30)"
    if supervisor == "worker":
        worker = run_bounded_process(
            [sys.executable, "-c", program],
            input_bytes=b"",
            timeout_seconds=1.0,
            stdout_limit=32,
            stderr_limit=32,
            environment=dict(os.environ),
        )
        assert worker.timed_out is (not natural_exit)
        assert worker.stdout == b"!"
    else:
        # Keep a real reader inside its sink while the command times out.
        release = Event()

        def hold_sink(chunk: bytes) -> None:
            release.wait(timeout=5)

        try:
            result = run_tool_command(
                ToolCommandRequest(
                    executable=sys.executable,
                    arguments=("-c", program),
                    cwd=str(tmp_path),
                    environment=dict(os.environ),
                    timeout_seconds=1.0,
                    stdout_limit_bytes=32,
                    stderr_limit_bytes=32,
                    stdout_sink=hold_sink,
                )
            )
            assert (
                result.status is ToolCommandStatus.TIMED_OUT and result.stdout == b"!"
            )
        finally:
            release.set()
    assert signals == [(signal.SIGKILL, True)]
