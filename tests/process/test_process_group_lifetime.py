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
@pytest.mark.parametrize("supervisor", ["worker", "repository command"])
def test_a_timeout_drains_pipes_without_resignalling_the_group(
    supervisor: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    killpg = os.killpg
    signals = []

    def observe(group: int, sig: int) -> None:
        signals.append((group, sig))
        killpg(group, sig)

    monkeypatch.setattr(os, "killpg", observe)
    program = "import os, time; os.write(1, b'!'); time.sleep(30)"
    if supervisor == "worker":
        worker = run_bounded_process(
            [sys.executable, "-c", program],
            input_bytes=b"",
            timeout_seconds=1.0,
            stdout_limit=32,
            stderr_limit=32,
            environment=dict(os.environ),
        )
        assert worker.timed_out and worker.stdout == b"!"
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
    assert [sig for _, sig in signals] == [signal.SIGKILL]
