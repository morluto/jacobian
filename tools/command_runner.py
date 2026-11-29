"""Bounded execution policy for repository and benchmark commands.

This module is deliberately independent of the product runtime. Repository
tooling resolves executables once, builds an allowlisted environment, and owns
its bounded child-process lifecycle here.
"""

from __future__ import annotations

import math
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Protocol, cast

_OPERATOR_ENVIRONMENT_ALLOWLIST = frozenset(
    {
        "COMSPEC",
        "LANG",
        "LC_ALL",
        "SYSTEMROOT",
        "TEMP",
        "TMP",
        "TMPDIR",
        "TZ",
        "WINDIR",
    }
)
_GIT_SHA = re.compile(r"^[0-9a-f]{40}$")
_TOOL_CLEANUP_ALLOWANCE_SECONDS = 0.5


class _BinaryInput(Protocol):
    def write(self, value: bytes) -> object: ...

    def close(self) -> object: ...


def output_sink(stream: object) -> Callable[[bytes], None]:
    """Adapt a text or binary output stream to the command-runner byte sink."""

    binary = getattr(stream, "buffer", None)
    target = binary if binary is not None else stream
    write = getattr(target, "write", None)
    if not callable(write):
        raise TypeError("output stream must provide write()")

    def sink(block: bytes) -> None:
        write(block if binary is not None else block.decode("utf-8", "replace"))
        flush = getattr(target, "flush", None)
        if callable(flush):
            flush()

    return sink


class ToolCommandStatus(StrEnum):
    """Terminal state of one tooling command."""

    EXITED = "EXITED"
    TIMED_OUT = "TIMED_OUT"
    CANCELLED = "CANCELLED"
    OUTPUT_LIMIT_EXCEEDED = "OUTPUT_LIMIT_EXCEEDED"
    STREAM_FAILED = "STREAM_FAILED"
    START_FAILED = "START_FAILED"


@dataclass(frozen=True, slots=True)
class ToolCommandRequest:
    """Immutable request for one bounded repository command."""

    executable: str
    arguments: tuple[str, ...] = ()
    environment: Mapping[str, str] = field(default_factory=dict)
    cwd: str = ""
    timeout_seconds: float = 0.0
    stdin_bytes: bytes = b""
    stdout_limit_bytes: int = 0
    stderr_limit_bytes: int = 0
    cancellation_event: threading.Event | None = None
    stdout_sink: Callable[[bytes], None] | None = field(
        default=None, compare=False, repr=False
    )
    stderr_sink: Callable[[bytes], None] | None = field(
        default=None, compare=False, repr=False
    )

    def __post_init__(self) -> None:
        self._validate_command()
        self._validate_io_policy()

    def _validate_command(self) -> None:
        if not Path(self.executable).is_absolute():
            raise ValueError("tool executable must be an absolute path")
        object.__setattr__(self, "arguments", tuple(self.arguments))
        if not all(isinstance(argument, str) for argument in self.arguments):
            raise TypeError("tool arguments must be strings")
        if not isinstance(self.environment, Mapping):
            raise TypeError("tool environment must be a mapping")
        environment = dict(self.environment)
        if not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in environment.items()
        ):
            raise TypeError("tool environment keys and values must be strings")
        object.__setattr__(self, "environment", MappingProxyType(environment))
        if not self.cwd or not Path(self.cwd).is_absolute():
            raise ValueError("tool working directory must be an explicit absolute path")

    def _validate_io_policy(self) -> None:
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("tool timeout must be positive and finite")
        for name in ("stdout_limit_bytes", "stderr_limit_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.cancellation_event is not None and not isinstance(
            self.cancellation_event, threading.Event
        ):
            raise TypeError("cancellation_event must be a threading.Event or None")
        for name in ("stdout_sink", "stderr_sink"):
            sink = getattr(self, name)
            if sink is not None and not callable(sink):
                raise TypeError(f"{name} must be callable or None")


@dataclass(frozen=True, slots=True)
class ToolCommandResult:
    """Bounded output and normalized terminal state for a tooling command."""

    status: ToolCommandStatus
    exit_code: int | None
    stdout: bytes
    stderr: bytes
    stdout_exceeded: bool = False
    stderr_exceeded: bool = False
    diagnostic: str | None = None


class ToolResolver:
    """Resolve operator-installed commands to stable absolute paths."""

    def __init__(self, *, search_path: str | None = None) -> None:
        self._search_path = search_path
        self._resolved: dict[str, str] = {}

    def resolve(self, command: str) -> str | None:
        if not command or Path(command).name != command:
            raise ValueError("tool resolver accepts a bare command name")
        if command not in self._resolved:
            candidate = shutil.which(command, path=self._search_path)
            if candidate is None:
                return None
            self._resolved[command] = str(Path(candidate).resolve(strict=True))
        return self._resolved[command]


_DEFAULT_RESOLVER = ToolResolver()
_TASKKILL = _DEFAULT_RESOLVER.resolve("taskkill") if os.name == "nt" else None


def run_operator_command(
    command: str,
    arguments: Iterable[str] = (),
    *,
    cwd: Path,
    timeout_seconds: float = 60.0,
    stdout_limit_bytes: int = 4 * 1024 * 1024,
    stderr_limit_bytes: int = 4 * 1024 * 1024,
    environment: Mapping[str, str] | None = None,
    stdout_sink: Callable[[bytes], None] | None = None,
    stderr_sink: Callable[[bytes], None] | None = None,
) -> ToolCommandResult:
    """Resolve and execute one operator-installed command under tooling policy."""

    executable = _DEFAULT_RESOLVER.resolve(command)
    if executable is None:
        return ToolCommandResult(
            status=ToolCommandStatus.START_FAILED,
            exit_code=None,
            stdout=b"",
            stderr=b"",
            diagnostic=f"{command} is unavailable",
        )
    request = ToolCommandRequest(
        executable=executable,
        arguments=tuple(arguments),
        environment=(operator_environment() if environment is None else environment),
        cwd=str(cwd.resolve(strict=True)),
        timeout_seconds=timeout_seconds,
        stdout_limit_bytes=stdout_limit_bytes,
        stderr_limit_bytes=stderr_limit_bytes,
        stdout_sink=stdout_sink,
        stderr_sink=stderr_sink,
    )
    return run_tool_command(request)


def git_head_sha(root: Path) -> str | None:
    """Return the current Git commit through the bounded tooling boundary."""

    result = run_operator_command(
        "git", ("rev-parse", "HEAD"), cwd=root, timeout_seconds=30.0
    )
    if result.status is not ToolCommandStatus.EXITED or result.exit_code != 0:
        return None
    try:
        value = result.stdout.decode("ascii", errors="strict").strip()
    except UnicodeDecodeError:
        return None
    return value if _GIT_SHA.fullmatch(value) is not None else None


def git_tracked_worktree_is_clean(root: Path) -> bool:
    """Return whether committed and staged source matches HEAD, ignoring untracked data."""

    result = run_operator_command(
        "git",
        ("status", "--porcelain=v1", "--untracked-files=no"),
        cwd=root,
        timeout_seconds=30.0,
        stdout_limit_bytes=1024 * 1024,
        stderr_limit_bytes=1024 * 1024,
    )
    return bool(
        result.status is ToolCommandStatus.EXITED
        and result.exit_code == 0
        and not result.stdout.strip()
    )


def operator_environment(
    *,
    source: Mapping[str, str] | None = None,
    declared: Mapping[str, str] | None = None,
    include: Iterable[str] = (),
) -> Mapping[str, str]:
    """Return only documented operator variables plus declared overrides."""

    host = os.environ if source is None else source
    allowed = _OPERATOR_ENVIRONMENT_ALLOWLIST | frozenset(include)
    environment = {name: host[name] for name in allowed if name in host}
    if declared is not None:
        environment.update(declared)
    return MappingProxyType(environment)


def _read_stream(
    read: Callable[[int], bytes],
    target: bytearray,
    limit: int,
    exceeded: threading.Event,
    sink: Callable[[bytes], None] | None,
    sink_name: str,
    sink_failure: queue.Queue[tuple[str, str]],
) -> None:
    while True:
        block = read(65_536)
        if not block:
            return
        remaining = max(0, limit - len(target))
        accepted = block[:remaining]
        target.extend(accepted)
        if accepted and sink is not None:
            try:
                sink(bytes(accepted))
            except Exception as exc:
                with suppress(queue.Full):
                    sink_failure.put_nowait((sink_name, type(exc).__name__))
                return
        if len(block) > remaining:
            exceeded.set()
            return


def _launch_tool_process(
    request: ToolCommandRequest,
) -> subprocess.Popen[bytes] | tuple[None, str]:
    try:
        return subprocess.Popen(
            [request.executable, *request.arguments],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=request.cwd,
            env=dict(request.environment),
            start_new_session=os.name == "posix",
            creationflags=(
                int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
                if os.name == "nt"
                else 0
            ),
        )
    except OSError as exc:
        return None, type(exc).__name__


def _kill_tool_process_tree(process: subprocess.Popen[bytes]) -> None:
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            # Darwin reports EPERM for a group containing only a zombie.
            if sys.platform != "darwin":
                raise
            try:
                os.getpgid(process.pid)
            except ProcessLookupError:
                # NOTE_EXIT can precede a successful nonblocking wait.
                process.wait()
            else:
                raise
            with suppress(ProcessLookupError):
                os.killpg(process.pid, 0)
                raise
    else:  # pragma: no cover - exercised in remote Windows validation
        if _TASKKILL is not None:
            cleanup = subprocess.Popen(
                [_TASKKILL, "/T", "/F", "/PID", str(process.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=dict(operator_environment()),
            )
            with suppress(subprocess.TimeoutExpired):
                cleanup.wait(timeout=5.0)
                return
            cleanup.kill()
        else:
            process.kill()


def _poll_tool_status(
    process: subprocess.Popen[bytes],
    request: ToolCommandRequest,
    stdout_overflow: threading.Event,
    stderr_overflow: threading.Event,
    sink_failure: queue.Queue[tuple[str, str]],
    deadline: float,
    readers: tuple[threading.Thread, threading.Thread],
) -> ToolCommandStatus:
    # Until readers finish, a descendant may still hold a pipe. Keep the
    # leader unreaped so its PID cannot be reused before group cleanup.
    while any(reader.is_alive() for reader in readers) or process.poll() is None:
        if (
            request.cancellation_event is not None
            and request.cancellation_event.is_set()
        ):
            return ToolCommandStatus.CANCELLED
        if stdout_overflow.is_set() or stderr_overflow.is_set():
            return ToolCommandStatus.OUTPUT_LIMIT_EXCEEDED
        if not sink_failure.empty():
            return ToolCommandStatus.STREAM_FAILED
        if time.monotonic() >= deadline:
            return ToolCommandStatus.TIMED_OUT
        time.sleep(0.01)
    return ToolCommandStatus.EXITED


def run_tool_command(
    request: ToolCommandRequest,
) -> ToolCommandResult:
    """Execute a tooling request without shell parsing or ambient discovery."""

    started = time.monotonic()
    absolute_deadline = started + request.timeout_seconds
    cleanup_allowance = min(
        _TOOL_CLEANUP_ALLOWANCE_SECONDS, request.timeout_seconds / 4
    )
    execution_deadline = absolute_deadline - cleanup_allowance
    process = _launch_tool_process(request)
    if isinstance(process, tuple):
        return ToolCommandResult(
            status=ToolCommandStatus.START_FAILED,
            exit_code=None,
            stdout=b"",
            stderr=b"",
            diagnostic=process[1],
        )
    try:
        stdin = _tool_process_stdin(process)
        stdout, stderr, stdout_overflow, stderr_overflow, sink_failure, readers = (
            _start_stream_readers(process, request)
        )
        _start_input_writer(stdin, request.stdin_bytes)
    except RuntimeError:
        _kill_tool_process_tree(process)
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=max(0.0, absolute_deadline - time.monotonic()))
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()
        raise
    status = (
        ToolCommandStatus.TIMED_OUT
        if time.monotonic() >= execution_deadline
        else _poll_tool_status(
            process,
            request,
            stdout_overflow,
            stderr_overflow,
            sink_failure,
            execution_deadline,
            readers,
        )
    )
    return _finish_tool_process(
        process,
        status=status,
        readers=readers,
        stdout=stdout,
        stderr=stderr,
        stdout_overflow=stdout_overflow,
        stderr_overflow=stderr_overflow,
        sink_failure=sink_failure,
        reader_deadline=execution_deadline,
        cleanup_deadline=absolute_deadline,
    )


def _binary_pipe_reader(stream: object, name: str) -> Callable[[int], bytes]:
    """Return a binary pipe reader or reject a malformed process handle."""

    if stream is None:
        raise RuntimeError(f"tool process {name} pipe was not created")
    read = getattr(stream, "read1", None) or getattr(stream, "read", None)
    if not callable(read):
        raise RuntimeError(f"tool process {name} pipe is not readable")
    return cast(Callable[[int], bytes], read)


def _start_stream_readers(
    process: subprocess.Popen[bytes], request: ToolCommandRequest
) -> tuple[
    bytearray,
    bytearray,
    threading.Event,
    threading.Event,
    queue.Queue[tuple[str, str]],
    tuple[threading.Thread, threading.Thread],
]:
    stdout_read = _binary_pipe_reader(process.stdout, "stdout")
    stderr_read = _binary_pipe_reader(process.stderr, "stderr")
    stdout, stderr = bytearray(), bytearray()
    stdout_overflow, stderr_overflow = threading.Event(), threading.Event()
    sink_failure: queue.Queue[tuple[str, str]] = queue.Queue(maxsize=1)
    readers = (
        threading.Thread(
            target=_read_stream,
            args=(
                stdout_read,
                stdout,
                request.stdout_limit_bytes,
                stdout_overflow,
                request.stdout_sink,
                "stdout",
                sink_failure,
            ),
            daemon=True,
        ),
        threading.Thread(
            target=_read_stream,
            args=(
                stderr_read,
                stderr,
                request.stderr_limit_bytes,
                stderr_overflow,
                request.stderr_sink,
                "stderr",
                sink_failure,
            ),
            daemon=True,
        ),
    )
    for reader in readers:
        reader.start()
    return stdout, stderr, stdout_overflow, stderr_overflow, sink_failure, readers


def _tool_process_stdin(process: subprocess.Popen[bytes]) -> _BinaryInput:
    stdin = process.stdin
    if (
        stdin is None
        or not callable(getattr(stdin, "write", None))
        or not callable(getattr(stdin, "close", None))
    ):
        raise RuntimeError("tool process stdin pipe was not created")
    return cast(_BinaryInput, stdin)


def _start_input_writer(stdin: _BinaryInput, stdin_bytes: bytes) -> None:
    def write_input() -> None:
        try:
            stdin.write(stdin_bytes)
            stdin.close()
        except (BrokenPipeError, OSError):
            pass

    threading.Thread(target=write_input, daemon=True).start()


def _finish_tool_process(
    process: subprocess.Popen[bytes],
    *,
    status: ToolCommandStatus,
    readers: tuple[threading.Thread, threading.Thread],
    stdout: bytearray,
    stderr: bytearray,
    stdout_overflow: threading.Event,
    stderr_overflow: threading.Event,
    sink_failure: queue.Queue[tuple[str, str]],
    reader_deadline: float,
    cleanup_deadline: float,
) -> ToolCommandResult:
    if status is not ToolCommandStatus.EXITED:
        _kill_tool_process_tree(process)
    try:
        process.wait(timeout=max(0.0, cleanup_deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        process.kill()
        try:
            process.wait(timeout=max(0.0, cleanup_deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            return ToolCommandResult(
                status=status,
                exit_code=None,
                stdout=bytes(stdout),
                stderr=bytes(stderr),
                stdout_exceeded=stdout_overflow.is_set(),
                stderr_exceeded=stderr_overflow.is_set(),
                diagnostic="tool process did not stop within the shutdown deadline",
            )
    for reader in readers:
        reader.join(timeout=max(0.0, reader_deadline - time.monotonic()))
    if any(reader.is_alive() for reader in readers):
        if os.name != "posix":
            # Popen still holds the process handle, so Windows cannot reuse the
            # leader PID; taskkill /T can still reach descendants holding pipes.
            _kill_tool_process_tree(process)
        status = ToolCommandStatus.TIMED_OUT
        for reader in readers:
            reader.join(timeout=max(0.0, cleanup_deadline - time.monotonic()))
    if status is ToolCommandStatus.EXITED:
        if stdout_overflow.is_set() or stderr_overflow.is_set():
            status = ToolCommandStatus.OUTPUT_LIMIT_EXCEEDED
        elif not sink_failure.empty():
            status = ToolCommandStatus.STREAM_FAILED
    diagnostic = None
    if status is ToolCommandStatus.STREAM_FAILED:
        sink_name, exception_name = sink_failure.get_nowait()
        diagnostic = f"{sink_name} sink failed: {exception_name}"
    return ToolCommandResult(
        status=status,
        exit_code=process.returncode if status is ToolCommandStatus.EXITED else None,
        stdout=bytes(stdout),
        stderr=bytes(stderr),
        stdout_exceeded=stdout_overflow.is_set(),
        stderr_exceeded=stderr_overflow.is_set(),
        diagnostic=diagnostic,
    )
