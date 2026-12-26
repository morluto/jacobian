"""Frozen process outcomes for worker boundary tests."""

from jacobian.process import BoundedProcessResult


def completed_process(
    *,
    returncode: int | None = 0,
    stdout: bytes = b"",
    stdout_exceeded: bool = False,
    timed_out: bool = False,
    cancelled: bool = False,
) -> BoundedProcessResult:
    """Name the operational state instead of repeating result fields."""
    return BoundedProcessResult(
        returncode=returncode,
        stdout=stdout,
        stderr=b"",
        stdout_exceeded=stdout_exceeded,
        stderr_exceeded=False,
        timed_out=timed_out,
        cancelled=cancelled,
    )


CANCELLED = completed_process(returncode=None, cancelled=True)
TIMED_OUT = completed_process(returncode=None, timed_out=True)
