"""Stable deployment-smoke exit semantics shared by smoke entry points."""

from __future__ import annotations

import sys
from collections.abc import Iterable

import httpx2

TRANSIENT_SMOKE_EXIT = 75
_TRANSIENT_HTTP_STATUSES = frozenset({502, 503, 504})


class TransientSmokeError(RuntimeError):
    """A bounded operational failure that may clear without changing inputs."""


def _leaves(exc: BaseException) -> Iterable[BaseException]:
    pending = [exc]
    while pending:
        current = pending.pop()
        if isinstance(current, BaseExceptionGroup):
            pending.extend(reversed(current.exceptions))
        else:
            yield current


def is_transient_transport_failure(exc: BaseException) -> bool:
    """Return true only when every failure is a retryable transport problem."""

    return all(map(_is_transient_leaf, _leaves(exc)))


def _is_transient_leaf(exc: BaseException) -> bool:
    if isinstance(exc, httpx2.HTTPStatusError):
        return exc.response.status_code in _TRANSIENT_HTTP_STATUSES
    return isinstance(
        exc,
        (
            TransientSmokeError,
            httpx2.TransportError,
            TimeoutError,
            ConnectionError,
        ),
    )


async def raise_for_http_error(response: httpx2.Response) -> None:
    """Preserve HTTP status identity before the MCP transport projects errors."""

    response.raise_for_status()


def exit_for_smoke_failure(label: str, exc: BaseException) -> None:
    """Print one bounded diagnostic and exit with stable retry semantics."""

    messages: dict[str, None] = {}
    retryable = True
    for leaf in _leaves(exc):
        messages[str(leaf) or type(leaf).__name__] = None
        if not _is_transient_leaf(leaf):
            retryable = False
    detail = "; ".join(messages)
    print(f"{label} failed: {detail}", file=sys.stderr)
    raise SystemExit(TRANSIENT_SMOKE_EXIT if retryable else 1)


__all__ = [
    "TRANSIENT_SMOKE_EXIT",
    "TransientSmokeError",
    "exit_for_smoke_failure",
    "is_transient_transport_failure",
    "raise_for_http_error",
]
