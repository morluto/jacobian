"""Serving state for local and remote MCP hosts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from mcp.server.mcpserver import Context

from jacobian.catalog.catalog import Catalog

if TYPE_CHECKING:
    from jacobian.mcp.delivery import ResultDelivery


@dataclass(frozen=True, slots=True)
class AppState:
    operation_catalog: Catalog
    authorize: Callable[[], None] | None = None
    result_delivery: ResultDelivery | None = None


class AuthenticationError(PermissionError):
    """A remote request lacks a usable authenticated tenant subject."""


def _state(ctx: Context[Any, Any]) -> AppState:
    """Return the AppState for the current request."""

    state = ctx.request_context.lifespan_context
    if not isinstance(state, AppState):
        raise RuntimeError(
            "Jacobian is unavailable for this request. Retry once; if it fails "
            "again, inspect the local Jacobian log."
        )
    return state


__all__ = ["AppState", "AuthenticationError"]
