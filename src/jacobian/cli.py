"""Thin CLI projection over the compiled mathematical operation catalog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any

import typer
from typer import _click
from typer.core import TyperGroup

from jacobian.canonical import CanonicalizationError, CanonicalLimits, loads_strict_json


class _InvalidArgumentError(ValueError):
    """An invalid CLI argument or payload source."""


class JacobianGroup(TyperGroup):
    """Translate command failures into one stable JSON error."""

    def invoke(self, ctx: _click.Context) -> Any:
        try:
            return super().invoke(ctx)
        except (_click.ClickException, typer.Abort, typer.Exit):
            raise
        except Exception as exc:
            from jacobian.catalog.models import (
                OperationDomainValidationError,
                OperationResourceAdmissionError,
            )
            from jacobian.dispatch import (
                OperationRequestValidationError,
                _OperationResolutionError,
            )

            if isinstance(exc, OperationResourceAdmissionError):
                code = "RESOURCE_NOT_ADMITTED"
            elif isinstance(
                exc,
                (
                    _InvalidArgumentError,
                    CanonicalizationError,
                    OperationRequestValidationError,
                    OperationDomainValidationError,
                    _OperationResolutionError,
                ),
            ):
                code = "INVALID_ARGUMENT"
            else:
                code = "COMMAND_FAILED"
            typer.echo(
                json.dumps(
                    {
                        "error": {
                            "code": code,
                            "message": str(exc),
                        }
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                err=True,
            )
            raise typer.Exit(code=1) from None


def catalog() -> None:
    """Print the complete installed operation catalog."""

    from jacobian.catalog.catalog import Catalog

    value = Catalog.open().snapshot()
    _emit(value.model_dump(mode="json"))


def inspect_operation(operation_id: str) -> None:
    """Print one exact installed operation declaration."""

    from jacobian.catalog.catalog import Catalog

    descriptor = Catalog.open().inspect(operation_id)
    if descriptor is None:
        raise _InvalidArgumentError(f"operation {operation_id!r} is not installed")
    _emit(descriptor.model_dump(mode="json"))


def run_operation(
    operation_id: str,
    json_payload: Annotated[
        str | None,
        typer.Option("--json", help="Complete operation payload as strict JSON."),
    ] = None,
    file: Annotated[
        Path | None,
        typer.Option("--file", help="Path to a strict JSON operation payload."),
    ] = None,
) -> None:
    """Run one installed operation with one parsed JSON payload."""

    source: str | bytes
    if json_payload is not None and file is None:
        source = json_payload
    elif file is not None and json_payload is None:
        with file.open("rb") as stream:
            source = stream.read(CanonicalLimits().max_input_bytes + 1)
    else:
        raise _InvalidArgumentError("pass exactly one of --json or --file")
    payload = loads_strict_json(source)
    if not isinstance(payload, dict):
        raise _InvalidArgumentError("operation payload must be a JSON object")
    from pydantic import ValidationError

    from jacobian.catalog.catalog import Catalog
    from jacobian.dispatch import invoke_operation

    active_catalog = Catalog.open()
    try:
        result = invoke_operation(operation_id, payload, active_catalog)
    except ValidationError as exc:
        # Dispatch wraps request validation failures before computing. A raw
        # validation error here is internal and can contain unprojected data.
        raise RuntimeError("operation returned an invalid typed result") from exc
    _emit(result.model_dump(mode="json"))


def create_cli_app() -> typer.Typer:
    """Create the operator CLI over the immutable operation library."""

    application = typer.Typer(
        name="jacobian",
        cls=JacobianGroup,
        help="Run installed atomic mathematical operations.",
        no_args_is_help=True,
    )

    application.command("catalog")(catalog)
    application.command("inspect")(inspect_operation)
    application.command("run")(run_operation)
    return application


app = create_cli_app()


def _emit(payload: Any) -> None:
    typer.echo(json.dumps(payload, ensure_ascii=False, sort_keys=True))
