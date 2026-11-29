"""Typed declarations and discovery values for mathematical operations."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self, cast

from pydantic import (
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from jacobian._models import StrictModel
from jacobian.backends import BackendName
from jacobian.canonical import canonicalize_json

OperationId = Annotated[
    str,
    StringConstraints(
        pattern=r"^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)+$",
        min_length=3,
        max_length=128,
        strict=True,
    ),
]

_MAX_DISCOVERY_TERMS = 8
_MAX_DISCOVERY_TERM_LENGTH = 96


class OperationDomainValidationError(ValueError):
    """One owner-declared semantic rejection discovered during execution.

    Request models establish the structural wire shape. Domain operations use
    this error for documented mathematical failures discovered after parsing and
    before or during their bounded exact kernel. Resource-envelope failures use
    ``OperationResourceAdmissionError`` so transport recovery does not infer
    semantics from diagnostic spelling. Neither class is a catch-all for backend
    exceptions.
    """

    def __init__(
        self,
        *,
        location: tuple[str | int, ...],
        code: str,
        message: str,
    ) -> None:
        self._errors: tuple[Mapping[str, Any], ...] = (
            {"loc": location, "type": code, "msg": message},
        )
        super().__init__(message)

    def errors(self) -> Sequence[Mapping[str, Any]]:
        """Return the stable owner diagnostic for the MCP projection."""

        return self._errors


class OperationResourceAdmissionError(OperationDomainValidationError):
    """A structurally valid mathematical request outside its resource envelope."""


def _validation_error(reason: str, message: str) -> PydanticCustomError:
    return PydanticCustomError(f"catalog.{reason}", message)


def _require_surrogate_free_need(value: Any) -> Any:
    # A before-validator: pydantic's constrained str parser already rejects
    # lone surrogates with its own diagnostic, so check first to keep the
    # owner-authored rejection stable across pydantic releases.
    if isinstance(value, str) and any(
        0xD800 <= ord(character) <= 0xDFFF for character in value
    ):
        raise _validation_error(
            "surrogate_need", "need must not contain unpaired Unicode surrogates"
        )
    return value


class OperationExample(StrictModel):
    """One operator-authored, schema-valid example."""

    model_config = ConfigDict(serialize_by_alias=True)

    name: str = Field(
        pattern=r"^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*$",
        min_length=1,
        max_length=64,
    )
    description: str = Field(min_length=1, max_length=256)
    input_json: str = Field(alias="input", repr=False)

    if TYPE_CHECKING:

        def __init__(
            self,
            *,
            name: str,
            description: str,
            input: dict[str, Any],  # noqa: A002
        ) -> None: ...

    @field_validator("input_json", mode="before", json_schema_input_type=dict[str, Any])
    @classmethod
    def _own_input(cls, value: Any) -> str:
        if not isinstance(value, Mapping):
            raise ValueError("example input must be a JSON object")
        payload = dict(value)
        canonicalize_json(payload)
        return json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        )

    @property
    def input(self) -> dict[str, Any]:
        """Return an independent input payload with the authored encodings."""

        return cast(dict[str, Any], json.loads(self.input_json))

    @field_serializer("input_json")
    def _serialize_input(self, _value: str) -> dict[str, Any]:
        return self.input


class OperationMatchRequest(StrictModel):
    """Local mathematical need to match against the installed portfolio."""

    need: Annotated[str, BeforeValidator(_require_surrogate_free_need)] = Field(
        min_length=1, max_length=4_096
    )
    namespace: str | None = Field(
        default=None,
        pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,127}$",
    )
    limit: int = Field(default=5, ge=1, le=20, strict=True)
    cursor: OperationId | None = None
    search_mode: Literal["precise", "broad"] = "precise"

    @model_validator(mode="after")
    def reject_blank_filters(self) -> Self:
        if not self.need.strip():
            raise _validation_error(
                "blank_need", "need must contain a non-whitespace character"
            )
        if self.namespace is not None and not self.namespace.strip():
            raise _validation_error(
                "blank_namespace", "namespace must contain a non-whitespace character"
            )
        return self


class OperationDiscoveryMatch(StrictModel):
    """One compact installed outcome returned by operation discovery."""

    operation_id: OperationId
    title: str = Field(min_length=1, max_length=128)
    description: str = Field(min_length=1)
    tags: tuple[str, ...] = ()
    runtime_requirements: tuple[BackendName, ...] = ()


class OperationMatchResult(StrictModel):
    """Deterministically ranked operations for one local mathematical need."""

    need: str
    namespace: str | None = None
    search_mode: Literal["precise", "broad"] = "precise"
    matches: tuple[OperationDiscoveryMatch, ...]
    total_matches: int = Field(ge=0, strict=True)
    next_cursor: OperationId | None = None

    @model_validator(mode="after")
    def bind_page_metadata(self) -> Self:
        operation_ids = tuple(match.operation_id for match in self.matches)
        if len(set(operation_ids)) != len(operation_ids):
            raise _validation_error(
                "duplicate_match_id", "discovery matches must have unique operation IDs"
            )
        if self.total_matches < len(self.matches):
            raise _validation_error(
                "match_count", "total_matches cannot be smaller than the returned page"
            )
        if self.next_cursor is not None and not operation_ids:
            raise _validation_error(
                "cursor_position", "next_cursor requires a nonempty returned page"
            )
        return self


class OperationBrowseCard(StrictModel):
    """One compact operation card in deterministic catalog order."""

    operation_id: OperationId
    title: str = Field(min_length=1, max_length=128)
    description: str = Field(min_length=1)
    tags: tuple[str, ...] = ()
    runtime_requirements: tuple[BackendName, ...] = ()


class OperationBrowseResult(StrictModel):
    """One cursor-paged, unranked view of the immutable operation library."""

    namespace: str | None = None
    operations: tuple[OperationBrowseCard, ...]
    total_operations: int = Field(ge=0, strict=True)
    next_cursor: OperationId | None = None

    @model_validator(mode="after")
    def bind_page_metadata(self) -> Self:
        operation_ids = tuple(operation.operation_id for operation in self.operations)
        if operation_ids != tuple(sorted(set(operation_ids))):
            raise _validation_error(
                "browse_order",
                "browse operations must have unique sorted operation IDs",
            )
        if self.total_operations < len(self.operations):
            raise _validation_error(
                "browse_count",
                "total_operations cannot be smaller than the returned page",
            )
        if self.next_cursor is not None and (
            not operation_ids or self.next_cursor != operation_ids[-1]
        ):
            raise _validation_error(
                "cursor_position",
                "next_cursor must identify the final returned operation",
            )
        return self


class OperationDescriptor(StrictModel):
    """One installed operation advertised by the immutable catalog."""

    operation_id: OperationId
    title: str = Field(min_length=1, max_length=128)
    description: str = Field(min_length=1)
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    read_only: bool = False
    tags: tuple[str, ...] = ()
    runtime_requirements: tuple[BackendName, ...] = ()
    discovery_terms: tuple[str, ...] = Field(
        default=(), max_length=_MAX_DISCOVERY_TERMS
    )
    examples: tuple[OperationExample, ...] = ()

    @model_validator(mode="after")
    def require_canonical_schemas(self) -> Self:
        _validate_discovery_terms(self.discovery_terms)
        if len(set(self.runtime_requirements)) != len(self.runtime_requirements):
            raise ValueError("runtime requirements must be unique")
        if any(
            name not in ("singular", "qepcad") for name in self.runtime_requirements
        ):
            raise ValueError("unknown optional runtime requirement")
        if len({example.name for example in self.examples}) != len(self.examples):
            raise _validation_error(
                "duplicate_example_name",
                "operation invocation example names must be unique",
            )
        canonicalize_json(self.input_schema)
        canonicalize_json(self.output_schema)
        return self


class OperationResult(StrictModel):
    """The final transport envelope around one direct mathematical result."""

    operation_id: OperationId
    runtime_ms: int = Field(ge=0, strict=True)
    output: dict[str, Any]

    @model_validator(mode="after")
    def require_canonical_output(self) -> Self:
        canonicalize_json(self.output)
        return self


class OperationCatalogSnapshot(StrictModel):
    operations: tuple[OperationDescriptor, ...]

    @model_validator(mode="after")
    def require_unique_sorted_operations(self) -> Self:
        operation_ids = tuple(descriptor.operation_id for descriptor in self.operations)
        if operation_ids != tuple(sorted(set(operation_ids))):
            raise _validation_error(
                "operation_order", "catalog operation IDs must be unique and sorted"
            )
        return self


@dataclass(frozen=True, slots=True)
class MathTool[RequestT: StrictModel, ResultT: StrictModel]:
    """One immutable mathematical declaration and its public typed contract.

    ``discovery_terms`` contains a small reviewed vocabulary of established
    names for this exact postcondition.  It is ranking metadata, not a query
    rewrite language or a promise to accept alternate request syntax.
    """

    operation_id: str
    title: str
    description: str
    request_type: type[RequestT]
    result_type: type[ResultT]
    run: Callable[[RequestT], ResultT]
    tags: tuple[str, ...] = ()
    runtime_requirements: tuple[BackendName, ...] = ()
    discovery_terms: tuple[str, ...] = ()
    examples: tuple[OperationExample, ...] = ()

    def __post_init__(self) -> None:
        if not self.operation_id.strip():
            raise ValueError("math tools require an ID")
        if not self.title.strip() or not self.description.strip():
            raise ValueError("math tools require title and description")
        if len(set(self.tags)) != len(self.tags):
            raise ValueError("math tool tags must be unique")
        if any(not tag.strip() for tag in self.tags):
            raise ValueError("math tool tags must not be empty")
        _validate_discovery_terms(self.discovery_terms)
        if len(set(self.runtime_requirements)) != len(self.runtime_requirements):
            raise ValueError("runtime requirements must be unique")
        if any(
            name not in ("singular", "qepcad") for name in self.runtime_requirements
        ):
            raise ValueError("unknown optional runtime requirement")
        if len({example.name for example in self.examples}) != len(self.examples):
            raise ValueError("math tool example names must be unique")


type MathTools = tuple[MathTool[Any, Any], ...]


def _validate_discovery_terms(terms: tuple[str, ...]) -> None:
    """Keep declaration-owned terminology small, concrete, and deterministic."""

    if len(terms) > _MAX_DISCOVERY_TERMS:
        raise ValueError(
            f"math tools allow at most {_MAX_DISCOVERY_TERMS} discovery terms"
        )
    if len(set(terms)) != len(terms):
        raise ValueError("math tool discovery terms must be unique")
    if any(not term.strip() for term in terms):
        raise ValueError("math tool discovery terms must not be empty")
    if any(len(term) > _MAX_DISCOVERY_TERM_LENGTH for term in terms):
        raise ValueError(
            "math tool discovery terms must be at most "
            f"{_MAX_DISCOVERY_TERM_LENGTH} characters"
        )


__all__ = [
    "MathTool",
    "MathTools",
    "OperationBrowseCard",
    "OperationBrowseResult",
    "OperationCatalogSnapshot",
    "OperationDescriptor",
    "OperationDiscoveryMatch",
    "OperationDomainValidationError",
    "OperationExample",
    "OperationId",
    "OperationMatchRequest",
    "OperationMatchResult",
    "OperationResourceAdmissionError",
    "OperationResult",
]
