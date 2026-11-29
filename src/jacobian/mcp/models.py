"""Authoritative typed request and response contracts for ``math.find``."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BeforeValidator,
    ConfigDict,
    Field,
    RootModel,
    StrictInt,
)

from jacobian._models import StrictModel
from jacobian.backends import BackendAvailability
from jacobian.catalog.models import (
    OperationDescriptor,
    OperationDiscoveryMatch,
    OperationId,
)


def _require_nonblank_need(value: str) -> str:
    if not value.strip():
        raise ValueError("need must contain a non-whitespace character")
    return value


def _require_surrogate_free_need(value: Any) -> Any:
    # A before-validator: pydantic's constrained str parser already rejects
    # lone surrogates with its own diagnostic, so check first to keep the
    # owner-authored rejection stable across pydantic releases.
    if isinstance(value, str) and any(
        0xD800 <= ord(character) <= 0xDFFF for character in value
    ):
        raise ValueError("need must not contain unpaired Unicode surrogates")
    return value


OperationNeed = Annotated[
    str,
    Field(
        min_length=1,
        max_length=4_096,
        description=(
            "A concise description of the complete local mathematical result needed. "
            "Preserve established mathematical names from the task, the supplied "
            "objects and constraints, the requested computation or decision, the full "
            "scalar, batch, or exhaustive scope, and whether the requested result is a "
            "value, witness, certificate, obstruction, profile, or complete "
            "enumeration. Prefer ordinary mathematical language to catalog tags; do "
            "not replace a supplied named property only with its expanded definition."
        ),
    ),
    BeforeValidator(_require_surrogate_free_need),
    AfterValidator(_require_nonblank_need),
]
OperationNamespace = Annotated[
    str | None,
    Field(
        pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,127}$",
        description=(
            "Optional exact primary operation-ID namespace. Omit it unless already "
            "known with high confidence."
        ),
    ),
]
OperationMatchLimit = Annotated[
    StrictInt,
    Field(ge=1, le=20, description="Maximum compact matches to return."),
]
OperationSearchMode = Annotated[
    Literal["precise", "broad"],
    Field(description="Precise applicability filtering or broad lexical recall."),
]
OperationCursor = Annotated[
    str | None,
    Field(
        max_length=128,
        pattern=r"^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)+$",
        description=(
            "Opaque continuation cursor from a prior call with the same query, namespace, "
            "and search_mode. The page limit may change between calls."
        ),
    ),
]

OperationFindOperationId = Annotated[
    OperationId,
    Field(
        description=(
            "Exact public operation ID returned by a prior math.find match or "
            "listed in operation://catalog."
        )
    ),
]


class OperationDiscoveryErrorDetail(StrictModel):
    code: Literal["INVALID_CURSOR", "UNKNOWN_OPERATION"]
    stage: Literal["operation_discovery", "operation_resolution"]
    message: str
    hint: str


class OperationFindResult(StrictModel):
    kind: Literal["matches"]
    need: str
    namespace: str | None = None
    search_mode: Literal["precise", "broad"] = "precise"
    matches: tuple[OperationDiscoveryMatch, ...]
    total_matches: StrictInt
    next_cursor: str | None = None
    catalog_resource: Literal["operation://catalog"] = "operation://catalog"


class OperationInspectionResult(StrictModel):
    kind: Literal["operation"]
    operation: OperationDescriptor
    backend_availability: tuple[BackendAvailability, ...] = ()


class OperationValidationIssue(StrictModel):
    """One field-level recovery item for a selected operation payload."""

    location: tuple[Annotated[str, Field(max_length=128)] | StrictInt, ...] = Field(
        max_length=32
    )
    code: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=1_024)


class OperationInvalidRequestData(StrictModel):
    """Structured MCP error data for operation-owned request validation."""

    code: Literal["INVALID_REQUEST"] = "INVALID_REQUEST"
    stage: Literal["operation_validation"] = "operation_validation"
    operation_id: OperationId
    errors: tuple[OperationValidationIssue, ...] = Field(
        min_length=1,
        max_length=64,
    )
    omitted_error_count: Annotated[StrictInt, Field(ge=0)] | None = Field(
        default=None,
        description=(
            "Number of available validation records omitted from errors. Zero means "
            "no records were omitted; null or absent means completeness is unknown."
        ),
    )
    hint: str = (
        "Inspect the operation with math.find and correct the fields at the reported "
        "locations before retrying."
    )


class OperationResourceAdmissionData(StrictModel):
    """Structured recovery data for a valid request outside an owner envelope."""

    code: Literal["RESOURCE_ADMISSION_REJECTED"] = "RESOURCE_ADMISSION_REJECTED"
    stage: Literal["resource_admission"] = "resource_admission"
    operation_id: OperationId
    errors: tuple[OperationValidationIssue, ...] = Field(
        min_length=1,
        max_length=64,
    )
    omitted_error_count: Annotated[StrictInt, Field(ge=0)] | None = Field(
        default=None,
        description=(
            "Number of available validation records omitted from errors. Zero means "
            "no records were omitted; null or absent means completeness is unknown."
        ),
    )
    hint: str = (
        "Reduce the mathematical workload, use an applicable exact operation or "
        "backend with a wider admitted envelope, or record that this release does "
        "not admit the requested scale."
    )


class OperationDiscoveryError(StrictModel):
    kind: Literal["error"]
    error: OperationDiscoveryErrorDetail


class OperationFindResponse(
    RootModel[
        Annotated[
            OperationFindResult | OperationInspectionResult | OperationDiscoveryError,
            Field(discriminator="kind"),
        ]
    ]
):
    """Closed discriminated output returned directly through MCP SDK 2.0."""

    model_config = ConfigDict(json_schema_extra={"type": "object"})


__all__ = [
    "OperationCursor",
    "OperationDiscoveryError",
    "OperationDiscoveryErrorDetail",
    "OperationFindOperationId",
    "OperationFindResponse",
    "OperationFindResult",
    "OperationInspectionResult",
    "OperationInvalidRequestData",
    "OperationMatchLimit",
    "OperationNamespace",
    "OperationNeed",
    "OperationResourceAdmissionData",
    "OperationSearchMode",
    "OperationValidationIssue",
]
