"""Complete exact incidence materialization for labelled projective lines."""

from __future__ import annotations

from math import comb, gcd

from pydantic import TypeAdapter
from pydantic_core import PydanticCustomError

from jacobian._exact import MAX_CANONICAL_INTEGER_DIGITS, CanonicalRational
from jacobian.catalog.models import (
    MathTool,
    OperationDomainValidationError,
    OperationExample,
    OperationResourceAdmissionError,
)
from jacobian.math.geometry.projective._models import (
    MAX_ARRANGEMENT_LINES,
    NormalizedProjectiveLine,
    ProjectiveArrangementFlat,
    ProjectiveLineArrangementRequest,
    ProjectiveLineArrangementResult,
    ProjectiveMultiplicityCount,
)
from jacobian.math.geometry.projective.values import (
    PrimitiveProjectiveTriple,
    ProjectiveLabel,
    RationalProjectiveLine,
    _primitive_integer_triple,
)

_LABEL = TypeAdapter(ProjectiveLabel)
_COORDINATE_LIMIT = 10**MAX_CANONICAL_INTEGER_DIGITS


def _bounded_triple(values: tuple[int, int, int]) -> tuple[int, int, int]:
    if any(abs(value) >= _COORDINATE_LIMIT for value in values):
        raise OperationResourceAdmissionError(
            location=("lines",),
            code="geometry.projective_coordinate_size",
            message="the primitive line or intersection point exceeds the exact integer digit bound",
        )
    return values


def _cross(
    left: tuple[int, int, int], right: tuple[int, int, int]
) -> tuple[int, int, int]:
    a, b, c = left
    x, y, z = right
    u, v, w = b * z - c * y, c * x - a * z, a * y - b * x
    # Distinct normalized lines have a nonzero cross product.
    divisor = gcd(u, v, w)
    if (u or v or w) < 0:
        divisor = -divisor
    return _bounded_triple((u // divisor, v // divisor, w // divisor))


def compute_projective_line_flats(
    request: ProjectiveLineArrangementRequest,
) -> ProjectiveLineArrangementResult:
    """Compute the complete exact flat lattice for one labelled arrangement."""

    try:
        normalized = _admit_projective_line_arrangement(request)
    except OperationResourceAdmissionError:
        raise
    except (PydanticCustomError, ValueError) as exc:
        if isinstance(exc, PydanticCustomError):
            code = exc.type
            message = exc.message()
        else:
            code = "geometry.projective_line_arrangement_invalid"
            message = str(exc)
        raise OperationDomainValidationError(
            location=("lines",),
            code=code,
            message=message,
        ) from exc
    incidence: dict[tuple[int, int, int], set[str]] = {}
    for index, (left_label, left) in enumerate(normalized):
        for right_label, right in normalized[index + 1 :]:
            point = _cross(left, right)
            incidence.setdefault(point, set()).update((left_label, right_label))
    flats = []
    for point, labels in sorted(incidence.items()):
        incident = tuple(sorted(labels))
        multiplicity = len(incident)
        flats.append(
            ProjectiveArrangementFlat(
                point=PrimitiveProjectiveTriple.model_construct(coordinates=point),
                incident_labels=incident,
                multiplicity=multiplicity,
                pair_count=comb(multiplicity, 2),
            )
        )
    histogram: dict[int, int] = {}
    for flat in flats:
        histogram[flat.multiplicity] = histogram.get(flat.multiplicity, 0) + 1
    return ProjectiveLineArrangementResult.model_construct(
        line_count=len(normalized),
        normalized_lines=tuple(
            NormalizedProjectiveLine(
                label=label,
                coefficients=PrimitiveProjectiveTriple.model_construct(
                    coordinates=coefficients
                ),
            )
            for label, coefficients in normalized
        ),
        flats=tuple(flats),
        non_double_flats=tuple(
            sorted(flat.incident_labels for flat in flats if flat.multiplicity > 2)
        ),
        multiplicity_histogram=tuple(
            ProjectiveMultiplicityCount(
                multiplicity=multiplicity,
                flat_count=count,
            )
            for multiplicity, count in sorted(histogram.items())
        ),
        pair_count_total=comb(len(normalized), 2),
    )


def _admit_projective_line_arrangement(
    request: ProjectiveLineArrangementRequest,
) -> tuple[tuple[str, tuple[int, int, int]], ...]:
    if (
        type(request.lines) is not tuple
        or not 2 <= len(request.lines) <= MAX_ARRANGEMENT_LINES
    ):
        raise ValueError("the requested line count is outside the admitted range")
    rows = []
    for line in request.lines:
        if (
            type(line) is not RationalProjectiveLine
            or type(line.coefficients) is not tuple
            or len(line.coefficients) != 3
        ):
            raise ValueError("each projective line needs three rational coefficients")
        label = _LABEL.validate_python(line.label, strict=True)
        for value in line.coefficients:
            if type(value) is not CanonicalRational:
                raise ValueError("line coefficients must be canonical rational numbers")
            CanonicalRational.model_validate(dict(value), strict=True)
        rows.append(
            (label, _bounded_triple(_primitive_integer_triple(line.coefficients)))
        )
    normalized = tuple(sorted(rows))
    if len({label for label, _ in normalized}) != len(normalized):
        raise ValueError("projective line labels must be unique")
    if len({coefficients for _, coefficients in normalized}) != len(normalized):
        raise ValueError(
            "projectively duplicate lines must be merged before invocation"
        )
    return normalized


PROJECTIVE_LINE_ARRANGEMENT_OPERATION: MathTool[
    ProjectiveLineArrangementRequest,
    ProjectiveLineArrangementResult,
] = MathTool(
    operation_id="geometry.projective_line_arrangement.flats.compute",
    title="Compute projective line-arrangement flats",
    description=(
        "Normalize labelled rational projective lines and exactly compute "
        "every rank-two flat, full incidence set, multiplicity, non-double flat, "
        "and line-pair accounting identity."
    ),
    request_type=ProjectiveLineArrangementRequest,
    result_type=ProjectiveLineArrangementResult,
    run=compute_projective_line_flats,
    tags=(
        "geometry",
        "projective",
        "line-arrangement",
        "incidence",
        "flats",
        "exact",
    ),
    examples=(
        OperationExample(
            name="two_coordinate_lines",
            description="Compute flats for two coordinate lines.",
            input={
                "lines": [
                    {
                        "label": "x",
                        "coefficients": [
                            {"num": "1", "den": "1"},
                            {"num": "0", "den": "1"},
                            {"num": "0", "den": "1"},
                        ],
                    },
                    {
                        "label": "y",
                        "coefficients": [
                            {"num": "0", "den": "1"},
                            {"num": "1", "den": "1"},
                            {"num": "0", "den": "1"},
                        ],
                    },
                ]
            },
        ),
        OperationExample(
            name="three_coordinate_lines",
            description="Compute the flat lattice of three coordinate lines; labels must be unique and lines projectively distinct.",
            input={
                "lines": [
                    {
                        "label": "x",
                        "coefficients": [
                            {"num": "1", "den": "1"},
                            {"num": "0", "den": "1"},
                            {"num": "0", "den": "1"},
                        ],
                    },
                    {
                        "label": "y",
                        "coefficients": [
                            {"num": "0", "den": "1"},
                            {"num": "1", "den": "1"},
                            {"num": "0", "den": "1"},
                        ],
                    },
                    {
                        "label": "z",
                        "coefficients": [
                            {"num": "0", "den": "1"},
                            {"num": "0", "den": "1"},
                            {"num": "1", "den": "1"},
                        ],
                    },
                ]
            },
        ),
    ),
)


__all__ = [
    "PROJECTIVE_LINE_ARRANGEMENT_OPERATION",
    "compute_projective_line_flats",
]
