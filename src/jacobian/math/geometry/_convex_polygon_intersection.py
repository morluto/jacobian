"""Exact intersection of two strict convex rational polygons."""

from __future__ import annotations

from fractions import Fraction
from itertools import pairwise
from typing import Annotated, Literal, Self

from pydantic import Field, StrictInt, model_validator
from pydantic_core import PydanticCustomError

from jacobian._exact import CanonicalRational, require_bounded_rational
from jacobian._models import StrictModel, canonicalize_json_containers
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.geometry._models import (
    ClosedSegment2D,
    GeometryConvexHullResult,
    RationalPoint2D,
    _point_key,
)

MAX_CONVEX_POLYGON_VERTICES = 128
MAX_CONVEX_INTERSECTION_COORDINATE_DIGITS = 256
MAX_CONVEX_INTERSECTION_VERTICES = 128

CONVEX_KIND = Literal["EMPTY", "POINT", "SEGMENT", "POLYGON"]


def _validation_error(reason: str, message: str) -> PydanticCustomError:
    return PydanticCustomError(f"geometry.{reason}", message)


type _Point = tuple[Fraction, Fraction]


def _orientation(a: _Point, b: _Point, p: _Point) -> Fraction:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _intersection_point_key(point: RationalPoint2D) -> _Point:
    # Homogeneous coordinates of a source vertex are bounded by 10^(2d).
    # Two cross products (lines, then intersection) bound an output component
    # by 8*10^(8d) before reduction.
    for coordinate in (point.x, point.y):
        require_bounded_rational(
            coordinate,
            max_digits=8 * MAX_CONVEX_INTERSECTION_COORDINATE_DIGITS + 1,
            label="intersection coordinate",
        )
    return _point_key(point)


def _clip_polygon_by_edge(subject: list[_Point], a: _Point, b: _Point) -> list[_Point]:
    output: list[_Point] = []
    previous = subject[-1]
    before = _orientation(a, b, previous)
    for current in subject:
        after = _orientation(a, b, current)
        if (before < 0 < after) or (after < 0 < before):
            t = before / (before - after)
            output.append(
                (
                    previous[0] + t * (current[0] - previous[0]),
                    previous[1] + t * (current[1] - previous[1]),
                )
            )
        if after >= 0:
            output.append(current)
        previous, before = current, after
    return output


def _canonical_boundary(points: list[_Point]) -> list[_Point]:
    # Clipping preserves cyclic convex order. A collinear result is the
    # closed interval between its lexicographic extremes.
    if not points:
        return []
    corners = [
        point
        for i, point in enumerate(points)
        if _orientation(points[i - 1], point, points[(i + 1) % len(points)]) != 0
    ]
    if not corners:
        first, last = min(points), max(points)
        return [first] if first == last else [first, last]
    start = corners.index(min(corners))
    return corners[start:] + corners[:start]


class ConvexRationalPolygon(StrictModel):
    """Strict convex polygon with rational vertices in CCW order."""

    vertices: tuple[RationalPoint2D, ...] = Field(
        min_length=3,
        max_length=MAX_CONVEX_POLYGON_VERTICES,
        description=(
            "Strict CCW vertices with no three consecutive collinear. "
            f"At least 3 and at most {MAX_CONVEX_POLYGON_VERTICES} vertices."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def bound_raw(cls, value: object) -> object:
        return canonicalize_json_containers(value)

    @classmethod
    def from_convex_hull(cls, hull: GeometryConvexHullResult) -> Self:
        """Explicitly map the shared hull value into this strict input domain."""
        return cls(vertices=hull.points)


class ConvexPolygonIntersectionRequest(StrictModel):
    polygon_a: ConvexRationalPolygon
    polygon_b: ConvexRationalPolygon

    @model_validator(mode="before")
    @classmethod
    def bound_raw(cls, value: object) -> object:
        return canonicalize_json_containers(value)


class ConvexPolygonIntersectionResult(StrictModel):
    """Discriminated intersection of two convex polygons with provenance."""

    polygon_a: ConvexRationalPolygon
    polygon_b: ConvexRationalPolygon
    kind: CONVEX_KIND
    point: RationalPoint2D | None = None
    segment: ClosedSegment2D | None = None
    polygon: GeometryConvexHullResult | None = None
    # For each output vertex, the active edge pairs (poly_idx 0/1, edge_idx)
    # For EMPTY, empty; for POINT/SEGMENT/POLYGON, matches vertex count.
    vertex_active_edges: tuple[
        Annotated[
            tuple[tuple[StrictInt, StrictInt], ...], Field(min_length=2, max_length=4)
        ],
        ...,
    ] = Field(
        max_length=MAX_CONVEX_INTERSECTION_VERTICES,
        default=(),
        description="For each output vertex, the tight source edges as (poly_idx, edge_idx).",
    )

    @model_validator(mode="after")
    def require_discriminated(self) -> Self:
        if (
            self.point is not None,
            self.segment is not None,
            self.polygon is not None,
        ) != (self.kind == "POINT", self.kind == "SEGMENT", self.kind == "POLYGON"):
            raise _validation_error(
                "convex_intersection_payload",
                "intersection payload must match its dimension",
            )
        a = _admit_ring("polygon_a", self.polygon_a)
        b = _admit_ring("polygon_b", self.polygon_b)
        points = self._boundary_points()
        if len(self.vertex_active_edges) != len(points):
            raise _validation_error(
                "convex_intersection_active_edges",
                "active-edge rows must match the output vertices",
            )
        active = _active_edges_for_vertices(points, a, b)
        if active != self.vertex_active_edges:
            raise _validation_error(
                "convex_intersection_active_edges",
                "each vertex must name its tight source edges",
            )
        if self.kind == "POLYGON":
            # Every output vertex lies in both inputs. Each supporting output
            # edge must also be a source edge, so the reverse inclusion holds.
            if any(
                not set(left).intersection(right)
                for left, right in pairwise([*active, active[0]])
            ):
                raise _validation_error(
                    "convex_intersection_boundary",
                    "each polygon side must follow a source edge",
                )
        elif points != _separating_face(a, b):
            raise _validation_error(
                "convex_intersection_dimension",
                "claimed intersection must match the common supporting face",
            )
        return self

    def _boundary_points(self) -> list[_Point]:
        if self.point is not None:
            points = [_intersection_point_key(self.point)]
        elif self.segment is not None:
            points = [
                _intersection_point_key(self.segment.start),
                _intersection_point_key(self.segment.end),
            ]
            if points[0] >= points[1]:
                raise _validation_error(
                    "convex_intersection_segment_order",
                    "segment endpoints must be lexicographically ordered",
                )
        elif self.polygon is not None:
            points = [_intersection_point_key(p) for p in self.polygon.points]
            if (
                len(points) < 3
                or points != _canonical_boundary(points)
                or any(
                    _orientation(a, b, p) < 0
                    for a, b in pairwise([*points, points[0]])
                    for p in points
                )
            ):
                raise _validation_error(
                    "convex_intersection_polygon_dimension",
                    "polygon must be strict CCW and canonically ordered",
                )
        else:
            points = []
        return points


def _admit_ring(label: str, polygon: ConvexRationalPolygon) -> list[_Point]:
    n = len(polygon.vertices)
    if not 3 <= n <= MAX_CONVEX_POLYGON_VERTICES:
        raise OperationDomainValidationError(
            location=(label, "vertices"),
            code="geometry.convex_polygon.vertex_count",
            message="convex polygon must have between 3 and 128 vertices",
        )
    keys = tuple((v.x.num, v.x.den, v.y.num, v.y.den) for v in polygon.vertices)
    if len(set(keys)) != n:
        raise OperationDomainValidationError(
            location=(label, "vertices"),
            code="geometry.convex_polygon.vertices_not_unique",
            message="convex polygon vertices must be distinct",
        )
    try:
        for vertex in polygon.vertices:
            require_bounded_rational(
                vertex.x,
                max_digits=MAX_CONVEX_INTERSECTION_COORDINATE_DIGITS,
                label="vertex x",
            )
            require_bounded_rational(
                vertex.y,
                max_digits=MAX_CONVEX_INTERSECTION_COORDINATE_DIGITS,
                label="vertex y",
            )
    except ValueError as exc:
        raise OperationDomainValidationError(
            location=(label, "vertices"),
            code="geometry.convex_polygon.coordinate_bound",
            message=str(exc),
        ) from exc
    points = [_point_key(vertex) for vertex in polygon.vertices]
    for index in range(n):
        cross = _orientation(
            points[index], points[(index + 1) % n], points[(index + 2) % n]
        )
        if cross <= 0:
            raise OperationDomainValidationError(
                location=(label, "vertices"),
                code="geometry.convex_polygon.not_strict_ccw",
                message="convex polygon must be strictly CCW and convex",
            )
    for index in range(n):
        if any(
            _orientation(points[index], points[(index + 1) % n], point) < 0
            for point in points
        ):
            raise OperationDomainValidationError(
                location=(label, "vertices"),
                code="geometry.convex_polygon.not_convex",
                message="convex polygon vertices must lie in every edge's left half-plane",
            )
    return points


def _active_edges_for_vertices(
    points: list[_Point], a: list[_Point], b: list[_Point]
) -> tuple[tuple[tuple[int, int], ...], ...]:
    edges = [
        (source, i, start, end)
        for source, ring in enumerate((a, b))
        for i, (start, end) in enumerate(pairwise([*ring, ring[0]]))
    ]
    rows = []
    for p in points:
        active = []
        for source, i, start, end in edges:
            side = _orientation(start, end, p)
            if side < 0:
                raise _validation_error(
                    "convex_intersection_containment",
                    "intersection vertex lies outside a source half-plane",
                )
            if side == 0:
                active.append((source, i))
        rows.append(tuple(active))
    return tuple(rows)


def _separating_face(a: list[_Point], b: list[_Point]) -> list[_Point] | None:
    # By the separating axis theorem, two full-dimensional convex polygons
    # without common interior are separated by a supporting edge of one input.
    for source, other in ((a, b), (b, a)):
        for start, end in pairwise([*source, source[0]]):
            face = []
            for p in other:
                side = _orientation(start, end, p)
                if side > 0:
                    break
                if side == 0:
                    face.append(p)
            else:
                if not face:
                    return []
                lo = max(min(start, end), min(face))
                hi = min(max(start, end), max(face))
                if lo > hi:
                    return []
                return [lo] if lo == hi else [lo, hi]
    return None


def convex_polygon_intersection(
    polygon_a: ConvexRationalPolygon, polygon_b: ConvexRationalPolygon
) -> ConvexPolygonIntersectionResult:
    """Compute the exact closed intersection, retaining its tight source edges."""
    a = _admit_ring("polygon_a", polygon_a)
    b = _admit_ring("polygon_b", polygon_b)
    output = a
    # A half-plane adds at most one corner to a convex polygon. All intermediate
    # boundaries therefore fit in len(a) + len(b), even when the result is smaller.
    for start, end in pairwise([*b, b[0]]):
        output = _clip_polygon_by_edge(output, start, end)
        if not output:
            break
    boundary = _canonical_boundary(output)
    if len(boundary) > MAX_CONVEX_INTERSECTION_VERTICES:
        raise OperationResourceAdmissionError(
            location=("polygon_a", "polygon_b"),
            code="geometry.convex_polygon.output_vertex_count",
            message=f"intersection has {len(boundary)} vertices, exceeding {MAX_CONVEX_INTERSECTION_VERTICES}",
        )
    vertices = tuple(
        RationalPoint2D(
            x=CanonicalRational.from_fraction(x), y=CanonicalRational.from_fraction(y)
        )
        for x, y in boundary
    )
    kind: CONVEX_KIND
    point = None
    segment = None
    polygon = None
    match vertices:
        case ():
            kind = "EMPTY"
        case (p,):
            kind, point = "POINT", p
        case (p, q):
            kind, segment = "SEGMENT", ClosedSegment2D(start=p, end=q)
        case _:
            kind, polygon = "POLYGON", GeometryConvexHullResult(points=vertices)
    return ConvexPolygonIntersectionResult.model_construct(
        polygon_a=polygon_a,
        polygon_b=polygon_b,
        kind=kind,
        point=point,
        segment=segment,
        polygon=polygon,
        vertex_active_edges=_active_edges_for_vertices(boundary, a, b),
    )
