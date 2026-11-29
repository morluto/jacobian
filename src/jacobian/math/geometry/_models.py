"""Exact rational planar-geometry wire contracts."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from itertools import combinations
from typing import Literal, Self

from pydantic import ConfigDict, Field, StrictInt, model_validator
from pydantic_core import PydanticCustomError

from jacobian._exact import (
    MAX_CANONICAL_INTEGER_DIGITS,
    MAX_CANONICAL_RATIONAL_DIGITS,
    CanonicalRational,
    require_bounded_rational,
)
from jacobian._execution import request_checkpoint
from jacobian._flint import flint_workprec
from jacobian._models import StrictModel
from jacobian.canonical import format_canonical_integer
from jacobian.math.geometry._predicates import (
    circumradius_squared,
    position_dependencies,
)
from jacobian.math.geometry.exact._models import PointConfiguration


def _validation_error(reason: str, message: str) -> PydanticCustomError:
    """Build a stable error owned by the geometry contracts."""

    return PydanticCustomError(f"geometry.{reason}", message)


MAX_CONFIGURATION_POINTS = 32
MAX_COORDINATE_DIGITS = 256
MAX_SPANNED_CIRCLE_WORK = 2_000_000
MAX_SPANNED_CIRCLES = (
    MAX_CONFIGURATION_POINTS
    * (MAX_CONFIGURATION_POINTS - 1)
    * (MAX_CONFIGURATION_POINTS - 2)
    // 6
)
# Joint work bound for the exhaustive general-position search.  The sweep
# performs one exact 4x4 determinant per point quadruple, so the determinant
# count grows as C(n,4) while every Fraction multiplication grows
# quadratically in coordinate digit count; the admitted work proxy is
# ``C(n,4) * max_digits**2`` (measured reference: 32 points x 32 digits
# costs about 36M proxy units and roughly 16s, so a 1M-unit budget keeps an
# accepted request well under a second for the exhaustive search and canonical
# output construction).
_MAX_GENERAL_POSITION_DETERMINANT_WORK = 1_000_000


def _require_bounded_point(point: RationalPoint2D) -> None:
    require_bounded_rational(
        point.x, max_digits=MAX_COORDINATE_DIGITS, label="point x-coordinate"
    )
    require_bounded_rational(
        point.y, max_digits=MAX_COORDINATE_DIGITS, label="point y-coordinate"
    )


def _require_bounded_configuration(points: tuple[RationalPoint2D, ...]) -> None:
    for point in points:
        _require_bounded_point(point)


def _max_coordinate_digits(points: tuple[RationalPoint2D, ...]) -> int:
    return max(
        max(
            len(format_canonical_integer(abs(p.x.num))),
            len(format_canonical_integer(p.x.den)),
            len(format_canonical_integer(abs(p.y.num))),
            len(format_canonical_integer(p.y.den)),
        )
        for p in points
    )


def _require_general_position_work_bound(
    points: tuple[RationalPoint2D, ...],
) -> None:
    n = len(points)
    if n == 0:
        return
    max_digits = _max_coordinate_digits(points)
    quadruples = n * (n - 1) * (n - 2) * (n - 3) // 24
    work = quadruples * max_digits * max_digits
    if work > _MAX_GENERAL_POSITION_DETERMINANT_WORK:
        raise _validation_error(
            "general_position_search_n_points_max",
            f"general-position search with {n} points and {max_digits}-digit "
            f"coordinates exceeds the exhaustive work bound "
            f"(C(n,4)*digits^2={work} > "
            f"{_MAX_GENERAL_POSITION_DETERMINANT_WORK}); reduce point count "
            "or coordinate size",
        )


def _check_witness_sorted_distinct(
    indices: tuple[int, ...], n: int, expected: int, label: str
) -> None:
    if len(indices) != expected or len(set(indices)) != expected:
        raise _validation_error(
            "label_indices_expected_distinct_values",
            f"{label} indices must be {expected} distinct values",
        )
    if indices != tuple(sorted(indices)):
        raise _validation_error(
            "label_indices_sorted", f"{label} indices must be sorted"
        )
    if any(i >= n for i in indices):
        raise _validation_error("index_out_range", "index out of range")


def _points_to_fractions(
    points: tuple[RationalPoint2D, ...],
) -> list[tuple[Fraction, Fraction]]:
    return [(p.x.as_fraction(), p.y.as_fraction()) for p in points]


def _validate_configuration_points(
    points: tuple[RationalPoint2D, ...], num_points: int
) -> None:
    keys = tuple((p.x.num, p.x.den, p.y.num, p.y.den) for p in points)
    if len(keys) != len(set(keys)):
        raise _validation_error(
            "point_set_coordinates_unique", "point-set coordinates must be unique"
        )
    if num_points != len(points):
        raise _validation_error(
            "num_points_len_points", "num_points must equal len(points)"
        )


def _validate_general_position_witnesses(
    collinear: tuple[CollinearTripleWitness, ...],
    concyclic: tuple[ConcyclicQuadrupleWitness, ...],
    has_collinear: bool,
    has_concyclic: bool,
    n: int,
) -> None:
    for triple in collinear:
        _check_witness_sorted_distinct(triple.indices, n, 3, "collinear triple")
    for quad in concyclic:
        _check_witness_sorted_distinct(quad.indices, n, 4, "concyclic quadruple")
    if has_collinear != bool(collinear):
        raise _validation_error(
            "has_collinear_triple_collinear_triples",
            "has_collinear_triple must match collinear_triples",
        )
    if has_concyclic != bool(concyclic):
        raise _validation_error(
            "has_concyclic_quadruple_concyclic_quadruples",
            "has_concyclic_quadruple must match concyclic_quadruples",
        )
    if tuple(sorted(collinear, key=lambda w: w.indices)) != collinear:
        raise _validation_error(
            "collinear_triples_sorted_lexicographically",
            "collinear_triples must be sorted lexicographically",
        )
    if len({w.indices for w in collinear}) != len(collinear):
        raise _validation_error(
            "collinear_triples_unique", "collinear_triples must be unique"
        )
    if tuple(sorted(concyclic, key=lambda w: w.indices)) != concyclic:
        raise _validation_error(
            "concyclic_quadruples_sorted_lexicographically",
            "concyclic_quadruples must be sorted lexicographically",
        )
    if len({w.indices for w in concyclic}) != len(concyclic):
        raise _validation_error(
            "concyclic_quadruples_unique", "concyclic_quadruples must be unique"
        )


def _validate_circumradius_entries_basic(
    entries: tuple[CircumradiusTripleEntry, ...], n: int
) -> set[tuple[int, int, int]]:
    seen: set[tuple[int, int, int]] = set()
    for e in entries:
        if e.indices in seen:
            raise _validation_error(
                "duplicate_triple_circumradius_profile",
                "duplicate triple in circumradius profile",
            )
        seen.add(e.indices)
        if any(i >= n for i in e.indices):
            raise _validation_error("index_out_range", "index out of range")
    if tuple(sorted(entries, key=lambda e: e.indices)) != entries:
        raise _validation_error(
            "entries_sorted_lexicographically",
            "entries must be sorted lexicographically",
        )
    expected = set(combinations(range(n), 3))
    if seen != expected:
        raise _validation_error(
            "entries_cover_c_n_triples", "entries must cover exactly C(n,3) triples"
        )
    return seen


class RationalPoint2D(StrictModel):
    x: CanonicalRational
    y: CanonicalRational


def _point_key(point: RationalPoint2D) -> tuple[Fraction, Fraction]:
    return point.x.as_fraction(), point.y.as_fraction()


def _cross(
    left: tuple[Fraction, Fraction],
    right: tuple[Fraction, Fraction],
) -> Fraction:
    return left[0] * right[1] - left[1] * right[0]


def _subtract(
    left: tuple[Fraction, Fraction],
    right: tuple[Fraction, Fraction],
) -> tuple[Fraction, Fraction]:
    return left[0] - right[0], left[1] - right[1]


def _on_segment(
    point: tuple[Fraction, Fraction],
    start: tuple[Fraction, Fraction],
    end: tuple[Fraction, Fraction],
) -> bool:
    return _cross(_subtract(point, start), _subtract(end, start)) == 0 and all(
        min(left, right) <= value <= max(left, right)
        for value, left, right in zip(point, start, end, strict=True)
    )


def _segment_intersection_status(
    first: ClosedSegment2D,
    second: ClosedSegment2D,
) -> Literal["DISJOINT", "POINT", "OVERLAP"]:
    first_start, first_end = _point_key(first.start), _point_key(first.end)
    second_start, second_end = _point_key(second.start), _point_key(second.end)
    if first_start == first_end:
        return (
            "POINT"
            if _on_segment(first_start, second_start, second_end)
            else "DISJOINT"
        )
    if second_start == second_end:
        return (
            "POINT" if _on_segment(second_start, first_start, first_end) else "DISJOINT"
        )
    first_direction = _subtract(first_end, first_start)
    second_direction = _subtract(second_end, second_start)
    denominator = _cross(first_direction, second_direction)
    offset = _subtract(second_start, first_start)
    if denominator != 0:
        first_parameter = _cross(offset, second_direction) / denominator
        second_parameter = _cross(offset, first_direction) / denominator
        return (
            "POINT"
            if 0 <= first_parameter <= 1 and 0 <= second_parameter <= 1
            else "DISJOINT"
        )
    if _cross(offset, first_direction) != 0:
        return "DISJOINT"
    common = {
        point
        for point in (first_start, first_end, second_start, second_end)
        if _on_segment(point, first_start, first_end)
        and _on_segment(point, second_start, second_end)
    }
    if not common:
        return "DISJOINT"
    return "POINT" if len(common) == 1 else "OVERLAP"


def _edge(points: tuple[RationalPoint2D, ...], index: int) -> ClosedSegment2D:
    return ClosedSegment2D(
        start=points[index],
        end=points[(index + 1) % len(points)],
    )


def _adjacent_edges(first: int, second: int, order: int) -> bool:
    return (first - second) % order in {1, order - 1}


def _is_simple_ring(points: tuple[RationalPoint2D, ...]) -> bool:
    for first in range(len(points)):
        for second in range(first + 1, len(points)):
            status = _segment_intersection_status(
                _edge(points, first),
                _edge(points, second),
            )
            if _adjacent_edges(first, second, len(points)):
                if status != "POINT":
                    return False
            elif status != "DISJOINT":
                return False
    return True


class PointPairRequest(StrictModel):
    first: RationalPoint2D
    second: RationalPoint2D


class RationalLine2D(StrictModel):
    """Canonical exact line determined by two distinct planar points."""

    first: RationalPoint2D
    second: RationalPoint2D

    @model_validator(mode="after")
    def require_distinct_points(self) -> Self:
        if self.first == self.second:
            raise _validation_error(
                "a_line_requires_two_distinct_points",
                "a line requires two distinct points",
            )
        return self


class LineRequest(RationalLine2D):
    """Wire request carrying one canonical exact planar line."""


class LinePairRequest(StrictModel):
    first_line: LineRequest
    second_line: LineRequest


class PointLineRequest(StrictModel):
    point: RationalPoint2D
    line: LineRequest


INVERSION_ADMISSION_DIGITS = 2048
"""Per-component digit bound on both sides of an admitted inversion.

Exact inversion ``I(p) = c + s(p - c)/||p - c||^2`` builds, from
``D``-digit components, intermediates of at most about ``12*D + O(1)``
digits: the coordinate differences roughly double each height, the
squared norm doubles again, and scale, product, and sum add the power
and center heights on top.  With ``D = 2048`` every admission
intermediate stays far below the 32,768-digit canonical limit, so one
validation performs bounded work.  Requiring the exact inverted point to
satisfy the same bound keeps the accepted domain closed under the
advertised involution: a re-fed result passes both checks identically.
"""


def _inverted_components_within_bound(
    center: RationalPoint2D,
    power: CanonicalRational,
    point: RationalPoint2D,
    max_digits: int,
) -> bool:
    """Whether every canonical component of ``I(p)`` fits ``max_digits``.

    ``I(p) = c + s(p - c)/||p - c||^2`` is computed exactly over the
    rationals; reduction is canonical, so these are the precise component
    digit counts of the returned point, not estimates.
    """

    dx = point.x.as_fraction() - center.x.as_fraction()
    dy = point.y.as_fraction() - center.y.as_fraction()
    norm_squared = dx * dx + dy * dy
    scale = power.as_fraction() / norm_squared
    return all(
        len(format_canonical_integer(component.numerator).lstrip("-")) <= max_digits
        and len(format_canonical_integer(component.denominator)) <= max_digits
        for component in (
            center.x.as_fraction() + scale * dx,
            center.y.as_fraction() + scale * dy,
        )
    )


def _require_inversion_admission_bound(value: CanonicalRational, label: str) -> None:
    if (
        len(format_canonical_integer(abs(value.num))) > INVERSION_ADMISSION_DIGITS
        or len(format_canonical_integer(abs(value.den))) > INVERSION_ADMISSION_DIGITS
    ):
        raise _validation_error(
            "label_exceeds_inversion_admission_digits_digit",
            f"{label} exceeds the {INVERSION_ADMISSION_DIGITS}-digit "
            "circle-inversion admission bound",
        )


class CircleInversionRequest(StrictModel):
    """Invert a rational planar point ``p`` in a circle.

    The circle has center ``c`` and positive squared radius ``s``. Requires
    ``p != c``. See the published schema metadata for the effective numeric
    admission bounds on both sides of the transform.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "description": (
                "Invert a rational planar point p in a circle with center c "
                "and positive squared radius s (the inversion power). The "
                "point must satisfy p != c; inverting the center is "
                "undefined. Every canonical component of c, s, and p - and "
                "of the exact inverted point I(p) = c + (s / ||p - c||^2) * "
                f"(p - c) - carries at most {INVERSION_ADMISSION_DIGITS} "
                "decimal digits, so an accepted result can be re-fed as a "
                "request: the admitted domain is closed under the involution."
            ),
            "inversion_admission_digit_bound": INVERSION_ADMISSION_DIGITS,
        },
    )

    center: RationalPoint2D = Field(
        description=(
            "Rational planar inversion center c. The point to invert must "
            f"satisfy p != c; every component is bounded to "
            f"{INVERSION_ADMISSION_DIGITS} decimal digits."
        ),
    )
    power: CanonicalRational = Field(
        description=(
            "Positive rational inversion power, interpreted as the squared "
            "inversion radius. Must be strictly positive and bounded to "
            f"{INVERSION_ADMISSION_DIGITS} decimal digits per component."
        ),
    )
    point: RationalPoint2D = Field(
        description=(
            "Rational planar point p to invert. Must satisfy p != c; every "
            f"component is bounded to {INVERSION_ADMISSION_DIGITS} decimal "
            "digits."
        ),
    )


class PointTripleRequest(StrictModel):
    first: RationalPoint2D
    second: RationalPoint2D
    third: RationalPoint2D


class CircumcircleRequest(PointTripleRequest):
    """Three distinct non-collinear points defining a circumcircle."""


class PointQuadrupleRequest(PointTripleRequest):
    fourth: RationalPoint2D


class PointSetRequest(StrictModel):
    points: tuple[RationalPoint2D, ...] = Field(max_length=128)

    @model_validator(mode="after")
    def require_unique_points(self) -> Self:
        keys = tuple(
            (point.x.num, point.x.den, point.y.num, point.y.den)
            for point in self.points
        )
        if len(keys) != len(set(keys)):
            raise _validation_error(
                "point_set_coordinates_unique", "point-set coordinates must be unique"
            )
        return self


class RationalPolygon2D(PointSetRequest):
    """A cyclic sequence of distinct rational planar vertices.

    Vertex positions are the edge and vertex axes. Simplicity, orientation, and
    convexity are established by admitted consumers, not by this carrier.
    """

    points: tuple[RationalPoint2D, ...] = Field(min_length=3, max_length=128)


class ClosedSegment2D(StrictModel):
    """One closed segment; equal endpoints explicitly denote a point segment."""

    start: RationalPoint2D
    end: RationalPoint2D


class SegmentIntersectionRequest(StrictModel):
    first: ClosedSegment2D
    second: ClosedSegment2D


class SegmentIntersectionResult(StrictModel):
    status: Literal["DISJOINT", "POINT", "OVERLAP"]
    point: RationalPoint2D | None = None
    contact_kind: Literal["PROPER", "ENDPOINT_TOUCH", "DEGENERATE_TOUCH"] | None = None
    overlap: ClosedSegment2D | None = None

    @model_validator(mode="after")
    def bind_discriminated_intersection(self) -> Self:
        if self.status == "DISJOINT":
            if (
                self.point is not None
                or self.contact_kind is not None
                or self.overlap is not None
            ):
                raise _validation_error(
                    "a_disjoint_segment_result_carries_no",
                    "a disjoint segment result carries no intersection",
                )
            return self
        if self.status == "POINT":
            if (
                self.point is None
                or self.contact_kind is None
                or self.overlap is not None
            ):
                raise _validation_error(
                    "a_point_segment_intersection_requires_contact",
                    "a point segment intersection requires one contact classification",
                )
            return self
        if (
            self.point is not None
            or self.contact_kind is not None
            or self.overlap is None
        ):
            raise _validation_error(
                "an_overlap_result_carries_maximal_segment",
                "an overlap result carries only one maximal segment",
            )
        if _point_key(self.overlap.start) >= _point_key(self.overlap.end):
            raise _validation_error(
                "an_overlap_segment_requires_canonical_distinct",
                "an overlap segment requires canonical distinct endpoints",
            )
        return self


class PolygonIntersectionWitness(StrictModel):
    first_edge_index: StrictInt = Field(ge=0, le=127)
    second_edge_index: StrictInt = Field(ge=0, le=127)
    intersection: SegmentIntersectionResult

    @model_validator(mode="after")
    def require_ordered_intersecting_pair(self) -> Self:
        if self.first_edge_index >= self.second_edge_index:
            raise _validation_error(
                "polygon_witness_edge_indices_strictly_ordered",
                "polygon witness edge indices must be strictly ordered",
            )
        if self.intersection.status == "DISJOINT":
            raise _validation_error(
                "polygon_witness_edges_intersect",
                "polygon witness edges must intersect",
            )
        return self


class SimplePolygonDecisionResult(StrictModel):
    polygon: tuple[RationalPoint2D, ...]
    vertex_count: StrictInt = Field(ge=3, le=128)
    is_simple: bool
    checked_edge_pairs: StrictInt = Field(ge=0, le=8128)
    witness: PolygonIntersectionWitness | None = None

    @model_validator(mode="after")
    def bind_decision_to_witness(self) -> Self:
        if self.is_simple is (self.witness is not None):
            raise _validation_error(
                "a_non_simple_polygon_carries_witness",
                "exactly a non-simple polygon carries one witness",
            )
        total_pairs = self.vertex_count * (self.vertex_count - 1) // 2
        if self.is_simple and self.checked_edge_pairs != total_pairs:
            raise _validation_error(
                "a_simple_decision_exhaust_every_edge",
                "a simple decision must exhaust every edge pair",
            )
        if self.witness is not None:
            if self.witness.second_edge_index >= self.vertex_count:
                raise _validation_error(
                    "polygon_witness_edge_index_exceeds_ring",
                    "polygon witness edge index exceeds the ring",
                )
            expected_checked = (
                self.witness.first_edge_index
                * (2 * self.vertex_count - self.witness.first_edge_index - 1)
                // 2
                + self.witness.second_edge_index
                - self.witness.first_edge_index
            )
            if self.checked_edge_pairs != expected_checked:
                raise _validation_error(
                    "polygon_witness_checked_pair_prefix",
                    "polygon witness does not match the checked pair prefix",
                )
        return self


class SimplePolygonPointRequest(StrictModel):
    polygon: RationalPolygon2D
    point: RationalPoint2D


class PolygonPointClassificationResult(StrictModel):
    polygon: tuple[RationalPoint2D, ...]
    point: RationalPoint2D
    polygon_vertex_count: StrictInt = Field(ge=3, le=128)
    classification: Literal["INSIDE", "BOUNDARY", "OUTSIDE"]
    boundary_edge_index: StrictInt | None = Field(default=None, ge=0, le=127)

    @model_validator(mode="after")
    def bind_boundary_witness(self) -> Self:
        if (self.classification == "BOUNDARY") is (self.boundary_edge_index is None):
            raise _validation_error(
                "a_boundary_classification_carries_an_edge",
                "only a boundary classification carries an edge index",
            )
        if (
            self.boundary_edge_index is not None
            and self.boundary_edge_index >= self.polygon_vertex_count
        ):
            raise _validation_error(
                "boundary_edge_index_exceeds_polygon_ring",
                "boundary edge index exceeds the polygon ring",
            )
        return self


class CollinearityResult(StrictModel):
    """A source-bound collinearity claim."""

    first: RationalPoint2D
    second: RationalPoint2D
    third: RationalPoint2D
    collinear: bool


class ConcyclicityResult(StrictModel):
    """A source-bound concyclicity claim."""

    first: RationalPoint2D
    second: RationalPoint2D
    third: RationalPoint2D
    fourth: RationalPoint2D
    concyclic: bool


class GeometryRationalResult(StrictModel):
    value: CanonicalRational


class GeometryPointResult(StrictModel):
    point: RationalPoint2D


class GeometryOrientationResult(StrictModel):
    orientation: Literal[-1, 0, 1]


class GeometryLineIntersectionResult(StrictModel):
    status: Literal["POINT", "PARALLEL", "COINCIDENT"]
    point: RationalPoint2D | None = None

    @model_validator(mode="after")
    def bind_point_status(self) -> Self:
        if (self.status == "POINT") is (self.point is None):
            raise _validation_error(
                "point_intersections_carry_point",
                "only POINT intersections carry one point",
            )
        return self


class GeometryConvexHullResult(StrictModel):
    """Canonical planar hull coordinates; convexity is an operation-established claim."""

    points: tuple[RationalPoint2D, ...] = Field(max_length=128)

    @model_validator(mode="after")
    def require_canonical_boundary_structure(self) -> Self:
        keys = tuple(_point_key(point) for point in self.points)
        if len(keys) != len(set(keys)):
            raise _validation_error(
                "convex_hull_vertices_unique", "convex-hull vertices must be unique"
            )
        if len(keys) <= 2:
            if keys != tuple(sorted(keys)):
                raise _validation_error(
                    "a_zero_dimensional_hull_canonical",
                    "a zero-dimensional hull must be canonical",
                )
            return self
        if keys[0] != min(keys):
            raise _validation_error(
                "a_polygon_hull_begin_least_vertex",
                "a polygon hull must begin at its least vertex",
            )
        return self


class GeometryCircleResult(StrictModel):
    center: RationalPoint2D
    radius_squared: CanonicalRational


class WeightedPolygonDiagonal(StrictModel):
    first: StrictInt = Field(ge=0, le=31)
    second: StrictInt = Field(ge=0, le=31)
    weight: CanonicalRational

    @model_validator(mode="after")
    def require_canonical_positive_pair(self) -> Self:
        if self.first >= self.second:
            raise _validation_error(
                "weighted_diagonal_endpoints_strictly_increasing",
                "weighted diagonal endpoints must be strictly increasing",
            )
        if self.weight.as_fraction() < 0:
            raise _validation_error(
                "weighted_diagonal_cost_nonnegative",
                "weighted diagonal cost must be nonnegative",
            )
        return self


def _triangulation_subproblem_costs(
    count: int,
    weight: Callable[[int, int], Fraction],
) -> tuple[dict[tuple[int, int], Fraction], dict[tuple[int, int], int]]:
    """Derive every convex-subpolygon minimum and split for one polygon size.

    The recurrence charges ``weight(start, end)`` at state ``(start, end)``
    itself: every non-hull diagonal is the boundary of exactly one non-root
    subpolygon, so each selected diagonal is counted exactly once and the
    root optimum equals the minimum non-hull-diagonal weight sum. The admitted
    split table is returned for execution so the derivation runs only once.
    """

    optimum: dict[tuple[int, int], Fraction] = {
        (index, index + 1): Fraction() for index in range(count - 1)
    }
    split: dict[tuple[int, int], int] = {}
    for span in range(2, count):
        for start in range(count - span):
            end = start + span
            candidates = [
                (
                    optimum[start, pivot] + optimum[pivot, end] + weight(start, end),
                    pivot,
                )
                for pivot in range(start + 1, end)
            ]
            value, pivot = min(candidates)
            optimum[start, end] = value
            split[start, end] = pivot
    return optimum, split


def _reconstruct_split_triangulation(
    count: int,
    split: dict[tuple[int, int], int],
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int, int], ...]]:
    """Replay one stored split table into its deterministic triangulation.

    Both execution and admission reconstruct the selected triangles and
    non-hull diagonals through this single walk, so the echoed diagonal set
    can never diverge between computing a result and bounding its payload.
    """

    triangles: list[tuple[int, int, int]] = []
    diagonals: set[tuple[int, int]] = set()

    def walk(start: int, end: int) -> None:
        if end == start + 1:
            return
        pivot = split[start, end]
        triangles.append((start, pivot, end))
        for pair in ((start, pivot), (pivot, end)):
            ordered = pair if pair[0] < pair[1] else (pair[1], pair[0])
            if pair[1] != pair[0] + 1 and ordered != (0, count - 1):
                diagonals.add(ordered)
        walk(start, pivot)
        walk(pivot, end)

    walk(0, count - 1)
    return tuple(sorted(diagonals)), tuple(sorted(triangles))


def _bounded_split_table_rationals(
    count: int,
    diagonal_weights: tuple[WeightedPolygonDiagonal, ...],
) -> tuple[dict[tuple[int, int], Fraction], dict[tuple[int, int], int]]:
    """Compute and admit every derived split-table rational.

    Admission computes the bounded recurrence exactly and checks each retained
    ledger optimum - the values the result model serializes - against the
    shared canonical rational cap. Reduced sums of compatible weights need
    not grow: shared denominator factors cancel, so multiplying component
    heights would reject requests whose actual ledger values remain
    representable. A request is rejected only when a state the result must
    serialize genuinely exceeds the cap.

    Execution consumes this admitted split table directly, so the exact
    recurrence is computed once and every retained rational is known to fit
    its carrier before result construction.
    """

    weights = {
        (item.first, item.second): item.weight.as_fraction()
        for item in diagonal_weights
    }

    def diagonal_cost(first: int, second: int) -> Fraction:
        if second == first + 1 or (first, second) == (0, count - 1):
            return Fraction()
        return weights[first, second]

    optimum, split = _triangulation_subproblem_costs(count, diagonal_cost)
    for span in range(2, count):
        for start in range(count - span):
            end = start + span
            value = optimum[start, end]
            digits = max(
                len(format_canonical_integer(value.numerator)),
                len(format_canonical_integer(value.denominator)),
            )
            if digits > MAX_CANONICAL_RATIONAL_DIGITS:
                raise _validation_error(
                    "split_table_state_start_end_carries",
                    f"split-table state ({start}, {end}) carries {digits}-digit "
                    f"rational components, exceeding the canonical "
                    f"{MAX_CANONICAL_RATIONAL_DIGITS}-digit rational limit",
                )
    return optimum, split


class ConvexPolygonTriangulationRequest(StrictModel):
    """One strict CCW convex rational polygon and its complete diagonal weights."""

    model_config = ConfigDict(
        json_schema_extra={
            "description": (
                "Minimum-weight triangulation of one strict CCW convex "
                "rational polygon under a complete nonnegative exact rational "
                "weight per non-hull diagonal. Each split-table state sums "
                "one feasible subpolygon triangulation - at most vertex_count "
                "- 3 pairwise noncrossing selected weights - so admission "
                "computes the bounded recurrence exactly and rejects requests "
                "whose derived split-table rationals exceed the canonical "
                "32,768-digit rational limit."
            ),
        },
    )

    polygon: RationalPolygon2D
    diagonal_weights: tuple[WeightedPolygonDiagonal, ...] = Field(
        min_length=1,
        max_length=464,
        description=(
            "Exactly one nonnegative exact rational weight per non-hull "
            "diagonal in lexicographic pair order; the exact derived "
            "split-table rationals must stay inside the canonical "
            "32,768-digit limit."
        ),
    )
    objective: Literal["NON_HULL_DIAGONAL_WEIGHT_SUM"] = "NON_HULL_DIAGONAL_WEIGHT_SUM"


class PolygonTriangle(StrictModel):
    vertices: tuple[StrictInt, StrictInt, StrictInt]


class TriangulationSplitEntry(StrictModel):
    start: StrictInt = Field(ge=0, le=31)
    end: StrictInt = Field(ge=0, le=31)
    split: StrictInt = Field(ge=0, le=31)
    optimum: CanonicalRational


class ConvexPolygonTriangulationResult(StrictModel):
    vertex_count: StrictInt = Field(ge=4, le=32)
    diagonals: tuple[WeightedPolygonDiagonal, ...] = Field(min_length=1, max_length=29)
    triangles: tuple[PolygonTriangle, ...] = Field(min_length=2, max_length=30)
    split_table: tuple[TriangulationSplitEntry, ...] = Field(
        min_length=3, max_length=496
    )
    optimum: CanonicalRational
    objective: Literal["NON_HULL_DIAGONAL_WEIGHT_SUM"] = "NON_HULL_DIAGONAL_WEIGHT_SUM"
    tie_break: Literal["LOWEST_SPLIT_INDEX"] = "LOWEST_SPLIT_INDEX"


# Euclidean convex-polygon triangulation
# ---------------------------------------------------------------------------

MAX_EUCLIDEAN_TRIANGULATION_VERTICES = 68
EUCLIDEAN_TRIANGULATION_COMPARISON_PRECISION_BITS = 128


def _require_euclidean_triangulation_envelope(
    polygon: RationalPolygon2D,
) -> tuple[tuple[Fraction, Fraction], ...]:
    """Validate the bounded exact source and return its rational coordinates.

    Positive consecutive turns establish strict convexity only for a simple
    ring, so global simplicity is checked before the recurrence runs.  Raw
    positions control no kernel quantity: every turn, diagonal squared
    length, and serialized expression depends only on pairwise coordinate
    differences, so admission derives ``d``, the maximum decimal digits in
    any pairwise-difference component, from the source itself.  A squared
    length then has at most ``4d + 1`` digits in each component (each
    product doubles its side and the final sum adds one digit), and each
    split-table expression term is charged twice that plus fixed punctuation
    slack.  A non-root span-``s`` table state carries at most ``s - 1``
    terms, the root span carries ``count - 3``, and the top-level optimum
    duplicates the root expression, so summing those span-specific term
    counts over all retained expression serializations gives the conservative
    serialized-expression estimate below, bounding every retained exact sum
    before Arb is invoked; each raw input coordinate stays inside the shared
    canonical rational cap.

    The bound covers the complete deterministic result envelope, not just
    the split table.  Every result echoes the full source polygon beside
    fixed literal header fields, and a pure translation inflates that echo
    without touching any difference, so admission measures the canonical
    encoding of the echoed source directly.  Each certified diagonal's
    squared length stays within one term-scale serialization plus its entry
    skeleton, each triangle is charged a fixed skeleton cost, two further
    root-scale terms cover the largest possible unresolved comparison pair,
    and named slack absorbs the remaining status-specific fields.
    Every candidate diagonal's exact squared length is also checked against
    the canonical rational cap, because the aggregate serialized estimate
    alone admits sources whose derived values cannot be represented at all.
    The static ``MAX_EUCLIDEAN_TRIANGULATION_VERTICES`` bound is the
    closed-form consequence of this estimate at its one-digit difference
    floor, never an independent admission gate.
    """

    points = tuple(_point_key(point) for point in polygon.points)
    count = len(points)
    if not 4 <= count <= MAX_EUCLIDEAN_TRIANGULATION_VERTICES:
        raise _validation_error(
            "euclidean_triangulation_supports_f_max_euclidean",
            "Euclidean triangulation supports 4 to "
            f"{MAX_EUCLIDEAN_TRIANGULATION_VERTICES} vertices",
        )
    difference_digits = 1
    for first in range(count):
        for second in range(first + 1, count):
            for left, right in zip(points[first], points[second], strict=True):
                delta = right - left
                difference_digits = max(
                    difference_digits,
                    len(format_canonical_integer(abs(delta.numerator))),
                    len(format_canonical_integer(delta.denominator)),
                )
    turns = tuple(
        _cross(
            _subtract(points[(index + 1) % count], points[index]),
            _subtract(points[(index + 2) % count], points[index]),
        )
        for index in range(count)
    )
    if any(turn <= 0 for turn in turns):
        raise _validation_error(
            "euclidean_triangulation_requires_strict_ccw_convexity",
            "Euclidean triangulation requires strict CCW convexity",
        )
    if not _is_simple_ring(polygon.points):
        raise _validation_error(
            "euclidean_triangulation_requires_a_simple_ring",
            "Euclidean triangulation requires a simple ring",
        )
    for first in range(count - 2):
        for second in range(first + 2, count):
            if (first, second) == (0, count - 1):
                continue
            squared = _euclidean_squared_length(points, first, second)
            numerator = format_canonical_integer(squared.numerator)
            denominator = format_canonical_integer(squared.denominator)
            if (
                len(numerator) > MAX_CANONICAL_RATIONAL_DIGITS
                or len(denominator) > MAX_CANONICAL_RATIONAL_DIGITS
            ):
                digits = max(len(numerator), len(denominator))
                raise _validation_error(
                    "euclidean_triangulation_diagonal_squared_length_carries",
                    "Euclidean triangulation diagonal squared length carries "
                    f"{digits} digits, exceeding the canonical "
                    f"{MAX_CANONICAL_RATIONAL_DIGITS}-digit rational limit",
                )
    return points


def _euclidean_squared_length(
    points: tuple[tuple[Fraction, Fraction], ...], first: int, second: int
) -> Fraction:
    dx = points[second][0] - points[first][0]
    dy = points[second][1] - points[first][1]
    return dx * dx + dy * dy


def _compare_euclidean_root_sums(
    left: tuple[Fraction, ...], right: tuple[Fraction, ...]
) -> int | None:
    """Return a rigorous root-sum order, or ``None`` for an overlapping ball."""

    if left == right:
        return 0
    from flint import arb, fmpq

    with flint_workprec(EUCLIDEAN_TRIANGULATION_COMPARISON_PRECISION_BITS):
        difference = arb(0)
        for value in left:
            difference += arb(fmpq(value.numerator, value.denominator)).sqrt()
        for value in right:
            difference -= arb(fmpq(value.numerator, value.denominator)).sqrt()
        if difference.contains(0):
            return None
        return 1 if difference > 0 else -1


class EuclideanTriangulationPolygonRequest(RationalPolygon2D):
    """Strict CCW convex simple rational ring admitted by Euclidean triangulation."""

    points: tuple[RationalPoint2D, ...] = Field(
        min_length=4,
        max_length=MAX_EUCLIDEAN_TRIANGULATION_VERTICES,
        description=(
            "Ring vertices listed counterclockwise; the closed ring must be "
            "simple and strictly convex. The vertex count bounds split-table "
            "allocation, and every derived squared length must remain within "
            "the canonical rational digit bound."
        ),
    )


class EuclideanConvexPolygonTriangulationRequest(StrictModel):
    """One bounded strict convex rational polygon with Euclidean diagonal cost."""

    model_config = ConfigDict(
        json_schema_extra={
            "description": (
                "Minimum Euclidean triangulation of one strict CCW convex "
                "simple rational polygon. Admitted requests contain 4 to "
                f"{MAX_EUCLIDEAN_TRIANGULATION_VERTICES} vertices; strict "
                "counterclockwise convexity and ring simplicity are established "
                "by admitted execution after structural parsing."
            ),
        },
    )

    polygon: EuclideanTriangulationPolygonRequest
    objective: Literal["NON_HULL_EUCLIDEAN_LENGTH_SUM"] = (
        "NON_HULL_EUCLIDEAN_LENGTH_SUM"
    )


class EuclideanDiagonal(StrictModel):
    """One selected non-hull diagonal and its exact squared Euclidean length."""

    first: StrictInt = Field(ge=0, le=MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 1)
    second: StrictInt = Field(ge=0, le=MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 1)
    squared_length: CanonicalRational

    @model_validator(mode="after")
    def require_positive_canonical_pair(self) -> Self:
        if self.first >= self.second:
            raise _validation_error(
                "euclidean_diagonal_endpoints_strictly_increasing",
                "Euclidean diagonal endpoints must be strictly increasing",
            )
        if self.squared_length.as_fraction() <= 0:
            raise _validation_error(
                "euclidean_diagonal_squared_length_positive",
                "Euclidean diagonal squared length must be positive",
            )
        return self


class EuclideanLengthExpression(StrictModel):
    """An exact ordered sum of positive square roots of rational squared lengths.

    Its source-bound use in a triangulation result is exactly
    ``sum(sqrt(term) for term in squared_lengths)``. The ordered presentation
    retains the selected diagonal lengths without a decimal approximation or
    an unbounded expanded number-field representation.
    """

    squared_lengths: tuple[CanonicalRational, ...] = Field(
        default=(), max_length=MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 3
    )

    @model_validator(mode="after")
    def require_sorted_positive_terms(self) -> Self:
        values = tuple(term.as_fraction() for term in self.squared_lengths)
        if any(value <= 0 for value in values):
            raise _validation_error(
                "euclidean_length_terms_positive",
                "Euclidean length terms must be positive",
            )
        if values != tuple(sorted(values)):
            raise _validation_error(
                "euclidean_length_terms_ordered_canonically",
                "Euclidean length terms must be ordered canonically",
            )
        return self


class EuclideanTriangulationSplitEntry(StrictModel):
    start: StrictInt = Field(ge=0, le=MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 1)
    end: StrictInt = Field(ge=0, le=MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 1)
    split: StrictInt = Field(ge=0, le=MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 1)
    optimum: EuclideanLengthExpression

    @model_validator(mode="after")
    def require_proper_subproblem(self) -> Self:
        if not self.start < self.split < self.end:
            raise _validation_error(
                "triangulation_split_lie_strictly_inside_span",
                "triangulation split must lie strictly inside its span",
            )
        return self


class EuclideanComparisonUnresolved(StrictModel):
    """The first finite DP comparison whose rigorous Arb enclosure overlaps zero."""

    start: StrictInt = Field(ge=0, le=MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 1)
    end: StrictInt = Field(ge=0, le=MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 1)
    left_split: StrictInt = Field(ge=0, le=MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 1)
    right_split: StrictInt = Field(ge=0, le=MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 1)
    left: EuclideanLengthExpression
    right: EuclideanLengthExpression
    precision_bits: StrictInt = Field(
        ge=EUCLIDEAN_TRIANGULATION_COMPARISON_PRECISION_BITS,
        le=EUCLIDEAN_TRIANGULATION_COMPARISON_PRECISION_BITS,
    )


class EuclideanConvexPolygonTriangulationResult(StrictModel):
    """A certified optimum, or an explicit unresolved exact comparison."""

    status: Literal["CERTIFIED_OPTIMUM", "COMPARISON_UNRESOLVED"]
    polygon: RationalPolygon2D
    vertex_count: StrictInt = Field(ge=4, le=MAX_EUCLIDEAN_TRIANGULATION_VERTICES)
    objective: Literal["NON_HULL_EUCLIDEAN_LENGTH_SUM"] = (
        "NON_HULL_EUCLIDEAN_LENGTH_SUM"
    )
    comparison_basis: Literal["ARB_OUTWARD_ROUNDED_INTERVAL"] = (
        "ARB_OUTWARD_ROUNDED_INTERVAL"
    )
    comparison_precision_bits: StrictInt = Field(
        ge=EUCLIDEAN_TRIANGULATION_COMPARISON_PRECISION_BITS,
        le=EUCLIDEAN_TRIANGULATION_COMPARISON_PRECISION_BITS,
    )
    diagonals: tuple[EuclideanDiagonal, ...] = Field(
        default=(), max_length=MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 3
    )
    triangles: tuple[PolygonTriangle, ...] = Field(
        default=(), max_length=MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 2
    )
    split_table: tuple[EuclideanTriangulationSplitEntry, ...] = Field(
        default=(),
        max_length=(MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 1)
        * (MAX_EUCLIDEAN_TRIANGULATION_VERTICES - 2)
        // 2,
    )
    optimum: EuclideanLengthExpression | None = None
    unresolved_comparison: EuclideanComparisonUnresolved | None = None

    @model_validator(mode="after")
    def bind_status_fields(self) -> Self:
        if self.vertex_count != len(self.polygon.points):
            raise _validation_error(
                "vertex_count_source_polygon_vertex_count",
                "vertex_count must equal the source polygon vertex count",
            )
        certified = self.status == "CERTIFIED_OPTIMUM"
        if certified != (self.optimum is not None):
            raise _validation_error(
                "a_certified_optimum_carries_an_exact",
                "only a certified optimum carries an exact cost expression",
            )
        if certified != (self.unresolved_comparison is None):
            raise _validation_error(
                "an_unresolved_result_carries_an_ambiguous",
                "only an unresolved result carries an ambiguous comparison",
            )
        if not certified and (self.diagonals or self.triangles or self.split_table):
            raise _validation_error(
                "an_unresolved_comparison_claim_a_triangulation",
                "an unresolved comparison must not claim a triangulation",
            )
        if certified:
            optimum = self.optimum
            if optimum is None:
                raise _validation_error(
                    "a_certified_optimum_carries_an_exact",
                    "a certified optimum must carry its exact cost expression",
                )
            if len(self.diagonals) != self.vertex_count - 3:
                raise _validation_error(
                    "a_triangulation_contain_vertex_count_diagonals",
                    "a triangulation must contain vertex_count - 3 diagonals",
                )
            if len(self.triangles) != self.vertex_count - 2:
                raise _validation_error(
                    "a_triangulation_contain_vertex_count_triangles",
                    "a triangulation must contain vertex_count - 2 triangles",
                )
            expected_states = (self.vertex_count - 1) * (self.vertex_count - 2) // 2
            if len(self.split_table) != expected_states:
                raise _validation_error(
                    "split_table_contain_every_nontrivial_dp",
                    "split table must contain every nontrivial DP state",
                )
            if tuple(
                sorted(edge.squared_length.as_fraction() for edge in self.diagonals)
            ) != tuple(term.as_fraction() for term in optimum.squared_lengths):
                raise _validation_error(
                    "optimum_expression_list_selected_diagonal_lengths",
                    "optimum expression must list the selected diagonal lengths",
                )
        else:
            comparison = self.unresolved_comparison
            if comparison is None:
                raise _validation_error(
                    "an_unresolved_result_carries_an_ambiguous",
                    "an unresolved result must carry its ambiguous comparison",
                )
            if (
                comparison.end >= self.vertex_count
                or comparison.end - comparison.start < 2
            ):
                raise _validation_error(
                    "unresolved_comparison_name_a_nontrivial_dp",
                    "unresolved comparison must name a nontrivial DP subproblem span",
                )
            if not (
                comparison.start
                < comparison.right_split
                < comparison.left_split
                < comparison.end
            ):
                raise _validation_error(
                    "unresolved_comparison_splits_lie_strictly_inside",
                    "unresolved comparison splits must lie strictly inside its span "
                    "with the incumbent split first",
                )
        return self

    @classmethod
    def _from_kernel(
        cls,
        request: EuclideanConvexPolygonTriangulationRequest,
        *,
        status: Literal["CERTIFIED_OPTIMUM", "COMPARISON_UNRESOLVED"],
        diagonals: tuple[EuclideanDiagonal, ...] = (),
        triangles: tuple[PolygonTriangle, ...] = (),
        split_table: tuple[EuclideanTriangulationSplitEntry, ...] = (),
        optimum: EuclideanLengthExpression | None = None,
        unresolved_comparison: EuclideanComparisonUnresolved | None = None,
    ) -> Self:
        """Build a result after the admitted triangulation kernel established it."""

        return cls.model_construct(
            polygon=RationalPolygon2D(points=request.polygon.points),
            vertex_count=len(request.polygon.points),
            comparison_precision_bits=EUCLIDEAN_TRIANGULATION_COMPARISON_PRECISION_BITS,
            status=status,
            diagonals=diagonals,
            triangles=triangles,
            split_table=split_table,
            optimum=optimum,
            unresolved_comparison=unresolved_comparison,
        )


# ---------------------------------------------------------------------------
# Configuration-level operations
# ---------------------------------------------------------------------------


class GeneralPositionRequest(StrictModel):
    """Search a bounded point configuration for collinear triples and concyclic quadruples.

    Admission couples the combinatorial point count to exact-coordinate
    complexity rather than imposing an independent convenience cap.
    """

    points: tuple[RationalPoint2D, ...] = Field(
        min_length=3,
        max_length=MAX_CONFIGURATION_POINTS,
        description=(
            f"Bounded point configuration with 3..{MAX_CONFIGURATION_POINTS} points; "
            "each rational coordinate (numerator/denominator) is bounded to at most "
            f"{MAX_COORDINATE_DIGITS} digits (operation-specific limit, stricter than "
            f"CanonicalRational's {MAX_CANONICAL_RATIONAL_DIGITS}-digit global limit); "
            f"additionally C(n,4)*max_digits^2 <= "
            f"{_MAX_GENERAL_POSITION_DETERMINANT_WORK} bounds the exhaustive "
            "determinant work"
        ),
    )

    @model_validator(mode="after")
    def require_unique(self) -> Self:
        keys = tuple((p.x.num, p.x.den, p.y.num, p.y.den) for p in self.points)
        if len(keys) != len(set(keys)):
            raise _validation_error(
                "point_set_coordinates_unique", "point-set coordinates must be unique"
            )
        return self


class CollinearTripleWitness(StrictModel):
    indices: tuple[int, int, int]


class ConcyclicQuadrupleWitness(StrictModel):
    indices: tuple[int, int, int, int]


class GeneralPositionResult(StrictModel):
    """Complete search result for collinear triples and concyclic quadruples, bound to its source points."""

    points: tuple[RationalPoint2D, ...] = Field(
        min_length=3, max_length=MAX_CONFIGURATION_POINTS
    )
    num_points: int = Field(ge=0)
    has_collinear_triple: bool
    has_concyclic_quadruple: bool
    collinear_triples: tuple[CollinearTripleWitness, ...] = Field(default=())
    concyclic_quadruples: tuple[ConcyclicQuadrupleWitness, ...] = Field(default=())

    @model_validator(mode="after")
    def require_canonical(self) -> Self:
        _validate_configuration_points(self.points, self.num_points)
        _validate_general_position_witnesses(
            self.collinear_triples,
            self.concyclic_quadruples,
            self.has_collinear_triple,
            self.has_concyclic_quadruple,
            len(self.points),
        )
        _require_bounded_configuration(self.points)
        _require_general_position_work_bound(self.points)
        collinear, concyclic = position_dependencies(_points_to_fractions(self.points))
        if collinear != tuple(
            witness.indices for witness in self.collinear_triples
        ) or concyclic != tuple(
            witness.indices for witness in self.concyclic_quadruples
        ):
            raise _validation_error(
                "configuration_witness_mismatch",
                "witnesses must match the exact configuration",
            )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        points: tuple[RationalPoint2D, ...],
        collinear_triples: tuple[CollinearTripleWitness, ...],
        concyclic_quadruples: tuple[ConcyclicQuadrupleWitness, ...],
    ) -> Self:
        return cls.model_construct(
            points=points,
            num_points=len(points),
            has_collinear_triple=bool(collinear_triples),
            has_concyclic_quadruple=bool(concyclic_quadruples),
            collinear_triples=collinear_triples,
            concyclic_quadruples=concyclic_quadruples,
        )


class CircumradiusProfileRequest(StrictModel):
    """Compute circumradius data for every unordered triple in a point configuration."""

    points: tuple[RationalPoint2D, ...] = Field(
        min_length=3,
        max_length=MAX_CONFIGURATION_POINTS,
        description=(
            f"Bounded point configuration with 3..{MAX_CONFIGURATION_POINTS} points; "
            f"each rational coordinate is bounded to at most {MAX_COORDINATE_DIGITS} "
            "digits (operation-specific, stricter than CanonicalRational's "
            f"{MAX_CANONICAL_RATIONAL_DIGITS}-digit limit)."
        ),
    )

    @model_validator(mode="after")
    def require_unique(self) -> Self:
        keys = tuple((p.x.num, p.x.den, p.y.num, p.y.den) for p in self.points)
        if len(keys) != len(set(keys)):
            raise _validation_error(
                "point_set_coordinates_unique", "point-set coordinates must be unique"
            )
        return self


class CircumradiusTripleEntry(StrictModel):
    """One triple and its circumradius disposition."""

    indices: tuple[int, int, int]
    is_degenerate: bool
    radius_squared: CanonicalRational | None = None

    @model_validator(mode="after")
    def require_canonical(self) -> Self:
        idx = self.indices
        if len(idx) != 3 or len(set(idx)) != 3:
            raise _validation_error(
                "triple_indices_distinct_values",
                "triple indices must be 3 distinct values",
            )
        if idx != tuple(sorted(idx)):
            raise _validation_error(
                "triple_indices_sorted", "triple indices must be sorted"
            )
        if self.is_degenerate and self.radius_squared is not None:
            raise _validation_error(
                "degenerate_triple_a_radius", "degenerate triple cannot have a radius"
            )
        if not self.is_degenerate and self.radius_squared is None:
            raise _validation_error(
                "non_degenerate_triple_a_radius",
                "non-degenerate triple must have a radius",
            )
        return self


class CircumradiusProfileResult(StrictModel):
    """Complete circumradius profile for every unordered triple, bound to its source points."""

    points: tuple[RationalPoint2D, ...] = Field(
        min_length=3, max_length=MAX_CONFIGURATION_POINTS
    )
    num_points: int = Field(ge=0)
    entries: tuple[CircumradiusTripleEntry, ...] = Field(default=())

    @model_validator(mode="after")
    def require_canonical(self) -> Self:
        _validate_configuration_points(self.points, self.num_points)
        n = len(self.points)
        if len(self.entries) != n * (n - 1) * (n - 2) // 6:
            raise _validation_error(
                "entries_cover_c_n_triples", "entries must cover exactly C(n,3) triples"
            )
        _validate_circumradius_entries_basic(self.entries, n)
        _require_bounded_configuration(self.points)
        pts = _points_to_fractions(self.points)
        for entry in self.entries:
            request_checkpoint("during circumradius profile validation")
            i, j, k = entry.indices
            radius = entry.radius_squared
            claimed = radius.as_fraction() if radius is not None else None
            if claimed != circumradius_squared(pts[i], pts[j], pts[k]):
                raise _validation_error(
                    "circumradius_mismatch",
                    "circumradius entries must match the source geometry",
                )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        points: tuple[RationalPoint2D, ...],
        entries: tuple[CircumradiusTripleEntry, ...],
    ) -> Self:
        return cls.model_construct(
            points=points, num_points=len(points), entries=entries
        )


class SpannedCircleProfileRequest(StrictModel):
    """Compute the distinct circles determined by triples of rational points."""

    configuration: PointConfiguration = Field(
        description=(
            f"Canonical labelled point configuration. The operation admits "
            f"3..{MAX_CONFIGURATION_POINTS} distinct planar points. Each "
            f"coordinate numerator and denominator is at most {MAX_COORDINATE_DIGITS} "
            "digits after translating by a minimum-height origin (source points, "
            "the zero origin, or bounding-box centre). Collinearity work "
            f"C(n,3)*max_digits^2, circumcircle construction max_digits^2 for "
            "each non-collinear triple, and one incidence unit per "
            f"non-collinear triple together stay at most "
            f"{MAX_SPANNED_CIRCLE_WORK}. Restored circle centers and radii have "
            f"at most {MAX_CANONICAL_INTEGER_DIGITS} digits each, and their "
            f"aggregate digit count stays at most {MAX_SPANNED_CIRCLE_WORK}. "
            f"The result has at most C(n,3) circle "
            f"rows, globally at most {MAX_SPANNED_CIRCLES}."
        ),
    )


class SpannedCircleEntry(StrictModel):
    """One distinct triple-spanned circle and all source points on it."""

    circle: GeometryCircleResult
    point_indices: tuple[StrictInt, ...] = Field(
        min_length=3, max_length=MAX_CONFIGURATION_POINTS
    )

    @model_validator(mode="after")
    def require_canonical_indices(self) -> Self:
        if self.point_indices != tuple(sorted(set(self.point_indices))):
            raise _validation_error(
                "spanned_circle_point_indices_sorted_unique",
                "circle point indices must be sorted and distinct",
            )
        if self.circle.radius_squared.as_fraction() <= 0:
            raise _validation_error(
                "spanned_circle_radius_squared_positive",
                "a spanned circle must have positive radius squared",
            )
        return self


class SpannedCircleProfileResult(StrictModel):
    """Complete source-bound partition of all non-collinear triples by circle."""

    configuration: PointConfiguration
    num_points: int = Field(ge=3, le=MAX_CONFIGURATION_POINTS)
    circles: tuple[SpannedCircleEntry, ...] = Field(max_length=MAX_SPANNED_CIRCLES)

    @model_validator(mode="after")
    def require_canonical(self) -> Self:
        points = self.configuration.points
        keys = tuple(
            tuple((coord.num, coord.den) for coord in point.coordinates)
            for point in points
        )
        if len(keys) != len(set(keys)):
            raise _validation_error(
                "point_set_coordinates_unique", "point-set coordinates must be unique"
            )
        if any(len(point.coordinates) != 2 for point in points):
            raise _validation_error(
                "spanned_circle_requires_planar_points",
                "spanned-circle profiles require planar source points",
            )
        if self.num_points != len(points):
            raise _validation_error(
                "num_points_len_points", "num_points must equal len(points)"
            )
        n = len(points)
        triple_count = n * (n - 1) * (n - 2) // 6
        if len(self.circles) > triple_count:
            raise _validation_error(
                "spanned_circle_row_count",
                "circle rows cannot exceed the number of source triples",
            )
        seen_triples: set[tuple[int, ...]] = set()
        for circle in self.circles:
            if any(index < 0 or index >= n for index in circle.point_indices):
                raise _validation_error(
                    "spanned_circle_index_out_of_range",
                    "circle point index must refer to the source configuration",
                )
            for triple in combinations(circle.point_indices, 3):
                if triple in seen_triples:
                    raise _validation_error(
                        "spanned_circle_shared_triple",
                        "each source triple can belong to at most one spanned circle",
                    )
                seen_triples.add(triple)
        circle_keys = tuple(
            (
                circle.circle.center.x.as_fraction(),
                circle.circle.center.y.as_fraction(),
                circle.circle.radius_squared.as_fraction(),
            )
            for circle in self.circles
        )
        if len(circle_keys) != len(set(circle_keys)):
            raise _validation_error(
                "spanned_circle_duplicate", "spanned circles must be distinct"
            )
        if circle_keys != tuple(sorted(circle_keys)):
            raise _validation_error(
                "spanned_circle_order",
                "spanned circles must use canonical geometric order",
            )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        configuration: PointConfiguration,
        circles: tuple[SpannedCircleEntry, ...],
    ) -> Self:
        return cls.model_construct(
            configuration=configuration,
            num_points=len(configuration.points),
            circles=circles,
        )
