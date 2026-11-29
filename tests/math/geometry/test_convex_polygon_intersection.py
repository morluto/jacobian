"""Tests for exact convex polygon intersection."""

from __future__ import annotations

import json
from fractions import Fraction
from itertools import product

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.geometry import (
    ConvexRationalPolygon,
    convex_polygon_intersection,
)
from jacobian.math.geometry._models import GeometryConvexHullResult, RationalPoint2D
from jacobian.math.geometry.operations import convex_hull_points


def _pt(x: str, y: str) -> RationalPoint2D:
    return RationalPoint2D(
        x=CanonicalRational(num=int(x), den=1),
        y=CanonicalRational(num=int(y), den=1),
    )


def _poly(pts: list[tuple[str, str]]) -> ConvexRationalPolygon:
    return ConvexRationalPolygon(vertices=tuple(_pt(x, y) for x, y in pts))


def test_box_intersections_have_exact_dimension_vertices_and_incidence() -> None:
    def box(x: int, y: int) -> ConvexRationalPolygon:
        return _poly(
            [(str(x + i), str(y + j)) for i, j in ((0, 0), (2, 0), (2, 2), (0, 2))]
        )

    a = box(0, 0)
    for dx, dy in product(range(-3, 4), repeat=2):
        b = box(dx, dy)
        lo, hi = max(0, dx), min(2, dx + 2)
        bot, top = max(0, dy), min(2, dy + 2)
        corners = (
            list(dict.fromkeys(((lo, bot), (hi, bot), (hi, top), (lo, top))))
            if lo <= hi and bot <= top
            else []
        )
        result = convex_polygon_intersection(a, b)
        assert (
            result.kind
            == {0: "EMPTY", 1: "POINT", 2: "SEGMENT", 4: "POLYGON"}[len(corners)]
        )
        vertices = (
            (result.point,)
            if result.point
            else (result.segment.start, result.segment.end)
            if result.segment
            else result.polygon.points
            if result.polygon
            else ()
        )
        assert [(p.x.as_fraction(), p.y.as_fraction()) for p in vertices] == [
            (Fraction(x), Fraction(y)) for x, y in corners
        ]
        expected = tuple(
            tuple(
                (ring, edge)
                for ring, (x0, y0) in enumerate(((0, 0), (dx, dy)))
                for edge, tight in enumerate(
                    (y == y0, x == x0 + 2, y == y0 + 2, x == x0)
                )
                if tight
            )
            for x, y in corners
        )
        assert result.vertex_active_edges == expected
        assert (
            type(result).model_validate_json(result.model_dump_json(), strict=True)
            == result
        )


def test_containment_reproduces_inner() -> None:
    large = _poly([("-10", "-10"), ("10", "-10"), ("0", "10")])
    small = _poly([("0", "0"), ("1", "0"), ("0", "1")])
    result = convex_polygon_intersection(large, small)
    assert result.kind == "POLYGON"
    assert result.polygon is not None
    pts = [(p.x.num, p.y.num) for p in result.polygon.points]
    # Should be exactly small polygon canonicalized
    assert set(pts) == {(0, 0), (1, 0), (0, 1)}


def test_sloping_edge_cuts_at_exact_rational_coordinates() -> None:
    triangle = _poly([("0", "0"), ("3", "0"), ("0", "2")])
    box = _poly([("1", "-1"), ("4", "-1"), ("4", "3"), ("1", "3")])
    result = convex_polygon_intersection(triangle, box)
    assert result.polygon is not None
    assert [(p.x.as_fraction(), p.y.as_fraction()) for p in result.polygon.points] == [
        (Fraction(1), Fraction(0)),
        (Fraction(3), Fraction(0)),
        (Fraction(1), Fraction(4, 3)),
    ]


def test_output_bound_counts_actual_vertices() -> None:
    def circle(parameters: range) -> ConvexRationalPolygon:
        # Rational parametrization of the unit circle, in increasing angle.
        return ConvexRationalPolygon(
            vertices=tuple(
                RationalPoint2D(
                    x=CanonicalRational.from_fraction(Fraction(1 - t * t, 1 + t * t)),
                    y=CanonicalRational.from_fraction(Fraction(2 * t, 1 + t * t)),
                )
                for t in parameters
            )
        )

    a = circle(range(128))
    result = convex_polygon_intersection(a, a)
    assert result.polygon is not None
    assert set(result.polygon.points) == set(a.vertices)
    with pytest.raises(OperationDomainValidationError, match="intersection has 130"):
        convex_polygon_intersection(circle(range(0, 130, 2)), circle(range(1, 131, 2)))


def test_rejects_non_convex_or_collinear() -> None:
    # Collinear consecutive triple
    polygon = ConvexRationalPolygon(
        vertices=(_pt("0", "0"), _pt("1", "0"), _pt("2", "0"), _pt("1", "1"))
    )
    with pytest.raises(OperationDomainValidationError, match="strictly CCW"):
        convex_polygon_intersection(polygon, polygon)


def test_rejects_self_intersecting_left_turn_ring() -> None:
    polygon = _poly([("0", "3"), ("-2", "-3"), ("3", "1"), ("-3", "1"), ("2", "-3")])
    with pytest.raises(OperationDomainValidationError) as exc_info:
        convex_polygon_intersection(polygon, polygon)
    assert exc_info.value.errors()[0]["type"] == "geometry.convex_polygon.not_convex"


def test_rejects_clockwise_polygon() -> None:
    # Not CCW (clockwise)
    polygon = ConvexRationalPolygon(
        vertices=(_pt("0", "0"), _pt("0", "2"), _pt("2", "2"), _pt("2", "0"))
    )
    with pytest.raises(OperationDomainValidationError, match="strictly CCW"):
        convex_polygon_intersection(polygon, polygon)


def test_decoded_provenance_requires_all_tight_source_edges() -> None:
    a = _poly([("0", "0"), ("2", "0"), ("2", "2"), ("0", "2")])
    result = convex_polygon_intersection(a, a)
    payload = json.loads(result.model_dump_json())
    for incorrect in ([[0, 0], [1, 3]], [[0, 0], [0, 1], [1, 0], [1, 3]]):
        payload["vertex_active_edges"][0] = incorrect
        with pytest.raises(ValidationError, match="tight source edges"):
            type(result).model_validate_json(json.dumps(payload))


def test_authored_intersection_must_cover_the_whole_common_face() -> None:
    square = _poly([("0", "0"), ("2", "0"), ("2", "2"), ("0", "2")])
    full = convex_polygon_intersection(square, square)
    payload = json.loads(full.model_dump_json())
    false_empty = payload | {
        "kind": "EMPTY",
        "polygon": None,
        "vertex_active_edges": [],
    }
    false_corner = payload | {
        "kind": "POINT",
        "polygon": None,
        "point": payload["polygon"]["points"][0],
        "vertex_active_edges": payload["vertex_active_edges"][:1],
    }
    triangle = dict(
        payload,
        polygon={"points": payload["polygon"]["points"][:3]},
        vertex_active_edges=payload["vertex_active_edges"][:3],
    )
    outside = false_corner | {
        "polygon_b": _poly([("3", "0"), ("5", "0"), ("3", "2")]).model_dump(
            mode="json"
        ),
        "vertex_active_edges": [[[0, 0], [0, 3]]],
    }
    for forged in (false_empty, false_corner, triangle, outside):
        with pytest.raises(ValidationError):
            type(full).model_validate_json(json.dumps(forged))


def test_serialized_hull_claim_is_checked_by_intersection_consumer() -> None:
    claimed = GeometryConvexHullResult(
        points=tuple(
            _pt(x, y)
            for x, y in [("0", "0"), ("2", "0"), ("1", "1"), ("2", "2"), ("0", "2")]
        )
    )
    decoded = GeometryConvexHullResult.model_validate_json(claimed.model_dump_json())
    polygon = ConvexRationalPolygon.from_convex_hull(decoded)
    square = _poly([("0", "0"), ("3", "0"), ("3", "3"), ("0", "3")])
    with pytest.raises(OperationDomainValidationError, match="strictly CCW and convex"):
        convex_polygon_intersection(polygon, square)


def test_empty_planar_hull_retains_canonical_carrier() -> None:
    hull = convex_hull_points(())
    assert hull.points == ()
    decoded = GeometryConvexHullResult.model_validate_json(hull.model_dump_json())
    assert decoded == hull
    # The explicit conversion has a narrower polygon applicability domain.
    with pytest.raises(ValidationError) as exc_info:
        ConvexRationalPolygon.from_convex_hull(decoded)
    assert exc_info.value.errors()[0]["type"] == "too_short"
