"""Tests for Euclidean geometry operations."""

import json
from fractions import Fraction
from itertools import product

import pytest

from jacobian._exact import CanonicalRational
from jacobian.canonical import format_canonical_integer
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.geometry._models import (
    CircumcircleRequest,
    ConvexPolygonTriangulationRequest,
    ConvexPolygonTriangulationResult,
    RationalPolygon2D,
    SimplePolygonPointRequest,
    WeightedPolygonDiagonal,
)
from jacobian.math.geometry._models import (
    RationalPoint2D as GeometryRationalPoint2D,
)
from jacobian.math.geometry._tools import circumcircle, classify_polygon_point
from jacobian.math.geometry._triangulation import minimum_weight_triangulation
from jacobian.math.geometry.euclidean._models import (
    AngleEqualityRequest,
    RationalPoint2D,
    SegmentRatioRequest,
    Triangle,
    TriangleSimilarityRequest,
)
from jacobian.math.geometry.euclidean._tools import (
    compute_angle_equality,
    compute_segment_ratio,
    compute_triangle_similarity,
)
from jacobian.math.geometry.euclidean.operations import (
    angles_equal,
    squared_segment_ratio,
    triangles_similar,
    verify_angle_equality,
    verify_triangle_similarity,
)
from jacobian.math.geometry.operations import (
    simple_polygon,
    verify_polygon_point_classification,
    verify_simple_polygon,
)


def _pt(x: int, y: int) -> RationalPoint2D:
    return RationalPoint2D(
        x=CanonicalRational(num=x, den=1),
        y=CanonicalRational(num=y, den=1),
    )


def _triangulation_request(
    *, polygon: object, diagonal_weights: object
) -> ConvexPolygonTriangulationRequest:
    """Parse raw wire fixtures at the same boundary as the public request."""

    return ConvexPolygonTriangulationRequest.model_validate_json(
        json.dumps({"polygon": polygon, "diagonal_weights": diagonal_weights})
    )


def test_euclidean_points_use_the_canonical_geometry_value() -> None:
    point = _pt(1, 2)

    assert RationalPoint2D is GeometryRationalPoint2D
    assert GeometryRationalPoint2D.model_validate(point) is point


def test_circumcircle_rejects_collinear_points_at_operation_boundary() -> None:
    request = CircumcircleRequest(first=_pt(0, 0), second=_pt(1, 1), third=_pt(2, 2))

    with pytest.raises(OperationDomainValidationError) as exc_info:
        circumcircle(request)

    assert exc_info.value.errors()[0]["type"] == (
        "geometry.circumcircle_requires_three_noncollinear_points"
    )


def test_circumcircle_handles_large_rational_coordinates_exactly() -> None:
    """SymPy's large-rational Segment2D projection must not leak a host error."""

    denominator = 10**30 - 1
    request = CircumcircleRequest(
        first=_pt(0, 0),
        second=GeometryRationalPoint2D(
            x=CanonicalRational(num=2, den=denominator),
            y=CanonicalRational(num=0, den=1),
        ),
        third=_pt(0, 2),
    )

    result = circumcircle(request)

    assert result.center.x.den == denominator
    assert result.center.y == CanonicalRational(num=1, den=1)
    assert result.radius_squared.den == denominator**2


def test_point_classification_rejects_non_simple_polygon_at_operation_boundary() -> (
    None
):
    request = SimplePolygonPointRequest(
        polygon=RationalPolygon2D(points=(_pt(0, 0), _pt(2, 2), _pt(0, 2), _pt(2, 0))),
        point=_pt(1, 1),
    )

    with pytest.raises(OperationDomainValidationError) as exc_info:
        classify_polygon_point(request)

    assert exc_info.value.errors()[0]["type"] == (
        "geometry.point_classification_requires_a_simple_polygon"
    )


def test_polygon_point_claim_round_trips_and_rejects_a_forged_source() -> None:
    result = classify_polygon_point(
        SimplePolygonPointRequest(
            polygon=RationalPolygon2D(
                points=(_pt(0, 0), _pt(2, 0), _pt(2, 2), _pt(0, 2))
            ),
            point=_pt(1, 1),
        )
    )
    assert verify_polygon_point_classification(
        type(result).model_validate_json(result.model_dump_json())
    )

    payload = result.model_dump(mode="json")
    payload["point"] = _pt(3, 3).model_dump(mode="json")
    assert not verify_polygon_point_classification(
        type(result).model_validate_json(json.dumps(payload))
    )


def test_simple_polygon_claim_round_trips_and_rejects_a_forged_decision() -> None:
    result = simple_polygon((_pt(0, 0), _pt(1, 0), _pt(1, 1), _pt(0, 1)))
    assert verify_simple_polygon(
        type(result).model_validate_json(result.model_dump_json())
    )

    payload = result.model_dump(mode="json")
    payload["polygon"] = [
        _pt(0, 0).model_dump(mode="json"),
        _pt(1, 1).model_dump(mode="json"),
        _pt(0, 1).model_dump(mode="json"),
        _pt(1, 0).model_dump(mode="json"),
    ]
    assert not verify_simple_polygon(
        type(result).model_validate_json(json.dumps(payload))
    )


class TestSegmentRatio:
    def test_equal_segments(self) -> None:
        req = SegmentRatioRequest(
            segment1=(_pt(0, 0), _pt(1, 0)),
            segment2=(_pt(0, 0), _pt(1, 0)),
        )
        result = compute_segment_ratio(req)
        assert result.as_fraction() == 1

    def test_double_length(self) -> None:
        req = SegmentRatioRequest(
            segment1=(_pt(0, 0), _pt(2, 0)),
            segment2=(_pt(0, 0), _pt(1, 0)),
        )
        result = compute_segment_ratio(req)
        assert result.as_fraction() == 4

    def test_rejects_zero_second_segment(self) -> None:
        request = SegmentRatioRequest(
            segment1=(_pt(0, 0), _pt(1, 0)),
            segment2=(_pt(0, 0), _pt(0, 0)),
        )
        with pytest.raises(OperationDomainValidationError) as caught:
            compute_segment_ratio(request)
        assert caught.value.errors()[0]["loc"] == ("segment2",)
        assert caught.value.errors()[0]["type"] == "geometry.second_segment_nonzero"

    def test_native_ratio_matches_wire_projection(self) -> None:
        first = (_pt(0, 0), _pt(2, 0))
        second = (_pt(0, 0), _pt(0, 1))

        assert squared_segment_ratio(first, second).as_fraction() == 4
        assert compute_segment_ratio(
            SegmentRatioRequest(segment1=first, segment2=second)
        ) == squared_segment_ratio(first, second)


class TestRationalWeightTriangulation:
    @staticmethod
    def _ring(*coordinates: tuple[int, int]) -> tuple[dict[str, dict[str, str]], ...]:
        return tuple(
            {"x": {"num": str(x), "den": "1"}, "y": {"num": str(y), "den": "1"}}
            for x, y in coordinates
        )

    def test_charges_a_selected_diagonal_once(self) -> None:
        request = _triangulation_request(
            polygon={
                "points": (
                    {"x": {"num": "0", "den": "1"}, "y": {"num": "0", "den": "1"}},
                    {"x": {"num": "1", "den": "1"}, "y": {"num": "0", "den": "1"}},
                    {"x": {"num": "1", "den": "1"}, "y": {"num": "1", "den": "1"}},
                    {"x": {"num": "0", "den": "1"}, "y": {"num": "1", "den": "1"}},
                )
            },
            diagonal_weights=(
                {"first": 0, "second": 2, "weight": {"num": "1", "den": "1"}},
                {"first": 1, "second": 3, "weight": {"num": "2", "den": "1"}},
            ),
        )

        result = minimum_weight_triangulation(request)

        assert result.optimum.as_fraction() == 1
        assert tuple((edge.first, edge.second) for edge in result.diagonals) == (
            (0, 2),
        )

    @staticmethod
    def _weights(
        pairs: tuple[tuple[int, int], ...],
        assignments: dict[tuple[int, int], tuple[str, str]],
    ) -> tuple[dict[str, object], ...]:
        return tuple(
            {
                "first": first,
                "second": second,
                "weight": {
                    "num": assignments.get((first, second), ("0", "1"))[0],
                    "den": assignments.get((first, second), ("0", "1"))[1],
                },
            }
            for first, second in pairs
        )

    _PENTAGON = ((0, 0), (1, 0), (2, 1), (1, 2), (0, 1))
    _HEXAGON = ((0, 0), (1, 0), (2, 1), (2, 2), (1, 2), (0, 1))
    _PENTAGON_DIAGONALS = ((0, 2), (0, 3), (1, 3), (1, 4), (2, 4))
    _HEXAGON_DIAGONALS = (
        (0, 2),
        (0, 3),
        (0, 4),
        (1, 3),
        (1, 4),
        (1, 5),
        (2, 4),
        (2, 5),
        (3, 5),
    )

    @pytest.mark.scale
    def test_boundary_ledger_overflow_is_rejected_at_request_validation(self) -> None:
        weights = self._weights(
            self._PENTAGON_DIAGONALS,
            {
                (0, 2): ("1", format_canonical_integer(10**20000 + 1)),
                (0, 3): ("1", format_canonical_integer(10**20000 + 3)),
                (1, 3): ("1", "1"),
            },
        )

        request = _triangulation_request(
            polygon={"points": self._ring(*self._PENTAGON)},
            diagonal_weights=weights,
        )
        with pytest.raises(OperationDomainValidationError):
            minimum_weight_triangulation(request)

    @pytest.mark.scale
    def test_single_large_weight_remains_admitted(self) -> None:
        denominator = 10**30000 + 3
        weights = self._weights(
            self._HEXAGON_DIAGONALS,
            {(0, 2): ("1", format_canonical_integer(denominator))},
        )

        request = _triangulation_request(
            polygon={"points": self._ring(*self._HEXAGON)},
            diagonal_weights=weights,
        )
        result = minimum_weight_triangulation(request)

        assert result.optimum.as_fraction() == 0
        entry = next(
            item for item in result.split_table if (item.start, item.end) == (0, 2)
        )
        assert entry.optimum.as_fraction() == Fraction(1, denominator)
        validated = ConvexPolygonTriangulationResult.model_validate_json(
            result.model_dump_json()
        )
        assert validated.optimum.as_fraction() == 0
        assert tuple(edge.weight for edge in validated.diagonals) == tuple(
            edge.weight for edge in result.diagonals
        )

    @pytest.mark.scale
    def test_crossing_large_weights_remain_admitted(self) -> None:
        # (0,2) and (1,3) cross, so no triangulation - and therefore no
        # split-table ledger sum - can contain both 20,001-digit
        # denominators; feasibility-aware admission must accept them.
        denominator = 10**20000 + 5
        weights = self._weights(
            self._PENTAGON_DIAGONALS,
            {
                (0, 2): ("1", format_canonical_integer(denominator)),
                (1, 3): ("1", format_canonical_integer(denominator)),
            },
        )

        request = _triangulation_request(
            polygon={"points": self._ring(*self._PENTAGON)},
            diagonal_weights=weights,
        )
        result = minimum_weight_triangulation(request)

        assert result.optimum.as_fraction() == 0
        entry = next(
            item for item in result.split_table if (item.start, item.end) == (0, 2)
        )
        assert entry.optimum.as_fraction() == Fraction(1, denominator)
        validated = ConvexPolygonTriangulationResult.model_validate_json(
            result.model_dump_json()
        )
        assert validated.optimum.as_fraction() == 0

    @pytest.mark.scale
    def test_shared_denominator_weights_stay_admitted_with_ledger_invariant(
        self,
    ) -> None:
        # Every non-hull diagonal carries the same 20,001-digit denominator,
        # so each retained ledger optimum is k/P with that same denominator -
        # shared factors cancel and height multiplication would over-reject.
        denominator = format_canonical_integer(10**20000 + 5)
        weights = self._weights(
            self._PENTAGON_DIAGONALS,
            dict.fromkeys(self._PENTAGON_DIAGONALS, ("1", denominator)),
        )

        request = _triangulation_request(
            polygon={"points": self._ring(*self._PENTAGON)},
            diagonal_weights=weights,
        )
        result = minimum_weight_triangulation(request)

        assert result.optimum.as_fraction() == Fraction(2, 10**20000 + 5)
        for entry in result.split_table:
            assert 10**20000 <= entry.optimum.den < 10**20001

    @pytest.mark.scale
    def test_noncrossing_large_weight_pair_is_still_rejected(self) -> None:
        # Distinct large denominators on the noncrossing pair ((0,2), (0,3))
        # are forced into one retained ledger sum by w(1,3)=1, so their
        # reduced product denominator genuinely exceeds the canonical cap.
        weights = self._weights(
            self._PENTAGON_DIAGONALS,
            {
                (0, 2): ("1", format_canonical_integer(10**20000 + 5)),
                (0, 3): ("1", format_canonical_integer(10**20000 + 7)),
                (1, 3): ("1", "1"),
            },
        )

        request = _triangulation_request(
            polygon={"points": self._ring(*self._PENTAGON)},
            diagonal_weights=weights,
        )
        with pytest.raises(OperationDomainValidationError):
            minimum_weight_triangulation(request)

    @pytest.mark.scale
    def test_boundary_height_pair_stays_admitted_with_ledger_invariant(self) -> None:
        small = 10**16383 + 1
        large = 10**16383 + 7
        huge = 10**100 + 9
        weights = self._weights(
            self._PENTAGON_DIAGONALS,
            {
                (0, 2): ("1", format_canonical_integer(small)),
                (0, 3): ("1", format_canonical_integer(large)),
                (1, 3): (format_canonical_integer(huge), "1"),
            },
        )

        request = _triangulation_request(
            polygon={"points": self._ring(*self._PENTAGON)},
            diagonal_weights=weights,
        )
        result = minimum_weight_triangulation(request)

        entry = next(
            item for item in result.split_table if (item.start, item.end) == (0, 3)
        )
        assert entry.optimum.as_fraction() == Fraction(1, small) + Fraction(1, large)
        assert entry.optimum.den < 10**32_768
        assert result.optimum.as_fraction() == 0

    @pytest.mark.scale
    def test_cap_crossing_forced_sum_is_rejected_at_request_validation(self) -> None:
        # w(1,3)=1 forces the (0,3) ledger optimum onto the sum of two
        # 16,385-digit denominators whose reduced product has 32,769 digits.
        weights = self._weights(
            self._PENTAGON_DIAGONALS,
            {
                (0, 2): ("1", format_canonical_integer(10**16384 + 1)),
                (0, 3): ("1", format_canonical_integer(10**16384 + 3)),
                (1, 3): ("1", "1"),
            },
        )

        request = _triangulation_request(
            polygon={"points": self._ring(*self._PENTAGON)},
            diagonal_weights=weights,
        )
        with pytest.raises(OperationDomainValidationError):
            minimum_weight_triangulation(request)

    @pytest.mark.scale
    def test_boundary_height_pair_stays_admitted_at_the_exact_cap(self) -> None:
        # The same forced shape one digit below the cap stays admitted: the
        # retained (0,3) optimum is the exact two-term sum, still representable.
        weights = self._weights(
            self._PENTAGON_DIAGONALS,
            {
                (0, 2): ("1", format_canonical_integer(10**16383 + 1)),
                (0, 3): ("1", format_canonical_integer(10**16384 + 3)),
                (1, 3): ("1", "1"),
            },
        )

        request = _triangulation_request(
            polygon={"points": self._ring(*self._PENTAGON)},
            diagonal_weights=weights,
        )
        result = minimum_weight_triangulation(request)

        entry = next(
            item for item in result.split_table if (item.start, item.end) == (0, 3)
        )
        assert entry.optimum.as_fraction() == Fraction(1, 10**16383 + 1) + Fraction(
            1, 10**16384 + 3
        )
        assert entry.optimum.den < 10**32_768

    _REVIEW_PENTAGON = ((0, 0), (2, 0), (3, 1), (2, 3), (0, 2))
    _REVIEW_PENTAGON_DIAGONALS = ((0, 2), (0, 3), (1, 3), (1, 4), (2, 4))

    @staticmethod
    def _mixed_extreme_weights(scale: int) -> tuple[dict[str, object], ...]:
        huge = format_canonical_integer(2 * scale)
        assignments = {
            (0, 2): (format_canonical_integer(scale), "1"),
            (0, 3): ("1", format_canonical_integer(scale + 3)),
            (1, 3): (huge, "1"),
            (1, 4): (huge, "1"),
            (2, 4): (huge, "1"),
        }
        return tuple(
            {
                "first": first,
                "second": second,
                "weight": {
                    "num": assignments[(first, second)][0],
                    "den": assignments[(first, second)][1],
                },
            }
            for first, second in TestRationalWeightTriangulation._REVIEW_PENTAGON_DIAGONALS
        )

    @pytest.mark.scale
    def test_complementary_region_coexistence_is_rejected_at_request_validation(
        self,
    ) -> None:
        # Regression: the complementary interval dropped its closing vertex,
        # so anchoring (0,2) hid the coexisting 20,001-digit denominator on
        # (0,3); admission accepted these weights and serializing the ledger
        # sum later raised inside CanonicalRational instead.
        request = _triangulation_request(
            polygon={"points": self._ring(*self._REVIEW_PENTAGON)},
            diagonal_weights=self._mixed_extreme_weights(10**20000),
        )
        with pytest.raises(OperationDomainValidationError):
            minimum_weight_triangulation(request)

    @pytest.mark.scale
    def test_complementary_region_coexistence_stays_admitted_below_the_cap(
        self,
    ) -> None:
        request = _triangulation_request(
            polygon={"points": self._ring(*self._REVIEW_PENTAGON)},
            diagonal_weights=self._mixed_extreme_weights(10**16000),
        )
        result = minimum_weight_triangulation(request)

        expected = Fraction(10**16000) + Fraction(1, 10**16000 + 3)
        assert result.optimum.as_fraction() == expected
        root = next(
            item for item in result.split_table if (item.start, item.end) == (0, 4)
        )
        assert root.optimum.as_fraction() == expected
        validated = ConvexPolygonTriangulationResult.model_validate_json(
            result.model_dump_json()
        )
        assert validated.optimum == result.optimum

    _UNIFORM_RING = tuple((index, index * index) for index in range(32))
    _UNIFORM_RING_DIAGONALS = tuple(
        (first, second)
        for first in range(32)
        for second in range(first + 1, 32)
        if second != first + 1 and (first, second) != (0, 31)
    )

    def _uniform_ring_weights(self, numerator: str) -> tuple[dict[str, object], ...]:
        return self._weights(
            self._UNIFORM_RING_DIAGONALS,
            dict.fromkeys(self._UNIFORM_RING_DIAGONALS, (numerator, "1")),
        )

    @pytest.mark.scale
    def test_uniform_ring_with_fitting_aggregate_stays_certified(self) -> None:
        # The same uniform ring with materially lighter weights keeps the
        # per-entry bound times the entry count inside the published budget,
        # so the request executes, certifies, round-trips, and its encoded
        # result fits the aggregate envelope admission predicted.
        weight = 10**4000
        request = _triangulation_request(
            polygon={"points": self._ring(*self._UNIFORM_RING)},
            diagonal_weights=self._uniform_ring_weights(
                format_canonical_integer(weight)
            ),
        )
        result = minimum_weight_triangulation(request)

        assert result.optimum.as_fraction() == 29 * weight
        validated = ConvexPolygonTriangulationResult.model_validate_json(
            result.model_dump_json()
        )
        assert validated.optimum == result.optimum

    @pytest.mark.scale
    def test_lone_heavy_weight_ring_aggregate_is_measured_exactly(self) -> None:
        # Regression: charging every retained state and echoed diagonal at
        # the largest component height estimated ~29.7 MB here, although
        # only the (0,2) ledger entry retains the 30,001-digit denominator,
        # the root selects zero-weight fan diagonals, and the canonical
        # result encodes to ~62 KB. Admission must sum the exact serialized
        # sizes from the recurrence values and reconstructed selected
        # weights instead, so this ring is admitted and its encoded result
        # stays inside the aggregate envelope.
        denominator = format_canonical_integer(10**30000 + 1)
        request = _triangulation_request(
            polygon={"points": self._ring(*self._UNIFORM_RING)},
            diagonal_weights=self._weights(
                self._UNIFORM_RING_DIAGONALS,
                {(0, 2): ("1", denominator)},
            ),
        )
        result = minimum_weight_triangulation(request)

        assert result.optimum.as_fraction() == 0
        assert len(result.split_table) == 465
        assert len(result.diagonals) == 29
        assert len(result.triangles) == 30
        assert all(edge.weight.as_fraction() == 0 for edge in result.diagonals)
        entry = next(
            item for item in result.split_table if (item.start, item.end) == (0, 2)
        )
        assert entry.optimum.as_fraction() == Fraction(1, 10**30000 + 1)
        validated = ConvexPolygonTriangulationResult.model_validate_json(
            result.model_dump_json()
        )
        assert validated.optimum == result.optimum


class TestAngleEquality:
    def test_right_angles(self) -> None:
        req = AngleEqualityRequest(
            vertex1=_pt(0, 0),
            ray1_a=_pt(1, 0),
            ray1_b=_pt(0, 1),
            vertex2=_pt(0, 0),
            ray2_a=_pt(0, 1),
            ray2_b=_pt(-1, 0),
        )
        result = compute_angle_equality(req)
        assert result.equal is True
        assert result.vertex1 == req.vertex1
        assert not hasattr(result, "request")
        decoded = type(result).model_validate_json(result.model_dump_json())
        assert verify_angle_equality(decoded)

        payload = result.model_dump(mode="json")
        payload["equal"] = False
        assert not verify_angle_equality(
            type(result).model_validate_json(json.dumps(payload))
        )

        payload = result.model_dump(mode="json")
        payload["ray2_b"] = _pt(1, 1).model_dump(mode="json")
        assert not verify_angle_equality(
            type(result).model_validate_json(json.dumps(payload))
        )

    def test_different_angles(self) -> None:
        req = AngleEqualityRequest(
            vertex1=_pt(0, 0),
            ray1_a=_pt(1, 0),
            ray1_b=_pt(0, 1),
            vertex2=_pt(0, 0),
            ray2_a=_pt(1, 0),
            ray2_b=_pt(1, 1),
        )
        result = compute_angle_equality(req)
        assert result.equal is False

    def test_supplementary_angles_are_not_equal(self) -> None:
        req = AngleEqualityRequest(
            vertex1=_pt(0, 0),
            ray1_a=_pt(1, 0),
            ray1_b=_pt(1, 1),
            vertex2=_pt(0, 0),
            ray2_a=_pt(1, 0),
            ray2_b=_pt(-1, -1),
        )
        result = compute_angle_equality(req)
        assert result.equal is False

    def test_rejects_zero_length_ray(self) -> None:
        request = AngleEqualityRequest(
            vertex1=_pt(0, 0),
            ray1_a=_pt(0, 0),
            ray1_b=_pt(0, 1),
            vertex2=_pt(0, 0),
            ray2_a=_pt(1, 0),
            ray2_b=_pt(0, 1),
        )
        with pytest.raises(OperationDomainValidationError) as caught:
            compute_angle_equality(request)
        assert caught.value.errors()[0]["loc"] == ("rays",)
        assert caught.value.errors()[0]["type"] == "geometry.angle_rays_nonzero"

    def test_native_predicate_matches_wire_projection(self) -> None:
        arguments = (
            _pt(0, 0),
            _pt(1, 0),
            _pt(0, 1),
            _pt(0, 0),
            _pt(0, 1),
            _pt(-1, 0),
        )
        assert angles_equal(*arguments) is True


class TestTriangleSimilarity:
    def test_collinear_claim_decodes_but_consumer_rejects(self) -> None:
        triangle = Triangle(a=_pt(0, 0), b=_pt(1, 1), c=_pt(2, 2))
        decoded = Triangle.model_validate_json(triangle.model_dump_json())
        with pytest.raises(OperationDomainValidationError) as caught:
            triangles_similar(decoded, decoded)
        assert caught.value.errors()[0]["type"] == "geometry.triangle_non_degenerate"

    def test_similar(self) -> None:
        req = TriangleSimilarityRequest(
            triangle1=Triangle(a=_pt(0, 0), b=_pt(1, 0), c=_pt(0, 1)),
            triangle2=Triangle(a=_pt(0, 0), b=_pt(2, 0), c=_pt(0, 2)),
        )
        result = compute_triangle_similarity(req)
        assert result.similar is True
        assert result.triangle1 == req.triangle1
        assert not hasattr(result, "request")
        decoded = type(result).model_validate_json(result.model_dump_json())
        assert verify_triangle_similarity(decoded)

        payload = result.model_dump(mode="json")
        payload["similar"] = False
        assert not verify_triangle_similarity(
            type(result).model_validate_json(json.dumps(payload))
        )

        payload = result.model_dump(mode="json")
        payload["triangle2"]["c"] = _pt(0, 3).model_dump(mode="json")
        assert not verify_triangle_similarity(
            type(result).model_validate_json(json.dumps(payload))
        )

    def test_not_similar(self) -> None:
        req = TriangleSimilarityRequest(
            triangle1=Triangle(a=_pt(0, 0), b=_pt(1, 0), c=_pt(0, 1)),
            triangle2=Triangle(a=_pt(0, 0), b=_pt(2, 0), c=_pt(0, 3)),
        )
        result = compute_triangle_similarity(req)
        assert result.similar is False

    def test_native_predicate_matches_wire_projection(self) -> None:
        first = Triangle(a=_pt(0, 0), b=_pt(1, 0), c=_pt(0, 1))
        second = Triangle(a=_pt(0, 0), b=_pt(3, 0), c=_pt(0, 3))

        assert triangles_similar(first, second) is True


def test_weighted_triangulation_rejects_positive_turn_self_intersection() -> None:
    points = ((0, 0), (3, 2), (-1, 2), (2, 0), (1, 4))
    request = ConvexPolygonTriangulationRequest(
        polygon=RationalPolygon2D(points=tuple(_pt(x, y) for x, y in points)),
        diagonal_weights=tuple(
            WeightedPolygonDiagonal(
                first=i, second=j, weight=CanonicalRational(num=1, den=1)
            )
            for i in range(5)
            for j in range(i + 1, 5)
            if j != i + 1 and (i, j) != (0, 4)
        ),
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        minimum_weight_triangulation(request)
    assert (
        exc_info.value.errors()[0]["type"]
        == "geometry.weighted_triangulation_requires_strict_ccw_convexity"
    )


def test_convex_hull_containment_order_and_area() -> None:
    from jacobian.math.geometry.operations import (
        convex_hull_points,
        orientation,
        signed_area,
    )

    square = (_pt(0, 0), _pt(2, 0), _pt(2, 2), _pt(0, 2))
    interior = _pt(1, 1)
    hull = convex_hull_points((*square, interior))
    hull_set = {(p.x.as_fraction(), p.y.as_fraction()) for p in hull.points}
    # Incidence: every hull vertex is a source point; the interior point is not.
    assert hull_set == {
        (Fraction(0), Fraction(0)),
        (Fraction(2), Fraction(0)),
        (Fraction(2), Fraction(2)),
        (Fraction(0), Fraction(2)),
    }
    assert (Fraction(1), Fraction(1)) not in hull_set
    # Order: hull is CCW starting at the lexicographic minimum, so its
    # signed area is positive and equals the square's area 4.
    assert hull.points[0] == _pt(0, 0)
    assert signed_area(hull.points).value.as_fraction() == Fraction(4)
    assert signed_area(square).value.as_fraction() == Fraction(4)
    assert orientation(_pt(0, 0), _pt(2, 0), _pt(2, 2)).orientation == 1
    # Euler consistency for polygon triangulation: a quadrilateral splits
    # into exactly n - 2 = 2 triangles.
    request = _triangulation_request(
        polygon={
            "points": tuple(
                {
                    "x": {"num": str(p.x.num), "den": "1"},
                    "y": {"num": str(p.y.num), "den": "1"},
                }
                for p in square
            )
        },
        diagonal_weights=(
            {"first": 0, "second": 2, "weight": {"num": "1", "den": "1"}},
            {"first": 1, "second": 3, "weight": {"num": "1", "den": "1"}},
        ),
    )
    result = minimum_weight_triangulation(request)
    assert len(result.triangles) == len(square) - 2
    assert result.optimum.as_fraction() == 1


@pytest.mark.parametrize(("dx", "dy"), [(2, -3), (0, 1), (1, 0)])
def test_collinear_hull_returns_ordered_extremes_for_every_input_order(
    dx: int, dy: int
) -> None:
    from jacobian.math.geometry.operations import convex_hull_points

    times = (Fraction(-3, 2), Fraction(0), Fraction(2, 3))
    points = {
        t: RationalPoint2D(
            x=CanonicalRational.from_fraction(Fraction(1, 3) + t * dx),
            y=CanonicalRational.from_fraction(Fraction(-1, 2) + t * dy),
        )
        for t in times
    }
    for size in range(4):
        for source in product(times, repeat=size):
            extremes = (
                () if not source else tuple(dict.fromkeys((min(source), max(source))))
            )
            assert convex_hull_points(tuple(points[t] for t in source)).points == tuple(
                points[t] for t in extremes
            )


def test_collinearity_orientation_and_duplicate_polygon_vertices() -> None:
    from jacobian.math.geometry.operations import (
        collinear,
        convex_hull_points,
        orientation,
        signed_area,
    )

    # Collinear triple: incidence holds, orientation vanishes, area vanishes.
    assert collinear(_pt(0, 0), _pt(1, 1), _pt(2, 2)).collinear is True
    assert collinear(_pt(0, 0), _pt(1, 0), _pt(0, 1)).collinear is False
    assert orientation(_pt(0, 0), _pt(1, 1), _pt(2, 2)).orientation == 0
    assert signed_area((_pt(0, 0), _pt(1, 1), _pt(2, 2))).value.as_fraction() == 0
    # Duplicate source points do not create duplicate hull vertices.
    doubled = convex_hull_points((_pt(0, 0), _pt(0, 0), _pt(2, 0), _pt(0, 2)))
    assert {(p.x.as_fraction(), p.y.as_fraction()) for p in doubled.points} == {
        (Fraction(0), Fraction(0)),
        (Fraction(2), Fraction(0)),
        (Fraction(0), Fraction(2)),
    }
    assert signed_area(doubled.points).value.as_fraction() == Fraction(2)
