"""Tests for configuration-level geometry operations (#2107, #2106)."""

import json
import time
from fractions import Fraction
from itertools import permutations

import pytest
from pydantic import ValidationError

from jacobian._exact import MAX_CANONICAL_INTEGER_DIGITS, CanonicalRational
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.geometry import operations as operations_module
from jacobian.math.geometry._models import (
    MAX_SPANNED_CIRCLE_WORK,
    MAX_SPANNED_CIRCLES,
    CircumradiusProfileRequest,
    GeneralPositionRequest,
    GeometryCircleResult,
    PointQuadrupleRequest,
    PointTripleRequest,
    RationalPoint2D,
    SpannedCircleEntry,
    SpannedCircleProfileRequest,
    SpannedCircleProfileResult,
)
from jacobian.math.geometry._tools import (
    circumradius_profile,
    collinear,
    concyclic,
    general_position_search,
    spanned_circle_profile,
)
from jacobian.math.geometry.exact._models import (
    LabelledRationalPoint,
    PointConfiguration,
)
from jacobian.math.geometry.operations import (
    spanned_circle_profile as native_spanned_circle_profile,
)
from jacobian.math.geometry.operations import (
    verify_collinearity,
    verify_concyclicity,
)


def _point(x: str, y: str) -> RationalPoint2D:
    return RationalPoint2D(
        x=CanonicalRational.from_fraction(Fraction(x)),
        y=CanonicalRational.from_fraction(Fraction(y)),
    )


def _configuration(*points: RationalPoint2D) -> PointConfiguration:
    return PointConfiguration(
        points=tuple(
            LabelledRationalPoint(
                label=f"p{index}",
                coordinates=(point.x, point.y),
            )
            for index, point in enumerate(points)
        )
    )


class TestGeneralPosition:
    def test_square_concyclic(self) -> None:
        """Four vertices of a square are concyclic."""
        points = [
            _point("0", "0"),
            _point("1", "0"),
            _point("1", "1"),
            _point("0", "1"),
        ]
        result = general_position_search(GeneralPositionRequest(points=tuple(points)))
        assert result.num_points == 4
        assert not result.has_collinear_triple
        assert result.has_concyclic_quadruple
        assert len(result.concyclic_quadruples) == 1
        assert result.concyclic_quadruples[0].indices == (0, 1, 2, 3)
        assert type(result).model_validate_json(result.model_dump_json()) == result

    def test_collinear_triple(self) -> None:
        """Three points on the x-axis are collinear."""
        points = [
            _point("0", "0"),
            _point("1", "0"),
            _point("2", "0"),
            _point("0", "1"),
        ]
        result = general_position_search(GeneralPositionRequest(points=tuple(points)))
        assert result.has_collinear_triple
        assert not result.has_concyclic_quadruple
        assert len(result.collinear_triples) == 1
        assert result.collinear_triples[0].indices == (0, 1, 2)

    def test_general_position(self) -> None:
        """Four points in general position."""
        points = [
            _point("-1", "0"),
            _point("1", "0"),
            _point("0", "2"),
            _point("0", "-2"),
        ]
        result = general_position_search(GeneralPositionRequest(points=tuple(points)))
        assert not result.has_collinear_triple
        assert not result.has_concyclic_quadruple

    def test_triangle_only(self) -> None:
        """A triangle has no collinear triple and no quadruple."""
        points = [_point("0", "0"), _point("1", "0"), _point("0", "1")]
        result = general_position_search(GeneralPositionRequest(points=tuple(points)))
        assert not result.has_collinear_triple
        assert not result.has_concyclic_quadruple


@pytest.mark.parametrize("model", [GeneralPositionRequest, CircumradiusProfileRequest])
def test_point_request_uniqueness_is_independent_of_order(
    model: type[GeneralPositionRequest] | type[CircumradiusProfileRequest],
) -> None:
    points = (_point("1/3", "2"), _point("1/3", "-1"), _point("-5", "2"))
    for order in permutations(points):
        assert model(points=order).points == order
        for index in range(len(order)):
            repeated = list(order)
            repeated[index] = order[(index + 1) % len(order)]
            with pytest.raises(ValidationError) as exc:
                model(points=tuple(repeated))
            assert (
                exc.value.errors()[0]["type"] == "geometry.point_set_coordinates_unique"
            )


def test_point_predicate_claims_round_trip_and_reject_forged_sources() -> None:
    first = _point("0", "0")
    second = _point("1", "0")
    third = _point("2", "0")
    collinear_claim = collinear(
        PointTripleRequest(first=first, second=second, third=third)
    )
    assert verify_collinearity(
        type(collinear_claim).model_validate_json(collinear_claim.model_dump_json())
    )

    payload = collinear_claim.model_dump(mode="json")
    payload["third"] = _point("0", "1").model_dump(mode="json")
    assert not verify_collinearity(
        type(collinear_claim).model_validate_json(json.dumps(payload))
    )

    concyclic_claim = concyclic(
        PointQuadrupleRequest(
            first=_point("1", "0"),
            second=_point("0", "1"),
            third=_point("-1", "0"),
            fourth=_point("0", "-1"),
        )
    )
    assert verify_concyclicity(
        type(concyclic_claim).model_validate_json(concyclic_claim.model_dump_json())
    )


class TestCircumradiusProfile:
    def test_triangle(self) -> None:
        """A single triangle has one circumradius entry."""
        points = [_point("0", "0"), _point("1", "0"), _point("0", "1")]
        result = circumradius_profile(CircumradiusProfileRequest(points=tuple(points)))
        assert result.num_points == 3
        assert len(result.entries) == 1
        assert not result.entries[0].is_degenerate
        assert result.entries[0].radius_squared == CanonicalRational(num=1, den=2)
        assert result.entries[0].indices == (0, 1, 2)
        assert type(result).model_validate_json(result.model_dump_json()) == result

    def test_collinear_triple_degenerate(self) -> None:
        """Collinear triple is marked as degenerate."""
        points = [
            _point("0", "0"),
            _point("1", "0"),
            _point("2", "0"),
        ]
        result = circumradius_profile(CircumradiusProfileRequest(points=tuple(points)))
        assert len(result.entries) == 1
        assert result.entries[0].is_degenerate
        assert result.entries[0].radius_squared is None

    def test_four_points(self) -> None:
        """Four points have C(4,3) = 4 triples."""
        points = [
            _point("0", "0"),
            _point("1", "0"),
            _point("0", "1"),
            _point("1", "1"),
        ]
        result = circumradius_profile(CircumradiusProfileRequest(points=tuple(points)))
        assert result.num_points == 4
        assert len(result.entries) == 4
        for entry in result.entries:
            assert not entry.is_degenerate

    def test_equal_circumradius(self) -> None:
        """All four triangles of a unit square have equal circumradius."""
        points = [
            _point("0", "0"),
            _point("1", "0"),
            _point("1", "1"),
            _point("0", "1"),
        ]
        result = circumradius_profile(CircumradiusProfileRequest(points=tuple(points)))
        radii = set()
        for entry in result.entries:
            if not entry.is_degenerate and entry.radius_squared:
                radii.add((entry.radius_squared.num, entry.radius_squared.den))
        assert len(radii) == 1


class TestAdmissionBounds:
    def test_circumradius_accepts_large_coordinates_when_work_fits(self) -> None:
        points = tuple(
            _point(str(10**63 + 4 * i + 1), str(10**63 + 4 * i + 3)) for i in range(32)
        )
        request = CircumradiusProfileRequest(points=points)
        result = circumradius_profile(request)
        assert len(result.entries) == 4_960

    def test_circumradius_accepts_config_within_output_budget(self) -> None:
        """A moderate configuration still runs end to end."""
        points = tuple(_point(f"{i}", f"{i * i}") for i in range(12))
        result = circumradius_profile(CircumradiusProfileRequest(points=points))
        assert result.num_points == 12
        assert len(result.entries) == 220

    def test_general_position_rejects_work_bound_violation(self) -> None:
        """32 points x 255-digit coordinates exceed the exhaustive work bound."""
        big = 10**254 + 1
        points = tuple(_point(str(big + i), str(big + 2 * i)) for i in range(32))
        request = GeneralPositionRequest(points=points)
        with pytest.raises(OperationDomainValidationError) as exc_info:
            general_position_search(request)
        assert (
            exc_info.value.errors()[0]["type"]
            == "geometry.general_position_search_n_points_max"
        )

    def test_general_position_rejects_quartic_point_growth(self) -> None:
        """32 points x 32 digits pass n*digits=1024 but C(32,4)*digits^2 is
        about 36M; the combinatorial count must gate admission instead."""
        points = tuple(_point(str(10**31 + i), str(10**31 + 2 * i)) for i in range(32))
        request = GeneralPositionRequest(points=points)
        with pytest.raises(OperationDomainValidationError) as exc_info:
            general_position_search(request)
        assert (
            exc_info.value.errors()[0]["type"]
            == "geometry.general_position_search_n_points_max"
        )

    def test_general_position_accepts_moderate_configurations(self) -> None:
        """Shapes within the C(n,4)*digits^2 budget still run end to end."""
        points = tuple(_point(str(i), str(i * i + 1)) for i in range(16))
        result = general_position_search(GeneralPositionRequest(points=points))
        assert result.num_points == 16

    def test_general_position_accepts_small_high_digit_config(self) -> None:
        """Few points may still carry large coordinates (1 * 256^2 units)."""
        big = 10**254 + 1
        points = (
            _point("0", "0"),
            _point(str(big), "0"),
            _point("0", str(big)),
            _point(str(big), str(big)),
        )
        result = general_position_search(GeneralPositionRequest(points=points))
        assert result.has_concyclic_quadruple
        assert not result.has_collinear_triple


class TestSpannedCircleProfile:
    def test_square_merges_all_triples_and_round_trips(self) -> None:
        points = [
            _point("0", "0"),
            _point("1", "0"),
            _point("1", "1"),
            _point("0", "1"),
        ]
        result = spanned_circle_profile(
            SpannedCircleProfileRequest(configuration=_configuration(*points))
        )
        assert len(result.circles) == 1
        circle = result.circles[0]
        assert isinstance(circle.circle, GeometryCircleResult)
        assert circle.circle.center == _point("1/2", "1/2")
        assert circle.circle.radius_squared == CanonicalRational(num=1, den=2)
        assert circle.point_indices == (0, 1, 2, 3)
        assert type(result).model_validate_json(result.model_dump_json()) == result

    def test_collinear_triples_are_omitted_and_distinct_circles_remain_distinct(
        self,
    ) -> None:
        points = [
            _point("0", "0"),
            _point("1", "0"),
            _point("2", "0"),
            _point("0", "1"),
            _point("0", "2"),
        ]
        result = spanned_circle_profile(
            SpannedCircleProfileRequest(configuration=_configuration(*points))
        )
        assert len(result.circles) == 5
        assert all(len(circle.point_indices) >= 3 for circle in result.circles)
        assert len({tuple(circle.point_indices) for circle in result.circles}) == 5

    def test_reorders_geometry_rows_but_preserves_exact_circle_values(self) -> None:
        points = [
            _point("0", "0"),
            _point("1", "0"),
            _point("0", "1"),
            _point("1", "1"),
        ]
        reordered = [points[2], points[0], points[3], points[1]]
        first = spanned_circle_profile(
            SpannedCircleProfileRequest(configuration=_configuration(*points))
        )
        second = spanned_circle_profile(
            SpannedCircleProfileRequest(configuration=_configuration(*reordered))
        )
        assert [(c.circle.center, c.circle.radius_squared) for c in first.circles] == [
            (c.circle.center, c.circle.radius_squared) for c in second.circles
        ]
        assert second.circles[0].point_indices == (0, 1, 2, 3)

    def test_cocircular_configuration_charges_incidence_once(self) -> None:
        points = tuple(
            RationalPoint2D(
                x=CanonicalRational.from_fraction(Fraction(1 - t * t, 1 + t * t)),
                y=CanonicalRational.from_fraction(Fraction(2 * t, 1 + t * t)),
            )
            for t in range(1, 33)
        )
        result = spanned_circle_profile(
            SpannedCircleProfileRequest(configuration=_configuration(*points))
        )
        assert len(result.circles) == 1
        assert len(result.circles[0].point_indices) == 32

    def test_collinear_configuration_is_admitted_without_incidence_work(self) -> None:
        points = tuple(_point(str(index), str(1000 + index)) for index in range(32))
        result = spanned_circle_profile(
            SpannedCircleProfileRequest(configuration=_configuration(*points))
        )
        assert result.circles == ()

    def test_collinear_reciprocals_are_admitted_independent_of_source_order(
        self,
    ) -> None:
        denominators: list[int] = []
        candidate = 10**10 + 19
        while len(denominators) < 31:
            limit = int(candidate**0.5)
            if all(candidate % prime for prime in range(3, limit + 1, 2)):
                denominators.append(candidate)
            candidate += 2
        origin_first = (
            _point("0", "0"),
            *(_point(f"1/{denominator}", "0") for denominator in denominators),
        )
        reciprocal_first = (
            _point(f"1/{denominators[0]}", "0"),
            _point("0", "0"),
            *(_point(f"1/{denominator}", "0") for denominator in denominators[1:]),
        )
        for points in (origin_first, reciprocal_first):
            result = spanned_circle_profile(
                SpannedCircleProfileRequest(configuration=_configuration(*points))
            )
            assert result.circles == ()

    def test_zero_origin_admits_collinear_reciprocals(self) -> None:
        denominators: list[int] = []
        candidate = 10**10 + 19
        while len(denominators) < 32:
            limit = int(candidate**0.5)
            if all(candidate % prime for prime in range(3, limit + 1, 2)):
                denominators.append(candidate)
            candidate += 2
        points = tuple(_point(f"1/{denominator}", "0") for denominator in denominators)
        result = spanned_circle_profile(
            SpannedCircleProfileRequest(configuration=_configuration(*points))
        )
        assert result.circles == ()

    def test_bounding_box_origin_admits_two_clusters(self) -> None:
        points = tuple(
            _point(str(3 * index), str((7 * index * index + 11 * index) % 97))
            for index in range(16)
        ) + tuple(
            _point(
                str(1998 - 4 * index),
                str(1998 - ((13 * index * index + 5 * index) % 89)),
            )
            for index in range(16)
        )
        result = spanned_circle_profile(
            SpannedCircleProfileRequest(configuration=_configuration(*points))
        )
        assert len(result.circles) > 1

    def test_translated_large_origin_is_admitted_after_shift(self) -> None:
        shift = 10**256
        points = (
            _point(str(shift), str(shift)),
            _point(str(shift + 1), str(shift)),
            _point(str(shift), str(shift + 1)),
        )
        result = spanned_circle_profile(
            SpannedCircleProfileRequest(configuration=_configuration(*points))
        )
        assert len(result.circles) == 1
        assert result.circles[0].point_indices == (0, 1, 2)
        center = result.circles[0].circle.center
        expected = CanonicalRational.from_fraction(Fraction(shift) + Fraction(1, 2))
        assert center.x == expected
        assert center.y == expected

    def test_result_rejects_nonplanar_configuration(self) -> None:
        points = tuple(
            LabelledRationalPoint(
                label=f"p{index}",
                coordinates=(
                    CanonicalRational(num=index, den=1),
                    CanonicalRational(num=0, den=1),
                    CanonicalRational(num=1, den=1),
                ),
            )
            for index in range(3)
        )
        with pytest.raises(ValidationError) as exc_info:
            SpannedCircleProfileResult(
                configuration=PointConfiguration(points=points),
                num_points=3,
                circles=(),
            )
        assert (
            exc_info.value.errors()[0]["type"]
            == "geometry.spanned_circle_requires_planar_points"
        )

    def test_translated_parabola_is_admitted_like_the_origin_frame(self) -> None:
        points = tuple(
            _point(str(index), str(1000 + index * index)) for index in range(32)
        )
        result = spanned_circle_profile(
            SpannedCircleProfileRequest(configuration=_configuration(*points))
        )
        assert result.configuration == _configuration(*points)
        assert result.circles

    def test_non_collinear_work_ceiling_is_a_resource_admission(self) -> None:
        """A genuinely over-budget source is still refused.

        The ceiling is now reached through collinearity and circle construction
        alone, because incidences are derived from the generated triples instead
        of rescanned per circle. Wide coordinates raise `digit_work` enough to
        exceed it with a full-size source.
        """

        wide = 10**20
        points = tuple(
            _point(str(index * wide), str(index * index * wide)) for index in range(32)
        )
        with pytest.raises(OperationResourceAdmissionError, match="2000000"):
            spanned_circle_profile(
                SpannedCircleProfileRequest(configuration=_configuration(*points))
            )

    def test_result_rejects_more_circles_than_source_triples(self) -> None:
        points = (_point("0", "0"), _point("1", "0"), _point("0", "1"))
        first = GeometryCircleResult(
            center=_point("1/2", "1/2"),
            radius_squared=CanonicalRational(num=1, den=2),
        )
        second = GeometryCircleResult(
            center=_point("2", "2"),
            radius_squared=CanonicalRational(num=8, den=1),
        )
        with pytest.raises(ValidationError) as exc_info:
            SpannedCircleProfileResult(
                configuration=_configuration(*points),
                num_points=3,
                circles=(
                    SpannedCircleEntry(circle=first, point_indices=(0, 1, 2)),
                    SpannedCircleEntry(circle=second, point_indices=(0, 1, 2)),
                ),
            )
        assert exc_info.value.errors()[0]["type"] == "geometry.spanned_circle_row_count"

    def test_result_rejects_circles_sharing_a_source_triple(self) -> None:
        points = (
            _point("0", "0"),
            _point("1", "0"),
            _point("0", "1"),
            _point("1", "1"),
        )
        first = GeometryCircleResult(
            center=_point("1/2", "1/2"),
            radius_squared=CanonicalRational(num=1, den=2),
        )
        second = GeometryCircleResult(
            center=_point("2", "2"),
            radius_squared=CanonicalRational(num=8, den=1),
        )
        with pytest.raises(ValidationError) as exc_info:
            SpannedCircleProfileResult(
                configuration=_configuration(*points),
                num_points=4,
                circles=(
                    SpannedCircleEntry(circle=first, point_indices=(0, 1, 2)),
                    SpannedCircleEntry(circle=second, point_indices=(0, 1, 2)),
                ),
            )
        assert (
            exc_info.value.errors()[0]["type"]
            == "geometry.spanned_circle_shared_triple"
        )

    def test_result_rejects_nonplanar_source_points(self) -> None:
        zero = CanonicalRational(num=0, den=1)
        one = CanonicalRational(num=1, den=1)
        configuration = PointConfiguration(
            points=(
                LabelledRationalPoint(label="a", coordinates=(zero, zero, zero)),
                LabelledRationalPoint(label="b", coordinates=(one, zero, zero)),
                LabelledRationalPoint(label="c", coordinates=(zero, one, zero)),
            )
        )
        with pytest.raises(ValidationError) as exc_info:
            SpannedCircleProfileResult(
                configuration=configuration,
                num_points=3,
                circles=(),
            )
        assert (
            exc_info.value.errors()[0]["type"]
            == "geometry.spanned_circle_requires_planar_points"
        )

    def test_translated_back_output_counts_numerator_and_denominator(self) -> None:
        origin_num = 10**30_000 + 17
        origin_den = 10**30_000 + 19
        points = tuple(
            RationalPoint2D(
                x=CanonicalRational(
                    num=origin_num + index * origin_den, den=origin_den
                ),
                y=CanonicalRational(
                    num=origin_num + (index * index) * origin_den, den=origin_den
                ),
            )
            for index in range(6)
        )
        with pytest.raises(OperationResourceAdmissionError) as error:
            spanned_circle_profile(
                SpannedCircleProfileRequest(configuration=_configuration(*points))
            )
        assert error.value.errors()[0]["type"] == (
            "geometry.spanned_circle_result_digit_bound"
        )
        assert "aggregate" in error.value.errors()[0]["msg"]

    def test_aggregate_overflow_is_rejected_inside_the_restoration_loop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The aggregate check raises as soon as it is crossed.

        If the threshold is tested only after the loop, a shifted family whose
        aggregate budget is exceeded by its first rows still restores and
        formats every remaining circle. Making one circle's serialized width
        already exceed the envelope pins the early exit: exactly the three
        widths of the first circle are measured before the rejection.
        """

        points = (
            _point("0", "0"),
            _point("1", "0"),
            _point("0", "1"),
            _point("1", "1"),
            _point("2", "1"),
        )
        calls = {"count": 0}

        def oversized(value: Fraction) -> int:
            calls["count"] += 1
            return MAX_SPANNED_CIRCLE_WORK

        monkeypatch.setattr(operations_module, "_fraction_serialized_digits", oversized)
        with pytest.raises(OperationResourceAdmissionError) as error:
            spanned_circle_profile(
                SpannedCircleProfileRequest(configuration=_configuration(*points))
            )
        assert error.value.errors()[0]["type"] == (
            "geometry.spanned_circle_result_digit_bound"
        )
        assert calls["count"] == 3

    def test_translated_back_centers_are_admitted_before_wiring(self) -> None:
        shift = CanonicalRational(num=6 * 10**32767, den=1)
        points = (
            RationalPoint2D(x=shift, y=shift),
            RationalPoint2D(x=CanonicalRational(num=6 * 10**32767 + 1, den=1), y=shift),
            RationalPoint2D(x=shift, y=CanonicalRational(num=6 * 10**32767 + 1, den=1)),
        )
        with pytest.raises(OperationResourceAdmissionError) as exc_info:
            spanned_circle_profile(
                SpannedCircleProfileRequest(configuration=_configuration(*points))
            )
        assert (
            exc_info.value.errors()[0]["type"]
            == "geometry.spanned_circle_result_digit_bound"
        )

    def test_translated_coordinate_error_uses_request_path(self) -> None:
        points = (
            _point("0", "0"),
            _point(str(10**257), "0"),
            _point("0", "1"),
        )
        with pytest.raises(OperationDomainValidationError) as error:
            native_spanned_circle_profile(_configuration(*points))
        assert error.value.errors()[0]["loc"] == (
            "configuration",
            "points",
            0,
            "coordinates",
            0,
        )

    def test_native_rejects_malformed_configuration_without_index_errors(self) -> None:
        planar = LabelledRationalPoint(
            label="a",
            coordinates=(
                CanonicalRational(num=0, den=1),
                CanonicalRational(num=0, den=1),
            ),
        )
        short = LabelledRationalPoint.model_construct(
            label="b",
            coordinates=(CanonicalRational(num=1, den=1),),
        )
        third = LabelledRationalPoint(
            label="c",
            coordinates=(
                CanonicalRational(num=0, den=1),
                CanonicalRational(num=1, den=1),
            ),
        )
        forged = PointConfiguration.model_construct(points=(planar, short, third))
        with pytest.raises(OperationDomainValidationError):
            native_spanned_circle_profile(forged)
        with pytest.raises(OperationDomainValidationError):
            native_spanned_circle_profile(object())  # type: ignore[arg-type]

    def test_request_publishes_circle_row_envelope(self) -> None:
        schema = SpannedCircleProfileResult.model_json_schema()
        assert schema["properties"]["circles"]["maxItems"] == MAX_SPANNED_CIRCLES
        assert MAX_SPANNED_CIRCLES == 4960
        request_text = SpannedCircleProfileRequest.model_json_schema()["properties"][
            "configuration"
        ]["description"]
        assert str(MAX_CANONICAL_INTEGER_DIGITS) in request_text
        assert str(MAX_SPANNED_CIRCLE_WORK) in request_text
        assert "zero origin" in request_text
        # Imported after `_tools` so `_configuration` is fully initialized.
        from jacobian.math.geometry._configuration import CONFIGURATION_OPERATIONS

        tool = next(
            item
            for item in CONFIGURATION_OPERATIONS
            if item.operation_id == "geometry.points.spanned_circle_profile.compute"
        )
        assert str(MAX_CANONICAL_INTEGER_DIGITS) in tool.description
        assert str(MAX_SPANNED_CIRCLE_WORK) in tool.description
        assert "zero origin" in tool.description

    def test_native_result_keeps_validated_configuration(self) -> None:
        source = _configuration(_point("0", "0"), _point("1", "0"), _point("0", "1"))
        forged = PointConfiguration.model_construct(points=list(source.points))
        result = native_spanned_circle_profile(forged)
        forged.points.clear()  # type: ignore[attr-defined]
        assert len(result.configuration.points) == 3
        assert type(result).model_validate_json(result.model_dump_json()) == result

    def test_circle_enumeration_checkpoints(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        observed: list[str] = []

        def _observe(stage: str) -> None:
            observed.append(stage)

        monkeypatch.setattr(
            "jacobian.math.geometry.operations.request_checkpoint", _observe
        )
        monkeypatch.setattr(
            "jacobian.math.geometry.operations._CIRCLE_CHECKPOINT_INTERVAL", 1
        )
        native_spanned_circle_profile(
            _configuration(_point("0", "0"), _point("1", "0"), _point("0", "1"))
        )
        assert any("collinearity" in stage for stage in observed)
        assert any("construction" in stage for stage in observed)
        assert any("result construction" in stage for stage in observed)
        # The incidence phase is not a separate rescan any more: it is derived
        # inside the construction loop, so it has no stage of its own.
        assert not any("incidence" in stage for stage in observed)


@pytest.mark.parametrize("coordinates", [((0, 0), (1, 0)), ((0, 0), (1, 0), (0, 0))])
def test_native_spanned_circles_reject_invalid_source(
    coordinates: tuple[tuple[int, int], ...],
) -> None:
    points = tuple(_point(str(x), str(y)) for x, y in coordinates)
    with pytest.raises(OperationDomainValidationError):
        native_spanned_circle_profile(_configuration(*points))


class TestSpannedCircleDeadline:
    def test_origin_selection_checkpoints_every_candidate(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Origin selection checkpoints each candidate, not every 64th.

        A maximum source has `MAX_CONFIGURATION_POINTS` points, so the candidate
        list is shorter than the enumeration interval used elsewhere in this
        owner. This test deliberately does *not* lower
        `_CIRCLE_CHECKPOINT_INTERVAL`: patching it to 1 is what let the
        interval exceed the whole loop unnoticed.
        """

        observed: list[str] = []

        def _observe(stage: str) -> None:
            observed.append(stage)

        monkeypatch.setattr(
            "jacobian.math.geometry.operations.request_checkpoint", _observe
        )
        points = (
            _point("0", "0"),
            _point("1", "0"),
            _point("0", "1"),
            _point("1", "1"),
            _point("2", "1"),
        )
        native_spanned_circle_profile(_configuration(*points))
        # Each axis selects its component independently, evaluating every
        # candidate on that axis exactly once, and checkpoints per candidate.
        from fractions import Fraction

        from jacobian.math.geometry.operations import _axis_origin_candidates

        xs = tuple(Fraction(point.x.num, point.x.den) for point in points)
        ys = tuple(Fraction(point.y.num, point.y.den) for point in points)
        expected = len(_axis_origin_candidates(xs)) + len(_axis_origin_candidates(ys))
        assert observed.count("during spanned-circle origin selection") == expected

    @pytest.mark.scale
    def test_shifted_reciprocal_family_reaches_the_truncating_origin(self) -> None:
        """A shared integer part must not defeat the origin search.

        For `x_i = 10^20 + 1/q_i` on 32 collinear points with 11-digit primes,
        every source origin and the bounding-box centre leave a 20-digit integer
        part in the offsets, charging 21 digits, while truncating toward zero
        leaves `1/q_i` and charges 11. The fixed candidate list rejected this
        valid family at the collinearity work bound.
        """

        import sympy

        from jacobian._exact import CanonicalRational
        from jacobian.math.geometry.operations import _minimum_height_origin

        primes = [sympy.prime(10**9 + index) for index in range(32)]
        coordinates = tuple(10**20 + Fraction(1, prime) for prime in primes)
        points = tuple((value, Fraction(0)) for value in coordinates)
        origin = _minimum_height_origin(points)
        assert origin == (Fraction(10**20), Fraction(0))

        configuration = _configuration(
            *tuple(
                RationalPoint2D(
                    x=CanonicalRational(num=10**20 * prime + 1, den=prime),
                    y=CanonicalRational(num=0, den=1),
                )
                for prime in primes
            )
        )
        result = native_spanned_circle_profile(configuration)
        assert result.circles == ()

    def test_source_admission_runs_inside_the_bound_wall_envelope(self) -> None:
        """The deadline is bound before the source is copied and projected.

        Source revalidation re-validates a maximum configuration of 32,768-digit
        components and rebuilds its planar projection, so it has to be a
        cooperative participant in the same envelope rather than an unbounded
        prefix that cancellation and expiry cannot interrupt.
        """

        from jacobian._execution import (
            current_request_execution,
            request_execution,
        )

        observed: list[float | None] = []
        original = operations_module._admit_spanned_circle_source

        def _observe_source_admission(configuration: object) -> object:
            execution = current_request_execution()
            observed.append(execution.deadline if execution is not None else None)
            return original(configuration)  # type: ignore[arg-type]

        with (
            request_execution(time.monotonic()),
            pytest.MonkeyPatch.context() as patch,
        ):
            patch.setattr(
                operations_module,
                "_admit_spanned_circle_source",
                _observe_source_admission,
            )
            native_spanned_circle_profile(
                _configuration(_point("0", "0"), _point("1", "0"), _point("0", "1"))
            )

        assert len(observed) == 1
        assert observed[0] is not None

    def test_operation_binds_its_wall_deadline(self) -> None:
        """The profile binds an operation-owned absolute deadline."""
        from jacobian._execution import (
            current_request_execution,
            request_checkpoint,
            request_execution,
        )

        observed: list[float | None] = []
        original = request_checkpoint

        def _observe(stage: str) -> None:
            execution = current_request_execution()
            observed.append(execution.deadline if execution is not None else None)
            original(stage)

        with (
            request_execution(time.monotonic()),
            pytest.MonkeyPatch.context() as patch,
        ):
            patch.setattr(
                "jacobian.math.geometry.operations.request_checkpoint", _observe
            )
            native_spanned_circle_profile(
                _configuration(_point("0", "0"), _point("1", "0"), _point("0", "1"))
            )
        assert observed
        assert all(deadline is not None for deadline in observed)


class TestSpannedCircleEnvelopeForNativeCallers:
    def test_native_call_opens_its_own_bounded_envelope(self) -> None:
        """A published native call has a wall bound, not inert checkpoints.

        Reached directly there is no `current_request_execution()`, and
        `bind_request_deadline` stores nothing in that case, so the advertised
        120-second operation wall and every checkpoint were inert.
        """

        from jacobian._execution import current_request_execution

        observed: list[float | None] = []
        original = operations_module._admit_spanned_circle_source

        def _observe(configuration: object) -> object:
            execution = current_request_execution()
            assert execution is not None, "native admission ran without an envelope"
            observed.append(execution.deadline)
            return original(configuration)  # type: ignore[arg-type]

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(operations_module, "_admit_spanned_circle_source", _observe)
            native_spanned_circle_profile(
                _configuration(_point("0", "0"), _point("1", "0"), _point("0", "1"))
            )

        assert len(observed) == 1
        assert observed[0] is not None

    def test_ordering_phase_checkpoints_inside_the_comparison_sort(self) -> None:
        """`sorted(...)` is eager, so the sort itself must be interruptible."""

        observed: list[str] = []

        def _observe(stage: str) -> None:
            observed.append(stage)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                "jacobian.math.geometry.operations.request_checkpoint", _observe
            )
            native_spanned_circle_profile(
                _configuration(
                    _point("0", "0"),
                    _point("1", "0"),
                    _point("0", "1"),
                    _point("1", "1"),
                    _point("2", "3"),
                )
            )
        assert any("ordering spanned-circle keys" in stage for stage in observed)

    def test_checkpointed_sort_matches_the_builtin_order(self) -> None:
        keys = [
            (Fraction(2), Fraction(1), Fraction(7)),
            (Fraction(0), Fraction(5), Fraction(3)),
            (Fraction(0), Fraction(5), Fraction(2)),
            (Fraction(-1), Fraction(9), Fraction(9)),
            (Fraction(2), Fraction(1), Fraction(1)),
        ]
        assert operations_module._checkpointed_sorted(keys) == sorted(keys)
        assert operations_module._checkpointed_sorted([]) == []


class TestSpannedCircleIncidences:
    def test_full_size_profile_derives_incidences_without_a_rescan(self) -> None:
        """Incidences come from the generated triples, not a per-circle rescan.

        For `(i, 1000 i^2)`, `i = 0..31`, every triple determines a distinct
        circle, so the removed all-points rescan charged
        `n * circles * digit_work = 32 * 4960 * 49` and refused a profile whose
        collinearity plus construction cost is only about 357k units.
        """

        points = tuple(
            _point(str(index), str(1000 * index * index)) for index in range(32)
        )
        result = spanned_circle_profile(
            SpannedCircleProfileRequest(configuration=_configuration(*points))
        )
        assert len(result.circles) == 4960
        # One triple per circle here, so every incidence list is exactly one
        # triple's three indices.
        assert all(len(entry.point_indices) == 3 for entry in result.circles)

    def test_incidences_match_an_independent_per_point_oracle(self) -> None:
        """A point shared by several circles is reported on all of them."""

        points = (
            _point("0", "0"),
            _point("1", "0"),
            _point("0", "1"),
            _point("1", "1"),
            _point("2", "2"),
        )
        result = spanned_circle_profile(
            SpannedCircleProfileRequest(configuration=_configuration(*points))
        )
        collected: dict[tuple[Fraction, Fraction], tuple[int, ...]] = {}
        for entry in result.circles:
            center = entry.circle.center
            key = (
                Fraction(center.x.num, center.x.den),
                Fraction(center.y.num, center.y.den),
            )
            collected[key] = entry.point_indices
        # The unit circle through (0,0), (1,0), (0,1) and (1,1) is one circle
        # with four incident points, recovered only because each of those points
        # appears in some generated triple with that key.
        assert collected[(Fraction(1, 2), Fraction(1, 2))] == (0, 1, 2, 3)


class TestSpannedCircleFinalCheckpoint:
    def test_result_wiring_is_followed_by_a_checkpoint(self) -> None:
        """The public path observes expiry after the tail of entry wiring."""

        observed: list[str] = []

        def _observe(stage: str) -> None:
            observed.append(stage)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                "jacobian.math.geometry.operations.request_checkpoint", _observe
            )
            native_spanned_circle_profile(
                _configuration(_point("0", "0"), _point("1", "0"), _point("0", "1"))
            )
        assert observed[-1] == "after spanned-circle result wiring"

    def test_incidence_is_admitted_before_circle_construction(self) -> None:
        """Incidence overflow rejects before any circumcircle is built.

        Eighteen scaled parabola points give 816 generated triples whose
        collinearity plus construction fit just below the ceiling while the
        incidence units push past it; no construction checkpoint may run.
        """

        observed: list[str] = []

        def _observe(stage: str) -> None:
            observed.append(stage)

        scale = 10**32
        points = tuple(
            _point(str(scale * index), str(scale * index * index))
            for index in range(18)
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                "jacobian.math.geometry.operations.request_checkpoint", _observe
            )
            with pytest.raises(OperationResourceAdmissionError, match="incidence"):
                native_spanned_circle_profile(_configuration(*points))
        assert "during spanned-circle construction" not in observed


class TestSpannedCircleRationalOffsetOrigin:
    @pytest.mark.scale
    def test_rational_common_offset_is_reached_by_the_denominator_lattice(
        self,
    ) -> None:
        """A shared rational offset must not defeat the origin search.

        For `x_i = H + 1/q_i` with `H = 1/(10^20 + 39)` and 32 distinct
        11-digit primes, zero and integer truncations retain ~31-digit
        coordinates and every source or endpoint candidate leaves ~21-digit
        pairwise denominators, charging `4960 * 21^2 = 2,187,360` and refusing
        a request that `H` itself makes cheap at 11 digits. `H` is exactly
        `1/gcd(denominators)`, so the lattice candidate reaches it.
        """

        import sympy

        from jacobian._exact import CanonicalRational
        from jacobian.math.geometry.operations import _minimum_axis_origin

        shift = 10**20 + 39
        coordinates = tuple(
            Fraction(1, shift) + Fraction(1, sympy.prime(10**9 + index))
            for index in range(32)
        )
        assert _minimum_axis_origin(coordinates) == Fraction(1, shift)

        configuration = _configuration(
            *tuple(
                RationalPoint2D(
                    x=CanonicalRational(num=value.numerator, den=value.denominator),
                    y=CanonicalRational(num=0, den=1),
                )
                for value in coordinates
            )
        )
        result = native_spanned_circle_profile(configuration)
        assert result.circles == ()

    def test_nonunit_rational_offset_is_reached_by_lattice_multiples(
        self,
    ) -> None:
        """A shared 2/g offset must not defeat the origin search.

        For `x_i = 2/g + 1/q_i` with `g = 10^20 + 39` and 32 distinct
        11-digit primes, the unit lattice steps `±1/g` still leave ~21-digit
        pairwise denominators, charging `4960 * 21^2 = 2,187,360` and refusing
        the request, while `2/g` leaves 11-digit offsets at 600,160 units and
        returns the (empty, collinear) profile.
        """

        from jacobian.math.geometry.operations import _minimum_axis_origin

        shift = 10**20 + 39
        primes = (
            10000000019,
            10000000033,
            10000000061,
            10000000069,
            10000000097,
            10000000103,
            10000000121,
            10000000141,
            10000000147,
            10000000207,
            10000000259,
            10000000277,
            10000000279,
            10000000319,
            10000000343,
            10000000391,
            10000000403,
            10000000469,
            10000000501,
            10000000537,
            10000000583,
            10000000589,
            10000000597,
            10000000601,
            10000000631,
            10000000643,
            10000000649,
            10000000667,
            10000000679,
            10000000711,
            10000000723,
            10000000741,
        )
        coordinates = tuple(
            Fraction(2 * prime + shift, shift * prime) for prime in primes
        )
        assert _minimum_axis_origin(coordinates) == Fraction(2, shift)

        configuration = _configuration(
            *tuple(
                RationalPoint2D(
                    x=CanonicalRational(num=value.numerator, den=value.denominator),
                    y=CanonicalRational(num=0, den=1),
                )
                for value in coordinates
            )
        )
        result = native_spanned_circle_profile(configuration)
        assert result.circles == ()

    @pytest.mark.parametrize("multiple", (9, 137, 10**6 + 3))
    def test_lattice_multiple_beyond_any_fixed_cap_is_derived(
        self, multiple: int
    ) -> None:
        """The lattice offset is derived, not enumerated up to a fixed cap.

        For `x_i = c/g + 1/q_i`, an implementation that tries only small
        integer multiples of `1/g` reaches `c/g` for small `c` but leaves every
        larger shift with ~21-digit offsets, refusing the family. Deriving `c`
        from the modular relation `c = a * m^{-1} (mod g)` reaches every
        multiple, so the shifted family stays cheap for arbitrary `c`.
        """

        from jacobian.math.geometry.operations import _minimum_axis_origin

        shift = 10**20 + 39
        primes = (
            10000000019,
            10000000033,
            10000000061,
            10000000069,
            10000000097,
            10000000103,
            10000000121,
            10000000141,
        )
        coordinates = tuple(
            Fraction(multiple * prime + shift, shift * prime) for prime in primes
        )
        assert _minimum_axis_origin(coordinates) == Fraction(multiple, shift)
        assert (
            max(
                operations_module._fraction_digits(value - Fraction(multiple, shift))
                for value in coordinates
            )
            == 11
        )

        configuration = _configuration(
            *tuple(
                RationalPoint2D(
                    x=CanonicalRational(num=value.numerator, den=value.denominator),
                    y=CanonicalRational(num=0, den=1),
                )
                for value in coordinates
            )
        )
        assert native_spanned_circle_profile(configuration).circles == ()


@pytest.mark.parametrize("scale", [1, 3])
def test_configuration_decoding_rejects_omitted_witnesses(scale: int) -> None:
    points = tuple(
        _point(str(scale * x), str(scale * y))
        for x, y in (
            (0, 0),
            (1, 0),
            (1, 1),
            (0, 1),
            (2, 0),
        )
    )
    result = general_position_search(GeneralPositionRequest(points=points))
    assert tuple(w.indices for w in result.collinear_triples) == ((0, 1, 4),)
    assert tuple(w.indices for w in result.concyclic_quadruples) == ((0, 1, 2, 3),)
    assert type(result).model_validate_json(result.model_dump_json()) == result
    for field, flag in (
        ("collinear_triples", "has_collinear_triple"),
        ("concyclic_quadruples", "has_concyclic_quadruple"),
    ):
        payload = result.model_dump(mode="json")
        payload.update({field: [], flag: False})
        with pytest.raises(ValidationError, match="exact configuration"):
            type(result).model_validate_json(json.dumps(payload))


@pytest.mark.parametrize("scale", [1, 10**150 + 1])
def test_configuration_decoding_binds_circumradius_to_points(scale: int) -> None:
    points = (_point("0", "0"), _point(str(scale), "0"), _point("0", str(scale)))
    result = circumradius_profile(CircumradiusProfileRequest(points=points))
    radius = result.entries[0].radius_squared
    assert radius is not None and radius.as_fraction() == Fraction(scale**2, 2)
    assert type(result).model_validate_json(result.model_dump_json()) == result
    for replacement in (
        {"is_degenerate": True, "radius_squared": None},
        {"radius_squared": {"num": "1", "den": "3"}},
    ):
        payload = result.model_dump(mode="json")
        payload["entries"][0].update(replacement)
        with pytest.raises(ValidationError, match=r"circumradius.*geometry"):
            type(result).model_validate_json(json.dumps(payload))
