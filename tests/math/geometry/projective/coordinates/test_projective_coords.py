"""Tests for projective coordinate operations."""

from itertools import product

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.geometry.projective.coordinates._models import (
    ChartTransitionRequest,
    ChartTransitionResult,
    RationalPointConstructRequest,
    RationalProjectivePoint,
)
from jacobian.math.geometry.projective.coordinates._tools import TOOLS
from jacobian.math.geometry.projective.coordinates.operations import (
    chart_transition,
    rational_projective_point,
    standard_chart,
)


def _r(num: int, den: int = 1) -> CanonicalRational:
    return CanonicalRational(num=num, den=den)


def _point(*coordinates: CanonicalRational) -> RationalProjectivePoint:
    return RationalProjectivePoint(coordinates=coordinates)


def test_catalog_contains_only_audited_operations() -> None:
    assert {tool.operation_id for tool in TOOLS} == {
        "projective.rational_point.construct",
        "projective.standard_chart.compute",
        "projective.chart_transition.compute",
    }


def test_rational_point_construct_rejects_all_zero_coordinates() -> None:
    request = RationalPointConstructRequest(coordinates=(_r(0), _r(0)))

    with pytest.raises(OperationDomainValidationError) as exc_info:
        rational_projective_point(request.coordinates)
    assert (
        exc_info.value.errors()[0]["type"]
        == "geometry.projective_point_least_nonzero_coordinate"
    )


@pytest.mark.parametrize("chart_index", [-1, -2])
def test_standard_chart_rejects_negative_native_chart_index(chart_index: int) -> None:
    with pytest.raises(OperationDomainValidationError) as exc_info:
        standard_chart(_point(_r(1), _r(2), _r(3)), chart_index)
    assert exc_info.value.errors()[0]["type"] == "geometry.chart_index_out_range"


@pytest.mark.parametrize(
    ("chart_i", "chart_j"),
    [(-1, 0), (0, -1), (-1, -1)],
)
def test_chart_transition_rejects_negative_native_chart_indices(
    chart_i: int, chart_j: int
) -> None:
    with pytest.raises(OperationDomainValidationError) as exc_info:
        chart_transition(_point(_r(1), _r(2), _r(3)), chart_i, chart_j)
    assert exc_info.value.errors()[0]["type"] == "geometry.chart_index_out_range"


def test_chart_transition_is_invariant_under_homogeneous_rescaling() -> None:
    original = ChartTransitionRequest(
        point=_point(_r(1), _r(2), _r(3)),
        chart_i=0,
        chart_j=1,
    )
    rescaled = ChartTransitionRequest(
        point=_point(_r(5), _r(10), _r(15)),
        chart_i=0,
        chart_j=1,
    )

    assert (
        chart_transition(original.point, original.chart_i, original.chart_j).transition
        == chart_transition(
            rescaled.point, rescaled.chart_i, rescaled.chart_j
        ).transition
    )


def test_chart_transition_reports_outside_target_chart() -> None:
    request = ChartTransitionRequest(
        point=_point(_r(1), _r(0), _r(3)),
        chart_i=0,
        chart_j=1,
    )
    result = chart_transition(request.point, request.chart_i, request.chart_j)

    assert result.status == "OUTSIDE_TARGET_CHART"
    assert result.transition is None


def test_chart_transition_rejects_unrepresentable_ratio_growth() -> None:
    component = 10**16_384

    request = ChartTransitionRequest(
        point=RationalProjectivePoint(
            coordinates=(
                CanonicalRational(num=component, den=1),
                CanonicalRational(num=1, den=component),
            )
        ),
        chart_i=0,
        chart_j=1,
    )
    with pytest.raises(OperationDomainValidationError):
        chart_transition(request.point, request.chart_i, request.chart_j)


def test_chart_transition_result_rejects_an_incomplete_target_chart() -> None:
    with pytest.raises(ValidationError):
        ChartTransitionResult(
            status="DEFINED",
            transition=(_r(1),),
            chart_i=0,
            chart_j=1,
            projective_dimension=2,
        )


def test_chart_coordinates_reconstruct_every_nonzero_projective_representative() -> (
    None
):
    for coordinates in product((-2, 0, 3), repeat=3):
        if not any(coordinates):
            continue
        raw = tuple(_r(c) for c in coordinates)
        result = rational_projective_point(raw)
        pivot = next(c for c in coordinates if c)
        assert result.scale.as_fraction() * pivot == 1
        assert (
            tuple(c.as_fraction() * pivot for c in result.point.coordinates)
            == coordinates
        )
        for i, c in enumerate(coordinates):
            if not c:
                continue
            for j, target in enumerate(coordinates):
                transition = chart_transition(result.point, i, j)
                assert (transition.status == "DEFINED") == bool(target)
                if target:
                    chart = standard_chart(_point(*raw), j)
                    assert chart.affine_point == transition.transition
                    assert (
                        tuple(x.as_fraction() * target for x in chart.affine_point)
                        == coordinates[:j] + coordinates[j + 1 :]
                    )


def test_chart_accepts_the_representable_output_of_normalization() -> None:
    n = 10**9000
    point = rational_projective_point((_r(1, n), _r(n))).point
    assert standard_chart(point, 0).affine_point == (_r(n * n),)
    assert chart_transition(point, 0, 1).transition == (_r(1, n * n),)


def test_chart_cancels_large_shared_factors_before_multiplication() -> None:
    n = 10**20_000
    for pivot, value in (
        (_r(n, n + 1), _r(n - 1, n + 1)),
        (_r(n + 1, n), _r(n + 1, n - 1)),
    ):
        point = _point(pivot, value)
        ratio = value.as_fraction() / pivot.as_fraction()
        assert standard_chart(point, 0).affine_point[0].as_fraction() == ratio
        assert (
            rational_projective_point(point.coordinates)
            .point.coordinates[1]
            .as_fraction()
            == ratio
        )


@pytest.mark.parametrize(
    ("source", "target", "values"), [(0, 0, None), (0, 1, (_r(0),)), (1, 0, (_r(0),))]
)
def test_transition_requires_membership_of_the_source_chart(
    source: int, target: int, values: tuple[CanonicalRational, ...] | None
) -> None:
    with pytest.raises(ValidationError):
        ChartTransitionResult(
            status="OUTSIDE_TARGET_CHART" if values is None else "DEFINED",
            transition=values,
            chart_i=source,
            chart_j=target,
            projective_dimension=1,
        )


def test_decoded_construction_and_chart_bind_their_axes() -> None:
    from jacobian.math.geometry.projective.coordinates._models import (
        RationalPointConstructResult,
        StandardChartResult,
    )

    for coords, scale in [
        ((_r(1),), _r(0)),
        ((_r(0), _r(2)), _r(1)),
        ((_r(0),), _r(1)),
    ]:
        with pytest.raises(ValidationError):
            RationalPointConstructResult(point=_point(*coords), scale=scale)
    assert StandardChartResult(affine_point=(), chart_index=0).chart_index == 0
    with pytest.raises(ValidationError):
        StandardChartResult(affine_point=(), chart_index=1)
