"""Domain functions for projective coordinate operations."""

from __future__ import annotations

from math import gcd
from typing import NoReturn

from jacobian._exact import MAX_CANONICAL_RATIONAL_DIGITS, CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.geometry.projective.coordinates._models import (
    MAX_DIM,
    ChartTransitionResult,
    RationalPointConstructResult,
    RationalProjectivePoint,
    StandardChartResult,
)

_MAX_COMPONENT = 10**MAX_CANONICAL_RATIONAL_DIGITS - 1


def _first_nonzero(coordinates: tuple[CanonicalRational, ...]) -> CanonicalRational:
    if not 1 <= len(coordinates) <= MAX_DIM + 1:
        _reject(
            "projective_coordinate_count", "invalid coordinate count", ("coordinates",)
        )
    pivot = None
    for c in coordinates:
        if (
            not isinstance(c, CanonicalRational)
            or type(c.num) is not int
            or type(c.den) is not int
            or not 0 < c.den <= _MAX_COMPONENT
            or abs(c.num) > _MAX_COMPONENT
            or gcd(c.num, c.den) != 1
        ):
            _reject(
                "projective_coordinate_invalid",
                "expected a bounded reduced rational",
                ("coordinates",),
            )
        if pivot is None and c.num:
            pivot = c
    if pivot is None:
        _reject(
            "projective_point_least_nonzero_coordinate",
            "projective point must have at least one nonzero coordinate",
            ("coordinates",),
        )
    return pivot


def _reject(reason: str, message: str, location: tuple[str, ...]) -> NoReturn:
    raise OperationDomainValidationError(
        location=location, code=f"geometry.{reason}", message=message
    )


def _product(left: int, right: int) -> int:
    # A product with fewer bits than the cap fits immediately. Resolve the
    # boundary case by division before allocating the product.
    if (
        left.bit_length() + right.bit_length() >= _MAX_COMPONENT.bit_length()
        and abs(left) > _MAX_COMPONENT // right
    ):
        _reject(
            "projective_coordinate_components_exceed_digit_ratio",
            "normalized coordinate exceeds the exact rational digit budget",
            ("coordinates",),
        )
    return left * right


def _ratio(value: CanonicalRational, pivot: CanonicalRational) -> CanonicalRational:
    # Divide two reduced rationals and cancel both cross factors before multiplication.
    g = gcd(value.num, pivot.num)
    h = gcd(value.den, pivot.den)
    num = _product(value.num // g, pivot.den // h)
    den = _product(value.den // h, abs(pivot.num) // g)
    return CanonicalRational(num=num if pivot.num > 0 else -num, den=den)


def _affine(
    coordinates: tuple[CanonicalRational, ...], chart: int
) -> tuple[CanonicalRational, ...]:
    return tuple(
        _ratio(c, coordinates[chart]) for i, c in enumerate(coordinates) if i != chart
    )


def rational_projective_point(
    coordinates: tuple[CanonicalRational, ...],
) -> RationalPointConstructResult:
    """Canonicalize by scaling so first nonzero coordinate is 1."""
    pivot = _first_nonzero(coordinates)
    return RationalPointConstructResult(
        point=RationalProjectivePoint(
            coordinates=tuple(_ratio(c, pivot) for c in coordinates)
        ),
        scale=CanonicalRational(
            num=pivot.den if pivot.num > 0 else -pivot.den, den=abs(pivot.num)
        ),
    )


def standard_chart(
    point: RationalProjectivePoint, chart_index: int
) -> StandardChartResult:
    """Dehomogenize at the given chart index (divide by that coordinate)."""
    coords = point.coordinates
    _first_nonzero(coords)
    if type(chart_index) is not int or not 0 <= chart_index < len(coords):
        _reject("chart_index_out_range", "chart_index out of range", ("chart_index",))
    if coords[chart_index].num == 0:
        _reject(
            "chart_coordinate_nonzero",
            "chart coordinate must be nonzero",
            ("chart_index",),
        )
    return StandardChartResult(
        affine_point=_affine(coords, chart_index), chart_index=chart_index
    )


def chart_transition(
    point: RationalProjectivePoint, chart_i: int, chart_j: int
) -> ChartTransitionResult:
    """Return the complete target-chart coordinates for the projective point."""
    coords = point.coordinates
    _first_nonzero(coords)
    if any(type(i) is not int or not 0 <= i < len(coords) for i in (chart_i, chart_j)):
        _reject(
            "chart_index_out_range", "chart index out of range", ("chart_i", "chart_j")
        )
    if not coords[chart_i].num:
        _reject(
            "chart_i_coordinate_nonzero",
            "chart_i coordinate must be nonzero",
            ("chart_i",),
        )
    target = _affine(coords, chart_j) if coords[chart_j].num else None
    return ChartTransitionResult(
        status="OUTSIDE_TARGET_CHART" if target is None else "DEFINED",
        transition=target,
        chart_i=chart_i,
        chart_j=chart_j,
        projective_dimension=len(coords) - 1,
    )


__all__ = ["chart_transition", "rational_projective_point", "standard_chart"]
