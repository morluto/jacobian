"""Clip an ellipse in exact, bounded half-angle charts."""

from dataclasses import dataclass
from enum import Enum, auto
from fractions import Fraction
from itertools import pairwise
from math import isqrt

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.analysis.intervals import RationalBox
from jacobian.math.polynomials._conversions import rational_polynomial_to_sympy

from ._arclength_models import (
    ArclengthEmpty,
    ArclengthEnclosed,
    ArclengthSingularUnsupported,
    ArclengthUnknown,
    PlaneCurveArclengthRequest,
    PlaneCurveArclengthResult,
    _validation_error,
)


@dataclass(frozen=True, slots=True)
class _Ellipse:
    h: Fraction
    k: Fraction
    a2: Fraction
    b2: Fraction


def _square_root_rational(value: Fraction) -> Fraction | None:
    if value < 0:
        return None
    numerator = isqrt(value.numerator)
    denominator = isqrt(value.denominator)
    if (
        numerator * numerator != value.numerator
        or denominator * denominator != value.denominator
    ):
        return None
    return Fraction(numerator, denominator)


class _Chart(Enum):
    DIRECT = auto()
    RECIPROCAL = auto()


@dataclass(frozen=True, slots=True)
class _ParameterCell:
    chart: _Chart
    left: Fraction
    right: Fraction

    def __post_init__(self) -> None:
        if not -1 <= self.left < self.right <= 1:
            raise RuntimeError("chart endpoints must increase within [-1, 1]")
        if self.chart is _Chart.RECIPROCAL and self.left < 0 < self.right:
            raise RuntimeError("a reciprocal cell cannot cross the projective pole")

    def projective_bounds(self) -> tuple[Fraction | None, Fraction | None]:
        if self.chart is _Chart.DIRECT:
            return self.left, self.right
        # On each reciprocal half-chart t = 1/s is decreasing. Zero denotes
        # the infinite end of the corresponding projective ray.
        return (
            1 / self.right if self.right else None,
            1 / self.left if self.left else None,
        )


def _signed_square(value: Fraction) -> Fraction:
    return value * abs(value)


def _face_intersections(
    face: Fraction, other_lower: Fraction, other_upper: Fraction
) -> tuple[Fraction, ...]:
    distance = 1 - abs(face)
    if distance < 0:
        return ()
    return tuple(v for v in (-distance, distance) if other_lower <= v <= other_upper)


def _cells_for_box(
    ellipse: _Ellipse, box: RationalBox
) -> tuple[_ParameterCell, ...] | ArclengthUnknown | ArclengthSingularUnsupported:
    # Signed squaring is strictly increasing. Dividing the two centered,
    # squared coordinates by their squared radii maps the ellipse to
    # |u| + |v| = 1 and maps a rational box to a rational box.
    x, y = box.intervals
    x0 = _signed_square(x.lower.as_fraction() - ellipse.h) / ellipse.a2
    x1 = _signed_square(x.upper.as_fraction() - ellipse.h) / ellipse.a2
    y0 = _signed_square(y.lower.as_fraction() - ellipse.k) / ellipse.b2
    y1 = _signed_square(y.upper.as_fraction() - ellipse.k) / ellipse.b2
    if x0 == x1 or y0 == y1:
        return ()

    crossings: set[tuple[Fraction, Fraction]] = set()
    for u in (x0, x1):
        for v in _face_intersections(u, y0, y1):
            if v == 0 or v in (y0, y1):
                return ArclengthSingularUnsupported(reason="BOUNDARY_NONTRANSVERSE")
            crossings.add((u, v))
    for v in (y0, y1):
        for u in _face_intersections(v, x0, x1):
            if u == 0 or u in (x0, x1):
                return ArclengthSingularUnsupported(reason="BOUNDARY_NONTRANSVERSE")
            crossings.add((u, v))

    cuts = {chart: {Fraction(-1), Fraction(0), Fraction(1)} for chart in _Chart}
    for u, v in crossings:
        cosine = _square_root_rational(abs(u))
        sine = _square_root_rational(abs(v))
        if cosine is None or sine is None:
            return ArclengthUnknown(reason="TOPOLOGY_UNRESOLVED")
        # For cos(theta) >= 0 use t=sin(theta)/(1+cos(theta)); on the
        # opposite semicircle use 1/t=sin(theta)/(1-cos(theta)).
        chart = _Chart.DIRECT if u >= 0 else _Chart.RECIPROCAL
        parameter = (sine if v >= 0 else -sine) / (1 + cosine)
        cuts[chart].add(parameter)

    cells: list[_ParameterCell] = []
    # Emit cells in increasing global t order. In either chart the kernel
    # integrates only finite intervals in [-1,1] with the same speed formula.
    for chart, start, end in (
        (_Chart.RECIPROCAL, -1, 0),
        (_Chart.DIRECT, -1, 1),
        (_Chart.RECIPROCAL, 0, 1),
    ):
        points = sorted(p for p in cuts[chart] if start <= p <= end)
        edges = list(pairwise(points))
        if chart is _Chart.RECIPROCAL:
            edges.reverse()
        for left, right in edges:
            mid = (left + right) / 2
            cosine = (1 - mid**2) / (1 + mid**2)
            if chart is _Chart.RECIPROCAL:
                cosine = -cosine
            sine = 2 * mid / (1 + mid**2)
            if x0 <= _signed_square(cosine) <= x1 and y0 <= _signed_square(sine) <= y1:
                cells.append(_ParameterCell(chart, left, right))
    return tuple(cells)


def _source_ellipse(
    request: PlaneCurveArclengthRequest,
) -> _Ellipse | ArclengthEmpty | ArclengthSingularUnsupported:
    source = rational_polynomial_to_sympy(request.polynomial)
    if source.is_zero:
        return ArclengthSingularUnsupported(reason="DEGENERATE_SOURCE")
    if int(source.total_degree()) == 0:
        return ArclengthEmpty()
    if int(source.total_degree()) != 2:
        if any(multiplicity > 1 for _, multiplicity in source.factor_list()[1]):
            return ArclengthSingularUnsupported(reason="SINGULAR_LEVEL_SET")
        raise OperationDomainValidationError(
            code="unsupported_degree",
            message="the first arclength envelope admits only quadratic plane curves",
            location=("polynomial",),
        )
    coefficients = {
        monomial: Fraction(int(coefficient.p), int(coefficient.q))
        for monomial, coefficient in source.terms()
    }
    a = coefficients.get((2, 0), Fraction())
    cross = coefficients.get((1, 1), Fraction())
    c = coefficients.get((0, 2), Fraction())
    d = coefficients.get((1, 0), Fraction())
    e = coefficients.get((0, 1), Fraction())
    f = coefficients.get((0, 0), Fraction())
    if cross != 0 or a <= 0 or c <= 0:
        raise OperationDomainValidationError(
            code="unsupported_quadratic",
            message="the first arclength envelope admits only positive diagonal quadratic parts",
            location=("polynomial",),
        )
    h = -d / (2 * a)
    k = -e / (2 * c)
    radius = a * h * h + c * k * k - f
    if radius < 0:
        return ArclengthEmpty()
    if radius == 0:
        return ArclengthSingularUnsupported(reason="DEGENERATE_SOURCE")
    return _Ellipse(h=h, k=k, a2=radius / a, b2=radius / c)


def _unit_point(t: Fraction | None) -> tuple[Fraction, Fraction]:
    if t is None:
        return Fraction(-1), Fraction(0)
    return (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)


def _require_partition(
    outcome: ArclengthEnclosed, ellipse: _Ellipse, cells: tuple[_ParameterCell, ...]
) -> None:
    # Walk the common refinement of the two sorted partitions. This also admits
    # a caller who split a chart cell, or joined adjacent cells across an axis.
    bounds = [cell.projective_bounds() for cell in cells]
    index = 0
    cursor = bounds[0][0]
    for segment in outcome.segments:
        left = segment.lower.as_fraction() if segment.lower is not None else None
        right = segment.upper.as_fraction() if segment.upper is not None else None
        if index == len(bounds) or left != cursor:
            raise _validation_error(
                "partition", "segment starts outside the clipped arc partition"
            )
        chords_squared = Fraction(0)
        pieces = 0
        while True:
            end = bounds[index][1]
            stop = right if end is None or (right is not None and right <= end) else end
            x, y = _unit_point(cursor)
            u, v = _unit_point(stop)
            chords_squared += ellipse.a2 * (x - u) ** 2 + ellipse.b2 * (y - v) ** 2
            pieces += 1
            cursor = stop
            if stop == end:
                index += 1
                if index < len(bounds):
                    cursor = bounds[index][0]
            if stop == right:
                break
            if index == len(bounds) or cursor != stop:
                raise _validation_error(
                    "partition", "segment crosses a gap in the clipped arc"
                )
        # On each quadrant both coordinates are monotone, so its arc length
        # lies between the Euclidean and Manhattan endpoint distances.
        if (
            segment.contribution_upper.as_fraction() ** 2 < chords_squared
            or segment.contribution_lower.as_fraction() ** 2
            > 2 * pieces * chords_squared
        ):
            raise _validation_error(
                "segment_length", "contribution contradicts its endpoint distances"
            )
    if index != len(bounds):
        raise _validation_error("partition", "segments omit a clipped arc")


def require_clipped_outcome(result: PlaneCurveArclengthResult) -> None:
    outcome = result.outcome
    if isinstance(outcome, ArclengthUnknown):
        return
    ellipse = _source_ellipse(result)
    if isinstance(ellipse, _Ellipse):
        cells = _cells_for_box(ellipse, result.box)
        if isinstance(cells, tuple):
            if cells and isinstance(outcome, ArclengthEnclosed):
                _require_partition(outcome, ellipse, cells)
                return
            if not cells and isinstance(outcome, ArclengthEmpty):
                return
        elif outcome == cells:
            return
    elif outcome == ellipse:
        return
    raise _validation_error(
        "source_outcome", "outcome disagrees with the clipped source curve"
    )
