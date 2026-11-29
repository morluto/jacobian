"""Clip an ellipse in exact, bounded half-angle charts."""

from dataclasses import dataclass
from enum import Enum, auto
from fractions import Fraction
from itertools import pairwise
from math import isqrt

from jacobian.math.analysis.intervals import RationalBox

from ._arclength_models import ArclengthSingularUnsupported, ArclengthUnknown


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
