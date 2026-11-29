"""Exact predicates shared by planar-geometry contracts and operations."""

from fractions import Fraction
from itertools import combinations

from jacobian._execution import request_checkpoint

_PlanarPoint = tuple[Fraction, Fraction]


def are_collinear(
    a: _PlanarPoint,
    b: _PlanarPoint,
    c: _PlanarPoint,
) -> bool:
    """Return whether three exact planar points lie on one line."""
    return _oriented_area_twice(a, b, c) == 0


def _oriented_area_twice(a: _PlanarPoint, b: _PlanarPoint, c: _PlanarPoint) -> Fraction:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def determinant3(matrix: tuple[tuple[Fraction, ...], ...]) -> Fraction:
    """Return the determinant of an exact 3 by 3 matrix."""
    return (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )


def determinant4(matrix: tuple[tuple[Fraction, ...], ...]) -> Fraction:
    """Return the determinant of an exact 4 by 4 matrix."""
    result = Fraction(0)
    for column in range(4):
        minor = tuple(
            tuple(
                row[minor_column] for minor_column in range(4) if minor_column != column
            )
            for row in matrix[1:]
        )
        result += (
            (1 if column % 2 == 0 else -1) * matrix[0][column] * determinant3(minor)
        )
    return result


def position_dependencies(
    points: list[_PlanarPoint],
) -> tuple[tuple[tuple[int, int, int], ...], tuple[tuple[int, int, int, int], ...]]:
    """Enumerate the exact collinear and finite-circle witnesses in index order."""
    indices = range(len(points))
    collinear = tuple(
        (i, j, k)
        for i, j, k in combinations(indices, 3)
        if are_collinear(points[i], points[j], points[k])
    )
    collinear_set = set(collinear)
    lifted = tuple((x * x + y * y, x, y, Fraction(1)) for x, y in points)
    concyclic = []
    for i, j, k, m in combinations(indices, 4):
        request_checkpoint("during general-position witness enumeration")
        # The lifted determinant also vanishes on collinear quadruples.
        if (
            (i, j, k) not in collinear_set
            and (i, j, m) not in collinear_set
            and (i, k, m) not in collinear_set
            and (j, k, m) not in collinear_set
            and determinant4((lifted[i], lifted[j], lifted[k], lifted[m])) == 0
        ):
            concyclic.append((i, j, k, m))
    return collinear, tuple(concyclic)


def circumradius_squared(
    a: _PlanarPoint, b: _PlanarPoint, c: _PlanarPoint
) -> Fraction | None:
    """Return the exact squared radius when the triple spans a circle."""
    cross = _oriented_area_twice(a, b, c)
    if cross == 0:
        return None
    ax, ay = a
    bx, by = b
    cx, cy = c
    ab_sq = (bx - ax) ** 2 + (by - ay) ** 2
    bc_sq = (cx - bx) ** 2 + (cy - by) ** 2
    ca_sq = (ax - cx) ** 2 + (ay - cy) ** 2
    return (ab_sq * bc_sq * ca_sq) / (4 * cross * cross)
