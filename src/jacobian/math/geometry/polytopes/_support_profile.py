"""Exact support arithmetic over the retained labelled vertex rows."""

from __future__ import annotations

from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from jacobian.math.geometry.polytopes._models import (
        RationalCovector,
        RationalPolytopeVertex,
        RationalVPolytope,
    )


def support_profile(
    polytope: RationalVPolytope,
    covector: RationalCovector,
) -> tuple[Fraction, tuple[RationalPolytopeVertex, ...]]:
    """Return the exact support value and complete maximizing vertex family."""

    components = tuple(value.as_fraction() for value in covector.components)
    values = tuple(
        sum(
            (
                coordinate.as_fraction() * component
                for coordinate, component in zip(
                    vertex.coordinates, components, strict=True
                )
            ),
            Fraction(0),
        )
        for vertex in polytope.vertices
    )
    maximum = max(values)
    return maximum, tuple(
        vertex
        for vertex, value in zip(polytope.vertices, values, strict=True)
        if value == maximum
    )
