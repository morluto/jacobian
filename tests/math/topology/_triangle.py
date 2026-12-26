"""Filled triangle with dense, equal cover matrices for morphism checks."""

from __future__ import annotations

from fractions import Fraction

from jacobian._exact import CanonicalRational
from jacobian.math.topology._models import canonical_complex
from jacobian.math.topology.cellular_sheaves import (
    FiniteCellularSheaf,
    SheafField,
    SheafStalk,
    from_cover_maps,
)
from jacobian.math.topology.cellular_sheaves._models import (
    CoverRestrictionMatrix,
)


def q(value: str | int) -> CanonicalRational:
    return CanonicalRational.from_fraction(Fraction(value))


def triangle_sheaf(
    edge_scalar: CanonicalRational | None = None,
    rank: int = 1,
) -> FiniteCellularSheaf:
    if edge_scalar is None:
        edge_scalar = q(1)
    complex_ = canonical_complex(("a", "b", "c"), (("a", "b", "c"),))
    faces = tuple(face for group in complex_.faces_by_dimension for face in group.faces)
    covers = tuple(
        (face, coface)
        for coface in faces
        for face in faces
        if len(coface) == len(face) + 1 and set(face) < set(coface)
    )
    result = from_cover_maps(
        complex_,
        SheafField.RATIONAL,
        None,
        tuple(
            SheafStalk(simplex=face, basis=tuple(f"x{index}" for index in range(rank)))
            for face in faces
        ),
        tuple(
            CoverRestrictionMatrix(
                source=face,
                target=coface,
                entries=((edge_scalar,) * rank,) * rank,
            )
            for face, coface in covers
        ),
    )
    assert result.sheaf is not None
    return result.sheaf
