"""Advertised polytope and piecewise-polynomial examples through the catalog."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import pytest

from jacobian._exact import CanonicalRational
from jacobian.canonical import encode_strict_json
from jacobian.catalog.catalog import Catalog
from jacobian.dispatch import invoke_operation
from jacobian.math.geometry.polytopes._models import (
    RationalCoordinateSpace,
    RationalPolytopeVertex,
    RationalVPolytope,
)
from jacobian.math.geometry.polytopes.complexes import (
    polytopal_complex_closure,
    spline_dimension,
)
from jacobian.math.geometry.polytopes.complexes._models import (
    PiecewisePolynomialResult,
    SplineDimensionRequest,
    SplineDimensionResult,
)
from jacobian.math.polynomials.values import RationalPolynomial


def _example(operation_id: str) -> dict[str, Any]:
    catalog = Catalog.open()
    operation = catalog.operation(operation_id)
    assert operation is not None
    return invoke_operation(operation_id, operation.examples[0].input, catalog).output


def _coefficient_map(polynomial: RationalPolynomial) -> dict[tuple[int, ...], Fraction]:
    return {
        term.exponents: term.coefficient.as_fraction()
        for term in polynomial.polynomial.terms
    }


def _interval(left: int, right: int, prefix: str) -> RationalVPolytope:
    return RationalVPolytope(
        space=RationalCoordinateSpace(axes=("x",)),
        vertices=tuple(
            RationalPolytopeVertex(
                vertex_id=f"{prefix}{index}",
                coordinates=(CanonicalRational(num=value, den=1),),
            )
            for index, value in enumerate((left, right))
        ),
    )


def test_common_refinement_retains_both_source_cells() -> None:
    refinement = _example("polytopal_complex.common_refinement.compute")
    assert refinement["cell_pairs"] == [
        {"left_cell_id": "M0", "right_cell_id": "M0", "refined_cell_id": "M0"}
    ]


def test_affine_transform_transports_the_segment() -> None:
    result = _example("polytopal_complex.affine_transform.compute")
    target = result["target"]
    assert target["maximal_cells"][0]["vertices"] == [
        {"coordinates": [{"num": "3", "den": "1"}]},
        {"coordinates": [{"num": "5", "den": "1"}]},
    ]
    assert result["cell_transport"] == [
        {"source_cell_id": "M0", "target_cell_id": "M0"}
    ]


def test_tetrahedron_face_lattice_example() -> None:
    result = _example("polytope.face_lattice.compute")
    assert [face["dimension"] for face in result["faces"]] == [-1] + [0] * 4 + [
        1
    ] * 6 + [2] * 4 + [3]
    assert len(result["covers"]) == 32


@pytest.mark.parametrize(
    ("operation", "expected"),
    [
        ("add", {(0,): Fraction(3)}),
        ("multiply", {(2,): Fraction(1), (1,): Fraction(1)}),
    ],
)
def test_piecewise_arithmetic_on_segment(
    operation: str, expected: dict[tuple[int, ...], Fraction]
) -> None:
    output = _example(f"piecewise_polynomial.{operation}.compute")
    result = PiecewisePolynomialResult.model_validate_json(encode_strict_json(output))
    assert result.status == "COMPATIBLE"
    (piece,) = result.pieces
    assert piece.cell_id == "M0"
    assert _coefficient_map(piece.polynomial) == expected


def test_one_cell_zero_row_dimension_roundtrips_and_catalog_invokes() -> None:
    complex_value = polytopal_complex_closure((_interval(0, 1, "a"),))
    request = SplineDimensionRequest(complex=complex_value, degree=5, smoothness=1)

    result = spline_dimension(request)
    replayed = SplineDimensionResult.model_validate_json(
        encode_strict_json(result.model_dump(mode="json"))
    )

    assert result.compatibility_matrix.row_count == 0
    assert result.compatibility_matrix.column_count == 6
    assert result.rank == 0 and result.nullity == 6
    assert replayed == result
    invoked = invoke_operation(
        "polyhedral_complex.spline_dimension.compute",
        {
            "complex": complex_value.model_dump(mode="json"),
            "degree": 0,
            "smoothness": 0,
        },
        Catalog.open(),
    )
    assert invoked.output["nullity"] == 1 and invoked.output["rank"] == 0
