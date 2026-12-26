"""Exact wide-coordinate spline interfaces shared by native and dispatch tests."""

from fractions import Fraction
from math import comb
from typing import Any, NoReturn

import pytest

from jacobian._exact import CanonicalRational
from jacobian.canonical import encode_strict_json
from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.dispatch import invoke_operation
from jacobian.math.geometry.polytopes._models import (
    RationalCoordinateSpace,
    RationalPolytopeVertex,
    RationalVPolytope,
)
from jacobian.math.geometry.polytopes.complexes import _spline as spline_kernel
from jacobian.math.geometry.polytopes.complexes._models import (
    PolytopalComplexClosureResult,
    SplineDimensionRequest,
    SplineDimensionResult,
)
from jacobian.math.geometry.polytopes.complexes.operations import (
    polytopal_complex_closure,
    spline_dimension,
)
from jacobian.math.matrices.operations import product_result
from jacobian.math.matrices.values import RationalMatrix

OPERATION = "polyhedral_complex.spline_dimension.compute"


@pytest.fixture(scope="module")
def wide_spline_complex() -> PolytopalComplexClosureResult:
    """Two 4-simplices on opposite sides of one dense rational 3-facet."""
    n = 10**31
    points = [
        tuple(
            Fraction(n + 17 * i + 3 * j + 1, n + 13 * i + 7 * j + 19 + j * i * i)
            for j in range(4)
        )
        for i in range(4)
    ]
    apices = [
        tuple(points[0][j] + (sign if j == 0 else 0) for j in range(4))
        for sign in (-1, 1)
    ]
    return polytopal_complex_closure(
        tuple(
            RationalVPolytope(
                space=RationalCoordinateSpace(axes=("x", "y", "z", "w")),
                vertices=tuple(
                    RationalPolytopeVertex(
                        vertex_id=f"{cell}-{index}",
                        coordinates=tuple(
                            CanonicalRational.from_fraction(v) for v in point
                        ),
                    )
                    for index, point in enumerate([*points, apex])
                ),
            )
            for cell, apex in enumerate(apices)
        )
    )


@pytest.mark.parametrize("degree,smoothness", [(4, 3), (5, 4), (3, 4), (1, -1)])
def test_wide_dimension_retains_exact_two_cell_space(
    wide_spline_complex: PolytopalComplexClosureResult, degree: int, smoothness: int
) -> None:
    request = SplineDimensionRequest(
        complex=wide_spline_complex, degree=degree, smoothness=smoothness
    )
    result = spline_dimension(request)
    assert (result.complex, result.degree, result.smoothness) == (
        wide_spline_complex,
        degree,
        smoothness,
    )
    if (degree, smoothness) == (4, 3):
        dispatched = invoke_operation(
            OPERATION, request.model_dump(mode="json"), Catalog.open()
        )
        assert dispatched.output == result.model_dump(mode="json")
    monomials = comb(4 + degree, degree)
    multiples = comb(4 + degree - smoothness - 1, 4) if degree > smoothness else 0
    expected_rank = monomials - multiples if smoothness >= 0 else 0
    # The difference of the two pieces must be ell**(r+1) times an arbitrary
    # polynomial of degree <= d-r-1. Multiplication by ell**(r+1) is injective.
    assert result.rank == expected_rank
    assert result.nullity == 2 * monomials - expected_rank
    replayed = SplineDimensionResult.model_validate_json(
        encode_strict_json(result.model_dump(mode="json"))
    )
    assert replayed == result
    # A global constant has the same coefficient on both cells and must be
    # annihilated by the transported compatibility matrix, unchanged.
    constant = RationalMatrix(
        row_count=2 * monomials,
        column_count=1,
        entries=tuple(
            (CanonicalRational(num=int(not any(exponents)), den=1),)
            for _, exponents in replayed.coefficient_axis
        ),
    )
    assert all(
        sum(
            entry.as_fraction() * scalar[0].as_fraction()
            for entry, scalar in zip(row, constant.entries, strict=True)
        )
        == 0
        for row in replayed.compatibility_matrix.entries
    )
    if degree < 4:
        # The general matrix-product consumer admits <=128 columns and
        # <=256-digit entries, so consume the degree-3 and empty results.
        product = product_result(replayed.compatibility_matrix, constant)
        assert all(entry.num == 0 for row in product.product.entries for entry in row)


def test_dimension_refuses_source_growth_before_expansion(
    wide_spline_complex: PolytopalComplexClosureResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = SplineDimensionRequest(
        complex=wide_spline_complex, degree=4, smoothness=3
    )
    # Two 70-column cells, one interface with 70 - 1 independent constraints.
    digits, storage, output = spline_kernel._admit_spline_dimension_height(
        wide_spline_complex, 4, 3, 140, 69
    )
    limits = {
        "MAX_SPLINE_DIMENSION_INTERMEDIATE_DIGITS": digits,
        "MAX_SPLINE_DIMENSION_INTERMEDIATE_BYTES": storage,
        "MAX_SPLINE_DIMENSION_OUTPUT_DIGITS": output,
    }
    with monkeypatch.context() as exact:
        for limit, bound in limits.items():
            exact.setattr(spline_kernel, limit, bound)
        assert spline_dimension(request).nullity == 71

    def unexpected_expansion(*args: Any, **kwargs: Any) -> NoReturn:
        pytest.fail(
            "source refusal must precede closed-form power/remainder construction"
        )

    catalog = Catalog.open()
    monkeypatch.setattr(spline_kernel, "_spline_linear_powers", unexpected_expansion)
    monkeypatch.setattr(spline_kernel, "_spline_facet_remainders", unexpected_expansion)
    payload = request.model_dump(mode="json")
    for limit, bound in limits.items():
        suffix = "output" if limit.endswith("OUTPUT_DIGITS") else "height"
        code = f"polytopal_complex.spline_dimension_{suffix}"
        with monkeypatch.context() as below:
            below.setattr(spline_kernel, limit, bound - 1)
            with pytest.raises(OperationResourceAdmissionError) as native:
                spline_dimension(request)
            with pytest.raises(OperationResourceAdmissionError) as dispatched:
                invoke_operation(OPERATION, payload, catalog)
            assert native.value.errors()[0]["type"] == code, limit
            assert dispatched.value.errors()[0]["type"] == code, limit
