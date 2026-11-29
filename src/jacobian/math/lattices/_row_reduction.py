"""Exact row Hermite and lattice basis reduction."""

from __future__ import annotations

from typing import Any

from jacobian.catalog.models import MathTool, OperationExample
from jacobian.math.lattices._models import (
    HermiteNormalFormRequest,
    HermiteNormalFormResult,
    LatticeReductionRequest,
    LatticeReductionResult,
)
from jacobian.math.lattices.operations import hermite_normal_form, reduce_basis
from jacobian.math.matrices.values import IntegerMatrix


def _integer_matrix(value: Any) -> IntegerMatrix:
    return IntegerMatrix(
        entries=tuple(
            tuple(int(value[row, column]) for column in range(value.ncols()))
            for row in range(value.nrows())
        )
    )


def compute_hermite_normal_form(
    request: HermiteNormalFormRequest,
) -> HermiteNormalFormResult:
    integer_entries = [list(row) for row in request.matrix.entries]
    normal_form, transformation = hermite_normal_form(integer_entries)
    return HermiteNormalFormResult(
        matrix=request.matrix,
        normal_form=_integer_matrix(normal_form),
        transformation=_integer_matrix(transformation),
    )


def reduce_lattice_basis(
    request: LatticeReductionRequest,
) -> LatticeReductionResult:
    entries = [list(row) for row in request.basis.entries]
    reduced, transformation, rank = reduce_basis(entries)
    return LatticeReductionResult(
        basis=request.basis,
        reduced_basis=_integer_matrix(reduced),
        transformation=_integer_matrix(transformation),
        rank=rank,
    )


LLL_REDUCTION_OPERATION: MathTool[LatticeReductionRequest, LatticeReductionResult] = (
    MathTool(
        operation_id="lattice.basis.reduce",
        title="Reduce an exact integer lattice basis",
        description=(
            "Reduce a bounded exact integer row basis and return the retained "
            "source basis with its exact left transformation."
        ),
        request_type=LatticeReductionRequest,
        result_type=LatticeReductionResult,
        run=reduce_lattice_basis,
        tags=("lattice", "lll", "exact-integer", "bounded"),
        examples=(
            OperationExample(
                name="unit_basis",
                description="Reduce the one-dimensional unit basis.",
                input={"basis": {"entries": [["1"]]}},
            ),
        ),
    )
)


HERMITE_NORMAL_FORM_OPERATION: MathTool[
    HermiteNormalFormRequest,
    HermiteNormalFormResult,
] = MathTool(
    operation_id="lattice.hermite_normal_form.compute",
    title="Compute an exact row Hermite normal form",
    description=(
        "Compute H and U for one bounded integer matrix, retaining A so that "
        "the serialized result retains the relation H = U A."
    ),
    discovery_terms=(
        "integer row lattice membership canonical basis",
        "integer column lattice via transpose",
        "integer multipliers lattice vector membership witness",
        "unimodular row transformation",
    ),
    request_type=HermiteNormalFormRequest,
    result_type=HermiteNormalFormResult,
    run=compute_hermite_normal_form,
    tags=(
        "lattice",
        "matrix",
        "integer",
        "hermite-normal-form",
    ),
    examples=(
        OperationExample(
            name="unit_matrix",
            description="Compute the row HNF of the one-by-one unit matrix.",
            input={"matrix": {"entries": [["1"]]}},
        ),
    ),
)
