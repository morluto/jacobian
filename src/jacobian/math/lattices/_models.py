"""Bounded contracts for exact lattice operations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Literal, Self

from pydantic import Field, WithJsonSchema, model_validator
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import PydanticCustomError

from jacobian._exact import ExactInteger
from jacobian._models import StrictModel
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.lattices._hnf_bounds import (
    MAX_HNF_COEFFICIENT_BITS,
    MAX_HNF_COLUMNS,
    MAX_HNF_INTERMEDIATE_BITS,
    MAX_HNF_ROWS,
    MAX_HNF_WORK_UNITS,
)
from jacobian.math.lattices._row_claims import (
    require_hermite_row_claim,
    require_lll_row_claim,
)
from jacobian.math.matrices.values import (
    MAX_MATRIX_DIMENSION,
    IntegerMatrix,
    RationalMatrix,
    RationalVectorSpaceBasis,
    integer_matrix_axis_schema,
    require_matrix_scalar_digits,
)

_MAX_LATTICE_INPUT_SCALAR_DIGITS = 256


def _validation_error(reason: str, message: str) -> PydanticCustomError:
    """Build a stable validation error owned by lattice models."""

    return PydanticCustomError(f"lattice.{reason}", message)


def _require_lattice_matrix_envelope(matrix: IntegerMatrix, *, label: str) -> None:
    """Admit one integer matrix into the lattice 32-axis computation envelope."""

    rows = len(matrix.entries)
    columns = matrix.column_count
    if (
        not rows
        or not columns
        or rows > MAX_MATRIX_DIMENSION
        or columns > MAX_MATRIX_DIMENSION
    ):
        raise _validation_error(
            "budget_exceeded",
            f"{label} dimensions are limited to {MAX_MATRIX_DIMENSION} rows and columns",
        )
    require_matrix_scalar_digits(
        matrix.entries,
        maximum=_MAX_LATTICE_INPUT_SCALAR_DIGITS,
        label=label,
    )


def _run_admission(admission: Callable[[], None], *, location: tuple[str, ...]) -> None:
    """Expose lattice envelope rejection through the domain API."""

    try:
        admission()
    except PydanticCustomError as exc:
        raise OperationDomainValidationError(
            location=location, code=exc.type, message=exc.message()
        ) from exc


def _hnf_matrix_schema() -> JsonSchemaValue:
    """Expose the distinct source and square-transformation axis bounds."""

    schema = integer_matrix_axis_schema(MAX_HNF_COLUMNS)
    schema["properties"]["row_count"]["maximum"] = MAX_HNF_ROWS
    schema["properties"]["entries"]["maxItems"] = MAX_HNF_ROWS
    return schema


class HermiteNormalFormRequest(StrictModel):
    """An integer matrix for row HNF, with H = U A and unimodular U.

    HNF-specific admission bounds the full augmented matrix [A | I],
    including coefficient growth and the square transformation.
    """

    matrix: Annotated[
        IntegerMatrix,
        WithJsonSchema(_hnf_matrix_schema()),
    ] = Field(
        description=(
            f"Nonempty integer matrix with at most {MAX_HNF_ROWS} rows, "
            f"{MAX_HNF_COLUMNS} columns, and 256 digits per scalar. HNF admission "
            "is shape-sensitive "
            "and bounds a deterministic fraction-free elimination, modular "
            "reduction, square transformation, and exact output using row-norm "
            f"minor bounds. At most {MAX_HNF_WORK_UNITS:,} scalar-operation "
            f"units, {MAX_HNF_INTERMEDIATE_BITS:,} bits per intermediate, and "
            f"{MAX_HNF_COEFFICIENT_BITS:,} retained coefficient bits are admitted."
        ),
    )

    @model_validator(mode="after")
    def require_scalar_envelope(self) -> Self:
        require_matrix_scalar_digits(
            self.matrix.entries,
            maximum=_MAX_LATTICE_INPUT_SCALAR_DIGITS,
            label="Hermite normal form input",
        )
        return self


class HermiteNormalFormResult(StrictModel):
    """Exact row HNF and its left unimodular transformation."""

    matrix: IntegerMatrix
    normal_form: IntegerMatrix
    transformation: IntegerMatrix
    relation: Literal["NORMAL_FORM_EQUALS_TRANSFORMATION_TIMES_MATRIX"] = (
        "NORMAL_FORM_EQUALS_TRANSFORMATION_TIMES_MATRIX"
    )

    @model_validator(mode="after")
    def require_compatible_shapes(self) -> Self:
        rows = len(self.normal_form.entries)
        if (
            self.matrix.row_count != rows
            or self.matrix.column_count != self.normal_form.column_count
        ):
            raise _validation_error(
                "hnf_source_shape",
                "normal form must retain the source matrix dimensions",
            )
        if len(self.transformation.entries) != rows:
            raise _validation_error(
                "hnf_transformation_rows",
                "HNF transformation must have one row per source row",
            )
        if any(len(row) != rows for row in self.transformation.entries):
            raise _validation_error(
                "hnf_transformation_square", "HNF transformation must be square"
            )
        if not (
            1 <= rows <= MAX_HNF_ROWS
            and 1 <= self.matrix.column_count <= MAX_HNF_COLUMNS
        ):
            raise _validation_error(
                "hnf_replay_axes", "row Hermite replay exceeds the admitted matrix axes"
            )
        require_matrix_scalar_digits(
            self.matrix.entries,
            maximum=_MAX_LATTICE_INPUT_SCALAR_DIGITS,
            label="Hermite normal form input",
        )
        require_hermite_row_claim(self.matrix, self.normal_form, self.transformation)
        return self


class LatticeReductionRequest(StrictModel):
    """One bounded integer row basis for exact LLL reduction.

    Row and column counts are at most ``MAX_MATRIX_DIMENSION``.
    """

    basis: Annotated[
        IntegerMatrix,
        WithJsonSchema(integer_matrix_axis_schema(MAX_MATRIX_DIMENSION)),
    ] = Field(
        description=(
            "Integer row basis whose row and column counts are at most "
            f"{MAX_MATRIX_DIMENSION}."
        ),
    )

    @model_validator(mode="after")
    def require_admitted_envelope(self) -> Self:
        _require_lattice_matrix_envelope(self.basis, label="basis input")
        return self


class LatticeReductionResult(StrictModel):
    """An exact reduced basis and its left transformation."""

    basis: IntegerMatrix
    reduced_basis: IntegerMatrix
    transformation: IntegerMatrix
    rank: int = Field(ge=0, le=MAX_MATRIX_DIMENSION)
    relation: Literal["REDUCED_BASIS_EQUALS_TRANSFORMATION_TIMES_BASIS"] = (
        "REDUCED_BASIS_EQUALS_TRANSFORMATION_TIMES_BASIS"
    )
    representation: Literal["INTEGER_ROW_BASIS"] = "INTEGER_ROW_BASIS"
    gram_mode: Literal["EXACT"] = "EXACT"
    delta: Literal["0.99"] = "0.99"
    eta: Literal["0.51"] = "0.51"

    @model_validator(mode="after")
    def require_reduction_dimensions(self) -> Self:
        rows = len(self.reduced_basis.entries)
        if (
            self.basis.row_count != rows
            or self.basis.column_count != self.reduced_basis.column_count
        ):
            raise _validation_error(
                "lll_source_shape",
                "reduced basis must retain the source basis dimensions",
            )
        if self.rank > min(rows, self.basis.column_count):
            raise _validation_error(
                "lll_rank_exceeds_shape",
                "LLL rank cannot exceed either source basis dimension",
            )
        if self.rank != sum(any(row) for row in self.reduced_basis.entries):
            raise _validation_error(
                "lll_rank_mismatch",
                "LLL rank must count the nonzero rows of the reduced basis",
            )
        if len(self.transformation.entries) != rows:
            raise _validation_error(
                "lll_transformation_rows",
                "LLL transformation must have one row per basis row",
            )
        if self.transformation.column_count != rows:
            raise _validation_error(
                "lll_transformation_square",
                "LLL transformation must be square by basis row count",
            )
        _require_lattice_matrix_envelope(self.basis, label="basis input")
        require_lll_row_claim(self.basis, self.reduced_basis, self.transformation)
        return self


# ---------------------------------------------------------------------------
# Integer-lattice structural operations
#
# An ``IntegerLattice`` represents a rank-``r`` lattice in ``ZZ^n`` by a
# full-row-rank integer basis matrix whose rows are basis vectors under the
# standard bilinear form.  The operations below are exact, deterministic, and
# bounded by ``MAX_MATRIX_DIMENSION`` and the per-scalar digit budget enforced
# by the request validators.
# ---------------------------------------------------------------------------


class IntegerLattice(StrictModel):
    """A rank-``r`` lattice in ``ZZ^n`` given by full-row-rank integer rows."""

    ambient_dimension: int = Field(ge=0, le=MAX_MATRIX_DIMENSION)
    basis: IntegerMatrix

    @model_validator(mode="after")
    def require_full_row_rank(self) -> Self:
        rows = len(self.basis.entries)
        columns = self.basis.column_count
        if columns != self.ambient_dimension:
            raise _validation_error(
                "basis_columns_mismatch", "basis columns must equal ambient_dimension"
            )
        if rows > self.ambient_dimension:
            raise _validation_error(
                "rank_exceeds_ambient",
                "lattice rank cannot exceed the ambient dimension",
            )
        require_matrix_scalar_digits(
            self.basis.entries,
            maximum=_MAX_LATTICE_INPUT_SCALAR_DIGITS,
            label="lattice basis",
        )
        return self


class RankGramRequest(StrictModel):
    """One integer lattice for rank, Gram matrix, and covolume."""

    lattice: IntegerLattice


class RankGramResult(StrictModel):
    """Exact rank, labelled Gram matrix ``G = B B^T``, and squared covolume."""

    lattice: IntegerLattice
    gram_matrix: IntegerMatrix
    squared_covolume: ExactInteger
    covolume_rational: bool
    relation: Literal["GRAM_EQUALS_BASIS_TIMES_BASIS_TRANSPOSE"] = (
        "GRAM_EQUALS_BASIS_TIMES_BASIS_TRANSPOSE"
    )
    gram_mode: Literal["EXACT"] = "EXACT"

    @property
    def rank(self) -> int:
        return len(self.lattice.basis.entries)

    @property
    def ambient_dimension(self) -> int:
        return self.lattice.ambient_dimension

    @model_validator(mode="after")
    def require_gram_shape(self) -> Self:
        if (
            len(self.gram_matrix.entries) != self.rank
            or self.gram_matrix.column_count != self.rank
        ):
            raise _validation_error(
                "gram_shape", "Gram matrix must be square on the lattice basis axis"
            )
        return self


class CanonicalBasisResult(StrictModel):
    """Canonical HNF basis of a lattice and its unimodular transformation."""

    lattice: IntegerLattice

    canonical_basis: IntegerMatrix
    transformation: IntegerMatrix
    rank: int = Field(ge=0, le=MAX_MATRIX_DIMENSION)
    relation: Literal["CANONICAL_BASIS_EQUALS_TRANSFORMATION_TIMES_BASIS"] = (
        "CANONICAL_BASIS_EQUALS_TRANSFORMATION_TIMES_BASIS"
    )


class DualRequest(StrictModel):
    """One integer lattice for dual-basis computation."""

    lattice: IntegerLattice


class DualResult(StrictModel):
    """Exact rational dual basis ``L^* = {x in span_Q(L) : <x,L> subset ZZ}``."""

    lattice: IntegerLattice

    dual_basis: RationalMatrix
    dual_gram: RationalMatrix
    relation: Literal["DUAL_BASIS_BASIS_PAIRING_IS_INTEGER"] = (
        "DUAL_BASIS_BASIS_PAIRING_IS_INTEGER"
    )


class SaturationResult(StrictModel):
    """Primitive closure ``sat(L) = span_Q(L) cap ZZ^n`` and its index."""

    lattice: IntegerLattice

    saturated_basis: IntegerMatrix
    inclusion_transform: IntegerMatrix
    saturation_index: ExactInteger = Field(ge=1)
    relation: Literal["SATURATED_BASIS_SPANS_PRIMITIVE_CLOSURE"] = (
        "SATURATED_BASIS_SPANS_PRIMITIVE_CLOSURE"
    )

    @model_validator(mode="after")
    def require_inclusion_shape(self) -> Self:
        rank = len(self.saturated_basis.entries)
        if len(self.inclusion_transform.entries) != rank or any(
            len(row) != rank for row in self.inclusion_transform.entries
        ):
            raise _validation_error(
                "saturation_inclusion_shape",
                "saturation inclusion must be square by lattice rank",
            )
        return self


class SublatticeIndexRequest(StrictModel):
    """An inclusion of a sublattice into a parent lattice.

    ``sublattice`` and ``parent`` are each full-row-rank integer bases, and
    ``embedding`` is the integer matrix ``E`` expressing every sublattice basis
    vector as an integer linear combination of the parent basis rows, i.e.
    ``sublattice = E @ parent``.
    """

    sublattice: IntegerLattice
    parent: IntegerLattice
    embedding: IntegerMatrix

    @model_validator(mode="after")
    def require_compatible_inclusion(self) -> Self:
        if self.sublattice.ambient_dimension != self.parent.ambient_dimension:
            raise _validation_error(
                "ambient_dimensions_mismatch",
                "sublattice and parent ambient dimensions must match",
            )
        if self.embedding.column_count != len(self.parent.basis.entries):
            raise _validation_error(
                "embedding_columns_mismatch",
                "embedding columns must match parent basis rows",
            )
        if len(self.embedding.entries) != len(self.sublattice.basis.entries):
            raise _validation_error(
                "embedding_rows_mismatch",
                "embedding rows must match sublattice basis rows",
            )
        return self


class SublatticeIndexResult(StrictModel):
    """Finite quotient invariant factors and the sublattice index."""

    sublattice: IntegerLattice
    parent: IntegerLattice
    embedding: IntegerMatrix
    index: ExactInteger | Literal["INFINITE"]
    invariant_factors: tuple[ExactInteger, ...] = Field(max_length=MAX_MATRIX_DIMENSION)
    free_rank: int = Field(ge=0, le=MAX_MATRIX_DIMENSION)
    relation: Literal["QUOTIENT_IS_DIRECT_SUM_OF_CYCLIC_GROUPS"] = (
        "QUOTIENT_IS_DIRECT_SUM_OF_CYCLIC_GROUPS"
    )


class DiscriminantGroupRequest(StrictModel):
    """One nondegenerate integer lattice for discriminant-group computation."""

    lattice: IntegerLattice


class DiscriminantGroupResult(StrictModel):
    """Finite abelian group ``L^*/L`` and the discriminant order ``|det G|``."""

    lattice: IntegerLattice
    discriminant_order: ExactInteger = Field(ge=1)
    invariant_factors: tuple[ExactInteger, ...] = Field(max_length=MAX_MATRIX_DIMENSION)
    relation: Literal["DISCRIMINANT_GROUP_EQUALS_DUAL_MOD_LATTICE"] = (
        "DISCRIMINANT_GROUP_EQUALS_DUAL_MOD_LATTICE"
    )


class OrthogonalComplementRequest(StrictModel):
    """One integer lattice whose orthogonal complement in ``QQ^n`` is sought."""

    lattice: IntegerLattice


class OrthogonalComplementResult(StrictModel):
    """A canonical rational basis for the orthogonal complement."""

    lattice: IntegerLattice

    complement_basis: RationalVectorSpaceBasis
    complement_rank: int = Field(ge=0, le=MAX_MATRIX_DIMENSION)
    relation: Literal["COMPLEMENT_BASIS_SPANS_ORTHOGONAL_COMPLEMENT"] = (
        "COMPLEMENT_BASIS_SPANS_ORTHOGONAL_COMPLEMENT"
    )

    @model_validator(mode="after")
    def require_rank_shape(self) -> Self:
        if self.complement_rank != len(self.complement_basis.vectors):
            raise _validation_error(
                "orthogonal_complement_rank",
                "complement rank must equal the number of basis vectors",
            )
        return self


class DirectSumRequest(StrictModel):
    """Two integer lattices to direct-sum."""

    first: IntegerLattice
    second: IntegerLattice


class OrthogonalSumRequest(StrictModel):
    """Two integer lattices to orthogonally sum."""

    first: IntegerLattice
    second: IntegerLattice


class DirectSumResult(StrictModel):
    """Block-coordinate direct sum of two lattices."""

    first: IntegerLattice
    second: IntegerLattice

    direct_sum_basis: IntegerMatrix
    ambient_dimension: int = Field(ge=0, le=MAX_MATRIX_DIMENSION)
    relation: Literal["DIRECT_SUM_IS_BLOCK_DIAGONAL_EMBEDDING"] = (
        "DIRECT_SUM_IS_BLOCK_DIAGONAL_EMBEDDING"
    )


class OrthogonalSumResult(StrictModel):
    """Block-diagonal orthogonal sum of two lattices under the standard form."""

    first: IntegerLattice
    second: IntegerLattice

    orthogonal_sum_basis: IntegerMatrix
    ambient_dimension: int = Field(ge=0, le=MAX_MATRIX_DIMENSION)
    relation: Literal["ORTHOGONAL_SUM_IS_BLOCK_DIAGONAL_GRAM"] = (
        "ORTHOGONAL_SUM_IS_BLOCK_DIAGONAL_GRAM"
    )


__all__ = [
    "CanonicalBasisResult",
    "DirectSumRequest",
    "DirectSumResult",
    "DiscriminantGroupRequest",
    "DiscriminantGroupResult",
    "DualRequest",
    "DualResult",
    "HermiteNormalFormRequest",
    "HermiteNormalFormResult",
    "IntegerLattice",
    "LatticeReductionRequest",
    "LatticeReductionResult",
    "OrthogonalComplementRequest",
    "OrthogonalComplementResult",
    "OrthogonalSumRequest",
    "OrthogonalSumResult",
    "RankGramRequest",
    "RankGramResult",
    "SaturationResult",
    "SublatticeIndexRequest",
    "SublatticeIndexResult",
]
