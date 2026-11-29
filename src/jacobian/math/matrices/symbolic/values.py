"""Canonical polynomial-ring and rational-function matrix values."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Annotated, Any, Literal, Self

from pydantic import AfterValidator, Field, model_validator
from pydantic_core import PydanticCustomError

from jacobian._models import StrictModel, canonicalize_json_containers
from jacobian.math.polynomials.values import (
    PolynomialVariable,
    RationalFunction,
    RationalPolynomial,
)

MAX_SYMBOLIC_MATRIX_DIMENSION = 8
MAX_SYMBOLIC_VARIABLES = 8
MAX_SYMBOLIC_MATRIX_TERMS = 512


def _validation_error(reason: str, message: str) -> PydanticCustomError:
    return PydanticCustomError(f"matrix.{reason}", message)


def _distinct_variables(variables: tuple[str, ...]) -> tuple[str, ...]:
    if len(set(variables)) != len(variables):
        raise _validation_error(
            "budget_exceeded", "symbolic field variables must be unique"
        )
    return variables


_FieldVariables = Annotated[
    tuple[PolynomialVariable, ...],
    Field(min_length=0, max_length=MAX_SYMBOLIC_VARIABLES),
    AfterValidator(_distinct_variables),
]


def _bounded_raw_sequence(
    value: Any,
    *,
    maximum: int,
    label: str,
    read_item: Callable[[Any], Any] | None = None,
) -> Any:
    """Materialize a raw iterable only through the first forbidden item."""
    if isinstance(value, (str, bytes, Mapping)) or hasattr(value, "model_dump"):
        return value
    if isinstance(value, (list, tuple)):
        if len(value) > maximum:
            raise _validation_error(
                "budget_exceeded", f"{label} has at most {maximum} items"
            )
        if read_item is None:
            return tuple(value)
    try:
        iterator = iter(value)
    except TypeError:
        return value
    items: list[Any] = []
    for index, item in enumerate(iterator):
        if index == maximum:
            raise _validation_error(
                "budget_exceeded", f"{label} has at most {maximum} items"
            )
        items.append(item if read_item is None else read_item(item))
    return tuple(items)


def _require_raw_rational_function_matrix(data: Any) -> Any:
    """Bound raw matrix axes before nested rational functions are parsed."""
    if not isinstance(data, Mapping):
        return data
    data = dict(data)
    allowed = {"variables", "row_count", "column_count", "entries"}
    if set(data).difference(allowed):
        raise _validation_error(
            "shape_mismatch", "symbolic matrix contains unknown fields"
        )
    data["variables"] = _bounded_raw_sequence(
        data.get("variables", ()),
        maximum=MAX_SYMBOLIC_VARIABLES,
        label="symbolic variables",
    )
    entries = _bounded_raw_sequence(
        data.get("entries", ()),
        maximum=MAX_SYMBOLIC_MATRIX_DIMENSION,
        label="symbolic matrix rows",
        read_item=lambda row: _bounded_raw_sequence(
            row, maximum=MAX_SYMBOLIC_MATRIX_DIMENSION, label="symbolic matrix row"
        ),
    )
    if isinstance(entries, tuple):
        data.setdefault("row_count", len(entries))
        data.setdefault(
            "column_count",
            len(entries[0]) if entries and isinstance(entries[0], tuple) else 0,
        )
    data["entries"] = entries
    return canonicalize_json_containers(data)


class RationalFunctionMatrix(StrictModel):
    """One rectangular matrix over a multivariate rational-function field.

    Every entry is a canonical reduced numerator/denominator value over the
    declared ordered variables. For example, the former expression ``a*c`` is
    represented by one numerator term with exponents ``(1, 0, 1, ...)`` and a
    unit denominator; ``f/e`` is represented by numerator ``f`` and denominator
    ``e``. This preserves every element of ``QQ(t_1, ..., t_n)`` without parsing
    caller text with SymPy.
    """

    variables: _FieldVariables
    row_count: int = Field(ge=0, le=MAX_SYMBOLIC_MATRIX_DIMENSION)
    column_count: int = Field(ge=0, le=MAX_SYMBOLIC_MATRIX_DIMENSION)
    entries: tuple[tuple[RationalFunction, ...], ...] = Field(
        max_length=MAX_SYMBOLIC_MATRIX_DIMENSION,
    )

    @model_validator(mode="before")
    @classmethod
    def infer_axes_for_native_construction(cls, data: Any) -> Any:
        """Fill dimensions for existing in-process constructors."""
        return _require_raw_rational_function_matrix(data)

    @model_validator(mode="after")
    def require_rectangular_rows(self) -> Self:
        if len(self.entries) != self.row_count:
            raise _validation_error(
                "shape_mismatch", "matrix entries must match the declared row axis"
            )
        if any(len(row) != self.column_count for row in self.entries):
            raise _validation_error(
                "shape_mismatch",
                "matrix entries must match the declared column axis",
            )
        values = tuple(value for row in self.entries for value in row)
        if any(value.variables != self.variables for value in values):
            raise _validation_error(
                "budget_exceeded",
                "every symbolic matrix entry must use the declared ordered field",
            )
        term_count = sum(
            len(value.numerator.terms) + len(value.denominator.terms)
            for value in values
        )
        if term_count > MAX_SYMBOLIC_MATRIX_TERMS:
            raise _validation_error(
                "budget_exceeded",
                "symbolic matrix exceeds the 512-term operation budget",
            )
        return self


class RationalFunctionVector(StrictModel):
    """A vector with an explicit rational-function field and ordered axis."""

    variables: _FieldVariables
    dimension: int = Field(ge=0, le=MAX_SYMBOLIC_MATRIX_DIMENSION)
    entries: tuple[RationalFunction, ...] = Field(
        max_length=MAX_SYMBOLIC_MATRIX_DIMENSION
    )

    @model_validator(mode="before")
    @classmethod
    def infer_dimension_for_native_construction(cls, data: Any) -> Any:
        return canonicalize_json_containers(_bounded_raw_vector(data))

    @model_validator(mode="after")
    def require_axis_and_field(self) -> Self:
        if len(self.entries) != self.dimension:
            raise _validation_error(
                "shape_mismatch", "vector entries must match its axis"
            )
        if any(value.variables != self.variables for value in self.entries):
            raise _validation_error(
                "shape_mismatch", "vector entries must use its field"
            )
        return self

    def __len__(self) -> int:
        return self.dimension

    def __getitem__(self, index: int) -> RationalFunction:
        return self.entries[index]

    def __iter__(self) -> Iterator[RationalFunction]:  # type: ignore[override]
        return iter(self.entries)


def _bounded_raw_vector(value: Any) -> Any:
    """Bound one raw vector before its rational-function entries are parsed."""
    if not isinstance(value, Mapping):
        return _bounded_raw_sequence(
            value,
            maximum=MAX_SYMBOLIC_MATRIX_DIMENSION,
            label="basis vector entries",
        )
    value = dict(value)
    if set(value).difference({"variables", "dimension", "entries"}):
        raise _validation_error(
            "shape_mismatch", "rational-function vector contains unknown fields"
        )
    value["variables"] = _bounded_raw_sequence(
        value.get("variables", ()),
        maximum=MAX_SYMBOLIC_VARIABLES,
        label="basis vector variables",
    )
    value["entries"] = _bounded_raw_sequence(
        value.get("entries", ()),
        maximum=MAX_SYMBOLIC_MATRIX_DIMENSION,
        label="basis vector entries",
    )
    if isinstance(value["entries"], tuple):
        value.setdefault("dimension", len(value["entries"]))
    return value


class RationalFunctionVectorBasis(StrictModel):
    """A finite family of vectors sharing one ordered coordinate axis.

    ``vectors`` is the explicit basis-vector axis; ``vector_dimension`` is the
    coordinate axis carried by every member.  Keeping both axes makes an empty
    kernel basis unambiguous as well.
    """

    variables: _FieldVariables
    vector_dimension: int = Field(ge=0, le=MAX_SYMBOLIC_MATRIX_DIMENSION)
    vectors: tuple[RationalFunctionVector, ...] = Field(
        max_length=MAX_SYMBOLIC_MATRIX_DIMENSION
    )

    @model_validator(mode="before")
    @classmethod
    def require_bounded_raw_basis(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        data = dict(data)
        data["variables"] = _bounded_raw_sequence(
            data.get("variables", ()),
            maximum=MAX_SYMBOLIC_VARIABLES,
            label="vector basis variables",
        )
        data["vectors"] = _bounded_raw_sequence(
            data.get("vectors", ()),
            maximum=MAX_SYMBOLIC_MATRIX_DIMENSION,
            label="vector basis vectors",
            read_item=_bounded_raw_vector,
        )
        return canonicalize_json_containers(data)

    @model_validator(mode="after")
    def require_shared_axis(self) -> Self:
        if any(
            vector.variables != self.variables
            or vector.dimension != self.vector_dimension
            for vector in self.vectors
        ):
            raise _validation_error(
                "shape_mismatch",
                "basis vectors must use the declared field and coordinate axis",
            )
        return self

    def __len__(self) -> int:
        return len(self.vectors)

    def __getitem__(self, index: int) -> RationalFunctionVector:
        return self.vectors[index]

    def __iter__(self) -> Iterator[RationalFunctionVector]:  # type: ignore[override]
        return iter(self.vectors)


class RationalPolynomialMatrix(StrictModel):
    """A rectangular matrix over QQ[t], including its empty ordered axes.

    Entries reuse the polynomial owner's canonical values. This carrier never
    silently embeds the coefficient ring in its field of fractions.
    """

    domain: Literal["QQ"] = "QQ"
    variables: tuple[PolynomialVariable, ...] = Field(min_length=1, max_length=1)
    row_count: int = Field(ge=0, le=8192)
    column_count: int = Field(ge=0, le=8192)
    entries: tuple[
        Annotated[tuple[RationalPolynomial, ...], Field(max_length=8192)], ...
    ] = Field(max_length=8192)

    @model_validator(mode="after")
    def require_shape_and_ring(self) -> Self:
        if len(self.entries) != self.row_count or any(
            len(row) != self.column_count for row in self.entries
        ):
            raise ValueError("polynomial entries must match the declared matrix axes")
        if any(
            entry.variables != self.variables for row in self.entries for entry in row
        ):
            raise ValueError("every polynomial must belong to the matrix's QQ[t] ring")
        return self


__all__ = [
    "RationalFunctionMatrix",
    "RationalFunctionVector",
    "RationalFunctionVectorBasis",
    "RationalPolynomialMatrix",
]
