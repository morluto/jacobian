"""Exact inverses, source retention and operation-specific input bounds."""

from __future__ import annotations

from fractions import Fraction
from random import Random
from typing import Any

import pytest
from tests.error_assertions import error_code

from jacobian.catalog.models import MathTool, OperationDomainValidationError
from jacobian.math.matrices._operation_models import MatrixInverseResult
from jacobian.math.matrices._tools import TOOLS
from jacobian.math.matrices.operations import inverse_result
from jacobian.math.matrices.values import (
    MAX_EXACT_LINEAR_MATRIX_AXIS,
    MAX_INTEGER_MATRIX_ORDER,
    IntegerMatrix,
)


def _operation(operation_id: str) -> MathTool[Any, Any]:
    return next(tool for tool in TOOLS if tool.operation_id == operation_id)


def _run_inverse(entries: list[list[int]]) -> MatrixInverseResult:
    operation = _operation("matrix.inverse.compute")
    request = operation.request_type.model_validate({"matrix": {"entries": entries}})
    result = operation.run(request)
    assert isinstance(result, MatrixInverseResult)
    assert result.matrix == request.matrix
    return result


def _random_unimodular(random: Random, size: int) -> list[list[int]]:
    matrix = _identity_entries(size)
    for _ in range(size * 6):
        i, j = random.randrange(size), random.randrange(size)
        if i == j:
            if random.random() < 0.5:
                matrix[i] = [-value for value in matrix[i]]
            continue
        factor = random.randint(-5, 5)
        matrix[i] = [
            value + factor * other
            for value, other in zip(matrix[i], matrix[j], strict=True)
        ]
    if random.random() < 0.5:
        a, b = random.randrange(size), random.randrange(size)
        matrix[a], matrix[b] = matrix[b], matrix[a]
    return matrix


def _multiply(
    left: tuple[tuple[Fraction, ...], ...],
    right: tuple[tuple[Fraction, ...], ...],
) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(
        tuple(
            sum(
                (
                    left[row][index] * right[index][column]
                    for index in range(len(right))
                ),
                Fraction(0),
            )
            for column in range(len(right[0]))
        )
        for row in range(len(left))
    )


def _fraction_entries(entries: list[list[int]]) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(tuple(Fraction(value) for value in row) for row in entries)


def _result_entries(result: MatrixInverseResult) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(
        tuple(value.as_fraction() for value in row) for row in result.inverse.entries
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ([[1, 1], [0, 1]], ((1, -1), (0, 1))),
        ([[0, 1], [1, 0]], ((0, 1), (1, 0))),
        ([[2, 0], [0, 1]], ((Fraction(1, 2), 0), (0, 1))),
    ],
)
def test_exact_two_sided_inverse(
    source: list[list[int]], expected: tuple[tuple[int | Fraction, ...], ...]
) -> None:
    inverse = _result_entries(_run_inverse(source))
    assert inverse == expected
    matrix = _fraction_entries(source)
    identity = _fraction_entries(_identity_entries(2))
    assert _multiply(matrix, inverse) == _multiply(inverse, matrix) == identity


@pytest.mark.parametrize("size", [1, 2, 3, 4, 5])
def test_inverse_operation_round_trips_random_unimodular_matrices(size: int) -> None:
    random = Random(1127 + size)
    identity = _fraction_entries(_identity_entries(size))
    for _ in range(20):
        source = _random_unimodular(random, size)
        inverse = _result_entries(_run_inverse(source))
        source_fraction = _fraction_entries(source)
        assert _multiply(source_fraction, inverse) == identity
        assert _multiply(inverse, source_fraction) == identity


def test_inverse_result_accepts_order_33_integer_matrix() -> None:
    """The inverse operation owns the widened integer-matrix envelope."""

    entries = _identity_entries(33)
    matrix = IntegerMatrix.model_validate({"entries": entries})
    assert _result_entries(inverse_result(matrix)) == _fraction_entries(entries)


def test_inverse_operation_rejects_empty_matrix() -> None:
    with pytest.raises(ValueError):
        _run_inverse([])


def test_inverse_operation_rejects_non_square_matrices() -> None:
    with pytest.raises(ValueError):
        _run_inverse([[1, 0]])


def test_inverse_operation_rejects_singular_matrices() -> None:
    with pytest.raises(OperationDomainValidationError) as exc:
        _run_inverse([[1, 2], [2, 4]])
    assert error_code(exc.value) == "matrix.singular_matrix"


def test_flint_inverse_exceeds_shared_integer_matrix_order() -> None:
    order = 80
    source = [
        [int(row == column or column == row + 1) for column in range(order)]
        for row in range(order)
    ]

    inverse = _result_entries(_run_inverse(source))

    expected = tuple(
        tuple(
            Fraction((-1) ** (column - row)) if column >= row else Fraction(0)
            for column in range(order)
        )
        for row in range(order)
    )
    assert inverse == expected


def _identity_entries(order: int) -> list[list[int]]:
    return [[int(row == column) for column in range(order)] for row in range(order)]


def test_inverse_admits_sparse_identity_with_tiny_output() -> None:
    source = _identity_entries(100)
    assert _result_entries(_run_inverse(source)) == _fraction_entries(source)


def test_inverse_admits_diagonal_max_height_output() -> None:
    order = 100
    diagonal = 10**255
    source = [
        [diagonal if row == column else 0 for column in range(order)]
        for row in range(order)
    ]

    inverse = _result_entries(_run_inverse(source))
    expected = tuple(
        tuple(
            Fraction(1, 10**255) if row == column else Fraction(0)
            for column in range(order)
        )
        for row in range(order)
    )
    assert inverse == expected


def test_inverse_admits_bounded_rank_one_update() -> None:
    order = 100
    height = 10**255
    vector = tuple(height if index % 2 == 0 else -height for index in range(order))
    source = [
        [(1 if row == column else 0) + vector[column] for column in range(order)]
        for row in range(order)
    ]

    inverse = _result_entries(_run_inverse(source))
    expected = tuple(
        tuple(
            Fraction((1 if row == column else 0) - vector[column])
            for column in range(order)
        )
        for row in range(order)
    )

    assert inverse == expected


def test_inverse_rejects_dense_output_work_before_backend() -> None:
    order = 128
    tall = 10**99
    source = [[tall] * order for _ in range(order)]

    with pytest.raises(ValueError) as exc_info:
        _run_inverse(source)
    assert error_code(exc_info.value) == "matrix.budget_exceeded"


def _entry_axis_limit(schema: dict[str, Any], field: str) -> int:
    field_schema = schema["properties"][field]
    entries = field_schema.get("properties", {}).get("entries")
    if entries is None:
        reference = field_schema["$ref"]
        name = reference.rsplit("/", 1)[-1]
        entries = schema["$defs"][name]["properties"]["entries"]
    return int(entries["maxItems"])


def test_inverse_reuses_canonical_integer_matrix() -> None:
    from jacobian.math.matrices._operation_models import (
        NonsingularIntegerMatrixRequest,
    )
    from jacobian.math.matrices._tools import compute_inverse

    matrix = IntegerMatrix.model_validate({"entries": [[1, 0], [0, 1]]})
    request = NonsingularIntegerMatrixRequest(matrix=matrix)

    assert request.matrix is matrix
    inverse = _result_entries(compute_inverse(request))
    assert inverse == ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)))


def test_integer_requests_keep_operation_specific_envelopes() -> None:
    from pydantic import ValidationError

    from jacobian.math.lattices._models import (
        HermiteNormalFormRequest,
        LatticeReductionRequest,
    )
    from jacobian.math.lattices._row_reduction import (
        compute_hermite_normal_form,
        reduce_lattice_basis,
    )
    from jacobian.math.matrices._operation_models import (
        IntegerMatrixRequest,
        NonsingularIntegerMatrixRequest,
        SquareIntegerMatrixRequest,
    )

    order = 33
    entries = _identity_entries(order)
    matrix = IntegerMatrix.model_validate({"entries": entries})
    inverse_request = NonsingularIntegerMatrixRequest(matrix=matrix)

    assert len(matrix.entries) == order
    assert inverse_request.matrix is matrix

    assert IntegerMatrixRequest.model_validate({"matrix": {"entries": entries}})
    assert IntegerMatrixRequest(matrix=matrix).matrix is matrix
    with pytest.raises(ValidationError):
        SquareIntegerMatrixRequest.model_validate({"matrix": {"entries": entries}})
    with pytest.raises(ValidationError):
        SquareIntegerMatrixRequest(matrix=matrix)
    with pytest.raises(ValidationError):
        LatticeReductionRequest.model_validate({"basis": {"entries": entries}})
    with pytest.raises(ValidationError):
        LatticeReductionRequest(basis=matrix)
    assert (
        HermiteNormalFormRequest.model_validate({"matrix": {"entries": entries}}).matrix
        == matrix
    )
    assert HermiteNormalFormRequest(matrix=matrix).matrix is matrix

    with pytest.raises(OperationDomainValidationError) as exc_info:
        reduce_lattice_basis(LatticeReductionRequest.model_construct(basis=matrix))
    assert exc_info.value.errors()[0]["type"] == "lattice.budget_exceeded"
    hermite = compute_hermite_normal_form(
        HermiteNormalFormRequest.model_construct(matrix=matrix)
    )
    assert hermite.normal_form == matrix
    assert hermite.transformation == matrix

    inverse_schema = _operation(
        "matrix.inverse.compute"
    ).request_type.model_json_schema()
    square_schema = SquareIntegerMatrixRequest.model_json_schema()
    integer_schema = IntegerMatrixRequest.model_json_schema()
    lattice_schema = LatticeReductionRequest.model_json_schema()
    hermite_schema = HermiteNormalFormRequest.model_json_schema()
    assert _entry_axis_limit(inverse_schema, "matrix") == 128
    assert _entry_axis_limit(square_schema, "matrix") == 32
    assert _entry_axis_limit(integer_schema, "matrix") == MAX_EXACT_LINEAR_MATRIX_AXIS
    assert _entry_axis_limit(lattice_schema, "basis") == 32
    assert _entry_axis_limit(hermite_schema, "matrix") == 256
    assert (
        IntegerMatrix.model_json_schema()["properties"]["entries"]["maxItems"]
        == MAX_INTEGER_MATRIX_ORDER
    )
