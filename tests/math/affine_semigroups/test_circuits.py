"""Exact tests for primitive circuits of integer configurations."""

from __future__ import annotations

import json
from itertools import combinations
from math import gcd, lcm

import pytest
from pydantic import ValidationError
from sympy import Matrix

from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.affine_semigroups import integer_configuration_circuits
from jacobian.math.affine_semigroups._models import (
    IntegerConfigurationCircuitsRequest,
    IntegerConfigurationCircuitsResult,
)
from jacobian.math.affine_semigroups._tools import TOOLS
from jacobian.math.matrices.values import IntegerMatrix


def _matrix(rows: list[list[int]]) -> IntegerMatrix:
    return IntegerMatrix(entries=tuple(tuple(row) for row in rows))


def _primitive_sign(vector: tuple[int, ...]) -> tuple[int, ...]:
    divisor = gcd(*vector)
    result = tuple(value // divisor for value in vector)
    return (
        tuple(-value for value in result)
        if next(x for x in result if x) < 0
        else result
    )


def _sympy_circuit_oracle(rows: list[list[int]]) -> tuple[tuple[int, ...], ...]:
    """Independent small-matrix enumeration using SymPy rational rank/nullspace."""
    n = len(rows[0])
    result: list[tuple[int, ...]] = []
    for size in range(1, n + 1):
        for support in combinations(range(n), size):
            submatrix = Matrix([[row[column] for column in support] for row in rows])
            # A unique dependence with no zero entries uses the entire support.
            kernel = submatrix.nullspace()
            if len(kernel) != 1 or any(value == 0 for value in kernel[0]):
                continue
            vector = kernel[0]
            den = lcm(*(int(value.q) for value in vector))
            primitive = _primitive_sign(tuple(int(value * den) for value in vector))
            full = [0] * n
            for column, value in zip(support, primitive, strict=True):
                full[column] = value
            result.append(tuple(full))
    return tuple(sorted(result))


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (
            [[1, 2, 3]],
            ((0, 3, -2), (2, -1, 0), (3, 0, -1)),
        ),
        (
            [[1, 0, -1], [0, 1, -1]],
            ((1, 1, 1),),
        ),
        (
            [[0, 1, 1]],
            ((0, 1, -1), (1, 0, 0)),
        ),
        ([[1, 0], [0, 1]], ()),
    ],
)
def test_circuits_have_expected_primitive_supports(
    rows: list[list[int]], expected: tuple[tuple[int, ...], ...]
) -> None:
    result = integer_configuration_circuits(_matrix(rows))
    assert result.circuits == expected
    assert result.circuits == _sympy_circuit_oracle(rows)


def test_each_result_replays_and_has_minimal_support() -> None:
    rows = [[1, 0, 1, 2], [0, 1, 1, 3]]
    result = integer_configuration_circuits(_matrix(rows))
    assert result.circuits == _sympy_circuit_oracle(rows)
    for vector in result.circuits:
        assert all(
            sum(row[column] * vector[column] for column in range(len(vector))) == 0
            for row in rows
        )
        assert gcd(*(abs(value) for value in vector)) == 1
        support = tuple(index for index, value in enumerate(vector) if value)
        for removed in support:
            proper = tuple(index for index in support if index != removed)
            assert Matrix(
                [[row[index] for index in proper] for row in rows]
            ).rank() == len(proper)


def test_circuits_are_covariant_under_row_unimodular_and_column_permutations() -> None:
    original = [[1, 0, -2], [0, 1, -3]]
    transformed = [[2, 1, -7], [1, 1, -5]]
    for rows in (original, transformed):
        assert integer_configuration_circuits(_matrix(rows)).circuits == ((2, 3, 1),)
    permuted = [[row[index] for index in (2, 0, 1)] for row in original]
    assert integer_configuration_circuits(_matrix(permuted)).circuits == ((1, 2, 3),)


def test_catalog_example_and_serialized_result_replay() -> None:
    tool = next(
        item
        for item in TOOLS
        if item.operation_id == "integer_configuration.circuits.compute"
    )
    request = IntegerConfigurationCircuitsRequest.model_validate_json(
        json.dumps(dict(tool.examples[0].input))
    )
    result = tool.run(request)
    assert isinstance(result, IntegerConfigurationCircuitsResult)
    assert result.circuits == _sympy_circuit_oracle([[1, 2, 3]])
    decoded = IntegerConfigurationCircuitsResult.model_validate_json(
        result.model_dump_json()
    )
    assert decoded == result
    assert decoded.configuration == request.configuration == _matrix([[1, 2, 3]])


def test_full_admitted_axis_and_input_limits_are_enforced() -> None:
    identity = _matrix(
        [[int(row == column) for column in range(12)] for row in range(12)]
    )
    assert integer_configuration_circuits(identity).circuits == ()
    too_many_columns = _matrix([[1] * 13])
    with pytest.raises(OperationResourceAdmissionError):
        integer_configuration_circuits(too_many_columns)
    with pytest.raises(OperationResourceAdmissionError):
        integer_configuration_circuits(_matrix([[10**8, 1]]))
    with pytest.raises(ValidationError):
        IntegerConfigurationCircuitsRequest.model_validate(
            {"configuration": {"entries": [[str(10**8), "1"]]}}
        )


def test_forged_native_matrix_is_bounded_before_revalidation_copy() -> None:
    forged = IntegerMatrix.model_construct(
        domain="ZZ",
        row_count=1,
        column_count=1,
        entries=((1 << 1_000_000,),),
    )
    with pytest.raises(OperationResourceAdmissionError):
        integer_configuration_circuits(forged)


@pytest.mark.parametrize(
    ("vector", "reason"), [((0, 0), "sign"), ((-1, 1), "sign"), ((1,), "axis_mismatch")]
)
def test_decoded_circuits_require_nonzero_normalized_vectors_on_the_column_axis(
    vector: tuple[int, ...], reason: str
) -> None:
    with pytest.raises(ValidationError) as error:
        IntegerConfigurationCircuitsResult(
            configuration=_matrix([[1, 1]]), circuits=(vector,)
        )
    assert error.value.errors()[0]["type"] == f"affine_semigroup.circuit_{reason}"
