"""Exact contracts for bounded noncommutative polynomial powers."""

from __future__ import annotations

from fractions import Fraction
from itertools import product
from typing import Never

import pytest
from pydantic import ValidationError
from tests.math.free_algebras._matrix_oracle import RationalMatrix
from tests.math.free_algebras._matrix_oracle import evaluate as _evaluate
from tests.math.free_algebras._matrix_oracle import matrix_add as _matrix_add
from tests.math.free_algebras._matrix_oracle import matrix_multiply as _matrix_multiply
from tests.math.free_algebras._polynomials import coefficient_map as _coefficients
from tests.math.free_algebras._polynomials import polynomial as _polynomial

from jacobian.canonical import encode_strict_json
from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.free_algebras import operations
from jacobian.math.free_algebras._models import (
    FreeAlgebraPolynomial,
    FreeAlgebraPolynomialPowerRequest,
)
from jacobian.math.free_algebras._tools import TOOLS
from jacobian.math.free_algebras.operations import multiply, power_polynomial

OPERATION_ID = "free_algebra.polynomial.power.compute"


def test_zero_one_and_zero_polynomial_powers() -> None:
    alphabet = ("x", "y")
    polynomial = _polynomial(alphabet, {("x",): 2, ("y",): -1})
    zero = _polynomial(alphabet, {})

    assert power_polynomial(polynomial, 0) == _polynomial(alphabet, {(): 1})
    assert power_polynomial(polynomial, 1) == polynomial
    assert power_polynomial(zero, 9) == zero
    assert power_polynomial(_polynomial((), {(): 3}), 0) == _polynomial((), {(): 1})


@pytest.mark.parametrize("exponent", [3, 9])
def test_binary_powers_preserve_all_ordered_words(exponent: int) -> None:
    # The ninth power uses intermediate products beyond the public operand limit.
    alphabet = ("x", "y")
    polynomial = _polynomial(alphabet, {("x",): 1, ("y",): 1})
    words = product(alphabet, repeat=exponent)
    assert power_polynomial(polynomial, exponent) == _polynomial(
        alphabet, dict.fromkeys(words, 1)
    )


def test_product_allocation_admits_colliding_word_support() -> None:
    letter = "x" * 64
    polynomial = _polynomial(
        (letter,),
        {(letter,) * exponent: 1 for exponent in range(33)},
    )
    result = multiply(polynomial, polynomial).product
    assert result == _polynomial(
        (letter,), {(letter,) * n: 33 - abs(n - 32) for n in range(65)}
    )


def _matrix_power(matrix: RationalMatrix, exponent: int) -> RationalMatrix:
    identity: RationalMatrix = ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)))
    result = identity
    for _ in range(exponent):
        result = _matrix_multiply(result, matrix)
    return result


def test_power_agrees_with_independent_noncommutative_matrix_algebra() -> None:
    polynomial = _polynomial(("x", "y"), {("x",): 1, ("y",): 1})
    matrices = {
        "x": ((Fraction(0), Fraction(1)), (Fraction(0), Fraction(0))),
        "y": ((Fraction(0), Fraction(0)), (Fraction(1), Fraction(0))),
    }
    matrix_sum = _matrix_add(matrices["x"], matrices["y"])

    assert _evaluate(power_polynomial(polynomial, 5), matrices) == _matrix_power(
        matrix_sum, 5
    )


def test_exponent_limit_and_every_product_preflight_before_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    polynomial = _polynomial(("x",), {("x",): 1})
    assert _coefficients(power_polynomial(polynomial, 64)) == {("x",) * 64: Fraction(1)}
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        power_polynomial(polynomial, 65)
    assert (
        exc_info.value.errors()[0]["type"] == "free_algebra.polynomial_power_exponent"
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        power_polynomial(polynomial, True)
    assert (
        exc_info.value.errors()[0]["type"] == "free_algebra.polynomial_power_exponent"
    )
    with pytest.raises(ValidationError):
        FreeAlgebraPolynomialPowerRequest(polynomial=polynomial, exponent=65)

    alphabet = ("x", "y")
    coefficient_growth = _polynomial(
        alphabet, dict.fromkeys(product(alphabet, repeat=6), 10**31)
    )

    def unexpected_expansion(*args: object, **kwargs: object) -> Never:
        raise AssertionError("power convolution started before admission")

    monkeypatch.setattr(operations, "multiply_sparse", unexpected_expansion)
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        power_polynomial(coefficient_growth, 2)
    assert (
        exc_info.value.errors()[0]["type"] == "free_algebra.coefficient_growth_budget"
    )


def test_power_operation_json_and_catalog_result_round_trip() -> None:
    tool = next(tool for tool in TOOLS if tool.operation_id == OPERATION_ID)
    assert tool.request_type is FreeAlgebraPolynomialPowerRequest
    request = FreeAlgebraPolynomialPowerRequest.model_validate_json(
        encode_strict_json(tool.examples[0].input), strict=True
    )
    result = tool.run(request)
    restored = FreeAlgebraPolynomial.model_validate_json(
        encode_strict_json(result.model_dump(mode="json")), strict=True
    )
    assert restored == result
    assert _coefficients(restored) == {
        ("y", "y"): Fraction(1),
        ("y", "x"): Fraction(1),
        ("x", "y"): Fraction(1),
        ("x", "x"): Fraction(1),
    }


def test_result_word_length_is_preflighted_before_expansion() -> None:
    alphabet = ("a", "b")
    admitted = power_polynomial(_polynomial(alphabet, {("a",) * 32: 1}), 2)
    assert admitted == _polynomial(alphabet, {("a",) * 64: 1})

    request = FreeAlgebraPolynomialPowerRequest(
        polynomial=_polynomial(alphabet, {("a",) * 33: 1}), exponent=2
    )
    with pytest.raises(OperationResourceAdmissionError) as error:
        power_polynomial(request.polynomial, request.exponent)
    assert (
        error.value.errors()[0]["type"]
        == "free_algebra.power_result_word_length_budget"
    )
    assert error.value.errors()[0]["loc"] == ("polynomial",)
