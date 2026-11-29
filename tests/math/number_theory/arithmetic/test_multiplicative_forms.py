"""Known-answer and adversarial tests for integer multiplicative normal forms."""

from itertools import product
from math import isqrt, prod
from typing import Any

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.number_theory.arithmetic._multiplicative_forms import (
    NonnegativeIntegerRequest,
    PrimeExponentRow,
)
from jacobian.math.number_theory.arithmetic.operations import (
    k_free_decomposition,
    normalized_quadratic_radical,
    perfect_power_profile,
    squarefree_decomposition,
)
from jacobian.math.number_theory.arithmetic.values import IntegerValue


def _check_prime_rows(rows: tuple[PrimeExponentRow, ...], n: int) -> None:
    bases = [row.prime for row in rows]
    assert bases == sorted(set(bases))
    for prime in bases:
        assert prime >= 2 and all(prime % d for d in range(2, isqrt(prime) + 1))
    assert all(row.power > 0 for row in rows)
    assert prod(row.prime**row.power for row in rows) == abs(n)


def test_perfect_power_returns_the_maximal_exponent_of_each_signed_value() -> None:
    for n in (*range(-144, 145), -729, 729, 4096):
        result = perfect_power_profile(IntegerValue(value=n))
        if abs(n) <= 1:
            assert (
                result.kind == {-1: "NEGATIVE_UNIT", 0: "ZERO", 1: "POSITIVE_UNIT"}[n]
            )
            assert (result.base, result.exponent, result.reconstruction) == (
                None,
                None,
                None,
            )
            assert result.factors == () and not result.is_nontrivial_perfect_power
            continue
        # Enumerate candidate powers directly, independently of factorization.
        exponent, base = max(
            [(1, n)]
            + [
                (e, b)
                for magnitude in range(2, isqrt(abs(n)) + 1)
                for b in [magnitude if n > 0 else -magnitude]
                for e in range(2, abs(n).bit_length())
                if b**e == n
            ]
        )
        assert result.kind == "NONUNIT"
        assert (result.base, result.exponent, result.reconstruction) == (
            base,
            exponent,
            n,
        )
        assert result.is_nontrivial_perfect_power == (exponent > 1)
        _check_prime_rows(result.factors, n)


def test_decompositions_extract_the_largest_dividing_power() -> None:
    for n, k in product((*range(-144, 145), 2**5 * 3**4), range(2, 7)):
        value = IntegerValue(value=n)
        result = k_free_decomposition(value, k)
        if abs(n) <= 1:
            assert result.kind == ("UNIT" if n else "ZERO")
            assert (
                result.base,
                result.cofactor,
                result.reconstruction,
                result.factors,
            ) == (None, None, None, ())
        else:
            base = max(a for a in range(1, isqrt(abs(n)) + 1) if n % a**k == 0)
            assert result.kind == "NONUNIT"
            assert (result.base, result.cofactor, result.reconstruction) == (
                base,
                n // base**k,
                n,
            )
            _check_prime_rows(result.factors, n)
        if k == 2:
            square = squarefree_decomposition(value)
            assert (
                square.kind,
                square.square_factor,
                square.squarefree_part,
                square.reconstruction,
                square.factors,
            ) == (
                result.kind,
                result.base,
                result.cofactor,
                result.reconstruction,
                result.factors,
            )


@pytest.mark.parametrize("k", [None, True, 1, 2.0, 2.5, "3", 1001])
def test_k_free_rejects_invalid_degrees_at_the_native_boundary(k: Any) -> None:
    for value in (0, 1, 8):
        with pytest.raises(OperationDomainValidationError) as caught:
            k_free_decomposition(IntegerValue(value=value), k)
        assert caught.value.errors()[0]["type"] == "arithmetic.k_out_of_range"


def test_zero_and_unit_tags_exclude_a_nonunit_reconstruction() -> None:
    for n in (-1, 0, 1):
        value = IntegerValue(value=n)
        for result in (
            perfect_power_profile(value),
            k_free_decomposition(value, 2),
            squarefree_decomposition(value),
        ):
            raw = result.model_dump()
            for supplied in (n, 72):
                with pytest.raises(ValidationError) as caught:
                    type(result).model_validate(raw | {"reconstruction": supplied})
                assert (
                    caught.value.errors()[0]["type"]
                    == "arithmetic.unexpected_reconstruction"
                )


def test_nonunit_forms_require_a_nonunit_and_increasing_prime_rows() -> None:
    value = IntegerValue(value=72)
    for result in (
        perfect_power_profile(value),
        k_free_decomposition(value, 2),
        squarefree_decomposition(value),
    ):
        raw = result.model_dump()
        rows = raw["factors"]
        for mutation in (
            {"factors": ()},
            {"factors": rows[::-1]},
            {"factors": (rows[0], rows[0])},
            {"factors": ({"prime": 1, "power": 1},)},
            {"factors": ({"prime": 2, "power": 0},)},
            {"reconstruction": 0},
            {"reconstruction": 1},
            {"reconstruction": -1},
        ):
            with pytest.raises(ValidationError):
                type(result).model_validate(raw | mutation)
    for n in (72, -64):
        profile = perfect_power_profile(IntegerValue(value=n))
        with pytest.raises(ValidationError) as caught:
            type(profile).model_validate(
                profile.model_dump()
                | {
                    "is_nontrivial_perfect_power": not profile.is_nontrivial_perfect_power
                }
            )
        assert caught.value.errors()[0]["type"] == "arithmetic.perfect_power_nontrivial"


class TestNormalizedQuadraticRadical:
    def test_zero(self) -> None:
        result = normalized_quadratic_radical(IntegerValue(value=0))
        assert result.kind == "ZERO"
        assert result.coefficient == 0
        assert result.radicand == 1

    def test_one(self) -> None:
        result = normalized_quadratic_radical(IntegerValue(value=1))
        assert result.kind == "RATIONAL_INTEGER"
        assert result.coefficient == 1
        assert result.radicand == 1

    def test_72(self) -> None:
        result = normalized_quadratic_radical(IntegerValue(value=72))
        assert result.kind == "IRRATIONAL_QUADRATIC"
        assert result.coefficient == 6
        assert result.radicand == 2

    def test_12(self) -> None:
        result = normalized_quadratic_radical(IntegerValue(value=12))
        assert result.kind == "IRRATIONAL_QUADRATIC"
        assert result.coefficient == 2
        assert result.radicand == 3

    def test_144(self) -> None:
        result = normalized_quadratic_radical(IntegerValue(value=144))
        assert result.kind == "RATIONAL_INTEGER"
        assert result.coefficient == 12
        assert result.radicand == 1

    def test_large_perfect_square(self) -> None:
        n = 10**100
        result = normalized_quadratic_radical(IntegerValue(value=n))
        assert result.kind == "RATIONAL_INTEGER"
        assert result.radicand == 1
        assert result.coefficient**2 == n

    def test_negative_rejected(self) -> None:
        with pytest.raises(ValidationError) as exc_info:
            NonnegativeIntegerRequest(value=-1)
        assert (
            exc_info.value.errors()[0]["type"] == "arithmetic.value_must_be_nonnegative"
        )

    def test_negative_is_typed_native_rejection(self) -> None:
        with pytest.raises(OperationDomainValidationError) as exc_info:
            normalized_quadratic_radical(IntegerValue(value=-1))
        assert (
            exc_info.value.errors()[0]["type"] == "arithmetic.value_must_be_nonnegative"
        )

    def test_reconstruction(self) -> None:
        for n in [0, 1, 12, 72, 144]:
            result = normalized_quadratic_radical(IntegerValue(value=n))
            s = result.coefficient
            d = result.radicand
            assert s**2 * d == n
