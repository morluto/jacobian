"""Canonical positional expansions and their exact radix-specific boundary."""

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from tests.error_assertions import error_code

from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.number_theory.arithmetic._models import MAX_BASE_DIGITS
from jacobian.math.number_theory.arithmetic.operations import (
    base_digits,
    decimal_digit_count,
)
from jacobian.math.number_theory.arithmetic.values import IntegerValue


def _assert_expansion(value: int, radix: int) -> tuple[str, ...]:
    sign, base, digits = base_digits(IntegerValue(value=value), radix)
    assert sign == (value > 0) - (value < 0)
    assert base == radix
    assert digits and (digits == ("0",) if value == 0 else digits[0] != "0")
    magnitude = 0
    for text in digits:
        digit = int(text)
        assert text == str(digit) and 0 <= digit < radix
        magnitude = magnitude * radix + digit
    assert sign * magnitude == value
    if radix == 10:
        assert decimal_digit_count(IntegerValue(value=value)).value == len(digits)
    return digits


@pytest.mark.property
@example(value=-12345, radix=10)
@given(
    value=st.integers(),
    radix=st.one_of(st.just(10), st.integers(min_value=2, max_value=10_000)),
)
def test_positional_digits_reconstruct_the_integer(value: int, radix: int) -> None:
    _assert_expansion(value, radix)


@pytest.mark.parametrize("radix", (2, 3, 10, 16, 9999, 10_000))
def test_radix_sets_the_exact_output_boundary(radix: int) -> None:
    cutoff = radix**MAX_BASE_DIGITS
    for sign in (-1, 1):
        assert (
            _assert_expansion(sign * (cutoff - 1), radix)
            == (str(radix - 1),) * MAX_BASE_DIGITS
        )
        with pytest.raises(OperationResourceAdmissionError) as exc:
            base_digits(IntegerValue(value=sign * cutoff), radix)
        assert error_code(exc.value) == "arithmetic.base_expansion_exceeds_bound"
