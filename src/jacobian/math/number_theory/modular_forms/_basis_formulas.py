"""Exact coefficients and labels for formula-defined modular-form bases."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import comb
from typing import Literal

from jacobian._execution import request_checkpoint
from jacobian.math.number_theory.modular_forms.kernel import expected_coefficients
from jacobian.math.number_theory.modular_forms.values import ModularFormSpace

FormulaBasisId = Literal[
    "level-one-e4-e6-monomials-v1",
    "gamma0-two-weight-2-4-monomials-v1",
    "gamma0-three-weight-2-4-6-hypersurface-v1",
    "gamma0-four-weight-2-generators-v1",
    "gamma0-four-chi4-weight-one-v1",
    "gamma0-four-chi4-weight-three-v1",
]

BASIS_ID: FormulaBasisId = "level-one-e4-e6-monomials-v1"
GAMMA0_TWO_BASIS_ID: FormulaBasisId = "gamma0-two-weight-2-4-monomials-v1"
GAMMA0_THREE_BASIS_ID: FormulaBasisId = "gamma0-three-weight-2-4-6-hypersurface-v1"
GAMMA0_FOUR_BASIS_ID: FormulaBasisId = "gamma0-four-weight-2-generators-v1"
GAMMA0_FOUR_CHI4_WEIGHT_ONE_BASIS_ID: FormulaBasisId = "gamma0-four-chi4-weight-one-v1"
GAMMA0_FOUR_CHI4_WEIGHT_THREE_BASIS_ID: FormulaBasisId = (
    "gamma0-four-chi4-weight-three-v1"
)


@dataclass(frozen=True)
class FormulaBasis:
    basis_id: FormulaBasisId
    terms: tuple[tuple[int, int], ...]
    is_cuspidal: bool

    def coefficients(
        self, space: ModularFormSpace, order: int
    ) -> tuple[tuple[Fraction, ...], ...]:
        terms = self.terms
        if not terms:
            return ()
        if self.basis_id == GAMMA0_THREE_BASIS_ID:
            return tuple(
                tuple(Fraction(value) for value in vector)
                for vector in _gamma0_three_basis_coefficients(
                    space.weight, order, terms
                )
            )
        if self.basis_id == GAMMA0_FOUR_CHI4_WEIGHT_ONE_BASIS_ID:
            divisor_sums = [0] * order
            for divisor in range(1, order, 2):
                chi = 1 if divisor % 4 == 1 else -1
                for multiple in range(divisor, order, divisor):
                    divisor_sums[multiple] += chi
            coefficients = [Fraction(1, 4), *(Fraction(c) for c in divisor_sums[1:])]
            return (tuple(coefficients),)
        if self.basis_id == GAMMA0_FOUR_CHI4_WEIGHT_THREE_BASIS_ID:
            return _chi4_weight_three_coefficients(order)
        monomial_first: tuple[tuple[int, ...], ...]
        monomial_second: tuple[tuple[int, ...], ...]
        if space.level == 1:
            e4 = tuple(int(value) for value in expected_coefficients("E4", order))
            e6 = tuple(int(value) for value in expected_coefficients("E6", order))
            monomial_first = _powers(e4, max((a for a, _ in terms), default=0))
            monomial_second = _powers(e6, max((b for _, b in terms), default=0))
        elif space.level == 2:
            sigma_one = _sigma_coefficients(1, order)
            a2 = (
                1,
                *(
                    24 * sigma_one[n] - (48 * sigma_one[n // 2] if n % 2 == 0 else 0)
                    for n in range(1, order)
                ),
            )
            # The level-one normalized E4 is also a modular form on Gamma0(2).
            # Zagier's free-ring description gives generators A2 (weight 2) and
            # E4 (weight 4), so these coefficients are the exact level-two basis.
            e4 = tuple(int(value) for value in expected_coefficients("E4", order))
            monomial_first = _powers(a2, max((a for a, _ in terms), default=0))
            monomial_second = _powers(e4, max((b for _, b in terms), default=0))
        else:
            sigma_one = _sigma_coefficients(1, order)
            a2 = (
                1,
                *(
                    24 * sigma_one[n] - (48 * sigma_one[n // 2] if n % 2 == 0 else 0)
                    for n in range(1, order)
                ),
            )
            b4 = tuple(
                1 if n == 0 else a2[n // 2] if n % 2 == 0 else 0 for n in range(order)
            )
            d4 = tuple((a2[n] - b4[n]) // 24 for n in range(order))
            monomial_first = _powers(b4, max((a for a, _ in terms), default=0))
            monomial_second = _powers(d4, max((d for _, d in terms), default=0))
        delta = (
            tuple(int(value) for value in expected_coefficients("DELTA", order))
            if self.is_cuspidal
            else ()
        )
        output: list[tuple[Fraction, ...]] = []
        for a, b in terms:
            int_vector = (
                _multiply_series(monomial_first[a], monomial_second[b])
                if a and b
                else monomial_first[a]
                if a
                else monomial_second[b]
            )
            if self.is_cuspidal:
                int_vector = _multiply_series(delta, int_vector)
            output.append(tuple(Fraction(value) for value in int_vector))
        return tuple(output)

    def labels(self, weight: int) -> tuple[str, ...]:
        labels: list[str] = []
        for a, b in self.terms:
            if self.basis_id == GAMMA0_FOUR_CHI4_WEIGHT_ONE_BASIS_ID:
                label = "G1_chi_minus4"
            elif self.basis_id == GAMMA0_FOUR_CHI4_WEIGHT_THREE_BASIS_ID:
                label = ("A3_chi_minus4", "B3_chi_minus4")[len(labels)]
            elif self.basis_id == BASIS_ID:
                label = ("Delta*" if self.is_cuspidal else "") + _monomial_label(
                    ("E4", a), ("E6", b)
                )
            elif self.basis_id == GAMMA0_TWO_BASIS_ID:
                label = _monomial_label(("A2", a), ("E4", b))
            elif self.basis_id == GAMMA0_THREE_BASIS_ID:
                exponent_a = (weight - 4 * a - 6 * b) // 2
                label = _monomial_label(("A2", exponent_a), ("B4star", a), ("S6", b))
            else:
                label = _monomial_label(("B4", a), ("D4", b))
            labels.append(label)
        return tuple(labels)


def _chi4_weight_three_coefficients(order: int) -> tuple[tuple[Fraction, ...], ...]:
    chi_first: list[int] = [0] * order
    chi_second: list[int] = [0] * order
    for divisor in range(1, order):
        divisor_square = divisor * divisor
        for multiple in range(divisor, order, divisor):
            quotient = multiple // divisor
            if quotient % 2:
                chi_quotient = 1 if quotient % 4 == 1 else -1
                chi_second[multiple] += chi_quotient * divisor_square
        if divisor % 2:
            chi_divisor = 1 if divisor % 4 == 1 else -1
            for multiple in range(divisor, order, divisor):
                chi_first[multiple] -= 4 * chi_divisor * divisor_square
    chi_first[0] = 1
    return (
        tuple(Fraction(value) for value in chi_first),
        tuple(Fraction(value) for value in chi_second),
    )


def _gamma0_three_eta_product(precision: int) -> tuple[int, ...]:
    """Return q*prod(1-q^n)^6(1-q^(3n))^6 through q^(P-1)."""

    if precision == 1:
        return (0,)
    product = [1] + [0] * (precision - 2)
    for step in (1, 3):
        n = 1
        while step * n <= precision - 2:
            shift = step * n
            next_product = product.copy()
            for degree, value in enumerate(product):
                for exponent in range(1, min(6, (precision - 2 - degree) // shift) + 1):
                    next_product[degree + exponent * shift] += (
                        value * (-1 if exponent % 2 else 1) * comb(6, exponent)
                    )
            product = next_product
            n += 1
    return (0, *product[: precision - 1])


def _multiply_series(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    order = len(left)
    result = []
    for degree in range(order):
        if degree % 32 == 0:
            request_checkpoint(
                "during exact modular-form basis q-series multiplication"
            )
        result.append(
            sum(left[index] * right[degree - index] for index in range(degree + 1))
        )
    return tuple(result)


def _powers(base: tuple[int, ...], maximum: int) -> tuple[tuple[int, ...], ...]:
    one = (1, *([0] * (len(base) - 1)))
    values = [one]
    for _ in range(maximum):
        values.append(_multiply_series(values[-1], base))
    return tuple(values)


def _gamma0_three_basis_coefficients(
    weight: int, order: int, terms: tuple[tuple[int, int], ...]
) -> tuple[tuple[int, ...], ...]:
    """Build the exact reduced monomial basis from its three generators."""

    sigma_one = _sigma_coefficients(1, order)
    sigma_three = _sigma_coefficients(3, order)
    a2 = (
        1,
        *(
            12 * sigma_one[n] - (36 * sigma_one[n // 3] if n % 3 == 0 else 0)
            for n in range(1, order)
        ),
    )
    e4star = (
        1,
        *(
            (270 * sigma_three[n // 3] if n % 3 == 0 else 0) - 30 * sigma_three[n]
            for n in range(1, order)
        ),
    )
    s6 = _gamma0_three_eta_product(order)
    maximum_a = max(
        ((weight - 4 * b - 6 * c) // 2 for b, c in terms),
        default=0,
    )
    first = _powers(a2, maximum_a)
    second = _powers(e4star, 1)
    third = _powers(s6, max((c for _, c in terms), default=0))
    vectors = []
    for b, c in terms:
        exponent_a = (weight - 4 * b - 6 * c) // 2
        vectors.append(
            _multiply_series(_multiply_series(first[exponent_a], second[b]), third[c])
        )
    return tuple(vectors)


def _sigma_coefficients(power: int, precision: int) -> tuple[int, ...]:
    """Compute divisor sums below the admitted precision in O(P log P) work."""

    values = [0] * precision
    for divisor in range(1, precision):
        divisor_power = divisor**power
        for multiple in range(divisor, precision, divisor):
            values[multiple] += divisor_power
    return tuple(values)


def _monomial_label(*terms: tuple[str, int]) -> str:
    factors = []
    for symbol, exponent in terms:
        if exponent:
            factors.append(symbol if exponent == 1 else f"{symbol}^{exponent}")
    return "*".join(factors) if factors else "1"
