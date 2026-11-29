"""Exact isolation of one value at a selected real number-field embedding."""

from fractions import Fraction
from typing import Any

from jacobian._exact import CanonicalRational
from jacobian.canonical import format_canonical_integer
from jacobian.math.number_theory.algebraic_numbers.real import RationalIsolatingInterval
from jacobian.math.number_theory.number_fields.values import (
    MAX_NUMBER_FIELD_ISOLATOR_COMPONENT_DIGITS,
    SimpleNumberFieldRealOrder,
)


class IsolationError(RuntimeError):
    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _rational_component_digits(value: Fraction) -> int:
    return max(
        len(format_canonical_integer(abs(value.numerator))),
        len(format_canonical_integer(abs(value.denominator))),
    )


def _normalize_minimal_polynomial(polynomial: Any) -> Any:
    _denominator, integral = polynomial.clear_denoms(convert=True)
    _content, primitive = integral.primitive()
    return -primitive if primitive.LC() < 0 else primitive


def isolate_selected_image(
    field: Any, value: Any, *, field_degree: int, height_bound: int
) -> tuple[SimpleNumberFieldRealOrder, RationalIsolatingInterval]:
    """Use exact singleton intervals for rationals and isolate the selected root otherwise."""
    import sympy

    descending = value.to_list()
    if len(descending) <= 1:
        q = (
            Fraction(int(descending[0].numerator), int(descending[0].denominator))
            if descending
            else Fraction(0)
        )
        point = CanonicalRational.from_fraction(q)
        return (
            "EQ" if q == 0 else "LT" if q < 0 else "GT",
            RationalIsolatingInterval(
                lower=point, upper=point, interval_type="SINGLETON"
            ),
        )

    variable = sympy.Symbol("image")
    # Evaluate coordinates at the selected root itself. The field display alias
    # can hide powers from SymPy when it constructs the image polynomial.
    image = sympy.Poly.from_list(descending, gens=variable, domain=sympy.QQ).eval(
        field.ext.to_root(radicals=False)
    )
    minimal_polynomial = _normalize_minimal_polynomial(
        sympy.minpoly(image, variable, polys=True)
    )
    if minimal_polynomial.degree() > field_degree:
        raise IsolationError(
            "over_degree_polynomial",
            "SymPy returned an over-degree selected-image polynomial",
        )
    actual_height = max(
        abs(int(coefficient)) for coefficient in minimal_polynomial.all_coeffs()
    )
    if actual_height > height_bound:
        raise IsolationError(
            "polynomial_height_exceeded",
            "selected-image polynomial exceeded its admitted height bound",
        )

    real_roots = minimal_polynomial.real_roots(radicals=False)
    matches = tuple(
        index
        for index, root in enumerate(real_roots)
        if minimal_polynomial.same_root(root, image)
    )
    if len(matches) != 1:
        raise IsolationError(
            "isolation_not_unique",
            "exact selected-image isolation did not identify one real root",
        )

    constant = abs(int(minimal_polynomial.TC()))
    if constant == 0:
        raise IsolationError(
            "zero_root_polynomial",
            "a nonzero field element received a zero-root minimal polynomial",
        )
    epsilon = sympy.Rational(constant, 2 * (constant + actual_height))
    intervals = minimal_polynomial.intervals(eps=epsilon)
    (lower, upper), _multiplicity = intervals[matches[0]]
    lower_fraction = Fraction(int(lower.p), int(lower.q))
    upper_fraction = Fraction(int(upper.p), int(upper.q))
    if upper_fraction < 0:
        order: SimpleNumberFieldRealOrder = "LT"
    elif lower_fraction > 0:
        order = "GT"
    else:
        raise IsolationError(
            "sign_not_established",
            "selected-image isolation did not establish a strict sign",
        )
    if any(
        _rational_component_digits(endpoint)
        > MAX_NUMBER_FIELD_ISOLATOR_COMPONENT_DIGITS
        for endpoint in (lower_fraction, upper_fraction)
    ):
        raise IsolationError(
            "component_bound",
            "selected-image isolator exceeded its admitted component bound",
        )
    return (
        order,
        RationalIsolatingInterval(
            lower=CanonicalRational.from_fraction(lower_fraction),
            upper=CanonicalRational.from_fraction(upper_fraction),
            interval_type="SINGLETON" if lower_fraction == upper_fraction else "OPEN",
        ),
    )
