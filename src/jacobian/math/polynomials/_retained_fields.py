"""Bound exact native polynomial fields before replaying a retained claim."""

from jacobian._exact import CanonicalRational
from jacobian.math.polynomials.values import (
    RationalPolynomialTerm,
    SparseRationalPolynomial,
)


class RetainedValueLimitError(ValueError):
    """A retained field exceeds the consuming operation's admitted work or height."""


def rational_fields(value: CanonicalRational, magnitude_limit: int) -> dict[str, int]:
    if (
        type(value) is not CanonicalRational
        or type(value.num) is not int
        or type(value.den) is not int
        or value.den <= 0
    ):
        raise ValueError("invalid native rational")
    if (
        not -magnitude_limit < value.num < magnitude_limit
        or value.den >= magnitude_limit
    ):
        raise RetainedValueLimitError(
            "retained rational exceeds the admitted digit bound"
        )
    return {"num": value.num, "den": value.den}


def sparse_fields(
    polynomial: SparseRationalPolynomial,
    *,
    arity: int,
    max_terms: int,
    max_degree: int,
    magnitude_limit: int,
) -> dict[str, object]:
    if (
        type(polynomial) is not SparseRationalPolynomial
        or type(polynomial.terms) is not tuple
    ):
        raise ValueError("invalid native sparse polynomial")
    if len(polynomial.terms) > max_terms:
        raise RetainedValueLimitError(
            f"retained polynomial exceeds its {max_terms}-term allowance"
        )
    rows = []
    for term in polynomial.terms:
        if (
            type(term) is not RationalPolynomialTerm
            or type(term.exponents) is not tuple
            or len(term.exponents) != arity
            or any(type(e) is not int or e < 0 for e in term.exponents)
        ):
            raise ValueError("invalid native monomial")
        if (
            any(e > max_degree for e in term.exponents)
            or sum(term.exponents) > max_degree
        ):
            raise RetainedValueLimitError(
                "retained polynomial exceeds the total degree bound"
            )
        rows.append(
            {
                "coefficient": rational_fields(term.coefficient, magnitude_limit),
                "exponents": term.exponents,
            }
        )
    return {"terms": tuple(rows)}
