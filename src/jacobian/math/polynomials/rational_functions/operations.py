"""Exact native operations on canonical rational functions."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError
from pydantic_core import PydanticCustomError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math._claim_comparison import matches_computed_value
from jacobian.math.polynomials._conversions import (
    rational_function_from_sympy,
    rational_function_to_sympy,
    rational_polynomial_to_sympy,
    symbols_for_variables,
)
from jacobian.math.polynomials.rational_functions._models import (
    HermiteReductionResult,
    PartialFractionsResult,
    PartialFractionTerm,
    RationalFunctionFactorPower,
    require_hermite_reduction_budget,
    require_partial_fraction_budget,
)
from jacobian.math.polynomials.values import (
    MAX_RATIONAL_FUNCTION_COEFFICIENT_DIGITS,
    MAX_RATIONAL_FUNCTION_REPRESENTATION_EXPONENT,
    MAX_RATIONAL_FUNCTION_TERMS,
    RationalFunction,
    RationalPolynomial,
    RationalPolynomialTerm,
    SparseRationalPolynomial,
)

from .structured_operations import (
    formal_antiderivative,
    global_residues,
    logarithmic_differential,
    rational_primitive,
    residue_at_infinity,
)

_SOURCE_COMPONENT_LIMIT = 10**MAX_RATIONAL_FUNCTION_COEFFICIENT_DIGITS


def _verification_source(value: object) -> RationalFunction | None:
    """Decode retained native fields before replay, bounding any materialization."""
    if type(value) is not RationalFunction:
        return None
    try:
        if type(value.variables) is not tuple or len(value.variables) != 1:
            return None
        if type(value.variables[0]) is not str or len(value.variables[0]) > 32:
            return None
        if type(value.domain) is not str or value.domain != "QQ":
            return None
        parts = {}
        for key, polynomial in (
            ("numerator", value.numerator),
            ("denominator", value.denominator),
        ):
            if (
                type(polynomial) is not SparseRationalPolynomial
                or type(polynomial.terms) is not tuple
            ):
                return None
            if len(polynomial.terms) > MAX_RATIONAL_FUNCTION_TERMS:
                raise OperationResourceAdmissionError(
                    location=("function", key),
                    code="polynomial.rational_function_budget",
                    message="retained source exceeds the rational-function term bound",
                )
            rows = []
            for term in polynomial.terms:
                if (
                    type(term) is not RationalPolynomialTerm
                    or type(term.exponents) is not tuple
                    or len(term.exponents) != 1
                    or type(term.coefficient) is not CanonicalRational
                ):
                    return None
                if (
                    type(term.coefficient.num) is not int
                    or type(term.coefficient.den) is not int
                ):
                    return None
                if (
                    not -_SOURCE_COMPONENT_LIMIT
                    < term.coefficient.num
                    < _SOURCE_COMPONENT_LIMIT
                    or not -_SOURCE_COMPONENT_LIMIT
                    < term.coefficient.den
                    < _SOURCE_COMPONENT_LIMIT
                ):
                    raise OperationResourceAdmissionError(
                        location=("function", key),
                        code="polynomial.rational_function_budget",
                        message="retained source exceeds the rational-function coefficient bound",
                    )
                exponent = term.exponents[0]
                if type(exponent) is not int or exponent < 0:
                    return None
                if exponent > MAX_RATIONAL_FUNCTION_REPRESENTATION_EXPONENT:
                    raise OperationResourceAdmissionError(
                        location=("function", key),
                        code="polynomial.rational_function_budget",
                        message="retained source exceeds the rational-function exponent bound",
                    )
                rows.append(
                    {
                        "coefficient": {
                            "num": term.coefficient.num,
                            "den": term.coefficient.den,
                        },
                        "exponents": term.exponents,
                    }
                )
            parts[key] = {"terms": tuple(rows)}
        return RationalFunction.model_validate(
            {"variables": value.variables, "domain": value.domain, **parts}, strict=True
        )
    except (AttributeError, ValidationError):
        return None


def _hermite_parts(function: RationalFunction) -> tuple[Any, Any]:
    """Return the zero-constant rational part and square-free remainder."""

    from sympy import Poly, cancel, fraction
    from sympy.integrals.rationaltools import ratint_ratpart

    (variable,) = symbols_for_variables(function.variables)
    source = cancel(rational_function_to_sympy(function))
    numerator_expression, denominator_expression = fraction(source)
    numerator = Poly(numerator_expression, variable, domain="QQ")
    denominator = Poly(denominator_expression, variable, domain="QQ")
    polynomial_part, proper_numerator = numerator.div(denominator)
    rational_part = polynomial_part.integrate().as_expr()

    if proper_numerator.is_zero:
        remainder = 0
    else:
        repeated_pole_part, remainder = ratint_ratpart(
            proper_numerator,
            denominator,
            variable,
        )
        rational_part += repeated_pole_part

    rational_part = cancel(rational_part)
    remainder = cancel(remainder)
    return rational_part, remainder


def hermite_reduction(
    function: RationalFunction,
) -> tuple[RationalFunction, RationalFunction]:
    """Compute canonical ``f = R' + H`` over the admitted subset of ``QQ(x)``.

    The current native envelope matches the catalog operation: numerator degree
    at most 6 and denominator degree at most 3 for nonpolynomial sources.
    Polynomial inputs allow degree 63 and 128-digit rational components when
    primitive denominators fit the same carrier. ``H`` is proper with square-free
    denominator. ``R`` has zero additive constant, so the pair is unique.
    """

    try:
        require_hermite_reduction_budget(function)
    except OperationResourceAdmissionError:
        raise
    except PydanticCustomError as exc:
        raise OperationDomainValidationError(
            location=(), code=exc.type, message=exc.message()
        ) from exc
    except ValueError as exc:
        raise OperationDomainValidationError(
            location=(), code="polynomial.rational_function_admission", message=str(exc)
        ) from exc
    return _hermite_reduction_admitted(function)


def _hermite_reduction_admitted(
    function: RationalFunction,
) -> tuple[RationalFunction, RationalFunction]:
    """Compute after the shared owner admission has succeeded."""

    if all(not any(term.exponents) for term in function.denominator.terms):
        primitive = SparseRationalPolynomial(
            terms=tuple(
                RationalPolynomialTerm(
                    coefficient=CanonicalRational.from_fraction(
                        term.coefficient.as_fraction() / (term.exponents[0] + 1)
                    ),
                    exponents=(term.exponents[0] + 1,),
                )
                for term in function.numerator.terms
            )
        )
        return (
            RationalFunction(
                variables=function.variables,
                numerator=primitive,
                denominator=function.denominator,
            ),
            RationalFunction(
                variables=function.variables,
                numerator=SparseRationalPolynomial(),
                denominator=function.denominator,
            ),
        )
    rational_part, remainder = _hermite_parts(function)
    return (
        rational_function_from_sympy(rational_part, function.variables),
        rational_function_from_sympy(remainder, function.variables),
    )


def _hermite_remainder_admitted(function: RationalFunction) -> RationalFunction:
    """Return only H after partial-fraction admission, without a discarded R.

    Every admitted polynomial has a polynomial primitive in characteristic
    zero, so its proper Hermite remainder is zero regardless of whether that
    unused primitive fits the primitive-producing operation's output carrier.
    Nonpolynomial sources retain the full Hermite admission and kernel.
    """

    if all(not any(term.exponents) for term in function.denominator.terms):
        return RationalFunction(
            variables=function.variables,
            numerator=SparseRationalPolynomial(),
            denominator=function.denominator,
        )
    _, remainder = hermite_reduction(function)
    return remainder


def verify_hermite_reduction(claim: HermiteReductionResult) -> bool:
    """Verify the canonical Hermite decomposition against its source function."""
    if type(claim) is not HermiteReductionResult:
        return False
    source = _verification_source(getattr(claim, "function", None))
    if source is None:
        return False
    try:
        rational_part, remainder = hermite_reduction(source)
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False
    expected = HermiteReductionResult._from_kernel(
        function=source, rational_part=rational_part, remainder=remainder
    )
    return matches_computed_value(expected, claim)


def _run_partial_fraction_admission(function: RationalFunction) -> None:
    try:
        require_partial_fraction_budget(function)
    except OperationResourceAdmissionError:
        raise
    except PydanticCustomError as exc:
        raise OperationDomainValidationError(
            location=(), code=exc.type, message=exc.message()
        ) from exc
    except ValueError as exc:
        raise OperationDomainValidationError(
            location=(), code="polynomial.rational_function_admission", message=str(exc)
        ) from exc


def _sum_partial_fraction_terms(
    terms: tuple[PartialFractionTerm, ...],
    variables: tuple[str, ...],
) -> RationalFunction:
    """Replay a sum of exact ``numerator / factor**exponent`` terms."""

    from sympy import cancel

    expression = 0
    for term in terms:
        numerator = rational_polynomial_to_sympy(term.numerator).as_expr()
        factor = rational_polynomial_to_sympy(term.factor).as_expr()
        expression += numerator / factor**term.exponent
    return rational_function_from_sympy(cancel(expression), variables)


def _partial_fractions_admitted(function: RationalFunction) -> PartialFractionsResult:
    """Compute the factor-power profile after shared owner admission."""

    from jacobian.math.polynomials._elementary_kernel import (
        rational_partial_fraction_decomposition,
    )
    from jacobian.math.polynomials.operations import polynomial_factorization

    variables = function.variables
    numerator = RationalPolynomial(variables=variables, polynomial=function.numerator)
    denominator = RationalPolynomial(
        variables=variables, polynomial=function.denominator
    )
    decomposition = rational_partial_fraction_decomposition(numerator, denominator)
    factorization = polynomial_factorization(denominator)
    factors = tuple(
        RationalFunctionFactorPower(factor=record.factor, exponent=record.multiplicity)
        for record in factorization.factors
    )
    terms = tuple(
        PartialFractionTerm(
            factor=term.denominator_factor,
            exponent=term.denominator_exponent,
            numerator=term.numerator,
        )
        for term in decomposition.terms
    )
    reconstructed = RationalFunction._from_kernel(
        variables=variables,
        numerator=decomposition.reconstruction_numerator.polynomial,
        denominator=decomposition.reconstruction_denominator.polynomial,
    )
    if reconstructed != function:
        raise RuntimeError("partial-fraction replay did not reconstruct the source")

    hermite_remainder = _hermite_remainder_admitted(function)
    simple_pole_part = _sum_partial_fraction_terms(
        tuple(term for term in terms if term.exponent == 1), variables
    )
    hermite_agreement = simple_pole_part == hermite_remainder
    if not hermite_agreement:
        raise RuntimeError("partial fractions disagree with Hermite reduction")

    return PartialFractionsResult._from_kernel(
        function=function,
        polynomial_part=decomposition.polynomial_part,
        factors=factors,
        terms=terms,
        reconstructed=reconstructed,
        hermite_remainder=hermite_remainder,
        hermite_agreement=hermite_agreement,
    )


def partial_fractions(function: RationalFunction) -> PartialFractionsResult:
    """Compute the canonical partial-fraction profile of ``f`` in ``QQ(x)``.

    Return the unique reduced ``f = A + sum n_(i,k)/g_i^k`` decomposition over
    ``QQ`` with the monic irreducible factor-power profile of the reduced
    denominator, a common-denominator replay, and the independently computed
    Hermite remainder. ``g_i`` are monic irreducible over ``QQ`` and every
    ``n_(i,k)`` has degree below ``g_i``. This does not split irreducibles into
    algebraic roots.
    """

    _run_partial_fraction_admission(function)
    return _partial_fractions_admitted(function)


def verify_partial_fractions(claim: PartialFractionsResult) -> bool:
    """Verify a partial-fraction profile against its source function."""

    if type(claim) is not PartialFractionsResult:
        return False
    source = _verification_source(getattr(claim, "function", None))
    if source is None:
        return False
    try:
        return matches_computed_value(partial_fractions(source), claim)
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False


__all__ = [
    "formal_antiderivative",
    "global_residues",
    "hermite_reduction",
    "logarithmic_differential",
    "partial_fractions",
    "rational_primitive",
    "residue_at_infinity",
    "verify_hermite_reduction",
    "verify_partial_fractions",
]
