"""Exact canonical-form kernels backed by SymPy polynomial algebra."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import gcd, lcm
from typing import Any

from pydantic_core import PydanticCustomError

from jacobian._exact import (
    MAX_CANONICAL_RATIONAL_DIGITS,
    CanonicalRational,
    canonical_rational_component_digits,
)
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.matrices.canonical_forms._matrix_polynomial_bounds import (
    _MAX_RESULT_COMPONENT,
    _capped_add,
    _capped_lcm,
    _capped_multiply,
    _polynomial_degree,
    _require_matrix_polynomial_output_budget,
)
from jacobian.math.matrices.canonical_forms._models import (
    MATRIX_POLYNOMIAL_EVALUATION_PASSES,
    MAX_CANONICAL_FORM_DIMENSION,
    MAX_CANONICAL_FORM_SCALAR_DIGITS,
    MAX_CENTRALIZER_OUTPUT_DIGIT_WORK,
    MAX_CENTRALIZER_OUTPUT_ENTRIES,
    MAX_CENTRALIZER_PRESOLVE_DIGIT_WORK,
    MAX_CENTRALIZER_RREF_WORK,
    MAX_MATRIX_POLYNOMIAL_DIGIT_WORK,
    MAX_MATRIX_POLYNOMIAL_REMAINDER_DIGIT_WORK,
    MAX_MATRIX_POLYNOMIAL_SCALAR_PRODUCTS,
    CentralizerResult,
    InvariantFactorEntry,
    InvariantFactorProfileResult,
    MinimalPolynomialResult,
    MonicPolynomial,
    PrimaryDecompositionResult,
    RationalCanonicalFormResult,
    SimilarityResult,
    _validation_error,
)
from jacobian.math.matrices.values import (
    RationalMatrix,
    rational_matrix_from_fractions,
    require_matrix_scalar_digits,
)
from jacobian.math.polynomials.values import (
    MAX_POLYNOMIAL_EXPONENT,
    MAX_POLYNOMIAL_TERMS,
    RationalPolynomial,
    RationalPolynomialTerm,
    SparseRationalPolynomial,
    require_polynomial_budget,
)

__all__ = [
    "characteristic_polynomial",
    "evaluate_matrix_polynomial_value",
    "invariant_factors",
    "minimal_polynomial",
    "primary_decomposition",
    "reduce_matrix_polynomial",
    "verify_minimal_polynomial",
    "verify_primary_decomposition",
    "verify_rational_canonical_form",
]

RationalEntries = Sequence[Sequence[Fraction]]
CoefficientList = tuple[Fraction, ...]


def _integer_decimal_digits(value: int) -> int:
    """Return the decimal width of ``value`` without decimal rendering.

    The conformance probe below can observe large admitted exact components.
    Avoiding ``str(int)`` keeps that private diagnostic independent of
    CPython's configurable decimal-conversion guard.
    """

    magnitude = abs(value)
    if magnitude == 0:
        return 1
    # 0.30103 is an upper rational approximation to log10(2), so this is an
    # upper estimate from the binary width.  A single exact comparison removes
    # the possible one-digit overestimate.
    digits = magnitude.bit_length() * 30_103 // 100_000 + 1
    if magnitude < 10 ** (digits - 1):
        return digits - 1
    return digits


@dataclass
class _HornerEvaluationMetrics:
    """Private kernel measurements for the matrix-polynomial pilot only.

    This is deliberately an optional observer on this owner-local kernel, not
    a cross-operation instrumentation protocol.  It records the published
    dense scalar-product proxy and the widest component of every materialized
    Horner state -- each pre-addition matrix product together with each
    reduced accumulator -- without changing evaluation semantics.  Inside a
    measured matrix product the observer additionally records every scalar
    multiplication term and every partial accumulation of the standard
    row-times-column dot products, so canceling terms are observed at their
    full product width before the following addition reduces them.
    """

    maximum_component_digits: int = 0
    scalar_product_terms: int = 0
    stored_states: int = 0

    def record_state(self, state: Any) -> None:
        """Record one materialized exact Horner state."""

        state_digits = max(
            (
                max(
                    _integer_decimal_digits(int(entry.p)),
                    _integer_decimal_digits(int(entry.q)),
                )
                for entry in state
            ),
            default=1,
        )
        self.maximum_component_digits = max(self.maximum_component_digits, state_digits)
        self.stored_states += 1


def _measured_matrix_product(
    result: Any,
    matrix: Any,
    dimension: int,
    metrics: _HornerEvaluationMetrics,
) -> Any:
    """Return ``result * matrix`` while observing inside each dot product.

    SymPy reduces every dot product fully before ``result * matrix``
    returns, so a plain product observer never sees canceling scalar-product
    terms: with ``A = H [[1, 1], [-1, -1]]`` the square ``A**2`` is zero even
    though each entry forms ``H**2`` and ``-H**2`` terms mid-multiplication.
    This helper walks the same standard row-times-column accumulation in one
    deterministic order (entries row-major, each inner index ascending), and
    SymPy still performs every entry multiplication and addition.  The
    returned matrix equals ``result * matrix`` exactly because reduced
    rational arithmetic is independent of the association order.
    """

    from sympy import Matrix, S

    rows: list[list[Any]] = []
    for row_index in range(dimension):
        row_entries: list[Any] = []
        for column_index in range(dimension):
            accumulator = S.Zero
            for inner_index in range(dimension):
                term = (
                    result[row_index, inner_index] * matrix[inner_index, column_index]
                )
                metrics.record_state((term,))
                accumulator = accumulator + term
                metrics.record_state((accumulator,))
            row_entries.append(accumulator)
        rows.append(row_entries)
    product = Matrix(rows)
    # The assembled product is materialized before the scalar term can
    # cancel it, so the observed bound must cover this state too.
    metrics.record_state(product)
    return product


def _square_dimension(entries: RationalEntries) -> int:
    """Return the shared side length of a nonempty square entry matrix."""

    dimension = len(entries)
    if dimension == 0:
        raise ValueError("canonical-form operations require a nonempty square matrix")
    if any(len(row) != dimension for row in entries):
        raise ValueError("canonical-form operations require a square matrix")
    return dimension


def _sympy_matrix(entries: RationalEntries) -> Any:
    from sympy import Matrix, Rational

    return Matrix(
        [
            [Rational(entry.numerator, entry.denominator) for entry in row]
            for row in entries
        ]
    )


def _to_fraction(value: Any) -> Fraction:
    from sympy import Rational

    if not isinstance(value, Rational):
        raise ValueError("canonical-form backend returned a non-rational value")
    return Fraction(int(value.p), int(value.q))


def _coefficients(poly: Any) -> CoefficientList:
    """Return a monic polynomial's increasing-degree rational coefficients."""

    return tuple(
        _to_fraction(coefficient) for coefficient in reversed(poly.all_coeffs())
    )


def characteristic_polynomial(entries: RationalEntries) -> CoefficientList:
    """Return the monic characteristic polynomial coefficients [a_0, ..., a_n]."""

    from sympy import Poly, Symbol

    x = Symbol("x")
    _square_dimension(entries)
    matrix = _sympy_matrix(entries)
    charpoly = matrix.charpoly(x)
    return _coefficients(Poly(charpoly.as_expr(), x))


def _evaluate_polynomial(
    entries: RationalEntries,
    coefficients: Sequence[Fraction],
    *,
    metrics: _HornerEvaluationMetrics | None = None,
) -> tuple[tuple[Fraction, ...], ...]:
    """Return ``f(A)`` for increasing-degree coefficients by exact Horner evaluation."""

    from sympy import Rational, eye, zeros

    dimension = _square_dimension(entries)
    matrix = _sympy_matrix(entries)
    identity = eye(dimension)
    if not coefficients:
        result = zeros(dimension)
        if metrics is not None:
            metrics.record_state(result)
    else:
        leading = coefficients[-1]
        result = Rational(leading.numerator, leading.denominator) * identity
        if metrics is not None:
            metrics.record_state(result)
        for coefficient in reversed(coefficients[:-1]):
            scalar = Rational(coefficient.numerator, coefficient.denominator)
            if metrics is None:
                product = result * matrix
            else:
                # Each dot product reduces before ``result * matrix`` would
                # return, so measuring the plain product alone would miss
                # canceling scalar-product terms.  The measured expansion
                # records every term and partial accumulation of the same
                # standard row-times-column order and returns the identical
                # exact matrix.
                metrics.scalar_product_terms += dimension**3
                product = _measured_matrix_product(result, matrix, dimension, metrics)
            result = product + scalar * identity
            if metrics is not None:
                metrics.record_state(result)
    return tuple(
        tuple(_to_fraction(result[row, column]) for column in range(dimension))
        for row in range(dimension)
    )


def _minimal_polynomial_coefficients(entries: RationalEntries) -> CoefficientList:
    """Compute bounded raw minimal-polynomial coefficients for one matrix."""
    from sympy import Matrix, eye

    n = _square_dimension(entries)
    matrix = _sympy_matrix(entries)

    powers = [eye(n)]
    for _ in range(n):
        powers.append(powers[-1] * matrix)

    rows = [[mat[i, j] for i in range(n) for j in range(n)] for mat in powers]
    stacked = Matrix(rows).T

    reduced, pivots = stacked.rref()
    degree = next((index for index in range(n + 1) if index not in pivots), None)
    if degree is None:
        raise ArithmeticError("Krylov subspace exceeded the Cayley-Hamilton bound")
    if degree == 0:
        return (Fraction(1),)

    # All earlier power columns are pivots. The first free column gives the
    # unique monic dependence directly in the already-reduced Krylov matrix.
    return (
        *(Fraction(-reduced[index, degree]) for index in range(degree)),
        Fraction(1),
    )


def minimal_polynomial(entries: RationalEntries) -> CoefficientList:
    """Return raw increasing-degree minimal-polynomial coefficients.

    This compatibility-facing native helper delegates to the private
    coefficient kernel. Typed matrix operations that construct canonical
    polynomial carriers call the private kernel directly so they cannot
    accidentally consume a future public result contract.
    """
    return _minimal_polynomial_coefficients(entries)


def invariant_factors(entries: RationalEntries) -> tuple[CoefficientList, ...]:
    """Compute the non-unit invariant factors over QQ[x].

    Returns a list of monic polynomial coefficient lists, ordered by divisibility:
    f_1 | f_2 | ... | f_s.
    """

    from sympy import QQ, Poly, Symbol, eye
    from sympy.matrices.normalforms import smith_normal_form

    x = Symbol("x")
    n = _square_dimension(entries)
    matrix = _sympy_matrix(entries)
    characteristic_matrix = x * eye(n) - matrix
    smith = smith_normal_form(characteristic_matrix, domain=QQ[x])

    factors: list[CoefficientList] = []
    for index in range(n):
        diagonal = smith[index, index]
        if diagonal == 0:
            continue
        factor = Poly(diagonal, x).monic()
        if factor.degree() >= 1:
            factors.append(_coefficients(factor))
    return tuple(factors)


def primary_decomposition(entries: RationalEntries) -> tuple[CoefficientList, ...]:
    """Decompose the minimal polynomial into irreducible-power components.

    Returns a list of monic polynomial coefficient lists, one for each
    irreducible factor raised to its multiplicity in the minimal polynomial.
    """

    from sympy import Poly, Symbol, factor_list

    x = Symbol("x")
    minimal_coefficients = _minimal_polynomial_coefficients(entries)
    minimal_expression = sum(
        coefficient * x**index for index, coefficient in enumerate(minimal_coefficients)
    )
    _constant, factors = factor_list(minimal_expression, x)

    components: list[CoefficientList] = []
    for factor, power in factors:
        monic = Poly(factor, x).monic()
        components.append(_coefficients(monic**power))
    return tuple(components)


def _admit_matrix_polynomial_evaluation(
    matrix: RationalMatrix,
    polynomial: RationalPolynomial,
) -> None:
    dimension = matrix.row_count
    if matrix.column_count != dimension or dimension == 0:
        raise _validation_error(
            "budget_exceeded",
            "matrix polynomial evaluation requires a square matrix",
        )
    if len(polynomial.variables) != 1:
        raise _validation_error(
            "budget_exceeded",
            "matrix polynomial evaluation requires exactly one polynomial variable",
        )
    require_polynomial_budget(
        polynomial,
        maximum_terms=MAX_POLYNOMIAL_TERMS,
        maximum_exponent=MAX_POLYNOMIAL_EXPONENT,
        maximum_coefficient_digits=MAX_CANONICAL_RATIONAL_DIGITS,
        label="matrix polynomial",
    )
    degree = _polynomial_degree(polynomial)
    scalar_products_per_pass = degree * dimension**3
    total_scalar_products = (
        MATRIX_POLYNOMIAL_EVALUATION_PASSES * scalar_products_per_pass
    )
    if total_scalar_products > MAX_MATRIX_POLYNOMIAL_SCALAR_PRODUCTS:
        raise _validation_error(
            "budget_exceeded",
            "matrix polynomial Horner evaluation and retained-source accounting "
            f"exceed the {MAX_MATRIX_POLYNOMIAL_SCALAR_PRODUCTS:,}-scalar-product "
            "work bound",
        )
    maximum_arithmetic_digits = _require_matrix_polynomial_output_budget(
        matrix,
        polynomial,
        degree,
    )
    digit_work = total_scalar_products * maximum_arithmetic_digits**2
    if digit_work > MAX_MATRIX_POLYNOMIAL_DIGIT_WORK:
        raise _validation_error(
            "budget_exceeded",
            "matrix polynomial exact-arithmetic work exceeds the coupled "
            f"{MAX_MATRIX_POLYNOMIAL_DIGIT_WORK:,}-unit digit-work bound",
        )


def _admit_square_matrix(matrix: RationalMatrix) -> None:
    rows = matrix.row_count
    columns = matrix.column_count
    if rows == 0:
        raise _validation_error(
            "budget_exceeded", "canonical-form operations require a nonempty matrix"
        )
    if rows != columns:
        raise _validation_error(
            "budget_exceeded", "canonical-form operations require a square matrix"
        )
    if rows > MAX_CANONICAL_FORM_DIMENSION:
        raise _validation_error(
            "budget_exceeded",
            f"canonical-form operations are bounded to {MAX_CANONICAL_FORM_DIMENSION} x "
            f"{MAX_CANONICAL_FORM_DIMENSION} matrices",
        )
    require_matrix_scalar_digits(
        matrix.entries,
        maximum=MAX_CANONICAL_FORM_SCALAR_DIGITS,
        label="canonical-form matrix",
    )


def _admit_matrix_polynomial(
    matrix: RationalMatrix,
    polynomial: RationalPolynomial,
) -> None:
    try:
        _admit_matrix_polynomial_evaluation(matrix, polynomial)
    except PydanticCustomError as exc:
        raise OperationDomainValidationError(
            location=("matrix",), code=exc.type, message=exc.message()
        ) from exc
    except ValueError as exc:
        raise OperationDomainValidationError(
            location=("matrix",), code="matrix.domain_invalid", message=str(exc)
        ) from exc


def _admit_square(matrix: RationalMatrix) -> None:
    try:
        _admit_square_matrix(matrix)
    except PydanticCustomError as exc:
        raise OperationDomainValidationError(
            location=("matrix",), code=exc.type, message=exc.message()
        ) from exc
    except ValueError as exc:
        raise OperationDomainValidationError(
            location=("matrix",), code="matrix.domain_invalid", message=str(exc)
        ) from exc


def _matrix_entries(
    matrix: RationalMatrix,
) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(tuple(value.as_fraction() for value in row) for row in matrix.entries)


def _to_monic_polynomial(
    coefficients: Sequence[Fraction], *, variable: str = "t"
) -> MonicPolynomial:
    from jacobian.math.polynomials.values import monic_polynomial_from_coefficients

    return monic_polynomial_from_coefficients(
        tuple(
            CanonicalRational.from_fraction(coefficient) for coefficient in coefficients
        ),
        variable=variable,
    )


def _dense_polynomial_coefficients(
    polynomial: RationalPolynomial,
) -> tuple[Fraction, ...]:
    degree = max(
        (term.exponents[0] for term in polynomial.polynomial.terms),
        default=0,
    )
    coefficients = [Fraction(0)] * (degree + 1)
    for term in polynomial.polynomial.terms:
        coefficients[term.exponents[0]] = term.coefficient.as_fraction()
    return tuple(coefficients)


def evaluate_matrix_polynomial_value(
    matrix: RationalMatrix,
    polynomial: RationalPolynomial,
) -> RationalMatrix:
    _admit_matrix_polynomial(matrix, polynomial)
    return _evaluate_matrix_polynomial_value(matrix, polynomial)


def _evaluate_matrix_polynomial_value(
    matrix: RationalMatrix,
    polynomial: RationalPolynomial,
) -> RationalMatrix:
    evaluated = _evaluate_polynomial(
        _matrix_entries(matrix),
        _dense_polynomial_coefficients(polynomial),
    )
    return rational_matrix_from_fractions(evaluated)


def _polynomial_from_coefficients(
    coefficients: Sequence[Fraction], variable: str
) -> RationalPolynomial:
    """Encode increasing-degree coefficients in the canonical sparse form."""

    terms = tuple(
        RationalPolynomialTerm(
            coefficient=CanonicalRational.from_fraction(coefficient),
            exponents=(degree,),
        )
        for degree, coefficient in reversed(tuple(enumerate(coefficients)))
        if coefficient
    )
    return RationalPolynomial(
        variables=(variable,), polynomial=SparseRationalPolynomial(terms=terms)
    )


def _divide_polynomials(
    dividend: RationalPolynomial, divisor: MonicPolynomial
) -> tuple[RationalPolynomial, RationalPolynomial]:
    """Perform exact univariate Euclidean division over QQ."""

    variable = dividend.variables[0]
    remainder = {
        term.exponents[0]: term.coefficient.as_fraction()
        for term in dividend.polynomial.terms
    }
    divisor_coefficients = {
        term.exponents[0]: term.coefficient.as_fraction()
        for term in divisor.polynomial.terms
    }
    divisor_degree = divisor.polynomial.terms[0].exponents[0]
    quotient: dict[int, Fraction] = {}
    while remainder and max(remainder) >= divisor_degree:
        degree = max(remainder)
        shift = degree - divisor_degree
        factor = remainder[degree]  # the divisor is monic
        quotient[shift] = quotient.get(shift, Fraction(0)) + factor
        for divisor_exponent, divisor_coefficient in divisor_coefficients.items():
            exponent = divisor_exponent + shift
            value = remainder.get(exponent, Fraction(0)) - factor * divisor_coefficient
            if value:
                remainder[exponent] = value
            else:
                remainder.pop(exponent, None)
    return (
        _polynomial_from_coefficients(
            [
                quotient.get(index, Fraction(0))
                for index in range(max(quotient, default=-1) + 1)
            ],
            variable,
        ),
        _polynomial_from_coefficients(
            [
                remainder.get(index, Fraction(0))
                for index in range(max(remainder, default=-1) + 1)
            ],
            variable,
        ),
    )


def _coefficient_growth_digits(
    terms: Sequence[RationalPolynomialTerm],
) -> int | None:
    """Bound one coefficient family's common-denominator aggregate height.

    A quotient coefficient can collect contributions from several source
    coefficients. Charging only the largest source component therefore misses
    the product of unrelated denominators (and the corresponding sum of
    lifted numerators). Keep the common denominator and absolute lifted
    numerator sum capped at one canonical rational component; callers reject a
    saturated result before division starts.
    """

    common_denominator = _capped_lcm(term.coefficient.den for term in terms)
    if common_denominator > _MAX_RESULT_COMPONENT:
        return None
    aggregate_numerator = 0
    for term in terms:
        coefficient = term.coefficient
        lifted = _capped_multiply(
            abs(coefficient.num), common_denominator // coefficient.den
        )
        aggregate_numerator = _capped_add(aggregate_numerator, lifted)
        if aggregate_numerator > _MAX_RESULT_COMPONENT:
            return None
    return max(
        _integer_decimal_digits(common_denominator),
        _integer_decimal_digits(aggregate_numerator),
        max(
            (canonical_rational_component_digits(term.coefficient) for term in terms),
            default=1,
        ),
    )


def _division_support_bound(
    polynomial: RationalPolynomial, divisor: MonicPolynomial
) -> int:
    """Return an upper bound on quotient support before rational division.

    Long division can create a lower-degree term at every cancellation. A
    support-only simulation follows those possible shifts while ignoring
    coefficient cancellation, so its count safely bounds the canonical
    quotient carrier without materializing any exact rational intermediate.
    Monomial moduli take the particularly useful fast path: their support has
    no lower shifts, so a high-degree monomial remains one quotient term.
    """

    remaining = {term.exponents[0] for term in polynomial.polynomial.terms}
    divisor_terms = divisor.polynomial.terms
    divisor_degree = divisor_terms[0].exponents[0]
    lower_support = {term.exponents[0] for term in divisor_terms[1:]}
    quotient_support: set[int] = set()
    while remaining:
        degree = max(remaining)
        if degree < divisor_degree:
            break
        remaining.remove(degree)
        shift = degree - divisor_degree
        quotient_support.add(shift)
        if len(quotient_support) > MAX_POLYNOMIAL_TERMS:
            return len(quotient_support)
        remaining.update(shift + exponent for exponent in lower_support)
    return len(quotient_support)


def _bounded_exact_division_presolve(
    dividend: RationalPolynomial, divisor: MonicPolynomial
) -> tuple[RationalPolynomial, RationalPolynomial] | None:
    """Try exact division while bounding every presolve intermediate.

    The support ledger deliberately ignores coefficients, so it can reject a
    sparse quotient whose high-degree cancellations are obvious from the
    source. This presolve recovers those cases without admitting unrestricted
    exact arithmetic: every product and sum must fit one canonical rational
    component, and the accumulated digit-work charge must stay within the
    remainder-operation budget. ``None`` leaves the conservative support and
    growth admission in charge.
    """

    variable = dividend.variables[0]
    remaining = {
        term.exponents[0]: term.coefficient.as_fraction()
        for term in dividend.polynomial.terms
    }
    divisor_coefficients = {
        term.exponents[0]: term.coefficient.as_fraction()
        for term in divisor.polynomial.terms
    }
    divisor_degree = divisor.polynomial.terms[0].exponents[0]
    quotient: dict[int, Fraction] = {}
    digit_work = 0

    while remaining and max(remaining) >= divisor_degree:
        degree = max(remaining)
        shift = degree - divisor_degree
        factor = remaining[degree]
        quotient[shift] = factor
        if len(quotient) > MAX_POLYNOMIAL_TERMS:
            return None
        factor_digits = max(
            _integer_decimal_digits(abs(factor.numerator)),
            _integer_decimal_digits(factor.denominator),
        )
        for divisor_exponent, divisor_coefficient in divisor_coefficients.items():
            old = remaining.get(divisor_exponent + shift)
            coefficient_digits = max(
                _integer_decimal_digits(abs(divisor_coefficient.numerator)),
                _integer_decimal_digits(divisor_coefficient.denominator),
            )
            old_digits = (
                max(
                    _integer_decimal_digits(abs(old.numerator)),
                    _integer_decimal_digits(old.denominator),
                )
                if old is not None
                else 1
            )
            operation_digits = factor_digits + coefficient_digits + old_digits
            digit_work += operation_digits**2
            if digit_work > MAX_MATRIX_POLYNOMIAL_REMAINDER_DIGIT_WORK:
                return None
            # The product's unreduced components are bounded by the operand
            # component sums. Refuse before materializing a wider integer.
            if factor_digits + coefficient_digits > MAX_CANONICAL_RATIONAL_DIGITS:
                return None
            product = factor * divisor_coefficient
            if old is None:
                value = -product
            else:
                # Clearing both denominators gives a component bound before
                # Fraction performs the exact reduction or cancellation.
                if (
                    max(
                        _integer_decimal_digits(abs(old.numerator))
                        + _integer_decimal_digits(product.denominator)
                        + 1,
                        _integer_decimal_digits(abs(product.numerator))
                        + _integer_decimal_digits(old.denominator)
                        + 1,
                        _integer_decimal_digits(old.denominator)
                        + _integer_decimal_digits(product.denominator),
                    )
                    > MAX_CANONICAL_RATIONAL_DIGITS
                ):
                    return None
                value = old - product
            if value:
                if (
                    max(
                        _integer_decimal_digits(abs(value.numerator)),
                        _integer_decimal_digits(value.denominator),
                    )
                    > MAX_CANONICAL_RATIONAL_DIGITS
                ):
                    return None
                remaining[divisor_exponent + shift] = value
            else:
                remaining.pop(divisor_exponent + shift, None)

    return (
        _polynomial_from_coefficients(
            [
                quotient.get(index, Fraction(0))
                for index in range(max(quotient, default=-1) + 1)
            ],
            variable,
        ),
        _polynomial_from_coefficients(
            [
                remaining.get(index, Fraction(0))
                for index in range(max(remaining, default=-1) + 1)
            ],
            variable,
        ),
    )


def reduce_matrix_polynomial(
    matrix: RationalMatrix, polynomial: RationalPolynomial
) -> tuple[MonicPolynomial, RationalPolynomial, RationalPolynomial]:
    """Return the minimal polynomial and exact quotient/remainder of ``polynomial``."""

    _admit_square(matrix)
    if len(polynomial.variables) != 1:
        raise OperationDomainValidationError(
            location=("polynomial",),
            code="matrix.polynomial.remainder.variable",
            message="polynomial reduction requires exactly one variable",
        )
    try:
        require_polynomial_budget(
            polynomial,
            maximum_terms=MAX_POLYNOMIAL_TERMS,
            maximum_exponent=MAX_POLYNOMIAL_EXPONENT,
            maximum_coefficient_digits=MAX_CANONICAL_RATIONAL_DIGITS,
            label="matrix polynomial remainder",
        )
    except ValueError as exc:
        raise OperationDomainValidationError(
            location=("polynomial",),
            code="matrix.polynomial.remainder.budget",
            message=str(exc),
        ) from exc
    source_degree = max(
        (term.exponents[0] for term in polynomial.polynomial.terms), default=0
    )
    # A zero or constant source needs no Euclidean quotient-growth work.  Keep
    # the square-matrix admission above and still compute the minimal
    # polynomial, which is part of this operation's result, before returning
    # the source polynomial unchanged as the remainder.
    if source_degree == 0:
        minimal_coefficients = _minimal_polynomial_coefficients(_matrix_entries(matrix))
        minimal = _to_monic_polynomial(
            minimal_coefficients, variable=polynomial.variables[0]
        )
        return (
            minimal,
            _polynomial_from_coefficients((), polynomial.variables[0]),
            polynomial,
        )
    # The matrix admission above bounds the Krylov computation. Compute this
    # operation's actual modulus before estimating quotient growth: its degree
    # and nonzero support, rather than the dense characteristic envelope, are
    # the quantities the Euclidean division will use.
    minimal_coefficients = _minimal_polynomial_coefficients(_matrix_entries(matrix))
    minimal = _to_monic_polynomial(
        minimal_coefficients, variable=polynomial.variables[0]
    )
    minimal_terms = minimal.polynomial.terms
    minimal_degree = minimal_terms[0].exponents[0]
    if source_degree < minimal_degree:
        return (
            minimal,
            _polynomial_from_coefficients((), polynomial.variables[0]),
            polynomial,
        )

    # The support-only division ledger is tighter than charging every degree
    # through the source exponent. In particular, t^D divided by t has one
    # quotient term for any admitted exponent D.
    quotient_support = _division_support_bound(polynomial, minimal)
    support_rejected = quotient_support > MAX_POLYNOMIAL_TERMS

    # A monomial modulus only shifts source terms. There are no coefficient
    # products or accumulations to charge, so high exponents retain the source
    # component bound and the support ledger above is sufficient.
    if len(minimal_terms) == 1:
        if support_rejected:
            raise OperationResourceAdmissionError(
                location=("polynomial",),
                code="matrix.polynomial.remainder.output",
                message="polynomial remainder quotient support exceeds the canonical term bound",
            )
        quotient, remainder = _divide_polynomials(polynomial, minimal)
        return minimal, quotient, remainder

    source_height = _coefficient_growth_digits(polynomial.polynomial.terms)
    modulus_height = _coefficient_growth_digits(minimal_terms)
    if source_height is None or modulus_height is None:
        raise OperationResourceAdmissionError(
            location=("polynomial",),
            code="matrix.polynomial.remainder.output",
            message=(
                "matrix polynomial coefficient common-denominator or aggregate "
                "growth exceeds the canonical "
                f"{MAX_CANONICAL_RATIONAL_DIGITS:,}-digit exact-arithmetic bound"
            ),
        )

    quotient_degree = source_degree - minimal_degree
    division_steps = quotient_degree + 1
    nonleading_support = len(minimal_terms) - 1
    support_digits = _integer_decimal_digits(max(1, nonleading_support))
    # Each recurrence step multiplies by at most one modulus coefficient and
    # may collect the supported lower shifts. The common-denominator and
    # aggregate numerator heights account for unrelated source/modulus
    # denominators before this recurrence charge is applied.
    estimated_digits = source_height + division_steps * (
        modulus_height + support_digits + 1
    )
    digit_work = (
        len(polynomial.polynomial.terms)
        * division_steps
        * max(1, nonleading_support)
        * (estimated_digits**2)
    )
    growth_rejected = estimated_digits > MAX_CANONICAL_RATIONAL_DIGITS or (
        digit_work > MAX_MATRIX_POLYNOMIAL_REMAINDER_DIGIT_WORK
    )
    if support_rejected or growth_rejected:
        presolved = _bounded_exact_division_presolve(polynomial, minimal)
        if presolved is not None:
            quotient, remainder = presolved
            return minimal, quotient, remainder
    if support_rejected:
        raise OperationResourceAdmissionError(
            location=("polynomial",),
            code="matrix.polynomial.remainder.output",
            message="polynomial remainder quotient support exceeds the canonical term bound",
        )
    if growth_rejected:
        raise OperationResourceAdmissionError(
            location=("polynomial",),
            code="matrix.polynomial.remainder.output",
            message="polynomial remainder quotient growth exceeds the admitted exact-arithmetic bound",
        )
    quotient, remainder = _divide_polynomials(polynomial, minimal)
    return minimal, quotient, remainder


def _minimal_polynomial_components(
    matrix: RationalMatrix,
) -> tuple[MonicPolynomial, MonicPolynomial]:
    """Admit one matrix and compute its minimal and characteristic values."""

    _admit_square(matrix)
    entries = _matrix_entries(matrix)
    return (
        _to_monic_polynomial(_minimal_polynomial_coefficients(entries)),
        _to_monic_polynomial(characteristic_polynomial(entries)),
    )


def _rational_canonical_components(
    matrix: RationalMatrix,
) -> tuple[tuple[InvariantFactorEntry, ...], MonicPolynomial, MonicPolynomial]:
    """Admit one matrix and compute all rational-canonical components."""

    _admit_square(matrix)
    entries = _matrix_entries(matrix)
    factors = invariant_factors(entries)
    minimal = _minimal_polynomial_coefficients(entries)
    characteristic = characteristic_polynomial(entries)
    invariant_entries = tuple(
        InvariantFactorEntry(
            factor=_to_monic_polynomial(coefficients),
            block_size=len(coefficients) - 1,
        )
        for coefficients in factors
    )
    return (
        invariant_entries,
        _to_monic_polynomial(characteristic),
        _to_monic_polynomial(minimal),
    )


def _primary_decomposition_components(
    matrix: RationalMatrix,
) -> tuple[tuple[MonicPolynomial, ...], MonicPolynomial]:
    """Admit one matrix and compute its primary components and minimal value."""

    _admit_square(matrix)
    entries = _matrix_entries(matrix)
    components = primary_decomposition(entries)
    minimal_coefficients = [Fraction(1)]
    for component in components:
        product = [Fraction(0)] * (len(minimal_coefficients) + len(component) - 1)
        for left_index, left in enumerate(minimal_coefficients):
            for right_index, right in enumerate(component):
                product[left_index + right_index] += left * right
        minimal_coefficients = product
    return (
        tuple(_to_monic_polynomial(coefficient) for coefficient in components),
        _to_monic_polynomial(minimal_coefficients),
    )


def verify_minimal_polynomial(claim: MinimalPolynomialResult) -> bool:
    """Verify minimal and characteristic polynomials against the matrix."""

    if not isinstance(claim, MinimalPolynomialResult):
        return False
    try:
        minimal, characteristic = _minimal_polynomial_components(claim.matrix)
        expected = MinimalPolynomialResult._from_kernel(
            matrix=claim.matrix,
            minimal_polynomial=minimal,
            characteristic_polynomial=characteristic,
        )
        return expected == claim
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False


def verify_rational_canonical_form(claim: RationalCanonicalFormResult) -> bool:
    """Verify invariant factors and derived polynomials against the matrix."""

    if not isinstance(claim, RationalCanonicalFormResult):
        return False
    try:
        factors, characteristic, minimal = _rational_canonical_components(claim.matrix)
        expected = RationalCanonicalFormResult._from_kernel(
            matrix=claim.matrix,
            invariant_factors=factors,
            characteristic_polynomial=characteristic,
            minimal_polynomial=minimal,
        )
        return expected == claim
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False


def verify_primary_decomposition(claim: PrimaryDecompositionResult) -> bool:
    """Verify primary components and their product against the matrix."""

    if not isinstance(claim, PrimaryDecompositionResult) or not isinstance(
        claim.components, tuple
    ):
        return False
    try:
        components, minimal = _primary_decomposition_components(claim.matrix)
        if minimal != claim.minimal_polynomial or len(components) != len(
            claim.components
        ):
            return False
        # Component order is incidental; each exact polynomial must occur once.
        unmatched = list(components)
        for component in claim.components:
            if component not in unmatched:
                return False
            unmatched.remove(component)
        return True
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False


def invariant_factor_profile(matrix: RationalMatrix) -> InvariantFactorProfileResult:
    """Return the complete invariant-factor profile with field-bound relations."""

    factors, characteristic, minimal = _rational_canonical_components(matrix)
    return InvariantFactorProfileResult._from_kernel(
        matrix=matrix,
        invariant_factors=factors,
        characteristic_polynomial=characteristic,
        minimal_polynomial=minimal,
    )


def decide_similarity(left: RationalMatrix, right: RationalMatrix) -> SimilarityResult:
    """Decide similarity from complete invariant-factor data."""

    _admit_square(left)
    _admit_square(right)
    if len(left.entries) != len(right.entries):
        left_factors, _, _ = _rational_canonical_components(left)
        right_factors, _, _ = _rational_canonical_components(right)
        return SimilarityResult._from_kernel(
            left=left,
            right=right,
            similar=False,
            left_factors=left_factors,
            right_factors=right_factors,
        )
    left_factors, _, _ = _rational_canonical_components(left)
    right_factors, _, _ = _rational_canonical_components(right)
    left_key = tuple(tuple(entry.factor.coefficients) for entry in left_factors)
    right_key = tuple(tuple(entry.factor.coefficients) for entry in right_factors)
    return SimilarityResult._from_kernel(
        left=left,
        right=right,
        similar=left_key == right_key,
        left_factors=left_factors,
        right_factors=right_factors,
    )


def centralizer_basis(matrix: RationalMatrix) -> CentralizerResult:
    """Return a complete exact basis of the centralizer {X : AX = XA}."""

    _admit_centralizer_source(matrix)
    n = len(matrix.entries)
    entries = _matrix_entries(matrix)
    diagonal = tuple(entries[index][index] for index in range(n))
    is_diagonal = all(
        entries[row][column] == 0
        for row in range(n)
        for column in range(n)
        if row != column
    )
    is_scalar = is_diagonal and len(set(diagonal)) == 1
    basis: tuple[RationalMatrix, ...]
    if n == 2 and not is_scalar:
        # Every nonscalar 2-by-2 matrix has centralizer QQ[I, A].  This
        # algebraic path keeps a representable basis even when the entries of
        # the derived commutator system would exceed its height budget.
        basis = _centralizer_two_by_two_basis(matrix, entries)
        return CentralizerResult._from_kernel(matrix=matrix, dimension=2, basis=basis)
    if is_diagonal:
        multiplicities: dict[Fraction, int] = {}
        for value in diagonal:
            multiplicities[value] = multiplicities.get(value, 0) + 1
        basis_count = sum(size * size for size in multiplicities.values())
        _admit_centralizer_output_entries(n, basis_count)
        if is_scalar:
            # A scalar matrix has the full matrix algebra as its centralizer.
            basis = _centralizer_matrix_units(n)
        else:
            # For a diagonal matrix, X_ij is free exactly when the two
            # diagonal entries agree.  Preserve row-major matrix-unit order.
            basis = _centralizer_matrix_units(
                n,
                allowed={
                    (row, column)
                    for row in range(n)
                    for column in range(n)
                    if diagonal[row] == diagonal[column]
                },
            )
        return CentralizerResult._from_kernel(
            matrix=matrix, dimension=len(basis), basis=basis
        )

    if n > MAX_CANONICAL_FORM_DIMENSION:
        raise OperationResourceAdmissionError(
            location=("matrix",),
            code="matrix.centralizer.work",
            message=(
                "general centralizer systems are bounded to "
                f"order {MAX_CANONICAL_FORM_DIMENSION}"
            ),
        )
    rows = _centralizer_system(entries)
    _admit_centralizer_system(rows, n)
    vectors = _centralizer_nullspace(rows)
    basis = _centralizer_matrices_from_vectors(vectors, n)
    # The identity always commutes, so the centralizer is never empty.  The
    # nullity assertion also protects the owner-local free-column convention.
    if not basis:
        raise RuntimeError("centralizer basis does not contain the identity")
    if len(basis) != len(vectors):
        raise RuntimeError("centralizer basis cardinality disagrees with nullity")
    return CentralizerResult._from_kernel(
        matrix=matrix, dimension=len(basis), basis=basis
    )


def _centralizer_two_by_two_basis(
    matrix: RationalMatrix, entries: tuple[tuple[Fraction, ...], ...]
) -> tuple[RationalMatrix, RationalMatrix]:
    """Return the stable ``(I, A)`` basis for a nonscalar 2-by-2 matrix."""

    if not (entries[0][1] != 0 or entries[1][0] != 0 or entries[0][0] != entries[1][1]):
        raise RuntimeError("nonscalar two-by-two centralizer received a scalar matrix")
    identity = rational_matrix_from_fractions(
        ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1)))
    )
    return identity, matrix


def _centralizer_matrix_units(
    dimension: int,
    *,
    allowed: set[tuple[int, int]] | None = None,
) -> tuple[RationalMatrix, ...]:
    """Return matrix units in the stable row-major centralizer order."""

    # Scalars are frozen. Share them within this basis while keeping the
    # normal RationalMatrix shape and scalar checks for every unit.
    zero = CanonicalRational(num=0, den=1)
    one = CanonicalRational(num=1, den=1)
    empty = (zero,) * dimension
    rows = tuple((*empty[:j], one, *empty[j + 1 :]) for j in range(dimension))
    return tuple(
        RationalMatrix(
            entries=(empty,) * i + (rows[j],) + (empty,) * (dimension - i - 1)
        )
        for i in range(dimension)
        for j in range(dimension)
        if allowed is None or (i, j) in allowed
    )


def _admit_centralizer_source(matrix: RationalMatrix) -> None:
    """Bound source inspection without a neighboring canonical-form order cap."""

    if not isinstance(matrix, RationalMatrix):
        raise OperationDomainValidationError(
            location=("matrix",),
            code="matrix.domain_invalid",
            message="centralizer requires a RationalMatrix over QQ",
        )
    n = matrix.row_count
    if n == 0 or n != matrix.column_count:
        raise OperationDomainValidationError(
            location=("matrix",),
            code="matrix.shape_mismatch",
            message="centralizer requires a nonempty square matrix",
        )
    # Every centralizer has dimension at least n (over QQ as well), so even
    # the smallest dense basis stores n^3 cells. This also bounds source scans.
    _admit_centralizer_output_entries(n, n)
    if any(
        canonical_rational_component_digits(value) > MAX_CANONICAL_FORM_SCALAR_DIGITS
        for row in matrix.entries
        for value in row
    ):
        raise OperationResourceAdmissionError(
            location=("matrix",),
            code="matrix.centralizer.source_height",
            message=(
                "centralizer source components exceed the "
                f"{MAX_CANONICAL_FORM_SCALAR_DIGITS}-digit bound"
            ),
        )


def _admit_centralizer_output_entries(dimension: int, basis_count: int) -> None:
    if dimension * dimension * basis_count > MAX_CENTRALIZER_OUTPUT_ENTRIES:
        raise OperationResourceAdmissionError(
            location=("matrix",),
            code="matrix.centralizer.output",
            message=(
                "centralizer dense basis exceeds the "
                f"{MAX_CENTRALIZER_OUTPUT_ENTRIES:,}-entry allocation bound"
            ),
        )


def _charge_centralizer_presolve(work: int, amount: int) -> int:
    work += amount
    if work > MAX_CENTRALIZER_PRESOLVE_DIGIT_WORK:
        raise OperationResourceAdmissionError(
            location=("matrix",),
            code="matrix.centralizer.presolve",
            message=(
                "centralizer primitive-row reduction exceeds the "
                f"{MAX_CENTRALIZER_PRESOLVE_DIGIT_WORK:,}-unit digit-work bound"
            ),
        )
    return work


def _centralizer_system(
    entries: tuple[tuple[Fraction, ...], ...],
) -> tuple[tuple[Fraction, ...], ...]:
    """Build primitive integer equations with the same commutator kernel.

    Only diagonal differences require new rational arithmetic during assembly.
    Each row is cleared and divided by its integer content before estimating
    RREF work or determinant minors. All presolve costs remain source-priced.
    """

    n = len(entries)
    source_digits = max(
        max(
            _integer_decimal_digits(value.numerator),
            _integer_decimal_digits(value.denominator),
        )
        for row in entries
        for value in row
    )
    # Dense zero allocation plus n^2 differences of source components. Each
    # difference can have 2*d+1 numerator digits and 2*d denominator digits.
    work = _charge_centralizer_presolve(0, n**4 + n**2 * (2 * source_digits + 1) ** 2)
    rows: list[tuple[Fraction, ...]] = []
    for i in range(n):
        for j in range(n):
            row = [Fraction(0)] * (n * n)
            for k in range(n):
                row[k * n + j] = entries[i][k]
                if k != j:
                    row[i * n + k] = -entries[k][j]
            row[i * n + j] = entries[i][i] - entries[j][j]
            nonzero = tuple(value for value in row if value)
            denominator = 1
            for value in nonzero:
                # Price the product before lcm; any gcd cancellation can only
                # reduce this bound. No unbounded common denominator is built.
                digits = _decimal_digit_upper_bound(
                    denominator.bit_length() + value.denominator.bit_length()
                )
                work = _charge_centralizer_presolve(work, digits**2)
                denominator = lcm(denominator, value.denominator)
            largest_bits = max(
                (
                    abs(value.numerator).bit_length()
                    + denominator.bit_length()
                    - value.denominator.bit_length()
                    + 1
                    for value in nonzero
                ),
                default=1,
            )
            digits = _decimal_digit_upper_bound(
                max(largest_bits, denominator.bit_length())
            )
            # Denominator quotient, multiplication, gcd, and exact division;
            # charge the larger cleared-component or common-denominator width.
            work = _charge_centralizer_presolve(work, 4 * len(nonzero) * digits**2)
            cleared = tuple(
                value.numerator * (denominator // value.denominator) if value else 0
                for value in row
            )
            content = gcd(*cleared)
            rows.append(
                tuple(
                    Fraction(value // content) if content else Fraction(0)
                    for value in cleared
                )
            )
    return tuple(rows)


def _decimal_digit_upper_bound(bits: int) -> int:
    """Return a conservative decimal digit bound from a binary width."""

    if bits <= 0:
        return 1
    return (bits * 30_103 + 99_999) // 100_000


def _admit_centralizer_system(
    rows: tuple[tuple[Fraction, ...], ...], dimension: int
) -> None:
    """Admit derived RREF work and the exact basis height before FLINT."""

    system_axis = dimension * dimension
    scalar_digits = max(
        (_integer_decimal_digits(value.numerator) for row in rows for value in row),
        default=1,
    )
    work = system_axis * system_axis * system_axis * scalar_digits
    if work > MAX_CENTRALIZER_RREF_WORK:
        raise OperationResourceAdmissionError(
            location=("matrix",),
            code="matrix.centralizer.work",
            message=(
                "centralizer exact RREF work exceeds the "
                f"{MAX_CENTRALIZER_RREF_WORK:,}-unit owner-local bound"
            ),
        )

    # Primitive rows are integral. By Cramer's rule each fundamental free-
    # column coefficient is a ratio of rank-sized minors. Hadamard bounds both
    # numerator and denominator by the same product of row norms; denominators
    # from the source play no role after the kernel-preserving row scaling.
    row_norm_bits: list[int] = []
    for row in rows:
        largest = max((abs(value.numerator) for value in row), default=0)
        nonzero_count = sum(value != 0 for value in row)
        norm_bits = (nonzero_count.bit_length() + 1) // 2 if nonzero_count else 0
        row_norm_bits.append(largest.bit_length() + norm_bits)
    # The identity commutes, so rank is at most n^2 - 1.
    minor_bits = sum(sorted(row_norm_bits, reverse=True)[: system_axis - 1])
    output_digits = _decimal_digit_upper_bound(minor_bits)
    if output_digits > MAX_CANONICAL_FORM_SCALAR_DIGITS:
        raise OperationResourceAdmissionError(
            location=("matrix",),
            code="matrix.centralizer.output",
            message=(
                "centralizer basis components exceed the "
                f"{MAX_CANONICAL_FORM_SCALAR_DIGITS}-digit result bound"
            ),
        )
    output_digit_work = system_axis * system_axis * output_digits
    if output_digit_work > MAX_CENTRALIZER_OUTPUT_DIGIT_WORK:
        raise OperationResourceAdmissionError(
            location=("matrix",),
            code="matrix.centralizer.output",
            message=(
                "centralizer basis output exceeds the "
                f"{MAX_CENTRALIZER_OUTPUT_DIGIT_WORK:,}-unit owner-local bound"
            ),
        )


def _centralizer_nullspace(
    rows: tuple[tuple[Fraction, ...], ...],
) -> tuple[tuple[Fraction, ...], ...]:
    """Compute fundamental free-column nullspace vectors through FLINT."""

    from jacobian.math.matrices._flint import rational_rref

    reduced, rank = rational_rref(rows)
    pivots = tuple(
        next(column for column, value in enumerate(row) if value)
        for row in reduced[:rank]
    )
    pivot_set = set(pivots)
    free_columns = tuple(
        column for column in range(len(rows[0])) if column not in pivot_set
    )
    vectors: list[tuple[Fraction, ...]] = []
    for free_column in free_columns:
        vector = [Fraction(0) for _ in range(len(rows[0]))]
        vector[free_column] = Fraction(1)
        for pivot_row, pivot_column in enumerate(pivots):
            vector[pivot_column] = -reduced[pivot_row][free_column]
        vectors.append(tuple(vector))
    if len(vectors) + rank != len(rows[0]):
        raise RuntimeError("centralizer nullity disagrees with backend rank")
    return tuple(vectors)


def _centralizer_matrices_from_vectors(
    vectors: tuple[tuple[Fraction, ...], ...], dimension: int
) -> tuple[RationalMatrix, ...]:
    return tuple(
        rational_matrix_from_fractions(
            tuple(
                tuple(vector[row * dimension + column] for column in range(dimension))
                for row in range(dimension)
            )
        )
        for vector in vectors
    )
