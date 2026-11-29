"""Exact composition of bounded rational coordinate maps."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, NoReturn

from jacobian._exact import CanonicalRational
from jacobian._execution import (
    bind_request_deadline,
    current_request_execution,
    request_checkpoint,
    request_execution,
)
from jacobian.canonical import encode_strict_json
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.polynomials._conversions import (
    rational_polynomial_from_sympy,
    sparse_rational_polynomial_to_sympy,
    symbols_for_variables,
)
from jacobian.math.polynomials.rational_functions._bounds import (
    BoundWorkCategory,
    FractionBound,
    PolynomialBound,
    RationalFunctionBoundLimits,
    _add_polynomials,
    _fraction_bound,
    _multiply_polynomials,
    _one_polynomial,
    _polynomial_backend_conversion_work_units,
    _recognition_work_units,
    _remove_guaranteed_common_monomial,
    _total_degree_term_bound,
    _validate_canonical_result_bound,
    _zero_polynomial,
)
from jacobian.math.polynomials.rational_functions._recognition_process import (
    RationalFunctionRecognitionCandidate,
    recognize_canonical_rational_functions,
)
from jacobian.math.polynomials.rational_functions.composition._models import (
    RationalFunctionMapComposition,
    guard_key,
)
from jacobian.math.polynomials.rational_functions.gradient._gcd_process import (
    KernelBatchInputLimitError,
    normalize_admitted_fractions,
)
from jacobian.math.polynomials.rational_functions.gradient._kernel import (
    _normalize_fraction,
)
from jacobian.math.polynomials.rational_functions.gradient.operations import (
    _recognize_source,
)
from jacobian.math.polynomials.rational_functions.values import RationalFunctionMap
from jacobian.math.polynomials.values import (
    RationalFunction,
    RationalPolynomial,
    RationalPolynomialTerm,
    SparseRationalPolynomial,
)

MAX_COMPOSITION_WORK = 25_000_000
MAX_COMPOSITION_TERMS = 65_536
MAX_COMPOSITION_BITS = 8_388_608
MAX_COMPOSITION_RAW_EXPONENT = 32_768


def _reject(reason: str, message: str) -> NoReturn:
    raise OperationResourceAdmissionError(
        location=("outer", "inner"),
        code=f"rational_function_map.compose.{reason}",
        message=message,
    )


def _reject_undefined_outer_denominator() -> NoReturn:
    raise OperationDomainValidationError(
        location=("outer", "components"),
        code="rational_function_map.compose.undefined_outer_denominator",
        message="an outer denominator vanishes identically after substitution",
    )


def _component_identity(component: RationalFunction) -> bytes:
    return encode_strict_json(component.model_dump(mode="json"))


def _recognize_composition_sources(
    components: tuple[RationalFunction, ...], *, deadline: float
) -> None:
    """Recognize all admitted nontrivial composition sources in one worker."""

    candidates: list[RationalFunctionRecognitionCandidate] = []
    for index, component in enumerate(components):
        request_checkpoint("before composition source recognition")
        if (
            not component.numerator.terms
            or not component.variables
            or len(component.denominator.terms) == 1
        ):
            # Preserve the direct exact checks for cases with an immediate
            # coprimality witness; only GCD-backed cases enter the worker batch.
            _recognize_source(component, deadline)
            continue
        candidates.append(
            RationalFunctionRecognitionCandidate(
                owner="tensor", component=index, value=component
            )
        )
    if not candidates:
        return
    recognition = recognize_canonical_rational_functions(
        tuple(candidates), deadline=deadline
    )
    if recognition.non_coprime is not None:
        raise OperationDomainValidationError(
            location=(),
            code="not_coprime",
            message="rational-function numerator and denominator must be coprime",
        )


def _equal_inner_substitution_vanishes(
    polynomial: SparseRationalPolynomial,
    inner_components: tuple[RationalFunction, ...],
    ledger: _Ledger,
) -> bool:
    """Return whether scalar-equivalent inner coordinates cancel the polynomial."""

    if not polynomial.terms or len(inner_components) != len(
        polynomial.terms[0].exponents
    ):
        return False
    identities: list[tuple[bytes, object]] = []
    factors: list[Fraction] = []
    for component in inner_components:
        numerator = component.numerator
        denominator = encode_strict_json(component.denominator.model_dump(mode="json"))
        key: tuple[bytes, object]
        if not numerator.terms:
            key = (denominator, ())
            factor = Fraction(1)
        else:
            pivot = numerator.terms[0].coefficient.as_fraction()
            pivot_bits = _bits_for_fraction(pivot)
            source_bits = sum(
                _bits_for_fraction(term.coefficient.as_fraction())
                for term in numerator.terms
            )
            estimated = source_bits + pivot_bits
            estimated += sum(
                _bits_for_fraction(term.coefficient.as_fraction()) + pivot_bits + 1
                for term in numerator.terms
            )
            if ledger.work + estimated > MAX_COMPOSITION_WORK:
                identities.append((denominator, _component_identity(component)))
                factors.append(Fraction(1))
                continue
            ledger.charge("multiplication", estimated)
            shape = tuple(
                (
                    term.exponents,
                    term.coefficient.as_fraction() / pivot,
                )
                for term in numerator.terms
            )
            key = (denominator, shape)
            factor = pivot
        identities.append(key)
        factors.append(factor)
        ledger.charge("recognition", max(1, len(numerator.terms)))
    representative: dict[tuple[bytes, object], int] = {}
    for index, identity in enumerate(identities):
        representative.setdefault(identity, index)
    collapsed: dict[tuple[int, ...], Fraction] = {}
    for term in polynomial.terms:
        exponents = [0] * len(term.exponents)
        coefficient = term.coefficient.as_fraction()
        for axis, degree in enumerate(term.exponents):
            representative_axis = representative[identities[axis]]
            exponents[representative_axis] += degree
            if degree:
                coefficient_bits = _bits_for_fraction(coefficient)
                factor_bits = _bits_for_fraction(factors[axis])
                ledger.charge(
                    "multiplication",
                    degree * (coefficient_bits + factor_bits + 1),
                )
            coefficient *= factors[axis] ** degree
        slot = tuple(exponents)
        ledger.charge("addition", _bits_for_fraction(coefficient) + 1)
        collapsed[slot] = collapsed.get(slot, Fraction(0)) + coefficient
    return all(coefficient == 0 for coefficient in collapsed.values())


class _Ledger:
    def __init__(self) -> None:
        self.work = 0
        self.limits = RationalFunctionBoundLimits(
            raw_terms=4_096,
            raw_digits=4_096,
            result_exponent=64,
            result_terms=256,
            result_digits=128,
            label="Rational map composition",
            reject=_reject,
        )

    def charge(self, category: BoundWorkCategory, amount: int) -> None:
        request_checkpoint(f"during rational map composition {category}")
        self.work += amount
        if self.work > MAX_COMPOSITION_WORK:
            _reject(
                "work_budget",
                "rational map composition exceeds its aggregate coefficient-work bound",
            )


class _Allocation:
    """Bound exact sparse terms and coefficient bits retained by the result."""

    def __init__(self) -> None:
        self.terms = 0
        self.bits = 0

    def charge(self, terms: int, bits: int) -> None:
        request_checkpoint("during rational map composition allocation")
        self.terms += terms
        self.bits += bits
        if self.terms > MAX_COMPOSITION_TERMS:
            _reject(
                "allocation",
                "composition source, guards, or complete output exceeds "
                f"{MAX_COMPOSITION_TERMS} polynomial terms",
            )
        if self.bits > MAX_COMPOSITION_BITS:
            _reject(
                "allocation",
                "composition source, guards, or complete output exceeds "
                f"{MAX_COMPOSITION_BITS} coefficient bits",
            )


def _support_bound(polynomial: PolynomialBound) -> int:
    """Use the shared coordinate and total-degree support bound."""
    return _total_degree_term_bound(polynomial)


def _check_raw_exponents(polynomial: PolynomialBound) -> None:
    if any(degree > MAX_COMPOSITION_RAW_EXPONENT for degree in polynomial.degrees):
        _reject(
            "intermediate_exponent",
            "substitution exceeds the sparse polynomial exponent envelope",
        )


@dataclass(frozen=True)
class _SubstitutionBound:
    numerator: PolynomialBound
    denominator: PolynomialBound


@dataclass(frozen=True)
class _PreparedPolynomial:
    """A backend-free sparse polynomial retained for execution."""

    terms: tuple[tuple[Fraction, tuple[int, ...]], ...]


@dataclass(frozen=True)
class _PreparedComposition:
    numerator: _PreparedPolynomial | None
    numerator_denominator: _PreparedPolynomial | None
    denominator: _PreparedPolynomial | None
    denominator_denominator: _PreparedPolynomial | None


def _bits_for_fraction(value: Fraction) -> int:
    return value.numerator.bit_length() + value.denominator.bit_length()


def _charge_source(
    value: RationalFunction, ledger: _Ledger, allocation: _Allocation
) -> None:
    for polynomial in (value.numerator, value.denominator):
        allocation.charge(
            len(polynomial.terms),
            sum(
                _bits_for_fraction(term.coefficient.as_fraction())
                for term in polynomial.terms
            ),
        )
    ledger.charge(
        "source_conversion",
        (len(value.numerator.terms) + len(value.denominator.terms))
        * (len(value.variables) + 1),
    )


def _power(
    source: PolynomialBound,
    exponent: int,
    variable_count: int,
    ledger: _Ledger,
) -> PolynomialBound:
    if exponent == 0:
        return _one_polynomial(variable_count)
    if source.is_zero:
        return _zero_polynomial(variable_count)
    result = _one_polynomial(variable_count)
    for _ in range(exponent):
        result = _multiply_polynomials(result, source, ledger)
    return result


def _substitute_bound(
    polynomial: SparseRationalPolynomial,
    inner_bounds: tuple[FractionBound, ...],
    ledger: _Ledger,
    *,
    reuse_powers: bool = True,
) -> _SubstitutionBound:
    """Bound a cleared-denominator substitution before any CAS expansion.

    Reuse power bounds only when the non-monomial backend shares those exact
    powers during substitution; the specialized monomial path retains per-use
    accounting for its separate scalar-power execution.
    """
    variable_count = len(inner_bounds[0].numerator.degrees) if inner_bounds else 0
    if not polynomial.terms:
        return _SubstitutionBound(
            numerator=_zero_polynomial(variable_count),
            denominator=_one_polynomial(variable_count),
        )
    powers = tuple(
        max(term.exponents[axis] for term in polynomial.terms)
        for axis in range(len(inner_bounds))
    )
    power_cache: dict[tuple[int, str, int], PolynomialBound] = {}

    def power(
        axis: int, kind: str, source: PolynomialBound, exponent: int
    ) -> PolynomialBound:
        # Keep the estimate cache aligned with concrete numerator/denominator
        # powers in ``substitute``. Distinct axes may have equal bounds without
        # representing the same polynomial, so bounds alone are not a safe key.
        if not reuse_powers:
            return _power(source, exponent, variable_count, ledger)
        key = (axis, kind, exponent)
        cached = power_cache.get(key)
        if cached is None:
            cached = _power(source, exponent, variable_count, ledger)
            power_cache[key] = cached
        return cached

    denominator = _one_polynomial(variable_count)
    for axis, (bound, exponent) in enumerate(zip(inner_bounds, powers, strict=True)):
        denominator = _multiply_polynomials(
            denominator,
            power(axis, "denominator", bound.denominator, exponent),
            ledger,
        )
        _check_raw_exponents(denominator)
    numerator: PolynomialBound | None = None
    for term in polynomial.terms:
        product = _one_polynomial(variable_count)
        coefficient = term.coefficient.as_fraction()
        # A zero inner coordinate annihilates this monomial when its exponent
        # is positive. The denominator is still formed from its canonical one.
        for axis, (bound, exponent, common_power) in enumerate(
            zip(inner_bounds, term.exponents, powers, strict=True)
        ):
            if bound.is_zero and exponent:
                product = _zero_polynomial(variable_count)
                break
            product = _multiply_polynomials(
                product,
                power(axis, "numerator", bound.numerator, exponent),
                ledger,
            )
            _check_raw_exponents(product)
            product = _multiply_polynomials(
                product,
                power(
                    axis,
                    "denominator",
                    bound.denominator,
                    common_power - exponent,
                ),
                ledger,
            )
            _check_raw_exponents(product)
        if product.is_zero:
            continue
        product = replace(
            product,
            coefficient_digits=product.coefficient_digits
            + max(1, len(str(abs(coefficient)))),
            rational_content=product.rational_content * coefficient,
        )
        numerator = (
            product
            if numerator is None
            else _add_polynomials(numerator, product, ledger)
        )
    if numerator is None:
        numerator = _zero_polynomial(variable_count)
    return _SubstitutionBound(numerator=numerator, denominator=denominator)


def _monomial_inner(value: RationalFunction) -> tuple[Fraction, tuple[int, ...]] | None:
    if len(value.denominator.terms) != 1 or value.denominator.terms[0].exponents != (
        0,
    ) * len(value.variables):
        return None
    if len(value.numerator.terms) != 1:
        return None
    term = value.numerator.terms[0]
    return term.coefficient.as_fraction(), term.exponents


def _substitute_monomial(
    polynomial: SparseRationalPolynomial,
    monomials: tuple[tuple[Fraction, tuple[int, ...]], ...],
    ledger: _Ledger,
    *,
    charge: bool = True,
) -> _PreparedPolynomial:
    if not polynomial.terms:
        return _PreparedPolynomial(())
    combined: dict[tuple[int, ...], Fraction] = {}
    for source_term in polynomial.terms:
        coefficient = source_term.coefficient.as_fraction()
        exponents = [0] * len(monomials[0][1]) if monomials else []
        for scalar, monomial_exponents, exponent in zip(
            (item[0] for item in monomials),
            (item[1] for item in monomials),
            source_term.exponents,
            strict=True,
        ):
            coefficient *= scalar**exponent
            for axis, power in enumerate(monomial_exponents):
                exponents[axis] += power * exponent
        exponent_tuple = tuple(exponents)
        if any(exponent > MAX_COMPOSITION_RAW_EXPONENT for exponent in exponent_tuple):
            _reject(
                "intermediate_exponent",
                "substitution exceeds the sparse polynomial exponent envelope",
            )
        combined[exponent_tuple] = (
            combined.get(exponent_tuple, Fraction(0)) + coefficient
        )
        if charge:
            ledger.charge("multiplication", len(monomials) + len(exponent_tuple) + 1)
    return _PreparedPolynomial(
        tuple(
            (coefficient, exponents)
            for exponents, coefficient in sorted(combined.items(), reverse=True)
            if coefficient
        )
    )


def _prepared_to_sparse(value: _PreparedPolynomial) -> SparseRationalPolynomial:
    return SparseRationalPolynomial(
        terms=tuple(
            RationalPolynomialTerm(
                coefficient=CanonicalRational.from_fraction(coefficient),
                exponents=exponents,
            )
            for coefficient, exponents in value.terms
        )
    )


def _monic_guard(value: RationalFunction) -> RationalPolynomial | None:
    if not value.numerator.terms:
        _reject_undefined_outer_denominator()
    if len(value.numerator.terms) == 1 and not any(value.numerator.terms[0].exponents):
        return None
    polynomial = sparse_rational_polynomial_to_sympy(value.numerator, value.variables)
    return rational_polynomial_from_sympy(polynomial.monic(), value.variables)


def _constant_fraction(value: RationalFunction) -> Fraction:
    if value.variables:
        raise RuntimeError("constant evaluator requires an empty source axis")
    if not value.numerator.terms:
        return Fraction(0)
    return value.numerator.terms[0].coefficient.as_fraction()


def _constant_substitution_bits(
    polynomial: SparseRationalPolynomial,
    values: tuple[Fraction, ...],
    ledger: _Ledger,
) -> int:
    """Admit scalar widths before expansion, retaining both fraction parts.

    Products add numerator and denominator bit bounds separately. Addition
    cross-multiplies both numerators before adding and multiplies the
    denominators; reduction can only decrease these bounds. Charge powers as
    repeated full-width products, covering Fraction's binary powering.
    """
    result_numerator_bits = 0
    result_denominator_bits = 1
    for term in polynomial.terms:
        if any(
            not value and exponent
            for value, exponent in zip(values, term.exponents, strict=True)
        ):
            continue
        coefficient = term.coefficient.as_fraction()
        numerator_bits = coefficient.numerator.bit_length()
        denominator_bits = coefficient.denominator.bit_length()
        for value, exponent in zip(values, term.exponents, strict=True):
            if not exponent or abs(value) == 1:
                continue
            power_numerator_bits = exponent * value.numerator.bit_length()
            power_denominator_bits = exponent * value.denominator.bit_length()
            numerator_bits += power_numerator_bits
            denominator_bits += power_denominator_bits
            ledger.charge(
                "multiplication",
                exponent * (power_numerator_bits + power_denominator_bits)
                + numerator_bits
                + denominator_bits,
            )
        if result_numerator_bits:
            result_numerator_bits = (
                max(
                    result_numerator_bits + denominator_bits,
                    numerator_bits + result_denominator_bits,
                )
                + 1
            )
            result_denominator_bits += denominator_bits
        else:
            result_numerator_bits = numerator_bits
            result_denominator_bits = denominator_bits
        result_bits = result_numerator_bits + result_denominator_bits
        if result_bits > MAX_COMPOSITION_BITS:
            _reject(
                "allocation",
                "constant substitution exceeds its intermediate coefficient-bit bound",
            )
        ledger.charge("addition", result_bits)
    return result_numerator_bits + result_denominator_bits


def _constant_substitute_polynomial(
    polynomial: SparseRationalPolynomial,
    values: tuple[Fraction, ...],
) -> Fraction:
    result = Fraction(0)
    for term in polynomial.terms:
        if any(
            not value and exponent
            for value, exponent in zip(values, term.exponents, strict=True)
        ):
            continue
        coefficient = term.coefficient.as_fraction()
        for value, exponent in zip(values, term.exponents, strict=True):
            coefficient *= value**exponent
        request_checkpoint("during admitted constant substitution")
        result += coefficient
    return result


def _constant_map_composition(
    outer: RationalFunctionMap,
    inner: RationalFunctionMap,
    ledger: _Ledger,
    allocation: _Allocation,
) -> RationalFunctionMapComposition:
    for component in (*outer.components, *inner.components):
        request_checkpoint("before constant-map source recognition")
        _recognize_source(component)
    values = tuple(_constant_fraction(component) for component in inner.components)
    guards: tuple[RationalPolynomial, ...] = ()
    composites: list[RationalFunction] = []
    for outer_component in outer.components:
        numerator_bits = _constant_substitution_bits(
            outer_component.numerator, values, ledger
        )
        denominator_bits = _constant_substitution_bits(
            outer_component.denominator, values, ledger
        )
        quotient_bits = numerator_bits + denominator_bits
        if quotient_bits > MAX_COMPOSITION_BITS:
            _reject(
                "allocation",
                "constant quotient exceeds its intermediate coefficient-bit bound",
            )
        ledger.charge("normalization", quotient_bits)
        numerator = _constant_substitute_polynomial(outer_component.numerator, values)
        denominator = _constant_substitute_polynomial(
            outer_component.denominator, values
        )
        if denominator == 0:
            raise OperationDomainValidationError(
                location=("outer", "components"),
                code="rational_function_map.compose.undefined_outer_denominator",
                message="an outer denominator vanishes identically after substitution",
            )
        result_value = numerator / denominator
        # Compare bounded integers directly; decimal conversion itself can
        # exceed Python's host digit ceiling before the typed refusal.
        if max(abs(result_value.numerator), result_value.denominator) >= 10**128:
            _reject(
                "result_height",
                "constant composite exceeds the 128-digit canonical coefficient bound",
            )
        allocation.charge(1, _bits_for_fraction(result_value))
        composites.append(
            RationalFunction._from_kernel(
                variables=(),
                numerator=SparseRationalPolynomial(
                    terms=()
                    if numerator == 0
                    else (
                        RationalPolynomialTerm(
                            coefficient=CanonicalRational.from_fraction(result_value),
                            exponents=(),
                        ),
                    )
                ),
                denominator=SparseRationalPolynomial(
                    terms=(
                        RationalPolynomialTerm(
                            coefficient=CanonicalRational(num=1, den=1), exponents=()
                        ),
                    )
                ),
            )
        )
    return RationalFunctionMapComposition(
        outer=outer,
        inner=inner,
        composite=RationalFunctionMap(
            source_variables=inner.source_variables,
            target_coordinates=outer.target_coordinates,
            components=tuple(composites),
        ),
        construction_locus_guard=guards,
    )


def _prepared_poly_to_sympy(
    value: _PreparedPolynomial, variables: tuple[str, ...]
) -> Any:
    from jacobian.math.polynomials._conversions import (
        sparse_rational_polynomial_to_sympy,
    )

    return sparse_rational_polynomial_to_sympy(_prepared_to_sparse(value), variables)


def compose_maps(  # noqa: C901
    outer: RationalFunctionMap,
    inner: RationalFunctionMap,
) -> RationalFunctionMapComposition:
    """Compose two canonical rational maps on their retained construction locus."""
    # Native callers bypass the Pydantic wire request, so retain the same
    # typed boundary here instead of allowing attribute errors or tuple
    # unpacking failures to escape from admission.
    if not isinstance(outer, RationalFunctionMap):
        raise OperationDomainValidationError(
            location=("outer",),
            code="rational_function_map.compose.invalid_outer_type",
            message="outer must be a RationalFunctionMap",
        )
    if not isinstance(inner, RationalFunctionMap):
        raise OperationDomainValidationError(
            location=("inner",),
            code="rational_function_map.compose.invalid_inner_type",
            message="inner must be a RationalFunctionMap",
        )
    execution = current_request_execution()
    if execution is None:
        with request_execution(time.monotonic()):
            return compose_maps(outer, inner)
    deadline = execution.started_at + 60
    if execution.deadline is not None:
        deadline = min(deadline, execution.deadline)
    bind_request_deadline(deadline)
    request_checkpoint("before rational map composition admission")
    if inner.target_coordinates != outer.source_variables:
        raise OperationDomainValidationError(
            location=("inner", "target_coordinates"),
            code="rational_function_map.compose.axis_mismatch",
            message="inner target coordinates must equal outer source variables",
        )
    ledger = _Ledger()
    allocation = _Allocation()
    for value in (*outer.components, *inner.components):
        _charge_source(value, ledger, allocation)

    outer_bounds = tuple(
        _fraction_bound(component, ledger) for component in outer.components
    )
    inner_bounds = tuple(
        _fraction_bound(component, ledger) for component in inner.components
    )
    for component_bound in (*outer_bounds, *inner_bounds):
        # This is caller-authored semantic recognition; charge it after the
        # complete source representation has been admitted.
        ledger.charge("recognition", _recognition_work_units(component_bound))

    # Empty source axes contain only exact constants and cannot be represented
    # by SymPy Poly. Handle that degenerate field after source admission.
    if not inner.source_variables:
        return _constant_map_composition(outer, inner, ledger, allocation)

    monomials = tuple(_monomial_inner(component) for component in inner.components)
    use_monomial_path = bool(monomials) and all(item is not None for item in monomials)
    guards: list[RationalPolynomial] = []
    prepared: list[_PreparedComposition] = []

    # Inner denominators are construction guards, including denominators that
    # happen not to occur in a particular outer coordinate.
    seen_inner_guards: set[bytes] = set()
    for component in inner.components:
        denominator = component.denominator
        if denominator.terms and any(denominator.terms[0].exponents):
            if any(
                exponent > ledger.limits.result_exponent
                for term in denominator.terms
                for exponent in term.exponents
            ):
                _reject(
                    "guard_exponent",
                    "retained inner denominator exceeds the construction-guard exponent bound",
                )
            guard = RationalPolynomial(
                variables=inner.source_variables,
                polynomial=denominator,
            )
            key = guard_key(guard)
            if key in seen_inner_guards:
                continue
            seen_inner_guards.add(key)
            guards.append(guard)
            allocation.charge(
                len(guard.polynomial.terms),
                sum(
                    _bits_for_fraction(t.coefficient.as_fraction())
                    for t in guard.polynomial.terms
                ),
            )

    for outer_component in outer.components:
        outer_numerator_bound = _substitute_bound(
            outer_component.numerator,
            inner_bounds,
            ledger,
            reuse_powers=not use_monomial_path,
        )
        outer_denominator_bound = _substitute_bound(
            outer_component.denominator,
            inner_bounds,
            ledger,
            reuse_powers=not use_monomial_path,
        )
        raw_numerator_bound = _multiply_polynomials(
            outer_numerator_bound.numerator,
            outer_denominator_bound.denominator,
            ledger,
        )
        _check_raw_exponents(raw_numerator_bound)
        raw_denominator_bound = _multiply_polynomials(
            outer_numerator_bound.denominator,
            outer_denominator_bound.numerator,
            ledger,
        )
        if _equal_inner_substitution_vanishes(
            outer_component.denominator, inner.components, ledger
        ):
            _reject_undefined_outer_denominator()
        _check_raw_exponents(raw_denominator_bound)
        if raw_denominator_bound.is_zero:
            _reject_undefined_outer_denominator()
        result_bound = _remove_guaranteed_common_monomial(
            FractionBound(raw_numerator_bound, raw_denominator_bound)
        )
        ledger.charge(
            "source_conversion",
            _polynomial_backend_conversion_work_units(outer_numerator_bound.numerator)
            + _polynomial_backend_conversion_work_units(
                outer_numerator_bound.denominator
            )
            + _polynomial_backend_conversion_work_units(
                outer_denominator_bound.numerator
            )
            + _polynomial_backend_conversion_work_units(
                outer_denominator_bound.denominator
            ),
        )
        digits = _validate_canonical_result_bound(result_bound, ledger)
        denominator_is_unit = all(
            degree == 0 for degree in result_bound.denominator.degrees
        )
        result_terms = sum(
            polynomial.terms if denominator_is_unit else _support_bound(polynomial)
            for polynomial in (result_bound.numerator, result_bound.denominator)
        )
        allocation.charge(result_terms, result_terms * 8 * digits)
        if not (
            len(outer_component.denominator.terms) == 1
            and not any(outer_component.denominator.terms[0].exponents)
        ):
            guard_digits = _validate_canonical_result_bound(
                _remove_guaranteed_common_monomial(
                    FractionBound(
                        outer_denominator_bound.numerator,
                        outer_denominator_bound.denominator,
                    )
                ),
                ledger,
            )
            guard_terms = _support_bound(outer_denominator_bound.numerator)
            allocation.charge(guard_terms, guard_terms * 8 * guard_digits)
        if use_monomial_path:
            monomial_values = tuple(item for item in monomials if item is not None)
            for polynomial in (
                outer_component.numerator,
                outer_component.denominator,
            ):
                ledger.charge(
                    "multiplication",
                    len(polynomial.terms)
                    * (len(monomial_values) + len(inner.source_variables) + 1),
                )
            prepared.append(
                _PreparedComposition(
                    numerator=None,
                    numerator_denominator=None,
                    denominator=None,
                    denominator_denominator=None,
                )
            )
        else:
            prepared.append(
                _PreparedComposition(
                    numerator=None,
                    numerator_denominator=None,
                    denominator=None,
                    denominator_denominator=None,
                )
            )

    # #2880's source bounds are cached above; no caller-side canonical check is
    # performed until every substitution bound and retained allocation is known.
    # Every source, substitution bound, output bound and guard allocation has
    # been admitted. Only now construct backend polynomials and normalize.
    require_canonical = tuple(
        component for component in (*outer.components, *inner.components)
    )
    recognized: set[bytes] = set()
    recognition_sources: list[RationalFunction] = []
    for component in require_canonical:
        identity = _component_identity(component)
        if identity in recognized:
            continue
        recognized.add(identity)
        recognition_sources.append(component)
    _recognize_composition_sources(tuple(recognition_sources), deadline=deadline)
    outer_components = require_canonical[: len(outer.components)]
    inner_components = require_canonical[len(outer.components) :]
    if use_monomial_path:
        monomial_values = tuple(item for item in monomials if item is not None)
        prepared = [
            _PreparedComposition(
                numerator=_substitute_monomial(
                    component.numerator, monomial_values, ledger, charge=False
                ),
                numerator_denominator=_substitute_monomial(
                    SparseRationalPolynomial(
                        terms=(
                            RationalPolynomialTerm(
                                coefficient=CanonicalRational(num=1, den=1),
                                exponents=(0,) * len(outer.source_variables),
                            ),
                        )
                    ),
                    monomial_values,
                    ledger,
                    charge=False,
                ),
                denominator=_substitute_monomial(
                    component.denominator, monomial_values, ledger, charge=False
                ),
                denominator_denominator=_substitute_monomial(
                    SparseRationalPolynomial(
                        terms=(
                            RationalPolynomialTerm(
                                coefficient=CanonicalRational(num=1, den=1),
                                exponents=(0,) * len(outer.source_variables),
                            ),
                        )
                    ),
                    monomial_values,
                    ledger,
                    charge=False,
                ),
            )
            for component in outer_components
        ]
    xvars = inner.source_variables
    inner_num = []
    for component in inner_components:
        request_checkpoint("before rational map composition inner numerator conversion")
        inner_num.append(
            sparse_rational_polynomial_to_sympy(component.numerator, xvars)
        )
    inner_den = []
    for component in inner_components:
        request_checkpoint(
            "before rational map composition inner denominator conversion"
        )
        inner_den.append(
            sparse_rational_polynomial_to_sympy(component.denominator, xvars)
        )

    def substitute(polynomial: SparseRationalPolynomial) -> tuple[Any, Any]:
        from sympy import Poly

        request_checkpoint("before rational map composition substitution")
        xgens = symbols_for_variables(xvars)
        if not polynomial.terms:
            one = Poly(1, *xgens, domain="QQ")
            return Poly(0, *xgens, domain="QQ"), one
        powers = tuple(
            max(term.exponents[axis] for term in polynomial.terms)
            for axis in range(len(inner_components))
        )
        power_cache: dict[tuple[int, str, int], Any] = {}

        def substitution_power(kind: str, axis: int, exponent: int) -> Any:
            key = (axis, kind, exponent)
            cached_power = power_cache.get(key)
            if cached_power is None:
                source = inner_num[axis] if kind == "numerator" else inner_den[axis]
                cached_power = source**exponent
                power_cache[key] = cached_power
            return cached_power

        common_denominator = Poly(1, *xgens, domain="QQ")
        for axis, exponent in enumerate(powers):
            common_denominator *= substitution_power("denominator", axis, exponent)
        numerator = Poly(0, *xgens, domain="QQ")
        for term in polynomial.terms:
            request_checkpoint("during rational map composition substitution term")
            value = Poly(term.coefficient.as_fraction(), *xgens, domain="QQ")
            for axis, (exponent, max_exponent) in enumerate(
                zip(term.exponents, powers, strict=True)
            ):
                value *= substitution_power("numerator", axis, exponent) * (
                    substitution_power("denominator", axis, max_exponent - exponent)
                )
            numerator += value
        return numerator, common_denominator

    composites: list[RationalFunction] = []
    composite_rows: dict[bytes, RationalFunction] = {}
    for chunk_start in range(0, len(outer_components), 8):
        pending_identities: set[bytes] = set()
        pending_rows: list[tuple[bytes, RationalFunction, Any, Any, Any, Any]] = []
        normalization_pairs: list[tuple[Any, Any]] = []
        for outer_component, prepared_component in zip(
            outer_components[chunk_start : chunk_start + 8],
            prepared[chunk_start : chunk_start + 8],
            strict=True,
        ):
            request_checkpoint("before rational map composition output row")
            identity = _component_identity(outer_component)
            if identity in composite_rows or identity in pending_identities:
                continue
            if use_monomial_path:
                prepared_numerator = prepared_component.numerator
                prepared_numerator_denominator = (
                    prepared_component.numerator_denominator
                )
                prepared_denominator = prepared_component.denominator
                prepared_denominator_denominator = (
                    prepared_component.denominator_denominator
                )
                if (
                    prepared_numerator is None
                    or prepared_numerator_denominator is None
                    or prepared_denominator is None
                    or prepared_denominator_denominator is None
                ):
                    raise RuntimeError("monomial composition preparation is incomplete")
                p_num = _prepared_poly_to_sympy(prepared_numerator, xvars)
                p_den = _prepared_poly_to_sympy(prepared_numerator_denominator, xvars)
                q_num = _prepared_poly_to_sympy(prepared_denominator, xvars)
                q_den = _prepared_poly_to_sympy(prepared_denominator_denominator, xvars)
            else:
                p_num, p_den = substitute(outer_component.numerator)
                q_num, q_den = substitute(outer_component.denominator)
            if q_num.is_zero:
                _reject_undefined_outer_denominator()
            pending_identities.add(identity)
            pending_rows.append((identity, outer_component, p_num, p_den, q_num, q_den))
            normalization_pairs.extend(((q_num, q_den), (p_num * q_den, p_den * q_num)))
        if not normalization_pairs:
            continue
        request_checkpoint("before rational map composition normalization batch")
        try:
            normalized = normalize_admitted_fractions(tuple(normalization_pairs), xvars)
        except KernelBatchInputLimitError:
            # Batching is an execution optimization. A large aggregate request
            # falls back to the already admitted exact single-row worker path.
            normalized = tuple(
                _normalize_fraction(numerator, denominator, xvars)
                for numerator, denominator in normalization_pairs
            )
        for row_index, (identity, _component, *_polynomials) in enumerate(pending_rows):
            request_checkpoint("after rational map composition normalization row")
            denominator_value = normalized[2 * row_index]
            outer_guard = _monic_guard(denominator_value)
            if outer_guard is not None:
                guards.append(outer_guard)
            composite_rows[identity] = normalized[2 * row_index + 1]
    composites = [
        composite_rows[_component_identity(component)] for component in outer_components
    ]
    guards = sorted(
        {guard_key(guard): guard for guard in guards}.values(), key=guard_key
    )
    result = RationalFunctionMapComposition(
        outer=outer,
        inner=inner,
        composite=RationalFunctionMap(
            source_variables=inner.source_variables,
            target_coordinates=outer.target_coordinates,
            components=tuple(composites),
        ),
        construction_locus_guard=tuple(guards),
    )
    request_checkpoint("after rational map composition construction")
    return result


__all__ = ["compose_maps"]
