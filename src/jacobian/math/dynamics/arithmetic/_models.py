"""Typed wire contracts for exact bounded arithmetic dynamics."""

from __future__ import annotations

from fractions import Fraction
from typing import Any, Literal, Self

from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError

from jacobian._exact import CanonicalRational, require_bounded_rational
from jacobian._models import StrictModel
from jacobian.canonical import format_canonical_integer
from jacobian.math._rational_height import RationalHeight, sum_heights
from jacobian.math.finite_fields.values import FinitePolynomialMap
from jacobian.math.polynomials.values import RationalPolynomial

MAX_COEFFICIENT_DIGITS = 128
MAX_DEGREE = 30
MAX_ITERATE = 20
MAX_ITERATE_DEGREE = 1024
MAX_DYNATOMIC_DEGREE = 512
MAX_ORBIT_STEPS = 1_000
MAX_ORBIT_VALUE_DIGITS = 2_048
MAX_POLYNOMIAL_OUTPUT_DIGITS = 32_768
MAX_FIELD_PRIME = 10_000
MAX_CRITICAL_DEGREE = 16

CoefficientHeight = RationalHeight | None


class _ArithmeticInputError(ValueError):
    """A native caller violates an explicit mathematical input condition."""


class _ArithmeticResourceError(_ArithmeticInputError):
    """Admitted exact computation exceeds a bounded execution envelope."""


_VALIDATION_CODES = {
    "iterate output degree exceeds bound": "iterate_degree_exceeds_bound",
    f"iterate coefficient growth exceeds the {MAX_POLYNOMIAL_OUTPUT_DIGITS}-digit output bound": "iterate_coefficient_growth_exceeds_bound",
    "dynatomic polynomial requires map degree at least two": "dynatomic_degree_too_small",
    "dynatomic output degree exceeds bound": "dynatomic_degree_exceeds_bound",
    "cycle points must be distinct": "cycle_points_not_distinct",
    "cycle points must follow the polynomial map in order": "cycle_map_mismatch",
    "prime must be a prime number": "prime_not_prime",
    "coefficients must omit trailing zeros modulo the prime": "trailing_zero_coefficients",
    "degree must match the canonical coefficient tuple": "degree_mismatch",
    "cycle must be a distinct ordered cycle of the bound map": "cycle_map_mismatch",
    "period must match cycle length": "period_mismatch",
    "functional graph must cover every field element": "functional_graph_incomplete",
    "functional graph edges must be source ordered": "functional_graph_edges_unordered",
    "functional graph edge target out of range": "functional_graph_target_out_of_range",
    "tail lengths must be nonnegative": "negative_tail_length",
    "cycles must be canonical and sorted": "cycles_not_canonical",
    "each cycle must start at its least element": "cycle_not_canonical",
    "functional graph cycles must be disjoint": "cycles_overlap",
    "functional graph edges must evaluate the bound polynomial": "functional_graph_edge_mismatch",
    "cycle must follow functional graph edges": "cycle_edge_mismatch",
    "zero tail lengths must identify exactly the cycle nodes": "cycle_tail_mismatch",
    "tail lengths must decrease by one along every tail edge": "tail_length_mismatch",
    "orbit values must follow the bound polynomial map": "orbit_map_mismatch",
    "polynomial coefficients must omit trailing zeros": "trailing_zero_coefficients",
    "cycle must contain distinct points": "cycle_points_not_distinct",
    "cycle points do not follow the polynomial map": "cycle_map_mismatch",
    "polynomial coefficients must omit trailing zeros modulo p": "trailing_zero_coefficients",
    "critical-point polynomial must be univariate in variable x": "critical_points.univariate_required",
    "critical-point polynomial must be nonconstant": "critical_points.nonconstant_required",
    "critical-point polynomial degree exceeds the admitted bound": "critical_points.degree_bound",
    "critical-point polynomial coefficient exceeds the input digit bound": "critical_points.coefficient_bound",
    "critical-point factor coefficient exceeds the output digit bound": "critical_points.factor_coefficient_bound",
}

_VALIDATION_FRAGMENTS = (
    ("coefficient exceeds the integer digit bound", "coefficient_digit_bound"),
    ("coefficient must be a canonical integer", "coefficient_not_canonical"),
    (f"exceeds the {MAX_COEFFICIENT_DIGITS}-digit bound", "rational_digit_bound"),
    (f"exceeds the {MAX_ORBIT_VALUE_DIGITS}-digit bound", "orbit_value_digit_bound"),
    (
        f"exceeds the {MAX_POLYNOMIAL_OUTPUT_DIGITS}-digit bound",
        "result_digit_bound",
    ),
    ("prime must be a prime number", "prime_not_prime"),
)


def _validation_code(message: str) -> str:
    code = _VALIDATION_CODES.get(message)
    if code is None:
        for fragment, fragment_code in _VALIDATION_FRAGMENTS:
            if fragment in message:
                code = fragment_code
                break
    if code is None and "coefficient growth exceeds" in message:
        code = (
            "iterate_coefficient_growth_exceeds_bound"
            if message.startswith("iterate")
            else "dynatomic_coefficient_growth_exceeds_bound"
        )
    if code is None:
        code = "contract_invariant"
    return code


def _fraction_height(value: Fraction) -> CoefficientHeight:
    if value == 0:
        return None
    return RationalHeight(
        len(format_canonical_integer(abs(value.numerator))),
        len(format_canonical_integer(value.denominator)),
    )


def _add_heights(
    left: CoefficientHeight, right: CoefficientHeight
) -> CoefficientHeight:
    if left is None:
        return right
    if right is None:
        return left
    return sum_heights((left, right))


def _multiply_height_polynomials(
    left: tuple[CoefficientHeight, ...], right: tuple[CoefficientHeight, ...]
) -> tuple[CoefficientHeight, ...]:
    result: list[CoefficientHeight] = [None] * (len(left) + len(right) - 1)
    for left_index, left_height in enumerate(left):
        if left_height is None:
            continue
        for right_index, right_height in enumerate(right):
            if right_height is None:
                continue
            index = left_index + right_index
            result[index] = _add_heights(
                result[index], left_height.product(right_height)
            )
    return _trim_heights(tuple(result))


def _compose_height_polynomials(
    outer: tuple[CoefficientHeight, ...], inner: tuple[CoefficientHeight, ...]
) -> tuple[CoefficientHeight, ...]:
    result: tuple[CoefficientHeight, ...] = (None,)
    for coefficient in reversed(outer):
        result = _multiply_height_polynomials(result, inner)
        result = (_add_heights(result[0], coefficient), *result[1:])
    return result


def _require_polynomial_height(
    coefficients: tuple[CoefficientHeight, ...], operation: str
) -> None:
    if any(
        height is not None and height.exceeds(MAX_POLYNOMIAL_OUTPUT_DIGITS)
        for height in coefficients
    ):
        raise _ArithmeticResourceError(
            f"{operation} coefficient growth exceeds the "
            f"{MAX_POLYNOMIAL_OUTPUT_DIGITS}-digit output bound"
        )


def _iterate_heights(
    source: tuple[CoefficientHeight, ...], count: int
) -> tuple[CoefficientHeight, ...]:
    result: tuple[CoefficientHeight, ...] = (None, RationalHeight(1, 1))
    for _ in range(count):
        result = _compose_height_polynomials(source, result)
        _require_polynomial_height(result, "iterate")
    return result


def _trim_heights(
    coefficients: tuple[CoefficientHeight, ...],
) -> tuple[CoefficientHeight, ...]:
    end = len(coefficients)
    while end > 1 and coefficients[end - 1] is None:
        end -= 1
    return coefficients[:end]


def _divide_height_polynomials(
    numerator: tuple[CoefficientHeight, ...],
    denominator: tuple[CoefficientHeight, ...],
) -> tuple[CoefficientHeight, ...]:
    remainder = list(_trim_heights(numerator))
    divisor = _trim_heights(denominator)
    divisor_degree = len(divisor) - 1
    divisor_lead = divisor[-1]
    if divisor_lead is None:
        raise RuntimeError("height preflight received a zero polynomial divisor")
    quotient: list[CoefficientHeight] = [None] * max(1, len(remainder) - divisor_degree)
    while len(remainder) - 1 >= divisor_degree and remainder[-1] is not None:
        offset = len(remainder) - 1 - divisor_degree
        coefficient = remainder[-1].quotient(divisor_lead)
        quotient[offset] = coefficient
        _require_polynomial_height((coefficient,), "dynatomic quotient")
        for index, divisor_height in enumerate(divisor):
            if divisor_height is None:
                continue
            target = offset + index
            remainder[target] = _add_heights(
                remainder[target], coefficient.product(divisor_height)
            )
        remainder[-1] = None  # exact leading-term cancellation
        remainder = list(_trim_heights(tuple(remainder)))
        _require_polynomial_height(tuple(remainder), "dynatomic division")
    return _trim_heights(tuple(quotient))


def _mobius(value: int) -> int:
    factors = 0
    candidate = 2
    remaining = value
    while candidate * candidate <= remaining:
        if remaining % candidate == 0:
            remaining //= candidate
            factors += 1
            if remaining % candidate == 0:
                return 0
            while remaining % candidate == 0:
                remaining //= candidate
        candidate += 1
    if remaining > 1:
        factors += 1
    return -1 if factors % 2 else 1


def _bounded_fraction(
    value: CanonicalRational, *, max_digits: int, label: str
) -> Fraction:
    require_bounded_rational(value, max_digits=max_digits, label=label)
    return value.as_fraction()


def parse_polynomial_coefficients(
    values: tuple[CanonicalRational, ...],
) -> tuple[Fraction, ...]:
    coefficients = tuple(
        _bounded_fraction(value, max_digits=MAX_COEFFICIENT_DIGITS, label="coefficient")
        for value in values
    )
    if len(coefficients) > 1 and coefficients[-1] == 0:
        raise ValueError("polynomial coefficients must omit trailing zeros")
    return coefficients


class PolynomialCoefficientRequest(StrictModel):
    """A source polynomial in the shared canonical QQ representation."""

    polynomial: RationalPolynomial


class MapIterateRequest(PolynomialCoefficientRequest):
    """Compute one exact polynomial iterate within an output-degree bound."""

    n: int = Field(ge=0, le=MAX_ITERATE)


class OrbitPrefixRequest(PolynomialCoefficientRequest):
    """Compute until a first repeat or an explicit finite/output bound."""

    start: CanonicalRational
    max_steps: int = Field(ge=0, le=MAX_ORBIT_STEPS)


class DynatomicPolynomialRequest(PolynomialCoefficientRequest):
    """Compute the n-th dynatomic polynomial of a degree-at-least-two map."""

    n: int = Field(ge=1, le=MAX_ITERATE)


class CycleMultiplierRequest(PolynomialCoefficientRequest):
    """Compute the multiplier of a supplied exact rational cycle."""

    cycle: tuple[CanonicalRational, ...] = Field(
        min_length=1, max_length=MAX_ORBIT_STEPS
    )


class FiniteFieldMapRequest(StrictModel):
    """A canonical polynomial map over the prime field GF(p)."""

    polynomial_map: FinitePolynomialMap


class MapIterateResult(StrictModel):
    source_polynomial: RationalPolynomial
    n: int = Field(ge=0, le=MAX_ITERATE)
    polynomial: RationalPolynomial
    degree: int = Field(ge=0, le=MAX_ITERATE_DEGREE)

    @classmethod
    def _from_kernel(
        cls,
        *,
        source_polynomial: RationalPolynomial,
        n: int,
        polynomial: RationalPolynomial,
        degree: int,
    ) -> Self:
        return cls.model_construct(
            source_polynomial=source_polynomial,
            n=n,
            polynomial=polynomial,
            degree=degree,
        )


class OrbitRepeatEvidence(StrictModel):
    first_seen_index: int = Field(ge=0)
    repeated_at_index: int = Field(ge=1)
    preperiod: int = Field(ge=0)
    period: int = Field(ge=1)

    @model_validator(mode="after")
    def bind_indices(self) -> Self:
        if self.preperiod != self.first_seen_index:
            raise PydanticCustomError(
                "arithmetic_dynamics.preperiod_mismatch",
                "preperiod must equal first-seen index",
            )
        if self.period != self.repeated_at_index - self.first_seen_index:
            raise PydanticCustomError(
                "arithmetic_dynamics.period_mismatch",
                "period must equal the repeat-index difference",
            )
        return self


class OrbitPrefixResult(StrictModel):
    source_polynomial: RationalPolynomial
    start: CanonicalRational
    orbit: tuple[CanonicalRational, ...] = Field(
        min_length=1, max_length=MAX_ORBIT_STEPS + 1
    )
    requested_steps: int = Field(ge=0, le=MAX_ORBIT_STEPS)
    computed_steps: int = Field(ge=0, le=MAX_ORBIT_STEPS)
    termination: Literal["REPEAT_FOUND", "STEP_BOUND_REACHED", "OUTPUT_BOUND_REACHED"]
    repeat: OrbitRepeatEvidence | None = None
    eventual_behavior_complete: bool
    truncated: bool

    @model_validator(mode="after")
    def bind_termination_evidence(self) -> Self:
        if self.start != self.orbit[0]:
            raise PydanticCustomError(
                "arithmetic_dynamics.orbit_start_mismatch",
                "orbit must begin at the bound start point",
            )
        if len(self.orbit) != self.computed_steps + 1:
            raise PydanticCustomError(
                "arithmetic_dynamics.orbit_length_mismatch",
                "orbit length must equal computed steps plus one",
            )
        if self.computed_steps > self.requested_steps:
            raise PydanticCustomError(
                "arithmetic_dynamics.computed_steps_exceed_bound",
                "computed steps cannot exceed the request bound",
            )

        prefix = self.orbit
        if self.termination == "REPEAT_FOUND":
            if (
                self.repeat is None
                or not self.eventual_behavior_complete
                or self.truncated
            ):
                raise PydanticCustomError(
                    "arithmetic_dynamics.repeat_evidence_incomplete",
                    "repeat termination requires complete repeat evidence",
                )
            if self.repeat.repeated_at_index != self.computed_steps:
                raise PydanticCustomError(
                    "arithmetic_dynamics.repeat_final_value_mismatch",
                    "repeat evidence must bind the final orbit value",
                )
            if self.orbit[self.repeat.first_seen_index] != self.orbit[-1]:
                raise PydanticCustomError(
                    "arithmetic_dynamics.repeat_value_mismatch",
                    "repeat evidence must bind equal orbit values",
                )
            prefix = self.orbit[:-1]
        else:
            if (
                self.repeat is not None
                or self.eventual_behavior_complete
                or not self.truncated
            ):
                raise PydanticCustomError(
                    "arithmetic_dynamics.bounded_termination_claims_eventual_behavior",
                    "bounded termination cannot imply eventual behavior",
                )
            exhausted = self.computed_steps == self.requested_steps
            if self.termination == "STEP_BOUND_REACHED" and not exhausted:
                raise PydanticCustomError(
                    "arithmetic_dynamics.step_bound_incomplete",
                    "step-bound termination must exhaust the requested prefix",
                )
            if self.termination == "OUTPUT_BOUND_REACHED" and exhausted:
                raise PydanticCustomError(
                    "arithmetic_dynamics.output_bound_after_final_step",
                    "output-bound termination must leave an uncomputed step",
                )

        if len(set(prefix)) != len(prefix):
            raise PydanticCustomError(
                "arithmetic_dynamics.orbit_repeats_before_termination",
                "orbit values before termination must be distinct",
            )
        return self

    @classmethod
    def _from_kernel(
        cls,
        *,
        source_polynomial: RationalPolynomial,
        start: CanonicalRational,
        requested_steps: int,
        orbit: tuple[CanonicalRational, ...],
        termination: Literal[
            "REPEAT_FOUND", "STEP_BOUND_REACHED", "OUTPUT_BOUND_REACHED"
        ],
        repeat: OrbitRepeatEvidence | None,
    ) -> Self:
        found_repeat = termination == "REPEAT_FOUND"
        return cls.model_construct(
            source_polynomial=source_polynomial,
            start=start,
            orbit=orbit,
            requested_steps=requested_steps,
            computed_steps=len(orbit) - 1,
            termination=termination,
            repeat=repeat,
            eventual_behavior_complete=found_repeat,
            truncated=not found_repeat,
        )


class DynatomicPolynomialResult(StrictModel):
    source_polynomial: RationalPolynomial
    polynomial: RationalPolynomial
    degree: int = Field(ge=0, le=MAX_DYNATOMIC_DEGREE)
    n: int = Field(ge=1, le=MAX_ITERATE)

    @classmethod
    def _from_kernel(
        cls,
        *,
        source_polynomial: RationalPolynomial,
        n: int,
        polynomial: RationalPolynomial,
        degree: int,
    ) -> Self:
        return cls.model_construct(
            source_polynomial=source_polynomial,
            polynomial=polynomial,
            degree=degree,
            n=n,
        )


class CycleMultiplierResult(StrictModel):
    source_polynomial: RationalPolynomial
    multiplier: CanonicalRational
    cycle: tuple[CanonicalRational, ...] = Field(
        min_length=1, max_length=MAX_ORBIT_STEPS
    )
    period: int = Field(ge=1, le=MAX_ORBIT_STEPS)

    @classmethod
    def _from_kernel(
        cls,
        *,
        source_polynomial: RationalPolynomial,
        cycle: tuple[CanonicalRational, ...],
        multiplier: CanonicalRational,
    ) -> Self:
        """Build a result after the admitted cycle-multiplier kernel ran."""

        require_bounded_rational(
            multiplier,
            max_digits=MAX_POLYNOMIAL_OUTPUT_DIGITS,
            label="multiplier",
        )
        return cls.model_construct(
            source_polynomial=source_polynomial,
            multiplier=multiplier,
            cycle=cycle,
            period=len(cycle),
        )


class FiniteFieldMapResult(StrictModel):
    polynomial_map: FinitePolynomialMap
    edges: tuple[tuple[int, int], ...]
    cycles: tuple[tuple[int, ...], ...]
    tail_lengths: tuple[int, ...]

    @classmethod
    def _from_kernel(
        cls,
        *,
        polynomial_map: FinitePolynomialMap,
        edges: tuple[tuple[int, int], ...],
        cycles: tuple[tuple[int, ...], ...],
        tail_lengths: tuple[int, ...],
    ) -> Self:
        """Build a result after complete graph enumeration established it."""

        return cls.model_construct(
            polynomial_map=polynomial_map,
            edges=edges,
            cycles=cycles,
            tail_lengths=tail_lengths,
        )


class CriticalPointsRequest(PolynomialCoefficientRequest):
    """Compute the exact finite critical divisor of a bounded polynomial map."""


class CriticalPointFactor(StrictModel):
    """One monic irreducible factor of ``f'`` over QQ and its multiplicity.

    ``degree`` counts the distinct roots carried by the factor and
    ``contribution`` is ``degree * multiplicity``, the factor's total
    contribution to ``deg f'``.
    """

    factor: RationalPolynomial
    degree: int = Field(ge=1)
    multiplicity: int = Field(ge=1)
    contribution: int = Field(ge=1)

    @model_validator(mode="after")
    def require_contribution_product(self) -> Self:
        if self.contribution != self.degree * self.multiplicity:
            raise ValueError(
                "critical-point factor contribution must be degree times multiplicity"
            )
        return self


class CriticalPointsResult(StrictModel):
    """The exact finite critical-point divisor of a polynomial map over QQ.

    This is the honest bounded slice: ``f'`` is factored exactly over QQ into
    monic irreducible factors with multiplicities and exact degree data,
    without approximate algebraic roots.  Every finite critical point is a root
    of ``f'``, so its exact multiplier ``f'(c)`` is zero.  When ``d >= 2`` the
    projective completion adds infinity as a critical point.
    """

    source_polynomial: RationalPolynomial
    degree: int = Field(ge=1, le=MAX_CRITICAL_DEGREE)
    derivative: RationalPolynomial
    derivative_degree: int = Field(ge=0)
    factors: tuple[CriticalPointFactor, ...]
    distinct_finite_critical_points: int = Field(ge=0)
    total_multiplicity: int = Field(ge=0)
    affine: bool
    infinity_is_critical: bool
    finite_critical_multiplier: CanonicalRational

    @model_validator(mode="after")
    def require_degree_identity(self) -> Self:
        if self.derivative_degree != self.degree - 1:
            raise ValueError(
                "critical-point derivative degree must equal source degree minus one"
            )
        if self.total_multiplicity != self.derivative_degree:
            raise ValueError(
                "critical-point multiplicity total must equal the derivative degree"
            )
        if self.total_multiplicity != sum(
            factor.contribution for factor in self.factors
        ):
            raise ValueError(
                "critical-point factor contributions must sum to the multiplicity total"
            )
        if self.distinct_finite_critical_points != sum(
            factor.degree for factor in self.factors
        ):
            raise ValueError(
                "distinct critical-point count must sum the factor degrees"
            )
        if self.affine != (self.degree == 1):
            raise ValueError("an affine map is exactly a degree-one map")
        if self.infinity_is_critical != (self.degree >= 2):
            raise ValueError(
                "infinity is critical exactly when the degree is at least two"
            )
        if self.finite_critical_multiplier.as_fraction() != 0:
            raise ValueError("every finite critical point has multiplier zero")
        return self

    @classmethod
    def _from_kernel(cls, **values: Any) -> Self:
        return cls.model_construct(**values)


__all__ = [
    "CriticalPointFactor",
    "CriticalPointsRequest",
    "CriticalPointsResult",
    "CycleMultiplierRequest",
    "CycleMultiplierResult",
    "DynatomicPolynomialRequest",
    "DynatomicPolynomialResult",
    "FiniteFieldMapRequest",
    "FiniteFieldMapResult",
    "MapIterateRequest",
    "MapIterateResult",
    "OrbitPrefixRequest",
    "OrbitPrefixResult",
    "OrbitRepeatEvidence",
]
