"""Weighted sphere moments for integer unit vectors, which are signed coordinate axes."""

from fractions import Fraction
from math import comb, gcd, lcm

from jacobian._exact import (
    MAX_CANONICAL_RATIONAL_DIGITS,
    CanonicalRational,
    require_bounded_rational,
)
from jacobian.canonical import decimal_digit_width
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)

from .values import VectorFamily


def _axis_and_sign(vector: tuple[int, ...]) -> tuple[int, int]:
    axis = -1
    for index, entry in enumerate(vector):
        if entry == 0:
            continue
        if abs(entry) != 1 or axis >= 0:
            break
        axis = index
    else:
        if axis >= 0:
            return axis, vector[axis]
    raise OperationDomainValidationError(
        location=("family", "vectors"),
        code="frames.design_unit_vector",
        message="spherical nodes must be integer unit vectors",
    )


def _weight_fraction(weight: CanonicalRational) -> Fraction:
    if (
        type(weight) is not CanonicalRational
        or type(getattr(weight, "num", None)) is not int
        or type(getattr(weight, "den", None)) is not int
        or not 0 <= weight.num <= weight.den
        or weight.den < 1
    ):
        raise OperationDomainValidationError(
            location=("weights",),
            code="frames.design_weight_normalization",
            message="weights must be canonical probabilities",
        )
    try:
        require_bounded_rational(
            weight,
            max_digits=MAX_CANONICAL_RATIONAL_DIGITS,
            label="spherical weight",
        )
    except ValueError as exc:
        raise OperationResourceAdmissionError(
            location=("weights",),
            code="frames.design_weight_height",
            message="spherical weight exceeds the exact arithmetic bound",
        ) from exc
    if gcd(weight.num, weight.den) != 1:
        raise OperationDomainValidationError(
            location=("weights",),
            code="frames.design_weight_normalization",
            message="weights must be reduced",
        )
    return weight.as_fraction()


def signed_axis_moments(
    family: VectorFamily, weights: tuple[CanonicalRational, ...], strength: int
) -> tuple[int, tuple[int, ...] | None]:
    dimension = family.dimension
    if type(strength) is not int or not 1 <= strength <= 5:
        raise OperationDomainValidationError(
            location=("strength",),
            code="frames.design_strength_range",
            message="design strength must be between one and five",
        )
    if dimension < 1:
        raise OperationDomainValidationError(
            location=("family", "dimension"),
            code="frames.design_dimension",
            message="a sphere requires positive ambient dimension",
        )
    if type(weights) is not tuple or len(weights) != len(family.vectors):
        raise OperationDomainValidationError(
            location=("weights",),
            code="frames.design_weight_count",
            message="one weight is required per design node",
        )
    count = comb(dimension + strength, strength) - 1
    if count >= 2**53:
        raise OperationResourceAdmissionError(
            location=("strength",),
            code="frames.design_moment_budget",
            message="moment count exceeds the exact JSON integer range",
        )
    mass: dict[int, Fraction] = {}
    balance: dict[int, Fraction] = {}
    denominator = 1
    for vector, weight in zip(family.vectors, weights, strict=True):
        axis, sign = _axis_and_sign(vector)
        w = _weight_fraction(weight)
        denominator = lcm(denominator, weight.den)
        if decimal_digit_width(denominator) > MAX_CANONICAL_RATIONAL_DIGITS:
            raise OperationResourceAdmissionError(
                location=("weights",),
                code="frames.design_weight_height",
                message="combined weight denominator exceeds the exact arithmetic bound",
            )
        mass[axis] = mass.get(axis, Fraction()) + w
        balance[axis] = balance.get(axis, Fraction()) + sign * w
    if sum(mass.values()) != 1:
        raise OperationDomainValidationError(
            location=("weights",),
            code="frames.design_weight_normalization",
            message="design weights must sum to one",
        )
    # Mixed moments vanish on all nodes. Until degree four their sphere
    # targets also vanish. Odd pure powers equal the first moment at the nodes.
    for degree, totals, target in (
        (1, balance, Fraction()),
        (2, mass, Fraction(1, dimension)),
    ):
        if strength >= degree:
            for axis in range(dimension):
                if totals.get(axis, Fraction()) != target:
                    return count, (0,) * axis + (degree,) + (0,) * (
                        dimension - axis - 1
                    )
    if strength >= 4 and dimension > 1:
        # The first fourth moment is 1/d instead of 3/(d(d+2)).
        return count, (4,) + (0,) * (dimension - 1)
    return count, None
