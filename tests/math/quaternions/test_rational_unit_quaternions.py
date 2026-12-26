from fractions import Fraction

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.quaternions import (
    RationalUnitQuaternion,
    conjugate_rational_unit_quaternion,
    inverse_rational_unit_quaternion,
    multiply_rational_unit_quaternions,
    rational_unit_quaternion_scalar_part,
)


def q(
    a: Fraction | int, b: Fraction | int, c: Fraction | int, d: Fraction | int
) -> RationalUnitQuaternion:
    return RationalUnitQuaternion.model_validate(
        {
            "coordinates": [
                CanonicalRational.from_fraction(Fraction(x)) for x in (a, b, c, d)
            ]
        }
    )


def _unit_circle(m: int) -> RationalUnitQuaternion:
    return q(Fraction(m * m - 1, m * m + 1), Fraction(2 * m, m * m + 1), 0, 0)


def test_hamilton_product_is_noncommutative_and_inverse_is_two_sided() -> None:
    i = q(0, 1, 0, 0)
    j = q(0, 0, 1, 0)
    assert multiply_rational_unit_quaternions(i, j) == q(0, 0, 0, 1)
    assert multiply_rational_unit_quaternions(j, i) == q(0, 0, 0, -1)

    value = q(Fraction(3, 5), Fraction(4, 5), 0, 0)
    inverse = inverse_rational_unit_quaternion(value)
    assert (
        inverse
        == conjugate_rational_unit_quaternion(value)
        == q(Fraction(3, 5), Fraction(-4, 5), 0, 0)
    )
    identity = q(1, 0, 0, 0)
    assert multiply_rational_unit_quaternions(value, inverse) == identity
    assert multiply_rational_unit_quaternions(inverse, value) == identity
    assert rational_unit_quaternion_scalar_part(value).as_fraction() == Fraction(3, 5)


def test_unit_norm_is_required_and_json_roundtrip_is_stable() -> None:
    with pytest.raises(ValidationError):
        RationalUnitQuaternion(
            coordinates=(CanonicalRational.from_fraction(Fraction(1)),) * 4
        )
    value = q(Fraction(3, 5), Fraction(4, 5), 0, 0)
    assert RationalUnitQuaternion.model_validate_json(value.model_dump_json()) == value


def test_component_and_product_growth_bounds_precede_expansion() -> None:
    # M=4*10^255 gives 512-digit numerators and denominators in the standard
    # rational parametrization of the unit circle.
    within = _unit_circle(4 * 10**255)
    assert len(str(within.coordinates[0].den)) == 512
    with pytest.raises(ValidationError):
        _unit_circle(10**256)

    # Each operand fits, but their reduced output coordinates exceed the cap.
    m = 10**128
    first = _unit_circle(m)
    second = q(
        Fraction(m * m - 1, m * m + 1),
        0,
        Fraction(2 * m, m * m + 1),
        0,
    )
    with pytest.raises(OperationResourceAdmissionError):
        multiply_rational_unit_quaternions(first, second)


def test_exact_cancellation_within_the_envelope_is_admitted() -> None:
    # A 512-digit operand times its exact inverse is the identity, even though
    # unreduced intermediate denominators would exceed the component envelope.
    value = _unit_circle(4 * 10**255)
    identity = q(1, 0, 0, 0)
    inverse = inverse_rational_unit_quaternion(value)
    assert multiply_rational_unit_quaternions(value, inverse) == identity
    assert multiply_rational_unit_quaternions(inverse, value) == identity
