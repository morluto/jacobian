from fractions import Fraction
from itertools import product

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.polynomials.local_series import TruncatedLaurentWindow
from jacobian.math.polynomials.local_series.arithmetic import principal_part
from jacobian.math.polynomials.local_series.arithmetic_models import (
    LaurentDeramifyResult,
)
from jacobian.math.polynomials.local_series.operations import (
    change_scale,
    deramify,
    derivative,
    divide,
    integral,
    inverse,
    multiply,
    power,
    ramify,
    residue,
)
from jacobian.math.polynomials.local_series.values import (
    MAX_LOCAL_SERIES_COEFFICIENT_DIGITS,
    MAX_LOCAL_SERIES_EXPONENT,
    MAX_LOCAL_SERIES_POWER_EXPONENT,
)


def _s() -> TruncatedLaurentWindow:
    return TruncatedLaurentWindow(
        variable="t",
        center=CanonicalRational(num=0, den=1),
        valuation_lower=-1,
        precision=2,
        coefficients=(
            CanonicalRational(num=1, den=1),
            CanonicalRational(num=2, den=1),
            CanonicalRational(num=3, den=1),
        ),
    )


def test_generated_coefficients_stay_inside_the_canonical_carrier() -> None:
    digits = MAX_LOCAL_SERIES_COEFFICIENT_DIGITS
    coefficient = CanonicalRational(num=10**digits - 1, den=1)
    source = TruncatedLaurentWindow(
        valuation_lower=0, precision=1, coefficients=(coefficient,)
    )
    with pytest.raises(OperationResourceAdmissionError):
        multiply(source, source)


def test_laurent_arithmetic_preserves_exact_residual_prefixes() -> None:
    source = _s()
    inverse_prefix = inverse(source)
    product = multiply(source, inverse_prefix, output_precision=2)
    assert tuple(value.as_fraction() for value in product.coefficients) == (
        Fraction(1),
        Fraction(0),
    )
    assert residue(source).residue.num == 1
    recovered = derivative(integral(source).laurent_part)
    assert recovered.valuation_lower == -1
    assert recovered.precision == 2
    assert tuple(value.as_fraction() for value in recovered.coefficients) == (
        Fraction(0),
        Fraction(2),
        Fraction(3),
    )


def test_ramification_multiplies_exponents() -> None:
    result = ramify(_s(), 2)
    assert result.valuation_lower == -2
    assert result.precision == 4
    assert tuple(value.as_fraction() for value in result.coefficients) == (
        Fraction(1),
        Fraction(0),
        Fraction(2),
        Fraction(0),
        Fraction(3),
        Fraction(0),
    )


def test_principal_and_regular_parts_are_disjoint() -> None:
    result = principal_part(_s())
    assert (result.principal_part.valuation_lower, result.principal_part.precision) == (
        -1,
        0,
    )
    assert (result.regular_part.valuation_lower, result.regular_part.precision) == (
        0,
        2,
    )
    assert tuple(
        value.as_fraction() for value in result.principal_part.coefficients
    ) == (Fraction(1),)
    assert tuple(value.as_fraction() for value in result.regular_part.coefficients) == (
        Fraction(2),
        Fraction(3),
    )

    regular_source = TruncatedLaurentWindow(
        valuation_lower=0,
        precision=2,
        coefficients=(CanonicalRational(num=1, den=1), CanonicalRational(num=2, den=1)),
    )
    regular_split = principal_part(regular_source)
    assert regular_split.principal_part.coefficients == ()
    assert regular_split.regular_part == regular_source


def test_deramification_selects_exactly_the_known_lattice_coordinates() -> None:
    for lower, width, degree in product(range(-3, 3), range(4), (1, 2, 3)):
        for values in product((0, -2), repeat=width):
            source = TruncatedLaurentWindow(
                variable="x",
                valuation_lower=lower,
                precision=lower + width,
                coefficients=tuple(CanonicalRational(num=v, den=1) for v in values),
            )
            by_exponent = dict(enumerate(values, lower))
            outside = tuple(
                k for k, value in by_exponent.items() if value and k % degree
            )
            outcome = deramify(source, degree)
            assert outcome.offending_exponents == outside
            if outside:
                assert outcome.status == "NOT_IN_IMAGE_OF_RAMIFICATION"
                assert outcome.result is None
            else:
                assert outcome.status == "IN_IMAGE_OF_RAMIFICATION"
                result = outcome.result
                assert result is not None
                expected = {
                    k // degree: value
                    for k, value in by_exponent.items()
                    if k % degree == 0
                }
                assert (
                    dict(
                        enumerate(
                            (c.num for c in result.coefficients), result.valuation_lower
                        )
                    )
                    == expected
                )
                assert lower <= degree * result.valuation_lower < lower + degree
                assert (
                    source.precision
                    <= degree * result.precision
                    < source.precision + degree
                )
            assert (
                LaurentDeramifyResult.model_validate_json(outcome.model_dump_json())
                == outcome
            )


@pytest.mark.parametrize(
    "exponents", [(0,), (2, 2), (2, -1), (MAX_LOCAL_SERIES_EXPONENT,)]
)
def test_deramification_rejects_impossible_obstruction_lists(
    exponents: tuple[int, ...],
) -> None:
    with pytest.raises(ValidationError):
        LaurentDeramifyResult(
            status="NOT_IN_IMAGE_OF_RAMIFICATION", offending_exponents=exponents
        )


def test_power_one_preserves_the_known_source_window() -> None:
    assert power(_s(), 1) == _s()


def test_division_offsets_reciprocal_precision_by_numerator_valuation() -> None:
    numerator = TruncatedLaurentWindow(
        valuation_lower=-1,
        precision=4,
        coefficients=tuple(
            CanonicalRational(num=value, den=1) for value in (1, 0, 0, 0, 0)
        ),
    )
    denominator = TruncatedLaurentWindow(
        valuation_lower=0,
        precision=4,
        coefficients=tuple(
            CanonicalRational(num=value, den=1) for value in (1, 1, 0, 0)
        ),
    )

    quotient = divide(numerator, denominator, output_precision=3)

    assert (quotient.valuation_lower, quotient.precision) == (-1, 3)
    assert tuple(value.num for value in quotient.coefficients) == (1, -1, 1, -1)


def test_positive_power_uses_only_the_precision_needed_at_each_stage() -> None:
    source = TruncatedLaurentWindow(
        valuation_lower=1,
        precision=3,
        coefficients=(
            CanonicalRational(num=1, den=1),
            CanonicalRational(num=0, den=1),
        ),
    )

    result = power(source, 3, output_precision=5)

    assert (result.valuation_lower, result.precision) == (3, 5)
    assert tuple(value.num for value in result.coefficients) == (1, 0)


def test_rectangular_product_uses_the_known_prefix_exactly() -> None:
    left = TruncatedLaurentWindow(
        valuation_lower=0,
        precision=512,
        coefficients=tuple(CanonicalRational(num=1, den=1) for _ in range(512)),
    )
    right = TruncatedLaurentWindow(
        valuation_lower=0,
        precision=128,
        coefficients=tuple(CanonicalRational(num=1, den=1) for _ in range(128)),
    )

    result = multiply(left, right)

    # The shorter known prefix limits the output; every coefficient in it is
    # the exact number of contributing pairs, even though the left window is
    # much wider.
    assert (result.valuation_lower, result.precision) == (0, 128)
    assert tuple(value.num for value in result.coefficients) == tuple(range(1, 129))


def test_negative_power_requests_enough_reciprocal_precision() -> None:
    source = TruncatedLaurentWindow(
        valuation_lower=1,
        precision=4,
        coefficients=tuple(CanonicalRational(num=value, den=1) for value in (1, 1, 0)),
    )

    result = power(source, -2, output_precision=1)

    assert (result.valuation_lower, result.precision) == (-2, 1)
    assert tuple(value.num for value in result.coefficients) == (1, -2, 3)


def test_deramify_native_admission_rejects_zero() -> None:
    with pytest.raises(OperationDomainValidationError):
        deramify(_s(), 0)


def test_native_power_rejects_unbounded_exponent_before_loop() -> None:
    with pytest.raises(OperationResourceAdmissionError):
        power(_s(), MAX_LOCAL_SERIES_POWER_EXPONENT + 1)


def test_change_scale_rejects_noncanonical_scalar_carriers() -> None:
    for forged in (
        CanonicalRational.model_construct(num=1, den=0),
        CanonicalRational.model_construct(num=1, den="2"),
        CanonicalRational.model_construct(num=2, den=4),
        CanonicalRational.model_construct(num=1, den=-2),
    ):
        with pytest.raises(OperationDomainValidationError):
            change_scale(_s(), forged)


def test_native_arithmetic_rejects_forged_scalar_carriers() -> None:
    forged_scalar = CanonicalRational.model_construct(num=1, den=0)
    forged = TruncatedLaurentWindow.model_construct(
        variable="t",
        center=CanonicalRational(num=0, den=1),
        valuation_lower=0,
        precision=1,
        coefficients=(forged_scalar,),
    )
    for operation, args in (
        (inverse, ()),
        (derivative, ()),
        (integral, ()),
        (residue, ()),
        (ramify, (2,)),
    ):
        with pytest.raises(OperationDomainValidationError):
            operation(forged, *args)


def test_native_power_rejects_forged_carrier_exponents() -> None:
    forged = TruncatedLaurentWindow.model_construct(
        variable="t",
        center=CanonicalRational(num=0, den=1),
        valuation_lower=-(MAX_LOCAL_SERIES_EXPONENT + 1),
        precision=-(MAX_LOCAL_SERIES_EXPONENT + 1) + 1,
        coefficients=(CanonicalRational(num=1, den=1),),
    )
    with pytest.raises(OperationResourceAdmissionError):
        power(forged, 2)


def test_contradictory_deramification_state_is_rejected() -> None:
    with pytest.raises(ValidationError):
        LaurentDeramifyResult(status="IN_IMAGE_OF_RAMIFICATION")
    with pytest.raises(ValidationError):
        LaurentDeramifyResult.model_validate_json(
            '{"status":"IN_IMAGE_OF_RAMIFICATION","result":null}'
        )
