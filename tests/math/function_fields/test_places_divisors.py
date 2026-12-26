import pytest
from tests.math.function_fields._examples import mod_five_ratio as _rf
from tests.math.function_fields._examples import rational_field as _field

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.function_fields._models import (
    FiniteFunctionFieldElement,
    FunctionFieldDivisor,
    FunctionFieldDivisorTerm,
    FunctionFieldPlace,
    PrimeFieldPolynomial,
)
from jacobian.math.function_fields.operations import (
    function_field_divisor_add,
    function_field_divisor_degree,
    function_field_divisor_effective_parts,
    function_field_divisor_negate,
    function_field_divisor_scale,
    function_field_place_valuation,
    function_field_principal_divisor,
)


def _finite(coefficients: tuple[int, ...]) -> FunctionFieldPlace:
    return FunctionFieldPlace(
        field=_field(),
        kind="FINITE",
        prime_polynomial=PrimeFieldPolynomial(
            characteristic=5, coefficients=coefficients
        ),
        degree=len(coefficients) - 1,
    )


def test_rational_places_and_principal_degree_zero() -> None:
    field = _field()
    x = FiniteFunctionFieldElement(field=field, coordinates=(_rf((0, 1)),))
    place = _finite((0, 1))
    assert function_field_place_valuation(place, x) == 1
    result = function_field_principal_divisor(field, x)
    assert result.degree == 0
    infinity = FunctionFieldPlace(field=field, kind="INFINITE", degree=1)
    assert {t.place: t.multiplicity for t in result.divisor.terms} == {
        place: 1,
        infinity: -1,
    }
    # A degree-two zero and double pole have equal total degree.
    ratio = FiniteFunctionFieldElement(
        field=field, coordinates=(_rf((2, 0, 1), (0, 0, 1)),)
    )
    balanced = function_field_principal_divisor(field, ratio)
    assert {t.place: t.multiplicity for t in balanced.divisor.terms} == {
        _finite((2, 0, 1)): 1,
        place: -2,
    }
    assert balanced.degree == 0


def test_divisor_add_negate_scale_have_exact_canonical_support() -> None:
    field = _field()
    x_place = _finite((0, 1))
    infinity = FunctionFieldPlace(field=field, kind="INFINITE", degree=1)
    left = FunctionFieldDivisor(
        field=field,
        terms=(
            FunctionFieldDivisorTerm(place=x_place, multiplicity=2),
            FunctionFieldDivisorTerm(place=infinity, multiplicity=-1),
        ),
    )
    right = FunctionFieldDivisor(
        field=field,
        terms=(
            FunctionFieldDivisorTerm(place=x_place, multiplicity=-1),
            FunctionFieldDivisorTerm(place=infinity, multiplicity=3),
        ),
    )

    total = function_field_divisor_add(left, right)
    assert {(t.place.kind, t.multiplicity) for t in total.terms} == {
        ("FINITE", 1),
        ("INFINITE", 2),
    }
    assert total.degree == 3
    assert (
        function_field_divisor_add(left, function_field_divisor_negate(left)).terms
        == ()
    )
    scaled = function_field_divisor_scale(left, -2)
    assert {t.place.kind: t.multiplicity for t in scaled.terms} == {
        "FINITE": -4,
        "INFINITE": 2,
    }
    assert function_field_divisor_scale(left, 0).terms == ()


def test_divisor_add_rejects_different_function_field_parents() -> None:
    field = _field()
    other = _field(7)
    left = FunctionFieldDivisor(field=field, terms=())
    right = FunctionFieldDivisor(field=other, terms=())
    with pytest.raises(OperationDomainValidationError) as error:
        function_field_divisor_add(left, right)
    assert error.value.errors()[0]["type"] == "function_field.parent_mismatch"


def test_divisor_multiplicity_bound_is_checked_before_prime_factorization() -> None:
    field = _field()
    reducible = _finite((1, 0, 1))
    divisor = FunctionFieldDivisor.model_construct(
        field=field,
        terms=(
            FunctionFieldDivisorTerm.model_construct(
                place=reducible, multiplicity=1 << 4096
            ),
        ),
    )
    with pytest.raises(OperationResourceAdmissionError) as error:
        function_field_divisor_negate(divisor)
    assert (
        error.value.errors()[0]["type"]
        == "function_field.divisor_multiplicity_exceeds_envelope"
    )


def test_reducible_finite_place_is_rejected_and_irreducible_one_is_accepted() -> None:
    field = _field()
    element = FiniteFunctionFieldElement(field=field, coordinates=(_rf((1,)),))
    reducible = _finite((1, 0, 1))
    irreducible = _finite((2, 0, 1))
    with pytest.raises(OperationDomainValidationError) as error:
        function_field_place_valuation(reducible, element)
    assert error.value.errors()[0]["type"] == "function_field.place_not_prime"
    assert function_field_place_valuation(irreducible, element) == 0


def test_quadratic_numerator_over_gf5_uses_stable_factorization() -> None:
    field = _field()
    value = FiniteFunctionFieldElement(field=field, coordinates=(_rf((1, 0, 1)),))

    result = function_field_principal_divisor(field, value)

    finite = {
        term.place.prime_polynomial.coefficients: term.multiplicity
        for term in result.divisor.terms
        if term.place.prime_polynomial is not None
    }
    assert finite == {(2, 1): 1, (3, 1): 1}
    assert result.degree == 0


def test_constant_has_empty_principal_divisor() -> None:
    field = _field()
    one = FiniteFunctionFieldElement(field=field, coordinates=(_rf((1,)),))
    result = function_field_principal_divisor(field, one)
    assert result.divisor.terms == () and result.degree == 0


def test_native_divisor_consumers_reject_missing_authored_fields() -> None:
    forged_element = FiniteFunctionFieldElement.model_construct(field=_field())
    with pytest.raises(OperationDomainValidationError):
        function_field_principal_divisor(_field(), forged_element)

    divisor = FunctionFieldDivisor.model_construct(terms=())
    with pytest.raises(OperationDomainValidationError):
        function_field_divisor_degree(divisor)


def test_divisor_degree_rejects_a_forged_place_parent() -> None:
    field = _field()
    other = _field(7)
    forged_place = FunctionFieldPlace.model_construct(
        field=other,
        kind="INFINITE",
        degree=1,
    )
    divisor = FunctionFieldDivisor.model_construct(
        field=field,
        terms=(
            FunctionFieldDivisorTerm.model_construct(
                place=forged_place,
                multiplicity=1,
            ),
        ),
    )
    with pytest.raises(OperationDomainValidationError) as error:
        function_field_divisor_degree(divisor)
    assert error.value.errors()[0]["type"] == "function_field.divisor_parent"


def test_effective_parts_replay_profiles_and_are_order_independent() -> None:
    from itertools import product

    field = _field()
    places = (
        _finite((0, 1)),
        _finite((1, 1)),
        FunctionFieldPlace(field=field, kind="INFINITE", degree=1),
    )
    for profile in (*product(range(-2, 3), repeat=3), (2, -1, -3)):
        terms = tuple(
            FunctionFieldDivisorTerm(place=place, multiplicity=value)
            for place, value in zip(places, profile, strict=True)
            if value
        )
        source = FunctionFieldDivisor(field=field, terms=terms)
        result = function_field_divisor_effective_parts(source)
        assert result.divisor == source
        plus, minus = result.positive_part, result.negative_part
        assert plus.field == minus.field == field
        assert source.degree == plus.degree - minus.degree
        for part, sign in ((plus, 1), (minus, -1)):
            assert {t.place: t.multiplicity for t in part.terms} == {
                t.place: abs(t.multiplicity) for t in terms if sign * t.multiplicity > 0
            }
        # Reverse a support with multiple entries on the same side.
        if profile in ((2, -1, -3), (1, 2, -1)):
            reverse = function_field_divisor_effective_parts(
                FunctionFieldDivisor(field=field, terms=terms[::-1])
            )
            assert reverse.positive_part == plus
            assert reverse.negative_part == minus


def test_effective_parts_bounds_scalar_output_before_place_admission() -> None:
    field = _field()
    place = FunctionFieldPlace(field=field, kind="INFINITE", degree=1)
    largest = (1 << 4096) - 1
    divisor = FunctionFieldDivisor(
        field=field,
        terms=(FunctionFieldDivisorTerm(place=place, multiplicity=largest),),
    )
    result = function_field_divisor_effective_parts(divisor)
    assert result.positive_part.terms[0].multiplicity == largest

    oversized = FunctionFieldDivisor.model_construct(
        field=field,
        terms=(
            FunctionFieldDivisorTerm.model_construct(
                place=None, multiplicity=1 << 4096
            ),
        ),
    )
    with pytest.raises(OperationResourceAdmissionError) as error:
        function_field_divisor_effective_parts(oversized)
    assert (
        error.value.errors()[0]["type"]
        == "function_field.divisor_multiplicity_exceeds_envelope"
    )


def test_principal_divisor_cancels_and_canonicalizes_rational_presentations() -> None:
    field = _field()
    x_over_x = FiniteFunctionFieldElement(
        field=field, coordinates=(_rf((0, 1), (0, 1)),)
    )
    cancelled = function_field_principal_divisor(field, x_over_x)
    assert cancelled.divisor.terms == ()
    x_squared_over_x = FiniteFunctionFieldElement(
        field=field, coordinates=(_rf((0, 0, 1), (0, 1)),)
    )
    reduced = function_field_principal_divisor(field, x_squared_over_x)
    assert sorted(term.multiplicity for term in reduced.divisor.terms) == [-1, 1]
    assert reduced.element.coordinates[0].denominator.is_one()
