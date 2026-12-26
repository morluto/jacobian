"""Tests for function_field.element.multiply.compute."""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError
from tests.math.function_fields._examples import artin_schreier_field, square_root_x
from tests.math.function_fields._examples import element as _element
from tests.math.function_fields._examples import rational as _rf

from jacobian._execution import BackendFailureReason, OperationBackendError
from jacobian.canonical import encode_strict_json
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.function_fields._gfpx import (
    _primitive_polynomial_terms,
    is_irreducible_over_rational_function,
    rf_normalize,
)
from jacobian.math.function_fields._models import (
    MAX_EXTENSION_DEGREE,
    FiniteFunctionField,
    FiniteFunctionFieldElement,
    FunctionFieldElementMultiplyRequest,
    PrimeFieldRationalFunction,
    _to_internal_rational_function,
)
from jacobian.math.function_fields._tools import TOOLS
from jacobian.math.function_fields.operations import (
    _element_inverse,
    function_field_element_multiply,
)

OPERATION_ID = "function_field.element.multiply.compute"


def _field(
    characteristic: int, defining: tuple[PrimeFieldRationalFunction, ...]
) -> FiniteFunctionField:
    return FiniteFunctionField(
        characteristic=characteristic,
        variable="x",
        generator="y",
        defining_polynomial=defining,
    )


def _zero(characteristic: int) -> PrimeFieldRationalFunction:
    return _rf(characteristic, (0,), (1,))


def _one(characteristic: int) -> PrimeFieldRationalFunction:
    return _rf(characteristic, (1,), (1,))


def _x(characteristic: int) -> PrimeFieldRationalFunction:
    return _rf(characteristic, (0, 1), (1,))


GF2_FIELD = artin_schreier_field()
GF2_Y = _element(GF2_FIELD, (_zero(2), _one(2)))
GF2_ONE = _element(GF2_FIELD, (_one(2), _zero(2)))

# GF(3)(x)[y]/(y^2 - x).
GF3_FIELD = square_root_x(3)
GF3_Y = _element(GF3_FIELD, (_zero(3), _one(3)))

# Every GF(3)-point specializes this polynomial to y^2, while the rational
# function x^3-x has odd valuations and is therefore not a square in GF(3)(x).
GF3_FALLBACK_FIELD = _field(
    3,
    (
        _rf(3, (0, 1, 0, 2), (1, 0, 1)),
        _zero(3),
        _one(3),
    ),
)
GF3_FALLBACK_Y = _element(GF3_FALLBACK_FIELD, (_zero(3), _one(3)))


def _multiply(
    left: FiniteFunctionFieldElement, right: FiniteFunctionFieldElement
) -> FiniteFunctionFieldElement:
    return function_field_element_multiply(left, right).product


class TestKnownAnswers:
    def test_gf3_subfield_product_is_ordinary_rational_function_product(self) -> None:
        x_squared = _element(GF3_FIELD, (_rf(3, (0, 0, 1), (1,)), _zero(3)))
        two = _element(GF3_FIELD, (_rf(3, (2,), (1,)), _zero(3)))
        product = _multiply(x_squared, two)
        assert product.coordinates[0] == _rf(3, (0, 0, 2), (1,))
        assert product.coordinates[1] == _zero(3)

    def test_degree_one_extension_product(self) -> None:
        field = _field(3, (_x(3), _one(3)))  # y + x
        # In the degree-one quotient y = -x, so the element y is the constant
        # coordinate -x and y^2 is x^2.
        y = _element(field, (_rf(3, (0, 2), (1,)),))
        result = function_field_element_multiply(y, y)
        expected = _rf(3, (0, 0, 1))
        assert result.product.coordinates == (expected,)
        assert [(t.y_power, t.coefficient) for t in result.raw_product_terms] == [
            (0, expected)
        ]
        assert result.reduction_steps == ()


class TestDefiningInvariants:
    def test_identity(self) -> None:
        assert _multiply(GF2_Y, GF2_ONE) == GF2_Y
        assert _multiply(GF2_ONE, GF2_Y) == GF2_Y

    def test_commutativity(self) -> None:
        a = _element(GF2_FIELD, (_x(2), _one(2)))
        b = _element(GF2_FIELD, (_one(2), _x(2)))
        assert _multiply(a, b) == _multiply(b, a)

    def test_associativity(self) -> None:
        a = _element(GF2_FIELD, (_x(2), _one(2)))
        b = _element(GF2_FIELD, (_one(2), _x(2)))
        c = _element(GF2_FIELD, (_one(2), _one(2)))
        assert _multiply(_multiply(a, b), c) == _multiply(a, _multiply(b, c))

    def test_left_and_right_inverse(self) -> None:
        a = _element(GF3_FIELD, (_x(3), _one(3)))
        inverse = _element_inverse(a)
        assert _multiply(a, inverse) == _element(GF3_FIELD, (_one(3), _zero(3)))
        assert _multiply(inverse, a) == _element(GF3_FIELD, (_one(3), _zero(3)))

    def test_zero_is_absorbing(self) -> None:
        zero = _element(GF2_FIELD, (_zero(2), _zero(2)))
        result = function_field_element_multiply(GF2_Y, zero)
        assert result.product == zero
        assert not result.raw_product_terms and not result.reduction_steps

    def test_valuation_identity_on_the_subfield(self) -> None:
        # v_0 is the order of vanishing at the rational place x = 0.
        x_squared = _element(GF3_FIELD, (_rf(3, (0, 0, 1), (1,)), _zero(3)))
        x_inverse = _element(GF3_FIELD, (_rf(3, (1,), (0, 1)), _zero(3)))
        product = _multiply(x_squared, x_inverse)
        left = _valuation(x_squared.coordinates[0], 3)
        right = _valuation(x_inverse.coordinates[0], 3)
        result = _valuation(product.coordinates[0], 3)
        assert left == 2
        assert right == -1
        assert result == left + right

    def test_irreducible_fallback_admits_a_polynomial_without_irreducible_specialization(
        self,
    ) -> None:
        product = _multiply(GF3_FALLBACK_Y, GF3_FALLBACK_Y)
        assert product.coordinates[0] == _rf(3, (0, 2, 0, 1), (1, 0, 1))
        assert product.coordinates[1] == _zero(3)


def _polynomial_order(coefficients: tuple[int, ...], characteristic: int) -> int | None:
    for index, value in enumerate(coefficients):
        if value % characteristic:
            return index
    return None


def _valuation(value: PrimeFieldRationalFunction, characteristic: int) -> int:
    numerator = _polynomial_order(value.numerator.coefficients, characteristic)
    denominator = _polynomial_order(value.denominator.coefficients, characteristic)
    assert numerator is not None and denominator is not None
    return numerator - denominator


class TestIndependentBackendCrossCheck:
    @pytest.mark.parametrize(
        "left,right,expected",
        [
            (GF2_Y, GF2_Y, (_x(2), _one(2))),
            (GF3_Y, GF3_Y, (_x(3), _zero(3))),
            (
                _element(GF2_FIELD, (_x(2), _one(2))),
                _element(GF2_FIELD, (_one(2), _one(2))),
                (_zero(2), _x(2)),
            ),
        ],
    )
    def test_quadratic_product_matches_known_answer_and_sympy(
        self,
        left: FiniteFunctionFieldElement,
        right: FiniteFunctionFieldElement,
        expected: tuple[PrimeFieldRationalFunction, ...],
    ) -> None:
        from sympy import GF, Poly, symbols

        x, y = symbols("x y")
        domain = GF(left.field.characteristic).frac_field(x)

        def polynomial(values: tuple[PrimeFieldRationalFunction, ...]) -> Any:
            return Poly(
                sum(
                    _poly_expression(c.numerator.coefficients, x)
                    * y**i
                    / _poly_expression(c.denominator.coefficients, x)
                    for i, c in enumerate(values)
                ),
                y,
                domain=domain,
            )

        result = function_field_element_multiply(left, right)
        assert (result.left, result.right) == (left, right)
        assert result.product == _element(left.field, expected)
        raw = polynomial(left.coordinates) * polynomial(right.coordinates)
        modulus = polynomial(left.field.defining_polynomial)
        assert raw.rem(modulus) == polynomial(result.product.coordinates)
        # Each product has one monic y² to eliminate. Replacements
        # record the terms subtracted from the unreduced polynomial.
        (step,) = result.reduction_steps
        assert step.y_power == 2 and step.coefficient == _one(left.field.characteristic)
        for terms, reference in (
            (result.raw_product_terms, raw),
            (step.replacement_terms, modulus - Poly(y**2, y, domain=domain)),
        ):
            assert [t.y_power for t in terms] == sorted(
                m[0] for m in reference.monoms()
            )
            for term in terms:
                assert polynomial((term.coefficient,)) == Poly(
                    reference.nth(term.y_power), y, domain=domain
                )

    def test_flint_primitive_factorization_reconstructs_the_source(self) -> None:
        from flint import nmod_mpoly_ctx

        kpoly = tuple(
            _to_internal_rational_function(coefficient)
            for coefficient in GF3_FALLBACK_FIELD.defining_polynomial
        )
        terms = _primitive_polynomial_terms(kpoly, 3)
        context = nmod_mpoly_ctx.get(("x", "y"), modulus=3)
        source = context.from_dict(terms)
        unit, factors = source.factor()
        reconstructed = context.constant(unit)
        for factor, exponent in factors:
            reconstructed *= factor ** int(exponent)
        assert reconstructed == source


def _poly_expression(coefficients: tuple[int, ...], x_symbol: Any) -> Any:
    if coefficients == ():
        return 0
    return sum(
        coefficient * x_symbol**power for power, coefficient in enumerate(coefficients)
    )


class TestBoundariesAndAdversarial:
    def test_reducible_defining_polynomial_is_rejected(self) -> None:
        reducible = _field(
            3,
            (_rf(3, (2,), (1,)), _zero(3), _one(3)),  # y^2 - 1
        )
        element = _element(reducible, (_zero(3), _one(3)))
        with pytest.raises(OperationDomainValidationError) as exc_info:
            _multiply(element, element)
        assert (
            exc_info.value.errors()[0]["type"]
            == "function_field.extension_not_admitted_irreducible"
        )

    def test_rational_function_irreducibility_fallback_rejects_reducible_input(
        self,
    ) -> None:
        reducible = _field(
            3,
            (_rf(3, (2,), (1,)), _zero(3), _one(3)),  # y^2 - 1
        )
        kpoly = tuple(
            _to_internal_rational_function(coefficient)
            for coefficient in reducible.defining_polynomial
        )
        assert not is_irreducible_over_rational_function(kpoly, 3)

    def test_product_of_y_minus_x_and_y_plus_x_is_rejected(self) -> None:
        reducible = _field(
            3,
            (_rf(3, (0, 0, 2), (1,)), _zero(3), _one(3)),
        )
        element = _element(reducible, (_zero(3), _one(3)))
        with pytest.raises(OperationDomainValidationError) as exc_info:
            _multiply(element, element)
        assert (
            exc_info.value.errors()[0]["type"]
            == "function_field.extension_not_admitted_irreducible"
        )

    def test_primitive_lift_removes_x_content_without_changing_y_degree(self) -> None:
        x = rf_normalize((0, 1), (1,), 3)
        kpoly = (x, rf_normalize((), (1,), 3), x)

        terms = _primitive_polynomial_terms(kpoly, 3)

        assert terms == {(0, 0): 1, (0, 2): 1}

    def test_exact_backend_unavailability_is_not_a_reducibility_claim(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import builtins

        original_import = builtins.__import__

        def deny_flint(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "flint":
                raise ImportError("test backend unavailable")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", deny_flint)
        with pytest.raises(OperationBackendError) as exc_info:
            _multiply(GF3_FALLBACK_Y, GF3_FALLBACK_Y)
        assert exc_info.value.reason == BackendFailureReason.INITIALIZATION

    def test_invalid_backend_factorization_is_not_a_reducibility_claim(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import sys
        from types import SimpleNamespace

        class FakeSource:
            def factor(self) -> tuple[int, list[Any]]:
                return 1, []

            def __eq__(self, _other: object) -> bool:
                return False

        class FakeContext:
            def from_dict(self, _terms: Any) -> FakeSource:
                return FakeSource()

            def constant(self, value: Any) -> Any:
                return value

        fake_flint = SimpleNamespace(
            nmod_mpoly_ctx=SimpleNamespace(get=lambda *_args, **_kwargs: FakeContext())
        )
        monkeypatch.setitem(sys.modules, "flint", fake_flint)

        kpoly = tuple(
            _to_internal_rational_function(coefficient)
            for coefficient in GF3_FALLBACK_FIELD.defining_polynomial
        )
        with pytest.raises(OperationBackendError) as exc_info:
            is_irreducible_over_rational_function(kpoly, 3)
        assert exc_info.value.reason == BackendFailureReason.INVALID_OUTPUT

    def test_inseparable_defining_polynomial_is_rejected(self) -> None:
        inseparable = _field(
            2,
            (_x(2), _zero(2), _one(2)),  # y^2 + x, derivative zero in char 2
        )
        element = _element(inseparable, (_zero(2), _one(2)))
        with pytest.raises(OperationDomainValidationError) as exc_info:
            _multiply(element, element)
        assert (
            exc_info.value.errors()[0]["type"]
            == "function_field.extension_not_separable"
        )

    def test_elements_from_different_fields_are_rejected(self) -> None:
        with pytest.raises(OperationDomainValidationError) as exc_info:
            _multiply(GF2_Y, GF3_Y)
        assert (
            exc_info.value.errors()[0]["type"]
            == "function_field.element_field_mismatch"
        )

    def test_non_monic_defining_polynomial_is_structurally_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _field(3, (_zero(3), _rf(3, (0, 2), (1,))))

    def test_zero_denominator_is_structurally_rejected(self) -> None:
        with pytest.raises(ValidationError):
            _rf(2, (1,), (0,))

    def test_coefficient_growth_above_envelope_is_a_resource_rejection(self) -> None:
        high_degree = _rf(
            2, tuple(1 if index == 12 else 0 for index in range(13)), (1,)
        )
        element = _element(GF2_FIELD, (high_degree, _zero(2)))
        with pytest.raises(OperationResourceAdmissionError) as exc_info:
            _multiply(element, element)
        assert (
            exc_info.value.errors()[0]["type"]
            == "function_field.coefficient_growth_exceeds_envelope"
        )

    def test_extension_degree_above_envelope_is_a_resource_rejection(self) -> None:
        degree = MAX_EXTENSION_DEGREE + 1
        coefficients = (*tuple(_zero(2) for _ in range(degree)), _one(2))
        field = FiniteFunctionField.model_construct(
            characteristic=2,
            variable="x",
            generator="y",
            defining_polynomial=coefficients,
        )
        element = FiniteFunctionFieldElement.model_construct(
            field=field,
            coordinates=tuple(_zero(2) for _ in range(degree)),
        )
        with pytest.raises(OperationResourceAdmissionError) as exc_info:
            function_field_element_multiply(element, element)
        assert (
            exc_info.value.errors()[0]["type"]
            == "function_field.extension_degree_exceeds_envelope"
        )


def test_catalog_example_matches_native_and_round_trips() -> None:
    tool = next(tool for tool in TOOLS if tool.operation_id == OPERATION_ID)
    request = tool.request_type.model_validate_json(
        encode_strict_json(tool.examples[0].input), strict=True
    )
    native = FunctionFieldElementMultiplyRequest(left=GF2_Y, right=GF2_Y)
    assert request == FunctionFieldElementMultiplyRequest.model_validate_json(
        native.model_dump_json()
    )
    result = tool.run(request)
    assert result == function_field_element_multiply(native.left, native.right)
    assert result.product.coordinates == (_x(2), _one(2))
    assert type(result).model_validate_json(result.model_dump_json()) == result
