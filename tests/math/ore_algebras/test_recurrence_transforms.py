import json
from fractions import Fraction
from math import perm
from typing import Any

import pytest
import sympy as sp

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.ore_algebras.operations import (
    differential_operator_to_coefficient_recurrence,
)
from jacobian.math.ore_algebras.recurrence_to_egf._models import (
    RecurrenceEGFEquation,
)
from jacobian.math.ore_algebras.recurrence_to_egf._tools import TOOLS as EGF_TOOLS
from jacobian.math.ore_algebras.recurrence_to_egf.operations import (
    polynomial_recurrence_to_egf_equation,
)
from jacobian.math.ore_algebras.recurrence_to_ogf._models import (
    RecurrenceOGFEquation,
)
from jacobian.math.ore_algebras.recurrence_to_ogf._tools import TOOLS as OGF_TOOLS
from jacobian.math.ore_algebras.recurrence_to_ogf.operations import (
    polynomial_recurrence_to_ogf_equation,
)
from jacobian.math.polynomials.values import RationalFunction


def _rf(terms: list[tuple[int, int]]) -> dict[str, Any]:
    return {
        "domain": "QQ",
        "variables": ["n"],
        "numerator": {
            "terms": [
                {"coefficient": {"num": value, "den": 1}, "exponents": [degree]}
                for degree, value in sorted(terms, reverse=True)
                if value
            ]
        },
        "denominator": {
            "terms": [{"coefficient": {"num": 1, "den": 1}, "exponents": [0]}]
        },
    }


def _recurrence(*terms: tuple[int, list[tuple[int, int]]]) -> dict[str, Any]:
    return {
        "variable": "n",
        "terms": [
            {"exponent": exponent, "coefficient": _rf(polynomial)}
            for exponent, polynomial in terms
        ],
    }


def _polynomial(coefficient: RationalFunction) -> dict[int, Fraction]:
    (denominator,) = coefficient.denominator.terms
    assert denominator.exponents == (0,) and denominator.coefficient.as_fraction() == 1
    return {
        term.exponents[0]: term.coefficient.as_fraction()
        for term in coefficient.numerator.terms
    }


def _as_sympy_polynomial(coefficient: RationalFunction, variable: sp.Symbol) -> sp.Expr:
    return sum(
        sp.Rational(value.numerator, value.denominator) * variable**degree
        for degree, value in _polynomial(coefficient).items()
    )


def _apply_operator(
    result: RecurrenceEGFEquation | RecurrenceOGFEquation,
    function: sp.Expr,
    x: sp.Symbol,
) -> sp.Expr:
    return sum(
        _as_sympy_polynomial(term.coefficient, x) * sp.diff(function, x, term.order)
        for term in result.differential_operator.terms
    )


def _assert_equation_matches_exact_ogf(
    result: RecurrenceOGFEquation, generating_function: sp.Expr
) -> None:
    x = sp.Symbol("x")
    left = _apply_operator(result, generating_function, x)
    right = _as_sympy_polynomial(result.forcing, x)
    assert sp.cancel(left - right) == 0


def test_fibonacci_recurrence_yields_ogf_equation_with_boundary_term() -> None:
    result = polynomial_recurrence_to_ogf_equation(
        _recurrence((0, [(0, -1)]), (1, [(0, -1)]), (2, [(0, 1)])),
        {"values": [1, 1]},
    )
    assert [
        (term.order, _polynomial(term.coefficient))
        for term in result.differential_operator.terms
    ] == [(0, {0: Fraction(1), 1: Fraction(-1), 2: Fraction(-1)})]
    assert _polynomial(result.forcing) == {0: Fraction(1)}
    _assert_equation_matches_exact_ogf(
        result, 1 / (1 - sp.Symbol("x") - sp.Symbol("x") ** 2)
    )
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_quadratic_recurrence_uses_correct_euler_operator_expansion() -> None:
    # n^2*a_n maps to (xD)^2 F = xD F + x^2 D^2 F.
    result = polynomial_recurrence_to_ogf_equation(
        _recurrence((0, [(2, 1)])), {"values": []}
    )
    x = sp.Symbol("x")
    generating_function = x**2
    transformed = _apply_operator(result, generating_function, x)
    euler_square = x * sp.diff(x * sp.diff(generating_function, x), x)
    assert sp.expand(transformed - euler_square) == 0
    assert sp.expand(euler_square) == 4 * x**2


def test_polynomial_recurrence_uses_euler_operator_and_keeps_zero_boundary() -> None:
    # (n+1)a_(n+1)-a_n=0 gives xF'-xF=0, with no forcing term.
    result = polynomial_recurrence_to_ogf_equation(
        _recurrence((0, [(0, -1)]), (1, [(0, 1), (1, 1)])),
        {"values": [1]},
    )
    assert [
        (term.order, _polynomial(term.coefficient))
        for term in result.differential_operator.terms
    ] == [(0, {1: Fraction(-1)}), (1, {1: Fraction(1)})]
    assert result.forcing.numerator.terms == ()
    _assert_equation_matches_exact_ogf(result, sp.exp(sp.Symbol("x")))


def test_polynomial_recurrence_keeps_nonzero_initial_boundary_exactly() -> None:
    # n*a_(n+1)-a_n=0 has an initial row -a_0=0. For a_0=1, the
    # transformed inhomogeneous equation records the incompatible boundary.
    result = polynomial_recurrence_to_ogf_equation(
        _recurrence((0, [(0, -1)]), (1, [(1, 1)])), {"values": [1]}
    )
    assert _polynomial(result.forcing) == {0: Fraction(-1)}
    x = sp.Symbol("x")
    arbitrary_f = 1 / (1 - x)
    residual_gf = x / (1 - x) ** 2 - 1 / (1 - x)
    lhs = _apply_operator(result, arbitrary_f, x)
    assert (
        sp.cancel(lhs - _as_sympy_polynomial(result.forcing, x) - x * residual_gf) == 0
    )


def test_boundary_forcing_growth_is_rejected_before_encoding() -> None:
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        polynomial_recurrence_to_ogf_equation(
            _recurrence((1, [(0, 10**63)])),
            {"values": [10**99]},
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "ore_algebra.recurrence_ogf_coefficient_digits"
    )


def test_large_boundary_products_cancel_before_coefficient_admission() -> None:
    initial = 10**999
    result = polynomial_recurrence_to_ogf_equation(
        _recurrence((1, [(0, 1)]), (2, [(0, 2), (1, 1)])),
        {"values": [initial, -initial]},
    )
    assert result.forcing.numerator.terms == ()


def test_annihilated_initial_value_does_not_consume_output_growth_budget() -> None:
    # q(-1)=0, so the 1,000-digit initial value contributes nothing: xF'=0.
    result = polynomial_recurrence_to_ogf_equation(
        _recurrence((1, [(0, 1), (1, 1)])),
        {"values": [10**999]},
    )
    assert [
        (term.order, _polynomial(term.coefficient))
        for term in result.differential_operator.terms
    ] == [(1, {1: Fraction(1)})]
    assert result.forcing.numerator.terms == ()


def test_sparse_high_shift_with_unit_coefficients_is_admitted() -> None:
    # The equation has no coefficient growth: F=1+x+...+x^15.
    result = polynomial_recurrence_to_ogf_equation(
        _recurrence((16, [(0, 1)])),
        {"values": [1] * 16},
    )
    assert [term.order for term in result.differential_operator.terms] == [0]
    assert _polynomial(result.differential_operator.terms[0].coefficient) == {
        0: Fraction(1)
    }
    assert _polynomial(result.forcing) == {degree: Fraction(1) for degree in range(16)}
    assert result.recurrence.order == 16
    assert len(result.initial_coefficients.values) == 16


def test_high_shift_canceled_by_x_power_uses_actual_output_degree() -> None:
    # n*a_(n+16)=0 clears to xD-16, not a degree-17 coefficient.
    result = polynomial_recurrence_to_ogf_equation(
        _recurrence((16, [(1, 1)])),
        {"values": [1] * 16},
    )
    assert [
        (term.order, _polynomial(term.coefficient))
        for term in result.differential_operator.terms
    ] == [(0, {0: Fraction(-16)}), (1, {1: Fraction(1)})]
    assert _polynomial(result.forcing) == {
        degree: Fraction(degree - 16) for degree in range(16)
    }


def test_initial_coefficient_width_is_described_in_request_schema() -> None:
    schema = __import__(
        "jacobian.math.ore_algebras.recurrence_to_ogf._models",
        fromlist=["RecurrenceOGFEquationRequest"],
    ).RecurrenceOGFEquationRequest.model_json_schema()
    field = schema["properties"]["initial_coefficients"]
    assert "a_0 through a_(r-1)" in field["description"]


def test_ogf_differential_equation_round_trips_to_recurrence() -> None:
    transformed = polynomial_recurrence_to_ogf_equation(
        _recurrence((0, [(0, -1)]), (1, [(0, -1)]), (2, [(0, 1)])),
        {"values": [1, 1]},
    )
    reverse = differential_operator_to_coefficient_recurrence(
        transformed.differential_operator
    )
    assert reverse.valid_from == 0
    assert [
        (term.exponent, _polynomial(term.coefficient))
        for term in reverse.recurrence.terms
    ] == [
        (0, {0: Fraction(-1)}),
        (1, {0: Fraction(-1)}),
        (2, {0: Fraction(1)}),
    ]


def test_catalog_example_dispatches_the_typed_equation() -> None:
    tool = next(
        item
        for item in OGF_TOOLS
        if item.operation_id
        == "holonomic.shift_recurrence.to_ogf_differential_equation.compute"
    )
    request = tool.request_type.model_validate_json(json.dumps(tool.examples[0].input))
    result = tool.run(request)
    assert _polynomial(result.forcing) == {0: Fraction(1)}


def test_ogf_request_schema_documents_polynomial_coefficient_domain() -> None:
    from jacobian.math.ore_algebras.recurrence_to_ogf._models import (
        RecurrenceOGFEquationRequest,
    )

    schema = RecurrenceOGFEquationRequest.model_json_schema()
    assert (
        "polynomial coefficients in QQ[n]"
        in schema["properties"]["recurrence"]["description"]
    )


def test_ogf_transform_rejects_wrong_initial_width_and_rational_coefficients() -> None:
    with pytest.raises(OperationDomainValidationError) as exc_info:
        polynomial_recurrence_to_ogf_equation(
            _recurrence((0, [(0, -1)]), (2, [(0, 1)])), {"values": [1]}
        )
    assert exc_info.value.errors()[0]["type"] == "ore_algebra.ogf_initial_coefficients"

    rational = _rf([(0, 1)])
    rational["denominator"] = {
        "terms": [
            {"coefficient": {"num": 1, "den": 1}, "exponents": [1]},
            {"coefficient": {"num": 1, "den": 1}, "exponents": [0]},
        ]
    }
    with pytest.raises(OperationDomainValidationError) as exc_info:
        polynomial_recurrence_to_ogf_equation(
            {"variable": "n", "terms": [{"exponent": 0, "coefficient": rational}]},
            {"values": []},
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "ore_algebra.recurrence_ogf_polynomial_domain"
    )


def test_ogf_transform_rejects_unsupported_differential_order_preflight() -> None:
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        polynomial_recurrence_to_ogf_equation(
            _recurrence((0, [(17, 1)])), {"values": []}
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "ore_algebra.recurrence_ogf_differential_order"
    )


def test_largest_admitted_shift_is_bounded_after_forcing_support() -> None:
    # MAX_SHIFT_ORDER is 16, below MAX_SHIFT_COEFFICIENT_DEGREE (64), so the
    # output-degree rejection this test used to probe is no longer reachable at
    # any admitted shift, and the branch's own shift-80 case is now inadmissible
    # at the model layer. What remains checkable is that the boundary clears and
    # that the emitted forcing support is the actual output degree (15) rather
    # than the shift order (16).
    result = polynomial_recurrence_to_ogf_equation(
        _recurrence((16, [(0, 1)])), {"values": [0] * 15 + [1]}
    )
    assert result.recurrence.order == 16
    # The clearing degree is the shift order, but the emitted forcing support is
    # the actual output degree, which is the last index carrying a value.
    assert _polynomial(result.forcing) == {15: Fraction(1)}


def test_quadratic_euler_power_uses_stirling_second_kind_identity() -> None:
    # n^2 a_n maps to (xD)^2 E = (xD + x^2D^2)E.
    result = polynomial_recurrence_to_egf_equation(_recurrence((0, [(2, 1)])))
    assert [
        (term.order, _polynomial(term.coefficient))
        for term in result.differential_operator.terms
    ] == [
        (1, {1: Fraction(1)}),
        (2, {2: Fraction(1)}),
    ]
    x = sp.Symbol("x")
    egf = x**2 / 2
    assert sp.expand(_apply_operator(result, egf, x)) == 2 * x**2
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_shifted_egf_operator_matches_recurrence_residual() -> None:
    # n*a_(n+1)-a_n has EGF residual x E'' - E.
    result = polynomial_recurrence_to_egf_equation(
        _recurrence((0, [(0, -1)]), (1, [(1, 1)]))
    )
    x = sp.Symbol("x")
    egf = sp.exp(x)
    assert sp.simplify(_apply_operator(result, egf, x) - (x - 1) * egf) == 0
    assert [
        (term.order, _polynomial(term.coefficient))
        for term in result.differential_operator.terms
    ] == [(0, {0: Fraction(-1)}), (2, {1: Fraction(1)})]


def test_fibonacci_egf_equation_has_no_boundary_forcing() -> None:
    result = polynomial_recurrence_to_egf_equation(
        _recurrence((0, [(0, -1)]), (1, [(0, -1)]), (2, [(0, 1)]))
    )
    assert [
        (term.order, _polynomial(term.coefficient))
        for term in result.differential_operator.terms
    ] == [
        (0, {0: Fraction(-1)}),
        (1, {0: Fraction(-1)}),
        (2, {0: Fraction(1)}),
    ]
    x = sp.Symbol("x")
    egf = sp.exp(x)
    # For a_n=1, the recurrence residual is 1-1-1=-1 at every n.
    assert sp.simplify(_apply_operator(result, egf, x) + egf) == 0


def test_catalog_example_dispatches_the_typed_egf_equation() -> None:
    tool = next(
        item
        for item in EGF_TOOLS
        if item.operation_id
        == "holonomic.shift_recurrence.to_egf_differential_equation.compute"
    )
    request = tool.request_type.model_validate_json(json.dumps(tool.examples[0].input))
    result = tool.run(request)
    assert [term.order for term in result.differential_operator.terms] == [0, 1, 2]


def test_egf_request_schema_documents_polynomial_coefficient_domain() -> None:
    from jacobian.math.ore_algebras.recurrence_to_egf._models import (
        RecurrenceEGFEquationRequest,
    )

    schema = RecurrenceEGFEquationRequest.model_json_schema()
    assert (
        "polynomial coefficients in QQ[n]"
        in schema["properties"]["recurrence"]["description"]
    )


def test_egf_transform_rejects_nonpolynomial_coefficients_and_high_order() -> None:
    rational = _rf([(0, 1)])
    rational["denominator"] = {
        "terms": [
            {"coefficient": {"num": 1, "den": 1}, "exponents": [1]},
            {"coefficient": {"num": 1, "den": 1}, "exponents": [0]},
        ]
    }
    with pytest.raises(OperationDomainValidationError) as exc_info:
        polynomial_recurrence_to_egf_equation(
            {"variable": "n", "terms": [{"exponent": 0, "coefficient": rational}]}
        )
    assert exc_info.value.errors()[0]["type"] == "ore_algebra.recurrence_egf_request"

    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        polynomial_recurrence_to_egf_equation(_recurrence((0, [(17, 1)])))
    assert (
        exc_info.value.errors()[0]["type"]
        == "ore_algebra.recurrence_egf_differential_order"
    )


@pytest.mark.parametrize(
    "weights",
    [
        pytest.param(
            {i: Fraction(1, 10**63) for i in range(17)}, id="shared-denominator"
        ),
        pytest.param(
            {16: Fraction(1, 10**63), 0: Fraction(1, 2 * 10**63)}, id="shared-factors"
        ),
        pytest.param({0: Fraction(10**63, 10**63 - 1)}, id="full-width"),
        pytest.param(
            {0: Fraction(1, 10**63), 16: Fraction(1, 10**63 - 1)}, id="distinct-slots"
        ),
        pytest.param(
            {1: Fraction(1, 10**49), 16: Fraction(1, 10**49 + 1)},
            id="overlapping-slots",
        ),
    ],
)
def test_unshifted_rational_euler_action(weights: dict[int, Fraction]) -> None:
    recurrence = _recurrence((0, [(degree, 1) for degree in weights]))
    for monomial in recurrence["terms"][0]["coefficient"]["numerator"]["terms"]:
        value = weights[monomial["exponents"][0]]
        monomial["coefficient"] = {"num": value.numerator, "den": value.denominator}

    # Without a shift both transforms give q(xD). Its eigenvalue on x^n is
    # q(n), so check the whole degree-d identity at d+1 distinct integers.
    ogf = polynomial_recurrence_to_ogf_equation(recurrence, {"values": []})
    egf = polynomial_recurrence_to_egf_equation(recurrence)
    assert _polynomial(ogf.forcing) == {}
    assert ogf.differential_operator == egf.differential_operator
    operator = egf.differential_operator
    assert operator.order == max(weights)
    diagonal = {}
    for term in operator.terms:
        polynomial = _polynomial(term.coefficient)
        assert polynomial.keys() == {term.order}
        diagonal[term.order] = polynomial[term.order]
    for n in range(operator.order + 1):
        assert sum(c * perm(n, k) for k, c in diagonal.items()) == sum(
            c * n**k for k, c in weights.items()
        )


def test_each_shift_retains_its_own_large_denominator() -> None:
    primes = [int(sp.nextprime(10**63 + 1000 * index)) for index in range(16)]
    recurrence = _recurrence(*((shift, [(0, 1)]) for shift in range(16)))
    for term, prime in zip(recurrence["terms"], primes, strict=True):
        term["coefficient"]["numerator"]["terms"][0]["coefficient"] = {
            "num": 1,
            "den": prime,
        }

    egf = polynomial_recurrence_to_egf_equation(recurrence)
    ogf = polynomial_recurrence_to_ogf_equation(recurrence, {"values": [0] * 15})
    assert [
        (t.order, _polynomial(t.coefficient)) for t in egf.differential_operator.terms
    ] == [(i, {0: Fraction(1, prime)}) for i, prime in enumerate(primes)]
    (term,) = ogf.differential_operator.terms
    assert term.order == 0
    assert _polynomial(term.coefficient) == {
        15 - i: Fraction(1, prime) for i, prime in enumerate(primes)
    }
