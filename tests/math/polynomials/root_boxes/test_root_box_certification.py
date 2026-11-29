"""Exact Krawczyk certification for square rational polynomial systems."""

from __future__ import annotations

import json
from collections.abc import Mapping
from fractions import Fraction

import pytest
import sympy
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math._root_isolation import strict_root_count
from jacobian.math.analysis.intervals import ClosedRationalInterval, RationalBox
from jacobian.math.matrices.operations import determinant_result
from jacobian.math.polynomials.maps.values import RationalPolynomialMap
from jacobian.math.polynomials.root_boxes import (
    certify_real_root_box,
    verify_real_root_box,
)
from jacobian.math.polynomials.root_boxes._models import (
    MAX_ROOT_BOX_COMPONENT_TERMS,
    MAX_ROOT_BOX_DIMENSION,
    MAX_ROOT_BOX_ENDPOINT_DIGITS,
    PolynomialSystemRootBoxRequest,
    PolynomialSystemRootBoxResult,
    RootBoxCertifiedUniqueNonsingular,
    RootBoxComponentExclusion,
    RootBoxInconclusiveKrawczykAttempt,
    RootBoxKrawczykDisjointness,
    RootBoxNoRoot,
    RootBoxSingularMidpointAttempt,
    RootBoxUnknown,
)
from jacobian.math.polynomials.root_boxes._tools import TOOLS
from jacobian.math.polynomials.values import (
    RationalPolynomial,
    RationalPolynomialTerm,
    SparseRationalPolynomial,
)


def _q(value: int | Fraction) -> CanonicalRational:
    return CanonicalRational.from_fraction(Fraction(value))


def _interval(
    lower: int | Fraction,
    upper: int | Fraction,
) -> ClosedRationalInterval:
    return ClosedRationalInterval(lower=_q(lower), upper=_q(upper))


def _box(
    variables: tuple[str, ...],
    intervals: tuple[tuple[int | Fraction, int | Fraction], ...],
) -> RationalBox:
    return RationalBox(
        variables=variables,
        intervals=tuple(_interval(lower, upper) for lower, upper in intervals),
    )


def _polynomial(
    variables: tuple[str, ...],
    terms: Mapping[tuple[int, ...], int | Fraction],
) -> RationalPolynomial:
    return RationalPolynomial(
        variables=variables,
        polynomial=SparseRationalPolynomial(
            terms=tuple(
                RationalPolynomialTerm(
                    coefficient=_q(coefficient),
                    exponents=exponents,
                )
                for exponents, coefficient in sorted(terms.items(), reverse=True)
                if coefficient
            )
        ),
    )


def _map(
    variables: tuple[str, ...],
    components: tuple[Mapping[tuple[int, ...], int | Fraction], ...],
) -> RationalPolynomialMap:
    return RationalPolynomialMap(
        input_variables=variables,
        output_polynomials=tuple(_polynomial(variables, terms) for terms in components),
    )


def _fraction(value: CanonicalRational) -> Fraction:
    return value.as_fraction()


def _matrix_product(
    left: tuple[tuple[CanonicalRational, ...], ...],
    right: tuple[tuple[CanonicalRational, ...], ...],
) -> tuple[tuple[Fraction, ...], ...]:
    return tuple(
        tuple(
            sum(
                (
                    _fraction(left[row][inner]) * _fraction(right[inner][column])
                    for inner in range(len(left))
                ),
                Fraction(0),
            )
            for column in range(len(right[0]))
        )
        for row in range(len(left))
    )


def test_verified_component_exclusions_require_native_integer_witnesses() -> None:
    result = certify_real_root_box(_map(("x",), ({(0,): 1},)), _box(("x",), ((-1, 1),)))
    assert isinstance(result.conclusion, RootBoxNoRoot)
    evidence = result.conclusion.evidence
    assert isinstance(evidence, RootBoxComponentExclusion)
    for malformed in (
        evidence.model_copy(update={"component_index": False}),
        evidence.model_copy(
            update={
                "enclosure": evidence.enclosure.model_copy(
                    update={
                        "lower": evidence.enclosure.lower.model_copy(
                            update={"num": 1.0}
                        )
                    }
                )
            }
        ),
    ):
        forged = result.model_copy(
            update={
                "conclusion": result.conclusion.model_copy(
                    update={"evidence": malformed}
                )
            }
        )
        assert not verify_real_root_box(forged)


def test_root_box_replay_requires_canonical_polynomial_terms_and_endpoints() -> None:
    system = _map(("x",), ({(1,): 1},))
    box = _box(("x",), ((-1, 1),))
    claim = certify_real_root_box(system, box)
    assert verify_real_root_box(claim)
    equation = system.output_polynomials[0]
    (term,) = equation.polynomial.terms
    (interval,) = box.intervals
    for malformed in (
        (term.model_copy(update={"exponents": (True,)}),),
        (term.model_copy(update={"exponents": (1.0,)}),),
        (term.model_copy(update={"exponents": ()}),),
        (
            term.model_copy(
                update={
                    "coefficient": term.coefficient.model_copy(update={"num": True})
                }
            ),
        ),
        (
            term.model_copy(
                update={
                    "coefficient": term.coefficient.model_copy(
                        update={"num": 2, "den": 2}
                    )
                }
            ),
        ),
        (RationalPolynomialTerm.model_construct(exponents=(1,)),),
        (term, term),
    ):
        sparse = equation.polynomial.model_copy(update={"terms": malformed})
        retained = system.model_copy(
            update={
                "output_polynomials": (
                    equation.model_copy(update={"polynomial": sparse}),
                )
            }
        )
        assert not verify_real_root_box(
            claim.model_copy(update={"polynomial_map": retained})
        )
    for forged in (
        interval.model_copy(
            update={"upper": interval.upper.model_copy(update={"den": True})}
        ),
        interval.model_copy(
            update={"upper": interval.upper.model_copy(update={"num": 1.0})}
        ),
        interval.model_copy(update={"lower": _q(2)}),
        ClosedRationalInterval.model_construct(lower=_q(-1)),
    ):
        retained_box = box.model_copy(update={"intervals": (forged,)})
        assert not verify_real_root_box(claim.model_copy(update={"box": retained_box}))
    assert not verify_real_root_box(
        claim.model_copy(
            update={"polynomial_map": RationalPolynomialMap.model_construct()}
        )
    )
    assert not verify_real_root_box(
        claim.model_copy(update={"box": RationalBox.model_construct()})
    )


def test_root_box_replay_propagates_retained_source_resource_refusals() -> None:
    from jacobian.catalog.models import OperationResourceAdmissionError
    from jacobian.math.polynomials.root_boxes._models import MAX_ROOT_BOX_TOTAL_DEGREE

    system = _map(("x",), ({(1,): 1},))
    claim = certify_real_root_box(system, _box(("x",), ((-1, 1),)))
    outside = _box(("x",), ((0, 10**MAX_ROOT_BOX_ENDPOINT_DIGITS),))
    for candidate in (
        claim.model_copy(update={"box": outside}),
        claim.model_copy(
            update={
                "polynomial_map": _map(("x",), ({(MAX_ROOT_BOX_TOTAL_DEGREE + 1,): 1},))
            }
        ),
    ):
        with pytest.raises(OperationResourceAdmissionError) as exc:
            verify_real_root_box(candidate)
        assert exc.value.errors()[0]["type"] == "polynomial.root_box_admission"


def test_square_root_two_has_exact_replayable_krawczyk_certificate() -> None:
    polynomial_map = _map(("x",), ({(2,): 1, (0,): -2},))
    box = _box(("x",), ((1, 2),))

    result = certify_real_root_box(polynomial_map, box)

    assert isinstance(result.conclusion, RootBoxCertifiedUniqueNonsingular)
    evidence = result.conclusion.evidence
    assert evidence.center.values == (_q(Fraction(3, 2)),)
    assert evidence.value_at_center == (_q(Fraction(1, 4)),)
    assert evidence.jacobian_at_center.entries == ((_q(3),),)
    assert evidence.preconditioner.entries == ((_q(Fraction(1, 3)),),)
    assert evidence.jacobian_enclosure.entries == (((_interval(2, 4)),),)
    assert evidence.krawczyk_image.intervals == (
        _interval(Fraction(5, 4), Fraction(19, 12)),
    )
    source = box.intervals[0]
    image = evidence.krawczyk_image.intervals[0]
    assert source.lower.as_fraction() < image.lower.as_fraction()
    assert image.upper.as_fraction() < source.upper.as_fraction()
    assert _matrix_product(
        evidence.preconditioner.entries,
        evidence.jacobian_at_center.entries,
    ) == ((Fraction(1),),)
    assert determinant_result(evidence.jacobian_at_center).determinant == _q(3)


def test_component_interval_exclusion_proves_no_root_on_complete_box() -> None:
    result = certify_real_root_box(
        _map(("x",), ({(2,): 1, (0,): 1},)),
        _box(("x",), ((-1, 1),)),
    )

    assert isinstance(result.conclusion, RootBoxNoRoot)
    assert isinstance(result.conclusion.evidence, RootBoxComponentExclusion)
    assert result.conclusion.evidence.component_index == 0
    assert result.conclusion.evidence.enclosure == _interval(1, 2)


def test_component_exclusion_skips_an_unneeded_expensive_system_range() -> None:
    exponent_pairs = tuple(
        (left, degree - left) for degree in range(9) for left in range(degree + 1)
    )
    small_primes = (
        2,
        3,
        5,
        7,
        11,
        13,
        17,
        19,
        23,
        29,
        31,
        37,
        41,
        43,
        47,
        53,
        59,
        61,
        67,
        71,
        73,
        79,
        83,
        89,
        97,
        101,
        103,
        107,
        109,
        113,
        127,
        131,
        137,
        139,
        149,
        151,
        157,
        163,
        167,
        173,
        179,
        181,
        191,
        193,
        197,
    )
    denominators: list[int] = []
    for prime in small_primes:
        denominator = 1
        while denominator * prime < 10**128:
            denominator *= prime
        denominators.append(denominator)
    expensive_component: dict[tuple[int, ...], int | Fraction] = {
        exponents: Fraction(1, denominator)
        for exponents, denominator in zip(
            exponent_pairs,
            denominators,
            strict=True,
        )
    }

    components: tuple[Mapping[tuple[int, ...], int | Fraction], ...] = (
        {(0, 0): 1},
        expensive_component,
    )
    result = certify_real_root_box(
        _map(("x", "y"), components),
        _box(("x", "y"), ((0, 1), (0, 1))),
    )

    assert isinstance(result.conclusion, RootBoxNoRoot)
    assert isinstance(result.conclusion.evidence, RootBoxComponentExclusion)
    assert result.conclusion.evidence.component_index == 0
    assert result.conclusion.evidence.enclosure == _interval(1, 1)


def test_disjoint_krawczyk_image_proves_no_root_when_component_range_does_not() -> None:
    result = certify_real_root_box(
        _map(("x",), ({(2,): 1, (1,): -3, (0,): 3},)),
        _box(("x",), ((2, 3),)),
    )

    assert isinstance(result.conclusion, RootBoxNoRoot)
    assert isinstance(result.conclusion.evidence, RootBoxKrawczykDisjointness)
    evidence = result.conclusion.evidence.evidence
    assert evidence.krawczyk_image.intervals == (
        _interval(Fraction(11, 8), Fraction(15, 8)),
    )
    assert evidence.krawczyk_image.intervals[0].upper.as_fraction() < 2


def test_singular_midpoint_is_an_explicit_non_conclusion() -> None:
    result = certify_real_root_box(
        _map(("x",), ({(2,): 1},)),
        _box(("x",), ((-1, 1),)),
    )

    assert isinstance(result.conclusion, RootBoxUnknown)
    assert isinstance(result.conclusion.attempt, RootBoxSingularMidpointAttempt)
    data = result.conclusion.attempt.data
    assert data.value_at_center == (_q(0),)
    assert data.jacobian_at_center.entries == ((_q(0),),)
    assert data.jacobian_enclosure.entries == (((_interval(-2, 2)),),)


def test_tiny_residual_on_positive_dimensional_locus_is_not_a_root_claim() -> None:
    epsilon = Fraction(1, 10**20)
    result = certify_real_root_box(
        _map(
            ("x", "y"),
            (
                {(1, 0): 1, (0, 1): -1},
                {(2, 0): 1, (1, 1): -2, (0, 2): 1},
            ),
        ),
        _box(("x", "y"), ((0, 2 * epsilon), (0, 4 * epsilon))),
    )

    assert isinstance(result.conclusion, RootBoxUnknown)
    assert isinstance(result.conclusion.attempt, RootBoxSingularMidpointAttempt)
    data = result.conclusion.attempt.data
    assert data.center.values == (_q(epsilon), _q(2 * epsilon))
    assert data.value_at_center == (_q(-epsilon), _q(epsilon * epsilon))
    assert determinant_result(data.jacobian_at_center).determinant == _q(0)


@pytest.mark.parametrize("endpoints", (((0, 1),), ((0, 0),)))
def test_boundary_and_point_roots_remain_unknown(
    endpoints: tuple[tuple[int, int], ...],
) -> None:
    result = certify_real_root_box(
        _map(("x",), ({(1,): 1},)),
        _box(("x",), endpoints),
    )

    assert isinstance(result.conclusion, RootBoxUnknown)
    assert isinstance(result.conclusion.attempt, RootBoxInconclusiveKrawczykAttempt)
    assert result.conclusion.attempt.evidence.krawczyk_image.intervals == (
        _interval(0, 0),
    )


def test_five_variable_tiny_box_regression_certifies_a_coupled_system() -> None:
    variables = tuple(f"x{index}" for index in range(5))
    square_terms: dict[tuple[int, ...], int] = {}
    for left in range(5):
        for right in range(left, 5):
            exponents = tuple(
                int(axis == left) + int(axis == right) for axis in range(5)
            )
            square_terms[exponents] = 1 if left == right else 2
    components = []
    for output in range(5):
        terms = dict(square_terms)
        terms[tuple(int(axis == output) for axis in range(5))] = 1
        components.append(terms)
    radius = Fraction(1, 10**55)

    result = certify_real_root_box(
        _map(variables, tuple(components)),
        _box(variables, tuple((-radius, radius) for _ in variables)),
    )

    assert isinstance(result.conclusion, RootBoxCertifiedUniqueNonsingular)
    evidence = result.conclusion.evidence
    expected_image = _interval(-50 * radius * radius, 50 * radius * radius)
    assert evidence.krawczyk_image.intervals == (expected_image,) * 5
    assert _matrix_product(
        evidence.preconditioner.entries,
        evidence.jacobian_at_center.entries,
    ) == tuple(
        tuple(Fraction(row == column) for column in range(5)) for row in range(5)
    )
    for interval in evidence.krawczyk_image.intervals:
        assert -radius < interval.lower.as_fraction()
        assert interval.upper.as_fraction() < radius


def test_five_variable_shifted_tiny_boxes_retain_shared_denominators() -> None:
    variables = tuple(f"x{index}" for index in range(5))
    scale = 10**55
    radius = Fraction(1, scale)
    roots = tuple(Fraction(scale + 2 * index + 1, scale) for index in range(5))
    components: tuple[Mapping[tuple[int, ...], int | Fraction], ...] = tuple(
        {
            tuple(int(axis == output) for axis in range(5)): 1,
            (0, 0, 0, 0, 0): -root,
        }
        for output, root in enumerate(roots)
    )

    result = certify_real_root_box(
        _map(variables, components),
        _box(
            variables,
            tuple((root - radius, root + radius) for root in roots),
        ),
    )

    assert isinstance(result.conclusion, RootBoxCertifiedUniqueNonsingular)
    evidence = result.conclusion.evidence
    assert evidence.center.values == tuple(_q(root) for root in roots)
    assert evidence.value_at_center == (_q(0),) * 5
    assert evidence.krawczyk_image.intervals == tuple(
        _interval(root, root) for root in roots
    )


def test_permuting_the_complete_axis_preserves_the_geometric_root() -> None:
    source = certify_real_root_box(
        _map(
            ("x", "y"),
            (
                {(1, 0): 1, (0, 1): 1, (0, 0): -3},
                {(1, 0): 1, (0, 1): -1, (0, 0): -1},
            ),
        ),
        _box(
            ("x", "y"),
            ((Fraction(3, 2), Fraction(5, 2)), (Fraction(1, 2), Fraction(3, 2))),
        ),
    )
    transported = certify_real_root_box(
        _map(
            ("y", "x"),
            (
                {(1, 0): 1, (0, 1): 1, (0, 0): -3},
                {(1, 0): -1, (0, 1): 1, (0, 0): -1},
            ),
        ),
        _box(
            ("y", "x"),
            ((Fraction(1, 2), Fraction(3, 2)), (Fraction(3, 2), Fraction(5, 2))),
        ),
    )

    assert isinstance(source.conclusion, RootBoxCertifiedUniqueNonsingular)
    assert isinstance(transported.conclusion, RootBoxCertifiedUniqueNonsingular)
    assert source.conclusion.evidence.krawczyk_image.intervals == (
        _interval(2, 2),
        _interval(1, 1),
    )
    assert transported.conclusion.evidence.krawczyk_image.intervals == (
        _interval(1, 1),
        _interval(2, 2),
    )


def test_non_square_system_and_mismatched_axis_are_domain_rejections() -> None:
    x = _polynomial(("x",), {(1,): 1})
    nonsquare = RationalPolynomialMap(input_variables=("x",), output_polynomials=(x, x))
    with pytest.raises(
        OperationDomainValidationError, match="requires a square system"
    ):
        certify_real_root_box(nonsquare, _box(("x",), ((-1, 1),)))

    square = RationalPolynomialMap(input_variables=("x",), output_polynomials=(x,))
    with pytest.raises(OperationDomainValidationError, match="complete ordered axis"):
        certify_real_root_box(square, _box(("y",), ((-1, 1),)))


@pytest.mark.parametrize("foreign_index", (0, 1))
def test_component_exclusion_requires_a_common_ring_for_every_equation(
    foreign_index: int,
) -> None:
    system = _map(("x", "y"), ({(0, 0): 1}, {(0, 0): 1}))
    components = list(system.output_polynomials)
    components[foreign_index] = _polynomial(("foreign",), {(1,): 1})
    malformed = system.model_copy(update={"output_polynomials": tuple(components)})
    box = _box(("x", "y"), ((-1, 1), (-1, 1)))
    with pytest.raises(OperationDomainValidationError, match="all system components"):
        certify_real_root_box(malformed, box)
    supplied = certify_real_root_box(system, box).model_copy(
        update={"polynomial_map": malformed}
    )
    assert not verify_real_root_box(supplied)


def test_dimension_and_component_term_boundaries_are_rejected() -> None:
    variables = tuple(f"x{index}" for index in range(MAX_ROOT_BOX_DIMENSION + 1))
    coordinate_components = tuple(
        {tuple(int(axis == output) for axis in range(len(variables))): 1}
        for output in range(len(variables))
    )
    with pytest.raises(OperationDomainValidationError, match="dimension 5"):
        certify_real_root_box(
            _map(variables, coordinate_components),
            _box(variables, tuple((-1, 1) for _ in variables)),
        )

    overfull = _map(
        ("x",),
        ({(degree,): 1 for degree in range(MAX_ROOT_BOX_COMPONENT_TERMS + 1)},),
    )
    with pytest.raises(
        OperationDomainValidationError,
    ) as exc_info:
        certify_real_root_box(overfull, _box(("x",), ((-1, 1),)))

    assert exc_info.value.errors()[0]["type"] == "polynomial.root_box_admission"


def test_endpoint_digit_budget_is_owned_by_operation_admission() -> None:
    endpoint = Fraction(10**MAX_ROOT_BOX_ENDPOINT_DIGITS, 1)
    system = _map(("x",), ({(1,): 1},))
    outside = _box(("x",), ((endpoint, endpoint + 1),))
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        certify_real_root_box(system, outside)
    claim = certify_real_root_box(system, _box(("x",), ((-1, 1),)))
    with pytest.raises(OperationResourceAdmissionError):
        verify_real_root_box(claim.model_copy(update={"box": outside}))

    assert exc_info.value.errors()[0]["type"] == "polynomial.root_box_admission"


def test_produced_result_round_trips_and_schema_discriminates_every_branch() -> None:
    result = certify_real_root_box(
        _map(("x",), ({(2,): 1, (0,): -2},)),
        _box(("x",), ((1, 2),)),
    )

    assert (
        PolynomialSystemRootBoxResult.model_validate_json(
            result.model_dump_json(), strict=True
        )
        == result
    )
    schema = json.dumps(PolynomialSystemRootBoxResult.model_json_schema())
    assert '"discriminator": {"mapping"' in schema
    assert '"propertyName": "status"' in schema
    assert '"propertyName": "method"' in schema
    assert '"propertyName": "kind"' in schema


def test_conclusion_union_rejects_cross_branch_field_combinations() -> None:
    certified = certify_real_root_box(
        _map(("x",), ({(2,): 1, (0,): -2},)),
        _box(("x",), ((1, 2),)),
    ).model_dump(mode="json")
    certified["conclusion"]["status"] = "UNKNOWN"
    with pytest.raises(ValidationError):
        PolynomialSystemRootBoxResult.model_validate_json(json.dumps(certified))

    unknown = certify_real_root_box(
        _map(("x",), ({(2,): 1},)),
        _box(("x",), ((-1, 1),)),
    ).model_dump(mode="json")
    unknown["conclusion"]["status"] = "CERTIFIED_UNIQUE_NONSINGULAR"
    with pytest.raises(ValidationError):
        PolynomialSystemRootBoxResult.model_validate_json(json.dumps(unknown))


def test_public_example_certifies_a_square_system() -> None:
    assert len(TOOLS) == 1
    tool = TOOLS[0]
    assert tool.operation_id == "polynomial.system.real_root_box.certify"
    assert tool.request_type is PolynomialSystemRootBoxRequest
    assert tool.result_type is PolynomialSystemRootBoxResult
    request = tool.request_type.model_validate_json(json.dumps(tool.examples[0].input))
    result = tool.run(request)
    assert isinstance(result.conclusion, RootBoxCertifiedUniqueNonsingular)
    assert result == certify_real_root_box(request.polynomial_map, request.box)


def _sympy_univariate(coefficients: tuple[int, ...]) -> sympy.Poly:
    variable = sympy.Symbol("x")
    return sympy.Poly.from_list(list(coefficients), gens=variable, domain=sympy.ZZ)


def test_opposite_sign_sibling_boxes_each_isolate_exactly_one_root() -> None:
    polynomial_map = _map(("x",), ({(2,): 1, (0,): -2},))
    positive_box = _box(("x",), ((1, 2),))
    negative_box = _box(("x",), ((-2, -1),))

    positive = certify_real_root_box(polynomial_map, positive_box)
    negative = certify_real_root_box(polynomial_map, negative_box)

    assert isinstance(positive.conclusion, RootBoxCertifiedUniqueNonsingular)
    assert isinstance(negative.conclusion, RootBoxCertifiedUniqueNonsingular)
    polynomial = _sympy_univariate((1, 0, -2))
    assert strict_root_count(polynomial, sympy.Rational(1), sympy.Rational(2)) == 1
    assert strict_root_count(polynomial, sympy.Rational(-2), sympy.Rational(-1)) == 1
    assert (
        negative_box.intervals[0].upper.as_fraction()
        < positive_box.intervals[0].lower.as_fraction()
    )


def test_repeated_root_box_stays_unknown_despite_a_strict_unit_count() -> None:
    result = certify_real_root_box(
        _map(("x",), ({(2,): 1},)),
        _box(("x",), ((-1, 1),)),
    )

    assert isinstance(result.conclusion, RootBoxUnknown)
    assert (
        strict_root_count(
            _sympy_univariate((1, 0, 0)), sympy.Rational(-1), sympy.Rational(1)
        )
        == 1
    )


def test_forged_certified_conclusion_with_a_foreign_axis_is_rejected() -> None:
    result = certify_real_root_box(
        _map(("x",), ({(2,): 1, (0,): -2},)),
        _box(("x",), ((1, 2),)),
    )

    assert isinstance(result.conclusion, RootBoxCertifiedUniqueNonsingular)
    forged = result.model_dump(mode="json")
    forged["conclusion"]["evidence"]["krawczyk_image"]["variables"] = ["y"]
    with pytest.raises(ValidationError):
        PolynomialSystemRootBoxResult.model_validate_json(json.dumps(forged))


@pytest.mark.parametrize("order", (1, 3, MAX_ROOT_BOX_DIMENSION))
@pytest.mark.parametrize("slope", (-(10**127), 3, 10**127))
def test_separable_quadratics_bind_exact_root_box_evidence(
    order: int, slope: int
) -> None:
    # F_i=x_i(x_i+s) has exactly the simple zero 0 in [-1,1]^n.
    # The midpoint inverse is I/s, so its Krawczyk image has radius 2/|s|.
    variables = tuple(f"x{i}" for i in range(order))
    system = _map(
        variables,
        tuple(
            {
                tuple(degree * int(i == j) for j in range(order)): coefficient
                for degree, coefficient in ((2, 1), (1, slope))
            }
            for i in range(order)
        ),
    )
    box = _box(variables, ((-1, 1),) * order)
    result = certify_real_root_box(system, box)
    assert isinstance(result.conclusion, RootBoxCertifiedUniqueNonsingular)
    radius = Fraction(2, abs(slope))
    assert (
        result.conclusion.evidence.krawczyk_image.intervals
        == (_interval(-radius, radius),) * order
    )
    wire = json.loads(result.model_dump_json())
    assert verify_real_root_box(
        PolynomialSystemRootBoxResult.model_validate_json(json.dumps(wire), strict=True)
    )
    wire["conclusion"]["evidence"]["preconditioner"]["entries"][0][0] = {
        "num": "0",
        "den": "1",
    }
    forged = PolynomialSystemRootBoxResult.model_validate_json(
        json.dumps(wire), strict=True
    )
    assert not verify_real_root_box(forged)
