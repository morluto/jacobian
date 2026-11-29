"""Defining identities for bounded ideal-membership certificates."""

from __future__ import annotations

import json
from itertools import islice, product

import pytest
import sympy
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.polynomials._conversions import rational_polynomial_to_sympy
from jacobian.math.polynomials.ideals._models import (
    MAX_CERTIFICATE_INPUT_TERMS,
    MAX_INPUT_EXPONENT,
    IdealMembershipCertificateRequest,
    IdealMembershipCertificateResult,
)
from jacobian.math.polynomials.ideals.operations import (
    ideal_membership_certificate,
    verify_ideal_membership_certificate,
)
from jacobian.math.polynomials.values import (
    RationalPolynomial,
    RationalPolynomialIdeal,
    RationalPolynomialTerm,
    SparseRationalPolynomial,
)


def _polynomial(
    variables: tuple[str, ...], terms: tuple[tuple[int, tuple[int, ...]], ...]
) -> RationalPolynomial:
    return RationalPolynomial(
        variables=variables,
        polynomial=SparseRationalPolynomial(
            terms=tuple(
                RationalPolynomialTerm(
                    coefficient=CanonicalRational(num=coefficient, den=1),
                    exponents=exponents,
                )
                for coefficient, exponents in terms
            )
        ),
    )


def _request(
    generators: tuple[RationalPolynomial, ...],
    target: RationalPolynomial,
    degree: int,
) -> IdealMembershipCertificateRequest:
    return IdealMembershipCertificateRequest(
        ideal=RationalPolynomialIdeal(
            variables=target.variables, generators=generators
        ),
        polynomial=target,
        cofactor_degree_bound=degree,
    )


def test_certificate_reconstructs_the_source_generator_identity() -> None:
    variables = ("x", "y")
    request = _request(
        (
            _polynomial(variables, ((1, (1, 0)), (-1, (0, 1)))),
            _polynomial(variables, ((1, (1, 0)), (1, (0, 1)))),
        ),
        _polynomial(variables, ((1, (2, 0)), (-1, (0, 2)))),
        1,
    )

    result = ideal_membership_certificate(
        request.ideal, request.polynomial, request.cofactor_degree_bound
    )

    assert result.status == "CERTIFICATE"
    assert result.multiplier is not None
    assert result.cofactors is not None
    reconstructed = sum(
        rational_polynomial_to_sympy(cofactor).as_expr()
        * rational_polynomial_to_sympy(generator).as_expr()
        for cofactor, generator in zip(
            result.cofactors, request.ideal.generators, strict=True
        )
    )
    target = rational_polynomial_to_sympy(request.polynomial).as_expr()
    assert sympy.expand(reconstructed - int(result.multiplier) * target) == 0


def test_certificate_clears_rational_cofactor_denominators_primitively() -> None:
    variables = ("x",)
    request = _request(
        (_polynomial(variables, ((2, (1,)),)),),
        _polynomial(variables, ((1, (1,)),)),
        0,
    )

    result = ideal_membership_certificate(
        request.ideal, request.polynomial, request.cofactor_degree_bound
    )

    assert result.status == "CERTIFICATE"
    assert result.multiplier == 2
    assert result.cofactors is not None
    assert result.cofactors[0] == _polynomial(variables, ((1, (0,)),))


def test_negative_result_is_limited_to_the_declared_cofactor_degree() -> None:
    variables = ("x",)
    request = _request(
        (_polynomial(variables, ((1, (2,)),)),),
        _polynomial(variables, ((1, (1,)),)),
        3,
    )

    result = ideal_membership_certificate(
        request.ideal, request.polynomial, request.cofactor_degree_bound
    )

    assert result.status == "NO_CERTIFICATE_WITHIN_BOUND"
    assert result.multiplier is None
    assert result.cofactors is None
    assert (
        IdealMembershipCertificateResult.model_validate_json(result.model_dump_json())
        == result
    )

    assert verify_ideal_membership_certificate(result)
    for field, native, wire in (("multiplier", 1, "1"), ("cofactors", (), [])):
        assert not verify_ideal_membership_certificate(
            result.model_copy(update={field: native})
        )
        forged = {**result.model_dump(mode="json"), field: wire}
        with pytest.raises(ValidationError, match="carries no certificate fields"):
            IdealMembershipCertificateResult.model_validate_json(
                json.dumps(forged), strict=True
            )


def test_certificate_search_rejects_expansion_before_enumeration() -> None:
    variables = tuple(f"x{index}" for index in range(8))
    zero = _polynomial(variables, ())
    request = _request((zero,), _polynomial(variables, ((1, (0,) * 8),)), 16)

    with pytest.raises(OperationDomainValidationError) as exc_info:
        ideal_membership_certificate(
            request.ideal, request.polynomial, request.cofactor_degree_bound
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "polynomial.ideal_certificate.work_budget_exceeded"
    )


def test_certificate_schema_publishes_its_narrow_source_bounds() -> None:
    properties = IdealMembershipCertificateRequest.model_json_schema()["properties"]

    assert (
        f"{MAX_CERTIFICATE_INPUT_TERMS} aggregate source terms"
        in properties["ideal"]["description"]
    )
    assert (
        f"exponents are at most {MAX_INPUT_EXPONENT}"
        in properties["ideal"]["description"]
    )
    assert (
        f"at most {MAX_CERTIFICATE_INPUT_TERMS} terms"
        in properties["polynomial"]["description"]
    )
    assert (
        f"exponents at most {MAX_INPUT_EXPONENT}"
        in properties["polynomial"]["description"]
    )


def test_generated_linear_work_is_rejected_at_the_certificate_boundary() -> None:
    variables = ("x", "y")
    dense_generator = _polynomial(
        variables,
        tuple(
            sorted(
                ((1, (x, y)) for x in range(21) for y in range(21) if (x + y) % 2 == 0),
                key=lambda term: term[1],
                reverse=True,
            )
        ),
    )
    zero = _polynomial(variables, ())
    request = _request(
        (dense_generator, zero, zero, zero, zero, zero, zero),
        _polynomial(variables, ((1, (0, 0)),)),
        15,
    )

    with pytest.raises(OperationResourceAdmissionError) as error:
        ideal_membership_certificate(
            request.ideal, request.polynomial, request.cofactor_degree_bound
        )

    assert error.value.errors()[0]["loc"] == ("cofactor_degree_bound",)
    assert "linear" in error.value.errors()[0]["type"]


@pytest.mark.parametrize("reverse", [False, True])
def test_verifier_charges_corresponding_generator_and_cofactor_terms(
    reverse: bool,
) -> None:
    variables = ("x", "y")

    def poly(keys: tuple[tuple[int, ...], ...], coefficient: int) -> RationalPolynomial:
        return _polynomial(
            variables, tuple((coefficient, key) for key in sorted(keys, reverse=True))
        )

    dense = tuple(islice(product(range(21), repeat=2), 300))
    support = tuple(e for e in product(range(11), repeat=2) if sum(e) <= 10)
    unit = ((0, 0),)
    zero = poly((), 0)

    def claim(
        pairs: tuple[tuple[RationalPolynomial, RationalPolynomial], ...],
    ) -> IdealMembershipCertificateResult:
        ordered = pairs[::-1] if reverse else pairs
        return IdealMembershipCertificateResult(
            ideal=RationalPolynomialIdeal(
                variables=variables, generators=tuple(g for g, c in ordered)
            ),
            polynomial=zero,
            cofactor_degree_bound=10,
            status="CERTIFICATE",
            multiplier=1,
            cofactors=tuple(c for g, c in ordered),
        )

    # C - C + G * 0 = 0; dropping any monomial of the second C breaks equality.
    for weight in (1, 10**128):
        c = poly(support, weight)
        for same in (True, False):
            second = c if same else poly(support[:-1], weight)
            certificate = claim(
                ((poly(unit, 1), c), (poly(unit, -1), second), (poly(dense, 1), zero))
            )
            assert verify_ideal_membership_certificate(certificate) is same

    # This true identity has 2 * 250 * 66 paired monomial products.
    c = poly(support, 1)
    over_budget = claim(((poly(dense[:250], 1), c), (poly(dense[:250], -1), c)))
    with pytest.raises(OperationResourceAdmissionError) as error:
        verify_ideal_membership_certificate(over_budget)
    assert (
        error.value.errors()[0]["type"]
        == "polynomial.ideal_certificate.verification_work_exceeded"
    )

    wide = poly(support, 10**128)
    over_height = claim(((poly(dense[:240], 1), wide), (poly(dense[:240], -1), wide)))
    with pytest.raises(OperationResourceAdmissionError) as error:
        verify_ideal_membership_certificate(over_height)
    assert (
        error.value.errors()[0]["type"]
        == "polynomial.ideal_certificate.cofactor_budget_exceeded"
    )


def test_membership_verifier_propagates_source_resource_admission() -> None:
    result = ideal_membership_certificate(
        _request(
            (_polynomial(("x",), ((1, (1,)),)),), _polynomial(("x",), ()), 0
        ).ideal,
        _polynomial(("x",), ()),
        0,
    )
    variables = tuple(f"x{index}" for index in range(8))
    zero = _polynomial(variables, ())
    oversized_ideal = RationalPolynomialIdeal(variables=variables, generators=(zero,))
    claim = result.model_copy(
        update={
            "ideal": oversized_ideal,
            "polynomial": _polynomial(variables, ((1, (0,) * 8),)),
            "cofactor_degree_bound": 16,
        }
    )

    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        verify_ideal_membership_certificate(claim)
    assert (
        exc_info.value.errors()[0]["type"]
        == "polynomial.ideal_certificate.work_budget_exceeded"
    )


@pytest.mark.parametrize("zero", [True, False])
def test_immediate_certificate_precedes_full_cofactor_search(zero: bool) -> None:
    variables = tuple("abcdefgh")
    generator = _polynomial(variables, ((1, (0,) * 8),))
    target = _polynomial(variables, ()) if zero else generator
    request = _request((generator,), target, 16)
    result = ideal_membership_certificate(request.ideal, target, 16)
    assert result.status == "CERTIFICATE" and result.multiplier == 1
    assert result.cofactor_degree_bound == 16
    assert result.cofactors is not None
    assert result.cofactors[0] == target
    assert verify_ideal_membership_certificate(result)


@pytest.mark.parametrize(
    "mutation",
    (
        {"multiplier": 0},
        {"multiplier": -1},
        {"multiplier": True},
        {"multiplier": 1.0},
        {"status": "OTHER"},
    ),
)
def test_certificate_verification_requires_a_positive_exact_multiplier_and_known_status(
    mutation: dict[str, object],
) -> None:
    variables = ("x",)
    generator = _polynomial(variables, ((1, (1,)),))
    zero = _polynomial(variables, ())
    result = ideal_membership_certificate(
        _request((generator,), zero, 0).ideal, zero, 0
    )
    assert verify_ideal_membership_certificate(result)
    if mutation.get("multiplier") == 0:
        # A zero multiplier purported to prove 1 belongs to (x).
        mutation = {**mutation, "polynomial": _polynomial(variables, ((1, (0,)),))}
    assert not verify_ideal_membership_certificate(result.model_copy(update=mutation))
