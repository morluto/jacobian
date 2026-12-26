"""Bounded exact membership for homogeneous free-algebra ideals."""

from __future__ import annotations

import pytest
from tests.math.free_algebras._polynomials import polynomial as _poly

from jacobian.canonical import encode_strict_json
from jacobian.catalog.models import (
    OperationDomainValidationError,
)
from jacobian.math.free_algebras import operations
from jacobian.math.free_algebras._models import (
    FreeAlgebraIdeal,
    FreeAlgebraIdealMembershipRequest,
    FreeAlgebraPolynomial,
)
from jacobian.math.free_algebras._tools import TOOLS
from jacobian.math.free_algebras.operations import add, ideal_membership

OPERATION_ID = "free_algebra.two_sided_ideal.membership.decide"


def _commutator_ideal() -> tuple[FreeAlgebraIdeal, FreeAlgebraPolynomial]:
    alphabet = ("x", "y")
    relation = _poly(alphabet, {("x", "y"): 1, ("y", "x"): -1})
    return (
        FreeAlgebraIdeal(alphabet=alphabet, generators=(relation,), side="two-sided"),
        relation,
    )


def test_membership_and_nonmembership_have_exact_reduced_forms() -> None:
    ideal, relation = _commutator_ideal()
    member = ideal_membership(ideal, relation)
    nonmember_polynomial = _poly(("x", "y"), {("x", "y"): 1, ("y", "x"): 1})
    nonmember = ideal_membership(ideal, nonmember_polynomial)

    assert member.status == "MEMBER"
    assert member.completion_degree == 2
    assert member.normal_form is not None and member.normal_form.terms == ()
    assert nonmember.status == "NOT_MEMBER"
    assert nonmember.completion_degree == 2
    assert nonmember.normal_form == _poly(ideal.alphabet, {("x", "y"): 2})
    operation = next(tool for tool in TOOLS if tool.operation_id == OPERATION_ID)
    assert operation.request_type is FreeAlgebraIdealMembershipRequest
    request = operation.request_type.model_validate_json(
        encode_strict_json(operation.examples[0].input), strict=True
    )
    assert operation.run(request) == member
    assert type(member).model_validate_json(member.model_dump_json()) == member


def test_membership_handles_context_multiples_and_mixed_degree_candidates() -> None:
    ideal, relation = _commutator_ideal()
    x_relation = _poly(("x", "y"), {("x", "x", "y"): 1, ("x", "y", "x"): -1})
    mixed = _poly(("x", "y"), {("x",): 1, ("y",): -1})

    context_result = ideal_membership(ideal, x_relation)
    mixed_result = ideal_membership(ideal, add(relation, mixed))

    assert context_result.status == "MEMBER"
    assert mixed_result.status == "NOT_MEMBER"
    assert mixed_result.normal_form == mixed


def test_nonhomogeneous_generators_are_rejected() -> None:
    alphabet = ("x", "y")
    nonhomogeneous = _poly(alphabet, {("x", "y"): 1, ("x",): -1})
    ideal = FreeAlgebraIdeal(
        alphabet=alphabet, generators=(nonhomogeneous,), side="two-sided"
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        ideal_membership(ideal, _poly(alphabet, {("x",): 1}))
    assert (
        exc_info.value.errors()[0]["type"]
        == "free_algebra.membership_requires_homogeneous_generators"
    )


def test_resource_incompletion_returns_unknown_without_a_conclusion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ideal, relation = _commutator_ideal()

    monkeypatch.setattr(operations, "MAX_FREE_ALGEBRA_GS_PAIR_CHECKS", 0)
    result = ideal_membership(ideal, relation)

    assert result.status == "UNKNOWN"
    assert result.normal_form is None
    assert result.completion_degree is None
