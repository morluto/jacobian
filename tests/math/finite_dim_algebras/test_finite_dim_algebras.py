"""Tests for finite-dimensional algebra operations."""

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.finite_dim_algebras import center_basis, verify_center
from jacobian.math.finite_dim_algebras._models import (
    MAX_COMMUTATOR_ELIMINATION_WORK,
    MAX_DIM,
    MAX_REQUEST_ENCODING_DIM,
    MAX_STRUCTURE_CONSTANT_ENTRIES,
    CenterRequest,
    CenterResult,
    StructureConstants,
    commutator_elimination_work,
)
from jacobian.math.finite_dim_algebras._tools import TOOLS, compute_center


def test_catalog_contains_only_audited_operations() -> None:
    assert {tool.operation_id for tool in TOOLS} == {
        "algebra.center.compute",
    }


def _structure(
    n: int, q: int, mult: tuple[tuple[tuple[int, ...], ...], ...]
) -> StructureConstants:
    return StructureConstants(dimension=n, field_order=q, multiplication=mult)


def _left_zero_algebra(dimension: int, field_order: int) -> StructureConstants:
    """Associative left-zero algebra: ``e_i * e_j = e_i``.

    The commutator matrix has full column rank ``n`` for ``n > 1``, so the
    center is trivial and FLINT must eliminate a rank-``n`` system.
    """

    one_hots = tuple(
        tuple(int(index == axis) for index in range(dimension))
        for axis in range(dimension)
    )
    multiplication = tuple((one_hots[axis],) * dimension for axis in range(dimension))
    return StructureConstants(
        dimension=dimension,
        field_order=field_order,
        multiplication=multiplication,
    )


# --- Known-answer algebras over F_2 ----------------------------------------

# Zero algebra of dimension 2: every product is zero.  The algebra is
# commutative, so the center is the whole 2-dimensional space.
ZERO_ALG_2 = _structure(2, 2, (((0, 0), (0, 0)), ((0, 0), (0, 0))))

# The field F_2 itself, as a 1-dimensional algebra: e_0 * e_0 = e_0.
FIELD_F2 = _structure(1, 2, (((1,),),))

# A non-commutative 2-dimensional algebra with trivial center.
# Basis {e_0, e_1} over F_2 with:
#   e_0 * e_0 = e_0, e_0 * e_1 = e_1, e_1 * e_0 = 0, e_1 * e_1 = 0
# e_0 is a left identity but not a right identity, so the only element
# commuting with both basis vectors is 0.
NONCOMM_ALG_2 = _structure(
    2,
    2,
    (
        ((1, 0), (0, 1)),
        ((0, 0), (0, 0)),
    ),
)

# M_2(F_2), the full 2x2 matrix algebra over F_2, with basis
# {E_11, E_12, E_21, E_22}.  Its center is the scalar matrices, i.e.
# span{I_2} (dimension 1).
M2_F2 = _structure(
    4,
    2,
    (
        ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
        ((0, 0, 0, 0), (0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0)),
        ((0, 0, 0, 0), (0, 0, 0, 1), (0, 0, 0, 0), (0, 0, 1, 0)),
        ((0, 0, 0, 0), (0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)),
    ),
)


@pytest.mark.parametrize(
    ("algebra", "basis"),
    [
        (ZERO_ALG_2, ((1, 0), (0, 1))),
        (FIELD_F2, ((1,),)),
        (NONCOMM_ALG_2, ()),
        (M2_F2, ((1, 0, 0, 1),)),
        (_structure(1, 251, (((1,),),)), ((1,),)),
    ],
    ids=["zero", "field", "trivial", "scalars", "largest-prime"],
)
def test_known_centers_retain_source_and_axes(
    algebra: StructureConstants, basis: tuple[tuple[int, ...], ...]
) -> None:
    claim = TOOLS[0].run(CenterRequest(algebra=algebra))
    assert isinstance(claim, CenterResult)
    decoded = CenterResult.model_validate_json(claim.model_dump_json())
    assert decoded == claim
    assert decoded.algebra == algebra
    assert decoded.basis_matrix.columns == decoded.dimension == algebra.dimension
    assert decoded.center_dimension == len(basis)
    assert decoded.center_basis == basis
    assert verify_center(decoded)
    if algebra == ZERO_ALG_2:
        assert center_basis(algebra) == basis


@pytest.mark.parametrize("entries", [[[0, 0, 0, 0]], [[1, 0, 0, 0]]])
def test_serialized_center_rejects_zero_or_noncentral_basis(
    entries: list[list[int]],
) -> None:
    payload = compute_center(CenterRequest(algebra=M2_F2)).model_dump(mode="json")
    payload["basis_matrix"]["entries"] = entries
    assert not verify_center(CenterResult.model_validate(payload))


def test_serialized_center_checks_independence_but_allows_another_basis() -> None:
    payload = compute_center(CenterRequest(algebra=ZERO_ALG_2)).model_dump(mode="json")
    payload["basis_matrix"]["entries"] = [[1, 1], [0, 1]]
    assert verify_center(CenterResult.model_validate(payload))
    payload["basis_matrix"]["entries"] = [[1, 1]]
    assert not verify_center(CenterResult.model_validate(payload))
    payload["basis_matrix"]["entries"] = [[1, 1], [1, 1]]
    assert not verify_center(CenterResult.model_validate(payload))


@pytest.mark.parametrize("n,q", [(6, 5), (129, 251)])
def test_zero_algebra_center_is_the_full_space(n: int, q: int) -> None:
    struct = _structure(n, q, (((0,) * n,) * n,) * n)
    result = compute_center(CenterRequest(algebra=struct))
    assert result.dimension == result.center_dimension == n
    assert result.center_basis == tuple(
        tuple(int(row == column) for row in range(n)) for column in range(n)
    )


def test_dimension_limit_is_derived_from_elimination_work_and_encoding() -> None:
    """Published dimension is the encoding cap cut by n^4 nullspace work."""

    assert commutator_elimination_work(MAX_DIM) == MAX_DIM**4
    assert commutator_elimination_work(MAX_DIM) <= MAX_COMMUTATOR_ELIMINATION_WORK
    assert MAX_DIM <= MAX_REQUEST_ENCODING_DIM
    assert (
        MAX_DIM == MAX_REQUEST_ENCODING_DIM
        or (MAX_DIM + 1) ** 4 > MAX_COMMUTATOR_ELIMINATION_WORK
    )
    assert MAX_DIM**3 == MAX_STRUCTURE_CONSTANT_ENTRIES


def test_published_dimension_matches_structural_tensor_bound() -> None:
    n = MAX_DIM
    residue = 250
    inner = [residue] * n
    row = [inner] * n
    payload = {
        "algebra": {
            "dimension": n,
            "field_order": 251,
            "multiplication": [row] * n,
        }
    }
    parsed = CenterRequest.model_validate(payload)
    assert parsed.algebra.dimension == n
    schema = StructureConstants.model_json_schema()
    assert schema["properties"]["dimension"]["maximum"] == n

    oversized_inner = [residue] * (n + 1)
    oversized_row = [oversized_inner] * (n + 1)
    oversized = {
        "algebra": {
            "dimension": n + 1,
            "field_order": 251,
            "multiplication": [oversized_row] * (n + 1),
        }
    }
    with pytest.raises(ValidationError) as caught:
        CenterRequest.model_validate(oversized)
    assert any(
        e["loc"] == ("algebra", "dimension") and e["type"] == "less_than_equal"
        for e in caught.value.errors(include_input=False)
    )


def test_structure_constants_reject_empty_tensor() -> None:
    with pytest.raises(ValidationError) as caught:
        StructureConstants(dimension=1, field_order=251, multiplication=())
    assert caught.value.errors()[0]["loc"] == ("multiplication",)


@pytest.mark.parametrize("dimension", [3, MAX_DIM])
def test_full_rank_commutator_has_trivial_center(dimension: int) -> None:
    result = compute_center(CenterRequest(algebra=_left_zero_algebra(dimension, 2)))
    assert result.dimension == dimension
    assert result.center_dimension == 0
    assert result.center_basis == ()


# --- Model validation -----------------------------------------------------


def test_structure_constants_reject_2d_shape() -> None:
    with pytest.raises(ValueError):
        StructureConstants.model_validate(
            {"dimension": 2, "field_order": 2, "multiplication": ((0, 0), (0, 0))}
        )


def test_structure_constants_reject_non_residue() -> None:
    with pytest.raises(ValueError):
        StructureConstants(
            dimension=1,
            field_order=2,
            multiplication=(((2,),),),
        )


def test_structure_constants_reject_non_prime_field() -> None:
    algebra = StructureConstants(
        dimension=1,
        field_order=4,
        multiplication=(((0,),),),
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        center_basis(algebra)
    assert (
        exc_info.value.errors()[0]["type"] == "finite_dim_algebra.field_order_not_prime"
    )
