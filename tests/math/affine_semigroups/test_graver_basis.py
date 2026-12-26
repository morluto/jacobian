from collections.abc import Iterable
from itertools import product

import pytest

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.affine_semigroups import graver as graver_module
from jacobian.math.affine_semigroups.graver import graver_basis, markov_basis
from jacobian.math.matrices.values import IntegerMatrix


def _matrix(entries: Iterable[int]) -> IntegerMatrix:
    return IntegerMatrix.model_validate({"entries": [list(entries)]})


def test_known_partition_identity_graver_basis() -> None:
    result = graver_basis(_matrix((1, 2, 3)))
    assert result.vectors == (
        (0, 3, -2),
        (1, -2, 1),
        (1, 1, -1),
        (2, -1, 0),
        (3, 0, -1),
    )
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_zero_and_unit_coefficients_have_complete_moves() -> None:
    assert graver_basis(_matrix((0, 0, 1))).vectors == (
        (0, 1, 0),
        (1, 0, 0),
    )
    assert graver_basis(_matrix((1, 1, 1))).vectors == (
        (0, 1, -1),
        (1, -1, 0),
        (1, 0, -1),
    )


def test_basis_is_covariant_under_row_sign_and_scale() -> None:
    expected = graver_basis(_matrix((2, -3, 5))).vectors
    assert graver_basis(_matrix((-2, 3, -5))).vectors == expected
    assert graver_basis(_matrix((4, -6, 10))).vectors == expected


def test_small_matrices_against_independent_finite_conformal_check() -> None:
    for entries in product((-1, 0, 1), repeat=3):
        actual = graver_basis(_matrix(entries)).vectors
        # A zero column contributes a unit. In a longer minimal relation
        # one signed +1 must cancel one signed -1, exhausting its support.
        expected = []
        for i, a in enumerate(entries):
            if not a:
                expected.append(tuple(int(k == i) for k in range(3)))
                continue
            for j in range(i + 1, 3):
                if entries[j]:
                    vector = [0, 0, 0]
                    vector[i], vector[j] = 1, -a * entries[j]
                    expected.append(tuple(vector))
        assert actual == tuple(sorted(expected))


def test_exact_work_envelope_rejects_before_enumeration() -> None:
    # The kernel-aware presolve charges the same work envelope before any
    # candidate pair is enumerated, so it is the boundary that rejects.
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        graver_basis(_matrix((100, 99, 98, 97, 96)))
    assert exc_info.value.errors()[0]["type"] == "affine_semigroup.graver_work"


def test_rank_one_integer_kernel_gives_complete_graver_basis_for_multirow_matrix() -> (
    None
):
    configuration = IntegerMatrix.model_validate({"entries": [[1, 1, 1], [0, 1, 2]]})
    result = graver_basis(configuration)
    assert result.vectors == ((1, -2, 1),)
    # The second equation gives y=-2z and the first then forces x=z.
    assert result.configuration == configuration
    assert markov_basis(configuration).moves == result.vectors


def test_full_column_rank_configuration_has_empty_graver_basis() -> None:
    configuration = IntegerMatrix.model_validate(
        {"entries": [[1, 0, 2], [0, 1, 3], [1, 1, 0]]}
    )
    assert graver_basis(configuration).vectors == ()


def test_multirow_kernel_with_nullity_above_one_is_rejected_without_search() -> None:
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        graver_basis(
            IntegerMatrix.model_validate({"entries": [[1, 0, 1, 0], [0, 1, 0, 1]]})
        )
    assert exc_info.value.errors()[0]["type"] == "affine_semigroup.graver_nullity"


def test_forged_native_matrix_is_refused_before_enumeration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("enumeration ran before configuration admission")

    monkeypatch.setattr(graver_module, "_enumerate_graver_vectors", fail_if_called)
    forged = IntegerMatrix.model_construct(
        domain="ZZ", row_count=1, column_count=2, entries=((1,),)
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        graver_basis(forged)
    assert exc_info.value.errors()[0]["type"] == "affine_semigroup.graver_configuration"
    with pytest.raises(OperationDomainValidationError) as exc_info:
        markov_basis(forged)
    assert exc_info.value.errors()[0]["type"] == "affine_semigroup.graver_configuration"
