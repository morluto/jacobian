"""Canonical finite-Abelian subset value tests."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from tests.error_assertions import error_code

from jacobian._models import StrictModel
from jacobian.math.groups.finite_abelian import (
    MAX_FINITE_GROUP_COORDINATE,
    MAX_SPECTRAL_SET_SIZE,
    FiniteAbelianProductGroup,
    FiniteAbelianSpectralPairSource,
    FiniteAbelianSubset,
)


class _SubsetEnvelope(StrictModel):
    subset: FiniteAbelianSubset


def _group(*moduli: int) -> FiniteAbelianProductGroup:
    return FiniteAbelianProductGroup(moduli=moduli)


def test_subset_reduces_coordinates_and_orders_rows_lexicographically() -> None:
    subset = FiniteAbelianSubset(
        group=_group(2, 3),
        elements=((3, -1), (0, 2)),
    )

    assert subset.elements == ((0, 2), (1, 2))


def test_equal_sets_compare_and_serialize_identically() -> None:
    left = FiniteAbelianSubset(
        group=_group(2, 3),
        elements=((3, -1), (0, 2)),
    )
    right = FiniteAbelianSubset(
        group=_group(2, 3),
        elements=((0, 5), (-1, 2)),
    )

    assert left == right
    assert left.model_dump_json() == right.model_dump_json()


def test_subset_rejects_duplicates_after_reduction() -> None:
    with pytest.raises(ValidationError) as exc_info:
        FiniteAbelianSubset(
            group=_group(2, 3),
            elements=((0, 2), (2, 2)),
        )
    assert error_code(exc_info.value) == "finite_abelian_group.subset_duplicate_row"


@pytest.mark.parametrize("row", [(0,), (0, 1, 2)])
def test_subset_rejects_rows_that_do_not_match_group_rank(
    row: tuple[int, ...],
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        FiniteAbelianSubset(group=_group(2, 3), elements=(row,))
    assert error_code(exc_info.value) == "finite_abelian_group.subset_row_rank"


def test_empty_and_rank_zero_subsets_are_canonical() -> None:
    group = _group()

    assert FiniteAbelianSubset(group=group, elements=()).elements == ()
    assert FiniteAbelianSubset(group=group, elements=((),)).elements == ((),)
    with pytest.raises(ValidationError) as exc_info:
        FiniteAbelianSubset(group=group, elements=((), ()))
    assert error_code(exc_info.value) == "finite_abelian_group.subset_duplicate_row"


def test_empty_subset_strict_json_round_trip() -> None:
    subset = FiniteAbelianSubset(group=_group(2, 3), elements=())

    assert (
        FiniteAbelianSubset.model_validate_json(
            subset.model_dump_json(),
            strict=True,
        )
        == subset
    )


def test_subset_requires_elements() -> None:
    with pytest.raises(ValidationError) as exc_info:
        FiniteAbelianSubset.model_validate({"group": _group(2).model_dump()})

    assert error_code(exc_info.value) == "missing"


def test_strict_json_round_trip_composes_with_spectral_source() -> None:
    subset = FiniteAbelianSubset(
        group=_group(2, 3),
        elements=((3, -1), (0, 2)),
    )

    decoded = FiniteAbelianSubset.model_validate_json(
        subset.model_dump_json(), strict=True
    )
    source = FiniteAbelianSpectralPairSource(
        group=decoded.group,
        points=decoded.elements,
        frequencies=((0, 0),),
    )

    assert decoded == subset
    assert source.point_subset == decoded
    assert source.frequency_subset == FiniteAbelianSubset(
        group=decoded.group,
        elements=((0, 0),),
    )
    assert "point_subset" not in source.model_dump()
    assert "frequency_subset" not in source.model_dump()


def test_subset_representation_bounds_are_enforced() -> None:
    with pytest.raises(ValidationError):
        FiniteAbelianSubset(
            group=_group(2),
            elements=((MAX_FINITE_GROUP_COORDINATE + 1,),),
        )


def test_subset_has_no_spectral_source_row_cap() -> None:
    elements = tuple((value,) for value in range(MAX_SPECTRAL_SET_SIZE + 1))

    subset = FiniteAbelianSubset(
        group=_group(MAX_SPECTRAL_SET_SIZE + 2),
        elements=elements,
    )

    assert subset.elements == elements


def test_nested_subset_instances_are_revalidated() -> None:
    forged = FiniteAbelianSubset.model_construct(
        group=_group(2),
        elements=((0,), (2,)),
    )

    with pytest.raises(ValidationError) as exc_info:
        _SubsetEnvelope(subset=forged)
    assert error_code(exc_info.value) == "finite_abelian_group.subset_duplicate_row"


@pytest.mark.parametrize("moduli", [(1,), (0,), (2, 0)])
def test_subset_revalidates_a_forged_parent_group(moduli: tuple[int, ...]) -> None:
    forged = FiniteAbelianProductGroup(moduli=(2,) * len(moduli)).model_copy(
        update={"moduli": moduli}
    )

    with pytest.raises(ValidationError) as exc_info:
        FiniteAbelianSubset(group=forged, elements=((0,) * len(moduli),))
    assert error_code(exc_info.value) == "finite_abelian_group.modulus_range"


def test_subset_revalidates_a_non_integer_parent_modulus() -> None:
    forged = FiniteAbelianProductGroup(moduli=(3,)).model_copy(
        update={"moduli": (2.5,)}
    )

    with pytest.raises(ValidationError) as exc_info:
        FiniteAbelianSubset(group=forged, elements=((3,),))
    assert error_code(exc_info.value) == "int_type"
