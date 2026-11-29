"""Tests for complete modular subset-sum profiles."""

from __future__ import annotations

import json
from copy import deepcopy
from itertools import product

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.combinatorics.additive import (
    IndexedIntegerSequence,
    IndexSubset,
)
from jacobian.math.combinatorics.additive._subset_sum_residue import (
    MAX_RESIDUE_PROFILE_DP_CELLS,
    MAX_RESIDUE_PROFILE_INPUT_INTEGER_DIGITS,
    MAX_RESIDUE_PROFILE_ITEMS,
    MAX_RESIDUE_PROFILE_MODULUS,
    MAX_RESIDUE_PROFILE_MULTIPLICITY_BITS,
    SubsetSumResidueProfileRequest,
    SubsetSumResidueProfileResult,
    subset_sum_residue_profile,
)


def _request(
    values: tuple[int, ...],
    modulus: int,
    *,
    include_empty_subset: bool,
    include_witnesses: bool = False,
) -> SubsetSumResidueProfileRequest:
    return SubsetSumResidueProfileRequest.model_validate_json(
        json.dumps(
            {
                "source": {"items": [str(value) for value in values]},
                "modulus": modulus,
                "include_empty_subset": include_empty_subset,
                "include_witnesses": include_witnesses,
            }
        )
    )


def _run_residue(
    request: SubsetSumResidueProfileRequest,
) -> SubsetSumResidueProfileResult:
    return subset_sum_residue_profile(
        request.source,
        request.modulus,
        request.include_empty_subset,
        request.include_witnesses,
    )


def _bitmask_oracle(
    values: tuple[int, ...],
    modulus: int,
    *,
    include_empty_subset: bool,
) -> tuple[tuple[int, ...], tuple[tuple[int, ...] | None, ...]]:
    counts = [0] * modulus
    masks: list[int | None] = [None] * modulus
    for mask in range(1 << len(values)):
        if mask == 0 and not include_empty_subset:
            continue
        residue = (
            sum(value for index, value in enumerate(values) if mask & (1 << index))
            % modulus
        )
        counts[residue] += 1
        current = masks[residue]
        if current is None or mask < current:
            masks[residue] = mask
    witnesses = tuple(
        None
        if mask is None
        else tuple(index for index in range(len(values)) if mask & (1 << index))
        for mask in masks
    )
    return tuple(counts), witnesses


def test_request_and_result_compose_through_strict_json_parsing() -> None:
    request = SubsetSumResidueProfileRequest.model_validate_json(
        '{"source":{"items":["2","3"]},"modulus":5,'
        '"include_empty_subset":false,"include_witnesses":true}',
        strict=True,
    )

    assert request.source == IndexedIntegerSequence(items=(2, 3))
    result = _run_residue(request)
    assert (
        SubsetSumResidueProfileResult.model_validate_json(
            result.model_dump_json(), strict=True
        )
        == result
    )


def test_two_items_have_nonempty_zero_residue_with_canonical_witnesses() -> None:
    result = _run_residue(
        _request(
            (2, 3),
            5,
            include_empty_subset=False,
            include_witnesses=True,
        )
    )

    assert result.residue_counts == (1, 0, 1, 1, 0)
    assert result.residue_witnesses == (
        IndexSubset(indices=(0, 1)),
        None,
        IndexSubset(indices=(0,)),
        IndexSubset(indices=(1,)),
        None,
    )


@pytest.mark.parametrize(
    ("include_empty_subset", "expected"),
    [(True, (1, 0, 0, 0)), (False, (0, 0, 0, 0))],
)
def test_empty_source_has_explicit_empty_subset_convention(
    include_empty_subset: bool,
    expected: tuple[int, ...],
) -> None:
    result = _run_residue(_request((), 4, include_empty_subset=include_empty_subset))
    assert result.residue_counts == expected
    assert result.source == IndexedIntegerSequence(items=())


def test_single_item_does_not_claim_nonempty_zero_residue() -> None:
    result = _run_residue(
        _request((2,), 5, include_empty_subset=False, include_witnesses=True)
    )
    assert result.residue_counts[0] == 0
    assert result.residue_witnesses is not None
    assert result.residue_witnesses[0] is None


def test_problem_131_local_predicate_and_planted_failure() -> None:
    def zero_counts_after_removal(values: tuple[int, ...]) -> tuple[int, ...]:
        counts: list[int] = []
        for removed_index, modulus in enumerate(values):
            remaining = values[:removed_index] + values[removed_index + 1 :]
            result = _run_residue(
                _request(
                    remaining,
                    modulus,
                    include_empty_subset=False,
                )
            )
            counts.append(int(result.residue_counts[0]))
        return tuple(counts)

    assert zero_counts_after_removal((2, 3)) == (0, 0)
    assert zero_counts_after_removal((2, 3, 5)) == (1, 0, 1)


def test_repeated_zeros_preserve_index_multiplicity() -> None:
    result = _run_residue(
        _request((0, 0), 3, include_empty_subset=False, include_witnesses=True)
    )
    assert result.residue_counts == (3, 0, 0)
    assert result.residue_witnesses is not None
    assert result.residue_witnesses[0] == IndexSubset(indices=(0,))


def test_negative_values_are_reduced_only_for_the_recurrence() -> None:
    request = _request((-7, 3), 5, include_empty_subset=True)
    result = _run_residue(request)
    assert result.source == request.source
    assert result.residue_counts == (1, 1, 0, 2, 0)


@pytest.mark.parametrize("include_empty", [False, True])
@pytest.mark.parametrize("include_witnesses", [False, True])
@pytest.mark.parametrize(
    ("values", "with_empty", "invariant"),
    [
        ((1, 1), (1, 1, 2), "subset complementation"),
        ((0, 1, 1), (3, 2, 3), "zero-residue positions"),
        ((-3, 1, 1), (3, 2, 3), "zero-residue positions"),
    ],
)
def test_forged_multiplicity_profiles_violate_count_invariants(
    values: tuple[int, ...],
    with_empty: tuple[int, ...],
    invariant: str,
    include_empty: bool,
    include_witnesses: bool,
) -> None:
    genuine = _run_residue(
        _request(
            values,
            3,
            include_empty_subset=include_empty,
            include_witnesses=include_witnesses,
        )
    )
    assert (
        SubsetSumResidueProfileResult.model_validate_json(genuine.model_dump_json())
        == genuine
    )
    payload = genuine.model_dump(mode="json")
    counts = (with_empty[0] - (not include_empty), *with_empty[1:])
    assert sum(counts) == sum(genuine.residue_counts)
    assert tuple(count > 0 for count in counts) == tuple(
        count > 0 for count in genuine.residue_counts
    )
    payload["residue_counts"] = [str(count) for count in counts]
    with pytest.raises(ValidationError, match=invariant):
        SubsetSumResidueProfileResult.model_validate_json(json.dumps(payload))


def test_translation_by_modulus_multiples_preserves_profile() -> None:
    base = _run_residue(_request((-2, 0, 3), 7, include_empty_subset=False))
    translated = _run_residue(_request((12, -21, 24), 7, include_empty_subset=False))
    assert translated.residue_counts == base.residue_counts


@pytest.mark.exhaustive
def test_all_small_profiles_match_complete_bitmask_enumeration() -> None:
    for item_count in range(5):
        for values in product(range(-2, 3), repeat=item_count):
            for modulus in range(1, 6):
                for include_empty_subset in (False, True):
                    result = _run_residue(
                        _request(
                            values,
                            modulus,
                            include_empty_subset=include_empty_subset,
                            include_witnesses=True,
                        )
                    )
                    expected_counts, expected_witnesses = _bitmask_oracle(
                        values,
                        modulus,
                        include_empty_subset=include_empty_subset,
                    )
                    assert tuple(map(int, result.residue_counts)) == expected_counts
                    assert result.residue_witnesses is not None
                    assert (
                        tuple(
                            None if witness is None else witness.indices
                            for witness in result.residue_witnesses
                        )
                        == expected_witnesses
                    )


@pytest.mark.parametrize("include_empty_subset", [False, True])
def test_total_multiplicity_is_the_number_of_permitted_subsets(
    include_empty_subset: bool,
) -> None:
    values = (0, 1, 1, 5, -3, 12)
    result = _run_residue(
        _request(values, 8, include_empty_subset=include_empty_subset)
    )
    expected_total = (1 << len(values)) - (not include_empty_subset)
    assert sum(map(int, result.residue_counts)) == expected_total


@pytest.mark.parametrize("include_empty_subset", (False, True))
def test_retained_witness_is_the_first_attaining_subset(
    include_empty_subset: bool,
) -> None:
    result = _run_residue(
        _request(
            (0, 1, 1, 0),
            3,
            include_empty_subset=include_empty_subset,
            include_witnesses=True,
        )
    )
    payload = result.model_dump(mode="json")
    assert (
        SubsetSumResidueProfileResult.model_validate_json(json.dumps(payload)) == result
    )
    for residue, later_indices in ((0, [3]), (1, [2]), (1, [2, 0])):
        forged = deepcopy(payload)
        forged["residue_witnesses"][residue] = {"indices": later_indices}
        with pytest.raises(ValidationError):
            SubsetSumResidueProfileResult.model_validate_json(json.dumps(forged))


@pytest.mark.parametrize("invalid_items", ((True,), (1.5,), [1]))
def test_native_residue_source_requires_exact_integer_tuple(
    invalid_items: object,
) -> None:
    source = IndexedIntegerSequence(items=(1,)).model_copy(
        update={"items": invalid_items}
    )
    with pytest.raises(OperationDomainValidationError):
        subset_sum_residue_profile(source, 3, True, True)


def test_request_rejects_one_oversized_source_integer_before_parsing() -> None:
    oversized = "1" + "0" * MAX_RESIDUE_PROFILE_INPUT_INTEGER_DIGITS
    with pytest.raises(ValidationError):
        SubsetSumResidueProfileRequest.model_validate(
            {
                "source": {"items": [oversized]},
                "modulus": 2,
                "include_empty_subset": True,
            }
        )


def test_request_rejects_multiplicity_intermediate_above_bound() -> None:
    with pytest.raises(ValidationError):
        SubsetSumResidueProfileRequest.model_validate(
            {
                "source": {"items": ["0"] * MAX_RESIDUE_PROFILE_MULTIPLICITY_BITS},
                "modulus": 1,
                "include_empty_subset": True,
            }
        )


def test_request_bounds_raw_source_before_nested_parsing() -> None:
    with pytest.raises(ValidationError):
        SubsetSumResidueProfileRequest.model_validate(
            {
                "source": {
                    "items": ["not-an-integer"] * MAX_RESIDUE_PROFILE_MULTIPLICITY_BITS
                },
                "modulus": 1,
                "include_empty_subset": True,
            }
        )


def test_source_schema_publishes_the_consumer_item_ceiling() -> None:
    schema = SubsetSumResidueProfileRequest.model_json_schema()
    source_schema = schema["properties"]["source"]
    if "anyOf" in source_schema:
        source_schema = next(
            item for item in source_schema["anyOf"] if "properties" in item
        )
    items_schema = source_schema["properties"]["items"]

    assert items_schema["maxItems"] == MAX_RESIDUE_PROFILE_ITEMS
    assert (
        items_schema["items"]["maxLength"]
        == MAX_RESIDUE_PROFILE_INPUT_INTEGER_DIGITS + 1
    )


def test_schema_item_ceiling_matches_validator_at_the_boundary() -> None:
    at_ceiling = _request(
        (0,) * MAX_RESIDUE_PROFILE_ITEMS, 1, include_empty_subset=False
    )
    assert at_ceiling.source is not None
    assert len(at_ceiling.source.items) == MAX_RESIDUE_PROFILE_ITEMS

    with pytest.raises(ValidationError):
        _request((0,) * (MAX_RESIDUE_PROFILE_ITEMS + 1), 1, include_empty_subset=False)


def test_positions_beyond_legacy_source_cap_are_admitted() -> None:
    result = _run_residue(_request((0,) * 257, 1, include_empty_subset=False))

    assert result.residue_counts == ((1 << 257) - 1,)


def test_single_integer_beyond_legacy_digit_cap_is_admitted() -> None:
    value = 10**256

    result = _run_residue(_request((value,), 7, include_empty_subset=False))

    assert result.residue_counts == tuple(
        1 if residue == value % 7 else 0 for residue in range(7)
    )


@pytest.mark.scale
def test_exact_dp_cell_boundary_is_complete_and_serializable() -> None:
    item_count = 200
    modulus = MAX_RESIDUE_PROFILE_DP_CELLS // item_count
    request = SubsetSumResidueProfileRequest.model_validate_json(
        json.dumps(
            {
                "source": {"items": ["0"] * item_count},
                "modulus": modulus,
                "include_empty_subset": True,
            }
        )
    )
    result = _run_residue(request)
    assert result.residue_counts[0] == 1 << item_count
    assert set(result.residue_counts[1:]) == {0}


def test_request_just_above_dp_cell_boundary_is_rejected() -> None:
    item_count = 201
    modulus = MAX_RESIDUE_PROFILE_DP_CELLS // 200
    with pytest.raises(ValueError):
        _run_residue(
            SubsetSumResidueProfileRequest.model_validate(
                {
                    "source": {"items": ["0"] * item_count},
                    "modulus": modulus,
                    "include_empty_subset": True,
                }
            )
        )


def test_modulus_boundary_and_schema_are_explicit() -> None:
    request = _request(
        (),
        MAX_RESIDUE_PROFILE_MODULUS,
        include_empty_subset=False,
    )
    assert request.modulus == MAX_RESIDUE_PROFILE_MODULUS

    with pytest.raises(ValidationError):
        _request(
            (),
            MAX_RESIDUE_PROFILE_MODULUS + 1,
            include_empty_subset=False,
        )

    schema = SubsetSumResidueProfileRequest.model_json_schema()
    modulus_schema = schema["properties"]["modulus"]
    if "anyOf" in modulus_schema:
        modulus_schema = next(
            item for item in modulus_schema["anyOf"] if item.get("type") == "integer"
        )
    assert modulus_schema["maximum"] == (MAX_RESIDUE_PROFILE_MODULUS)
    assert "include_empty_subset" in schema["required"]
    source_schema = schema["properties"]["source"]
    if "anyOf" in source_schema:
        source_schema = next(
            item for item in source_schema["anyOf"] if "properties" in item
        )
    items_schema = source_schema["properties"]["items"]
    assert "distinct indexed items" in items_schema["description"]

    with pytest.raises(ValidationError):
        SubsetSumResidueProfileRequest.model_validate(
            {
                "source": {"items": []},
                "modulus": 2,
                "include_empty_subset": 1,
            }
        )


def test_witness_and_result_output_budgets_reject_before_work() -> None:
    with pytest.raises(ValueError):
        _run_residue(
            SubsetSumResidueProfileRequest.model_validate(
                {
                    "source": {"items": ["0"] * 251},
                    "modulus": 1000,
                    "include_empty_subset": False,
                    "include_witnesses": True,
                }
            )
        )


def test_result_bounds_raw_arrays_before_source_binding_replay() -> None:
    base = _run_residue(
        _request((), 4, include_empty_subset=True, include_witnesses=True)
    ).model_dump(mode="json")

    too_many_counts = dict(base)
    too_many_counts["residue_counts"] = ["0"] * 5
    with pytest.raises(ValidationError):
        SubsetSumResidueProfileResult.model_validate(too_many_counts)

    oversized_count = dict(base)
    oversized_count["residue_counts"] = ["10", "0", "0", "0"]
    with pytest.raises(ValidationError):
        SubsetSumResidueProfileResult.model_validate(oversized_count)

    too_many_witnesses = dict(base)
    too_many_witnesses["residue_witnesses"] = [None] * 5
    with pytest.raises(ValidationError):
        SubsetSumResidueProfileResult.model_validate(too_many_witnesses)

    out_of_range_witness = dict(base)
    out_of_range_witness["residue_witnesses"] = [
        {"indices": [0]},
        None,
        None,
        None,
    ]
    with pytest.raises(ValidationError):
        SubsetSumResidueProfileResult.model_validate(out_of_range_witness)

    one_item = _run_residue(
        _request((0,), 4, include_empty_subset=True, include_witnesses=True)
    ).model_dump(mode="json")
    one_item["residue_witnesses"][0] = {"indices": [1]}
    with pytest.raises(ValidationError):
        SubsetSumResidueProfileResult.model_validate(one_item)

    widest = "1" + "0" * (MAX_RESIDUE_PROFILE_INPUT_INTEGER_DIGITS - 1)
    with pytest.raises(ValueError):
        _run_residue(
            SubsetSumResidueProfileRequest.model_validate(
                {
                    "source": {"items": [widest] * 128},
                    "modulus": 1,
                    "include_empty_subset": False,
                }
            )
        )


def test_cyclic_request_requires_an_explicit_modulus() -> None:
    with pytest.raises(ValidationError) as exc_info:
        SubsetSumResidueProfileRequest.model_validate_json(
            '{"source":{"items":["2","3"]},"include_empty_subset":true}'
        )
    assert exc_info.value.errors()[0]["type"] == "additive_combinatorics.request_shape"


def test_shared_values_reject_ambiguous_index_subsets() -> None:
    assert IndexedIntegerSequence(items=(1, 1, 0)).items == (
        1,
        1,
        0,
    )
    with pytest.raises(ValidationError):
        IndexSubset(indices=(0, 0))
    with pytest.raises(ValidationError):
        IndexSubset(indices=(-1,))
    with pytest.raises(ValidationError):
        IndexSubset.model_validate({"indices": ["0"]})


@pytest.mark.parametrize("residue", (1, 2, 3))
def test_decoded_witnesses_exist_exactly_on_their_attained_residue(
    residue: int,
) -> None:
    result = _run_residue(
        _request((residue,), 4, include_empty_subset=False, include_witnesses=True)
    )
    for field, bad in (
        ("residue_counts", ["0"] * 4),
        ("residue_witnesses", [None] * 4),
        ("residue_witnesses", [{"indices": [0]}] + [None] * 3),
    ):
        payload = result.model_dump(mode="json")
        payload[field] = bad
        with pytest.raises(ValidationError):
            SubsetSumResidueProfileResult.model_validate_json(json.dumps(payload))
