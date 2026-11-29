"""Tests for the finite-Abelian forbidden-prefix sequencing operation."""

from __future__ import annotations

from itertools import accumulate, combinations, permutations
from typing import cast

import pytest
from pydantic import ValidationError

from jacobian.canonical import encode_strict_json
from jacobian.catalog.models import MathTool
from jacobian.math.combinatorics.additive.cyclic_prefix_sum import (
    search_forbidden_prefix_cyclic_ordering,
    verify_forbidden_prefix_cyclic_ordering,
)
from jacobian.math.combinatorics.additive.cyclic_prefix_sum._models import (
    MAX_SEQUENCING_PERMUTATION_NODES,
    MAX_SEQUENCING_SOURCE_ITEMS,
    FiniteAbelianSequencingSource,
    ForbiddenPrefixSequencingRequest,
    ForbiddenPrefixSequencingResult,
)
from jacobian.math.combinatorics.additive.cyclic_prefix_sum._tools import TOOLS
from jacobian.math.groups.finite_abelian import FiniteAbelianProductGroup


def _operation() -> MathTool[
    ForbiddenPrefixSequencingRequest, ForbiddenPrefixSequencingResult
]:
    return cast(
        MathTool[ForbiddenPrefixSequencingRequest, ForbiddenPrefixSequencingResult],
        next(
            operation
            for operation in TOOLS
            if operation.operation_id
            == "additive.cyclic_prefix_sum.forbidden_prefix_sequencing.find"
        ),
    )


def _request(
    elements: tuple[tuple[int, ...], ...],
    moduli: tuple[int, ...],
    *,
    first_element: tuple[int, ...] | None = None,
    forbidden_values: tuple[tuple[int, ...], ...] = (),
) -> ForbiddenPrefixSequencingRequest:
    return ForbiddenPrefixSequencingRequest(
        source=FiniteAbelianSequencingSource(
            group=FiniteAbelianProductGroup(moduli=moduli), elements=elements
        ),
        first_element=first_element,
        forbidden_values=forbidden_values,
    )


def _run(
    request: ForbiddenPrefixSequencingRequest,
    *,
    node_limit: int = MAX_SEQUENCING_PERMUTATION_NODES,
) -> ForbiddenPrefixSequencingResult:
    return search_forbidden_prefix_cyclic_ordering(
        request.source,
        request.first_element,
        request.forbidden_values,
        search_node_limit=node_limit,
    )


def _replay(
    result: ForbiddenPrefixSequencingResult,
    request: ForbiddenPrefixSequencingRequest,
) -> None:
    assert result.status == "FOUND"
    ordering = result.ordering
    assert ordering is not None
    moduli = request.source.group.moduli
    running: list[int] = [0] * len(moduli)
    seen: set[tuple[int, ...]] = set()
    forbidden = set(request.forbidden_values)
    for position, row in enumerate(ordering):
        running = [
            (left + right) % modulus
            for left, right, modulus in zip(running, row.element, moduli, strict=True)
        ]
        assert tuple(running) == row.prefix_sum
        if position < len(ordering) - 1:
            proper = tuple(running)
            assert proper != tuple(0 for _ in moduli)
            assert proper not in forbidden
            assert proper not in seen
            seen.add(proper)
    assert {row.element for row in ordering} == set(request.source.elements)
    if request.first_element is not None:
        assert ordering[0].element == request.first_element


def test_positive_fixed_start_avoids_one_target() -> None:
    request = _request(
        ((1,), (2,), (4,), (5,)), (7,), first_element=(2,), forbidden_values=((1,),)
    )

    result = _run(request)

    assert result.status == "FOUND"
    assert result.first_element == (2,)
    assert not verify_forbidden_prefix_cyclic_ordering(
        result.model_copy(update={"first_element": (1,)})
    )
    assert result.forbidden_values == ((1,),)
    _replay(result, request)
    decoded = type(result).model_validate_json(result.model_dump_json())
    assert verify_forbidden_prefix_cyclic_ordering(decoded)
    forged = decoded.model_copy(
        update={
            "ordering": tuple(
                row.model_copy(update={"prefix_sum": (0,)})
                for row in decoded.ordering or ()
            )
        }
    )
    assert not verify_forbidden_prefix_cyclic_ordering(forged)


def test_exceptional_four_element_family_is_exactly_negative() -> None:
    for modulus in (5, 7, 11):
        request = _request(
            (
                (1,),
                (2,),
                (modulus - 2,),
                (modulus - 1,),
            ),
            (modulus,),
            first_element=(2,),
            forbidden_values=((1,),),
        )

        result = _run(request)

        assert result.status == "EXHAUSTED"
        assert result.ordering is None
        assert result.source.elements == (
            (1,),
            (2,),
            (modulus - 2,),
            (modulus - 1,),
        )


def test_two_and_three_element_zero_sum_sources_use_cyclic_endpoint() -> None:
    # In Z/7Z: {1,6} and {1,2,4} each sum to zero, and the chosen witnesses
    # return to zero only at their terminal prefix sum.
    pair = _request(((1,), (6,)), (7,))
    triple = _request(((1,), (2,), (4,)), (7,), forbidden_values=((0,),))

    for request in (pair, triple):
        result = _run(request)
        assert result.status == "FOUND"
        _replay(result, request)
        assert result.ordering is not None
        assert result.ordering[-1].prefix_sum == (0,)


def test_empty_forbidden_set_and_nonzero_sum_source() -> None:
    nonzero = _request(((1,), (2,), (3,)), (5,))

    result = _run(nonzero)

    assert result.status == "FOUND"
    _replay(result, nonzero)
    assert result.ordering is not None
    assert result.ordering[-1].prefix_sum != (0,)


def test_empty_source_has_the_vacuous_found_ordering() -> None:
    result = _run(_request((), (3,)))

    assert result.status == "FOUND"
    assert result.ordering == ()
    assert result.states_explored == 1


@pytest.mark.parametrize("prescribe_first", (False, True))
def test_sequencing_budgets_against_permutation_oracle(prescribe_first: bool) -> None:
    modulus = 5
    for size in range(4):
        for values in combinations(range(modulus), size):
            first = values[-1] if values and prescribe_first else None
            for forbidden in ((), (1, 2)):
                expected = None
                for order in permutations(values):
                    if first is not None and order[0] != first:
                        continue
                    prefixes = tuple(
                        total % modulus for total in accumulate(order[:-1])
                    )
                    if len(set(prefixes)) == len(prefixes) and not set(
                        prefixes
                    ).intersection((0, *forbidden)):
                        expected = order
                        break
                request = _request(
                    tuple((value,) for value in values),
                    (modulus,),
                    first_element=(first,) if first is not None else None,
                    forbidden_values=tuple((value,) for value in forbidden),
                )
                complete = _run(request)
                if expected is None:
                    assert complete.status == "EXHAUSTED"
                    assert complete.ordering is None
                else:
                    assert complete.status == "FOUND"
                    assert complete.ordering is not None
                    assert (
                        tuple(row.element[0] for row in complete.ordering) == expected
                    )
                for limit in range(1, complete.states_explored + 1):
                    bounded = _run(request, node_limit=limit)
                    assert bounded.states_explored == limit
                    if limit == complete.states_explored:
                        assert (bounded.status, bounded.ordering) == (
                            complete.status,
                            complete.ordering,
                        )
                    else:
                        assert bounded.status == "UNKNOWN"
                        assert bounded.ordering is None


@pytest.mark.parametrize("size", (1, 2, 3))
def test_decoding_rejects_unspent_cutoffs_and_impossible_witness_costs(
    size: int,
) -> None:
    request = _request(tuple((n,) for n in range(1, size + 1)), (17,))
    for limit in (size, size + 1):
        result = _run(request, node_limit=limit)
        payload = result.model_dump(mode="json")
        assert (
            ForbiddenPrefixSequencingResult.model_validate_json(
                encode_strict_json(payload)
            )
            == result
        )
        if result.status == "FOUND":
            payload["states_explored"] = size
        else:
            payload["search_node_limit"] = limit + 1
        with pytest.raises(ValidationError) as error:
            ForbiddenPrefixSequencingResult.model_validate_json(
                encode_strict_json(payload)
            )
        assert (
            error.value.errors()[0]["type"]
            == "additive_combinatorics.sequencing_states_explored"
        )


def test_product_group_witness_replays_across_axes() -> None:
    request = _request(
        ((0, 1), (1, 0), (1, 2), (2, 1)),
        (3, 4),
        forbidden_values=((1, 1),),
    )

    result = _run(request)

    assert result.status == "FOUND"
    _replay(result, request)


def test_request_and_result_round_trip_canonically() -> None:
    request = _request(
        ((1,), (2,), (4,), (5,)), (7,), first_element=(2,), forbidden_values=((1,),)
    )
    result = _operation().run(request)

    assert request == ForbiddenPrefixSequencingRequest.model_validate_json(
        encode_strict_json(request.model_dump(mode="json"))
    )
    assert result == ForbiddenPrefixSequencingResult.model_validate_json(
        encode_strict_json(result.model_dump(mode="json"))
    )


def test_catalog_example_is_negative_and_replays_through_public_operation() -> None:
    operation = _operation()
    assert len(operation.examples) == 1
    request = operation.request_type.model_validate_json(
        encode_strict_json(operation.examples[0].input)
    )

    result = operation.run(request)

    assert result.status == "EXHAUSTED"
    assert result.states_explored == 3


def test_request_reduces_and_validates_canonical_sources() -> None:
    request = _request(
        (
            (7,),
            (2,),
        ),
        (7,),
        first_element=(7,),
        forbidden_values=((8,), (2,)),
    )

    assert request.source.elements == ((0,), (2,))
    assert request.first_element == (0,)
    assert request.forbidden_values == ((1,), (2,))

    with pytest.raises(ValidationError) as exc_info:
        ForbiddenPrefixSequencingRequest.model_validate_json(
            encode_strict_json(
                {
                    "source": {"group": {"moduli": ["7"]}, "elements": [[2], [2]]},
                    "forbidden_values": [],
                }
            )
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "additive_combinatorics.sequencing_source_canonical"
    )
    with pytest.raises(ValidationError) as exc_info:
        ForbiddenPrefixSequencingRequest.model_validate_json(
            encode_strict_json(
                {
                    "source": {"group": {"moduli": ["7"]}, "elements": [[1, 2]]},
                    "forbidden_values": [],
                }
            )
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "additive_combinatorics.sequencing_source_rank"
    )
    with pytest.raises(ValidationError) as exc_info:
        ForbiddenPrefixSequencingRequest.model_validate_json(
            encode_strict_json(
                {
                    "source": {"group": {"moduli": ["7"]}, "elements": [[1]]},
                    "first_element": [2],
                    "forbidden_values": [],
                }
            )
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "additive_combinatorics.sequencing_first_element_membership"
    )


def test_admission_uses_source_search_work_not_group_order() -> None:
    assert (
        _run(
            ForbiddenPrefixSequencingRequest.model_validate_json(
                encode_strict_json(
                    {
                        "source": {"group": {"moduli": ["4097"]}, "elements": []},
                        "forbidden_values": [],
                    }
                )
            )
        ).status
        == "FOUND"
    )

    with pytest.raises(ValidationError) as exc_info:
        _run(
            ForbiddenPrefixSequencingRequest.model_validate_json(
                encode_strict_json(
                    {
                        "source": {
                            "group": {"moduli": ["11"]},
                            "elements": [[value] for value in range(9)],
                        },
                        "forbidden_values": [],
                    }
                )
            )
        )
    assert exc_info.value.errors()[0]["type"] == "too_long"

    with pytest.raises(ValidationError) as exc_info:
        ForbiddenPrefixSequencingRequest.model_validate_json(
            encode_strict_json(
                {
                    **_request(((1,), (2,), (4,), (5,)), (7,)).model_dump(mode="json"),
                    "search_node_limit": MAX_SEQUENCING_PERMUTATION_NODES + 1,
                }
            )
        )
    assert exc_info.value.errors()[0]["type"] == "less_than_equal"


def test_schema_publishes_exact_search_envelope() -> None:
    schema = ForbiddenPrefixSequencingRequest.model_json_schema()
    source_schema = schema["$defs"]["FiniteAbelianSequencingSource"]
    result_schema = ForbiddenPrefixSequencingResult.model_json_schema()

    assert (
        source_schema["properties"]["elements"]["maxItems"]
        == MAX_SEQUENCING_SOURCE_ITEMS
    )
    assert result_schema["properties"]["search_node_limit"]["maximum"] == (
        MAX_SEQUENCING_PERMUTATION_NODES
    )
    assert "EXHAUSTED" in schema["description"]
    assert "UNKNOWN" in schema["description"]
    assert "standard cyclic-sequencing convention" in schema["description"]


def test_result_rejects_incomplete_or_forged_witness_shapes() -> None:
    request = _request(
        (
            (1,),
            (2,),
        ),
        (7,),
    )
    found = _run(request)
    assert found.status == "FOUND"
    payload = found.model_dump(mode="json")

    with pytest.raises(ValidationError):
        ForbiddenPrefixSequencingResult.model_validate_json(
            encode_strict_json({**payload, "ordering": payload["ordering"][:1]})
        )
    with pytest.raises(ValidationError):
        ForbiddenPrefixSequencingResult.model_validate_json(
            encode_strict_json({**payload, "status": "EXHAUSTED"})
        )
