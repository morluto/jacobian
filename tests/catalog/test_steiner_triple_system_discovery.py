"""Catalog boundary for bounded exact Steiner triple-system construction (#1666)."""

from itertools import combinations

import pytest

from jacobian.catalog.catalog import Catalog
from jacobian.dispatch import OperationRequestValidationError, invoke_operation

_OPERATION_ID = "combinatorics.design.steiner_triple_system.construct"


def test_discovery_description_states_sts_pair_coverage() -> None:
    tool = Catalog.open().operation(_OPERATION_ID)
    assert tool is not None
    description = tool.description.lower()
    assert "every unordered pair" in description
    assert "exactly one block" in description
    assert "unknown" in description
    assert "exact cover" not in description
    assert "replay" not in description
    assert "search" not in description


def test_constructor_executes_through_public_catalog_boundary() -> None:
    result = invoke_operation(
        _OPERATION_ID,
        {"order": 7, "search_budget": 100_000},
        Catalog.open(),
    )
    assert result.output["outcome"]["status"] == "COMPUTED"
    blocks = result.output["outcome"]["design"]["blocks"]
    assert len(blocks) == 7 and all(len(block) == 3 for block in blocks)
    pairs = {pair for block in blocks for pair in combinations(sorted(block), 2)}
    assert pairs == set(combinations([f"p{i}" for i in range(7)], 2))


def test_non_array_fixed_triples_are_request_validation_errors() -> None:
    with pytest.raises(OperationRequestValidationError):
        invoke_operation(
            _OPERATION_ID,
            {
                "order": 7,
                "search_budget": 100,
                "shard": {"order": 7, "fixed_triples": {}},
            },
            Catalog.open(),
        )
