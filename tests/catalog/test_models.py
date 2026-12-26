from __future__ import annotations

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import (
    OperationBrowseCard,
    OperationBrowseResult,
    OperationCatalogSnapshot,
    OperationDescriptor,
    OperationDiscoveryMatch,
    OperationMatchRequest,
    OperationMatchResult,
)


def _descriptor(operation_id: str) -> dict[str, object]:
    return {
        "operation_id": operation_id,
        "title": operation_id,
        "description": "A bounded test operation.",
        "input_schema": {"type": "object"},
        "output_schema": {"type": "object"},
    }


def _error_type(error: ValidationError) -> str:
    return error.errors()[0]["type"]


def test_catalog_preserves_descriptions_beyond_512_characters() -> None:
    text = "x" * 513
    card = {
        "operation_id": "integer.compute.gcd",
        "title": "Compute gcd",
        "description": text,
    }
    assert OperationMatchRequest(need=text).need == text
    assert (
        OperationDescriptor.model_validate(
            {**_descriptor("integer.compute.gcd"), **card}
        ).description
        == text
    )
    assert OperationDiscoveryMatch.model_validate(card).description == text
    assert OperationBrowseCard.model_validate(card).description == text


def test_catalog_need_rejects_unpaired_surrogates() -> None:
    with pytest.raises(ValidationError) as error:
        OperationMatchRequest(need="matrix determinant " + chr(0xD800))
    assert _error_type(error.value) == "catalog.surrogate_need"


def _card(name: str) -> dict[str, str]:
    return {
        "operation_id": f"integer.compute.{name}",
        "title": name,
        "description": f"Compute {name}.",
    }


@pytest.mark.parametrize(
    "names,total,cursor,reason",
    [
        ((), 2, "cursor.abc", "cursor_position"),
        (("gcd", "gcd"), 2, None, "duplicate_match_id"),
        (("gcd",), 0, None, "match_count"),
    ],
)
def test_invalid_match_page(
    names: tuple[str, ...], total: int, cursor: str | None, reason: str
) -> None:
    with pytest.raises(ValidationError) as error:
        OperationMatchResult.model_validate(
            {
                "need": "gcd",
                "matches": [_card(n) for n in names],
                "total_matches": total,
                "next_cursor": cursor,
            }
        )
    assert _error_type(error.value) == f"catalog.{reason}"


@pytest.mark.parametrize(
    "names,total,cursor,reason",
    [
        (("gcd",), 2, "integer.compute.lcm", "cursor_position"),
        (("gcd",), 0, None, "browse_count"),
        (("gcd", "factorial"), 2, None, "browse_order"),
        (("gcd", "gcd"), 2, None, "browse_order"),
    ],
)
def test_invalid_browse_page(
    names: tuple[str, ...], total: int, cursor: str | None, reason: str
) -> None:
    with pytest.raises(ValidationError) as error:
        OperationBrowseResult.model_validate(
            {
                "operations": [_card(n) for n in names],
                "total_operations": total,
                "next_cursor": cursor,
            }
        )
    assert _error_type(error.value) == f"catalog.{reason}"


@pytest.mark.parametrize("first", ["integer.compute.lcm", "integer.compute.gcd"])
def test_catalog_rejects_duplicate_or_unsorted_ids(first: str) -> None:
    with pytest.raises(ValidationError) as error:
        OperationCatalogSnapshot.model_validate(
            {"operations": [_descriptor(first), _descriptor("integer.compute.gcd")]}
        )
    assert _error_type(error.value) == "catalog.operation_order"


def test_descriptor_rejects_unbounded_discovery_vocabulary() -> None:
    with pytest.raises(ValidationError):
        OperationDescriptor.model_validate(
            {
                **_descriptor("integer.compute.gcd"),
                "discovery_terms": [f"term_{index}" for index in range(9)],
            }
        )
