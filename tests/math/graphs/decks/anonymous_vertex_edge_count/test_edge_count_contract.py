"""A divisible deck can have no realizing graph."""

from __future__ import annotations

import pytest

from jacobian.math.graphs.decks._models import (
    AnonymousGraphCardMultiset,
)
from jacobian.math.graphs.decks.anonymous_vertex_edge_count import (
    AnonymousVertexDeckEdgeCount,
    anonymous_vertex_deck_edge_count,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph

CARD_LABELS = ("v00", "v01", "v02")


def test_nonrealizable_deck_returns_the_necessary_quotient() -> None:
    # Two edges on four vertices yield [1,1,1,1] or [0,1,1,2] across
    # the four cards. The divisible total of [0,0,2,2] still implies two.
    edgeless = SimpleUndirectedGraph(vertices=CARD_LABELS, edges=())
    path = SimpleUndirectedGraph(
        vertices=CARD_LABELS, edges=(("v00", "v01"), ("v01", "v02"))
    )
    deck = AnonymousGraphCardMultiset.model_validate(
        {
            "card_order": 3,
            "classes": [
                {"representative": edgeless.model_dump(), "multiplicity": 2},
                {"representative": path.model_dump(), "multiplicity": 2},
            ],
        }
    )
    result = anonymous_vertex_deck_edge_count(deck)
    assert result.source_order == 4
    assert result.card_edge_total == 4
    assert result.overcount_divisor == result.realizing_edge_count == 2
    payload = result.model_dump()
    assert "implied_edge_count" not in payload
    assert payload["realizing_edge_count"] == 2
    with pytest.raises(ValueError):
        AnonymousVertexDeckEdgeCount.model_validate(
            {**payload, "realizing_edge_count": 99}
        )
