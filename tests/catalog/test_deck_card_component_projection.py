"""Catalog projection check for the card-component deck profile."""

from jacobian.catalog.catalog import Catalog
from jacobian.math.graphs.decks.card_component_profile import (
    card_component_profile as public_profile,
)
from jacobian.math.graphs.decks.card_component_profile.operations import (
    card_component_profile,
)
from jacobian.math.graphs.decks.operations import anonymous_graph_card_multiset


def test_card_component_profile_is_native_only_projection() -> None:
    assert public_profile is card_component_profile
    assert Catalog.open().operation("graph.deck.card_component_profile.compute") is None
    assert public_profile(anonymous_graph_card_multiset(4, ())).card_count == 0
