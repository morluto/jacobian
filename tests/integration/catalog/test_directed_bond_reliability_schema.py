"""Public schema guidance for directed bond reliability."""

from jacobian.catalog.catalog import Catalog
from jacobian.math.probability._directed_bond_reliability import (
    MAX_DIRECTED_BOND_RELIABILITY_ARCS,
    MAX_DIRECTED_BOND_RELIABILITY_DECLARED_VERTICES,
)

OPERATION_ID = "probability.digraph_bond_reliability.connection_probability.compute"


def test_directed_bond_reliability_schema_exposes_cross_field_contract() -> None:
    descriptor = Catalog.open().inspect(OPERATION_ID)
    assert descriptor is not None
    schema = descriptor.input_schema
    guidance = " ".join(schema["description"].split())
    limit = MAX_DIRECTED_BOND_RELIABILITY_ARCS
    assert f"at most {limit} arcs" in guidance
    assert "one probability for every arc exactly once" in guidance
    assert "empty for an edgeless graph" in guidance
    assert "distinct declared source and target" in guidance
    assert "materialize only relevant vertices" in guidance
    assert "declared-vertex label bound" in guidance
    assert "normalizes arc rows lexicographically" in guidance
    assert "do not depend on input order" in guidance

    properties = schema["properties"]
    graph = properties["graph"]
    assert f"at most {limit} arcs" in graph["description"]
    assert graph["properties"]["edges"]["maxItems"] == limit
    assert (
        graph["properties"]["vertex_count"]["maximum"]
        == MAX_DIRECTED_BOND_RELIABILITY_DECLARED_VERTICES
    )
    probabilities = properties["arc_probabilities"]
    assert probabilities["maxItems"] == limit
    assert "every graph arc exactly once" in probabilities["description"]
    assert "normalized to lexicographic arc order" in probabilities["description"]
    assert "distinct from target" in properties["source"]["description"]
    assert "distinct from source" in properties["target"]["description"]
