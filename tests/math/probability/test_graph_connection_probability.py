"""Exact undirected terminal-reliability operation contracts."""

from __future__ import annotations

import json
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from tests.error_assertions import error_code

from jacobian._exact import CanonicalRational
from jacobian.math.graphs.values import (
    MAX_ENCODED_SIMPLE_GRAPH_VERTICES,
    SimpleUndirectedGraph,
)
from jacobian.math.probability._graph_connection_probability import (
    GRAPH_CONNECTION_PROBABILITY_OPERATION,
    GraphConnectionProbabilityRequest,
    GraphConnectionProbabilityResult,
    GraphReliabilityEdgeProbability,
    GraphReliabilitySource,
    compute_graph_connection_probability,
    verify_graph_connection_probability,
)


def test_operation_preserves_the_complete_triangle_ledger() -> None:
    """The catalog operation still parses and projects its canonical wire result."""

    operation = GRAPH_CONNECTION_PROBABILITY_OPERATION
    payload = operation.examples[0].input

    request = operation.request_type.model_validate_json(json.dumps(payload))
    result = operation.run(request)
    reparsed = operation.result_type.model_validate_json(result.model_dump_json())

    assert operation.operation_id == (
        "probability.graph_reliability.connection_probability.compute"
    )
    assert result.connection_probability.as_fraction() == Fraction(5, 8)
    assert result.visited_states == 8
    assert [s.state_index for s in result.states if s.terminals_connected] == [
        2,
        3,
        5,
        6,
        7,
    ]
    assert [s.state_probability.as_fraction() for s in result.states] == [
        Fraction(1, 8)
    ] * 8
    assert reparsed == result
    assert result.source.graph == request.graph
    assert verify_graph_connection_probability(reparsed)
    assert not verify_graph_connection_probability(
        reparsed.model_copy(update={"connection_probability": {"num": "0", "den": "1"}})
    )


def test_probability_domain_is_admitted_at_operation_time() -> None:
    graph = SimpleUndirectedGraph(vertices=("a", "b"), edges=(("a", "b"),))
    request = GraphConnectionProbabilityRequest(
        graph=graph,
        edge_probabilities=(
            GraphReliabilityEdgeProbability(
                edge=("a", "b"), open_probability=CanonicalRational(num=2, den=1)
            ),
        ),
        terminals=("a", "b"),
    )

    with pytest.raises(ValueError) as exc_info:
        GRAPH_CONNECTION_PROBABILITY_OPERATION.run(request)
    assert (
        error_code(exc_info.value) == "probability.graph_reliability.probability_range"
    )


def test_empty_edge_axis_is_retained_and_verifiable() -> None:
    request = GraphConnectionProbabilityRequest(
        graph=SimpleUndirectedGraph(vertices=("a", "b"), edges=()),
        edge_probabilities=(),
        terminals=("a", "b"),
    )
    result = compute_graph_connection_probability(
        GraphReliabilitySource.model_validate(request.model_dump())
    )

    assert result.connection_probability.as_fraction() == Fraction(0)
    assert result.edge_count == 0
    assert result.states[0].open_edge_indices == ()
    decoded = type(result).model_validate_json(result.model_dump_json())
    assert decoded == result
    assert verify_graph_connection_probability(decoded)


def _one_edge(
    vertices: tuple[str, ...] = ("a", "b"),
    terminals: tuple[str, str] = ("a", "b"),
) -> GraphConnectionProbabilityResult:
    edge = ("a", "b")
    return compute_graph_connection_probability(
        GraphReliabilitySource(
            graph=SimpleUndirectedGraph(vertices=vertices, edges=(edge,)),
            edge_probabilities=(
                GraphReliabilityEdgeProbability(
                    edge=edge, open_probability=CanonicalRational(num=1, den=2)
                ),
            ),
            terminals=terminals,
        )
    )


@pytest.fixture(scope="module")
def disconnected_ledger_json() -> str:
    result = _one_edge(("a", "b", "c", "d"), ("c", "d"))
    assert result.connection_probability.num == 0
    return result.model_dump_json()


@pytest.mark.property
@given(
    delta=st.fractions(min_value=Fraction(1, 100), max_value=10, max_denominator=100),
    reverse=st.booleans(),
)
def test_state_masses_must_be_probabilities_even_when_the_total_is_one(
    disconnected_ledger_json: str, delta: Fraction, reverse: bool
) -> None:
    payload = json.loads(disconnected_ledger_json)
    masses = (-delta, 1 + delta)
    for row, mass in zip(
        payload["states"], reversed(masses) if reverse else masses, strict=True
    ):
        row["state_probability"] = {
            "num": str(mass.numerator),
            "den": str(mass.denominator),
        }

    with pytest.raises(ValidationError) as exc_info:
        GraphConnectionProbabilityResult.model_validate_json(json.dumps(payload))
    assert {
        error["loc"]
        for error in exc_info.value.errors()
        if error["type"] == "probability.model_invariant"
        and "state probability must lie in [0, 1]" in error["msg"]
    } == {("states", 0), ("states", 1)}


@pytest.mark.parametrize("field", ["num", "den"])
def test_edge_probability_wire_digit_bound(field: str) -> None:
    components = {"num": "1", "den": "1"}
    payload = {"edge": ["a", "b"], "open_probability": components}
    components[field] = "1" * 128
    assert GraphReliabilityEdgeProbability.model_validate_json(
        json.dumps(payload)
    ).edge == ("a", "b")
    for width in (129, 4301):
        components[field] = "1" * width
        with pytest.raises(ValidationError) as exc_info:
            GraphReliabilityEdgeProbability.model_validate_json(json.dumps(payload))
        (error,) = exc_info.value.errors()
        assert error["type"] == "value_error"
        assert (
            "graph reliability edge probability exceeds the 128-digit bound"
            in error["msg"]
        )


def test_verifier_checks_native_ledger_scalars_and_edge_membership() -> None:
    result = _one_edge()
    assert verify_graph_connection_probability(result)
    for field, alias in (("edge_count", True), ("visited_states", 2.0)):
        assert not verify_graph_connection_probability(
            result.model_copy(update={field: alias})
        )

    closed, opened = result.states
    for update in (
        {"state_index": True},
        {"open_edge_indices": (False,)},
        {"open_edge_indices": ()},
        {"terminals_connected": 1},
        {
            "state_probability": opened.state_probability.model_copy(
                update={"num": True}
            )
        },
        {"state_probability": opened.state_probability.model_copy(update={"den": 2.0})},
        {"state_probability": CanonicalRational(num=1, den=3)},
    ):
        forged = opened.model_copy(update=update)
        assert not verify_graph_connection_probability(
            result.model_copy(update={"states": (closed, forged)})
        )
    forged_probability = result.connection_probability.model_copy(update={"num": True})
    assert not verify_graph_connection_probability(
        result.model_copy(update={"connection_probability": forged_probability})
    )


def test_isolated_vertices_do_not_change_edge_subset_masses_or_connectivity() -> None:
    vertices = (
        "a",
        "b",
        *(f"i{i}" for i in range(MAX_ENCODED_SIMPLE_GRAPH_VERTICES - 2)),
    )
    ordinary = _one_edge()
    padded = _one_edge(vertices)
    assert padded.source.graph.vertices == vertices
    assert padded.states == ordinary.states
    assert padded.connection_probability == ordinary.connection_probability
    disconnected = _one_edge(vertices, ("a", vertices[-1]))
    assert disconnected.connection_probability.num == 0
    assert all(not row.terminals_connected for row in disconnected.states)
    assert tuple(row.state_probability for row in disconnected.states) == tuple(
        row.state_probability for row in padded.states
    )
