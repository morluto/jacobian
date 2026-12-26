"""Exact directed bond-reliability operation contracts."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from importlib import import_module
from typing import cast

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.graphs.directed._models import (
    MAX_DIRECTED_GRAPH_PARSE_EDGES,
    DirectedGraph,
)
from jacobian.math.probability._directed_bond_reliability import (
    MAX_DIRECTED_BOND_RELIABILITY_ARCS,
    MAX_DIRECTED_BOND_RELIABILITY_DECLARED_VERTICES,
    MAX_DIRECTED_BOND_RELIABILITY_LOGICAL_WORK,
    MAX_DIRECTED_BOND_RELIABILITY_RELEVANT_VERTICES,
    MAX_DIRECTED_BOND_RELIABILITY_STATES,
    DirectedBondConnectionProbabilityRequest,
    DirectedBondConnectionProbabilityResult,
    DirectedBondConnectionProbabilitySource,
    DirectedBondReliabilityArcProbability,
    _directed_bond_connection_probability,
)


def _request(
    *,
    vertex_count: int,
    arcs: tuple[tuple[int, int], ...],
    probabilities: tuple[Fraction, ...],
    source: int,
    target: int,
) -> DirectedBondConnectionProbabilityRequest:
    return DirectedBondConnectionProbabilityRequest(
        graph=DirectedGraph(vertex_count=vertex_count, edges=arcs),
        arc_probabilities=tuple(
            DirectedBondReliabilityArcProbability(
                arc=arc,
                open_probability=CanonicalRational.from_fraction(probability),
            )
            for arc, probability in zip(arcs, probabilities, strict=True)
        ),
        source=source,
        target=target,
    )


def _probability(result: DirectedBondConnectionProbabilityResult) -> Fraction:
    return result.connection_probability.as_fraction()


@pytest.mark.parametrize(("size", "u", "v"), [(2, 0, 1), (17, 3, 16), (100, 63, 64)])
def test_single_directed_arc_has_its_open_probability(
    size: int, u: int, v: int
) -> None:
    result = _directed_bond_connection_probability(
        _request(
            vertex_count=size,
            arcs=((u, v),),
            probabilities=(Fraction(2, 7),),
            source=u,
            target=v,
        )
    )
    assert _probability(result) == Fraction(2, 7)
    assert result.visited_states == 2
    assert [
        (r.open_arcs, r.source_reaches_target, r.state_probability.as_fraction())
        for r in result.states
    ] == [((), False, Fraction(5, 7)), (((u, v),), True, Fraction(2, 7))]


def test_reverse_arc_does_not_create_forward_directed_connection() -> None:
    result = _directed_bond_connection_probability(
        _request(
            vertex_count=2,
            arcs=((1, 0),),
            probabilities=(Fraction(1, 1),),
            source=0,
            target=1,
        )
    )

    assert _probability(result) == 0
    assert all(not state.source_reaches_target for state in result.states)


def test_independent_directed_routes_use_exact_union_mass() -> None:
    result = _directed_bond_connection_probability(
        _request(
            vertex_count=4,
            arcs=((0, 1), (1, 3), (0, 2), (2, 3)),
            probabilities=(
                Fraction(1, 2),
                Fraction(2, 3),
                Fraction(3, 4),
                Fraction(4, 5),
            ),
            source=0,
            target=3,
        )
    )

    assert _probability(result) == Fraction(11, 15)
    assert (
        sum(
            (state.state_probability.as_fraction() for state in result.states),
            Fraction(),
        )
        == 1
    )


def test_reversing_terminals_changes_the_directed_event() -> None:
    request = _request(
        vertex_count=2,
        arcs=((0, 1), (1, 0)),
        probabilities=(Fraction(2, 3), Fraction(3, 5)),
        source=0,
        target=1,
    )
    reverse = _request(
        vertex_count=2,
        arcs=((0, 1), (1, 0)),
        probabilities=(Fraction(2, 3), Fraction(3, 5)),
        source=1,
        target=0,
    )

    assert _probability(_directed_bond_connection_probability(request)) == Fraction(
        2, 3
    )
    assert _probability(_directed_bond_connection_probability(reverse)) == Fraction(
        3, 5
    )


def test_component_order_is_canonical_and_does_not_change_result() -> None:
    canonical = _request(
        vertex_count=3,
        arcs=((0, 1), (1, 2)),
        probabilities=(Fraction(2, 3), Fraction(3, 5)),
        source=0,
        target=2,
    )
    permuted = _request(
        vertex_count=3,
        arcs=((1, 2), (0, 1)),
        probabilities=(Fraction(3, 5), Fraction(2, 3)),
        source=0,
        target=2,
    )

    expected = _directed_bond_connection_probability(canonical)
    actual = _directed_bond_connection_probability(permuted)
    assert _probability(actual) == Fraction(2, 5)
    assert actual == expected
    assert actual.source.graph.edges == ((0, 1), (1, 2))


def test_successful_compute_enumerates_each_arc_subset_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trusted result construction does not replay the complete state ledger."""

    reliability_module = import_module(
        "jacobian.math.probability._directed_bond_reliability"
    )

    request = _request(
        vertex_count=4,
        arcs=((0, 1), (0, 2), (1, 3), (2, 3)),
        probabilities=(Fraction(1, 2),) * 4,
        source=0,
        target=3,
    )
    call_count = 0
    original = cast(Callable[..., bool], reliability_module._directed_path_exists)

    def counted(**kwargs: object) -> bool:
        nonlocal call_count
        call_count += 1
        return original(**kwargs)

    monkeypatch.setattr(reliability_module, "_directed_path_exists", counted)
    assert _probability(_directed_bond_connection_probability(request)) == Fraction(
        7, 16
    )

    assert call_count == 1 << len(request.graph.edges)


def test_large_exact_probability_products_are_not_rejected_by_json_size() -> None:
    arcs = tuple((index, index + 1) for index in range(12))
    large_denominator = int("9" * 128)
    large_probability = Fraction(large_denominator - 1, large_denominator)
    request = _request(
        vertex_count=13,
        arcs=arcs,
        probabilities=(large_probability,) * len(arcs),
        source=0,
        target=12,
    )
    result = _directed_bond_connection_probability(request)
    assert result.visited_states == 4096
    assert (
        result.states[0].state_probability.as_fraction()
        == (1 - large_probability) ** 12
    )
    assert (
        result.states[-1].state_probability.as_fraction()
        == _probability(result)
        == large_probability**12
    )


def test_zero_and_one_probabilities_keep_complete_state_convention() -> None:
    result = _directed_bond_connection_probability(
        _request(
            vertex_count=3,
            arcs=((0, 1), (1, 2)),
            probabilities=(Fraction(1), Fraction()),
            source=0,
            target=2,
        )
    )

    assert _probability(result) == 0
    assert result.visited_states == 4
    assert tuple(state.state_index for state in result.states) == (0, 1, 2, 3)

    assert [s.state_probability.as_fraction() for s in result.states] == [0, 1, 0, 0]
    assert [s.source_reaches_target for s in result.states] == [
        False,
        False,
        False,
        True,
    ]


@pytest.mark.parametrize(
    "size", [2, 257, 1_000_000, MAX_DIRECTED_BOND_RELIABILITY_DECLARED_VERTICES]
)
def test_edgeless_graph_preserves_one_state_and_declared_size(size: int) -> None:
    result = _directed_bond_connection_probability(
        _request(
            vertex_count=size, arcs=(), probabilities=(), source=0, target=size - 1
        )
    )
    assert result.source.graph.vertex_count == size
    assert _probability(result) == 0
    assert result.arc_count == 0
    assert result.visited_states == 1
    assert [
        (
            s.state_index,
            s.open_arcs,
            s.source_reaches_target,
            s.state_probability.as_fraction(),
        )
        for s in result.states
    ] == [(0, (), False, Fraction(1))]
    assert (
        DirectedBondConnectionProbabilityResult.model_validate_json(
            result.model_dump_json()
        )
        == result
    )


def test_disjoint_arcs_and_outside_terminals_fill_the_work_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arcs = tuple((2 * index, 2 * index + 1) for index in range(12))
    vertex_count = MAX_DIRECTED_BOND_RELIABILITY_RELEVANT_VERTICES
    request = _request(
        vertex_count=vertex_count,
        arcs=arcs,
        probabilities=(Fraction(1, 2),) * len(arcs),
        source=vertex_count - 2,
        target=vertex_count - 1,
    )
    result = _directed_bond_connection_probability(request)
    assert result.arc_count == MAX_DIRECTED_BOND_RELIABILITY_ARCS
    assert result.visited_states == MAX_DIRECTED_BOND_RELIABILITY_STATES
    assert all(not state.source_reaches_target for state in result.states)
    assert _probability(result) == 0
    replay = DirectedBondConnectionProbabilityResult.model_validate_json(
        result.model_dump_json()
    )
    assert replay == result
    monkeypatch.setattr(
        import_module("jacobian.math.probability._directed_bond_reliability"),
        "MAX_DIRECTED_BOND_RELIABILITY_LOGICAL_WORK",
        MAX_DIRECTED_BOND_RELIABILITY_LOGICAL_WORK - 1,
    )
    with pytest.raises(OperationDomainValidationError, match="work budget"):
        _directed_bond_connection_probability(request)


def test_declared_vertex_admission_rejects_one_past_the_label_bound() -> None:
    """The scalar transport ceiling, not traversal work, caps vertex labels."""

    request = _request(
        vertex_count=MAX_DIRECTED_BOND_RELIABILITY_DECLARED_VERTICES + 1,
        arcs=(),
        probabilities=(),
        source=0,
        target=1,
    )
    with pytest.raises(OperationDomainValidationError):
        _directed_bond_connection_probability(request)


class TestPublishedBondReliabilityEnvelope:
    """Published schemas advertise the bond-reliability graph envelope."""

    def test_request_and_source_schemas_project_the_arc_and_vertex_bounds(
        self,
    ) -> None:
        for model_type in (
            DirectedBondConnectionProbabilityRequest,
            DirectedBondConnectionProbabilitySource,
        ):
            graph_schema = model_type.model_json_schema()["properties"]["graph"]
            assert (
                graph_schema["properties"]["edges"]["maxItems"]
                == MAX_DIRECTED_BOND_RELIABILITY_ARCS
            )
            assert (
                graph_schema["properties"]["vertex_count"]["maximum"]
                == MAX_DIRECTED_BOND_RELIABILITY_DECLARED_VERTICES
            )
            assert "relevant vertices" in graph_schema["description"]
            assert "work budget" not in graph_schema["description"]

    def test_shared_carrier_schema_stays_free_of_the_reliability_caps(self) -> None:
        carrier_properties = DirectedGraph.model_json_schema()["properties"]
        assert "maxItems" not in carrier_properties["edges"]
        assert "maximum" not in carrier_properties["vertex_count"]

    def test_carrier_parse_envelope_cannot_bind_reliability_admission(self) -> None:
        """The shared parse guard sits orders of magnitude above 12 arcs."""

        assert (
            MAX_DIRECTED_GRAPH_PARSE_EDGES > 1000 * MAX_DIRECTED_BOND_RELIABILITY_ARCS
        )

    def test_one_arc_over_the_admission_bound_has_a_structured_error(self) -> None:
        schema_max_items = DirectedBondConnectionProbabilityRequest.model_json_schema()[
            "properties"
        ]["graph"]["properties"]["edges"]["maxItems"]
        assert schema_max_items == MAX_DIRECTED_BOND_RELIABILITY_ARCS
        arcs = tuple(
            (index, index + 1)
            for index in range(MAX_DIRECTED_BOND_RELIABILITY_ARCS + 1)
        )
        with pytest.raises(ValidationError) as raised:
            _request(
                vertex_count=len(arcs) + 1,
                arcs=arcs,
                probabilities=(Fraction(1, 2),) * len(arcs),
                source=0,
                target=len(arcs),
            )
        (error,) = raised.value.errors()
        assert error["type"] == "too_long"
        assert error["loc"] == ("arc_probabilities",)
        assert error["ctx"] == {
            "field_type": "Tuple",
            "max_length": MAX_DIRECTED_BOND_RELIABILITY_ARCS,
            "actual_length": MAX_DIRECTED_BOND_RELIABILITY_ARCS + 1,
        }
