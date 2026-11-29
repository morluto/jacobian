"""Tests for directed graph reachability, SCC, condensation, and acyclic order."""

from __future__ import annotations

import json
from itertools import combinations, islice, pairwise, permutations
from typing import Any

import networkx as nx
import pytest
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.graphs.directed._models import (
    MAX_DIRECTED_GRAPH_PARSE_EDGES,
    MAX_DIRECTED_OPERATION_EDGES,
    MAX_DIRECTED_OPERATION_VERTICES,
    AcyclicOrderRequest,
    AcyclicOrderResult,
    CondensationRequest,
    CondensationResult,
    DagLongestPathResult,
    DirectedGraph,
    ReachabilityRequest,
    ReachabilityResult,
    StronglyConnectedComponentsRequest,
    StronglyConnectedComponentsResult,
)
from jacobian.math.graphs.directed.operations import (
    acyclic_order,
    condensation,
    dag_longest_path,
    reachability,
    strongly_connected_components,
    verify_acyclic_order,
    verify_condensation,
    verify_dag_longest_path,
    verify_reachability,
    verify_strongly_connected_components,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _run_reachability(request: ReachabilityRequest) -> ReachabilityResult:
    return reachability(request.graph, request.source)


def _run_components(
    request: StronglyConnectedComponentsRequest,
) -> StronglyConnectedComponentsResult:
    return strongly_connected_components(request.graph)


def _run_condensation(request: CondensationRequest) -> CondensationResult:
    return condensation(request.graph)


def _run_acyclic_order(request: AcyclicOrderRequest) -> AcyclicOrderResult:
    return acyclic_order(request.graph)


def _reachability(graph: dict[str, object], source: int) -> ReachabilityResult:
    return _run_reachability(
        ReachabilityRequest.model_validate({"graph": graph, "source": source})
    )


def _scc(graph: dict[str, object]) -> StronglyConnectedComponentsResult:
    return _run_components(
        StronglyConnectedComponentsRequest.model_validate({"graph": graph})
    )


def _condensation(graph: dict[str, object]) -> CondensationResult:
    return _run_condensation(CondensationRequest.model_validate({"graph": graph}))


def _acyclic_order(graph: dict[str, object]) -> AcyclicOrderResult:
    return _run_acyclic_order(AcyclicOrderRequest.model_validate({"graph": graph}))


def _directed_pairs(edge_count: int) -> list[list[int]]:
    """Distinct loop-free directed pairs over 33 vertices: C(33, 2) = 528."""

    return [list(pair) for pair in islice(combinations(range(33), 2), edge_count)]


# ---------------------------------------------------------------------------
# Reachability
# ---------------------------------------------------------------------------


class TestReachability:
    def test_all_vertices_reachable_in_chain(self) -> None:
        result = _reachability(
            {"vertex_count": 4, "edges": [[0, 1], [1, 2], [2, 3]]},
            0,
        )
        assert result.reachable == (0, 1, 2, 3)
        assert result.unreachable == ()

    def test_unreachable_vertices(self) -> None:
        """Vertices in a separate component should be unreachable."""
        result = _reachability(
            {"vertex_count": 4, "edges": [[0, 1], [2, 3]]},
            0,
        )
        assert result.reachable == (0, 1)
        assert result.unreachable == (2, 3)

    def test_source_always_reachable(self) -> None:
        """The source vertex is reachable even with no outgoing edges."""
        result = _reachability(
            {"vertex_count": 3, "edges": [[0, 1], [1, 2]]},
            2,
        )
        assert result.reachable == (2,)
        assert result.unreachable == (0, 1)

    def test_directed_edges_only_followed_in_one_direction(self) -> None:
        """A directed edge 1 -> 0 does not make 1 reachable from 0."""
        result = _reachability(
            {"vertex_count": 2, "edges": [[1, 0]]},
            0,
        )
        assert result.reachable == (0,)
        assert result.unreachable == (1,)

    def test_source_field_in_result(self) -> None:
        result = _reachability(
            {"vertex_count": 3, "edges": [[0, 1], [1, 2]]},
            1,
        )
        assert result.source == 1
        assert result.reachable == (1, 2)

    def test_edgeless_graph_reaches_only_the_source(self) -> None:
        """An edgeless directed graph is a valid degenerate input."""
        result = _reachability(
            {"vertex_count": 2, "edges": []},
            1,
        )
        assert result.reachable == (1,)
        assert result.unreachable == (0,)

    def test_reachability_above_the_shared_vertex_cap(self) -> None:
        """Vertex counts above 64 stay admitted with sources past index 63."""
        result = _reachability(
            {"vertex_count": 100, "edges": [[63, 64], [64, 99]]},
            63,
        )
        assert result.reachable == (63, 64, 99)
        assert len(result.unreachable) == 97


class TestReachabilityContract:
    def test_rejects_self_loop(self) -> None:
        with pytest.raises(ValidationError):
            ReachabilityRequest.model_validate(
                {"graph": {"vertex_count": 2, "edges": [[0, 0], [0, 1]]}, "source": 0}
            )

    def test_rejects_out_of_range_edge_vertex(self) -> None:
        with pytest.raises(ValidationError):
            ReachabilityRequest.model_validate(
                {"graph": {"vertex_count": 2, "edges": [[0, 3]]}, "source": 0}
            )

    def test_rejects_duplicate_edges(self) -> None:
        with pytest.raises(ValidationError):
            ReachabilityRequest.model_validate(
                {"graph": {"vertex_count": 3, "edges": [[0, 1], [0, 1]]}, "source": 0}
            )

    def test_rejects_out_of_range_source(self) -> None:
        request = ReachabilityRequest.model_validate(
            {"graph": {"vertex_count": 2, "edges": [[0, 1]]}, "source": 5}
        )
        with pytest.raises(OperationDomainValidationError):
            _run_reachability(request)

    def test_rejects_vertex_count_above_the_conservative_fallback(self) -> None:
        graph = DirectedGraph(vertex_count=257, edges=())
        assert graph.vertex_count == 257

        with pytest.raises(OperationDomainValidationError):
            _run_reachability(ReachabilityRequest(graph=graph, source=0))
        with pytest.raises(OperationDomainValidationError):
            _run_components(StronglyConnectedComponentsRequest(graph=graph))
        with pytest.raises(OperationDomainValidationError):
            _run_condensation(CondensationRequest(graph=graph))
        with pytest.raises(OperationDomainValidationError):
            _run_acyclic_order(AcyclicOrderRequest(graph=graph))


# ---------------------------------------------------------------------------
# Strongly connected components
# ---------------------------------------------------------------------------


class TestStronglyConnectedComponents:
    def test_single_cycle_is_one_component(self) -> None:
        """A single cycle covers all vertices in one SCC."""
        result = _scc(
            {"vertex_count": 3, "edges": [[0, 1], [1, 2], [2, 0]]},
        )
        assert result.component_count == 1
        assert result.components == ((0, 1, 2),)

    def test_dag_has_singletons(self) -> None:
        """A DAG has one SCC per vertex."""
        result = _scc(
            {"vertex_count": 3, "edges": [[0, 1], [1, 2]]},
        )
        assert result.component_count == 3
        # Each component is a singleton
        singleton_sizes = {len(c) for c in result.components}
        assert singleton_sizes == {1}

    def test_mixed_cycle_and_singletons(self) -> None:
        result = _scc(
            {"vertex_count": 4, "edges": [[0, 1], [1, 2], [2, 0], [2, 3]]},
        )
        assert result.component_count == 2
        # The non-trivial SCC {0, 1, 2}
        big = next(c for c in result.components if len(c) > 1)
        assert set(big) == {0, 1, 2}
        # The singleton {3}
        singletons = [c for c in result.components if len(c) == 1]
        assert singletons == [(3,)]

    def test_two_separate_cycles(self) -> None:
        result = _scc(
            {"vertex_count": 4, "edges": [[0, 1], [1, 0], [2, 3], [3, 2]]},
        )
        assert result.component_count == 2
        assert {len(c) for c in result.components} == {2}


# ---------------------------------------------------------------------------
# Condensation
# ---------------------------------------------------------------------------


class TestCondensation:
    def test_condensation_of_dag_is_itself(self) -> None:
        """A DAG's condensation has one vertex per original vertex. The
        condensation edges, mapped back through the components, must equal
        the original edge set."""
        edges: list[list[int]] = [[0, 1], [0, 2], [1, 3], [2, 3]]
        graph = {"vertex_count": 4, "edges": edges}
        result = _condensation(graph)
        assert result.vertex_count == 4
        # Each component is a singleton.
        assert all(len(c) == 1 for c in result.components)
        assert len(result.components) == 4
        # Map each condensation vertex to its single original vertex.
        vertex_of = {i: c[0] for i, c in enumerate(result.components)}
        reconstructed = {
            (vertex_of[e.source], vertex_of[e.target]) for e in result.edges
        }
        assert reconstructed == {tuple(e) for e in edges}

    def test_condensation_is_acyclic(self) -> None:
        """The condensation of any directed graph is always a DAG."""
        # Graph with a cycle that reaches a sink.
        graph = {"vertex_count": 4, "edges": [[0, 1], [1, 2], [2, 0], [2, 3]]}
        result = _condensation(graph)
        # Build the condensation as a NetworkX graph and verify acyclicity.
        cond: nx.DiGraph[int] = nx.DiGraph()
        cond.add_nodes_from(range(result.vertex_count))
        cond.add_edges_from((e.source, e.target) for e in result.edges)
        assert nx.is_directed_acyclic_graph(cond)

    def test_condensation_collapse_cycle_into_single_vertex(self) -> None:
        """A single cycle should collapse to one condensation vertex."""
        graph = {"vertex_count": 3, "edges": [[0, 1], [1, 2], [2, 0]]}
        result = _condensation(graph)
        assert result.vertex_count == 1
        assert result.components == ((0, 1, 2),)
        assert result.edges == ()

    def test_condensation_edge_from_cycle_to_sink(self) -> None:
        """Cycle {0,1,2} -> sink {3} should produce one condensation edge."""
        graph = {"vertex_count": 4, "edges": [[0, 1], [1, 2], [2, 0], [2, 3]]}
        result = _condensation(graph)
        assert result.vertex_count == 2
        # Identify which component index is the cycle and which is the sink.
        cycle_idx = next(
            i for i, c in enumerate(result.components) if set(c) == {0, 1, 2}
        )
        sink_idx = next(i for i, c in enumerate(result.components) if set(c) == {3})
        # The edge should go from the cycle to the sink.
        assert (cycle_idx, sink_idx) in {(e.source, e.target) for e in result.edges}


# ---------------------------------------------------------------------------
# Acyclic order (topological sort)
# ---------------------------------------------------------------------------


class TestAcyclicOrder:
    def test_valid_topological_order_for_dag(self) -> None:
        edges: list[list[int]] = [[0, 1], [0, 2], [1, 3], [2, 3]]
        graph = {"vertex_count": 4, "edges": edges}
        result = _acyclic_order(graph)
        assert result.acyclic
        order = result.order
        # Every vertex must appear exactly once.
        assert sorted(order) == [0, 1, 2, 3]
        # The order must respect all edges.
        position = {v: i for i, v in enumerate(order)}
        assert all(position[u] < position[v] for u, v in edges)

    def test_chain_topological_order(self) -> None:
        graph = {"vertex_count": 3, "edges": [[0, 1], [1, 2]]}
        result = _acyclic_order(graph)
        assert result.acyclic
        # The only valid topological order is (0, 1, 2).
        assert result.order == (0, 1, 2)

    def test_cyclic_graph_raises(self) -> None:
        graph = {"vertex_count": 3, "edges": [[0, 1], [1, 2], [2, 0]]}
        result = _acyclic_order(graph)
        assert not result.acyclic
        assert result.order == ()

    def test_two_node_cycle_raises(self) -> None:
        graph = {"vertex_count": 2, "edges": [[0, 1], [1, 0]]}
        result = _acyclic_order(graph)
        assert not result.acyclic
        assert result.order == ()

    def test_single_edge_dag(self) -> None:
        result = _acyclic_order({"vertex_count": 2, "edges": [[0, 1]]})
        assert result.acyclic
        assert result.order == (0, 1)


# ---------------------------------------------------------------------------
# Published direct-operation envelope
# ---------------------------------------------------------------------------


DIRECT_OPERATION_REQUESTS = (
    ReachabilityRequest,
    StronglyConnectedComponentsRequest,
    CondensationRequest,
    AcyclicOrderRequest,
)


class TestDirectOperationEnvelope:
    """Published schemas advertise exactly the direct-operation admission."""

    def test_published_schemas_advertise_the_operation_envelope(self) -> None:
        for request_type in DIRECT_OPERATION_REQUESTS:
            schema = request_type.model_json_schema()
            properties = schema["properties"]
            assert isinstance(properties, dict)
            graph_schema = properties["graph"]
            assert isinstance(graph_schema, dict)
            graph_properties = graph_schema["properties"]
            assert isinstance(graph_properties, dict)
            vertex_count_schema = graph_properties["vertex_count"]
            edges_schema = graph_properties["edges"]
            assert isinstance(vertex_count_schema, dict)
            assert isinstance(edges_schema, dict)
            assert vertex_count_schema["maximum"] == MAX_DIRECTED_OPERATION_VERTICES
            assert edges_schema["maxItems"] == MAX_DIRECTED_OPERATION_EDGES
            assert str(MAX_DIRECTED_OPERATION_VERTICES) in graph_schema["description"]
            assert str(MAX_DIRECTED_OPERATION_EDGES) in graph_schema["description"]

    def test_shared_carrier_schema_stays_free_of_the_operation_caps(self) -> None:
        """The reusable carrier keeps its structural schema without this cap."""

        carrier_properties = DirectedGraph.model_json_schema()["properties"]
        assert "maximum" not in carrier_properties["vertex_count"]
        assert "maxItems" not in carrier_properties["edges"]

    def test_envelope_boundary_is_admitted_by_every_direct_request(self) -> None:
        edgeless = {
            "graph": {"vertex_count": MAX_DIRECTED_OPERATION_VERTICES, "edges": []}
        }
        ReachabilityRequest.model_validate({**edgeless, "source": 0})
        StronglyConnectedComponentsRequest.model_validate(edgeless)
        CondensationRequest.model_validate(edgeless)
        AcyclicOrderRequest.model_validate(edgeless)

        full_envelope_edges = _directed_pairs(MAX_DIRECTED_OPERATION_EDGES)
        full_envelope = {
            "graph": {
                "vertex_count": MAX_DIRECTED_OPERATION_VERTICES,
                "edges": full_envelope_edges,
            }
        }
        assert len(full_envelope_edges) == MAX_DIRECTED_OPERATION_EDGES
        ReachabilityRequest.model_validate({**full_envelope, "source": 0})
        StronglyConnectedComponentsRequest.model_validate(full_envelope)
        CondensationRequest.model_validate(full_envelope)
        AcyclicOrderRequest.model_validate(full_envelope)

    def test_requests_beyond_the_envelope_are_rejected_at_runtime(self) -> None:
        beyond_envelope = [
            {
                "graph": {
                    "vertex_count": MAX_DIRECTED_OPERATION_VERTICES + 1,
                    "edges": [],
                }
            },
            {
                "graph": {
                    "vertex_count": MAX_DIRECTED_OPERATION_VERTICES,
                    "edges": _directed_pairs(MAX_DIRECTED_OPERATION_EDGES + 1),
                }
            },
        ]
        for request in beyond_envelope:
            with pytest.raises(OperationDomainValidationError):
                _run_reachability(
                    ReachabilityRequest.model_validate({**request, "source": 0})
                )
            with pytest.raises(OperationDomainValidationError):
                _run_components(
                    StronglyConnectedComponentsRequest.model_validate(request)
                )
            with pytest.raises(OperationDomainValidationError):
                _run_condensation(CondensationRequest.model_validate(request))
            with pytest.raises(OperationDomainValidationError):
                _run_acyclic_order(AcyclicOrderRequest.model_validate(request))

    def test_reachability_source_schema_matches_the_vertex_envelope(self) -> None:
        """The published source field keeps the operation-wide vertex maximum."""

        source_schema = ReachabilityRequest.model_json_schema()["properties"]["source"]
        assert source_schema["maximum"] == MAX_DIRECTED_OPERATION_VERTICES - 1
        assert "exclusiveMaximum" not in source_schema

        full_graph = {
            "graph": {
                "vertex_count": MAX_DIRECTED_OPERATION_VERTICES,
                "edges": [],
            }
        }
        request = {**full_graph, "source": MAX_DIRECTED_OPERATION_VERTICES - 1}
        accepted = ReachabilityRequest.model_validate(request)
        assert accepted.source == MAX_DIRECTED_OPERATION_VERTICES - 1

        beyond = {**full_graph, "source": MAX_DIRECTED_OPERATION_VERTICES}
        with pytest.raises(ValidationError):
            ReachabilityRequest.model_validate(beyond)

    def test_cross_field_source_check_still_binds_below_the_field_maximum(self) -> None:
        """source < vertex_count stays enforced inside the advertised range."""

        small_graph = {"graph": {"vertex_count": 4, "edges": []}}
        with pytest.raises(OperationDomainValidationError):
            _run_reachability(
                ReachabilityRequest.model_validate({**small_graph, "source": 4})
            )
        with pytest.raises(OperationDomainValidationError):
            _run_reachability(
                ReachabilityRequest.model_validate({**small_graph, "source": 255})
            )


class TestCarrierParseEnvelope:
    """The carrier rejects oversized edge lists before structural scanning.

    A near-10 MiB payload of distinct valid arcs must fail on the carrier's
    parse-safety envelope instead of paying the full duplicate-detecting
    scan, and the envelope must stay far above every consumer's admission.
    """

    def test_oversized_valid_arcs_reject_before_deep_validation(self) -> None:
        arc_count = 250_000
        edges = [[index, index + 1] for index in range(arc_count)]
        edges.append([0, 1])
        edges.append([1, 1])

        with pytest.raises(ValidationError) as excinfo:
            DirectedGraph.model_validate(
                {"vertex_count": arc_count + 2, "edges": edges}
            )

        message = str(excinfo.value)
        assert "parse-safety envelope" in message
        assert "unique" not in message
        assert "self-loops" not in message

    def test_oversized_rejection_precedes_nested_row_materialization(self) -> None:
        """The envelope fires on the raw sequence before any row is coerced.

        Every oversized row is deliberately not even an edge tuple, so an
        after-validator placement would fail with coercion errors instead of
        the parse-safety envelope.
        """
        edges = ["not-an-edge"] * (MAX_DIRECTED_GRAPH_PARSE_EDGES + 1)

        with pytest.raises(ValidationError) as excinfo:
            DirectedGraph.model_validate({"vertex_count": 2, "edges": edges})

        message = str(excinfo.value)
        assert "parse-safety envelope" in message
        assert excinfo.value.errors(include_url=False)[0]["type"] == (
            "graph.edge_list_parse_envelope_exceeded"
        )
        assert len(excinfo.value.errors(include_url=False)) == 1

    def test_oversized_rejection_covers_every_request_consumer(self) -> None:
        edges = [
            [index % 97, (index + 1) % 97]
            for index in range(MAX_DIRECTED_GRAPH_PARSE_EDGES + 1)
        ]
        for request_type in DIRECT_OPERATION_REQUESTS:
            payload: dict[str, object] = {"graph": {"vertex_count": 97, "edges": edges}}
            if request_type is ReachabilityRequest:
                payload["source"] = 0
            with pytest.raises(ValidationError) as excinfo:
                request_type.model_validate_json(json.dumps(payload))
            assert "parse-safety envelope" in str(excinfo.value)

    def test_envelope_boundary_remains_structurally_valid(self) -> None:
        vertex_count = MAX_DIRECTED_GRAPH_PARSE_EDGES + 1
        edges = [[index, index + 1] for index in range(MAX_DIRECTED_GRAPH_PARSE_EDGES)]
        accepted = DirectedGraph.model_validate(
            {"vertex_count": vertex_count, "edges": edges}
        )
        assert len(accepted.edges) == MAX_DIRECTED_GRAPH_PARSE_EDGES

    def test_operation_admission_still_rejects_below_the_parse_envelope(self) -> None:
        edges = _directed_pairs(MAX_DIRECTED_OPERATION_EDGES + 1)
        request = StronglyConnectedComponentsRequest.model_validate(
            {"graph": {"vertex_count": 33, "edges": edges}}
        )
        with pytest.raises(OperationDomainValidationError) as excinfo:
            _run_components(request)
        message = str(excinfo.value)
        assert "supports at most 512 edges" in message
        assert "parse-safety envelope" not in message

    def test_envelope_dwarfs_the_direct_operation_admission(self) -> None:
        assert MAX_DIRECTED_GRAPH_PARSE_EDGES > 64 * MAX_DIRECTED_OPERATION_EDGES


# ---------------------------------------------------------------------------
# Consumer-side claim verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("source", [False, 1.0, 0.5, -1, 3])
def test_native_reachability_requires_an_integer_vertex(source: Any) -> None:
    graph = DirectedGraph(vertex_count=3, edges=((0, 1),))
    with pytest.raises(OperationDomainValidationError) as raised:
        reachability(graph, source)
    assert raised.value.errors()[0]["loc"] == ("source",)
    assert not verify_reachability(
        reachability(graph, 0).model_copy(update={"source": source})
    )


@pytest.mark.parametrize(
    "update",
    [
        {"edges": ((0, 3),)},
        {"edges": ((False, 1),)},
        {"edges": ((0, 1), (0, 1))},
        {"edges": ([0, 1],)},
        {"vertex_count": False},
        {"vertex_count": 0},
    ],
)
def test_native_traversal_admits_the_retained_graph(update: dict[str, Any]) -> None:
    graph = DirectedGraph(vertex_count=3, edges=((0, 1),))
    invalid = graph.model_copy(update=update)
    with pytest.raises(OperationDomainValidationError):
        dag_longest_path(invalid)
    assert not verify_dag_longest_path(
        dag_longest_path(graph).model_copy(update={"source": invalid})
    )


def test_claims_require_complete_partitions_and_path_witnesses() -> None:
    graph = DirectedGraph(vertex_count=3, edges=((0, 1),))
    reach = reachability(graph, 0)
    assert not verify_reachability(
        reach.model_copy(update={"reachable": (False, True)})
    )
    scc = strongly_connected_components(graph)
    assert not verify_strongly_connected_components(
        scc.model_copy(update={"components": (*scc.components, scc.components[0])})
    )
    quotient = condensation(graph)
    assert not verify_condensation(
        quotient.model_copy(update={"edges": quotient.edges * 2})
    )
    assert not verify_acyclic_order(
        acyclic_order(graph).model_copy(update={"order": (0, 1)})
    )
    assert not verify_acyclic_order(
        acyclic_order(graph).model_copy(update={"acyclic": 1})
    )
    longest = dag_longest_path(graph)
    for path in ((99,), (0,), (False, True)):
        assert not verify_dag_longest_path(longest.model_copy(update={"path": path}))


def test_longest_path_witness_against_all_three_vertex_digraphs() -> None:
    vertices = range(3)
    arcs = tuple(permutations(vertices, 2))
    for mask in range(1 << len(arcs)):
        edges = tuple(edge for i, edge in enumerate(arcs) if mask & (1 << i))
        graph = DirectedGraph(vertex_count=3, edges=edges)
        result = dag_longest_path(graph)
        cyclic = any(
            all((p[i - 1], p[i]) in edges for i in range(len(p)))
            for size in (2, 3)
            for p in permutations(vertices, size)
        )
        if cyclic:
            assert result.status == "NOT_APPLICABLE"
        else:
            paths = [
                p
                for size in range(1, 4)
                for p in permutations(vertices, size)
                if all(edge in edges for edge in pairwise(p))
            ]
            expected = min(paths, key=lambda p: (-len(p), p))
            assert result.status == "ACYCLIC"
            assert (result.maximum_edge_count, result.path) == (
                len(expected) - 1,
                expected,
            )
        assert verify_dag_longest_path(result)


class TestClaimVerification:
    def test_serialized_claims_retain_graph_and_reject_forgery(self) -> None:
        graph = DirectedGraph(
            vertex_count=4,
            edges=((0, 1), (1, 2), (2, 3)),
        )

        reachability_claim = ReachabilityResult.model_validate_json(
            reachability(graph, 0).model_dump_json()
        )
        assert reachability_claim.graph == graph
        assert verify_reachability(reachability_claim)
        forged_reachability = reachability_claim.model_copy(
            update={"reachable": (0, 2), "unreachable": (1, 3)}
        )
        assert not verify_reachability(forged_reachability)

        scc_claim = StronglyConnectedComponentsResult.model_validate_json(
            strongly_connected_components(graph).model_dump_json()
        )
        assert scc_claim.graph == graph
        assert verify_strongly_connected_components(scc_claim)
        forged_scc = scc_claim.model_copy(update={"components": ((0, 1), (2,), (3,))})
        assert not verify_strongly_connected_components(forged_scc)

        condensation_claim = CondensationResult.model_validate_json(
            condensation(graph).model_dump_json()
        )
        assert condensation_claim.graph == graph
        assert verify_condensation(condensation_claim)
        forged_condensation = condensation_claim.model_copy(update={"edges": ()})
        assert not verify_condensation(forged_condensation)

        order_claim = AcyclicOrderResult.model_validate_json(
            acyclic_order(graph).model_dump_json()
        )
        assert order_claim.graph == graph
        assert verify_acyclic_order(order_claim)
        forged_order = order_claim.model_copy(update={"order": (0, 2, 1, 3)})
        assert not verify_acyclic_order(forged_order)

        longest_claim = dag_longest_path(graph)
        assert verify_dag_longest_path(
            DagLongestPathResult.model_validate_json(longest_claim.model_dump_json())
        )
        forged_longest = longest_claim.model_copy(
            update={"maximum_edge_count": 1, "path": (0, 1)}
        )
        assert not verify_dag_longest_path(forged_longest)


# ---------------------------------------------------------------------------
# Cross-consistency
# ---------------------------------------------------------------------------


class TestCrossConsistency:
    def test_scc_count_matches_condensation_vertex_count(self) -> None:
        """The condensation vertex count equals the SCC component count."""
        graph = {"vertex_count": 4, "edges": [[0, 1], [1, 2], [2, 0], [2, 3]]}
        scc_result = _scc(graph)
        cond_result = _condensation(graph)
        assert scc_result.component_count == cond_result.vertex_count

    def test_condensation_components_match_scc_components(self) -> None:
        """The condensation's components should match the SCC components."""
        graph = {"vertex_count": 4, "edges": [[0, 1], [1, 2], [2, 0], [2, 3]]}
        scc_result = _scc(graph)
        cond_result = _condensation(graph)
        scc_as_sets = {frozenset(c) for c in scc_result.components}
        cond_as_sets = {frozenset(c) for c in cond_result.components}
        assert scc_as_sets == cond_as_sets


def test_singleton_condensation_composes_with_directed_operations() -> None:
    source = DirectedGraph(vertex_count=3, edges=((0, 1), (1, 2), (2, 0)))
    condensed = condensation(source)
    graph = DirectedGraph.model_validate_json(
        json.dumps(
            {
                "vertex_count": condensed.vertex_count,
                "edges": [(edge.source, edge.target) for edge in condensed.edges],
            }
        )
    )
    assert condensed.components == ((0, 1, 2),)
    order = acyclic_order(graph)
    assert order.acyclic and order.order == (0,)
    assert strongly_connected_components(graph).components == ((0,),)
    assert condensation(graph).components == ((0,),)
    reached = reachability(graph, 0)
    assert reached.reachable == (0,) and reached.unreachable == ()
    assert dag_longest_path(graph).path == (0,)
