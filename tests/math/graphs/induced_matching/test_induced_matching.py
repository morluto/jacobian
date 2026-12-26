"""Maximum induced matching tests."""

import json
from dataclasses import replace
from itertools import combinations
from typing import Any

import pytest
from pydantic import ValidationError

from jacobian._execution import OperationBackendError
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.graphs import _independence_z3
from jacobian.math.graphs.induced_matching._models import MaximumInducedMatchingResult
from jacobian.math.graphs.induced_matching.operations import maximum_induced_matching
from jacobian.math.graphs.values import SimpleUndirectedGraph
from jacobian.process import BoundedProcessResult, run_bounded_process


def test_path_five_has_two_edge_induced_matching() -> None:
    graph = SimpleUndirectedGraph(
        vertices=("0", "1", "2", "3", "4"),
        edges=(("0", "1"), ("1", "2"), ("2", "3"), ("3", "4")),
    )
    result = maximum_induced_matching(graph)
    assert result.status == "EXACT"
    assert result.cardinality == result.lower_bound == result.upper_bound == 2
    assert result.selected_edge_ids == ("e0", "e3")
    assert result.induced_endpoint_graph.edges == (("0", "1"), ("3", "4"))


def test_empty_graph_has_empty_induced_matching() -> None:
    graph = SimpleUndirectedGraph(vertices=("v",), edges=())
    result = maximum_induced_matching(graph)
    assert result.cardinality == 0
    assert result.selected_edge_ids == ()
    assert result.induced_endpoint_graph.vertices == ()


def test_source_edge_and_endpoint_axes_ignore_input_row_order() -> None:
    graph = SimpleUndirectedGraph(
        vertices=("f", "e", "d", "c", "b", "a"),
        edges=(("e", "f"), ("a", "b"), ("c", "d")),
    )
    result = maximum_induced_matching(graph)
    expected = (("a", "b"), ("c", "d"), ("e", "f"))
    assert tuple(binding.edge_id for binding in result.source_edges) == (
        "e0",
        "e1",
        "e2",
    )
    assert tuple(binding.endpoints for binding in result.source_edges) == expected
    assert result.selected_edge_ids == ("e0", "e1", "e2")
    assert result.induced_endpoint_graph.vertices == tuple("abcdef")
    assert result.induced_endpoint_graph.edges == expected


def test_lexicographically_smallest_maximum_witness_is_returned() -> None:
    # A six-vertex path has maximum induced matchings (e0,e3), (e0,e4), and
    # (e1,e4); the first edge-ID family is the canonical tie-break.
    graph = SimpleUndirectedGraph(
        vertices=tuple(str(index) for index in range(6)),
        edges=tuple((str(index), str(index + 1)) for index in range(5)),
    )
    result = maximum_induced_matching(graph)
    assert result.status == "EXACT"
    assert result.selected_edge_ids == ("e0", "e3")


def test_lexicographic_tie_break_handles_double_digit_edge_ids() -> None:
    graph = SimpleUndirectedGraph(
        vertices=tuple(str(index) for index in range(7)),
        edges=(
            ("0", "2"),
            ("0", "3"),
            ("0", "4"),
            ("1", "3"),
            ("1", "4"),
            ("1", "5"),
            ("1", "6"),
            ("2", "3"),
            ("3", "4"),
            ("3", "6"),
            ("4", "5"),
            ("5", "6"),
        ),
    )
    result = maximum_induced_matching(graph)
    assert result.cardinality == 2
    assert result.selected_edge_ids == ("e0", "e11")


def test_worker_cannot_substitute_a_later_maximum_induced_matching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = SimpleUndirectedGraph(
        vertices=("a", "b", "c"), edges=(("a", "b"), ("b", "c"))
    )
    # The edges share b, so both single-edge matchings are maximum and e0 is first.
    genuine = maximum_induced_matching(graph)
    assert genuine.cardinality == 1 and genuine.selected_edge_ids == ("e0",)

    def substitute_witness(*args: Any, **kwargs: Any) -> BoundedProcessResult:
        completed = run_bounded_process(*args, **kwargs)
        assert completed.returncode == 0
        claim = json.loads(completed.stdout)["result"]
        claim["witness"] = [1]
        return replace(completed, stdout=encode_worker_result_frame(claim))

    monkeypatch.setattr(_independence_z3, "run_bounded_process", substitute_witness)
    with pytest.raises(OperationBackendError):
        maximum_induced_matching(graph)


def test_complete_bipartite_graph_has_one_edge_induced_matching() -> None:
    graph = SimpleUndirectedGraph(
        vertices=("a0", "a1", "b0", "b1"),
        edges=(("a0", "b0"), ("a0", "b1"), ("a1", "b0"), ("a1", "b1")),
    )
    result = maximum_induced_matching(graph)
    assert result.status == "EXACT"
    assert result.cardinality == 1
    assert result.selected_edge_ids == ("e0",)
    assert result.induced_endpoint_graph.edges == (("a0", "b0"),)


def test_cycle_and_star_have_the_expected_induced_matching_numbers() -> None:
    cycle = SimpleUndirectedGraph(
        vertices=("0", "1", "2", "3", "4"),
        edges=(
            ("0", "1"),
            ("0", "4"),
            ("1", "2"),
            ("2", "3"),
            ("3", "4"),
        ),
    )
    star = SimpleUndirectedGraph(
        vertices=("c", "a", "b", "d"),
        edges=(("a", "c"), ("b", "c"), ("c", "d")),
    )
    assert maximum_induced_matching(cycle).cardinality == 1
    assert maximum_induced_matching(star).cardinality == 1


def test_small_graph_matches_exhaustive_edge_subset_enumeration() -> None:
    graph = SimpleUndirectedGraph(
        vertices=("0", "1", "2", "3", "4"),
        edges=(
            ("0", "1"),
            ("0", "2"),
            ("1", "2"),
            ("1", "3"),
            ("2", "4"),
        ),
    )
    feasible_sizes: list[int] = []
    for size in range(len(graph.edges) + 1):
        for selected_edges in combinations(graph.edges, size):
            endpoints = {vertex for edge in selected_edges for vertex in edge}
            if len(endpoints) != 2 * size:
                continue
            induced_edges = tuple(
                edge
                for edge in graph.edges
                if edge[0] in endpoints and edge[1] in endpoints
            )
            if induced_edges == selected_edges:
                feasible_sizes.append(size)
    result = maximum_induced_matching(graph)
    assert result.status == "EXACT"
    assert result.cardinality == max(feasible_sizes)


def test_disjoint_union_additivity_and_complete_endpoint_subgraph() -> None:
    graph = SimpleUndirectedGraph(
        vertices=("a", "b", "c", "d", "e", "f"),
        edges=(("a", "b"), ("c", "d"), ("d", "e"), ("e", "f")),
    )
    result = maximum_induced_matching(graph)
    assert result.cardinality == 2
    selected = {
        binding.endpoints
        for binding in result.source_edges
        if binding.edge_id in result.selected_edge_ids
    }
    assert selected == {("a", "b"), ("c", "d")}
    assert result.induced_endpoint_graph.edges == (("a", "b"), ("c", "d"))


def _matching_payload(*, cross_edge: bool = False) -> dict[str, Any]:
    edges: tuple[tuple[str, str], ...] = (("a", "b"), ("c", "d"))
    if cross_edge:
        edges = (edges[0], ("a", "c"), edges[1])
    graph = SimpleUndirectedGraph(vertices=tuple("abcd"), edges=edges)
    return {
        "graph": graph,
        "source_edges": tuple(
            {"edge_id": f"e{i}", "endpoints": edge} for i, edge in enumerate(edges)
        ),
        "status": "EXACT",
        "cardinality": 2,
        "lower_bound": 2,
        "upper_bound": 2,
        "selected_edge_ids": ("e0", f"e{len(edges) - 1}"),
        "induced_endpoint_graph": graph,
    }


def _reject(payload: dict[str, Any], reason: str) -> None:
    with pytest.raises(ValidationError) as error:
        MaximumInducedMatchingResult.model_validate(payload)
    assert error.value.errors()[0]["type"] == f"graph.induced_matching.{reason}"


def test_result_rejects_incomplete_endpoint_subgraph() -> None:
    payload = _matching_payload()
    MaximumInducedMatchingResult.model_validate(payload)
    for vertices, edges in (
        ("ab", ()),
        ("abcd", (("a", "b"),)),
        ("abcde", (("a", "b"), ("c", "d"))),
    ):
        payload["induced_endpoint_graph"] = SimpleUndirectedGraph(
            vertices=tuple(vertices), edges=edges
        )
        _reject(payload, "endpoint_graph_must_be_complete")


def test_result_rejects_cross_edges_between_selected_edges() -> None:
    _reject(
        _matching_payload(cross_edge=True), "selected_edges_must_induce_no_cross_edges"
    )


def test_unknown_result_must_use_source_edge_count_as_upper_bound() -> None:
    payload = _matching_payload()
    payload.update(
        status="UNKNOWN",
        selected_edge_ids=("e0",),
        cardinality=1,
        lower_bound=1,
        induced_endpoint_graph=SimpleUndirectedGraph(
            vertices=("a", "b"), edges=(("a", "b"),)
        ),
    )
    MaximumInducedMatchingResult.model_validate(payload)
    payload["upper_bound"] = 1
    _reject(payload, "unknown_upper_bound_must_be_source_edge_count")


def test_double_digit_conflict_ids_are_canonically_oriented() -> None:
    vertices = tuple(f"v{i}" for i in range(12))
    graph = SimpleUndirectedGraph(
        vertices=vertices,
        edges=tuple(("v0", f"v{i}") for i in range(1, 12)),
    )
    assert maximum_induced_matching(graph).cardinality == 1


def test_128_edge_star_has_a_canonical_optimum_within_the_default_budget() -> None:
    leaves = tuple(f"v{i:03}" for i in range(128))
    graph = SimpleUndirectedGraph(
        vertices=("hub", *leaves), edges=tuple(("hub", leaf) for leaf in leaves)
    )
    result = maximum_induced_matching(graph)
    assert result.status == "EXACT"
    assert result.selected_edge_ids == ("e0",)
    assert result.induced_endpoint_graph.edges == (("hub", leaves[0]),)


def test_oversized_conflict_graph_is_rejected_before_expansion() -> None:
    vertices = tuple(f"v{i:03}" for i in range(130))
    graph = SimpleUndirectedGraph(
        vertices=vertices,
        edges=tuple((vertices[0], vertex) for vertex in vertices[1:]),
    )
    with pytest.raises(OperationResourceAdmissionError) as error:
        maximum_induced_matching(graph)
    assert error.value.errors()[0]["type"] == "graph.induced_matching.source_edge_bound"
