"""Tree profiles retain their graph, bag-node and edge axes."""

import json
from collections.abc import Callable
from itertools import combinations
from typing import Any

import pytest
from pydantic import ValidationError

from jacobian.math.graphs.decomposition.tree_decompositions import (
    TreeDecomposition,
    adhesions,
    bag_intersection_graph,
    reroot,
    restrict,
    verify_adhesions,
    verify_bag_intersection_graph,
    verify_reroot,
    verify_vertex_occurrences,
    verify_width,
    vertex_occurrences,
    width,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph


def test_native_profile_verifiers_preserve_integer_types_and_require_a_source() -> None:
    td = TreeDecomposition(
        graph=SimpleUndirectedGraph(vertices=("v",), edges=()),
        tree_nodes=("x", "y"),
        tree_edges=(("x", "y"),),
        bags=(("v",), ("v",)),
    )
    profile = width(td)
    occurrence = vertex_occurrences(td)
    adhesion = adhesions(td)
    rooted = reroot(td, "x")
    intersection = bag_intersection_graph(td)
    profiles: tuple[tuple[Any, Callable[[Any], bool], dict[str, object]], ...] = (
        (profile, verify_width, {"width": False}),
        (
            occurrence,
            verify_vertex_occurrences,
            {
                "occurrences": (
                    occurrence.occurrences[0].model_copy(update={"count": 2.0}),
                )
            },
        ),
        (adhesion, verify_adhesions, {"size_profile": (True,)}),
        (
            rooted,
            verify_reroot,
            {
                "nodes": (
                    rooted.nodes[0].model_copy(update={"depth": False}),
                    rooted.nodes[1],
                )
            },
        ),
        (intersection, verify_bag_intersection_graph, {"max_adhesion": True}),
    )
    for result, verify, changes in profiles:
        decoded = type(result).model_validate_json(result.model_dump_json())
        assert verify(decoded)
        for bad_source in (
            object(),
            td.model_copy(update={"bags": (None,)}),
            td.model_copy(update={"tree_edges": (("x", "foreign"),)}),
            td.model_copy(
                update={"graph": td.graph.model_copy(update={"vertices": ("v", "v")})}
            ),
        ):
            assert not verify(result.model_copy(update={"decomposition": bad_source}))
        forged = result.model_copy(update=changes)
        assert not verify(forged)
        with pytest.raises(ValidationError) as error:
            type(result).model_validate_json(
                json.dumps(forged.model_dump(warnings=False))
            )
        assert error.value.errors()[0]["type"] == "int_type"


def test_empty_graph_and_bag_profiles_compose() -> None:
    source = TreeDecomposition(
        graph=SimpleUndirectedGraph(vertices=("a",), edges=()),
        tree_nodes=("bag",),
        tree_edges=(),
        bags=(("a",),),
    )
    empty = restrict(source, frozenset())
    decoded = TreeDecomposition.model_validate_json(empty.model_dump_json())
    assert decoded.bags == ((),)
    assert width(decoded).width == -1
    assert vertex_occurrences(decoded).per_vertex == {}
    assert adhesions(decoded).edges == ()
    assert verify_width(width(decoded))
    assert verify_vertex_occurrences(vertex_occurrences(decoded))
    assert verify_adhesions(adhesions(decoded))
    assert verify_reroot(reroot(decoded, "bag"))
    assert verify_bag_intersection_graph(bag_intersection_graph(decoded))


def test_single_bag_empty_edge_profiles() -> None:
    source = TreeDecomposition(
        graph=SimpleUndirectedGraph(vertices=("a",), edges=()),
        tree_nodes=("bag",),
        tree_edges=(),
        bags=(("a",),),
    )
    result: Any
    verifier: Callable[[Any], bool]
    for result, verifier in (
        (width(source), verify_width),
        (reroot(source, "bag"), verify_reroot),
        (vertex_occurrences(source), verify_vertex_occurrences),
        (adhesions(source), verify_adhesions),
    ):
        assert result.decomposition == source
        assert verifier(type(result).model_validate_json(result.model_dump_json()))
    result = width(source)
    payload = result.model_dump()
    payload["width"] = 7
    assert not verify_width(type(result).model_validate_json(json.dumps(payload)))
    rooted = reroot(source, "bag")
    payload = rooted.model_dump()
    payload["root"] = "foreign"
    with pytest.raises(ValidationError):
        type(rooted).model_validate_json(json.dumps(payload))
    occurrence = vertex_occurrences(source)
    payload = occurrence.model_dump()
    payload["occurrences"] = [
        {**payload["occurrences"][0], "vertex": "foreign"},
        *payload["occurrences"][1:],
    ]
    with pytest.raises(ValidationError):
        type(occurrence).model_validate_json(json.dumps(payload))


def test_occurrence_edges_are_bound_to_source_tree_adjacency() -> None:
    nodes = ("a", "b", "c", "d")
    source = TreeDecomposition(
        graph=SimpleUndirectedGraph(vertices=("v",), edges=()),
        tree_nodes=nodes,
        tree_edges=(("b", "a"), ("b", "c"), ("d", "c")),
        bags=(("v",),) * len(nodes),
    )
    profile = vertex_occurrences(source)
    edges = {frozenset(edge) for edge in source.tree_edges}
    for pair in combinations(nodes, 2):
        payload = profile.model_dump(mode="json")
        payload["occurrences"][0]["edges"] = [pair]
        if frozenset(pair) in edges:
            decoded = type(profile).model_validate_json(json.dumps(payload))
            assert not verify_vertex_occurrences(decoded)
        else:
            with pytest.raises(ValidationError, match="source tree edges"):
                type(profile).model_validate_json(json.dumps(payload))
