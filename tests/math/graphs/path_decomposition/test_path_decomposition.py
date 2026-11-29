from __future__ import annotations

import json
from collections.abc import Sequence
from itertools import pairwise, product

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.graphs.path_decomposition._models import PathDecompositionResult
from jacobian.math.graphs.path_decomposition.operations import (
    compute_minimum_path_decomposition,
    verify_path_decomposition,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph


def _graph(
    vertices: Sequence[str], edges: Sequence[tuple[str, str]]
) -> SimpleUndirectedGraph:
    return SimpleUndirectedGraph(
        vertices=tuple(vertices),
        edges=tuple((a, b) for a, b in edges),
    )


def test_k3_path_number_2() -> None:
    """K3 has path number 2: one length-2 path plus one remaining edge."""
    g = _graph(["a", "b", "c"], [("a", "b"), ("a", "c"), ("b", "c")])
    result = compute_minimum_path_decomposition(g)
    assert result.path_count == 2


def test_increasing_trees_attain_the_odd_degree_lower_bound() -> None:
    for size in range(1, 8):
        vertices = tuple(str(i) for i in range(size))
        for parents in product(*(range(i) for i in range(1, size))):
            edges = tuple(
                (vertices[parent], vertices[i]) for i, parent in enumerate(parents, 1)
            )
            graph = _graph(vertices, edges)
            result = compute_minimum_path_decomposition(graph)
            odd_vertices = sum(sum(v in edge for edge in edges) % 2 for v in vertices)
            assert result.graph == graph
            assert verify_path_decomposition(result)
            assert result.path_count * 2 == odd_vertices


def test_forest_paths_compose_with_isolates_and_cyclic_components() -> None:
    leaves = [f"v{i:03}" for i in range(255)]
    star = _graph(["hub", *leaves], [("hub", v) for v in leaves])
    result = compute_minimum_path_decomposition(star)
    assert result.path_count == 128 and verify_path_decomposition(result)
    vertices = ["a", "b", "c", "hub", "isolated", *leaves[:7]]
    edges = [("a", "b"), ("b", "c"), ("a", "c"), *star.edges[:7]]
    for graph in (_graph(vertices, edges), _graph(vertices[::-1], edges[::-1])):
        result = compute_minimum_path_decomposition(graph)
        assert result.path_count == 6 and verify_path_decomposition(result)


def test_k5_search_uses_memoized_residual_states() -> None:
    vertices = ["a", "b", "c", "d", "e"]
    g = _graph(
        vertices,
        [(vertices[i], vertices[j]) for i in range(5) for j in range(i + 1, 5)],
    )
    result = compute_minimum_path_decomposition(g)
    assert result.path_count > 0


def test_seven_vertex_path_is_inside_the_residual_state_bound() -> None:
    vertices = [f"v{i}" for i in range(7)]
    graph = _graph(vertices, list(pairwise(vertices)))
    result = compute_minimum_path_decomposition(graph)
    assert result.path_count == 1


def test_sparse_graph_uses_actual_path_candidates() -> None:
    """Isolated vertices do not make a one-edge search look dense."""
    vertices = [f"v{i}" for i in range(10)]
    g = _graph(vertices, [(vertices[0], vertices[1])])
    result = compute_minimum_path_decomposition(g)
    assert result.path_count == 1


def test_isolated_vertices_do_not_trigger_a_coarse_carrier_rejection() -> None:
    vertices = [f"v{i}" for i in range(13)]
    result = compute_minimum_path_decomposition(
        _graph(vertices, [(vertices[0], vertices[1])])
    )
    assert result.path_count == 1


def test_dense_graph_is_rejected_by_path_enumeration_ledger() -> None:
    vertices = [f"v{i:02d}" for i in range(12)]
    edges = [
        (vertices[left], vertices[right])
        for left in range(12)
        for right in range(left + 1, 12)
    ]

    with pytest.raises(OperationDomainValidationError) as exc_info:
        compute_minimum_path_decomposition(_graph(vertices, edges))
    assert exc_info.value.errors()[0]["type"] == "path_decomposition.search_work_bound"


def test_path_orientation_is_canonical() -> None:
    graph = _graph(
        ["a", "b", "c", "d"],
        [("c", "d"), ("a", "b"), ("b", "c")],
    )

    result = compute_minimum_path_decomposition(graph)

    assert result.paths == (("a", "b", "c", "d"),)


def test_path_search_uses_reachable_residual_states() -> None:
    vertices = [f"v{i:02d}" for i in range(16)]

    result = compute_minimum_path_decomposition(
        _graph(vertices, list(pairwise(vertices)))
    )

    assert result.path_count == 1


def test_result_bound_charges_only_active_path_vertices() -> None:
    vertices = [f"{index:03d}-" + "x" * 2996 for index in range(256)]
    edges = [(vertices[2 * index], vertices[2 * index + 1]) for index in range(15)]

    result = compute_minimum_path_decomposition(_graph(vertices, edges))

    assert result.path_count == 15


@pytest.mark.parametrize(
    "payload_update",
    [
        {"path_count": -1, "paths": []},
        {"path_count": 2, "paths": [["a", "b"]]},
        {"path_count": 1, "paths": [["a", "c"]]},
        {"path_count": 1, "paths": [["a", "b", "a"]]},
    ],
)
def test_result_parsing_stays_structural(payload_update: dict[str, object]) -> None:
    graph = _graph(["a", "b"], [("a", "b")])
    payload = {
        "graph": graph.model_dump(mode="json"),
        "path_count": 1,
        "paths": [["a", "b"]],
        **payload_update,
    }
    with pytest.raises(ValidationError):
        PathDecompositionResult.model_validate_json(json.dumps(payload))


@pytest.mark.parametrize(
    "bad_paths",
    [
        [["a", "b"], ["a", "b"]],
        [],
    ],
)
def test_verifier_rejects_non_partition_claims(bad_paths: list[list[str]]) -> None:
    graph = _graph(["a", "b"], [("a", "b")])
    claim = PathDecompositionResult.model_validate(
        {
            "graph": graph.model_dump(mode="json"),
            "path_count": len(bad_paths),
            "paths": bad_paths,
        }
    )
    assert not verify_path_decomposition(claim)


def test_serialized_partition_claim_round_trip() -> None:
    graph = _graph(["a", "b", "c"], [("a", "b"), ("b", "c")])
    result = compute_minimum_path_decomposition(graph)
    assert verify_path_decomposition(
        PathDecompositionResult.model_validate_json(result.model_dump_json())
    )
    payload = result.model_dump(mode="json")
    payload["paths"] = []
    payload["path_count"] = 0
    assert not verify_path_decomposition(
        PathDecompositionResult.model_validate_json(json.dumps(payload))
    )
