from __future__ import annotations

from itertools import combinations
from math import comb

import pytest

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.graphs.induced_edge_count.operations import (
    MAX_RETAINED_LABEL_CHARACTERS,
    compute_induced_edge_count_profile,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph


def test_exhaustive_four_vertex_profiles_and_first_witnesses() -> None:
    labels = ("a", "b", "c", "d")
    pairs = tuple(combinations(labels, 2))
    subsets = [
        tuple(label for i, label in enumerate(labels) if mask & (1 << i))
        for mask in range(1 << len(labels))
    ]
    for edge_mask in range(1 << len(pairs)):
        edges = tuple(edge for i, edge in enumerate(pairs) if edge_mask & (1 << i))
        graph = SimpleUndirectedGraph(vertices=labels[::-1], edges=edges[::-1])
        for k in range(len(labels) + 1):
            groups: dict[int, list[tuple[str, ...]]] = {}
            for subset in subsets:
                if len(subset) == k:
                    induced = len(set(combinations(subset, 2)).intersection(edges))
                    groups.setdefault(induced, []).append(subset)

            result = compute_induced_edge_count_profile(graph, k)
            assert (result.graph, result.cardinality) == (graph, k)
            assert [(r.edge_count, r.subset_count, r.witness) for r in result.rows] == [
                (count, len(members), min(members))
                for count, members in sorted(groups.items())
            ]


@pytest.mark.parametrize("k,n", [(1, 4), (1, 25), (1, 64), (2, 4), (2, 16), (2, 25)])
@pytest.mark.parametrize("label_length", [100, 50_000, 180_000])
def test_long_isolate_preserves_clique_profile(
    k: int, n: int, label_length: int
) -> None:
    labels = tuple(f"v{i:02}" for i in range(n - 1))
    isolate = "z" * label_length
    graph = SimpleUndirectedGraph(
        vertices=(isolate, *reversed(labels)), edges=tuple(combinations(labels, 2))
    )
    result = compute_induced_edge_count_profile(graph, k)
    expected = (
        [(0, n, labels[:1])]
        if k == 1
        else [(0, n - 1, (labels[0], isolate)), (1, comb(n - 1, 2), labels[:2])]
    )
    assert [(r.edge_count, r.subset_count, r.witness) for r in result.rows] == expected


def test_singletons_on_dense_graph_retain_only_the_first_witness() -> None:
    labels = tuple(f"v{i:03}" for i in range(149))
    graph = SimpleUndirectedGraph(
        vertices=("z" * 600_000, *reversed(labels)),
        edges=tuple(combinations(labels, 2)),
    )
    (row,) = compute_induced_edge_count_profile(graph, 1).rows
    assert (row.edge_count, row.subset_count, row.witness) == (0, 150, labels[:1])


@pytest.mark.parametrize("vertices,k", [(2, 3), (257, 257)])
def test_native_cardinality_exceeding_graph_or_result_bound(
    vertices: int, k: int
) -> None:
    graph = SimpleUndirectedGraph(vertices=tuple(map(str, range(vertices))), edges=())
    with pytest.raises(OperationDomainValidationError) as error:
        compute_induced_edge_count_profile(graph, k)
    assert (
        error.value.errors()[0]["type"]
        == "graph.induced_edge_count.cardinality_too_large"
    )


def test_native_admission_rejects_excessive_subset_edge_work() -> None:
    labels = tuple(f"{index:02}" for index in range(20))
    g = SimpleUndirectedGraph(vertices=labels, edges=tuple(combinations(labels, 2)))
    with pytest.raises(OperationDomainValidationError) as exc_info:
        compute_induced_edge_count_profile(g, 10)
    assert (
        exc_info.value.errors()[0]["type"]
        == "graph.induced_edge_count.enumeration_work_exceeded"
    )


def test_rejects_excessive_retained_label_allocation() -> None:
    label = "x" * (MAX_RETAINED_LABEL_CHARACTERS // 2 + 1)
    graph = SimpleUndirectedGraph(vertices=(label,), edges=())

    with pytest.raises(OperationDomainValidationError) as exc_info:
        compute_induced_edge_count_profile(graph, 1)
    assert (
        exc_info.value.errors()[0]["type"]
        == "graph.induced_edge_count.retained_labels_exceeded"
    )
