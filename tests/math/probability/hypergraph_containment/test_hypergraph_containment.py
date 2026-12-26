from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from itertools import combinations
from math import comb

import pytest

from jacobian._exact import CanonicalRational
from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
    FiniteHypergraph,
)
from jacobian.math.probability.hypergraph_containment.operations import (
    compute_hypergraph_vertex_containment,
)


def _hg(
    vertices: Iterable[str], edges: Iterable[tuple[str, Iterable[str]]]
) -> FiniteHypergraph:
    return FiniteHypergraph(
        vertices=tuple(vertices),
        edges=tuple((eid, tuple(m)) for eid, m in edges),
    )


@pytest.mark.parametrize(
    ("vertices", "edges"),
    [
        ("ab", ("ab",)),
        ("ab", ()),
        ("abc", ("abc",)),
        ("abc", ("ab",)),
        ("abc", ("ab", "bc")),
        ("abc", ("ab", "ab")),
        ("abcd", ("a", "b")),
        ("abcd", ("ab", "bc", "ac")),
    ],
)
def test_containment_by_retained_subset(vertices: str, edges: tuple[str, ...]) -> None:
    graph = _hg(vertices, [(f"e{i}", edge) for i, edge in enumerate(edges)])
    n = len(vertices)
    counts = tuple(
        sum(
            any(set(edge) <= set(kept) for edge in edges)
            for kept in combinations(vertices, k)
        )
        for k in range(n + 1)
    )
    for p in (Fraction(), Fraction(1, 3), Fraction(1, 2), Fraction(1)):
        retention = CanonicalRational.from_fraction(p)
        result = compute_hypergraph_vertex_containment(graph, retention)
        assert result.hypergraph == graph and result.retention_probability == retention
        assert result.total_state_count == 2**n
        assert result.containing_subset_counts == counts
        assert result.success_count == sum(counts)
        assert result.probability.as_fraction() == sum(
            count * p**k * (1 - p) ** (n - k) for k, count in enumerate(counts)
        )


@pytest.mark.parametrize(
    "case", ["edgeless", "empty-edge", "full-edge", "singleton", "two", "three"]
)
def test_full_profile_beyond_subset_limit(case: str) -> None:
    vertices = tuple(f"v{i}" for i in range(23))
    members: tuple[tuple[str, ...], ...]
    counts: tuple[int, ...]
    if case == "edgeless":
        members = ()
        counts = (0,) * 24
    elif case == "empty-edge":
        members = ((),)
        counts = tuple(comb(23, k) for k in range(24))
    elif case == "full-edge":
        members = (vertices,)
        counts = (0,) * 23 + (1,)
    elif case == "singleton":
        members = (("v0",),)
        counts = tuple(0 if k == 0 else comb(22, k - 1) for k in range(24))
    else:
        omitted = (0, 22) if case == "two" else (0, 1, 2)
        members = tuple(vertices[:i] + vertices[i + 1 :] for i in omitted)
        counts = (0,) * 22 + (len(omitted), 1)
    graph = _hg(vertices, [(f"e{i}", edge) for i, edge in enumerate(members)])
    result = compute_hypergraph_vertex_containment(
        graph, CanonicalRational(num=1, den=2)
    )
    assert result.total_state_count == 2**23
    assert result.success_count == sum(counts)
    assert result.containing_subset_counts == counts
    assert result.probability.as_fraction() == Fraction(sum(counts), 2**23)


def test_probability_growth_uses_event_support() -> None:
    hg = _hg([f"v{i}" for i in range(22)], [("e0", ("v0",))])
    p = CanonicalRational.from_fraction(Fraction(1, 10**2000))

    result = compute_hypergraph_vertex_containment(hg, p)

    assert result.probability == p


def test_dominated_edges_are_removed_before_work_admission() -> None:
    vertices = [f"v{i}" for i in range(13)]
    edges = []
    for subset in range(1 << 12):
        members = tuple(
            ["v0"]
            + [vertices[index + 1] for index in range(12) if subset & (1 << index)]
        )
        edges.append((f"e{subset}", members))
    hg = _hg(vertices, edges)

    result = compute_hypergraph_vertex_containment(
        hg, CanonicalRational.from_fraction(Fraction(1))
    )

    assert result.success_count == 1 << 12
