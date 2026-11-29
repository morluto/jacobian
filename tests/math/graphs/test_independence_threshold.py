"""Independent checks of the clauses used to verify cardinality bounds."""

from collections.abc import Iterator
from itertools import combinations, product
from typing import Any

import z3

from jacobian.math.graphs._independence_threshold import independent_set_cnf
from jacobian.math.graphs.values import SimpleUndirectedGraph


def _four_vertex_graphs() -> Iterator[SimpleUndirectedGraph]:
    vertices = ("c", "a", "d", "b")
    pairs = tuple(combinations(sorted(vertices), 2))
    for edge_flags in product((False, True), repeat=len(pairs)):
        edges = tuple(edge for edge, on in zip(pairs, edge_flags, strict=True) if on)
        yield SimpleUndirectedGraph(vertices=vertices, edges=edges)


def _projection(
    axis: dict[int, int], clauses: tuple[tuple[int, ...], ...]
) -> tuple[Any, dict[int, Any]]:
    atoms = {index: z3.Bool(f"v{index}") for index in axis.values()}
    solver = z3.Solver()
    solver.add(
        *(
            z3.Or(
                *(
                    atoms[value] if value > 0 else z3.Not(atoms[-value])
                    for value in clause
                )
            )
            for clause in clauses
        )
    )
    return solver, {index - 1: atoms[axis[index]] for index in axis}


def _feasible(graph: SimpleUndirectedGraph, selection: tuple[int, ...]) -> bool:
    labels = {graph.vertices[i] for i in selection}
    return all(not labels.issuperset(edge) for edge in graph.edges)


def _allows(solver: Any, atoms: dict[int, Any], selection: tuple[int, ...]) -> Any:
    return solver.check(
        *(
            atoms[i] if i in selection else z3.Not(atoms[i])
            for i in range(4)
            if i in atoms
        )
    )


def test_cardinality_clauses_match_all_four_vertex_selections() -> None:
    for graph in _four_vertex_graphs():
        for threshold in range(1, 6):
            solver, atoms = _projection(*independent_set_cnf(graph, threshold))
            for size in range(5):
                for selected in combinations(range(4), size):
                    feasible = size >= threshold and _feasible(graph, selected)
                    assert _allows(solver, atoms, selected) == (
                        z3.sat if feasible else z3.unsat
                    )


def test_earlier_witness_clauses_match_all_four_vertex_equal_size_selections() -> None:
    for graph in _four_vertex_graphs():
        for cardinality in range(5):
            selections = tuple(combinations(range(4), cardinality))
            labels = {
                choice: tuple(sorted(graph.vertices[i] for i in choice))
                for choice in selections
            }
            for incumbent in selections:
                solver, atoms = _projection(
                    *independent_set_cnf(graph, cardinality, earlier_than=incumbent)
                )
                for selected in selections:
                    earlier = (
                        _feasible(graph, selected)
                        and labels[selected] < labels[incumbent]
                    )
                    assert _allows(solver, atoms, selected) == (
                        z3.sat if earlier else z3.unsat
                    )
