"""Independent checks of the clauses used to verify cardinality bounds."""

from itertools import combinations, product

import z3

from jacobian.math.graphs._independence_threshold import independent_set_cnf
from jacobian.math.graphs.values import SimpleUndirectedGraph


def test_cardinality_clauses_match_all_four_vertex_selections() -> None:
    vertices = ("a", "b", "c", "d")
    pairs = tuple(combinations(vertices, 2))
    for edge_flags in product((False, True), repeat=len(pairs)):
        edges = tuple(edge for edge, on in zip(pairs, edge_flags, strict=True) if on)
        graph = SimpleUndirectedGraph(vertices=vertices, edges=edges)
        for threshold in range(1, len(vertices) + 2):
            axis, clauses = independent_set_cnf(graph, threshold)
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
            for flags in product((False, True), repeat=len(vertices)):
                selected = {
                    vertex for vertex, on in zip(vertices, flags, strict=True) if on
                }
                feasible = len(selected) >= threshold and all(
                    left not in selected or right not in selected
                    for left, right in edges
                )
                assumptions = [
                    atoms[axis[index]] if on else z3.Not(atoms[axis[index]])
                    for index, on in enumerate(flags, start=1)
                    if index in axis
                ]
                assert solver.check(*assumptions) == (z3.sat if feasible else z3.unsat)
