"""Source clauses and queries for independent vertex selection."""

from pathlib import Path

from jacobian.math.graphs.values import SimpleUndirectedGraph
from jacobian.math.logic._cardinality_clauses import proof_clause_axis, totalizer_floor
from jacobian.math.logic._rup_solver import (
    FeasibleSelection,
    RefutedSelection,
    UnfinishedSelection,
    check_selection,
    decide_selection,
    read_selection,
    selection_solver,
    unfinished_selection,
)


def _earliest_difference_clauses(
    prefix_vertices: list[int], chosen: set[int], next_variable: int
) -> tuple[list[tuple[int, ...]], tuple[int, ...]]:
    clauses: list[tuple[int, ...]] = []
    earlier: list[int] = []
    prefix: int | None = None
    for selected in prefix_vertices:
        agrees = selected
        if selected not in chosen:
            # The earliest differing vertex is selected by the challenger.
            earlier.append(next_variable)
            clauses.append((-next_variable, selected))
            if prefix is not None:
                clauses.append((-next_variable, prefix))
            next_variable += 1
            agrees = -selected
        clauses.append((-next_variable, agrees))
        if prefix is not None:
            clauses.append((-next_variable, prefix))
        prefix = next_variable
        next_variable += 1
    return clauses, tuple(earlier)


def independent_set_cnf(
    graph: SimpleUndirectedGraph,
    threshold: int,
    *,
    earlier_than: tuple[int, ...] | None = None,
) -> tuple[dict[int, int], tuple[tuple[int, ...], ...]]:
    """Encode a cardinality floor, with an optional earlier equal-size challenger."""

    order = len(graph.vertices)
    if threshold > order or (earlier_than is not None and threshold in (0, order)):
        return {}, ((),)
    vertices = {vertex: index for index, vertex in enumerate(graph.vertices, start=1)}
    prefix_vertices: list[int] = []
    chosen: set[int] = set()
    if earlier_than is not None:
        # The parent checks the numerical maximum separately. A challenger of
        # the same size must differ before the incumbent's last selected vertex.
        chosen = {index + 1 for index in earlier_than}
        remaining = threshold
        for vertex in sorted(graph.vertices):
            selected = vertices[vertex]
            remaining -= selected in chosen
            if remaining == 0:
                break
            prefix_vertices.append(selected)
        if all(index in chosen for index in prefix_vertices):
            return {}, ((),)
    clauses: list[tuple[int, ...]] = [
        (-vertices[left], -vertices[right]) for left, right in graph.edges
    ]
    cardinality_clauses, cardinality, next_variable = totalizer_floor(
        tuple(vertices.values()), threshold, order + 1
    )
    clauses.extend(cardinality_clauses)
    if prefix_vertices:
        prefix_clauses, earlier = _earliest_difference_clauses(
            prefix_vertices, chosen, next_variable
        )
        clauses.extend((*prefix_clauses, (cardinality,), earlier))
    else:
        clauses.append((cardinality,))

    return proof_clause_axis(clauses)


def decide_threshold(
    graph: SimpleUndirectedGraph,
    threshold: int,
    proof: Path,
    *,
    earlier_than: tuple[int, ...] | None = None,
) -> FeasibleSelection | RefutedSelection | UnfinishedSelection:
    axis, clauses = independent_set_cnf(graph, threshold, earlier_than=earlier_than)
    return decide_selection(axis, clauses, len(graph.vertices), proof)


def earlier_selection(
    graph: SimpleUndirectedGraph, incumbent: tuple[int, ...]
) -> FeasibleSelection | UnfinishedSelection:
    """Choose the first feasible membership at each label in lexicographic order."""
    import z3

    if len(incumbent) in (0, len(graph.vertices)):
        return FeasibleSelection(incumbent)
    if len(incumbent) == 1:
        return FeasibleSelection(
            (min(range(len(graph.vertices)), key=graph.vertices.__getitem__),)
        )
    axis, clauses = independent_set_cnf(graph, len(incumbent))
    solver, variables = selection_solver(axis, clauses, proof=None)
    vertices = tuple(variables[axis[i]] for i in range(1, len(graph.vertices) + 1))
    for index in sorted(range(len(vertices)), key=graph.vertices.__getitem__):
        atom = vertices[index]
        if index in incumbent:
            solver.add(atom)
            continue
        status = check_selection(solver, atom)
        if status == z3.unknown:
            return unfinished_selection(solver)
        if status == z3.sat:
            incumbent = read_selection(solver, vertices)
            solver.add(atom)
        else:
            solver.add(z3.Not(atom))
    return FeasibleSelection(incumbent)
