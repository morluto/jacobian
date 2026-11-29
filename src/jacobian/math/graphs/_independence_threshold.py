"""Source clauses and evidence for one independent-set cardinality threshold."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from jacobian._execution import (
    BackendFailureReason,
    ExecutionResource,
    OperationBackendError,
    OperationResourceExhaustedError,
    remaining_timeout_ms,
    request_checkpoint,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph
from jacobian.math.logic._rup import read_rup_additions

MAX_REFUTATION_BYTES = 128 * 1024
REFUTATION_FILE_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class FeasibleSelection:
    indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class RefutedSelection:
    additions: str


@dataclass(frozen=True, slots=True)
class UnfinishedSelection:
    reason: Literal["WALL_TIME", "SOLVER_UNKNOWN"]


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
    next_variable = order + 1

    def merge(start: int, stop: int) -> tuple[int, ...]:
        nonlocal next_variable
        if stop - start == 1:
            return (start,)
        middle = (start + stop) // 2
        left = merge(start, middle)
        right = merge(middle, stop)
        width = min(threshold, len(left) + len(right))
        total = tuple(range(next_variable, next_variable + width))
        next_variable += width
        # If the total reaches i+j+1, then one child must exceed its
        # proposed contribution i or j. Missing child entries are false.
        for i in range(len(left) + 1):
            for j in range(min(len(right) + 1, width - i)):
                clause = [-total[i + j]]
                if i < len(left):
                    clause.append(left[i])
                if j < len(right):
                    clause.append(right[j])
                clauses.append(tuple(clause))
        return total

    cardinality = merge(1, order + 1)[-1]
    if prefix_vertices:
        prefix_clauses, earlier = _earliest_difference_clauses(
            prefix_vertices, chosen, next_variable
        )
        clauses.extend((*prefix_clauses, (cardinality,), earlier))
    else:
        clauses.append((cardinality,))

    # The SAT writer assigns proof indices by first occurrence.
    axis: dict[int, int] = {}
    for clause in clauses:
        for literal in clause:
            axis.setdefault(abs(literal), len(axis) + 1)
    normalized = tuple(
        tuple(axis[value] if value > 0 else -axis[-value] for value in clause)
        for clause in clauses
    )
    return axis, normalized


def _sat_solver(
    axis: dict[int, int], clauses: tuple[tuple[int, ...], ...], proof: Path | None
) -> tuple[Any, dict[int, Any]]:
    import z3

    variables = {index: z3.Bool(f"v{index}") for index in axis.values()}
    solver = z3.Tactic("sat").solver()
    if proof is not None:
        proof.unlink(missing_ok=True)
        solver.set(
            **{
                "drat.file": str(proof),
                "drat.binary": False,
                "elim_vars": False,
                "probing": False,
            }
        )
    for clause in clauses:
        solver.add(
            z3.Or(
                *(
                    variables[literal] if literal > 0 else z3.Not(variables[-literal])
                    for literal in clause
                )
            )
        )
    return solver, variables


def _check(solver: Any, *assumptions: Any) -> Any:
    # Leave time for the worker to emit a feasible incumbent on interruption.
    solver.set(timeout=max(1, remaining_timeout_ms(120_000) - 20))
    status = solver.check(*assumptions)
    request_checkpoint("after independence threshold decision")
    return status


def _selection(
    solver: Any,
    vertices: tuple[Any, ...],
) -> tuple[int, ...]:
    import z3

    model = solver.model()
    return tuple(
        index
        for index, atom in enumerate(vertices)
        if z3.is_true(model.eval(atom, model_completion=True))
    )


def _unfinished(solver: Any) -> UnfinishedSelection:
    return UnfinishedSelection(
        "WALL_TIME"
        if solver.reason_unknown() in {"timeout", "canceled"}
        else "SOLVER_UNKNOWN"
    )


def decide_threshold(
    graph: SimpleUndirectedGraph,
    threshold: int,
    proof: Path,
    *,
    earlier_than: tuple[int, ...] | None = None,
) -> FeasibleSelection | RefutedSelection | UnfinishedSelection:
    """Produce a concrete witness or refutation under the inherited deadline."""
    import z3

    axis, clauses = independent_set_cnf(graph, threshold, earlier_than=earlier_than)
    if clauses == ((),):
        return RefutedSelection("0")
    solver, variables = _sat_solver(axis, clauses, proof)
    status = _check(solver)
    if status == z3.sat:
        vertices = tuple(variables[axis[i]] for i in range(1, len(graph.vertices) + 1))
        return FeasibleSelection(_selection(solver, vertices))
    if status != z3.unsat:
        return _unfinished(solver)
    del solver  # Close the proof file before reading its final addition.
    additions = read_rup_additions(
        proof, file_limit=REFUTATION_FILE_BYTES, addition_limit=MAX_REFUTATION_BYTES
    )
    if additions is None:
        raise OperationResourceExhaustedError(ExecutionResource.OUTPUT)
    if not additions:
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)
    return RefutedSelection(additions)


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
    solver, variables = _sat_solver(axis, clauses, proof=None)
    vertices = tuple(variables[axis[i]] for i in range(1, len(graph.vertices) + 1))
    for index in sorted(range(len(vertices)), key=graph.vertices.__getitem__):
        atom = vertices[index]
        if index in incumbent:
            solver.add(atom)
            continue
        status = _check(solver, atom)
        if status == z3.unknown:
            return _unfinished(solver)
        if status == z3.sat:
            incumbent = _selection(solver, vertices)
            solver.add(atom)
        else:
            solver.add(z3.Not(atom))
    return FeasibleSelection(incumbent)
