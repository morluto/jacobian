"""Source clauses and evidence for one independent-set cardinality threshold."""

from pathlib import Path
from typing import TypedDict

from jacobian._execution import (
    BackendFailureReason,
    ExecutionResource,
    OperationBackendError,
    OperationExecutionTimeoutError,
    OperationResourceExhaustedError,
    remaining_timeout_ms,
    request_checkpoint,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph
from jacobian.math.logic._rup import read_rup_additions

MAX_REFUTATION_BYTES = 128 * 1024
REFUTATION_FILE_BYTES = 1024 * 1024


class LargerWitness(TypedDict):
    larger_witness: list[str]


class UpperRefutation(TypedDict):
    refutation: str


def independent_set_cnf(
    graph: SimpleUndirectedGraph, threshold: int
) -> tuple[dict[int, int], tuple[tuple[int, ...], ...]]:
    """Encode independent selections of at least threshold vertices."""

    order = len(graph.vertices)
    vertices = {vertex: index for index, vertex in enumerate(graph.vertices, start=1)}
    clauses: list[tuple[int, ...]] = [
        (-vertices[left], -vertices[right]) for left, right in graph.edges
    ]
    if threshold > order:
        clauses.append(())
    else:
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

        clauses.append((merge(1, order + 1)[-1],))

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


def decide_threshold(
    graph: SimpleUndirectedGraph, threshold: int, proof: Path
) -> LargerWitness | UpperRefutation:
    """Produce one witness or refutation under the worker's inherited deadline."""

    if threshold > len(graph.vertices):
        return {"refutation": "0"}
    import z3

    axis, clauses = independent_set_cnf(graph, threshold)
    variables = {index: z3.Bool(f"v{index}") for index in axis.values()}
    solver = z3.Tactic("sat").solver()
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
    solver.set(timeout=remaining_timeout_ms(120_000))
    status = solver.check()
    request_checkpoint("after independence threshold decision")
    if status == z3.sat:
        model = solver.model()
        return {
            "larger_witness": [
                vertex
                for index, vertex in enumerate(graph.vertices, start=1)
                if z3.is_true(model.eval(variables[axis[index]], model_completion=True))
            ]
        }
    if status != z3.unsat:
        raise OperationExecutionTimeoutError(
            "independence-number verification did not finish"
        )
    del solver  # Close the proof file before reading its final addition.
    additions = read_rup_additions(
        proof, file_limit=REFUTATION_FILE_BYTES, addition_limit=MAX_REFUTATION_BYTES
    )
    if additions is None:
        raise OperationResourceExhaustedError(ExecutionResource.OUTPUT)
    if not additions:
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)
    return {"refutation": additions}
