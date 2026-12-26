"""Worker-local Z3 queries with bounded clausal proof projection."""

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


def selection_solver(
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
    # Preserve clause and literal order for proof numbering. Only internal
    # proof indices are used as symbols, never source labels.
    terms = {i: f"v{i}" for i in variables}
    statements = [f"(declare-const {name} Bool)" for name in terms.values()]
    terms.update({-i: f"(not {name})" for i, name in terms.items()})
    for clause in clauses:
        literals = " ".join(terms[i] for i in clause)
        statements.append(f"(assert (or {literals}))" if clause else "(assert false)")
    solver.from_string("\n".join(statements))
    return solver, variables


def check_selection(solver: Any, *assumptions: Any) -> Any:
    # Leave time for the worker to emit a feasible incumbent on interruption.
    solver.set(timeout=max(1, remaining_timeout_ms(120_000) - 20))
    status = solver.check(*assumptions)
    request_checkpoint("after clausal selection decision")
    return status


def read_selection(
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


def unfinished_selection(solver: Any) -> UnfinishedSelection:
    return UnfinishedSelection(
        "WALL_TIME"
        if solver.reason_unknown() in {"timeout", "canceled"}
        else "SOLVER_UNKNOWN"
    )


def decide_selection(
    axis: dict[int, int],
    clauses: tuple[tuple[int, ...], ...],
    order: int,
    proof: Path,
) -> FeasibleSelection | RefutedSelection | UnfinishedSelection:
    """Produce a concrete witness or refutation under the inherited deadline."""
    import z3

    if clauses == ((),):
        return RefutedSelection("0")
    solver, variables = selection_solver(axis, clauses, proof)
    status = check_selection(solver)
    if status == z3.sat:
        vertices = tuple(variables[axis[i]] for i in range(1, order + 1))
        return FeasibleSelection(read_selection(solver, vertices))
    if status != z3.unsat:
        return unfinished_selection(solver)
    del solver  # Close the proof file before reading its final addition.
    additions = read_rup_additions(
        proof, file_limit=REFUTATION_FILE_BYTES, addition_limit=MAX_REFUTATION_BYTES
    )
    if additions is None:
        raise OperationResourceExhaustedError(ExecutionResource.OUTPUT)
    if not additions:
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)
    return RefutedSelection(additions)
