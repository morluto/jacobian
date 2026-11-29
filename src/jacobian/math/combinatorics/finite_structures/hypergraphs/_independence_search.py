"""Worker-local search states and private projections of hypergraph bounds."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StrictInt, TypeAdapter

from jacobian._execution import BackendFailureReason, OperationBackendError
from jacobian._models import StrictModel
from jacobian.math.combinatorics.finite_structures.hypergraphs._independence_checks import (
    _independence_upper_bound,
    _is_independent,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs._independence_threshold import (
    IndependenceThresholdPlan,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
    MAX_HYPERGRAPH_INDEPENDENCE_SOLVER_CALLS,
    MAX_HYPERGRAPH_INDEPENDENCE_VERTICES,
    FiniteHypergraph,
    HypergraphIndependenceBudget,
    _greedy_independent_vertices,
)
from jacobian.math.logic._rup_solver import (
    MAX_REFUTATION_BYTES,
    FeasibleSelection,
    RefutedSelection,
    decide_selection,
)

_Proof = Annotated[str, Field(min_length=1, max_length=MAX_REFUTATION_BYTES)]
_Indices = Annotated[
    tuple[StrictInt, ...], Field(max_length=MAX_HYPERGRAPH_INDEPENDENCE_VERTICES)
]
_Calls = Annotated[StrictInt, Field(ge=0, le=MAX_HYPERGRAPH_INDEPENDENCE_SOLVER_CALLS)]


class RefutedUpperBound(StrictModel):
    value: Annotated[StrictInt, Field(ge=0, le=MAX_HYPERGRAPH_INDEPENDENCE_VERTICES)]
    refutation: _Proof


class ExactSearch(StrictModel):
    status: Literal["EXACT"] = "EXACT"
    witness_indices: _Indices
    solver_calls: _Calls
    refutation: _Proof | None = None


class ExhaustedSearch(StrictModel):
    status: Literal["UNKNOWN"] = "UNKNOWN"
    witness_indices: _Indices
    solver_calls: _Calls
    reason: Literal["SOLVER_CALL_LIMIT", "SOLVER_UNKNOWN", "WALL_TIME"]
    bound: RefutedUpperBound | None = None


search_outcome: TypeAdapter[ExactSearch | ExhaustedSearch] = TypeAdapter(
    Annotated[ExactSearch | ExhaustedSearch, Field(discriminator="status")]
)


def search_independence(
    source: FiniteHypergraph, budget: HypergraphIndependenceBudget, proof_path: Path
) -> ExactSearch | ExhaustedSearch:
    """Refine the interval by carrying a witness and the last refuted threshold."""
    import z3

    incumbent = set(_greedy_independent_vertices(source))
    indices = tuple(i for i, v in enumerate(source.vertices) if v in incumbent)
    upper = _independence_upper_bound(source)
    if len(indices) == upper:
        return ExactSearch(witness_indices=indices, solver_calls=0)

    plan = IndependenceThresholdPlan.from_source(source)
    bound: RefutedUpperBound | None = None
    for calls in range(1, budget.max_solver_calls + 1):
        threshold = (len(indices) + upper + 1) // 2
        axis, clauses = plan.cnf(threshold)
        try:
            decision = decide_selection(axis, clauses, len(source.vertices), proof_path)
        except z3.Z3Exception as exc:
            raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT) from exc
        if isinstance(decision, FeasibleSelection):
            indices = decision.indices
            if not threshold <= len(indices) <= upper or not _is_independent(
                source, {source.vertices[i] for i in indices}
            ):
                raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)
        elif isinstance(decision, RefutedSelection):
            upper = threshold - 1
            bound = RefutedUpperBound(value=upper, refutation=decision.additions)
        else:
            return ExhaustedSearch(
                witness_indices=indices,
                solver_calls=calls,
                bound=bound,
                reason=decision.reason,
            )
        if len(indices) == upper:
            return ExactSearch(
                witness_indices=indices,
                solver_calls=calls,
                refutation=bound.refutation if bound is not None else None,
            )

    return ExhaustedSearch(
        witness_indices=indices,
        solver_calls=budget.max_solver_calls,
        bound=bound,
        reason="SOLVER_CALL_LIMIT",
    )
