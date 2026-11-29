"""Verification failures are not mathematical counterexamples."""

import pytest

from jacobian._exact import CanonicalRational
from jacobian.math.combinatorics.finite_structures.hypergraphs import (
    _independence_z3,
    operations,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
    EdgeWeight,
    FiniteHypergraph,
    HypergraphIndependenceBudget,
    HypergraphIndependenceResult,
)


def _source() -> FiniteHypergraph:
    return FiniteHypergraph(vertices=("a", "b"), edges=(("e", ("a", "b")),))


def _odd_cycle() -> FiniteHypergraph:
    vertices = tuple(f"{i:02d}" for i in range(15))
    return FiniteHypergraph(
        vertices=vertices,
        edges=tuple(
            (f"e{i:02d}", (vertices[i], vertices[(i + 1) % len(vertices)]))
            for i in range(len(vertices))
        ),
    )


@pytest.mark.parametrize(
    "operation",
    [
        "independence_number",
        "minimum_transversal",
        "maximum_edge_matching",
        "maximum_weight_packing",
    ],
)
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("backend"),
        ValueError("backend"),
        TypeError("backend"),
        MemoryError("backend"),
        TimeoutError("backend"),
    ],
)
def test_verifier_propagates_computation_failures(
    monkeypatch: pytest.MonkeyPatch, operation: str, error: Exception
) -> None:
    producer = getattr(operations, operation)
    arguments = (_odd_cycle() if operation == "independence_number" else _source(),)
    if operation == "maximum_weight_packing":
        claim = producer(
            *arguments,
            (EdgeWeight(edge_id="e", weight=CanonicalRational(num=1, den=1)),),
        )
    else:
        claim = producer(*arguments)
    verifier = getattr(
        operations,
        "verify_weighted_packing"
        if operation == "maximum_weight_packing"
        else "verify_" + operation,
    )
    assert verifier(claim)

    def fail(*args: object, **kwargs: object) -> None:
        raise error

    if operation == "independence_number":
        monkeypatch.setattr(_independence_z3, "verify_independence_upper_bound", fail)
    else:
        monkeypatch.setattr(operations, operation, fail)
    with pytest.raises(type(error), match="backend"):
        verifier(claim)


def test_exact_independence_verification_uses_one_feasibility_query() -> None:
    source = _odd_cycle()
    budget = HypergraphIndependenceBudget(max_solver_calls=1)
    incomplete = operations.independence_number(source, budget)
    assert incomplete.status == "UNKNOWN"

    # A cycle with 15 vertices needs one unselected neighbor per selected
    # vertex. Seven alternating vertices attain that bound.
    witness = source.vertices[::2][:-1]
    claim = HypergraphIndependenceResult(
        hypergraph=source,
        resource_budget=budget,
        status="EXACT",
        independence_number=len(witness),
        incumbent_vertices=witness,
        lower_bound=len(witness),
        upper_bound=len(witness),
        solver_calls=1,
        wall_budget_exhausted=False,
        termination_reason="OPTIMUM_ESTABLISHED",
        detail="alternating independent vertices of an odd cycle",
    )
    assert operations.verify_independence_number(claim)
