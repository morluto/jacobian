"""Independence bounds and verifier decisions must follow from the source."""

import json
from dataclasses import replace
from typing import Any

import pytest

from jacobian._execution import OperationBackendError
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.math.combinatorics.finite_structures.hypergraphs import (
    FiniteHypergraph,
    _independence_z3,
    _models,
    independence_number,
    verify_independence_number,
)
from jacobian.process import BoundedProcessResult, run_bounded_process

Solve = tuple[_models.HypergraphIndependenceResult, BoundedProcessResult]


@pytest.fixture(scope="module")
def solve() -> Solve:
    """Keep the real bounded solve and replay only its transport for corruptions."""
    replies: list[BoundedProcessResult] = []

    def capture(*args: Any, **kwargs: Any) -> BoundedProcessResult:
        reply = run_bounded_process(*args, **kwargs)
        replies.append(reply)
        return reply

    source = FiniteHypergraph(
        vertices=tuple(f"v{i:02}" for i in range(15)),
        edges=(("triple", ("v00", "v02", "v04")),),
    )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_independence_z3, "run_bounded_process", capture)
        genuine = independence_number(source)
    assert genuine.independence_number == 14
    (reply,) = replies
    assert reply.returncode == 0
    return genuine, reply


def _substitute(
    patch: pytest.MonkeyPatch, reply: BoundedProcessResult, value: object
) -> None:
    altered = replace(reply, stdout=encode_worker_result_frame(value))
    patch.setattr(_independence_z3, "run_bounded_process", lambda *a, **kw: altered)


@pytest.mark.parametrize("genuine_optimum", [True, False])
def test_hypergraph_verifier_rejects_an_unsupported_decision(
    monkeypatch: pytest.MonkeyPatch, genuine_optimum: bool, solve: Solve
) -> None:
    genuine, completed = solve
    claim = (
        genuine
        if genuine_optimum
        else genuine.model_copy(
            update={
                "independence_number": 13,
                "incumbent_vertices": genuine.hypergraph.vertices[2:],
                "lower_bound": 13,
                "upper_bound": 13,
            }
        )
    )
    assert verify_independence_number(claim) is genuine_optimum

    forged = (
        {"larger_indices": list(range(15))} if genuine_optimum else {"refutation": "0"}
    )
    for reply in (not genuine_optimum, forged):
        _substitute(monkeypatch, completed, reply)
        with pytest.raises(OperationBackendError):
            verify_independence_number(claim)


@pytest.mark.parametrize(
    "fields",
    [
        pytest.param(
            {"witness_indices": list(range(2, 15))}, id="wrong-exact-threshold"
        ),
        pytest.param(None, id="wrong-incomplete-threshold"),
        {"refutation": None},
        {"witness_indices": list(range(14))},
        {"witness_indices": [0, 0]},
        {"witness_indices": [True]},
        {"solver_calls": 99},
        {"hypergraph": {"vertices": [], "edges": []}},
    ],
)
def test_producer_checks_each_worker_claim(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, object] | None, solve: Solve
) -> None:
    genuine, reply = solve
    value = json.loads(reply.stdout)["result"]
    if fields is None:
        # A proof excluding 15 vertices cannot exclude a feasible set of 14.
        value = {
            "status": "UNKNOWN",
            "witness_indices": list(range(3, 15)),
            "solver_calls": value["solver_calls"],
            "bound": {"value": 13, "refutation": value["refutation"]},
            "reason": "SOLVER_UNKNOWN",
        }
    else:
        value.update(fields)
    _substitute(monkeypatch, reply, value)
    with pytest.raises(OperationBackendError):
        independence_number(genuine.hypergraph)
