"""Independence bounds and verifier decisions must follow from the source."""

import json
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from jacobian._execution import OperationBackendError
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.math.combinatorics.finite_structures.hypergraphs import (
    FiniteHypergraph,
    _independence_z3,
    independence_number,
    verify_independence_number,
)
from jacobian.process import BoundedProcessResult, run_bounded_process


def _forbidden_triple() -> FiniteHypergraph:
    vertices = tuple(f"v{i:02}" for i in range(15))
    # All 15 vertices contain the forbidden triple, while dropping v00 gives 14.
    return FiniteHypergraph(
        vertices=vertices, edges=(("triple", (vertices[0], vertices[2], vertices[4])),)
    )


def _substitute(
    monkeypatch: pytest.MonkeyPatch, change: Callable[[Any], object]
) -> None:
    def alter(*args: Any, **kwargs: Any) -> BoundedProcessResult:
        completed = run_bounded_process(*args, **kwargs)
        assert completed.returncode == 0
        value = json.loads(completed.stdout)["result"]
        return replace(completed, stdout=encode_worker_result_frame(change(value)))

    monkeypatch.setattr(_independence_z3, "run_bounded_process", alter)


@pytest.mark.parametrize("exact", [True, False])
def test_worker_cannot_lower_the_hypergraph_upper_bound_without_evidence(
    monkeypatch: pytest.MonkeyPatch, exact: bool
) -> None:
    source = _forbidden_triple()
    genuine = independence_number(source)
    assert genuine.independence_number == 14

    def lower_bound(value: dict[str, Any]) -> object:
        # Reuse the proof excluding size 15 at the wrong, feasible threshold 14.
        if exact:
            return {**value, "witness_indices": list(range(2, 15))}
        return {
            "status": "UNKNOWN",
            "witness_indices": list(range(3, 15)),
            "solver_calls": value["solver_calls"],
            "bound": {"value": 13, "refutation": value["refutation"]},
            "reason": "SOLVER_UNKNOWN",
        }

    _substitute(monkeypatch, lower_bound)
    with pytest.raises(OperationBackendError):
        independence_number(source)


@pytest.mark.parametrize("genuine_optimum", [True, False])
def test_hypergraph_verifier_rejects_an_unsupported_decision(
    monkeypatch: pytest.MonkeyPatch, genuine_optimum: bool
) -> None:
    source = _forbidden_triple()
    genuine = independence_number(source)
    claim = (
        genuine
        if genuine_optimum
        else genuine.model_copy(
            update={
                "independence_number": 13,
                "incumbent_vertices": source.vertices[2:],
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

        def replace_reply(_value: object, replacement: object = reply) -> object:
            return replacement

        with monkeypatch.context() as scoped:
            _substitute(scoped, replace_reply)
            with pytest.raises(OperationBackendError):
                verify_independence_number(claim)


@pytest.mark.parametrize(
    "fields",
    [
        {"refutation": None},
        {"witness_indices": list(range(14))},
        {"witness_indices": [0, 0]},
        {"witness_indices": [True]},
        {"solver_calls": 99},
        {"hypergraph": {"vertices": [], "edges": []}},
    ],
)
def test_producer_checks_each_worker_claim(
    monkeypatch: pytest.MonkeyPatch, fields: dict[str, object]
) -> None:
    source = _forbidden_triple()
    _substitute(monkeypatch, lambda value: {**value, **fields})
    with pytest.raises(OperationBackendError):
        independence_number(source)
