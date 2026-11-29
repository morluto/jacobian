"""Isolated Z3 adapter for bounded hypergraph independence kernels."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from jacobian._execution import (
    BackendFailureReason,
    OperationBackendError,
    OperationExecutionTimeoutError,
    request_execution,
)
from jacobian._worker_errors import bind_worker_deadline, worker_execution_errors
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.math.combinatorics.finite_structures.hypergraphs._independence_search import (
    search_independence,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs._independence_threshold import (
    IndependenceThresholdPlan,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
    FiniteHypergraph,
    HypergraphIndependenceBudget,
)
from jacobian.math.logic._rup_solver import (
    FeasibleSelection,
    UnfinishedSelection,
    decide_selection,
)


def main() -> int:
    try:
        payload: Any = json.loads(sys.stdin.buffer.read())
        bind_worker_deadline(payload)
        if not isinstance(payload, dict):
            raise ValueError("worker payload must be an object")
        kind = payload["kind"]
        source = FiniteHypergraph.model_validate(payload["hypergraph"])
        if kind == "verify_upper_bound":
            bound = payload["upper_bound"]
            if type(bound) is not int or not 0 <= bound <= len(source.vertices):
                raise ValueError("upper bound must be a cardinality in the hypergraph")
            plan = IndependenceThresholdPlan.from_source(source)
            axis, clauses = plan.cnf(bound + 1)
            decision = decide_selection(
                axis, clauses, len(source.vertices), Path("upper.drat")
            )
            if isinstance(decision, UnfinishedSelection):
                raise OperationExecutionTimeoutError(
                    "hypergraph independence verification did not finish"
                )
            reply = (
                {"larger_indices": decision.indices}
                if isinstance(decision, FeasibleSelection)
                else {"refutation": decision.additions}
            )
            sys.stdout.buffer.write(encode_worker_result_frame(reply))
            return 0
        if kind == "solve":
            resource_budget = HypergraphIndependenceBudget.model_validate(
                payload["resource_budget"]
            )
            result = search_independence(source, resource_budget, Path("upper.drat"))
            sys.stdout.buffer.write(
                encode_worker_result_frame(
                    result.model_dump(mode="json"),
                )
            )
            return 0
        raise ValueError("worker payload has invalid kind")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT) from exc


if __name__ == "__main__":
    with worker_execution_errors(), request_execution(time.monotonic()):
        raise SystemExit(main())
