"""Isolated Z3 adapter for bounded hypergraph independence kernels."""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from jacobian._execution import (
    BackendFailureReason,
    OperationBackendError,
    request_execution,
)
from jacobian._worker_errors import bind_worker_deadline, worker_execution_errors
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.math.combinatorics.finite_structures.hypergraphs._independence_z3 import (
    _solve_independence_number_kernel,
    _verify_independence_upper_bound_kernel,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
    FiniteHypergraph,
    HypergraphIndependenceBudget,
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
            sys.stdout.buffer.write(
                encode_worker_result_frame(
                    _verify_independence_upper_bound_kernel(source, bound)
                )
            )
            return 0
        if kind == "solve":
            resource_budget = HypergraphIndependenceBudget.model_validate(
                payload["resource_budget"]
            )
            result = _solve_independence_number_kernel(source, resource_budget)
            sys.stdout.buffer.write(
                encode_worker_result_frame(
                    result.model_dump(
                        mode="json",
                        exclude={
                            "hypergraph",
                            "resource_budget",
                        },
                    ),
                )
            )
            return 0
        raise ValueError("worker payload has invalid kind")
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT) from exc


if __name__ == "__main__":
    with worker_execution_errors(), request_execution(time.monotonic()):
        raise SystemExit(main())
