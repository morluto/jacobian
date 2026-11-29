"""Isolated Z3 adapter for one bounded graph-independence optimization."""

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
from jacobian.math.graphs._independence_search import search_maximum
from jacobian.math.graphs._independence_threshold import (
    decide_threshold,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph
from jacobian.math.logic._rup_solver import (
    FeasibleSelection,
    UnfinishedSelection,
)


def main() -> int:
    try:
        payload: Any = json.loads(sys.stdin.buffer.read())
        bind_worker_deadline(payload)
        if not isinstance(payload, dict):
            raise ValueError("worker payload must be an object")
        graph = SimpleUndirectedGraph.model_validate(payload["graph"])
        proof = Path("independent-set.drat")
        if payload["task"] == "verify":
            claimed = payload["claimed_optimum"]
            if type(claimed) is not int or not 0 <= claimed <= len(graph.vertices):
                raise ValueError("claimed optimum must be a cardinality in the graph")
            decision = decide_threshold(graph, claimed + 1, proof)
            if isinstance(decision, UnfinishedSelection):
                raise OperationExecutionTimeoutError(
                    "independence-number verification did not finish"
                )
            result: dict[str, Any]
            if isinstance(decision, FeasibleSelection):
                result = {
                    "larger_witness": [graph.vertices[i] for i in decision.indices]
                }
            else:
                result = {"refutation": decision.additions}
        elif payload["task"] == "maximize":
            canonical = payload["canonical"]
            if type(canonical) is not bool:
                raise ValueError("canonical selection must be explicitly requested")
            result = search_maximum(graph, proof, canonical=canonical).model_dump(
                mode="json"
            )
        else:
            raise ValueError("unknown independence worker task")
        sys.stdout.buffer.write(encode_worker_result_frame(result))
        return 0
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT) from exc


if __name__ == "__main__":
    with worker_execution_errors(), request_execution(time.monotonic()):
        raise SystemExit(main())
