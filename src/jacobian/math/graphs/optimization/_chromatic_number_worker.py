"""Isolated Z3 adapter for the bounded chromatic-number operation."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from jacobian._execution import (
    BackendFailureReason,
    OperationBackendError,
    request_execution,
)
from jacobian._worker_errors import bind_worker_deadline, worker_execution_errors
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.math.graphs.optimization._chromatic_kernel import (
    solve_chromatic_number,
)
from jacobian.math.graphs.optimization._coloring_models import (
    GraphChromaticNumberRequest,
)


def main() -> int:
    started = time.monotonic()
    try:
        payload: Any = json.loads(sys.stdin.buffer.read())
        bind_worker_deadline(payload)
        request = GraphChromaticNumberRequest.model_validate(payload)
        search = solve_chromatic_number(
            request.graph,
            wall_seconds=request.resource_budget.wall_seconds,
            started=started,
            proof_path=Path("chromatic.drat"),
        )
        sys.stdout.buffer.write(
            encode_worker_result_frame(
                search.result.model_dump(mode="json", exclude={"vertices"})
                | {"lower_clique": search.lower_clique, "refutation": search.refutation}
            )
        )
        return 0
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT) from exc


if __name__ == "__main__":
    with worker_execution_errors(), request_execution(time.monotonic()):
        raise SystemExit(main())
