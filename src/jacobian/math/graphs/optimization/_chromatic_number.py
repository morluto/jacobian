"""Bounded exact chromatic-number operation."""

from __future__ import annotations

import json
import math
import sys
import time
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from jacobian._execution import (
    BackendFailureReason,
    OperationBackendError,
    OperationExecutionTimeoutError,
    lease_operation_phases,
    request_checkpoint,
    require_execution_deadline,
)
from jacobian.catalog.models import MathTool, OperationExample
from jacobian.math.graphs.optimization._chromatic_kernel import (
    CHROMATIC_PROOF_FILE_BYTES,
    MAX_CHROMATIC_REFUTATION_BYTES,
    canonical_graph,
    coloring_cnf,
)
from jacobian.math.graphs.optimization._coloring_models import (
    GraphChromaticNumberOutput,
    GraphChromaticNumberRequest,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph
from jacobian.math.logic._rup import require_rup_refutation
from jacobian.process import (
    ProcessResourceLimits,
    check_bounded_process_result,
    decode_checked_worker_output,
    run_bounded_process,
    worker_environment,
)

_CHROMATIC_NUMBER_WORKER = Path(__file__).with_name("_chromatic_number_worker.py")
_WORKER_OUTPUT_BYTES = 64 * 1024 + 2 * MAX_CHROMATIC_REFUTATION_BYTES
_WORKER_ERROR_BYTES = 16_384
_WORKER_ADDRESS_SPACE_BYTES = 1_536 * 1024 * 1024
_REFUTATION_WORK_LIMIT = 2_000_000


def _decode_chromatic_result(
    response: Any, graph: SimpleUndirectedGraph, checkpoint: Callable[[], None]
) -> GraphChromaticNumberOutput:
    if not isinstance(response, dict) or "vertices" in response:
        raise ValueError(
            "chromatic worker must leave the source vertices to the parent"
        )
    result = GraphChromaticNumberOutput.model_validate(
        {
            key: value
            for key, value in response.items()
            if key not in {"lower_clique", "refutation"}
        }
        | {"vertices": graph.vertices}
    )
    clique = response.get("lower_clique")
    seed = result.tested[0].colors if result.tested else result.lower_bound
    if (
        not isinstance(clique, list)
        or len(clique) != seed
        or any(not isinstance(v, str) or v not in graph.vertices for v in clique)
        or len(set(clique)) != seed
    ):
        raise ValueError("chromatic search must start from a clique in the source")
    edges = set(graph.edges)
    if not all(
        (left, right) in edges for left, right in combinations(sorted(clique), 2)
    ):
        raise ValueError("chromatic lower-bound vertices do not form a clique")

    if any(result.coloring[left] == result.coloring[right] for left, right in edges):
        raise ValueError("chromatic coloring must separate the source edges")
    refutation = response.get("refutation")
    if (
        not isinstance(refutation, str)
        or len(refutation) > MAX_CHROMATIC_REFUTATION_BYTES
    ):
        raise ValueError("invalid private chromatic refutation")
    if seed == result.lower_bound:
        if refutation:
            raise ValueError("the clique already establishes the starting lower bound")
    else:
        # A refutation of the largest rejected threshold excludes every
        # smaller threshold by monotonicity of k-colorability.
        variables, clauses = coloring_cnf(
            canonical_graph(graph), result.lower_bound - 1, clique=tuple(clique)
        )
        require_rup_refutation(
            clauses,
            len(variables),
            refutation,
            work_limit=_REFUTATION_WORK_LIMIT,
            checkpoint=checkpoint,
        )
    return result


def _search_chromatic_number(
    request: GraphChromaticNumberRequest,
) -> GraphChromaticNumberOutput:
    """Run the complete Z3 chromatic search in a bounded owner worker."""

    lease = lease_operation_phases(
        request.resource_budget.wall_seconds,
        admitted_response_bytes=_WORKER_OUTPUT_BYTES,
        validation_work=_REFUTATION_WORK_LIMIT + len(request.graph.vertices) ** 3,
    )
    deadline = lease.operation_deadline
    try:
        with TemporaryDirectory(prefix="jacobian-graph-chromatic-") as directory:
            remaining_seconds = lease.backend_deadline - time.monotonic()
            if remaining_seconds <= 0:
                raise OperationExecutionTimeoutError("operation deadline expired")
            completed = run_bounded_process(
                [sys.executable, str(_CHROMATIC_NUMBER_WORKER)],
                input_bytes=json.dumps(
                    {
                        "_deadline": lease.backend_deadline,
                        **request.model_dump(mode="json"),
                    },
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8"),
                timeout_seconds=remaining_seconds,
                environment=worker_environment(locale="C.UTF-8"),
                stdout_limit=_WORKER_OUTPUT_BYTES,
                stderr_limit=_WORKER_ERROR_BYTES,
                resource_limits=ProcessResourceLimits(
                    cpu_seconds=max(1, math.ceil(request.resource_budget.wall_seconds)),
                    address_space_bytes=_WORKER_ADDRESS_SPACE_BYTES,
                    file_size_bytes=CHROMATIC_PROOF_FILE_BYTES,
                ),
                cwd=directory,
            )
    except OSError as exc:
        require_execution_deadline(deadline)
        raise OperationBackendError(BackendFailureReason.STARTUP) from exc
    check_bounded_process_result(completed)
    require_execution_deadline(deadline)

    def checkpoint() -> None:
        request_checkpoint("during chromatic-number response validation", lease=lease)

    try:
        result = decode_checked_worker_output(
            completed.stdout,
            decode_result=lambda response: _decode_chromatic_result(
                response, request.graph, checkpoint
            ),
            checkpoint=checkpoint,
            max_frame_bytes=_WORKER_OUTPUT_BYTES,
        )
    except (TypeError, ValueError) as exc:
        request_checkpoint("during chromatic-number response validation")
        require_execution_deadline(deadline)
        raise OperationBackendError(BackendFailureReason.MALFORMED_RESPONSE) from exc
    request_checkpoint("after chromatic-number response validation")
    if time.monotonic() >= deadline:
        raise OperationExecutionTimeoutError("operation deadline expired")
    return result


CHROMATIC_NUMBER_OPERATION = MathTool(
    operation_id="graph.invariant.chromatic_number.compute",
    title="Exact chromatic number",
    description=(
        "Compute the exact chromatic number of a bounded simple undirected "
        "graph by bounded Z3 k-colorability decisions. An incomplete search can return "
        "an UNKNOWN result with established bounds and the search trace."
        " Worker failures and parent deadline expiry raise execution errors; a valid partial result must arrive before that deadline."
    ),
    request_type=GraphChromaticNumberRequest,
    result_type=GraphChromaticNumberOutput,
    run=_search_chromatic_number,
    tags=(
        "graph",
        "invariant",
        "chromatic_number",
        "exact",
        "bounded",
        "z3",
    ),
    examples=(
        OperationExample(
            name="triangle_chromatic_number",
            description="Compute a triangle's chromatic number (3); vertices must be unique and edges must not self-loop.",
            input={
                "graph": {
                    "vertices": ["a", "b", "c"],
                    "edges": [["a", "b"], ["b", "c"], ["a", "c"]],
                }
            },
        ),
    ),
)
