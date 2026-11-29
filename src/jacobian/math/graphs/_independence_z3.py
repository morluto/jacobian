"""Supervise graph-independence workers and bind their evidence to the source."""

from __future__ import annotations

import json
import math
import sys
import time
from itertools import chain, combinations, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from jacobian._execution import (
    BackendFailureReason,
    OperationBackendError,
    OperationExecutionTimeoutError,
    OperationPhaseLease,
    lease_operation_phases,
    request_checkpoint,
    require_execution_deadline,
)
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.math.graphs._independence_search import (
    CanonicalMaximum,
    DisjointBlockBound,
    IncompleteSearch,
    search_outcome,
)
from jacobian.math.graphs._independence_threshold import (
    independent_set_cnf,
)
from jacobian.math.graphs.independence import (
    IndependenceNumberBudget,
    IndependenceNumberResult,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph
from jacobian.math.logic._rup import require_rup_refutation
from jacobian.math.logic._rup_solver import (
    MAX_REFUTATION_BYTES,
    REFUTATION_FILE_BYTES,
)
from jacobian.process import (
    BoundedProcessResult,
    ProcessResourceLimits,
    check_bounded_process_result,
    decode_checked_worker_output,
    run_bounded_process,
    worker_environment,
)

_INDEPENDENCE_WORKER = Path(__file__).with_name("_independence_z3_worker.py")
_WORKER_ERROR_BYTES = 16_384
_WORKER_ADDRESS_SPACE_BYTES = 1_536 * 1024 * 1024
# A proof contains only signed decimal literals, spaces, and JSON-escaped newlines.
_FRAMED_REFUTATION_BYTES = 2 * MAX_REFUTATION_BYTES


def _verification_stdout_limit(graph: SimpleUndirectedGraph) -> int:
    return max(
        1024 + _FRAMED_REFUTATION_BYTES,
        len(encode_worker_result_frame({"larger_witness": list(graph.vertices)})),
    )


def _require_refutation(
    graph: SimpleUndirectedGraph,
    threshold: int,
    proof: str,
    lease: OperationPhaseLease,
    work_limit: int,
    *,
    earlier_than: tuple[int, ...] | None = None,
) -> None:
    axis, clauses = independent_set_cnf(graph, threshold, earlier_than=earlier_than)
    require_rup_refutation(
        clauses,
        len(axis),
        proof,
        work_limit=work_limit,
        checkpoint=lambda: request_checkpoint(
            "during independence refutation", lease=lease
        ),
    )


def _require_block_bound(
    graph: SimpleUndirectedGraph, bound: DisjointBlockBound, optimum: int
) -> None:
    if bound.upper_size(len(graph.vertices)) != optimum:
        raise ValueError("block bound does not meet the witness cardinality")
    blocks = (*bound.cliques, *bound.cycles)
    indices = {i for block in blocks for i in block}
    if len(indices) != sum(map(len, blocks)):
        raise ValueError("bound blocks must have disjoint vertices")
    if any(not 0 <= i < len(graph.vertices) for i in indices):
        raise ValueError("bound block is outside the source vertex axis")
    if any(len(cycle) < 3 for cycle in bound.cycles):
        raise ValueError("bound cycle needs at least three distinct vertices")

    edges = set(graph.edges)
    clique_edges = (pair for block in bound.cliques for pair in combinations(block, 2))
    cycle_edges = (
        pair for cycle in bound.cycles for pair in pairwise((*cycle, cycle[0]))
    )
    for left, right in chain(clique_edges, cycle_edges):
        labels = tuple(sorted((graph.vertices[left], graph.vertices[right])))
        if labels not in edges:
            raise ValueError("bound block requires an edge missing from the source")


def solve_independence_number_values(
    graph: SimpleUndirectedGraph,
    resource_budget: IndependenceNumberBudget,
    *,
    canonicalize_witness: bool = False,
) -> IndependenceNumberResult:
    """Return a checked incumbent or promote an exact, evidenced maximum."""

    wall_seconds = resource_budget.wall_seconds
    upper_work = min(16_000_000, 3_000_000 * wall_seconds)
    earlier_work = (
        min(16_000_000, 1_500_000 * wall_seconds) if canonicalize_witness else 0
    )
    stdout_limit = 2048 + _FRAMED_REFUTATION_BYTES * (2 if canonicalize_witness else 1)
    lease = lease_operation_phases(
        wall_seconds,
        admitted_response_bytes=stdout_limit,
        validation_work=upper_work + earlier_work,
    )
    completed = _run_independence_worker(
        {
            "task": "maximize",
            "graph": graph.model_dump(mode="json"),
            "canonical": canonicalize_witness,
        },
        lease,
        wall_seconds=wall_seconds,
        stdout_limit=stdout_limit,
    )

    def decode(response: object) -> IndependenceNumberResult:
        outcome = search_outcome.validate_python(response)
        if any(not 0 <= index < len(graph.vertices) for index in outcome.witness):
            raise ValueError("witness is outside the source vertex axis")
        witness = tuple(sorted(graph.vertices[index] for index in outcome.witness))
        if isinstance(outcome, IncompleteSearch):
            result = IndependenceNumberResult._from_incumbent(
                graph=graph,
                incumbent_vertices=witness,
                termination_reason=outcome.reason,
                detail="bounded independent-set search did not establish the required optimum",
            )
            result._require_result_shape()
            return result

        if canonicalize_witness != isinstance(outcome, CanonicalMaximum):
            raise ValueError(
                "worker result does not establish the requested witness order"
            )
        result = IndependenceNumberResult._from_optimum(
            graph=graph,
            witness_vertices=witness,
            termination_reason="OPTIMUM_ESTABLISHED"
            if graph.vertices
            else "SPECIAL_CASE",
            detail="source-bound evidence establishes the independent-set optimum",
        )
        result._require_result_shape()
        if isinstance(outcome.upper, DisjointBlockBound):
            _require_block_bound(graph, outcome.upper, len(witness))
        else:
            _require_refutation(
                graph, len(witness) + 1, outcome.upper.refutation, lease, upper_work
            )
        if isinstance(outcome, CanonicalMaximum):
            _require_refutation(
                graph,
                len(witness),
                outcome.earlier_refutation,
                lease,
                earlier_work,
                earlier_than=outcome.witness,
            )
        return result

    result = decode_checked_worker_output(
        completed.stdout,
        decode_result=decode,
        checkpoint=lambda: request_checkpoint(
            "during independence response validation", lease=lease
        ),
        max_frame_bytes=stdout_limit,
    )
    require_execution_deadline(lease.operation_deadline)
    return result


def _run_independence_worker(
    payload: dict[str, Any],
    lease: OperationPhaseLease,
    *,
    wall_seconds: int,
    stdout_limit: int,
) -> BoundedProcessResult:
    deadline = lease.operation_deadline
    try:
        with TemporaryDirectory(prefix="jacobian-graph-independence-") as directory:
            input_bytes = json.dumps(
                {"_deadline": lease.backend_deadline, **payload},
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
            remaining_seconds = lease.backend_deadline - time.monotonic()
            if remaining_seconds <= 0:
                raise OperationExecutionTimeoutError("operation deadline expired")
            completed = run_bounded_process(
                [sys.executable, str(_INDEPENDENCE_WORKER)],
                input_bytes=input_bytes,
                timeout_seconds=remaining_seconds,
                environment=worker_environment(locale="C.UTF-8"),
                stdout_limit=stdout_limit,
                stderr_limit=_WORKER_ERROR_BYTES,
                resource_limits=ProcessResourceLimits(
                    cpu_seconds=max(1, math.ceil(wall_seconds)),
                    address_space_bytes=_WORKER_ADDRESS_SPACE_BYTES,
                    file_size_bytes=REFUTATION_FILE_BYTES,
                ),
                cwd=directory,
            )
    except OSError as exc:
        require_execution_deadline(deadline)
        raise OperationBackendError(BackendFailureReason.STARTUP) from exc
    check_bounded_process_result(completed)
    require_execution_deadline(deadline)
    return completed


def _verify_upper_bound(
    graph: SimpleUndirectedGraph,
    claimed: int,
    *,
    lease: OperationPhaseLease,
    wall_seconds: int,
    stdout_limit: int,
    work_limit: int,
) -> bool:
    """Check strictly larger witnesses under the original verification deadline."""
    deadline = lease.operation_deadline
    completed = _run_independence_worker(
        {
            "task": "verify",
            "graph": graph.model_dump(mode="json"),
            "claimed_optimum": claimed,
        },
        lease,
        wall_seconds=wall_seconds,
        stdout_limit=stdout_limit,
    )

    def checkpoint() -> None:
        request_checkpoint("during independence verification", lease=lease)

    def decode(response: object) -> bool:
        if isinstance(response, dict) and len(response) == 1:
            if "larger_witness" in response:
                witness = response["larger_witness"]
                if (
                    not isinstance(witness, list)
                    or not claimed < len(witness) <= len(graph.vertices)
                    or any(
                        not isinstance(vertex, str) or vertex not in graph.vertices
                        for vertex in witness
                    )
                ):
                    raise ValueError("invalid independent-set counterexample")
                selected = set(witness)
                if len(selected) != len(witness) or any(
                    left in selected and right in selected
                    for left, right in graph.edges
                ):
                    raise ValueError("counterexample is not an independent vertex set")
                return False
            refutation = response.get("refutation")
            if isinstance(refutation, str) and len(refutation) <= MAX_REFUTATION_BYTES:
                _require_refutation(graph, claimed + 1, refutation, lease, work_limit)
                return True
        raise ValueError("independence verification requires a witness or refutation")

    result = decode_checked_worker_output(
        completed.stdout,
        decode_result=decode,
        checkpoint=checkpoint,
        max_frame_bytes=stdout_limit,
    )
    require_execution_deadline(deadline)
    return result
