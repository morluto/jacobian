"""Private Z3 backend for bounded hypergraph independence-number search."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from jacobian._execution import (
    BackendFailureReason,
    OperationBackendError,
    OperationPhaseLease,
    lease_operation_phases,
    request_checkpoint,
    require_execution_deadline,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs._independence_checks import (
    _independence_upper_bound,
    _is_independent,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs._independence_search import (
    ExhaustedSearch,
    search_outcome,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs._independence_threshold import (
    IndependenceThresholdPlan,
)
from jacobian.math.combinatorics.finite_structures.hypergraphs._models import (
    FiniteHypergraph,
    HypergraphIndependenceBudget,
    HypergraphIndependenceResult,
)
from jacobian.math.logic._rup import require_rup_refutation
from jacobian.math.logic._rup_solver import MAX_REFUTATION_BYTES, REFUTATION_FILE_BYTES
from jacobian.process import (
    ProcessResourceLimits,
    check_bounded_process_result,
    decode_checked_worker_output,
    run_bounded_process,
    worker_environment,
)

_INDEPENDENCE_WORKER = Path(__file__).with_name("_independence_z3_worker.py")
EVIDENCE_RESPONSE_BYTES = 2048 + 2 * MAX_REFUTATION_BYTES
_WORKER_ERROR_BYTES = 16_384
_WORKER_ADDRESS_SPACE_BYTES = 1_536 * 1024 * 1024


def _run_independence_worker(
    payload: dict[str, object],
    *,
    deadline: float,
) -> object:
    """Run one complete Z3 kernel in an isolated bounded owner process."""

    require_execution_deadline(deadline)
    try:
        with TemporaryDirectory(
            prefix="jacobian-hypergraph-independence-"
        ) as directory:
            input_bytes = json.dumps(
                {"_deadline": deadline, **payload},
                separators=(",", ":"),
                ensure_ascii=False,
            ).encode("utf-8")
            require_execution_deadline(deadline)
            timeout_seconds = deadline - time.monotonic()
            completed = run_bounded_process(
                [sys.executable, str(_INDEPENDENCE_WORKER)],
                input_bytes=input_bytes,
                timeout_seconds=timeout_seconds,
                environment=worker_environment(locale="C.UTF-8"),
                stdout_limit=EVIDENCE_RESPONSE_BYTES,
                stderr_limit=_WORKER_ERROR_BYTES,
                resource_limits=ProcessResourceLimits(
                    cpu_seconds=max(1, math.ceil(timeout_seconds)),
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
    response: object = decode_checked_worker_output(
        completed.stdout,
        decode_result=lambda value: value,
        checkpoint=lambda: require_execution_deadline(deadline),
        max_frame_bytes=EVIDENCE_RESPONSE_BYTES,
    )
    require_execution_deadline(deadline)
    return response


def refutation_work_budget(wall_seconds: int) -> int:
    return min(16_000_000, 3_000_000 * wall_seconds)


def solve_independence_number(
    source: FiniteHypergraph,
    resource_budget: HypergraphIndependenceBudget,
) -> HypergraphIndependenceResult:
    """Bind the checked worker witness and bound to the submitted source."""

    work_limit = refutation_work_budget(resource_budget.wall_seconds)
    lease = lease_operation_phases(
        resource_budget.wall_seconds,
        admitted_response_bytes=EVIDENCE_RESPONSE_BYTES,
        validation_work=work_limit,
    )
    response = _run_independence_worker(
        {
            "kind": "solve",
            "hypergraph": source.model_dump(mode="json"),
            "resource_budget": resource_budget.model_dump(mode="json"),
        },
        deadline=lease.backend_deadline,
    )
    require_execution_deadline(lease.operation_deadline)
    try:
        outcome = search_outcome.validate_python(response)
        vertices = _vertex_witness(source, outcome.witness_indices)
        source_upper = _independence_upper_bound(source)
        if isinstance(outcome, ExhaustedSearch):
            result = HypergraphIndependenceResult._incomplete(
                hypergraph=source,
                resource_budget=resource_budget,
                incumbent_vertices=vertices,
                upper_bound=(
                    source_upper if outcome.bound is None else outcome.bound.value
                ),
                solver_calls=outcome.solver_calls,
                termination_reason=outcome.reason,
                detail="threshold search stopped with a feasible witness and an upper bound",
            )
            proof = outcome.bound.refutation if outcome.bound is not None else None
        else:
            result = HypergraphIndependenceResult._complete(
                hypergraph=source,
                resource_budget=resource_budget,
                incumbent_vertices=vertices,
                solver_calls=outcome.solver_calls,
                detail="threshold search established coincident lower and upper bounds",
            )
            proof = outcome.refutation
        result._require_source_claim()
        if proof is not None:
            require_upper_refutation(
                source, result.upper_bound, proof, lease=lease, work_limit=work_limit
            )
        elif result.upper_bound != source_upper:
            raise ValueError("a tighter bound requires a refutation")
    except ValueError as exc:
        require_execution_deadline(lease.operation_deadline)
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT) from exc
    require_execution_deadline(lease.operation_deadline)
    return result


def _vertex_witness(
    source: FiniteHypergraph, indices: tuple[int, ...]
) -> tuple[str, ...]:
    if any(not 0 <= i < len(source.vertices) for i in indices):
        raise ValueError("witness index is outside the hypergraph vertex axis")
    if tuple(sorted(set(indices))) != indices:
        raise ValueError("witness indices must be distinct and in declared order")
    return tuple(source.vertices[i] for i in indices)


def verify_independence_upper_bound(
    source: FiniteHypergraph,
    claim: int,
    *,
    lease: OperationPhaseLease,
    work_limit: int,
) -> bool:
    """Check a source-bound counterexample or refutation of a larger set."""
    response = _run_independence_worker(
        {
            "kind": "verify_upper_bound",
            "hypergraph": source.model_dump(mode="json"),
            "upper_bound": claim,
        },
        deadline=lease.backend_deadline,
    )
    require_execution_deadline(lease.operation_deadline)
    if isinstance(response, dict) and len(response) == 1:
        indices = response.get("larger_indices")
        if (
            isinstance(indices, list)
            and claim < len(indices) <= len(source.vertices)
            and all(type(i) is int and 0 <= i < len(source.vertices) for i in indices)
        ):
            witness = {source.vertices[i] for i in indices}
            if len(witness) == len(indices) and _is_independent(source, witness):
                require_execution_deadline(lease.operation_deadline)
                return False
        proof = response.get("refutation")
        if isinstance(proof, str) and len(proof) <= MAX_REFUTATION_BYTES:
            try:
                require_upper_refutation(
                    source, claim, proof, lease=lease, work_limit=work_limit
                )
            except ValueError as exc:
                require_execution_deadline(lease.operation_deadline)
                raise OperationBackendError(
                    BackendFailureReason.MALFORMED_RESPONSE
                ) from exc
            require_execution_deadline(lease.operation_deadline)
            return True
    raise OperationBackendError(BackendFailureReason.MALFORMED_RESPONSE)


def require_upper_refutation(
    source: FiniteHypergraph,
    bound: int,
    proof: str,
    *,
    lease: OperationPhaseLease,
    work_limit: int,
) -> None:
    axis, clauses = IndependenceThresholdPlan.from_source(source).cnf(bound + 1)
    require_rup_refutation(
        clauses,
        len(axis),
        proof,
        work_limit=work_limit,
        checkpoint=lambda: request_checkpoint(
            "during hypergraph independence refutation", lease=lease
        ),
    )


__all__: list[str] = []
