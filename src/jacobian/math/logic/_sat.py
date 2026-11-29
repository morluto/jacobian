"""Bounded SAT solver contracts."""

from __future__ import annotations

import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    Field,
    StrictBool,
    StrictInt,
    TypeAdapter,
    model_validator,
)
from pydantic_core import PydanticCustomError

from jacobian._execution import (
    BackendFailureReason,
    OperationBackendError,
    OperationExecutionCancelledError,
    OperationExecutionTimeoutError,
    require_execution_deadline,
)
from jacobian._models import StrictModel
from jacobian._worker_errors import decode_worker_execution_error
from jacobian.math.logic._cnf import (
    _MAX_VARIABLES,
    CanonicalCnf,
    SatAssignmentCheckRequest,
    check_sat_assignment,
)
from jacobian.math.logic._rup_hints import (
    PROOF_BYTE_LIMIT,
    PROOF_FILE,
    require_hinted_refutation,
)
from jacobian.math.logic._smt import (
    _DEFAULT_LOGIC_TIMEOUT_MS,
    _LOGIC_TIMEOUT_DESCRIPTION,
    _MAX_LOGIC_TIMEOUT_MS,
    _execution_deadline,
    _require_execution_deadline,
    _solver_settings,
)
from jacobian.math.logic._solver_errors import (
    _classify_exhaustion,
    _project_unknown,
    _raise_exhaustion,
    _UnknownResource,
)
from jacobian.process import (
    ProcessResourceLimits,
    check_bounded_process_result,
    run_bounded_process,
    worker_environment,
)

_SAT_WORKER = Path(__file__).with_name("_sat_worker.py")
_SAT_WORKER_OUTPUT_BYTES = 64 * 1024
_SAT_WORKER_ERROR_BYTES = 16_384
_SAT_WORKER_ADDRESS_SPACE_BYTES = 1_536 * 1024 * 1024


class SatSolveRequest(StrictModel):
    cnf: CanonicalCnf
    timeout_ms: StrictInt = Field(
        default=_DEFAULT_LOGIC_TIMEOUT_MS,
        ge=1,
        le=_MAX_LOGIC_TIMEOUT_MS,
        description=_LOGIC_TIMEOUT_DESCRIPTION,
    )


class SatSolveResult(StrictModel):
    """One solver outcome bound to the exact canonical CNF it answers."""

    source: SatSolveRequest
    outcome: Literal["SAT", "UNSAT", "UNKNOWN"]
    assignment: tuple[StrictBool, ...] | None = Field(
        default=None, max_length=_MAX_VARIABLES
    )
    exhausted: _UnknownResource | None = Field(default=None)
    detail: str | None = Field(default=None, max_length=1_024)

    @model_validator(mode="after")
    def bind_assignment_to_outcome(self) -> Self:
        if (self.outcome == "SAT") != (self.assignment is not None):
            raise PydanticCustomError(
                "logic.sat_assignment_outcome",
                "only a SAT result may carry an assignment",
            )
        if self.assignment is not None and len(self.assignment) != len(
            self.source.cnf.variables
        ):
            raise PydanticCustomError(
                "logic.sat_assignment_length",
                "a SAT assignment must cover the source CNF variable axis",
            )
        if self.exhausted is not None and self.outcome != "UNKNOWN":
            raise PydanticCustomError(
                "logic.unknown_exhaustion",
                "only an UNKNOWN result may name an exhausted budget",
            )
        return self


class _Feasible(StrictModel):
    outcome: Literal["SAT"] = "SAT"
    assignment: tuple[StrictBool, ...] = Field(max_length=_MAX_VARIABLES)


class _Refuted(StrictModel):
    outcome: Literal["UNSAT"] = "UNSAT"
    proof: Literal["rup_hints_v1"]


class _Inconclusive(StrictModel):
    outcome: Literal["UNKNOWN"] = "UNKNOWN"
    exhausted: _UnknownResource | None = None
    detail: str | None = Field(default=None, max_length=1_024)


_WorkerOutcome = _Feasible | _Refuted | _Inconclusive
_WORKER_OUTCOME: TypeAdapter[_WorkerOutcome] = TypeAdapter(
    Annotated[_WorkerOutcome, Field(discriminator="outcome")]
)


def _solve_sat_kernel(
    *, cnf: CanonicalCnf, timeout_ms: int, proof_path: Path
) -> _WorkerOutcome:
    """Run one complete Z3 SAT lifecycle inside the owned worker process."""

    try:
        import z3
    except (ImportError, OSError) as exc:
        raise OperationBackendError(BackendFailureReason.INITIALIZATION) from exc

    try:
        context = z3.Context(proof=True)
        variables = tuple(
            z3.Bool(f"v{index}", ctx=context) for index in range(len(cnf.variables))
        )
        solver = z3.Solver(ctx=context)
        solver.set(**_solver_settings(timeout_ms))
        for clause in cnf.clauses:
            terms = tuple(
                variables[abs(literal) - 1]
                if literal > 0
                else z3.Not(variables[abs(literal) - 1])
                for literal in clause
            )
            solver.add(z3.Or(*terms) if terms else z3.BoolVal(False, ctx=context))
        outcome = solver.check()
        if outcome == z3.sat:
            model = solver.model()
            return _Feasible(
                assignment=tuple(
                    z3.is_true(model.eval(variable, model_completion=True))
                    for variable in variables
                )
            )
        if outcome == z3.unsat:
            from jacobian.math.logic._z3_cnf_proof import write_refutation

            proof = solver.proof()
            del solver
            write_refutation(proof, variables, cnf.clauses, proof_path)
            return _Refuted(proof="rup_hints_v1")
    except (OperationExecutionTimeoutError, OperationExecutionCancelledError):
        raise
    except ValueError as exc:
        raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT) from exc
    except (OSError, z3.Z3Exception) as exc:
        exhausted = _classify_exhaustion(str(exc))
        if exhausted is not None:
            _raise_exhaustion(exhausted, cause=exc)
        raise OperationBackendError(BackendFailureReason.ABNORMAL_EXIT) from exc
    exhausted, detail = _project_unknown(solver.reason_unknown())
    return _Inconclusive(exhausted=exhausted, detail=detail)


def _project_worker_result(
    request: SatSolveRequest, response: bytes, proof_path: Path, deadline: float
) -> SatSolveResult:
    try:
        payload: object = json.loads(response.decode("utf-8"))
        require_execution_deadline(deadline)
        decode_worker_execution_error(payload)
        outcome = _WORKER_OUTCOME.validate_python(payload)
    except (TypeError, ValueError) as exc:
        require_execution_deadline(deadline)
        raise OperationBackendError(BackendFailureReason.MALFORMED_RESPONSE) from exc
    if isinstance(outcome, _Feasible):
        try:
            assignment = SatAssignmentCheckRequest(
                cnf=request.cnf, assignment=outcome.assignment
            )
        except ValueError as exc:
            raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT) from exc
        accepted = check_sat_assignment(assignment).satisfies
        _require_execution_deadline(deadline, "after SAT assignment check")
        if not accepted:
            raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT)
        return SatSolveResult(
            source=request, outcome="SAT", assignment=outcome.assignment
        )
    if isinstance(outcome, _Refuted):
        try:
            require_hinted_refutation(
                request.cnf.clauses,
                len(request.cnf.variables),
                proof_path,
                checkpoint=lambda: _require_execution_deadline(
                    deadline, "during SAT refutation check"
                ),
            )
        except (OSError, ValueError) as exc:
            _require_execution_deadline(deadline, "after SAT refutation check")
            raise OperationBackendError(BackendFailureReason.INVALID_OUTPUT) from exc
        _require_execution_deadline(deadline, "after SAT refutation check")
        return SatSolveResult(source=request, outcome="UNSAT")
    if outcome.exhausted is not None:
        _raise_exhaustion(outcome.exhausted)
    _require_execution_deadline(deadline, "after SAT result projection")
    return SatSolveResult(source=request, outcome="UNKNOWN", detail=outcome.detail)


def _run_sat_worker(request: SatSolveRequest) -> SatSolveResult:
    """Project one killable SAT worker invocation onto the public result."""

    deadline = _execution_deadline(request.timeout_ms, "before SAT worker")
    try:
        with tempfile.TemporaryDirectory(prefix="jacobian-sat-") as worker_directory:
            remaining_seconds = deadline - time.monotonic()
            if remaining_seconds <= 0:
                raise OperationExecutionTimeoutError(
                    "request deadline expired before SAT worker"
                )
            completed = run_bounded_process(
                [sys.executable, str(_SAT_WORKER)],
                input_bytes=json.dumps(
                    {"_deadline": deadline, **request.model_dump(mode="json")},
                    separators=(",", ":"),
                ).encode("utf-8"),
                timeout_seconds=remaining_seconds,
                environment=worker_environment(locale="C.UTF-8"),
                stdout_limit=_SAT_WORKER_OUTPUT_BYTES,
                stderr_limit=_SAT_WORKER_ERROR_BYTES,
                resource_limits=ProcessResourceLimits(
                    cpu_seconds=max(1, math.ceil(request.timeout_ms / 1_000)),
                    address_space_bytes=_SAT_WORKER_ADDRESS_SPACE_BYTES,
                    file_size_bytes=PROOF_BYTE_LIMIT,
                ),
                cwd=worker_directory,
            )
            check_bounded_process_result(completed)
            require_execution_deadline(deadline)
            return _project_worker_result(
                request, completed.stdout, Path(worker_directory) / PROOF_FILE, deadline
            )
    except (OperationExecutionCancelledError, OperationExecutionTimeoutError):
        raise
    except OSError as exc:
        require_execution_deadline(deadline)
        raise OperationBackendError(BackendFailureReason.STARTUP) from exc


def solve_sat(request: SatSolveRequest) -> SatSolveResult:
    """Solve one canonical CNF in a killable owner-local Z3 worker."""

    return _run_sat_worker(request)


__all__ = [
    "SatSolveRequest",
    "SatSolveResult",
    "_run_sat_worker",
    "_solve_sat_kernel",
    "solve_sat",
]
