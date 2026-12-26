"""Dispatch boundaries for bounded logic operations."""

from __future__ import annotations

from types import ModuleType

import pytest

from jacobian._execution import (
    BackendFailureReason,
    OperationBackendError,
    OperationResourceExhaustedError,
)
from jacobian.catalog.catalog import Catalog
from jacobian.dispatch import invoke_operation
from jacobian.math.logic import _sat, _smt, _unsat_core
from jacobian.process import BoundedProcessResult


def _positive_integer_query() -> dict[str, str]:
    return {
        "logic": "QF_LIA",
        "smtlib": (
            "(set-logic QF_LIA)\n(declare-const x Int)\n(assert (> x 0))\n(check-sat)"
        ),
    }


def _contradictory_bounds_core() -> dict[str, str]:
    return {
        "logic": "QF_LIA",
        "smtlib": (
            "(set-logic QF_LIA)\n"
            "(declare-const x Int)\n"
            "(assert (>= x 1))\n"
            "(assert (<= x 0))\n"
            "(check-sat)"
        ),
    }


def _positive_cnf_query() -> dict[str, object]:
    return {"cnf": {"variables": ["x"], "clauses": [[1]]}}


def _worker_result(returncode: int, stdout: bytes) -> BoundedProcessResult:
    return BoundedProcessResult(
        returncode=returncode,
        stdout=stdout,
        stderr=b"",
        stdout_exceeded=False,
        stderr_exceeded=False,
        timed_out=False,
    )


@pytest.mark.parametrize(
    ("operation_id", "owner", "payload"),
    [
        ("sat.solve", _sat, _positive_cnf_query()),
        ("smt.solve", _smt, _positive_integer_query()),
    ],
    ids=["sat", "smt"],
)
def test_dispatch_reports_worker_memory_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
    operation_id: str,
    owner: ModuleType,
    payload: dict[str, object],
) -> None:
    """A valid request must surface the worker's exhausted budget."""
    completed = _worker_result(
        0,
        b'{"kind":"execution_error","stage":"operation_execution","resource":"memory"}',
    )
    monkeypatch.setattr(
        owner, "run_bounded_process", lambda *_args, **_kwargs: completed
    )
    with pytest.raises(OperationResourceExhaustedError) as caught:
        invoke_operation(operation_id, payload, Catalog.open())
    assert caught.value.resource == "memory"


def test_dispatch_reports_unsat_core_worker_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    completed = _worker_result(2, b"")
    monkeypatch.setattr(
        _unsat_core, "run_bounded_process", lambda *_args, **_kwargs: completed
    )
    with pytest.raises(OperationBackendError) as caught:
        invoke_operation("smt.unsat_core", _contradictory_bounds_core(), Catalog.open())
    assert caught.value.reason == BackendFailureReason.ABNORMAL_EXIT
