import json
from dataclasses import replace
from typing import Any

import pytest

from jacobian._execution import BackendFailureReason, OperationBackendError
from jacobian.math.logic import _sat
from jacobian.math.logic._cnf import CanonicalCnf
from jacobian.process import BoundedProcessResult, run_bounded_process


@pytest.mark.parametrize("substitute", ["bare_status", "different_formula"])
@pytest.mark.parametrize("active_axis", [(1, 2), (1, 3)])
def test_a_satisfiable_source_cannot_be_refuted_by_a_worker_reply(
    monkeypatch: pytest.MonkeyPatch, substitute: str, active_axis: tuple[int, int]
) -> None:
    # Setting both active variables true satisfies these clauses. Adding the
    # blocking clause for that assignment makes the formula unsatisfiable.
    left, right = active_axis
    clauses = ((-left, right), (left, -right), active_axis)
    request = _sat.SatSolveRequest(
        cnf=CanonicalCnf(variables=("x", "y", "z"), clauses=clauses)
    )
    peer = CanonicalCnf(
        variables=request.cnf.variables, clauses=((-left, -right), *clauses)
    )
    assignment = _sat.solve_sat(request).assignment
    assert assignment is not None and len(assignment) == 3
    assert assignment[left - 1] and assignment[right - 1]
    if substitute == "different_formula":
        assert _sat.solve_sat(_sat.SatSolveRequest(cnf=peer)).outcome == "UNSAT"

    def substituted(*args: Any, **kwargs: Any) -> BoundedProcessResult:
        if substitute == "bare_status":
            real = run_bounded_process(*args, **kwargs)
            return replace(real, stdout=b'{"outcome":"UNSAT"}')
        payload = json.loads(kwargs["input_bytes"])
        payload["cnf"] = peer.model_dump(mode="json")
        return run_bounded_process(
            *args, **{**kwargs, "input_bytes": json.dumps(payload).encode()}
        )

    monkeypatch.setattr(_sat, "run_bounded_process", substituted)
    with pytest.raises(OperationBackendError) as error:
        _sat.solve_sat(request)
    assert error.value.reason == (
        BackendFailureReason.MALFORMED_RESPONSE
        if substitute == "bare_status"
        else BackendFailureReason.INVALID_OUTPUT
    )
