"""Native execution failures retain the CLI's nonzero, no-result path."""

import json
from typing import Never

import pytest
from pydantic import StrictInt
from tests.support.rationals import rational_payload as q
from typer.testing import CliRunner

from jacobian._execution import (
    BackendFailureReason,
    ExecutionResource,
    OperationBackendError,
    OperationExecutionTimeoutError,
    OperationResourceExhaustedError,
)
from jacobian._models import StrictModel
from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import MathTool
from jacobian.cli import app
from jacobian.math.logic import _sat


@pytest.mark.parametrize(
    "error",
    [
        OperationBackendError(BackendFailureReason.STARTUP),
        OperationResourceExhaustedError(ExecutionResource.WORK),
        OperationExecutionTimeoutError("operation deadline expired"),
    ],
)
def test_cli_execution_failure_has_no_mathematical_output(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def fail(*args: object, **kwargs: object) -> Never:
        raise error from RuntimeError("private marker")

    monkeypatch.setattr(_sat, "_run_sat_worker", fail)
    result = CliRunner().invoke(
        app,
        ["run", "sat.solve", "--json", '{"cnf":{"variables":["x"],"clauses":[[1]]}}'],
    )
    assert result.exit_code != 0
    assert not result.stdout.strip()
    assert "private marker" not in result.output
    assert str(error) in result.stderr


def test_cli_lp_beyond_old_basis_allowance_returns_exact_result() -> None:
    n, m = 18, 6
    payload = {
        "program": {
            "variables": [f"x{i}" for i in range(n)],
            "objective": [q(1)] * n,
            "coefficients": [[q((j + 1) ** i) for j in range(n)] for i in range(m)],
            "rhs": [q(-1)] * m,
        }
    }
    result = CliRunner().invoke(
        app,
        [
            "run",
            "optimization.linear.rational_optimum.compute",
            "--json",
            json.dumps(payload),
        ],
    )
    assert result.exit_code == 0
    output = json.loads(result.stdout)
    assert output["output"]["status"] == "INFEASIBLE"
    assert not result.stderr


def test_cli_separates_invalid_requests_and_invalid_result_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Integer(StrictModel):
        value: StrictInt

    sentinel = "unprojected-result-" + "q" * 240

    def compute(request: Integer) -> Integer:
        if request.value == 0:
            raise ValueError("backend failed")
        if request.value < 0:
            return Integer.model_validate({"value": sentinel})
        return Integer(value=request.value**2)

    catalog = Catalog(
        (
            MathTool(
                operation_id="test.integer.square",
                title="Square an integer",
                description="Return the integer square.",
                request_type=Integer,
                result_type=Integer,
                run=compute,
            ),
        )
    )
    monkeypatch.setattr(Catalog, "open", lambda: catalog)
    runner = CliRunner()
    cases = (
        ("3", None, None),
        ('"bad"', "INVALID_ARGUMENT", None),
        ("0", "COMMAND_FAILED", "backend failed"),
        ("-3", "COMMAND_FAILED", "operation returned an invalid typed result"),
    )
    for raw, code, message in cases:
        result = runner.invoke(
            app, ["run", "test.integer.square", "--json", '{"value":' + raw + "}"]
        )
        if code is None:
            assert result.exit_code == 0
            assert json.loads(result.stdout)["output"] == {"value": 9}
            continue
        assert result.exit_code == 1
        assert not result.stdout
        diagnostic = json.loads(result.stderr)["error"]
        assert diagnostic["code"] == code
        assert "unprojected-result-" not in diagnostic["message"]
        if message is not None:
            assert diagnostic["message"] == message
