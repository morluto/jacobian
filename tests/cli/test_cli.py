from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from jacobian.cli import app


def test_cli_exposes_only_stateless_math_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    for command in ("catalog", "inspect", "run"):
        assert command in result.stdout
    for removed in ("init", "update", "--state-dir", "artifact-put"):
        assert removed not in result.stdout


def test_cli_catalog_inspect_and_run_are_inline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    monkeypatch.chdir(tmp_path)
    catalog_call = runner.invoke(app, ["catalog"])
    inspect_call = runner.invoke(app, ["inspect", "matrix.determinant.compute"])
    run_call = runner.invoke(
        app,
        [
            "run",
            "matrix.determinant.compute",
            "--json",
            json.dumps(
                {
                    "matrix": {
                        "domain": "QQ",
                        "entries": [[{"num": "1", "den": "1"}]],
                    }
                }
            ),
        ],
    )
    assert list(tmp_path.iterdir()) == []

    assert catalog_call.exit_code == inspect_call.exit_code == run_call.exit_code == 0
    descriptor = json.loads(inspect_call.stdout)
    assert descriptor in json.loads(catalog_call.stdout)["operations"]
    assert json.loads(run_call.stdout)["output"]["determinant"] == {
        "num": "1",
        "den": "1",
    }


@pytest.mark.parametrize(
    ("operation_id", "payload"),
    [
        (
            "sat.solve",
            {"cnf": {"variables": ["x"], "clauses": [[1]]}},
        ),
        (
            "smt.solve",
            {
                "logic": "QF_LIA",
                "smtlib": (
                    "(set-logic QF_LIA)\n(declare-const x Int)\n"
                    "(assert (> x 0))\n(check-sat)"
                ),
            },
        ),
        (
            "smt.unsat_core",
            {
                "logic": "QF_LIA",
                "smtlib": (
                    "(set-logic QF_LIA)\n(declare-const x Int)\n"
                    "(assert (> x 0))\n(assert (<= x 0))\n(check-sat)"
                ),
            },
        ),
    ],
)
def test_cli_solver_operations_accept_extended_wall_time(
    operation_id: str, payload: dict[str, object]
) -> None:
    result = CliRunner().invoke(
        app,
        [
            "run",
            operation_id,
            "--json",
            json.dumps({**payload, "timeout_ms": 120_000}),
        ],
    )

    assert result.exit_code == 0
    assert json.loads(result.stdout)["output"]["source"]["timeout_ms"] == 120_000


@pytest.mark.parametrize("arguments", [(), ("--json", "{}", "--file", "input.json")])
def test_cli_run_requires_exactly_one_payload_source(
    arguments: tuple[str, ...],
) -> None:
    result = CliRunner().invoke(
        app, ["run", "integer.compute.extended_gcd", *arguments]
    )

    assert result.exit_code == 1
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "INVALID_ARGUMENT"
    assert error["message"] == ("pass exactly one of --json or --file")


@pytest.mark.parametrize("source", ["--json", "--file"])
def test_cli_rejects_unpaired_surrogate_keys_at_input(
    source: str, tmp_path: Path
) -> None:
    document = r'{"\ud800": 0}'
    path = tmp_path / "payload.json"
    path.write_text(document, encoding="ascii")
    value = str(path) if source == "--file" else document
    result = CliRunner().invoke(
        app, ["run", "integer.compute.extended_gcd", source, value]
    )
    assert result.exit_code == 1
    error = json.loads(result.stderr)["error"]
    assert error["code"] == "INVALID_ARGUMENT"
    assert "UTF-8" in error["message"]


def test_cli_backend_value_error_is_command_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import jacobian.dispatch as dispatch

    def fail(*args: object, **kwargs: object) -> None:
        raise ValueError("backend failed")

    monkeypatch.setattr(dispatch, "invoke_operation", fail)
    result = CliRunner().invoke(
        app, ["run", "integer.compute.extended_gcd", "--json", "{}"]
    )
    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "COMMAND_FAILED"


def test_cli_resource_refusal_is_not_invalid_argument() -> None:
    result = CliRunner().invoke(
        app,
        [
            "run",
            "cubical.face_closure.compute",
            "--json",
            json.dumps(
                {"cells": [{"intervals": [[0, 1]] * 10}, {"intervals": [[3, 4]] * 10}]}
            ),
        ],
    )
    assert result.exit_code == 1
    assert json.loads(result.stderr)["error"]["code"] == "RESOURCE_NOT_ADMITTED"
