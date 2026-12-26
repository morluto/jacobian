"""Strict result-type regressions shared by public reproductions."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import pytest
from benchmarks.validation.public_reproductions_v1._fixtures import (
    _prepare_case,
    _write_json,
)
from benchmarks.validation.public_reproductions_v1._verifier import _run_verifier


@pytest.mark.parametrize(
    ("task_name", "path"),
    (
        ("smith-rank-deficient", ("rank",)),
        ("lean-transition", ("goal_count",)),
        ("reliability-series-path", ("probability", "num")),
        ("reliability-single-edge", ("probability", "num")),
        ("reliability-triangle-fair", ("probability", "num")),
        ("smith-rank-deficient", ("invariant_factors", 0)),
        ("smith-rectangular", ("invariant_factors", 1)),
    ),
    ids=lambda arg: ".".join(map(str, arg)) if isinstance(arg, tuple) else arg,
)
def test_exact_numeric_results_reject_string_coercion(
    tmp_path: Path,
    task_name: str,
    path: tuple[str | int, ...],
) -> None:
    task, app, logs = _prepare_case(tmp_path, task_name, "numeric-coercion")
    assert _run_verifier(task, app, logs).reward == pytest.approx(1.0)

    submission_path = app / "submission.json"
    submission = json.loads(submission_path.read_text())
    parent = submission["result"]
    for part in path[:-1]:
        parent = parent[part]
    value = parent[path[-1]]
    assert type(value) is int
    parent[path[-1]] = str(value)
    _write_json(submission_path, submission)

    rejected = _run_verifier(task, app, logs)
    assert rejected.details["correctness"] == pytest.approx(0.0)
    assert rejected.reward == pytest.approx(0.0)


@pytest.mark.parametrize("task_name", ["sat-small", "sat-bool-mus", "sat-pigeonhole"])
def test_sat_result_variants_score_against_the_frozen_formula(
    tmp_path: Path, task_name: str
) -> None:
    task, app, logs = _prepare_case(tmp_path, task_name, "truth-table")
    formula = json.loads((task / "tests/input.json").read_text())
    variables = formula["variables"]
    satisfiable = False
    for values in product((False, True), repeat=len(variables)):
        satisfies = all(
            any(values[abs(lit) - 1] == (lit > 0) for lit in clause)
            for clause in formula["clauses"]
        )
        satisfiable |= satisfies
        assignment = dict(zip(variables, values, strict=True))
        _write_json(
            app / "submission.json",
            {"result": {"status": "SATISFIABLE", "assignment": assignment}},
        )
        assert _run_verifier(task, app, logs).reward == float(satisfies)
    _write_json(app / "submission.json", {"result": {"status": "UNSATISFIABLE"}})
    assert _run_verifier(task, app, logs).reward == float(not satisfiable)
    _write_json(
        app / "submission.json",
        {"result": {"status": "UNSATISFIABLE", "assignment": {}}},
    )
    assert _run_verifier(task, app, logs).reward == 0.0
