"""Fail-closed parsing tests for task-local verifier metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from benchmarks.validation.mathematical_benchmarks_v1 import _fixtures
from benchmarks.validation.mathematical_benchmarks_v1._paths import TASKS

_TASK_CONTRACT_KEYS = frozenset(
    {"schema_version", "input_binding_decoupled", "scope_independent_assurance"}
)


def _load_metadata(task: Path) -> dict[str, object]:
    task_name = task.name
    path = task / "tests" / "verifier_contract.json"
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{task_name}: invalid verifier_contract.json: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{task_name}: verifier_contract.json must be an object")
    unknown = set(value) - _TASK_CONTRACT_KEYS
    if unknown:
        raise ValueError(
            f"{task_name}: unknown verifier contract fields: {sorted(unknown)}"
        )
    if value.get("schema_version") != "1":
        raise ValueError(f"{task_name}: verifier contract schema_version must be '1'")
    for field in ("input_binding_decoupled", "scope_independent_assurance"):
        if field in value and type(value[field]) is not bool:
            raise ValueError(f"{task_name}: {field} must be a boolean")
    return value


@pytest.mark.parametrize(
    "task_name",
    [
        "convergence-mode-separation",
        "cyclic-lipschitz-duality",
        "cyclic-polynomial-sum-audit",
        "edge-pair-ordering-audit",
        "extremal-subset-sum-semantic-audit",
        "ga-action-local-finiteness-certificate",
        "image-complement-commutation",
        "local-ring-diagonal-similarity-certificate",
        "multiplicative-grid-extremum",
        "well-total-domination-counterexample",
    ],
)
def test_decoupled_input_binding_contract_metadata_is_preserved(task_name: str) -> None:
    assert task_name in _fixtures.VERIFIER_TASKS
    assert _load_metadata(TASKS / task_name).get("input_binding_decoupled") is True


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"schema_version": "1", "input_binding_decoupled": "yes"}, "boolean"),
        ({"schema_version": "2"}, "schema_version"),
        ({"schema_version": "1", "unknown": True}, "unknown"),
    ],
)
def test_task_contract_metadata_fails_closed(
    tmp_path: Path,
    payload: object,
    message: str,
) -> None:
    tests = tmp_path / "sample" / "tests"
    tests.mkdir(parents=True)
    _fixtures._write_json(tests / "verifier_contract.json", payload)

    with pytest.raises(ValueError, match=message):
        _load_metadata(tmp_path / "sample")
