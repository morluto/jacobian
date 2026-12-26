from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypedDict, cast

from benchmarks.tooling.providers.cddlib import _expected_mathematical, run_spike
from tests.process.providers._spike_support import (
    _archive,
    _canonical,
    _request,
    _result,
    _run_expected,
    _runner,
    _sha256,
)
from tools.command_runner import ToolCommandResult

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _base_pin() -> dict[str, Any]:
    path = PROJECT_ROOT / "tests/fixtures/providers/cddlib/pin.json"
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


class _Inputs(TypedDict):
    python_executable: Path
    cddlib_source_archive: Path
    pycddlib_source_archive: Path
    pin_path: Path


def _run(inputs: _Inputs, outcome: ToolCommandResult) -> dict[str, Any]:
    runner = _runner([outcome])
    adapter = PROJECT_ROOT / "benchmarks/tooling/providers/cddlib.py"
    expected = _request(
        inputs["python_executable"],
        (str(adapter), "--worker", "--pin", str(inputs["pin_path"].resolve())),
        environment={"LANG": "C", "LC_ALL": "C", "TZ": "UTC", "PYTHONPATH": "/opt"},
        cwd=PROJECT_ROOT,
        timeout_seconds=10,
        stdout_limit_bytes=128 * 1024,
        stderr_limit_bytes=16 * 1024,
    )
    return _run_expected(
        lambda: run_spike(cwd=PROJECT_ROOT, runner=runner, **inputs),
        runner,
        (expected,),
    )


def _provider_output(
    mathematical: dict[str, Any] | None = None,
    *,
    python_version: str = "3.12.13",
    pycddlib_version: str = "3.0.2",
) -> bytes:
    payload = {
        **(mathematical or _expected_mathematical(_base_pin())),
        "runtime": {
            "distribution_record_sha256": "sha256:" + "1" * 64,
            "gmp_module_sha256": "sha256:" + "2" * 64,
            "number_type": "fractions.Fraction",
            "pycddlib": pycddlib_version,
            "python": python_version,
        },
    }
    return _canonical(payload)


def _fixture(tmp_path: Path) -> _Inputs:
    python = tmp_path / "pycddlib-python"
    python.touch()
    pin = _base_pin()
    cdd_source = tmp_path / "cddlib-0.94n.tar.gz"
    pycdd_source = tmp_path / "pycddlib-3.0.2.tar.gz"
    for name, path in (("cddlib", cdd_source), ("pycddlib", pycdd_source)):
        source = pin["sources"][name]
        members = {}
        for member, identity in source["identity_members"].items():
            payload = "\n".join(identity["required_ascii_markers"]).encode("ascii")
            members[member] = payload
            identity["sha256"] = _sha256(payload)
        _archive(path, members)
        source["archive_sha256"] = _sha256(path.read_bytes())
    pin_path = tmp_path / "pin.json"
    pin_path.write_text(json.dumps(pin), encoding="utf-8")
    return _Inputs(
        python_executable=python,
        cddlib_source_archive=cdd_source,
        pycddlib_source_archive=pycdd_source,
        pin_path=pin_path,
    )


def test_exact_hv_spike_keeps_production_deferred(tmp_path: Path) -> None:
    report = _run(_fixture(tmp_path), _result(stdout=_provider_output()))
    assert report["status"] == "COMPLETED"
    assert report["conclusion"] == "SPIKE_PASSED_PRODUCTION_DEFERRED"
    assert report["provider"]["distribution_decision"] == (
        "GPL_OPTIONAL_PROVIDER_NOT_CORE_DEPENDENCY"
    )
    assert report["reproduction"]["exact_arithmetic"]["roundtrip_exact"] is True
    assert [
        item["exact_constraint_generator_checks"]
        for item in report["independent_replay"]["cases"]
    ] == [4, 6, 4, 6]
    assert report["independent_replay"]["completeness"] == "NOT_ESTABLISHED"
    assert report["checker_feasibility"]["decision"] == "REVISE"
    assert report["operation_ids_registered"] == []


def test_absent_provider_is_an_explicit_non_conclusion(tmp_path: Path) -> None:
    report = run_spike(
        cwd=PROJECT_ROOT,
        runner=_runner([]),
        python_executable=tmp_path / "absent-python",
        cddlib_source_archive=tmp_path / "absent-cddlib.tar.gz",
        pycddlib_source_archive=tmp_path / "absent-pycddlib.tar.gz",
    )

    assert report == {
        "contract": "jacobian.cddlib-hv-spike/v1",
        "status": "UNAVAILABLE",
        "conclusion": "NO_CONCLUSION",
        "diagnostic": {
            "code": "PROVIDER_FILE_UNAVAILABLE",
            "detail": (
                "The explicitly selected pycddlib Python interpreter is unavailable."
            ),
        },
        "operation_ids_registered": [],
    }


def test_source_mismatch_fails_before_execution(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    inputs["cddlib_source_archive"].write_bytes(b"wrong source")
    report = run_spike(cwd=PROJECT_ROOT, runner=_runner([]), **inputs)
    assert report["status"] == "REJECTED"
    assert report["diagnostic"]["code"] == "SOURCE_VERSION_MISMATCH"


def test_protocol_runtime_and_malformed_output_fail_closed(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    malformed = _run(inputs, _result(stdout=b"not-json"))
    wrong_version = {
        **_expected_mathematical(_base_pin()),
        "versions": {"cddlib": "0.94n", "pycddlib": "9.9.9"},
    }
    version = _run(inputs, _result(stdout=_provider_output(wrong_version)))
    runtime = _run(inputs, _result(stdout=_provider_output(python_version="3.11.99")))
    assert malformed["status"] == "ERROR"
    assert malformed["diagnostic"]["code"] == "PROVIDER_OUTPUT_MALFORMED"
    assert version["status"] == "REJECTED"
    assert version["diagnostic"]["code"] == "PROVIDER_VERSION_MISMATCH"
    assert runtime["status"] == "REJECTED"
    assert runtime["diagnostic"]["code"] == "PROVIDER_RUNTIME_MISMATCH"


def test_timeout_and_crash_are_distinct_non_conclusions(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    timeout = _run(inputs, _result(returncode=None, timed_out=True))
    crash = _run(inputs, _result(returncode=7))
    assert timeout["status"] == "TIMEOUT"
    assert timeout["diagnostic"]["code"] == "PROVIDER_TIMEOUT"
    assert crash["status"] == "ERROR"
    assert crash["diagnostic"]["code"] == "PROVIDER_CRASH"


def test_independent_replay_rejects_self_consistent_unsound_output(
    tmp_path: Path,
) -> None:
    inputs = _fixture(tmp_path)
    pin_path = inputs["pin_path"]
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    pin["reproduction"]["cases"][0]["expected_output"] = {
        "representation": "V",
        "homogeneous_rows": [["1", "0", "0"], ["0", "1", "0"]],
        "linearity_rows": [],
    }
    forged = _expected_mathematical(pin)
    pin["reproduction"]["expected_mathematical_output_sha256"] = _sha256(
        _canonical(forged)
    )
    pin_path.write_text(json.dumps(pin), encoding="utf-8")

    report = _run(inputs, _result(stdout=_provider_output(forged)))
    assert report["status"] == "REJECTED"
    assert report["diagnostic"]["code"] == "INDEPENDENT_REPLAY_MISMATCH"


def test_incomplete_pin_is_a_typed_non_conclusion(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    pin_path = inputs["pin_path"]
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    del pin["sources"]["cddlib"]["identity_members"]
    pin_path.write_text(json.dumps(pin), encoding="utf-8")

    report = run_spike(cwd=PROJECT_ROOT, runner=_runner([]), **inputs)
    assert report["status"] == "ERROR"
    assert report["diagnostic"]["code"] == "INVALID_SPIKE_PIN"


def test_worker_import_failure_preserves_unavailable_status(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    worker_error = _canonical(
        {
            "status": "UNAVAILABLE",
            "code": "PROVIDER_IMPORT_ERROR",
            "detail": "The pycddlib cdd.gmp module is unavailable.",
        }
    )

    report = _run(
        inputs, _result(stderr=b"JACOBIAN_SPIKE_ERROR " + worker_error, returncode=64)
    )
    assert report["status"] == "UNAVAILABLE"
    assert report["diagnostic"]["code"] == "PROVIDER_IMPORT_ERROR"
    assert report["operation_ids_registered"] == []


def test_malformed_archives_do_not_escape_as_exceptions(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    pin_path = inputs["pin_path"]
    pin = json.loads(pin_path.read_text(encoding="utf-8"))
    pycdd_source = inputs["pycddlib_source_archive"]
    pycdd_source.write_bytes(b"not-a-tar")
    pin["sources"]["pycddlib"]["archive_sha256"] = _sha256(pycdd_source.read_bytes())
    pin_path.write_text(json.dumps(pin), encoding="utf-8")

    report = run_spike(cwd=PROJECT_ROOT, runner=_runner([]), **inputs)
    assert report["status"] == "REJECTED"
    assert report["diagnostic"]["code"] == "SOURCE_ARCHIVE_MALFORMED"
