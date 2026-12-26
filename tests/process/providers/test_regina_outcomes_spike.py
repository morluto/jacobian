from __future__ import annotations

import copy
import json
import tarfile
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any, cast

from benchmarks.tooling.providers.regina import run_spike
from tests.process.providers._spike_support import (
    _canonical,
    _request,
    _result,
    _run_expected,
    _runner,
    _sha256,
    _WheelInputs,
)
from tools.command_runner import ToolCommandResult

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _base_pin() -> dict[str, Any]:
    path = PROJECT_ROOT / "tests/fixtures/providers/regina/pin.json"
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _run(inputs: _WheelInputs, outcome: ToolCommandResult) -> dict[str, Any]:
    runner = _runner([outcome])
    expected = _request(
        inputs["python_executable"],
        (
            str(inputs["adapter_source"].resolve()),
            "--worker",
            "--pin",
            str(inputs["pin_path"].resolve()),
            "--wheel",
            str(inputs["wheel"].resolve()),
        ),
        environment={"LANG": "C", "LC_ALL": "C", "TZ": "UTC", "PYTHONPATH": "/opt"},
        cwd=PROJECT_ROOT,
        timeout_seconds=20,
        stdout_limit_bytes=256 * 1024,
        stderr_limit_bytes=32 * 1024,
    )
    return _run_expected(
        lambda: run_spike(cwd=PROJECT_ROOT, runner=runner, **inputs),
        runner,
        (expected,),
    )


def _provider_output(
    mathematical: dict[str, Any] | None = None,
    *,
    distribution_version: str = "7.4.1",
    engine_version: str = "7.4",
    python_version: str = "3.12.13",
    wheel_sha256: str | None = None,
) -> bytes:
    payload = {
        **(mathematical or _base_pin()["reproduction"]["expected_provider_output"]),
        "runtime": {
            "distribution": distribution_version,
            "engine": engine_version,
            "python": python_version,
            "wheel_sha256": wheel_sha256 or _base_pin()["wheel"]["sha256"],
            "verified_runtime_files": 1,
        },
    }
    return _canonical(payload)


def _fixture(tmp_path: Path) -> _WheelInputs:
    tmp_path.mkdir(parents=True, exist_ok=True)
    python = tmp_path / "regina-python"
    adapter = tmp_path / "regina-spike.py"
    python.touch()
    adapter.write_text("# fixture\n", encoding="utf-8")

    source_payloads = {
        "license": b"fixture GPL license\n",
        "core": b"GNU General Public License\nfixture core\n",
        "triangulation": b"GNU General Public License\nfixture triangulation\n",
        "normal_surfaces": b"GNU General Public License\nfixture surfaces\n",
    }
    source = tmp_path / "regina-7.4.1.tar.gz"
    members = {
        "license": "regina-7.4.1/LICENSE.txt",
        "core": "regina-7.4.1/engine/regina-core.h",
        "triangulation": ("regina-7.4.1/engine/triangulation/dim3/triangulation3.h"),
        "normal_surfaces": "regina-7.4.1/engine/surface/normalsurfaces.h",
    }
    with tarfile.open(source, mode="w:gz") as archive:
        for role, name in members.items():
            payload = source_payloads[role]
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            info.mtime = 0
            archive.addfile(info, BytesIO(payload))

    metadata = (
        b"Name: regina\nVersion: 7.4.1\nLicense: GPLv2+\nRequires-Python: >=3.6\n"
    )
    wheel_metadata = b"Wheel-Version: 1.0\nTag: cp312-cp312-manylinux_2_28_x86_64\n"
    wheel = tmp_path / _base_pin()["wheel"]["filename"]
    with zipfile.ZipFile(wheel, mode="w") as archive:
        archive.writestr(_base_pin()["wheel"]["metadata_member"], metadata)
        archive.writestr(_base_pin()["wheel"]["wheel_member"], wheel_metadata)

    pin = {
        **_base_pin(),
        "adapter_source_sha256": _sha256(adapter.read_bytes()),
        "source": {
            **_base_pin()["source"],
            "archive_sha256": _sha256(source.read_bytes()),
            "members": {
                role: {
                    "path": members[role],
                    "sha256": _sha256(source_payloads[role]),
                }
                for role in members
            },
        },
        "wheel": {
            **_base_pin()["wheel"],
            "sha256": _sha256(wheel.read_bytes()),
            "metadata_sha256": _sha256(metadata),
            "wheel_sha256": _sha256(wheel_metadata),
        },
    }
    pin_path = tmp_path / "pin.json"
    pin_path.write_text(json.dumps(pin), encoding="utf-8")
    return _WheelInputs(
        python_executable=python,
        wheel=wheel,
        source_archive=source,
        adapter_source=adapter,
        pin_path=pin_path,
    )


def test_regina_spike_replays_partial_evidence_and_defers_production(
    tmp_path: Path,
) -> None:
    inputs = _fixture(tmp_path)

    report = _run(
        inputs,
        _result(
            stdout=_provider_output(wheel_sha256=_sha256(inputs["wheel"].read_bytes()))
        ),
    )

    assert report["status"] == "COMPLETED"
    assert report["conclusion"] == "SPIKE_PASSED_PRODUCTION_DEFERRED"
    assert report["provider"]["install_tier"] == "T1"
    assert report["provider"]["distribution_decision"] == (
        "GPL_OPTIONAL_PROVIDER_OPERATOR_APPROVAL_REQUIRED"
    )
    assert report["independent_replay"]["status"] == "PARTIAL_MATCH"
    assert len(report["independent_replay"]["triangulations"]) == 4
    assert (
        report["independent_replay"]["normal_surface_local_constraints"][
            "surface_count"
        ]
        == 4
    )
    assert {gate["decision"] for gate in report["outcome_gates"].values()} == {
        "REVISE",
        "RESEARCH_ONLY",
    }
    assert report["operation_ids_registered"] == []


def test_absent_regina_is_an_explicit_non_conclusion(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)

    inputs["python_executable"] = tmp_path / "absent-regina-python"
    report = run_spike(cwd=PROJECT_ROOT, runner=_runner([]), **inputs)

    assert report["status"] == "UNAVAILABLE"
    assert report["conclusion"] == "NO_CONCLUSION"
    assert report["diagnostic"]["code"] == "PROVIDER_FILE_UNAVAILABLE"
    assert report["operation_ids_registered"] == []


def test_source_and_wheel_mismatch_fail_before_execution(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    inputs["source_archive"].write_bytes(b"not the pinned source")
    source_report = run_spike(cwd=PROJECT_ROOT, runner=_runner([]), **inputs)
    assert source_report["status"] == "REJECTED"
    assert source_report["diagnostic"]["code"] == "SOURCE_VERSION_MISMATCH"

    inputs = _fixture(tmp_path / "wheel")
    inputs["wheel"].write_bytes(b"not the pinned wheel")
    wheel_report = run_spike(cwd=PROJECT_ROOT, runner=_runner([]), **inputs)
    assert wheel_report["status"] == "REJECTED"
    assert wheel_report["diagnostic"]["code"] == "WHEEL_VERSION_MISMATCH"


def test_malformed_source_and_wheel_are_typed_non_conclusions(
    tmp_path: Path,
) -> None:
    inputs = _fixture(tmp_path)
    inputs["source_archive"].write_bytes(b"not-a-tar")
    pin = json.loads(inputs["pin_path"].read_text(encoding="utf-8"))
    pin["source"]["archive_sha256"] = _sha256(inputs["source_archive"].read_bytes())
    inputs["pin_path"].write_text(json.dumps(pin), encoding="utf-8")

    source_report = run_spike(cwd=PROJECT_ROOT, runner=_runner([]), **inputs)

    inputs = _fixture(tmp_path / "wheel")
    inputs["wheel"].write_bytes(b"not-a-wheel")
    pin = json.loads(inputs["pin_path"].read_text(encoding="utf-8"))
    pin["wheel"]["sha256"] = _sha256(inputs["wheel"].read_bytes())
    inputs["pin_path"].write_text(json.dumps(pin), encoding="utf-8")

    wheel_report = run_spike(cwd=PROJECT_ROOT, runner=_runner([]), **inputs)

    assert (source_report["status"], source_report["diagnostic"]["code"]) == (
        "REJECTED",
        "SOURCE_ARCHIVE_MALFORMED",
    )
    assert (wheel_report["status"], wheel_report["diagnostic"]["code"]) == (
        "REJECTED",
        "WHEEL_MALFORMED",
    )
    assert source_report["operation_ids_registered"] == []
    assert wheel_report["operation_ids_registered"] == []


def test_runtime_malformed_output_timeout_and_crash_fail_closed(
    tmp_path: Path,
) -> None:
    inputs = _fixture(tmp_path)
    wrong_runtime = _run(
        inputs, _result(stdout=_provider_output(distribution_version="7.3.1.1"))
    )
    malformed = _run(inputs, _result(stdout=b"partial Regina output\n"))
    timed_out = _run(inputs, _result(timed_out=True))
    crashed = _run(inputs, _result(returncode=9))

    assert wrong_runtime["diagnostic"]["code"] == "PROVIDER_RUNTIME_MISMATCH"
    assert malformed["diagnostic"]["code"] == "PROVIDER_OUTPUT_MALFORMED"
    assert (timed_out["status"], timed_out["diagnostic"]["code"]) == (
        "TIMEOUT",
        "PROVIDER_TIMEOUT",
    )
    assert (crashed["status"], crashed["diagnostic"]["code"]) == (
        "ERROR",
        "PROVIDER_CRASH",
    )
    assert all(
        report["conclusion"] == "NO_CONCLUSION"
        for report in (wrong_runtime, malformed, timed_out, crashed)
    )


def test_independent_replay_rejects_a_reciprocal_gluing_forgery(
    tmp_path: Path,
) -> None:
    inputs = _fixture(tmp_path)
    mathematical = copy.deepcopy(
        _base_pin()["reproduction"]["expected_provider_output"]
    )
    mathematical["cases"][0]["facet_gluings"][0][0]["tetrahedron"] = 0
    pin = json.loads(inputs["pin_path"].read_text(encoding="utf-8"))
    pin["reproduction"]["expected_provider_output"] = mathematical
    pin["reproduction"]["expected_mathematical_output_sha256"] = _sha256(
        _canonical(mathematical)
    )
    inputs["pin_path"].write_text(json.dumps(pin), encoding="utf-8")

    report = _run(
        inputs,
        _result(
            stdout=_provider_output(
                mathematical,
                wheel_sha256=_sha256(inputs["wheel"].read_bytes()),
            )
        ),
    )

    assert report["status"] == "REJECTED"
    assert report["conclusion"] == "NO_CONCLUSION"
    assert report["diagnostic"]["code"] == "INDEPENDENT_REPLAY_MISMATCH"


def test_incomplete_pin_is_a_typed_non_conclusion(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    pin = json.loads(inputs["pin_path"].read_text(encoding="utf-8"))
    del pin["source"]["members"]
    inputs["pin_path"].write_text(json.dumps(pin), encoding="utf-8")

    report = run_spike(cwd=PROJECT_ROOT, runner=_runner([]), **inputs)

    assert report["status"] == "ERROR"
    assert report["diagnostic"]["code"] == "INVALID_SPIKE_PIN"


def test_worker_import_failure_preserves_unavailable_status(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    worker_error = _canonical(
        {
            "status": "UNAVAILABLE",
            "code": "PROVIDER_IMPORT_ERROR",
            "detail": "Regina is unavailable.",
        }
    )

    report = _run(
        inputs,
        _result(
            stderr=b"JACOBIAN_SPIKE_ERROR " + worker_error,
            returncode=64,
        ),
    )

    assert report["status"] == "UNAVAILABLE"
    assert report["diagnostic"]["code"] == "PROVIDER_IMPORT_ERROR"


def test_runtime_must_bind_to_the_pinned_wheel(tmp_path: Path) -> None:
    inputs = _fixture(tmp_path)
    payload = json.loads(_provider_output())
    payload["runtime"]["wheel_sha256"] = "sha256:" + "0" * 64

    report = _run(inputs, _result(stdout=_canonical(payload)))

    assert report["status"] == "REJECTED"
    assert report["diagnostic"]["code"] == "PROVIDER_RUNTIME_MISMATCH"
    assert report["operation_ids_registered"] == []
