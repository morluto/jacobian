from __future__ import annotations

import os
import py_compile
import socket
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from benchmarks.validation._verifier_child import (
    VerifierExecutionError,
    VerifierOutput,
    _MappedPathFactory,
    _read_verifier_output,
    _write_failure_output,
    run_verifier_in_child,
)
from benchmarks.validation.mathematical_benchmarks_v1._verifier import (
    _run_verifier as score_math_task,
)
from benchmarks.validation.public_reproductions_v1._verifier import (
    _run_verifier as score_reproduction,
)


def _write_task(task: Path) -> None:
    tests = task / "tests"
    tests.mkdir(parents=True)
    (tests / "local_value.py").write_text("VALUE = 1.0\n", encoding="utf-8")
    (tests / "verifier_support.py").write_text(
        "LOAD_COUNT = globals().get('LOAD_COUNT', 0) + 1\n",
        encoding="utf-8",
    )
    (tests / "verifier.py").write_text(
        """import json
from pathlib import Path
from verifier_support import LOAD_COUNT
from local_value import VALUE

Path('/logs/verifier/reward.json').write_text(
    json.dumps({'reward': VALUE})
)
Path('/logs/verifier/reward-details.json').write_text(
    json.dumps({'load_count': LOAD_COUNT})
)
""",
        encoding="utf-8",
    )


def _workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    task = tmp_path / "task"
    app = tmp_path / "app"
    logs = tmp_path / "logs"
    _write_task(task)
    (app / "evidence").mkdir(parents=True)
    logs.mkdir()
    return task, app, logs


def test_verifier_runs_in_fresh_interpreter_without_task_bytecode(
    tmp_path: Path,
) -> None:
    task, app, logs = _workspace(tmp_path)

    first = run_verifier_in_child(task=task, app=app, logs=logs)

    assert first.reward == 1.0
    assert first.details == {"load_count": 1}
    assert not list(task.rglob("*.pyc"))
    assert not list(app.rglob("*.pyc"))

    # A task-local cache must not supersede the mounted source on a fresh run.
    helper = task / "tests/local_value.py"
    helper.write_text("VALUE = 0.0\n", encoding="utf-8")
    py_compile.compile(
        str(helper), invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH
    )
    helper.write_text("VALUE = 1.0\n", encoding="utf-8")
    assert run_verifier_in_child(task=task, app=app, logs=logs) == first


def test_virtual_path_mapper_rejects_traversal_and_unsupported_roots(
    tmp_path: Path,
) -> None:
    task, app, logs = _workspace(tmp_path)
    mapper = _MappedPathFactory(
        {"/app": app, "/tests": task / "tests", "/logs/verifier": logs}
    )

    with pytest.raises(ValueError, match="traversal"):
        mapper("/app/../outside")
    with pytest.raises(ValueError, match="unsupported"):
        mapper("/etc/passwd")


@pytest.mark.parametrize(
    "relative_path", ["evidence/answer.txt", "input.json", "submission.json"]
)
def test_symlinked_workspace_entry_is_rejected_before_verifier_execution(
    tmp_path: Path,
    relative_path: str,
) -> None:
    task, app, logs = _workspace(tmp_path)
    marker = app / "verifier-ran"
    (task / "tests" / "verifier.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n",
        encoding="utf-8",
    )
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (app / relative_path).unlink(missing_ok=True)
    (app / relative_path).symlink_to(outside)

    with pytest.raises(ValueError, match="symlinked workspace entry"):
        run_verifier_in_child(task=task, app=app, logs=logs)

    assert not marker.exists()


def _write_output_records(logs: Path, reward: str, details: str | None) -> None:
    (logs / "reward.json").write_text(reward, encoding="utf-8")
    if details is not None:
        (logs / "reward-details.json").write_text(details, encoding="utf-8")


def test_nonregular_input_is_rejected_at_the_host_boundary(tmp_path: Path) -> None:
    task, app, logs = _workspace(tmp_path)
    os.mkfifo(app / "input.json")
    with pytest.raises(ValueError, match="workspace entry must be regular"):
        run_verifier_in_child(task, app, logs)


def test_verifier_output_schema_normalizes_a_valid_reward_record(
    tmp_path: Path,
) -> None:
    _write_output_records(tmp_path, '{"reward": 1}', '{"correctness": 1.0}')

    output = _read_verifier_output(tmp_path)

    assert output.reward == 1.0
    assert output.details == {"correctness": 1.0}


def test_overlapping_runs_cannot_mix_reward_records(tmp_path: Path) -> None:
    task, app, logs = _workspace(tmp_path)
    verifier = task / "tests" / "verifier.py"
    with socket.socket() as ready, ThreadPoolExecutor(max_workers=1) as pool:
        ready.bind(("127.0.0.1", 0))
        ready.listen()
        ready.settimeout(10)
        verifier.write_text(
            "import socket\n"
            f"with socket.create_connection({ready.getsockname()!r}, timeout=10) as peer:\n"
            "    peer.recv(1)\n" + verifier.read_text()
        )
        running = pool.submit(run_verifier_in_child, task, app, logs)
        connection, _ = ready.accept()
        with connection:
            try:
                with pytest.raises(
                    VerifierExecutionError, match="using this log directory"
                ):
                    run_verifier_in_child(task, app, logs)
            finally:
                connection.sendall(b"1")
        assert running.result(timeout=10).reward == 1.0


@pytest.mark.parametrize("artifact", [None, "reward.json", "reward-details.json"])
def test_retry_reads_only_records_from_the_current_execution(
    tmp_path: Path, artifact: str | None
) -> None:
    task, app, logs = _workspace(tmp_path)
    _write_output_records(logs, '{"reward": 1.0}', '{"correctness": 1.0}')
    script = ""
    if artifact:
        payload = (
            '{"reward": 1.0}' if artifact == "reward.json" else '{"correctness": 1.0}'
        )
        script = f"from pathlib import Path\nPath('/logs/verifier/{artifact}').write_text({payload!r})\n"
    (task / "tests" / "verifier.py").write_text(script)
    with pytest.raises(VerifierExecutionError, match="did not produce"):
        run_verifier_in_child(task, app, logs)


@pytest.mark.parametrize(
    "run",
    [run_verifier_in_child, score_math_task, score_reproduction],
    ids=["host", "mathematical-benchmarks", "public-reproductions"],
)
def test_child_execution_failure_remains_a_process_boundary(
    tmp_path: Path, run: Callable[[Path, Path, Path], VerifierOutput]
) -> None:
    task, app, logs = _workspace(tmp_path)
    (task / "tests" / "verifier.py").write_text(
        "raise RuntimeError('intentional verifier failure')\n", encoding="utf-8"
    )

    with pytest.raises(VerifierExecutionError, match="verifier child"):
        run(task, app, logs)

    assert _read_verifier_output(logs).reward == 0.0


def test_failure_output_is_a_directly_checked_protocol_record(tmp_path: Path) -> None:
    _write_failure_output(tmp_path)
    assert _read_verifier_output(tmp_path).reward == 0.0


@pytest.mark.parametrize(
    ("reward", "details", "message"),
    [
        ("[]", "{}", "JSON object"),
        ('{"reward": 1.0, "correctness": 1.0}', "{}", "exactly reward"),
        ('{"reward": true}', "{}", "finite number"),
        ('{"reward": NaN}', "{}", "non-finite JSON"),
        ('{"reward": 1.0, "reward": 0.0}', "{}", "duplicate JSON object key"),
        ('{"reward": 1.0}', None, "reward-details.json"),
        ('{"reward": 1.0}', '{"reward": 1.0}', "must not contain reward"),
    ],
)
def test_verifier_output_schema_rejects_noncanonical_records_without_a_child(
    tmp_path: Path, reward: str, details: str | None, message: str
) -> None:
    _write_output_records(tmp_path, reward, details)

    with pytest.raises(VerifierExecutionError, match=message):
        _read_verifier_output(tmp_path)
