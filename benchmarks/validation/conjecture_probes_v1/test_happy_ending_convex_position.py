from __future__ import annotations

import json
from pathlib import Path

from benchmarks.validation.conjecture_probes_v1._cases import (
    prepare_case,
    verify,
    write_submission,
)

ROOT = Path(__file__).parents[3]
TASK = ROOT / "benchmarks/datasets/conjecture-probes-v1/happy-ending-convex-position"


def test_oracle_and_reordered_equivalent_output_pass(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["convex_subset_counts"].reverse()
    witness = submission["result"]["maximum_witness_cyclic"]
    submission["result"]["maximum_witness_cyclic"] = witness[2:] + witness[:2]
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 1.0


def test_reversed_cyclic_witness_passes(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["maximum_witness_cyclic"].reverse()
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 1.0


def test_wrong_count_and_nonmaximum_witness_fail(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["convex_subset_counts"][3]["count"] += 1
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["mathematics"] == 0.0
    app, logs, submission = prepare_case(TASK, tmp_path / "witness")
    submission["result"]["maximum_witness_cyclic"][0] = "P00"
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["aggregate_reward"] == 0.0


def test_input_tampering_fails_closed(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    frozen = json.loads((app / "input.json").read_text())
    frozen["points"][0]["x"] += 1
    (app / "input.json").write_text(json.dumps(frozen))
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["input_binding"] == 0.0


def test_unused_evidence_file_does_not_affect_reward(tmp_path: Path) -> None:
    app, logs, submission = prepare_case(TASK, tmp_path)
    write_submission(app, submission)
    (app / "evidence").mkdir(exist_ok=True)
    (app / "evidence/answer.txt").write_text("{}\n")
    reward = verify(TASK, app, logs)
    assert reward.details["aggregate_reward"] == 1.0
