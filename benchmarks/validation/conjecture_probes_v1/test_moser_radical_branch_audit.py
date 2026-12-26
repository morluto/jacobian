from __future__ import annotations

import json
from pathlib import Path

from benchmarks.validation.conjecture_probes_v1._cases import (
    prepare_case,
    verify,
    write_submission,
)

ROOT = Path(__file__).parents[3]
TASK = ROOT / "benchmarks/datasets/conjecture-probes-v1/moser-radical-branch-audit"


def test_oracle_passes(tmp_path):
    app, logs, _ = prepare_case(TASK, tmp_path)
    result = verify(TASK, app, logs)
    assert result.details["correctness"] == 1.0
    assert result.reward == 1.0
    assert json.loads((logs / "reward.json").read_text()) == {"reward": 1.0}
    assert "correctness" in json.loads((logs / "reward-details.json").read_text())


def test_unordered_pair_and_edge_representations_pass(tmp_path):
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["corrupted_pair_table"].reverse()
    submission["result"]["corrected_pair_table"].reverse()
    for table_name in ("corrupted_pair_table", "corrected_pair_table"):
        for row in submission["result"][table_name]:
            row["pair"].reverse()
    submission["result"]["false_claimed_edges"].reverse()
    submission["result"]["corrected_edges"].reverse()
    for name in ("false_claimed_edges", "corrected_edges"):
        for edge in submission["result"][name]:
            edge.reverse()
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 1.0


def test_sign_erasure_and_incomplete_pair_audit_fail(tmp_path):
    app, logs, submission = prepare_case(TASK, tmp_path)
    submission["result"]["false_claimed_edges"] = []
    write_submission(app, submission)
    assert verify(TASK, app, logs).details["correctness"] == 0.0
    app, logs, submission = prepare_case(TASK, tmp_path / "pair")
    submission["result"]["corrupted_pair_table"].pop()
    write_submission(app, submission)
    assert verify(TASK, app, logs).reward == 0.0


def test_unused_evidence_and_malformed_json_fail_closed(tmp_path):
    app, logs, _ = prepare_case(TASK, tmp_path)
    (app / "evidence").mkdir(exist_ok=True)
    (app / "evidence/answer.json").write_text("tampered\n")
    result = verify(TASK, app, logs)
    assert result.details["correctness"] == 1.0
    assert result.reward == 1.0
    app, logs, _ = prepare_case(TASK, tmp_path / "json")
    (app / "submission.json").write_text('{"x":NaN}\n')
    assert verify(TASK, app, logs).reward == 0.0
