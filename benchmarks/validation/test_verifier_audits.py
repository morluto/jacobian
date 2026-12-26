from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
from benchmarks.tooling.verifier_audits import (
    canonical_string_rational_schema_failures,
    formula_string_schema_failures,
    fraction_coprimality_failures,
    hidden_expected_scoring_failures,
    mirror_witness_failures,
    prose_witness_failures,
    unread_hash_witness_failures,
    verifier_audit_failures,
)


def test_flags_canonical_rational_string_schema(tmp_path: Path) -> None:
    schema = tmp_path / "submission_schema.json"
    schema.write_text(
        '{"properties":{"x":{"type":"string",'
        '"pattern":"^-?(0|[1-9][0-9]*)(/[1-9][0-9]*)?$"}}}\n'
    )
    failures = canonical_string_rational_schema_failures(schema)
    assert failures
    assert "structured objects" in failures[0]


def test_flags_formula_string_schema(tmp_path: Path) -> None:
    schema = tmp_path / "submission_schema.json"
    schema.write_text(
        '{"properties":{"result":{"properties":{"count_formula":{"const":"(b^(2m+2)-1)/(b+1)"}}}}}\n'
    )
    failures = formula_string_schema_failures(schema)
    assert failures
    assert "structured objects" in failures[0]


def test_allows_structured_formula_schema(tmp_path: Path) -> None:
    schema = tmp_path / "submission_schema.json"
    schema.write_text(
        '{"properties":{"result":{"properties":{"count_formula":{"type":"object","required":["linear"]}}}}}\n'
    )
    assert formula_string_schema_failures(schema) == []


def test_ignores_witness_path_consts(tmp_path: Path) -> None:
    schema = tmp_path / "submission_schema.json"
    schema.write_text(
        '{"properties":{"witness":{"items":{"properties":{'
        '"path":{"const":"evidence/answer.txt"}}}}}}'
        "\n"
    )
    assert formula_string_schema_failures(schema) == []


@pytest.mark.parametrize(
    ("audit", "source", "diagnostic"),
    [
        (
            fraction_coprimality_failures,
            "def parse(numerator, denominator):\n"
            "    parsed = Fraction(numerator, denominator)\n"
            "    return parsed if parsed.numerator == numerator else None",
            "do not compare Fraction.numerator",
        ),
        (
            fraction_coprimality_failures,
            "def parse(numerator, denominator):\n"
            "    return Fraction(numerator, denominator) == Fraction(1, 4)",
            None,
        ),
        (
            mirror_witness_failures,
            "set(payload) == {'schema_version', 'task_id', 'result'} and payload['result'] == result",
            "mirror submission.result",
        ),
        (
            mirror_witness_failures,
            "payload == {'schema_version': '1', 'task_id': 't', 'result': result}",
            "mirror submission.result",
        ),
        (
            unread_hash_witness_failures,
            "witness_list_is_bound(submission.get('witness'))",
            "semantic evidence read",
        ),
        (
            unread_hash_witness_failures,
            "witness_list_is_bound(submission.get('witness')) and "
            "read_evidence_json(submission['witness'][0])",
            None,
        ),
        (
            hidden_expected_scoring_failures,
            "def _math(s, x, e):\n    return s['result'] == e['expected_rank']",
            "frozen input",
        ),
        (
            prose_witness_failures,
            "'RESULT_JSON:' in text and 'column' in text",
            "RESULT_JSON",
        ),
    ],
    ids=[
        "lowest-terms",
        "normalized",
        "mirror-set",
        "mirror-dict",
        "hash-only",
        "read",
        "expected",
        "prose",
    ],
)
def test_verifier_audit(
    tmp_path: Path,
    audit: Callable[[Path], list[str]],
    source: str,
    diagnostic: str | None,
) -> None:
    verifier = tmp_path / "verifier.py"
    verifier.write_text(source, encoding="utf-8")
    failures = verifier_audit_failures(verifier)
    assert failures == audit(verifier)
    if diagnostic is None:
        assert failures == []
    else:
        assert any(diagnostic in failure for failure in failures)


def test_verifier_audit_reports_bad_source_once_and_rechecks_edits(
    tmp_path: Path,
) -> None:
    verifier = tmp_path / "verifier.py"
    verifier.write_text("def broken(", encoding="utf-8")
    (failure,) = verifier_audit_failures(verifier)
    assert "cannot parse verifier" in failure
    verifier.write_text("pass", encoding="utf-8")
    assert verifier_audit_failures(verifier) == []
