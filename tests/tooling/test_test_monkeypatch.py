"""Behavioral checks for the test monkeypatch-evidence guard."""

from pathlib import Path

from tools.check_test_monkeypatch import check


def test_report_isolates_missing_evidence_by_function(tmp_path: Path) -> None:
    directory = tmp_path / "tests/example"
    directory.mkdir(parents=True)
    (directory / "test_ok.py").write_text(
        """import pytest

def _helper(monkeypatch):
    monkeypatch.setattr('x.y', None)

class Example:
    def patch(self, monkeypatch):
        monkeypatch.setattr('x.y', None)

def test_independent():
    assert True

def test_assert(monkeypatch):
    monkeypatch.setattr('x.y', lambda: 1)
    assert compute() == 1

def test_raises(monkeypatch):
    monkeypatch.setattr('x.y', None)
    with pytest.raises(ValueError):
        compute()

def test_sentinel(monkeypatch):
    def fail():
        raise AssertionError('must not run')
    monkeypatch.setattr('x.y', fail)
    compute()
""",
        encoding="utf-8",
    )
    report = check(tmp_path)
    assert report.ok and not report.failed
    assert "test-hygiene: OK" in report.render()

    source = """def test_waived(monkeypatch):
    # monkeypatch-evidence: the replacement is the observable behavior
    monkeypatch.setattr('x.y', None)
    compute()

def test_bad(monkeypatch):
    monkeypatch.setattr('x.y', lambda: None)
    compute()

async def test_environment(monkeypatch):
    monkeypatch.setenv('X', '1')
    await read_env()

def test_mapping(monkeypatch):
    monkeypatch.setitem(settings, 'X', 1)
    compute()
"""
    (directory / "test_bad.py").write_text(source, encoding="utf-8")
    failing = check(tmp_path)
    assert failing.failed
    assert len(failing.violations) == 3
    assert {v.location for v in failing.violations} == {
        f"tests/example/test_bad.py:{line}"
        for line, text in enumerate(source.splitlines(), 1)
        if text.startswith(
            ("def test_bad(", "async def test_environment(", "def test_mapping(")
        )
    }
    rendered = failing.render()
    assert "monkeypatch-without-evidence" in rendered
    assert "tests/example/test_bad.py" in rendered


def test_only_helpers_with_evidence_discharge_the_patch(tmp_path: Path) -> None:
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_helpers.py").write_text(
        """import pytest

def _assert_empty():
    ...

def _assert_value(value):
    assert value is None

def _assert_rejected(callback):
    with pytest.raises(ValueError):
        callback()

def test_noop(monkeypatch):
    monkeypatch.setattr('x.y', None)
    _assert_empty()

def test_value(monkeypatch):
    monkeypatch.setattr('x.y', None)
    _assert_value(compute())

def test_error(monkeypatch):
    monkeypatch.setattr('x.y', None)
    _assert_rejected(compute)
""",
        encoding="utf-8",
    )
    [violation] = check(tmp_path).violations
    assert violation.path == "tests/test_helpers.py"
    assert "test_noop" in violation.message
