from __future__ import annotations

import subprocess
from itertools import combinations
from pathlib import Path

import pytest
from tools.check_doc_commands import DEFAULT_DOCUMENTS, validate_documents
from tools.makefile_catalog import MakefileCatalogError, read_makefile


def _write_fixture(
    root: Path,
    document: str,
    makefile: str = "check:\n\nunit:\n",
) -> tuple[Path, Path]:
    (root / "tests/math").mkdir(parents=True)
    test_path = root / "tests/math/test_example.py"
    test_path.write_text(
        'def test_example():\n    raise AssertionError("this fixture must not execute")\n',
        encoding="utf-8",
    )
    (root / "Makefile").write_text(makefile, encoding="utf-8")
    doc_path = root / "guide.md"
    doc_path.write_text(document, encoding="utf-8")
    return root, doc_path


def test_validates_targets_and_test_paths_without_running_them(tmp_path: Path) -> None:
    root, document = _write_fixture(
        tmp_path,
        """```sh
make unit TESTS=tests/math/test_example.py
```
""",
    )

    assert validate_documents(root, (document,)) == []


def test_repository_document_command_examples_stay_valid() -> None:
    assert Path("README.md") in DEFAULT_DOCUMENTS
    assert Path("README.zh-CN.md") in DEFAULT_DOCUMENTS
    assert Path(".github/pull_request_template.md") in DEFAULT_DOCUMENTS
    assert validate_documents(documents=(*DEFAULT_DOCUMENTS, Path("AGENTS.md"))) == []


def test_agent_guide_rejects_unknown_validation_command(tmp_path: Path) -> None:
    root, document = _write_fixture(
        tmp_path,
        "Use `make missing-validation` for the final gate.\n",
    )
    document.rename(root / "AGENTS.md")

    failures = validate_documents(root, documents=(Path("AGENTS.md"),))

    assert any(
        "unknown Make target: missing-validation" in failure for failure in failures
    )


def test_resource_aware_focused_and_final_commands_are_valid(tmp_path: Path) -> None:
    root, document = _write_fixture(
        tmp_path,
        """```sh
make test-focused LANE=math TESTS=tests/math/test_example.py MATH_WORKERS=0
make handoff-scoped LANE=math TESTS=tests/math/test_example.py PATHS=tests/math/test_example.py MATH_WORKERS=1
make affected AFFECTED_BASE=origin/main MATH_WORKERS=1
make check-all MATH_WORKERS=1
make validation-status
```
""",
        makefile=(
            "test-focused:\n"
            '\t@test -n "$(LANE)" || exit 2\n'
            '\t@test -n "$(TESTS)" || exit 2\n'
            "handoff-scoped: test-focused\n"
            '\t@test -n "$(PATHS)" || exit 2\n'
            "affected:\n\ncheck-all:\n\nvalidation-status:\n"
        ),
    )

    assert validate_documents(root, (document,)) == []


def test_validates_targets_and_required_variables_from_literal_includes(
    tmp_path: Path,
) -> None:
    root, document = _write_fixture(
        tmp_path,
        "```sh\nmake deploy DATASET=mathematical-benchmarks-v1\n```\n",
        makefile="include make/harbor.mk\n",
    )
    fragment = root / "make" / "harbor.mk"
    fragment.parent.mkdir()
    fragment.write_text(
        'deploy:\n\t@test -n "$(DATASET)" || exit 2\n', encoding="utf-8"
    )

    assert validate_documents(root, (document,)) == []


def test_rejects_dynamic_escaping_missing_and_cyclic_includes(tmp_path: Path) -> None:
    (tmp_path / "Makefile").write_text("include $(FRAGMENT)\n", encoding="utf-8")
    with pytest.raises(MakefileCatalogError, match="dynamic"):
        read_makefile(tmp_path)

    (tmp_path / "Makefile").write_text("include missing.mk\n", encoding="utf-8")
    with pytest.raises(MakefileCatalogError, match="missing"):
        read_makefile(tmp_path)

    (tmp_path / "Makefile").write_text("include ../outside.mk\n", encoding="utf-8")
    with pytest.raises(MakefileCatalogError, match="escapes"):
        read_makefile(tmp_path)

    (tmp_path / "Makefile").write_text("include make/child.mk\n", encoding="utf-8")
    child = tmp_path / "make" / "child.mk"
    child.parent.mkdir()
    child.write_text("include Makefile\n", encoding="utf-8")
    with pytest.raises(MakefileCatalogError, match="cyclic"):
        read_makefile(tmp_path)


def test_reports_unknown_target_and_missing_test_path(tmp_path: Path) -> None:
    root, document = _write_fixture(
        tmp_path,
        "`make missing TESTS=tests/math/test_missing.py`\n",
    )

    failures = validate_documents(root, (document,))

    assert any("unknown Make target: missing" in failure for failure in failures)
    assert any("TESTS path does not exist" in failure for failure in failures)


def test_accepts_multiple_make_targets_and_test_nodes(tmp_path: Path) -> None:
    root, document = _write_fixture(
        tmp_path,
        "`make check unit TESTS=tests/math/test_example.py::test_example`\n",
    )

    assert validate_documents(root, (document,)) == []


def test_flags_fenced_command_missing_required_variable(tmp_path: Path) -> None:
    makefile = (
        "deploy:\n"
        '\t@test -n "$(DATASET)" || { echo "DATASET is required" >&2; exit 2; }\n'
        "\techo done\n"
    )
    root, document = _write_fixture(
        tmp_path,
        "```sh\nmake deploy\n```\n",
        makefile=makefile,
    )

    failures = validate_documents(root, (document,))

    assert any("make target deploy requires DATASET" in f for f in failures)


def test_accepts_fenced_command_with_required_variable(tmp_path: Path) -> None:
    makefile = (
        "deploy:\n"
        '\t@test -n "$(DATASET)" || { echo "DATASET is required" >&2; exit 2; }\n'
        "\techo done\n"
    )
    root, document = _write_fixture(
        tmp_path,
        "```sh\nmake deploy DATASET=mathematical-benchmarks-v1\n```\n",
        makefile=makefile,
    )

    assert validate_documents(root, (document,)) == []


def test_does_not_flag_inline_prose_mention_of_required_variable_target(
    tmp_path: Path,
) -> None:
    makefile = (
        "deploy:\n"
        '\t@test -n "$(DATASET)" || { echo "DATASET is required" >&2; exit 2; }\n'
        "\techo done\n"
    )
    root, document = _write_fixture(
        tmp_path,
        "Use `make deploy` for shared tooling.\n",
        makefile=makefile,
    )

    assert validate_documents(root, (document,)) == []


def test_flags_chained_required_variables(tmp_path: Path) -> None:
    makefile = (
        "publish:\n"
        '\t@test -n "$(LOCK)" -a -n "$(DEST)" || '
        '{ echo "LOCK and DEST are required" >&2; exit 2; }\n'
        "\techo done\n"
    )
    root, document = _write_fixture(
        tmp_path,
        "```sh\nmake publish LOCK=snapshot.json\n```\n",
        makefile=makefile,
    )

    failures = validate_documents(root, (document,))

    assert any("make target publish requires DEST" in f for f in failures)
    assert not any("make target publish requires LOCK" in f for f in failures)


def test_flags_required_variables_in_make_prerequisites(tmp_path: Path) -> None:
    makefile = (
        "harbor-check-task:\n"
        '\t@test -n "$(DATASET)" || { echo "DATASET is required" >&2; exit 2; }\n'
        '\t@test -n "$(TASKS)" || { echo "TASKS is required" >&2; exit 2; }\n'
        "harbor-oracle-task: harbor-check-task\n"
        "\techo run\n"
    )
    root, document = _write_fixture(
        tmp_path,
        "```sh\nmake harbor-oracle-task\n```\n",
        makefile=makefile,
    )

    failures = validate_documents(root, (document,))

    assert any("make target harbor-oracle-task requires DATASET" in f for f in failures)
    assert any("make target harbor-oracle-task requires TASKS" in f for f in failures)


@pytest.mark.parametrize(
    "rules",
    [
        "entry: left\nentry: right\n",
        'entry:: ; @test -n "$(L)"\nentry:: ; @true\n',
        'entry: ;\n\t@test -n "$(L)"\n',
        "entry: left # right\n",
        "entry: left\nleft: right\nright: left\n",
        "entry other: left | right\n",
        'entry: ; @test -n "$(L)"\n',
        "entry: left \\\n right\n",
        'include make/first.mk\nleft:\n\t@test -n "$(R)"\n',
    ],
)
def test_documented_required_variables_agree_with_make(
    tmp_path: Path, rules: str
) -> None:
    fragment = tmp_path / "make"
    fragment.mkdir()
    (fragment / "first.mk").write_text("include make/base.mk\n", encoding="utf-8")
    (fragment / "base.mk").write_text(
        'entry: left\nleft:\n\t@test -n "$(L)"\n', encoding="utf-8"
    )
    guards = 'left:\n\t@test -n "$(L)"\nright:\n\t@test -n "$(R)"\n'
    (tmp_path / "Makefile").write_text(guards + rules, encoding="utf-8")
    doc = tmp_path / "guide.md"
    for count in range(3):
        for supplied in combinations(("L", "R"), count):
            bindings = [name + "=1" for name in supplied]
            for target in ("entry", "left", "right"):
                doc.write_text(
                    "```sh\n" + " ".join(["make", target, *bindings]) + "\n```\n"
                )
                observed = subprocess.run(
                    ["make", "-s", target, *bindings],
                    cwd=tmp_path,
                    capture_output=True,
                    env={"PATH": "/usr/bin:/bin"},
                    check=False,
                )
                assert (validate_documents(tmp_path, (doc,)) == []) == (
                    observed.returncode == 0
                )
