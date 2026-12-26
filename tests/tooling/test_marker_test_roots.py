"""Semantic test tiers collect only files that explicitly own their markers."""

from pathlib import Path

import pytest
from tools.marker_test_roots import (
    SEMANTIC_MARKERS,
    marker_test_root_index,
    marker_test_roots,
)


def test_marker_roots_find_decorators_module_marks_and_parameter_marks(
    tmp_path: Path,
) -> None:
    sources = {
        "decorated": "@pytest.mark.property\ndef test_case(): pass",
        "module": "pytestmark = pytest.mark.exhaustive",
        "parameter": "CASE = pytest.param(1, marks=pytest.mark.scale)",
        "normalized": "CASE = pytest.param(1, marks=pytest.mark.\uff53\uff43\uff41\uff4c\uff45)",
        "unmarked": "label = 'pytest.mark.scale'\nother.mark.property",
    }
    for name, source in sources.items():
        (tmp_path / f"test_{name}.py").write_text(
            f"import pytest\n{source}\n", encoding="utf-8"
        )
    (tmp_path / "helper.py").write_text(
        "pytestmark = pytest.mark.scale", encoding="utf-8"
    )

    index = marker_test_root_index(tmp_path)
    assert index.test_files == tuple(
        tmp_path / f"test_{name}.py" for name in sorted(sources)
    )
    assert index.roots_by_marker == {
        "property": (tmp_path / "test_decorated.py",),
        "exhaustive": (tmp_path / "test_module.py",),
        "scale": (tmp_path / "test_normalized.py", tmp_path / "test_parameter.py"),
    }
    for marker, expected in index.roots_by_marker.items():
        assert marker_test_roots(tmp_path, marker) == expected


def test_live_semantic_markers_have_narrow_owners() -> None:
    index = marker_test_root_index(Path("tests"))
    for marker in SEMANTIC_MARKERS:
        roots = index.roots_by_marker[marker]
        assert 0 < len(roots) < len(index.test_files)


def test_unknown_semantic_marker_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unsupported semantic marker"):
        marker_test_roots(tmp_path, "slow")
