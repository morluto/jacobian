from __future__ import annotations

from pathlib import Path

from benchmarks.validation._source_module import load_task_verifier

ROOT = Path(__file__).parents[3]
TASK = ROOT / "benchmarks/datasets/conjecture-probes-v1/total-coloring-contract-audit"


def _module():
    return load_task_verifier(TASK, module_name="total_coloring_verifier")


def _result():
    vertices = [0, 1, 0, 1, 2, 1, 2, 3, 3, 1]
    repaired = [2, 3, 2, 3, 1, 0, 2, 3, 1, 2, 3, 0, 1, 0, 0]
    # Each vertex conflicts with exactly one incident edge after the shift.
    collisions = [
        (2, 1),
        (4, 4),
        (5, 5),
        (7, 6),
        (6, 8),
        (8, 9),
        (0, 10),
        (1, 11),
        (3, 13),
        (9, 14),
    ]
    return {
        "flawed_pass": {
            "vertex_colors": vertices,
            "edge_colors": [(c + 1) % 4 for c in repaired],
        },
        "incidence_collisions": [{"vertex": v, "edge_index": i} for v, i in collisions],
        "repair": {"vertex_colors": vertices.copy(), "edge_colors": repaired},
    }


def test_oracle_mathematics():
    assert _module().mathematics(_result())


def test_rejects_missing_collision():
    result = _result()
    result["incidence_collisions"].pop()
    assert not _module().mathematics(result)


def test_rejects_incidence_collision_in_repair():
    result = _result()
    result["repair"] = result["flawed_pass"]
    assert not _module().mathematics(result)


def test_accepts_color_permutation():
    result = _result()
    permutation = [2, 0, 3, 1]
    for key, colors in result["repair"].items():
        result["repair"][key] = [permutation[c] for c in colors]
    assert _module().mathematics(result)


def test_accepts_complete_collision_list_in_alternate_order():
    result = _result()
    result["incidence_collisions"].reverse()
    assert _module().mathematics(result)


def test_rejects_non_integer_collision_diagnostic():
    result = _result()
    result["incidence_collisions"][0]["edge_index"] = 1.0
    assert not _module().mathematics(result)


def test_evidence_comparison_preserves_json_types():
    module = _module()
    assert not module._json_equal({"color": 0}, {"color": False})
    assert not module._json_equal({"color": 1}, {"color": 1.0})
