from __future__ import annotations

from itertools import combinations
from pathlib import Path

from benchmarks.validation._source_module import load_task_verifier

ROOT = Path(__file__).parents[3]
TASK = (
    ROOT
    / "benchmarks/datasets/conjecture-probes-v1/thrackle-local-maximality-certificate"
)
SELECTED = [(0, 2), (0, 3), (1, 3), (1, 4), (2, 4)]


def _module():
    return load_task_verifier(TASK, module_name="thrackle_verifier")


def _result():
    # In a convex pentagon any two diagonals with distinct endpoints cross.
    pairs = [
        {
            "left": list(e),
            "right": list(f),
            "relation": "SHARED_ENDPOINT" if set(e) & set(f) else "PROPER_CROSSING",
        }
        for e, f in combinations(SELECTED, 2)
    ]
    witnesses = [
        {"excluded": list(edge), "disjoint_selected": list(diagonal)}
        for edge, diagonal in (
            ((0, 1), (2, 4)),
            ((0, 4), (1, 3)),
            ((1, 2), (0, 3)),
            ((2, 3), (1, 4)),
            ((3, 4), (0, 2)),
        )
    ]
    return {
        "selected_edges": [list(e) for e in SELECTED],
        "pair_classifications": pairs,
        "excluded_edge_witnesses": witnesses,
    }


def test_oracle_mathematics():
    module = _module()
    assert module.mathematics(_result())


def test_rejects_corrupt_pair_relation():
    module = _module()
    result = _result()
    result["pair_classifications"][0]["relation"] = "PROPER_CROSSING"
    assert not module.mathematics(result)


def test_rejects_non_integer_vertices_in_certificates():
    module = _module()
    result = _result()
    result["pair_classifications"][0]["left"][0] = 0.0
    assert not module.mathematics(result)

    result = _result()
    result["excluded_edge_witnesses"][0]["excluded"][0] = False
    assert not module.mathematics(result)


def test_evidence_result_comparison_preserves_json_types():
    module = _module()
    result = _result()
    evidence_result = _result()
    evidence_result["selected_edges"][0][0] = False
    assert not module.json_value_equal(evidence_result, result)


def test_rejects_missing_maximality_witness():
    module = _module()
    result = _result()
    result["excluded_edge_witnesses"].pop()
    assert not module.mathematics(result)


def test_rejects_non_list_selected_edges_without_crashing():
    module = _module()
    for malformed in (None, 5, {}):
        result = _result()
        result["selected_edges"] = malformed
        assert not module.mathematics(result)


def test_rejects_boundary_cycle():
    module = _module()
    result = _result()
    result["selected_edges"] = [[0, 1], [0, 4], [1, 2], [2, 3], [3, 4]]
    assert not module.mathematics(result)
