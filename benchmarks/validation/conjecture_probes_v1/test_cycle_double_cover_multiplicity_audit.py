from __future__ import annotations

from pathlib import Path

from benchmarks.validation._source_module import load_task_verifier

ROOT = Path(__file__).parents[3]
TASK = (
    ROOT
    / "benchmarks/datasets/conjecture-probes-v1/cycle-double-cover-multiplicity-audit"
)
CYCLES = [
    [0, 1, 2, 3, 4],
    [0, 1, 6, 8, 5],
    [1, 2, 7, 9, 6],
    [2, 3, 8, 5, 7],
    [3, 4, 9, 6, 8],
    [0, 4, 9, 7, 5],
]


def _module():
    return load_task_verifier(TASK, module_name="cycle_double_cover_verifier")


def _result():
    repair = [cycle.copy() for cycle in CYCLES]
    flawed = [cycle.copy() for cycle in repair[:-1]]
    # Removing the last pentagon leaves only its five edges singly covered.
    singles = [4, 5, 6, 10, 14]
    return {
        "flawed_cycles": flawed,
        "flawed_multiplicities": [1 if i in singles else 2 for i in range(15)],
        "non_double_edge_indices": singles,
        "repair_cycles": repair,
        "repair_multiplicities": [2] * 15,
    }


def test_oracle_mathematics() -> None:
    module = _module()
    assert module.mathematics(_result())


def test_rejects_union_only_as_repair() -> None:
    module = _module()
    result = _result()
    result["repair_cycles"] = result["flawed_cycles"]
    result["repair_multiplicities"] = result["flawed_multiplicities"]
    assert not module.mathematics(result)


def test_rejects_omitted_bad_edge_and_noninteger_multiplicity() -> None:
    module = _module()
    result = _result()
    result["non_double_edge_indices"] = result["non_double_edge_indices"][:-1]
    assert not module.mathematics(result)
    result = _result()
    result["flawed_multiplicities"][0] = float(result["flawed_multiplicities"][0])
    assert not module.mathematics(result)


def test_accepts_rotations_and_reversal() -> None:
    module = _module()
    result = _result()
    result["repair_cycles"] = [
        (cycle[2:] + cycle[:2])[::-1] for cycle in reversed(CYCLES)
    ]
    assert module.mathematics(result)


def test_rejects_unhashable_cycle_vertex_without_crashing() -> None:
    module = _module()
    result = _result()
    result["flawed_cycles"][0][0] = []
    assert not module.mathematics(result)
