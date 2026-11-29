"""Chromatic worker claims are bound to the search and its source graph."""

import json
from dataclasses import replace
from itertools import combinations, pairwise, product
from typing import Any

import networkx as nx
import pytest

from jacobian._execution import OperationBackendError
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.math.graphs.optimization import _chromatic_number as owner
from jacobian.math.graphs.optimization._coloring_models import (
    GraphChromaticNumberRequest,
)
from jacobian.process import BoundedProcessResult, run_bounded_process


def test_chromatic_number_certifies_a_mycielski_graph() -> None:
    # The Mycielski construction raises the chromatic number by one and
    # preserves triangle-freeness. Applying it twice to C5 gives chi = 5.
    graph = nx.mycielskian(nx.cycle_graph(5), iterations=2)
    vertices = tuple(f"v{index:02d}" for index in graph.nodes)
    edges = tuple((f"v{left:02d}", f"v{right:02d}") for left, right in graph.edges)
    request = GraphChromaticNumberRequest.model_validate(
        {"graph": {"vertices": vertices, "edges": edges}}
    )

    result = owner.CHROMATIC_NUMBER_OPERATION.run(request)

    assert result.status == "EXACT"
    assert result.chromatic_number == 5
    assert all(result.coloring[left] != result.coloring[right] for left, right in edges)
    assert any(
        step.colors == 4 and step.status == "UNSATISFIABLE" for step in result.tested
    )


def test_chromatic_refutation_admits_dense_graph_with_small_color_classes() -> None:
    # Listing the edges of the complement keeps the dense input readable.
    complement = {
        0: (5, 11),
        1: (3, 16, 18, 19, 22, 23),
        2: (9, 14, 15),
        3: (5, 11, 19, 21),
        4: (10, 19),
        5: (9, 10, 16, 23),
        6: (10, 11, 16, 17, 18, 20, 22),
        7: (15, 21),
        8: (13, 14, 15, 16, 21, 22),
        9: (12, 14, 17),
        10: (12, 14),
        11: (17, 19),
        12: (21,),
        13: (21,),
        14: (20,),
        15: (19,),
        20: (21,),
    }
    vertices = tuple(f"v{i:02d}" for i in range(24))
    edges = tuple(
        (vertices[left], vertices[right])
        for left, right in combinations(range(24), 2)
        if right not in complement.get(left, ())
    )
    # This regression exercises proof work independently of runner scheduling.
    request = GraphChromaticNumberRequest.model_validate(
        {
            "graph": {"vertices": vertices, "edges": edges},
            "resource_budget": {"wall_seconds": 20},
        }
    )

    result = owner.CHROMATIC_NUMBER_OPERATION.run(request)

    assert result.status == "EXACT"
    assert result.chromatic_number == 13
    assert all(result.coloring[left] != result.coloring[right] for left, right in edges)


@pytest.mark.parametrize(
    ("order", "error"),
    [
        (5, "reversed"),
        (7, "unknown_after_sat"),
        (5, "wrong_minimum"),
        (7, "wrong_minimum"),
        (9, "jumped_seed"),
        (5, "unsupported_special_case"),
        (5, "foreign_vertices"),
        (5, "nonclique_seed"),
        (2, "edgeless"),
    ],
)
def test_worker_rejects_inconsistent_chromatic_claims(
    order: int, error: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    vertices = tuple(f"v{i}" for i in range(order))
    index_edges = (
        () if error == "edgeless" else (*pairwise(range(order)), (0, order - 1))
    )
    request = GraphChromaticNumberRequest.model_validate(
        {
            "graph": {
                "vertices": vertices,
                "edges": [(vertices[i], vertices[j]) for i, j in index_edges],
            }
        }
    )
    minimum, witness = next(
        (colors, coloring)
        for colors in range(1, 4)
        for coloring in product(range(colors), repeat=order)
        if all(coloring[i] != coloring[j] for i, j in index_edges)
    )
    proper = dict(zip(vertices, witness, strict=True))

    execute = owner.CHROMATIC_NUMBER_OPERATION.run
    actual = execute(request)
    assert actual.status == "EXACT"
    assert actual.vertices == request.graph.vertices
    assert actual.chromatic_number == minimum

    def alter_frame(*args: Any, **kwargs: Any) -> BoundedProcessResult:
        completed = run_bounded_process(*args, **kwargs)
        payload = json.loads(completed.stdout)["result"]
        if error == "reversed":
            payload["tested"].reverse()
        elif error == "unknown_after_sat":
            payload.update(status="UNKNOWN", chromatic_number=None)
        elif error == "jumped_seed":
            payload["tested"] = [{"colors": 3, "status": "SATISFIABLE"}]
        elif error == "unsupported_special_case":
            payload.update(solver_status="SPECIAL_CASE", tested=[])
        elif error == "foreign_vertices":
            payload["vertices"] = [*vertices[:-1], "foreign"]
        elif error == "nonclique_seed":
            payload["lower_clique"] = [vertices[0], vertices[2]]
        elif error == "edgeless":
            payload.update(
                chromatic_number=2,
                lower_bound=2,
                upper_bound=2,
                coloring={vertices[0]: 0, vertices[1]: 1},
                solver_status="SATISFIABLE",
                tested=[
                    {"colors": 1, "status": "UNSATISFIABLE"},
                    {"colors": 2, "status": "SATISFIABLE"},
                ],
            )
        else:
            payload.update(
                chromatic_number=4,
                lower_bound=4,
                upper_bound=4,
                coloring={**proper, vertices[1]: 3},
                tested=[
                    {"colors": 2, "status": "UNSATISFIABLE"},
                    {"colors": 3, "status": "UNSATISFIABLE"},
                    {"colors": 4, "status": "SATISFIABLE"},
                ],
            )
        return replace(completed, stdout=encode_worker_result_frame(payload))

    monkeypatch.setattr(owner, "run_bounded_process", alter_frame)
    with pytest.raises(OperationBackendError):
        execute(request)


@pytest.mark.parametrize("refutation", ["", "0"])
def test_worker_cannot_certify_a_false_general_lower_bound(
    monkeypatch: pytest.MonkeyPatch,
    refutation: str,
) -> None:
    vertices = tuple(f"v{i}" for i in range(8))
    edges = (
        (0, 1),
        (0, 2),
        (0, 7),
        (1, 6),
        (1, 7),
        (2, 5),
        (2, 7),
        (3, 4),
        (3, 7),
        (4, 5),
        (4, 6),
        (4, 7),
        (5, 6),
    )
    three_colors = (0, 1, 1, 0, 1, 0, 2, 2)
    four_colors = (1, 2, 2, 2, 1, 0, 3, 0)
    assert all(three_colors[i] != three_colors[j] for i, j in edges)
    assert all(four_colors[i] != four_colors[j] for i, j in edges)
    assert {(0, 1), (0, 7), (1, 7)} <= set(edges)
    request = GraphChromaticNumberRequest.model_validate(
        {
            "graph": {
                "vertices": vertices,
                "edges": [(vertices[i], vertices[j]) for i, j in edges],
            }
        }
    )
    run = owner.CHROMATIC_NUMBER_OPERATION.run
    assert run(request).chromatic_number == 3

    def raise_lower_bound(*args: Any, **kwargs: Any) -> BoundedProcessResult:
        completed = run_bounded_process(*args, **kwargs)
        payload = json.loads(completed.stdout)["result"]
        payload.update(
            chromatic_number=4,
            lower_bound=4,
            upper_bound=4,
            coloring=dict(zip(vertices, four_colors, strict=True)),
            tested=[
                {"colors": 3, "status": "UNSATISFIABLE"},
                {"colors": 4, "status": "SATISFIABLE"},
            ],
            refutation=refutation,
        )
        return replace(completed, stdout=encode_worker_result_frame(payload))

    monkeypatch.setattr(owner, "run_bounded_process", raise_lower_bound)
    with pytest.raises(OperationBackendError):
        run(request)
