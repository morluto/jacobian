"""Chromatic worker claims are bound to the search and its source graph."""

import json
from dataclasses import replace
from itertools import combinations, pairwise, product
from typing import Any

import networkx as nx
import pytest

from jacobian._execution import BackendFailureReason, OperationBackendError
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


def _checked_frame(
    request: GraphChromaticNumberRequest, minimum: int
) -> BoundedProcessResult:
    replies: list[BoundedProcessResult] = []

    def capture(*args: Any, **kwargs: Any) -> BoundedProcessResult:
        reply = run_bounded_process(*args, **kwargs)
        replies.append(reply)
        return reply

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(owner, "run_bounded_process", capture)
        actual = owner.CHROMATIC_NUMBER_OPERATION.run(request)
    assert actual.status == "EXACT"
    assert actual.vertices == request.graph.vertices
    assert actual.chromatic_number == minimum
    (frame,) = replies
    return frame


def _reject(
    request: GraphChromaticNumberRequest,
    frame: BoundedProcessResult,
    payload: dict[str, Any],
) -> None:
    forged = replace(frame, stdout=encode_worker_result_frame(payload))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(owner, "run_bounded_process", lambda *_, **_kw: forged)
        with pytest.raises(OperationBackendError) as exc:
            owner.CHROMATIC_NUMBER_OPERATION.run(request)
    assert exc.value.reason == BackendFailureReason.MALFORMED_RESPONSE


def _request(
    vertices: tuple[str, ...], edges: tuple[tuple[int, int], ...]
) -> GraphChromaticNumberRequest:
    pairs = [(vertices[i], vertices[j]) for i, j in edges]
    return GraphChromaticNumberRequest.model_validate(
        {"graph": {"vertices": vertices, "edges": pairs}}
    )


def _false_optimum(start: int, coloring: dict[str, int]) -> dict[str, Any]:
    count = len(set(coloring.values()))
    trace = [{"colors": k, "status": "UNSATISFIABLE"} for k in range(start, count)]
    return {
        "chromatic_number": count,
        "lower_bound": count,
        "upper_bound": count,
        "coloring": coloring,
        "tested": [*trace, {"colors": count, "status": "SATISFIABLE"}],
    }


@pytest.mark.parametrize("order", [2, 5, 7, 9])
def test_worker_rejects_inconsistent_chromatic_claims(order: int) -> None:
    vertices = tuple(f"v{i}" for i in range(order))
    index_edges = () if order == 2 else (*pairwise(range(order)), (0, order - 1))
    request = _request(vertices, index_edges)
    minimum, witness = next(
        (colors, coloring)
        for colors in range(1, 4)
        for coloring in product(range(colors), repeat=order)
        if all(coloring[i] != coloring[j] for i, j in index_edges)
    )
    proper = dict(zip(vertices, witness, strict=True))

    completed = _checked_frame(request, minimum)
    payload = json.loads(completed.stdout)["result"]
    changes: list[dict[str, Any]] = []
    if order in (5, 7):
        changes.append(_false_optimum(2, {**proper, vertices[1]: 3}))
    if order == 5:
        changes.extend(
            [
                {"tested": list(reversed(payload["tested"]))},
                {"solver_status": "SPECIAL_CASE", "tested": []},
                {"vertices": [*vertices[:-1], "foreign"]},
                {"lower_clique": [vertices[0], vertices[2]]},
            ]
        )
    elif order == 7:
        changes.append({"status": "UNKNOWN", "chromatic_number": None})
    elif order == 9:
        changes.append({"tested": [{"colors": 3, "status": "SATISFIABLE"}]})
    else:
        changes.append(
            _false_optimum(1, {vertices[0]: 0, vertices[1]: 1})
            | {"solver_status": "SATISFIABLE"}
        )
    for change in changes:
        _reject(request, completed, payload | change)


def test_worker_cannot_certify_a_false_general_lower_bound() -> None:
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
    request = _request(vertices, edges)
    completed = _checked_frame(request, 3)
    payload = json.loads(completed.stdout)["result"]
    forged = _false_optimum(3, dict(zip(vertices, four_colors, strict=True)))
    for proof in ("", "0"):
        _reject(request, completed, payload | forged | {"refutation": proof})
