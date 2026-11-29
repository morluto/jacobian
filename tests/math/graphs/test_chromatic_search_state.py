"""Chromatic worker claims are bound to the search and its source graph."""

import json
from dataclasses import replace
from itertools import pairwise, product
from typing import Any

import pytest

from jacobian._execution import OperationBackendError
from jacobian._worker_protocol import encode_worker_result_frame
from jacobian.math.graphs.optimization import _chromatic_number as owner
from jacobian.math.graphs.optimization._coloring_models import (
    GraphChromaticNumberRequest,
)
from jacobian.process import BoundedProcessResult, run_bounded_process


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
