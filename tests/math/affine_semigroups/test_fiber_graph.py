from __future__ import annotations

import pytest
from pydantic import ValidationError

from jacobian.canonical import encode_strict_json
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.affine_semigroups.semigroup import (
    AffineFiberGraph,
    fiber_graph,
)
from jacobian.math.affine_semigroups.semigroup_models import AffineFiberGraphRequest
from jacobian.math.affine_semigroups.semigroup_tools import TOOLS


@pytest.fixture(scope="module")
def graph() -> AffineFiberGraph:
    tool = next(
        item
        for item in TOOLS
        if item.operation_id == "affine_semigroup.fiber_graph.compute"
    )
    assert tool.request_type is AffineFiberGraphRequest
    assert tool.result_type is AffineFiberGraph
    request = tool.request_type.model_validate_json(
        encode_strict_json(tool.examples[0].input)
    )
    result = tool.run(request)
    assert tool.result_type.model_validate_json(result.model_dump_json()) == result
    return result


def test_fiber_graph_is_exactly_the_edges_induced_by_one_move(
    graph: AffineFiberGraph,
) -> None:
    result = graph
    assert result.moves == ((1, -1, 0),)
    assert result.target == (2,)
    # Six weak compositions of 2 into three coordinates are the fiber. Applying
    # +/- (1,-1,0) directly gives these three undirected edges.
    assert result.vertices == (
        (0, 0, 2),
        (0, 1, 1),
        (0, 2, 0),
        (1, 0, 1),
        (1, 1, 0),
        (2, 0, 0),
    )
    assert result.edges == ((1, 3), (2, 4), (4, 5))
    assert result.components == ((0,), (1, 3), (2, 4, 5))


def test_fiber_graph_normalizes_opposite_duplicate_moves(
    graph: AffineFiberGraph,
) -> None:
    assert fiber_graph(graph.semigroup, (2,), ((1, -1, 0), (-1, 1, 0))) == graph


def test_fiber_graph_requires_moves_in_the_exact_relation_lattice(
    graph: AffineFiberGraph,
) -> None:
    with pytest.raises(OperationDomainValidationError) as exc_info:
        fiber_graph(graph.semigroup, (2,), ((1, 0, 0),))
    assert exc_info.value.errors()[0]["type"] == (
        "affine_semigroup.graph_move_not_relation"
    )


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"target": ()}, "target_shape"),
        ({"target": (1,)}, "graph_vertex_fiber"),
        (
            {"vertices": ((-1, 3, 0),), "edges": (), "components": ((0,),)},
            "graph_vertex_fiber",
        ),
        ({"moves": ()}, "graph_edge_move"),
        ({"components": ((0,), (1, 2, 3, 4, 5))}, "graph_components"),
    ],
)
def test_decoded_graph_rejects_false_fiber_claims(
    graph: AffineFiberGraph, changes: dict[str, object], code: str
) -> None:
    with pytest.raises(ValidationError) as error:
        AffineFiberGraph.model_validate(graph.model_dump() | changes)
    assert error.value.errors()[0]["type"] == f"affine_semigroup.{code}"
