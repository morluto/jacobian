from itertools import combinations

import pytest

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.graphs.optimization._finite_optimization import (
    FINITE_GRAPH_OPTIMIZATION_OPERATIONS,
)
from jacobian.math.graphs.optimization._invariants import CLIQUE_NUMBER_OPERATION
from jacobian.math.graphs.optimization._models import (
    GraphOptimizationBudget,
    GraphOptimizationRequest,
)
from jacobian.math.graphs.values import SimpleUndirectedGraph


def test_each_graph_optimization_rejects_order_above_its_declared_budget() -> None:
    for order in range(1, 33):
        vertices = tuple(f"v{i:02d}" for i in range(order))
        for edges in ((), tuple(combinations(vertices, 2))):
            graph = SimpleUndirectedGraph(vertices=vertices, edges=edges)
            request = GraphOptimizationRequest(
                graph=graph,
                resource_budget=GraphOptimizationBudget(max_order=order - 1),
            )
            for operation in (
                *FINITE_GRAPH_OPTIMIZATION_OPERATIONS,
                CLIQUE_NUMBER_OPERATION,
            ):
                expected_code = (
                    "graph.clique_number.max_order_budget"
                    if operation is CLIQUE_NUMBER_OPERATION
                    else "graph.optimization.max_order_budget"
                )
                with pytest.raises(OperationDomainValidationError) as exc:
                    operation.run(request)
                (diagnostic,) = exc.value.errors()
                assert diagnostic["type"] == expected_code
                assert diagnostic["loc"] == ("resource_budget", "max_order")
