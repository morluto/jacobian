"""Relational examples preserve exact source-bound values through dispatch."""

import json
from typing import Any

from pydantic import BaseModel

from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import MathTool
from jacobian.dispatch import invoke_operation
from jacobian.math.logic.relational_structures import (
    CspSolutions,
    FiniteCspConstraint,
    FiniteCspInstance,
    FiniteRelationalStructure,
    FiniteRelationSymbol,
    PPDefinedRelation,
    RelationalInvariantClosure,
    RelationalPolymorphismFamily,
    RelationalPolymorphismStatus,
)
from jacobian.math.logic.relational_structures._models import RelationalProductRequest


def _tool(operation_id: str) -> MathTool[Any, Any]:
    tool = Catalog.open().operation(operation_id)
    assert tool is not None
    return tool


def test_relational_polymorphism_example_round_trips() -> None:
    tool = _tool("relational.polymorphism.check")
    example = tool.examples[0]
    request = tool.request_type.model_validate_json(
        json.dumps(example.input), strict=True
    )
    result = tool.run(request)
    assert result.status is RelationalPolymorphismStatus.POLYMORPHISM
    assert result.polymorphism is not None
    restored = type(result).model_validate_json(result.model_dump_json(), strict=True)
    assert restored == result


def test_relational_direct_product_example_executes() -> None:
    tool = _tool("relational.structure.direct_product.compute")
    result = tool.run(RelationalProductRequest.model_validate(tool.examples[0].input))
    assert result.product.relation_tables == (((0, 3),),)


def test_csp_solution_enumeration_is_published_with_source_bound_value() -> None:
    tool = _tool("csp.solutions.enumerate.compute")
    assert tool.request_type is FiniteCspInstance
    assert tool.result_type is CspSolutions
    instance = FiniteCspInstance(
        template=FiniteRelationalStructure(
            carrier_size=2,
            signature=(FiniteRelationSymbol(symbol_id="E", arity=2),),
            relation_tables=(((0, 1), (1, 0)),),
        ),
        variable_count=2,
        constraints=(
            FiniteCspConstraint(constraint_id="edge", symbol_id="E", scope=(0, 1)),
        ),
    )
    assert tool.run(instance).assignments == ((0, 1), (1, 0))


def _published_result[T: BaseModel](
    operation_id: str, result_type: type[T]
) -> tuple[T, dict[str, Any]]:
    tool = _tool(operation_id)
    request = tool.request_type.model_validate(tool.examples[0].input)
    direct = tool.run(request)
    wire = json.loads(request.model_dump_json())
    output = invoke_operation(operation_id, wire, Catalog.open()).output
    decoded = result_type.model_validate(output)
    assert decoded == direct
    return decoded, output


def test_invariant_closure_round_trip() -> None:
    result, _ = _published_result(
        "relation.closure_under_operations.compute", RelationalInvariantClosure
    )
    assert result.tuples == ((0,), (1,))
    assert (
        RelationalInvariantClosure.model_validate_json(result.model_dump_json())
        == result
    )


def test_polymorphism_family() -> None:
    result, _ = _published_result(
        "relational.polymorphisms.arity.enumerate", RelationalPolymorphismFamily
    )
    assert result.operation_tables == ((0, 0), (0, 1))


def test_pp_formula_wire_tuples() -> None:
    _, output = _published_result(
        "pp_formula.evaluate_relation.compute", PPDefinedRelation
    )
    assert output["tuples"] == [[0, 2]]
