"""Filtered complex examples through published bindings."""

from jacobian.catalog.catalog import Catalog
from jacobian.dispatch import invoke_operation
from jacobian.math.topology.chain_complexes.filtered_extensions import (
    FilteredChainMapPageResult,
)


def test_direct_sum_example_executes_through_catalog() -> None:
    operation_id = "homological.filtered_chain_complex.direct_sum.compute"
    catalog = Catalog.open()
    operation = catalog.operation(operation_id)
    assert operation is not None
    result = invoke_operation(operation_id, operation.examples[0].input, catalog)
    assert result.output["filtered_complex"]["complex"]["basis_sizes"] == [2]
    assert result.output["left"]["complex"]["basis_sizes"] == [1]
    assert result.output["right"]["complex"]["basis_sizes"] == [1]


def test_filtered_page_map() -> None:
    catalog = Catalog.open()
    operation_id = "homological.filtered_chain_map.page.compute"
    tool = catalog.operation(operation_id)
    assert tool is not None
    assert tool.result_type is FilteredChainMapPageResult
    result = invoke_operation(operation_id, tool.examples[0].input, catalog)
    assert result.output["maps"] == [[[["1"]]]]
