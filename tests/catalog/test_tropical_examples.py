"""Formal tropical examples retain the target axis and exact coefficients."""

import pytest

from jacobian.catalog.catalog import Catalog
from jacobian.dispatch import invoke_operation


@pytest.mark.parametrize(
    ("operation_id", "axis", "coefficients"),
    [
        ("tropical.polynomial.power.compute", "x", ["0", "0", "0", "0"]),
        ("tropical.polynomial.substitute.compute", "t", ["0", "1"]),
    ],
)
def test_tropical_example(
    operation_id: str, axis: str, coefficients: list[str]
) -> None:
    catalog = Catalog.open()
    tool = catalog.operation(operation_id)
    assert tool is not None
    (example,) = tool.examples
    result = invoke_operation(operation_id, example.input, catalog).output["result"]
    assert result["variables"] == [axis]
    assert [
        (term["exponents"], term["coefficient"]["value"]) for term in result["terms"]
    ] == [([i], {"num": n, "den": "1"}) for i, n in enumerate(coefficients)]
