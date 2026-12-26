"""Public-dispatch composition for polynomial differential forms."""

from typing import Any

import pytest

from jacobian.canonical import encode_strict_json
from jacobian.catalog.catalog import Catalog
from jacobian.dispatch import invoke_operation


def _dispatch(catalog: Catalog, name: str, **payload: Any) -> dict[str, Any]:
    operation_id = f"differential_form.{name}.compute"
    operation = catalog.operation(operation_id)
    assert operation is not None
    result = invoke_operation(operation_id, payload, catalog)
    assert result.operation_id == operation_id
    restored = operation.result_type.model_validate_json(
        encode_strict_json(result.output)
    )
    assert restored.model_dump(mode="json") == result.output
    return result.output


def test_catalog_round_trip_preserves_degree_labelled_zero() -> None:
    catalog = Catalog.open()
    top = {"variables": ["x", "y"], "degree": "2", "components": []}
    result = _dispatch(catalog, "wedge", left=top, right=top)
    assert result == {**top, "degree": "4"}
    assert (
        _dispatch(catalog, "wedge", left=result, right={**top, "degree": "0"}) == result
    )


def _monomial(
    variables: list[str], coefficient: int, powers: list[int]
) -> dict[str, Any]:
    term = {"coefficient": {"num": str(coefficient), "den": "1"}, "exponents": powers}
    return {"variables": variables, "polynomial": {"terms": [term]}}


@pytest.mark.parametrize(
    ("left", "right", "product"),
    [([0, 0, 0], [0, 0, 0], [0, 0, 0]), ([2, 0, 1], [1, 3, 0], [3, 3, 1])],
    ids=["constant", "mixed"],
)
def test_catalog_round_trip_preserves_signed_nonzero_wedge(
    left: list[int], right: list[int], product: list[int]
) -> None:
    variables = ["x", "y", "z"]

    def form(indices: list[int], coefficient: dict[str, Any]) -> dict[str, Any]:
        return {
            "variables": variables,
            "degree": str(len(indices)),
            "components": [{"indices": indices, "coefficient": coefficient}],
        }

    result = _dispatch(
        Catalog.open(),
        "wedge",
        left=form([0, 2], _monomial(variables, 1, left)),
        right=form([1], _monomial(variables, 1, right)),
    )
    assert result == form(
        [0, 1, 2], {"domain": "QQ", **_monomial(variables, -1, product)}
    )


def test_scalar_lie_derivatives_compose_through_serialized_results() -> None:
    catalog = Catalog.open()
    variables = ["x", "unused"]

    def scalar(coefficient: int, power: int) -> dict[str, Any]:
        polynomial = {"domain": "QQ", **_monomial(variables, coefficient, [power, 0])}
        return {
            "variables": variables,
            "degree": "0",
            "components": [{"indices": [], "coefficient": polynomial}]
            if coefficient
            else [],
        }

    field = {
        "variables": variables,
        "components": [
            scalar(1, 0)["components"][0]["coefficient"],
            {"variables": variables, "polynomial": {"terms": []}},
        ],
    }
    current = scalar(1, 2)
    # Repeated partial_x derivatives: x^2 -> 2x -> 2 -> 0 -> 0.
    for expected in (scalar(2, 1), scalar(2, 0), scalar(0, 0), scalar(0, 0)):
        current = _dispatch(catalog, "lie_derivative", field=field, form=current)
        assert current == expected


def test_empty_axis_scalar_lie_result_is_consumable() -> None:
    catalog = Catalog.open()
    scalar_zero = {"variables": [], "degree": "0", "components": []}
    result = _dispatch(
        catalog,
        "lie_derivative",
        field={"variables": [], "components": []},
        form=scalar_zero,
    )
    assert result == scalar_zero
    assert _dispatch(catalog, "wedge", left=result, right=result) == scalar_zero
