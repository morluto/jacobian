"""Public-bound execution checks for cellular sheaf morphisms."""

from __future__ import annotations

import json

from jacobian._exact import CanonicalRational
from jacobian.catalog.catalog import Catalog
from jacobian.dispatch import invoke_operation
from jacobian.math.topology._models import canonical_complex
from jacobian.math.topology.cellular_sheaves import (
    SheafMorphismResult,
    morphism,
)
from jacobian.math.topology.cellular_sheaves.constants import constant_sheaf
from jacobian.math.topology.cellular_sheaves.extensions import (
    SheafCochainMapRequest,
    SheafMorphismComposeRequest,
    cochain_map,
    compose_morphisms,
)


def _q(value: int) -> CanonicalRational:
    return CanonicalRational(num=value, den=1)


def _check_dispatch(
    operation_id: str,
    request: SheafMorphismComposeRequest | SheafCochainMapRequest,
    expected: object,
) -> None:
    catalog = Catalog.open()
    tool = catalog.operation(operation_id)
    assert tool is not None
    dispatched = invoke_operation(
        operation_id, request.model_dump(mode="json"), catalog
    )
    assert (
        tool.result_type.model_validate_json(json.dumps(dispatched.output)) == expected
    )


def test_serialized_morphisms_compose_pointwise_and_remain_source_bound() -> None:
    triangle = canonical_complex(("a", "b", "c"), (("a", "b", "c"),))
    source = constant_sheaf(triangle, ("x",))
    middle = constant_sheaf(triangle, ("y", "z"))
    target = constant_sheaf(triangle, ("w",))
    axis = source.canonical_face_order
    column = ((_q(2),), (_q(1),))
    row = ((_q(3), _q(5)),)
    first = morphism(source, middle, tuple((face, column) for face in axis))
    second = morphism(middle, target, tuple((face, row) for face in axis))
    first_copy = SheafMorphismResult.model_validate_json(first.model_dump_json())
    second_copy = SheafMorphismResult.model_validate_json(second.model_dump_json())
    composed = compose_morphisms(first_copy, second_copy)
    assert composed.source == source
    assert composed.target == target
    assert composed.natural
    assert composed.components == tuple((face, ((_q(11),),)) for face in axis)
    request = SheafMorphismComposeRequest(first=first_copy, second=second_copy)
    _check_dispatch("cellular_sheaf.morphism.compose", request, composed)


def test_natural_morphism_induces_axis_bound_cochain_matrices() -> None:
    triangle = canonical_complex(("a", "b", "c"), (("a", "b", "c"),))
    sheaf = constant_sheaf(triangle, ("x0",))
    two, zero = _q(2), _q(0)
    components = tuple((face, ((two,),)) for face in sheaf.canonical_face_order)
    sheaf_map = morphism(sheaf, sheaf, components)
    result = cochain_map(sheaf_map)
    restored = type(result).model_validate_json(result.model_dump_json())
    assert restored == result
    assert tuple(
        tuple(len(axis) for axis in axes)
        for axes in (result.source_bases, result.target_bases)
    ) == (
        (3, 3, 1),
        (3, 3, 1),
    )
    diagonal = ((two, zero, zero), (zero, two, zero), (zero, zero, two))
    assert result.components == (diagonal, diagonal, ((two,),))
    request = SheafCochainMapRequest(morphism=sheaf_map)
    _check_dispatch("cellular_sheaf.morphism.cochain_map", request, result)
