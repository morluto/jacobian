import json

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.geometry.polytopes.complexes import (
    PiecewiseContinuityProfileResult,
    piecewise_polynomial_continuity_profile,
    polytopal_complex_closure,
)
from jacobian.math.geometry.polytopes.complexes._models import (
    PieceAssignment,
    PiecewiseContinuityProfileRequest,
)
from jacobian.math.geometry.polytopes.complexes._tools import TOOLS

from .test_piecewise_smoothness_profile import _interval, _polynomial


@pytest.mark.parametrize(
    ("terms", "order", "status", "difference"),
    [
        (((1, 2), (-2, 1), (1, 0)), 1, "COMPATIBLE", ()),
        (((3, 0),), -1, "INCOMPATIBLE", ((-3, 0),)),
    ],
)
def test_profile_from_interval_pieces(
    terms: tuple[tuple[int, int], ...],
    order: int,
    status: str,
    difference: tuple[tuple[int, int], ...],
) -> None:
    closure = polytopal_complex_closure((_interval(0, 1, "a"), _interval(1, 2, "b")))
    left, right = closure.source_cell_map
    result = piecewise_polynomial_continuity_profile(
        PiecewiseContinuityProfileRequest(
            complex=closure,
            pieces=(
                PieceAssignment(cell_id=left.cell_id, polynomial=_polynomial(())),
                PieceAssignment(cell_id=right.cell_id, polynomial=_polynomial(terms)),
            ),
            max_smoothness=4,
        )
    )
    assert result.complex == result.function.complex == closure
    assert result.function.status == status
    (row,) = result.function.compatibility
    (facet,) = result.facets
    assert (
        row.face_id
        == facet.face_id
        == closure.pairwise_intersections[0].intersection_face_id
    )
    assert row.reduced_difference == _polynomial(difference)
    assert facet.smoothness == result.smoothness == order


def test_catalog_example_and_result_shape() -> None:
    (tool,) = (
        tool
        for tool in TOOLS
        if tool.operation_id == "piecewise_polynomial.continuity_profile.compute"
    )
    request = tool.request_type.model_validate_json(json.dumps(tool.examples[0].input))
    result = tool.run(request)
    assert result.smoothness == 4
    payload = result.model_dump(mode="python")
    for change in (
        {"complex": polytopal_complex_closure((_interval(0, 1, "a"),))},
        {"facets": ()},
        {"smoothness": 0},
        {"max_smoothness": 3},
    ):
        with pytest.raises(ValidationError):
            PiecewiseContinuityProfileResult.model_validate(payload | change)


def test_nonpure_complex_is_rejected() -> None:
    (tool,) = (
        tool
        for tool in TOOLS
        if tool.operation_id == "piecewise_polynomial.continuity_profile.compute"
    )
    payload = json.loads(json.dumps(tool.examples[0].input))
    payload["complex"]["maximal_cells"][0]["dimension"] = 2
    request = PiecewiseContinuityProfileRequest.model_validate_json(json.dumps(payload))
    with pytest.raises(OperationDomainValidationError) as rejected:
        piecewise_polynomial_continuity_profile(request)
    assert rejected.value.errors()[0]["type"] == "polytopal_complex.smoothness_purity"
