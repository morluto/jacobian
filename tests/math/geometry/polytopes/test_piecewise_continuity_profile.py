import time
from typing import Any

import pytest
from pydantic import ValidationError

from jacobian._execution import (
    OperationExecutionTimeoutError,
    bind_request_deadline,
    request_checkpoint,
    request_execution,
)
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.geometry.polytopes.complexes import (
    PiecewiseContinuityProfileResult,
    piecewise_polynomial_continuity_profile,
    polytopal_complex_closure,
)
from jacobian.math.geometry.polytopes.complexes import (
    _spline as spline_kernel,
)
from jacobian.math.geometry.polytopes.complexes._models import (
    PieceAssignment,
    PolytopalComplexClosureResult,
)

from .test_piecewise_smoothness_profile import _interval, _polynomial


def _two_interval_fixture(
    left_terms: tuple[tuple[int, int], ...] = (),
    right_terms: tuple[tuple[int, int], ...] = (),
) -> tuple[PolytopalComplexClosureResult, tuple[PieceAssignment, ...]]:
    closure = polytopal_complex_closure((_interval(0, 1, "a"), _interval(1, 2, "b")))
    left, right = closure.source_cell_map
    pieces = (
        PieceAssignment(cell_id=left.cell_id, polynomial=_polynomial(left_terms)),
        PieceAssignment(cell_id=right.cell_id, polynomial=_polynomial(right_terms)),
    )
    return closure, pieces


@pytest.mark.parametrize(
    ("left_terms", "right_terms", "order", "status", "difference"),
    [
        (((1, 0),), ((1, 0),), 4, "COMPATIBLE", ()),
        ((), ((1, 2), (-2, 1), (1, 0)), 1, "COMPATIBLE", ()),
        ((), ((3, 0),), -1, "INCOMPATIBLE", ((-3, 0),)),
    ],
)
def test_profile_from_interval_pieces(
    left_terms: tuple[tuple[int, int], ...],
    right_terms: tuple[tuple[int, int], ...],
    order: int,
    status: str,
    difference: tuple[tuple[int, int], ...],
) -> None:
    closure, pieces = _two_interval_fixture(left_terms, right_terms)
    result = piecewise_polynomial_continuity_profile(closure, pieces, 4)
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


def test_result_model_rejects_inconsistent_fields() -> None:
    closure, pieces = _two_interval_fixture(((1, 0),), ((1, 0),))
    result = piecewise_polynomial_continuity_profile(closure, pieces, 4)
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
    closure, pieces = _two_interval_fixture(((1, 0),), ((1, 0),))
    nonpure = closure.model_copy(
        update={
            "maximal_cells": (
                closure.maximal_cells[0].model_copy(update={"dimension": 2}),
                closure.maximal_cells[1],
            )
        }
    )
    with pytest.raises(OperationDomainValidationError) as rejected:
        piecewise_polynomial_continuity_profile(nonpure, pieces, 4)
    assert rejected.value.errors()[0]["type"] == "polytopal_complex.smoothness_purity"


@pytest.mark.parametrize("bad_smoothness", [True, False, 1.0, "2", None])
def test_invalid_max_smoothness_type_is_rejected(bad_smoothness: Any) -> None:
    closure, pieces = _two_interval_fixture(((1, 0),), ((1, 0),))
    with pytest.raises(OperationDomainValidationError) as rejected:
        piecewise_polynomial_continuity_profile(closure, pieces, bad_smoothness)
    assert (
        rejected.value.errors()[0]["type"]
        == "polytopal_complex.continuity_max_smoothness_type"
    )


@pytest.mark.parametrize("bad_smoothness", [-1, 5])
def test_out_of_range_max_smoothness_is_rejected(bad_smoothness: int) -> None:
    closure, pieces = _two_interval_fixture(((1, 0),), ((1, 0),))
    with pytest.raises(OperationDomainValidationError) as rejected:
        piecewise_polynomial_continuity_profile(closure, pieces, bad_smoothness)
    assert (
        rejected.value.errors()[0]["type"]
        == "polytopal_complex.continuity_max_smoothness_range"
    )


def test_invalid_native_complex_and_pieces_are_rejected() -> None:
    closure, pieces = _two_interval_fixture(((1, 0),), ((1, 0),))
    bad_complex: Any = "not-a-complex"
    with pytest.raises(OperationDomainValidationError) as rejected_type:
        piecewise_polynomial_continuity_profile(bad_complex, pieces, 4)
    assert rejected_type.value.errors()[0]["type"] == "polytopal_complex.complex_type"

    malformed = PolytopalComplexClosureResult.model_construct(
        space=closure.space,
        dimension=1,
        faces=(),
        maximal_cells=closure.maximal_cells,
    )
    with pytest.raises(OperationDomainValidationError) as rejected_malformed:
        piecewise_polynomial_continuity_profile(malformed, pieces, 4)
    assert (
        rejected_malformed.value.errors()[0]["type"]
        == "polytopal_complex.complex_malformed"
    )

    bad_pieces: Any = list(pieces)
    with pytest.raises(OperationDomainValidationError) as rejected_pieces_type:
        piecewise_polynomial_continuity_profile(closure, bad_pieces, 4)
    assert (
        rejected_pieces_type.value.errors()[0]["type"] == "polytopal_complex.piece_type"
    )

    with pytest.raises(OperationDomainValidationError) as rejected_missing_piece:
        piecewise_polynomial_continuity_profile(closure, pieces[:1], 4)
    assert (
        rejected_missing_piece.value.errors()[0]["type"]
        == "polytopal_complex.piece_axis"
    )


def test_expired_request_deadline_stops_computation() -> None:
    closure, pieces = _two_interval_fixture((), ((1, 2), (-2, 1), (1, 0)))
    now = time.monotonic()
    with (
        request_execution(now, outer_deadline=now - 1),
        pytest.raises(OperationExecutionTimeoutError),
    ):
        piecewise_polynomial_continuity_profile(closure, pieces, 4)


@pytest.mark.parametrize(
    "phase",
    [
        "shared-face reduction",
        "facet smoothness profile",
    ],
)
def test_mid_computation_deadline_stops_in_loop_phases(
    monkeypatch: pytest.MonkeyPatch, phase: str
) -> None:
    closure, pieces = _two_interval_fixture((), ((1, 2), (-2, 1), (1, 0)))
    observed = 0

    def expire_on_phase(stage: str) -> None:
        nonlocal observed
        if phase in stage:
            observed += 1
            bind_request_deadline(time.monotonic() - 1)
        request_checkpoint(stage)

    monkeypatch.setattr(spline_kernel, "request_checkpoint", expire_on_phase)
    with (
        request_execution(time.monotonic()),
        pytest.raises(OperationExecutionTimeoutError),
    ):
        piecewise_polynomial_continuity_profile(closure, pieces, 4)
    assert observed == 1
