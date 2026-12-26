"""Canonical exact rational interval and box values."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.math.analysis.intervals import ClosedRationalInterval, RationalBox


def _q(numerator: int, denominator: int = 1) -> CanonicalRational:
    return CanonicalRational.from_integer_ratio(numerator, denominator)


def test_zero_dimensional_box_round_trips_with_its_parent_and_axis() -> None:
    box = RationalBox(variables=(), intervals=())

    assert RationalBox.model_validate_json(box.model_dump_json(), strict=True) == box
    assert box.domain == "QQ"
    assert box.variables == ()


def test_box_preserves_ordered_axes_and_zero_width_coordinates() -> None:
    point = ClosedRationalInterval(lower=_q(2, 3), upper=_q(2, 3))
    span = ClosedRationalInterval(lower=_q(-1), upper=_q(4))
    box = RationalBox(variables=("y", "x"), intervals=(point, span))

    assert box.variables == ("y", "x")
    assert box.intervals == (point, span)


@pytest.mark.parametrize(
    ("variables", "bounds", "error_type"),
    [
        (("x", "x"), ((0, 1), (0, 1)), "interval.duplicate_variable"),
        (("x",), (), "interval.axis_length"),
        (("x",), ((2, 1),), "interval.endpoint_order"),
    ],
)
def test_box_rejects_noncanonical_axes_and_intervals(
    variables: tuple[str, ...], bounds: tuple[tuple[int, int], ...], error_type: str
) -> None:
    payload = {
        "variables": variables,
        "intervals": [
            {
                "lower": _q(lo).model_dump(mode="json"),
                "upper": _q(hi).model_dump(mode="json"),
            }
            for lo, hi in bounds
        ],
    }
    with pytest.raises(ValidationError) as error:
        RationalBox.model_validate_json(json.dumps(payload))
    assert error.value.errors()[0]["type"] == error_type
