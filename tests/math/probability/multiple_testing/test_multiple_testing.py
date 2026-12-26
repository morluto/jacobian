"""Exact step-up decisions and false discovery proportions."""

from fractions import Fraction

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.math.probability.multiple_testing._models import (
    BHStepUpRequest,
    FDPRequest,
    HypothesisSpec,
)
from jacobian.math.probability.multiple_testing.operations import (
    bh_step_up,
    false_discovery_proportion,
)


def _percent(value: int) -> CanonicalRational:
    return CanonicalRational.from_fraction(Fraction(value, 100))


@pytest.mark.parametrize(
    ("values", "level", "expected", "cutoff"),
    [
        ((1, 4, 3), 5, ("a", "b", "c"), 4),
        ((8, 1, 9), 5, ("a",), 1),
        # Rank one fails but the tied pair qualifies exactly at rank two.
        ((4, 9, 4), 6, ("b", "c"), 4),
        ((3, 5, 7), 6, (), 0),
    ],
)
def test_step_up(
    values: tuple[int, ...], level: int, expected: tuple[str, ...], cutoff: int
) -> None:
    req = BHStepUpRequest(
        hypotheses=tuple(
            HypothesisSpec(hypothesis_id=name, p_value=_percent(value))
            for name, value in zip("cab", values, strict=True)
        ),
        level=_percent(level),
    )
    result = bh_step_up(req.hypotheses, req.level)
    assert result.hypotheses == req.hypotheses and result.level == req.level
    assert result.critical_index == len(expected)
    assert result.rejected == expected
    assert result.cutoff_threshold == _percent(cutoff)


def test_fdp_uses_distinct_hypotheses() -> None:
    req = FDPRequest(rejected_ids=("h2", "h1", "h2"), true_null_ids=("h2", "h3"))
    result = false_discovery_proportion(req.rejected_ids, req.true_null_ids)
    assert result.rejected_ids == ("h1", "h2")
    assert result.true_null_ids == req.true_null_ids
    assert (result.false_discoveries, result.total_rejections) == (1, 2)
    assert result.fdp == _percent(50)


def test_no_rejections() -> None:
    req = FDPRequest(true_null_ids=("h1",))
    result = false_discovery_proportion(req.rejected_ids, req.true_null_ids)
    assert (result.false_discoveries, result.total_rejections) == (0, 0)
    assert result.fdp == _percent(0)


def test_rejects_out_of_range_p_value_and_level() -> None:
    with pytest.raises(ValidationError) as p_value_error:
        HypothesisSpec(hypothesis_id="h1", p_value=_percent(-100))
    assert (
        p_value_error.value.errors()[0]["type"]
        == "multiple_testing.p_value_out_of_range"
    )
    with pytest.raises(ValidationError) as level_error:
        BHStepUpRequest(
            hypotheses=(HypothesisSpec(hypothesis_id="h1", p_value=_percent(50)),),
            level=_percent(200),
        )
    assert (
        level_error.value.errors()[0]["type"] == "multiple_testing.level_out_of_range"
    )
