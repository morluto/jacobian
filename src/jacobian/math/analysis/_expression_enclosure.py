"""Contracts for bounded pointwise interval-expression enclosures."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Self

from pydantic import Field, StrictInt, model_validator

from jacobian._exact import CanonicalRational
from jacobian._models import StrictModel, canonicalize_json_containers
from jacobian.math.analysis._arb import validate_ball_outcome
from jacobian.math.analysis._models import (
    ExactDyadic,
    IntervalExpressionNode,
    _bound_raw_expression,
    _bound_raw_rational,
)


class IntervalExpressionEnclosureRequest(StrictModel):
    """Evaluate a bounded expression at one exact rational argument using Arb."""

    expression: IntervalExpressionNode
    argument: CanonicalRational
    precision_bits: StrictInt = Field(default=128, ge=32, le=4096)

    @model_validator(mode="before")
    @classmethod
    def bound_raw_tree(cls, value: object) -> object:
        value = canonicalize_json_containers(value)
        if isinstance(value, Mapping):
            _bound_raw_expression(value.get("expression"))
            _bound_raw_rational(value.get("argument"), "interval-enclosure argument")
        return value


class IntervalExpressionEnclosureResult(StrictModel):
    status: Literal[
        "ENCLOSED",
        "DOMAIN_ERROR",
        "PRECISION_INSUFFICIENT",
        "NONFINITE",
    ]
    precision_bits: StrictInt = Field(ge=32, le=4096)
    lower: ExactDyadic | None = None
    upper: ExactDyadic | None = None
    relative_accuracy_bits: StrictInt | None = None
    exact: bool = False
    detail: str = Field(min_length=1, max_length=1024)

    @model_validator(mode="after")
    def bind_enclosure_to_status(self) -> Self:
        validate_ball_outcome(
            self.status == "ENCLOSED",
            self.lower,
            self.upper,
            self.exact,
            self.relative_accuracy_bits,
        )
        return self


__all__ = [
    "IntervalExpressionEnclosureRequest",
    "IntervalExpressionEnclosureResult",
]
