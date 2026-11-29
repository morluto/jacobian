"""Typed wire contracts for projective coordinate operations."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError

from jacobian._exact import CanonicalRational
from jacobian._models import StrictModel


def _validation_error(reason: str, message: str) -> PydanticCustomError:
    """Build a stable error owned by the geometry contracts."""

    return PydanticCustomError(f"geometry.{reason}", message)


MAX_DIM = 16


class RationalProjectivePoint(StrictModel):
    """A projective point [x0 : x1 : ... : xn] over the rationals."""

    coordinates: tuple[CanonicalRational, ...] = Field(
        min_length=1, max_length=MAX_DIM + 1
    )


class RationalPointConstructRequest(StrictModel):
    coordinates: tuple[CanonicalRational, ...] = Field(
        min_length=1,
        max_length=MAX_DIM + 1,
        description="Homogeneous coordinates with representable reduced normalization ratios.",
    )


class StandardChartRequest(StrictModel):
    point: RationalProjectivePoint
    chart_index: int = Field(ge=0)


class ChartTransitionRequest(StrictModel):
    point: RationalProjectivePoint
    chart_i: int = Field(ge=0)
    chart_j: int = Field(ge=0)


# Results


class RationalPointConstructResult(StrictModel):
    point: RationalProjectivePoint
    scale: CanonicalRational

    @model_validator(mode="after")
    def require_normalization(self) -> Self:
        first = next((c for c in self.point.coordinates if c.num), None)
        if self.scale.num == 0 or first is None or first.num != first.den:
            raise _validation_error(
                "invalid_normalization",
                "scale must be nonzero and the first nonzero coordinate must be one",
            )
        return self


class StandardChartResult(StrictModel):
    affine_point: tuple[CanonicalRational, ...] = Field(max_length=MAX_DIM)
    chart_index: int = Field(ge=0)

    @model_validator(mode="after")
    def require_chart_axis(self) -> Self:
        if self.chart_index > len(self.affine_point):
            raise _validation_error(
                "invalid_chart_axis", "chart index exceeds the projective dimension"
            )
        return self


class ChartTransitionResult(StrictModel):
    status: Literal["DEFINED", "OUTSIDE_TARGET_CHART"]
    transition: tuple[CanonicalRational, ...] | None
    chart_i: int = Field(ge=0)
    chart_j: int = Field(ge=0)
    projective_dimension: int = Field(ge=0, le=MAX_DIM)

    @model_validator(mode="after")
    def require_status_consistency(self) -> Self:
        if (self.status == "DEFINED") != (self.transition is not None):
            raise _validation_error(
                "defined_carry_target_chart_coordinates_outside",
                "DEFINED must carry target-chart coordinates and "
                "OUTSIDE_TARGET_CHART must not",
            )
        if (
            self.chart_i > self.projective_dimension
            or self.chart_j > self.projective_dimension
        ):
            raise _validation_error(
                "chart_axes_belong_projective_point",
                "chart axes must belong to the projective point",
            )
        if (
            self.transition is not None
            and len(self.transition) != self.projective_dimension
        ):
            raise _validation_error(
                "defined_transition_contain_every_target_chart",
                "defined transition must contain every target-chart coordinate",
            )
        if self.transition is None:
            if self.chart_i == self.chart_j:
                raise _validation_error(
                    "outside_source_chart",
                    "a point in its source chart cannot be outside the same chart",
                )
        elif self.chart_i != self.chart_j:
            source_axis = self.chart_i - int(self.chart_i > self.chart_j)
            if self.transition[source_axis].num == 0:
                raise _validation_error(
                    "source_chart_coordinate_zero",
                    "the source coordinate must remain nonzero in the target chart",
                )
        return self
