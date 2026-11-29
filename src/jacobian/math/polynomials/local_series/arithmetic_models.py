"""Wire contracts for bounded Laurent arithmetic."""

from __future__ import annotations

from itertools import pairwise
from typing import Annotated, Literal, Self

from pydantic import Field, StrictInt, model_validator

from jacobian._exact import CanonicalRational
from jacobian._models import StrictModel
from jacobian.math.polynomials.local_series.puiseux_values import (
    TruncatedPuiseuxWindow,
)
from jacobian.math.polynomials.local_series.values import (
    MAX_LOCAL_SERIES_EXPONENT,
    MAX_LOCAL_SERIES_POWER_EXPONENT,
    MAX_LOCAL_SERIES_TERMS,
    TruncatedLaurentWindow,
    _validation_error,
)
from jacobian.math.polynomials.series._models import TruncatedSeries
from jacobian.math.polynomials.values import RationalFunction


class RationalFunctionExpansionRequest(StrictModel):
    """Expand one univariate QQ rational function at a finite rational point."""

    function: RationalFunction
    center: CanonicalRational
    precision: StrictInt = Field(
        ge=1,
        le=MAX_LOCAL_SERIES_TERMS,
        description="Exclusive exponent cutoff in t = x - center.",
    )


class RationalFunctionInfinityExpansionRequest(StrictModel):
    """Expand one univariate QQ rational function at infinity using t = 1/x."""

    function: RationalFunction
    precision: StrictInt = Field(
        ge=1,
        le=MAX_LOCAL_SERIES_TERMS,
        description="Exclusive exponent cutoff in the reciprocal parameter t = 1/x.",
    )


class RationalFunctionExpansionResult(StrictModel):
    """Exact rational-function expansion with local orders and residual cutoff."""

    function: RationalFunction
    series: TruncatedLaurentWindow
    numerator_order: StrictInt | None
    denominator_order: StrictInt
    valuation: StrictInt | None
    pole_order: StrictInt = Field(ge=0)
    zero_order: StrictInt = Field(ge=0)
    normalized_unit_quotient: TruncatedLaurentWindow | None
    product_residual_precision: StrictInt = Field(
        description="Q times the returned prefix minus P vanishes below this exponent."
    )


class LaurentToPowerSeriesResult(StrictModel):
    """A power-series conversion or its exact negative-exponent obstruction."""

    status: Literal["CONVERTED", "HAS_NEGATIVE_EXPONENTS"]
    source: TruncatedLaurentWindow
    result: TruncatedSeries | None = None
    first_negative_exponent: StrictInt | None = None

    @model_validator(mode="after")
    def require_status_payload(self) -> Self:
        source = self.source
        if source.place != "FINITE" or source.center.num != 0:
            raise _validation_error(
                "power_series_parent",
                "conversion requires the finite center zero parent",
            )

        pole = source.first_negative_exponent()
        if self.status == "HAS_NEGATIVE_EXPONENTS":
            if (
                pole is None
                or self.first_negative_exponent != pole
                or self.result is not None
            ):
                raise _validation_error(
                    "power_series_obstruction",
                    "the obstruction must be the first nonzero negative term of the source",
                )
            return self

        result = self.result
        if (
            pole is not None
            or self.first_negative_exponent is not None
            or result is None
        ):
            raise _validation_error(
                "power_series_projection",
                "conversion requires a regular prefix and a power series",
            )
        if (
            result.variable != source.variable
            or result.truncation_order != source.precision
        ):
            raise _validation_error(
                "power_series_projection",
                "the power series must retain the source variable and precision",
            )
        for exponent, coefficient in enumerate(result.coefficients):
            if exponent < source.valuation_lower:
                agrees = coefficient.num == 0
            else:
                agrees = (
                    coefficient
                    == source.coefficients[exponent - source.valuation_lower]
                )
            if not agrees:
                raise _validation_error(
                    "power_series_projection",
                    "power-series coefficients must match the nonnegative Laurent prefix",
                )
        return self


class LaurentBinaryRequest(StrictModel):
    left: TruncatedLaurentWindow
    right: TruncatedLaurentWindow


class PuiseuxBinaryRequest(StrictModel):
    left: TruncatedPuiseuxWindow
    right: TruncatedPuiseuxWindow


class PuiseuxUnaryRequest(StrictModel):
    series: TruncatedPuiseuxWindow


class PuiseuxResidueResult(StrictModel):
    """Exact residue of a Puiseux prefix whose window contains exponent -1."""

    series: TruncatedPuiseuxWindow
    residue: CanonicalRational


class LaurentMultiplyRequest(LaurentBinaryRequest):
    output_precision: StrictInt = Field(description="Exclusive output exponent.")


class LaurentUnaryRequest(StrictModel):
    series: TruncatedLaurentWindow


class LaurentPowerRequest(LaurentUnaryRequest):
    exponent: StrictInt = Field(
        ge=-MAX_LOCAL_SERIES_POWER_EXPONENT,
        le=MAX_LOCAL_SERIES_POWER_EXPONENT,
    )
    output_precision: StrictInt | None = Field(
        default=None,
        ge=-MAX_LOCAL_SERIES_EXPONENT,
        le=MAX_LOCAL_SERIES_EXPONENT,
    )


class LaurentTruncateRequest(LaurentUnaryRequest):
    valuation_lower: StrictInt
    precision: StrictInt


class LaurentShiftRequest(LaurentUnaryRequest):
    shift: StrictInt


class LaurentScaleRequest(LaurentUnaryRequest):
    scale: CanonicalRational


class LaurentRamifyRequest(LaurentUnaryRequest):
    ramification: StrictInt = Field(ge=1, le=256)


class LaurentIntegralResult(StrictModel):
    source: TruncatedLaurentWindow
    laurent_part: TruncatedLaurentWindow
    log_coefficient: CanonicalRational


class LaurentDeramifyResult(StrictModel):
    status: Literal["IN_IMAGE_OF_RAMIFICATION", "NOT_IN_IMAGE_OF_RAMIFICATION"]
    result: TruncatedLaurentWindow | None = None
    offending_exponents: tuple[
        Annotated[
            StrictInt,
            Field(ge=-MAX_LOCAL_SERIES_EXPONENT, lt=MAX_LOCAL_SERIES_EXPONENT),
        ],
        ...,
    ] = Field(default=(), max_length=MAX_LOCAL_SERIES_TERMS)

    @model_validator(mode="after")
    def require_status_payload(self) -> Self:
        if self.status == "IN_IMAGE_OF_RAMIFICATION":
            if self.result is None or self.offending_exponents:
                raise ValueError(
                    "an in-image ramification result requires a result and no offending exponents"
                )
        elif self.result is not None or not self.offending_exponents:
            raise ValueError(
                "a non-image ramification result requires offending exponents and no result"
            )
        elif 0 in self.offending_exponents or any(
            left >= right for left, right in pairwise(self.offending_exponents)
        ):
            raise _validation_error(
                "ramification_obstructions",
                "offending exponents must be nonzero and strictly increasing",
            )
        return self


class LaurentResidueResult(StrictModel):
    series: TruncatedLaurentWindow
    residue: CanonicalRational


class LaurentPrincipalPartResult(StrictModel):
    series: TruncatedLaurentWindow
    principal_part: TruncatedLaurentWindow
    regular_part: TruncatedLaurentWindow

    @model_validator(mode="after")
    def require_disjoint_split(self) -> Self:
        boundary = max(self.series.valuation_lower, min(self.series.precision, 0))
        if (
            self.principal_part.valuation_lower != self.series.valuation_lower
            or self.principal_part.precision != boundary
            or self.regular_part.valuation_lower != boundary
            or self.regular_part.precision != self.series.precision
        ):
            raise ValueError(
                "principal and regular parts must be a disjoint source split"
            )
        return self


class LaurentPowerResult(StrictModel):
    source: TruncatedLaurentWindow
    exponent: StrictInt
    result: TruncatedLaurentWindow


__all__ = [
    "LaurentBinaryRequest",
    "LaurentDeramifyResult",
    "LaurentIntegralResult",
    "LaurentMultiplyRequest",
    "LaurentPowerRequest",
    "LaurentPowerResult",
    "LaurentPrincipalPartResult",
    "LaurentRamifyRequest",
    "LaurentResidueResult",
    "LaurentScaleRequest",
    "LaurentShiftRequest",
    "LaurentToPowerSeriesResult",
    "LaurentTruncateRequest",
    "LaurentUnaryRequest",
    "PuiseuxBinaryRequest",
    "PuiseuxResidueResult",
    "PuiseuxUnaryRequest",
    "RationalFunctionExpansionRequest",
    "RationalFunctionExpansionResult",
    "RationalFunctionInfinityExpansionRequest",
]
