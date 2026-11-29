"""Typed wire contracts for exact bounded symbolic dynamics operations."""

from __future__ import annotations

from fractions import Fraction
from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError

from jacobian._exact import ExactInteger
from jacobian._models import StrictModel
from jacobian.math.dynamics.symbolic._bounds import MAX_PERIODIC_PROFILE_DIGITS
from jacobian.math.dynamics.symbolic.values import (
    MAX_FORBIDDEN_BLOCK_LENGTH,
    MAX_PERIOD,
    AdjacencyShift,
    BlockPresentation,
    ForbiddenBlockShift,
)
from jacobian.math.polynomials.values import RationalFunction, RationalPolynomial


def _validation_error(reason: str, message: str) -> PydanticCustomError:
    return PydanticCustomError(f"symbolic_dynamics.{reason}", message)


class FiniteTypeShiftRequest(StrictModel):
    shift: ForbiddenBlockShift


class FiniteTypeShiftResult(FiniteTypeShiftRequest):
    presentation: BlockPresentation
    normalized_forbidden_blocks: tuple[tuple[str, ...], ...]


class BlockLanguageRequest(StrictModel):
    shift: ForbiddenBlockShift
    block_length: int = Field(ge=0, le=MAX_FORBIDDEN_BLOCK_LENGTH)


class BlockLanguageResult(BlockLanguageRequest):
    allowed_blocks: tuple[tuple[str, ...], ...]
    count: int = Field(ge=0)
    scope: Literal["ALL_OCCURRING_BLOCKS_OF_REQUESTED_LENGTH"] = (
        "ALL_OCCURRING_BLOCKS_OF_REQUESTED_LENGTH"
    )

    @model_validator(mode="after")
    def require_language_count(self) -> Self:
        if self.count != len(self.allowed_blocks):
            raise _validation_error(
                "block_language_count", "block-language count must match its rows"
            )
        return self


class PeriodicPointProfileRequest(StrictModel):
    shift: AdjacencyShift
    max_period: int = Field(ge=1, le=MAX_PERIOD)


class PeriodicPointProfileResult(PeriodicPointProfileRequest):
    periods: tuple[int, ...]
    fixed_point_counts: tuple[ExactInteger, ...]
    least_period_point_counts: tuple[ExactInteger, ...]
    primitive_orbit_counts: tuple[ExactInteger, ...]
    complete_through_period: int = Field(ge=1, le=MAX_PERIOD)

    @model_validator(mode="after")
    def require_profile_shape(self) -> Self:
        if (
            self.periods != tuple(range(1, self.max_period + 1))
            or len(self.fixed_point_counts) != self.max_period
            or len(self.least_period_point_counts) != self.max_period
            or len(self.primitive_orbit_counts) != self.max_period
            or self.complete_through_period != self.max_period
        ):
            raise _validation_error(
                "periodic_point_profile_shape",
                "periodic-point profile must cover the requested period range",
            )
        fixed = self.fixed_point_counts
        least = self.least_period_point_counts
        orbits = self.primitive_orbit_counts
        max_bits = max(
            count.bit_length() for counts in (fixed, least, orbits) for count in counts
        )
        if self.max_period * max_bits > 4 * MAX_PERIODIC_PROFILE_DIGITS:
            raise _validation_error(
                "periodic_point_profile_size",
                "periodic counts exceed the admitted size",
            )
        trace = sum(row[i] for i, row in enumerate(self.shift.matrix))
        if fixed[0] != trace or any(
            count < 0 or count != period * orbit
            for period, (count, orbit) in enumerate(zip(least, orbits, strict=True), 1)
        ):
            raise _validation_error(
                "periodic_orbits",
                "least-period points must partition into primitive orbits and period one must match the trace",
            )
        recovered = list(least)
        for period, count in enumerate(least, 1):
            if count:
                for multiple in range(2 * period, self.max_period + 1, period):
                    recovered[multiple - 1] += count
        if any(
            total != claimed for total, claimed in zip(recovered, fixed, strict=True)
        ):
            raise _validation_error(
                "periodic_divisors",
                "fixed points must be the sum of least-period points at divisor periods",
            )
        return self


class HigherBlockRequest(StrictModel):
    shift: ForbiddenBlockShift
    block_length: int = Field(ge=1, le=MAX_FORBIDDEN_BLOCK_LENGTH)


class HigherBlockResult(HigherBlockRequest):
    presentation: BlockPresentation


class ArtinMazurZetaRequest(StrictModel):
    """Request the exact Artin--Mazur zeta function of one edge shift."""

    shift: AdjacencyShift


class ArtinMazurZetaResult(ArtinMazurZetaRequest):
    determinant_polynomial: RationalPolynomial
    zeta_function: RationalFunction
    convention: Literal["EDGE_SHIFT_ARTIN_MAZUR_ZETA"] = "EDGE_SHIFT_ARTIN_MAZUR_ZETA"

    @model_validator(mode="after")
    def require_determinant_reciprocal(self) -> Self:
        det = self.determinant_polynomial
        zeta = self.zeta_function
        if det.variables != ("t",) or zeta.variables != ("t",):
            raise _validation_error(
                "zeta_axis", "the determinant and zeta function must use the t axis"
            )
        terms = det.polynomial.terms
        size = len(self.shift.matrix)
        if not terms or terms[0].exponents[0] > size:
            raise _validation_error(
                "determinant_degree",
                "the nonzero determinant has degree at most the number of states",
            )
        trace = sum(row[i] for i, row in enumerate(self.shift.matrix))
        scale = size * max((max(row) for row in self.shift.matrix), default=0)
        coefficients = {term.exponents[0]: term.coefficient.num for term in terms}
        if (
            coefficients.get(0) != 1
            or coefficients.get(1, 0) != -trace
            or any(
                term.coefficient.den != 1
                or abs(term.coefficient.num) > scale ** term.exponents[0]
                for term in terms
            )
        ):
            raise _validation_error(
                "determinant_coefficients",
                "determinant coefficients must satisfy the constant, trace and principal-minor bounds",
            )
        leading = terms[0].coefficient.num
        numerator = zeta.numerator.terms
        denominator = zeta.denominator.terms
        if (
            len(numerator) != 1
            or numerator[0].exponents != (0,)
            or numerator[0].coefficient.as_fraction() != Fraction(1, leading)
            or len(terms) != len(denominator)
            or any(
                left.exponents != right.exponents
                or right.coefficient.as_fraction()
                != Fraction(left.coefficient.num, leading)
                for left, right in zip(terms, denominator, strict=True)
            )
        ):
            raise _validation_error(
                "zeta_reciprocal",
                "the zeta function must be the normalized reciprocal of the determinant",
            )
        return self


def _from_kernel_finite_type_shift(
    request: FiniteTypeShiftRequest,
    presentation: BlockPresentation,
    normalized_forbidden_blocks: tuple[tuple[str, ...], ...],
) -> FiniteTypeShiftResult:
    """Construct a presentation result from its trusted owner kernel."""

    return FiniteTypeShiftResult.model_construct(
        shift=request.shift,
        presentation=presentation,
        normalized_forbidden_blocks=normalized_forbidden_blocks,
    )


def _from_kernel_block_language(
    request: BlockLanguageRequest, allowed_blocks: tuple[tuple[str, ...], ...]
) -> BlockLanguageResult:
    """Construct an enumerated language result from its trusted owner kernel."""

    return BlockLanguageResult(
        **request.model_dump(), allowed_blocks=allowed_blocks, count=len(allowed_blocks)
    )


def _from_kernel_periodic_point_profile(
    request: PeriodicPointProfileRequest,
    fixed: tuple[int, ...],
    exact: tuple[int, ...],
    orbits: tuple[int, ...],
) -> PeriodicPointProfileResult:
    """Construct a periodic profile from the trusted trace-and-inversion pass."""

    return PeriodicPointProfileResult.model_construct(
        shift=request.shift,
        max_period=request.max_period,
        periods=tuple(range(1, request.max_period + 1)),
        fixed_point_counts=fixed,
        least_period_point_counts=exact,
        primitive_orbit_counts=orbits,
        complete_through_period=request.max_period,
    )


def _from_kernel_higher_block(
    request: HigherBlockRequest, presentation: BlockPresentation
) -> HigherBlockResult:
    """Construct a higher-block result from the trusted overlap kernel."""

    return HigherBlockResult(**request.model_dump(), presentation=presentation)


__all__ = [
    "ArtinMazurZetaRequest",
    "ArtinMazurZetaResult",
    "BlockLanguageRequest",
    "BlockLanguageResult",
    "FiniteTypeShiftRequest",
    "FiniteTypeShiftResult",
    "HigherBlockRequest",
    "HigherBlockResult",
    "PeriodicPointProfileRequest",
    "PeriodicPointProfileResult",
]
