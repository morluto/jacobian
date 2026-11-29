"""Typed wire contracts for convex analysis operations."""

from __future__ import annotations

from typing import Self

from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError

from jacobian._exact import CanonicalRational
from jacobian._models import StrictModel

MAX_DIMENSION = 100
MAX_PIECES = 10_000
MAX_PIECE_ID_LENGTH = 64
_MAX_CONVEX_WORK_CELLS = 1_000_000
# The operation retains the complete source function and point and, for
# evaluation, one exact value per piece. This decimal-digit accounting unit
# prevents a small cell count from hiding an enormous retained result.
MAX_CONVEX_OUTPUT_DIGITS = 16_000_000


def _validation_error(reason: str, message: str) -> PydanticCustomError:
    """Build a stable validation error owned by convex-analysis contracts."""

    return PydanticCustomError(f"convex_analysis.{reason}", message)


class AffinePiece(StrictModel):
    """One affine piece: f(x) = <a, x> + b."""

    piece_id: str = Field(min_length=1, max_length=MAX_PIECE_ID_LENGTH)
    coefficients: tuple[CanonicalRational, ...] = Field(
        min_length=1, max_length=MAX_DIMENSION
    )
    intercept: CanonicalRational


class MaxAffineFunction(StrictModel):
    """A max-affine function f(x) = max_i { <a_i, x> + b_i }."""

    pieces: tuple[AffinePiece, ...] = Field(min_length=1, max_length=MAX_PIECES)

    @model_validator(mode="after")
    def require_uniform_dimension(self) -> Self:
        dim = len(self.pieces[0].coefficients)
        for p in self.pieces[1:]:
            if len(p.coefficients) != dim:
                raise _validation_error(
                    "piece_dimension_mismatch",
                    "all pieces must have the same dimension",
                )
        ids = [p.piece_id for p in self.pieces]
        if len(ids) != len(set(ids)):
            raise _validation_error("duplicate_piece_id", "piece IDs must be unique")
        work_cells = len(self.pieces) * dim
        if work_cells > _MAX_CONVEX_WORK_CELLS:
            raise _validation_error(
                "work_bound_exceeded",
                f"max-affine work p·d={work_cells} exceeds the "
                f"{_MAX_CONVEX_WORK_CELLS}-cell result-sensitive bound; "
                "partition the function and compose",
            )
        return self


class RationalPoint(StrictModel):
    """A rational point in the affine function's domain."""

    coordinates: tuple[CanonicalRational, ...] = Field(
        min_length=1, max_length=MAX_DIMENSION
    )


class MaxAffineEvalRequest(StrictModel):
    """Evaluate a max-affine function at a point.

    Native execution derives product, sum, and retained-result height before
    constructing any exact affine values.
    """

    function: MaxAffineFunction
    point: RationalPoint


class MaxAffineEvalResult(StrictModel):
    """Result of max-affine evaluation: value and active pieces."""

    function: MaxAffineFunction
    point: RationalPoint
    value: CanonicalRational
    active_pieces: tuple[str, ...]
    all_values: tuple[tuple[str, CanonicalRational], ...] = ()


class MaxAffineSubdifferentialRequest(StrictModel):
    """Compute the subdifferential at a point.

    The active-piece scan still evaluates every affine piece, so it shares the
    exact derived-height admission of evaluation.
    """

    function: MaxAffineFunction
    point: RationalPoint


class MaxAffineSubdifferentialResult(StrictModel):
    """Subdifferential: set of active gradients (one per active piece)."""

    function: MaxAffineFunction
    point: RationalPoint
    active_gradients: tuple[tuple[CanonicalRational, ...], ...]


__all__ = [
    "MAX_CONVEX_OUTPUT_DIGITS",
    "AffinePiece",
    "MaxAffineEvalRequest",
    "MaxAffineEvalResult",
    "MaxAffineFunction",
    "MaxAffineSubdifferentialRequest",
    "MaxAffineSubdifferentialResult",
    "RationalPoint",
]
