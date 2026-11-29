"""Domain-owned convex analysis operations."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from fractions import Fraction
from math import gcd
from typing import NamedTuple

from jacobian._exact import MAX_CANONICAL_RATIONAL_DIGITS, CanonicalRational
from jacobian.canonical import decimal_digit_width
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.analysis.convex._models import (
    MAX_CONVEX_OUTPUT_DIGITS,
    MAX_DIMENSION,
    MAX_PIECE_ID_LENGTH,
    MAX_PIECES,
    AffinePiece,
    MaxAffineEvalResult,
    MaxAffineFunction,
    MaxAffineSubdifferentialResult,
    RationalPoint,
)

_SCALAR_LIMIT = 10**MAX_CANONICAL_RATIONAL_DIGITS


def _invalid_source() -> OperationDomainValidationError:
    return OperationDomainValidationError(
        location=("function", "point"),
        code="convex_analysis.invalid_source",
        message="expected a bounded canonical max-affine function and rational point",
    )


def _rational_height(value: object) -> tuple[int, int]:
    if (
        type(value) is not CanonicalRational
        or type(getattr(value, "num", None)) is not int
        or type(getattr(value, "den", None)) is not int
        or not -_SCALAR_LIMIT < value.num < _SCALAR_LIMIT
        or not 0 < value.den < _SCALAR_LIMIT
        or gcd(value.num, value.den) != 1
    ):
        raise _invalid_source()
    return decimal_digit_width(value.num), decimal_digit_width(value.den)


def _product_width(a: int, b: int, a_digits: int, b_digits: int) -> int:
    if abs(a) == 1:
        return b_digits
    if abs(b) == 1:
        return a_digits
    return a_digits + b_digits


def _require_output_budget(digits: int) -> None:
    if digits > MAX_CONVEX_OUTPUT_DIGITS:
        raise OperationResourceAdmissionError(
            location=("function", "pieces"),
            code="convex_analysis.output_height_exceeded",
            message=(
                "max-affine retained source and result digits exceed the exact "
                f"output budget of {MAX_CONVEX_OUTPUT_DIGITS:,} digits"
            ),
        )


class _OutputBounds(NamedTuple):
    source: int
    ledger: int
    gradient_digits: dict[str, int]


def _output_bounds(function: MaxAffineFunction, point: RationalPoint) -> _OutputBounds:
    """Bound exact intermediates and both retained result shapes before expansion."""
    if (
        type(function) is not MaxAffineFunction
        or type(getattr(function, "pieces", None)) is not tuple
        or not 1 <= len(function.pieces) <= MAX_PIECES
        or type(point) is not RationalPoint
        or type(getattr(point, "coordinates", None)) is not tuple
        or not 1 <= len(point.coordinates) <= MAX_DIMENSION
    ):
        raise _invalid_source()

    coord_heights = tuple(_rational_height(value) for value in point.coordinates)
    source_digits = sum(map(sum, coord_heights))
    ledger_digits = 0
    gradient_digits: dict[str, int] = {}
    for piece in function.pieces:
        if (
            type(piece) is not AffinePiece
            or type(getattr(piece, "piece_id", None)) is not str
            or not 1 <= len(piece.piece_id) <= MAX_PIECE_ID_LENGTH
            or piece.piece_id in gradient_digits
            or type(getattr(piece, "coefficients", None)) is not tuple
        ):
            raise _invalid_source()
        if len(piece.coefficients) != len(point.coordinates):
            raise OperationDomainValidationError(
                location=("point",),
                code="convex_analysis.point_dimension_mismatch",
                message="point dimension must match function dimension",
            )
        coefficient_digits = 0
        current = _rational_height(getattr(piece, "intercept", None))
        source_digits += sum(current) + len(piece.piece_id)
        has_value = piece.intercept.num != 0
        for coefficient, coordinate, (cn, cd) in zip(
            piece.coefficients, point.coordinates, coord_heights, strict=True
        ):
            an, ad = _rational_height(coefficient)
            source_digits += an + ad
            coefficient_digits += an + ad
            if coefficient.num == 0 or coordinate.num == 0:
                continue
            numerator = _product_width(coefficient.num, coordinate.num, an, cn)
            denominator = _product_width(coefficient.den, coordinate.den, ad, cd)
            if has_value:
                current = (
                    max(current[0] + denominator, numerator + current[1]) + 1,
                    current[1] + denominator,
                )
            else:
                current = numerator, denominator
                has_value = True
            if max(current) > MAX_CANONICAL_RATIONAL_DIGITS:
                raise OperationResourceAdmissionError(
                    location=("function", "pieces"),
                    code="convex_analysis.derived_height_exceeded",
                    message=(
                        "max-affine exact arithmetic exceeds the canonical "
                        f"{MAX_CANONICAL_RATIONAL_DIGITS}-digit scalar bound: "
                        f"intermediate numerator={current[0]}, denominator={current[1]}"
                    ),
                )
        _require_output_budget(source_digits)
        ledger_digits += sum(current) + len(piece.piece_id)
        gradient_digits[piece.piece_id] = coefficient_digits
    return _OutputBounds(source_digits, ledger_digits, gradient_digits)


def _evaluated_pieces(
    function: MaxAffineFunction, point: RationalPoint
) -> Iterator[tuple[AffinePiece, Fraction]]:
    coords = tuple(value.as_fraction() for value in point.coordinates)
    for piece in function.pieces:
        value = piece.intercept.as_fraction()
        for coeff, coord in zip(piece.coefficients, coords, strict=True):
            value += coeff.as_fraction() * coord
        yield piece, value


def _active_face(
    values: Iterable[tuple[AffinePiece, Fraction]],
) -> tuple[Fraction, list[AffinePiece]]:
    rows = iter(values)
    first, maximum = next(rows)
    active = [first]
    for piece, value in rows:
        if value > maximum:
            maximum, active = value, [piece]
        elif value == maximum:
            active.append(piece)
    return maximum, active


def max_affine_evaluation(
    function: MaxAffineFunction,
    point: RationalPoint,
) -> MaxAffineEvalResult:
    """Evaluate f(x) = max_i { <a_i, x> + b_i } and identify all active pieces."""
    bounds = _output_bounds(function, point)
    _require_output_budget(bounds.source + bounds.ledger)
    values = tuple(_evaluated_pieces(function, point))
    maximum, active = _active_face(values)
    _require_output_budget(
        bounds.source
        + bounds.ledger
        + decimal_digit_width(maximum.numerator)
        + decimal_digit_width(maximum.denominator)
        + sum(len(piece.piece_id) for piece in active)
    )
    return MaxAffineEvalResult(
        function=function,
        point=point,
        value=CanonicalRational.from_fraction(maximum),
        active_pieces=tuple(piece.piece_id for piece in active),
        all_values=tuple(
            (piece.piece_id, CanonicalRational.from_fraction(value))
            for piece, value in values
        ),
    )


def max_affine_subdifferential(
    function: MaxAffineFunction,
    point: RationalPoint,
) -> MaxAffineSubdifferentialResult:
    """Return one gradient for each maximizing piece in source order."""
    bounds = _output_bounds(function, point)
    _, active = _active_face(_evaluated_pieces(function, point))
    _require_output_budget(
        bounds.source + sum(bounds.gradient_digits[piece.piece_id] for piece in active)
    )
    return MaxAffineSubdifferentialResult(
        function=function,
        point=point,
        active_gradients=tuple(piece.coefficients for piece in active),
    )


def _same_rational(value: object, expected: CanonicalRational) -> bool:
    return (
        type(value) is CanonicalRational
        and type(getattr(value, "num", None)) is int
        and type(getattr(value, "den", None)) is int
        and value.num == expected.num
        and value.den == expected.den
    )


def verify_max_affine_evaluation(claim: MaxAffineEvalResult) -> bool:
    """Verify value, active-piece IDs, and per-piece values against the source."""
    if (
        type(claim) is not MaxAffineEvalResult
        or not {"function", "point"} <= vars(claim).keys()
    ):
        return False
    try:
        expected = max_affine_evaluation(claim.function, claim.point)
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False
    return (
        _same_rational(getattr(claim, "value", None), expected.value)
        and type(getattr(claim, "active_pieces", None)) is tuple
        and len(claim.active_pieces) == len(expected.active_pieces)
        and all(
            type(pid) is str and pid == wanted
            for pid, wanted in zip(
                claim.active_pieces, expected.active_pieces, strict=True
            )
        )
        and type(getattr(claim, "all_values", None)) is tuple
        and len(claim.all_values) == len(expected.all_values)
        and all(
            type(row) is tuple
            and len(row) == 2
            and type(row[0]) is str
            and row[0] == pid
            and _same_rational(row[1], value)
            for row, (pid, value) in zip(
                claim.all_values, expected.all_values, strict=True
            )
        )
    )


def verify_max_affine_subdifferential(claim: MaxAffineSubdifferentialResult) -> bool:
    """Verify active gradients against the retained function and point."""
    if (
        type(claim) is not MaxAffineSubdifferentialResult
        or not {"function", "point"} <= vars(claim).keys()
    ):
        return False
    try:
        expected = max_affine_subdifferential(claim.function, claim.point)
    except OperationResourceAdmissionError:
        raise
    except OperationDomainValidationError:
        return False
    return (
        type(getattr(claim, "active_gradients", None)) is tuple
        and len(claim.active_gradients) == len(expected.active_gradients)
        and all(
            type(row) is tuple
            and len(row) == len(wanted)
            and all(
                _same_rational(value, reference)
                for value, reference in zip(row, wanted, strict=True)
            )
            for row, wanted in zip(
                claim.active_gradients, expected.active_gradients, strict=True
            )
        )
    )


__all__ = [
    "max_affine_evaluation",
    "max_affine_subdifferential",
    "verify_max_affine_evaluation",
    "verify_max_affine_subdifferential",
]
