"""Bounded axis-aligned quadratic arclength kernel.

The kernel keeps the public claim intentionally narrow.  A regular diagonal
quadratic is parameterised by the rational half-angle chart; every retained
parameter cell is integrated by the existing exact-interval Arb operation.
The projective point at infinity is handled by the reciprocal chart, so a
closed ellipse does not require an inexact ``pi`` endpoint.
"""

from __future__ import annotations

from fractions import Fraction
from time import monotonic

from jacobian._exact import CanonicalRational
from jacobian._execution import (
    OperationExecutionTimeoutError,
    current_request_execution,
    execution_deadline,
)
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.analysis._definite_integral_enclosure import (
    DefiniteIntegralEnclosureRequest,
    DefiniteIntegralEnclosureResult,
    DefiniteIntegralTargetMet,
    _compute_definite_integral_enclosure,
)
from jacobian.math.analysis._models import (
    MAX_RATIONAL_DIGITS,
    ExactDyadic,
    IntervalExpressionNode,
    RationalIntervalBox,
)
from jacobian.math.analysis.intervals import ClosedRationalInterval
from jacobian.math.geometry.algebraic_curves._arclength_models import (
    ArclengthEmpty,
    ArclengthEnclosed,
    ArclengthSegment,
    ArclengthSingularUnsupported,
    ArclengthUnknown,
    PlaneCurveArclengthRequest,
    PlaneCurveArclengthResult,
)
from jacobian.math.polynomials._conversions import rational_polynomial_to_sympy

from ._ellipse_clipping import (
    _cells_for_box,
    _Ellipse,
    _ParameterCell,
    _square_root_rational,
)


def _source_ellipse(
    request: PlaneCurveArclengthRequest,
) -> _Ellipse | ArclengthEmpty | ArclengthSingularUnsupported:
    source = rational_polynomial_to_sympy(request.polynomial)
    if source.is_zero:
        return ArclengthSingularUnsupported(reason="DEGENERATE_SOURCE")
    if int(source.total_degree()) == 0:
        return ArclengthEmpty()
    if int(source.total_degree()) != 2:
        if any(multiplicity > 1 for _, multiplicity in source.factor_list()[1]):
            return ArclengthSingularUnsupported(reason="SINGULAR_LEVEL_SET")
        raise OperationDomainValidationError(
            code="unsupported_degree",
            message="the first arclength envelope admits only quadratic plane curves",
            location=("polynomial",),
        )
    coefficients = {
        monomial: Fraction(int(coefficient.p), int(coefficient.q))
        for monomial, coefficient in source.terms()
    }
    a = coefficients.get((2, 0), Fraction())
    cross = coefficients.get((1, 1), Fraction())
    c = coefficients.get((0, 2), Fraction())
    d = coefficients.get((1, 0), Fraction())
    e = coefficients.get((0, 1), Fraction())
    f = coefficients.get((0, 0), Fraction())
    if cross != 0 or a <= 0 or c <= 0:
        raise OperationDomainValidationError(
            code="unsupported_quadratic",
            message="the first arclength envelope admits only positive diagonal quadratic parts",
            location=("polynomial",),
        )
    h = -d / (2 * a)
    k = -e / (2 * c)
    radius = a * h * h + c * k * k - f
    if radius < 0:
        return ArclengthEmpty()
    if radius == 0:
        return ArclengthSingularUnsupported(reason="DEGENERATE_SOURCE")
    return _Ellipse(h=h, k=k, a2=radius / a, b2=radius / c)


def _const(value: Fraction) -> IntervalExpressionNode:
    return IntervalExpressionNode(
        op="const", value=CanonicalRational.from_fraction(value)
    )


def _var(variable: str) -> IntervalExpressionNode:
    return IntervalExpressionNode(op="var", variable=variable)


def _integrand(
    variable: str, first: Fraction, second: Fraction
) -> IntervalExpressionNode:
    t = _var(variable)
    t2 = IntervalExpressionNode(op="pow", children=(t,), exponent=2)
    if first == second:
        radius = _square_root_rational(first)
        diameter = (
            _const(2 * radius)
            if radius is not None
            else IntervalExpressionNode(op="sqrt", children=(_const(4 * first),))
        )
        return IntervalExpressionNode(
            op="div",
            children=(
                diameter,
                IntervalExpressionNode(op="add", children=(_const(Fraction(1)), t2)),
            ),
        )
    one_minus_t2 = IntervalExpressionNode(op="sub", children=(_const(Fraction(1)), t2))
    numerator_inside = IntervalExpressionNode(
        op="add",
        children=(
            IntervalExpressionNode(op="mul", children=(_const(4 * first), t2)),
            IntervalExpressionNode(
                op="mul",
                children=(
                    _const(second),
                    IntervalExpressionNode(
                        op="pow", children=(one_minus_t2,), exponent=2
                    ),
                ),
            ),
        ),
    )
    numerator = IntervalExpressionNode(
        op="mul",
        children=(
            _const(Fraction(2)),
            IntervalExpressionNode(op="sqrt", children=(numerator_inside,)),
        ),
    )
    denominator = IntervalExpressionNode(
        op="pow",
        children=(
            IntervalExpressionNode(op="add", children=(_const(Fraction(1)), t2)),
        ),
        exponent=2,
    )
    return IntervalExpressionNode(op="div", children=(numerator, denominator))


def _dyadic_target(width: Fraction) -> ExactDyadic:
    bits = 0
    while Fraction(1, 2**bits) > width:
        bits += 1
    return ExactDyadic(mantissa=1, exponent=-bits)


def _integrate_cell(
    ellipse: _Ellipse,
    cell: _ParameterCell,
    request: PlaneCurveArclengthRequest,
    *,
    deadline: float,
    target: Fraction,
) -> tuple[Fraction, Fraction] | None:
    left, right = cell.left, cell.right
    midpoint = (left + right) / 2
    lower_total = Fraction()
    upper_total = Fraction()
    for piece_left, piece_right in ((left, midpoint), (midpoint, right)):
        remaining_seconds = deadline - monotonic()
        if remaining_seconds <= 0:
            raise OperationExecutionTimeoutError(
                "arclength deadline expired before Arb integration"
            )
        # ``_compute_definite_integral_enclosure`` anchors its wall budget at
        # the request's dispatch timestamp, so pass the dispatch-relative
        # duration to make the nested absolute deadline coincide with ours.
        # A standalone call has no dispatch anchor and uses its remaining
        # time directly.
        execution = current_request_execution()
        if execution is not None:
            nested_seconds = deadline - execution.started_at
        else:
            nested_seconds = remaining_seconds
        nested_wall = max(1, min(120, int(nested_seconds + 0.999)))
        integral_request = DefiniteIntegralEnclosureRequest(
            expression=_integrand("t", ellipse.a2, ellipse.b2),
            box=RationalIntervalBox(
                variables=("t",),
                intervals=(
                    ClosedRationalInterval(
                        lower=CanonicalRational.from_fraction(piece_left),
                        upper=CanonicalRational.from_fraction(piece_right),
                    ),
                ),
            ),
            precision_bits=request.resource_budget.precision_bits,
            target_width=_dyadic_target(target / 2),
            # The outer segment budget bounds topology cells.  The validated
            # integral owner separately admits its fixed 1,024-leaf ceiling;
            # using that ceiling here is what makes a requested 1/100 circle
            # enclosure a useful accepted regression rather than a merely
            # sound but permanently coarse range.
            max_leaves=1024,
            # The request execution context owns the single absolute deadline;
            # this per-phase value only keeps standalone native calls bounded.
            wall_seconds=nested_wall,
        )
        result: DefiniteIntegralEnclosureResult = _compute_definite_integral_enclosure(
            integral_request
        )
        if not isinstance(result.outcome, DefiniteIntegralTargetMet):
            return None
        lower_total += result.outcome.enclosure.lower.as_fraction()
        upper_total += result.outcome.enclosure.upper.as_fraction()
    return lower_total, upper_total


def enclose_arclength(
    request: PlaneCurveArclengthRequest,
) -> PlaneCurveArclengthResult:
    if type(request) is not PlaneCurveArclengthRequest:
        raise TypeError("request must be a PlaneCurveArclengthRequest")
    request = PlaneCurveArclengthRequest.model_validate(request)
    deadline = execution_deadline(request.resource_budget.wall_seconds)
    try:
        ellipse = _source_ellipse(request)
        if not isinstance(ellipse, _Ellipse):
            return PlaneCurveArclengthResult._from_kernel(request, outcome=ellipse)
        cells = _cells_for_box(ellipse, request.box)
        if not isinstance(cells, tuple):
            return PlaneCurveArclengthResult._from_kernel(request, outcome=cells)
        if not cells:
            return PlaneCurveArclengthResult._from_kernel(
                request, outcome=ArclengthEmpty()
            )
        derived = (ellipse.a2, ellipse.b2, 4 * ellipse.a2)
        if any(
            max(len(str(abs(value.numerator))), len(str(value.denominator)))
            > MAX_RATIONAL_DIGITS
            for value in derived
        ):
            raise OperationResourceAdmissionError(
                location=("polynomial",),
                code="real_algebra.plane_curve.arclength.derived_coefficient_bound",
                message="derived arclength integrand coefficients exceed the nested interval-expression digit bound",
            )
        if len(cells) > request.resource_budget.max_segments:
            return PlaneCurveArclengthResult._from_kernel(
                request, outcome=ArclengthUnknown(reason="REFINEMENT_INCOMPLETE")
            )
        piece_target = request.target_width.as_fraction() / len(cells)
        segments: list[ArclengthSegment] = []
        lower_total = Fraction()
        upper_total = Fraction()
        for cell in cells:
            contribution = _integrate_cell(
                ellipse, cell, request, deadline=deadline, target=piece_target
            )
            if contribution is None:
                return PlaneCurveArclengthResult._from_kernel(
                    request, outcome=ArclengthUnknown(reason="REFINEMENT_INCOMPLETE")
                )
            lower, upper = contribution
            lower_total += lower
            upper_total += upper
            start, end = cell.projective_bounds()
            segments.append(
                ArclengthSegment(
                    lower=(
                        CanonicalRational.from_fraction(start)
                        if start is not None
                        else None
                    ),
                    upper=(
                        CanonicalRational.from_fraction(end)
                        if end is not None
                        else None
                    ),
                    contribution_lower=CanonicalRational.from_fraction(lower),
                    contribution_upper=CanonicalRational.from_fraction(upper),
                )
            )
        if upper_total - lower_total > request.target_width.as_fraction():
            return PlaneCurveArclengthResult._from_kernel(
                request, outcome=ArclengthUnknown(reason="REFINEMENT_INCOMPLETE")
            )
        return PlaneCurveArclengthResult._from_kernel(
            request,
            outcome=ArclengthEnclosed(
                lower=CanonicalRational.from_fraction(lower_total),
                upper=CanonicalRational.from_fraction(upper_total),
                segments=tuple(segments),
            ),
        )
    except (ImportError, ModuleNotFoundError):
        return PlaneCurveArclengthResult._from_kernel(
            request, outcome=ArclengthUnknown(reason="BACKEND_UNAVAILABLE")
        )


__all__ = ["enclose_arclength"]
