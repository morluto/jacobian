"""Behavioral evidence for the bounded regular plane-curve arclength slice."""

import json
from fractions import Fraction

import pytest
from pydantic_core import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.math.analysis.intervals import ClosedRationalInterval, RationalBox
from jacobian.math.geometry.algebraic_curves._arclength import enclose_arclength
from jacobian.math.geometry.algebraic_curves._arclength_models import (
    ArclengthEnclosed,
    ArclengthSegment,
    PlaneCurveArclengthBudget,
    PlaneCurveArclengthRequest,
    PlaneCurveArclengthResult,
)
from jacobian.math.polynomials.values import (
    RationalPolynomial,
    RationalPolynomialTerm,
    SparseRationalPolynomial,
)


def _rational(value: int | Fraction) -> CanonicalRational:
    return CanonicalRational.from_fraction(Fraction(value))


def _polynomial(*terms: tuple[int, tuple[int, int]]) -> RationalPolynomial:
    return RationalPolynomial(
        variables=("x", "y"),
        polynomial=SparseRationalPolynomial(
            terms=tuple(
                RationalPolynomialTerm(
                    coefficient=_rational(coefficient), exponents=exponents
                )
                for coefficient, exponents in sorted(
                    terms, key=lambda term: term[1], reverse=True
                )
            )
        ),
    )


def _box(
    x_lower: int | Fraction,
    x_upper: int | Fraction,
    y_lower: int | Fraction,
    y_upper: int | Fraction,
) -> RationalBox:
    return RationalBox(
        variables=("x", "y"),
        intervals=(
            ClosedRationalInterval(lower=_rational(x_lower), upper=_rational(x_upper)),
            ClosedRationalInterval(lower=_rational(y_lower), upper=_rational(y_upper)),
        ),
    )


def _request(
    polynomial: RationalPolynomial, box: RationalBox, width: Fraction = Fraction(1, 10)
) -> PlaneCurveArclengthRequest:
    return PlaneCurveArclengthRequest(
        polynomial=polynomial,
        box=box,
        target_width=_rational(width),
        resource_budget=PlaneCurveArclengthBudget(
            precision_bits=192,
            max_segments=128,
            wall_seconds=120,
        ),
    )


def test_empty_curve_is_exact_zero() -> None:
    result = enclose_arclength(
        _request(_polynomial((1, (2, 0)), (1, (0, 2)), (1, (0, 0))), _box(-2, 2, -2, 2))
    )
    assert result.outcome.status == "EMPTY"
    assert result.outcome.lower == 0
    assert result.outcome.upper == 0


def test_repeated_circle_is_not_counted_with_multiplicity() -> None:
    result = enclose_arclength(
        _request(
            _polynomial(
                (1, (4, 0)),
                (2, (2, 2)),
                (1, (0, 4)),
                (-2, (2, 0)),
                (-2, (0, 2)),
                (1, (0, 0)),
            ),
            _box(-2, 2, -2, 2),
        )
    )
    assert result.outcome.status == "SINGULAR_CASE_UNSUPPORTED"
    assert result.outcome.reason == "SINGULAR_LEVEL_SET"


@pytest.mark.parametrize(
    ("radius_squared", "h", "k"), ((1, 0, 0), (2, 1, -2), (5, -2, 3))
)
def test_circle_clips_enclose_their_exact_angular_lengths(
    radius_squared: int, h: int, k: int
) -> None:
    # A full circle, the upper half, and each closed quadrant all have
    # known angular measure, including where the parameter is infinite.
    from flint import arb, ctx, fmpq

    terms = (
        (1, (2, 0)),
        (1, (0, 2)),
        (-2 * h, (1, 0)),
        (-2 * k, (0, 1)),
        (h * h + k * k - radius_squared, (0, 0)),
    )
    circle = _polynomial(*(term for term in terms if term[0]))
    width = Fraction(1, 100)
    for region, quarters in (
        (_box(h - 3, h + 3, k - 3, k + 3), 4),
        (_box(h - 3, h + 3, k, k + 3), 2),
        *(
            (_box(h + left, h + right, k + bottom, k + top), 1)
            for left, right in ((-3, 0), (0, 3))
            for bottom, top in ((-3, 0), (0, 3))
        ),
    ):
        outcome = enclose_arclength(_request(circle, region, width)).outcome
        assert isinstance(outcome, ArclengthEnclosed)
        lower, upper = outcome.lower.as_fraction(), outcome.upper.as_fraction()
        with ctx.workprec(160):
            length = arb(radius_squared).sqrt() * arb.pi() * quarters / 2
            assert arb(fmpq(lower.numerator, lower.denominator)) < length
            assert length < arb(fmpq(upper.numerator, upper.denominator))
        assert upper - lower <= width
        assert len(outcome.segments) == quarters


@pytest.mark.parametrize(
    ("left", "right", "a", "b"),
    ((2, 3, 1, 1), (16, 32, 1, 3), (-3, -2, 3, 1), (-32, -16, 1, 1)),
)
def test_reciprocal_arc_keeps_its_global_bounds_and_length(
    left: int, right: int, a: int, b: int
) -> None:
    from flint import acb, arb, ctx, fmpq

    ellipse = _polynomial((b * b, (2, 0)), (a * a, (0, 2)), (-((a * b) ** 2), (0, 0)))
    lo, hi = sorted(a * Fraction(1 - t * t, 1 + t * t) for t in (left, right))
    y0, y1 = (0, b + 1) if left > 0 else (-b - 1, 0)
    outcome = enclose_arclength(
        _request(ellipse, _box(lo, hi, y0, y1), Fraction(1, 100))
    ).outcome
    assert isinstance(outcome, ArclengthEnclosed)
    (segment,) = outcome.segments
    assert segment.lower is not None and segment.upper is not None
    assert (segment.lower.as_fraction(), segment.upper.as_fraction()) == (
        Fraction(left),
        Fraction(right),
    )
    lower, upper = outcome.lower.as_fraction(), outcome.upper.as_fraction()
    with ctx.workprec(160):
        # In the physical angle the speed is b sqrt(1 - m sin(theta)^2).
        m = 1 - fmpq(a * a, b * b)
        length = (
            b
            * (
                acb.elliptic_e_inc(2 * arb(right).atan(), m)
                - acb.elliptic_e_inc(2 * arb(left).atan(), m)
            ).real
        )
        assert arb(fmpq(lower.numerator, lower.denominator)) < length
        assert length < arb(fmpq(upper.numerator, upper.denominator))


def test_nonconverged_integral_is_unknown() -> None:
    request = _request(
        _polynomial((1, (2, 0)), (1, (0, 2)), (-1, (0, 0))),
        _box(-2, 2, -2, 2),
        Fraction(1, 10**20),
    )
    budget = PlaneCurveArclengthBudget(precision_bits=32)
    result = enclose_arclength(request.model_copy(update={"resource_budget": budget}))
    assert result.outcome.status == "UNKNOWN"
    assert result.outcome.reason == "REFINEMENT_INCOMPLETE"


def test_left_of_irrational_ellipse_is_not_declared_empty() -> None:
    result = enclose_arclength(
        _request(
            _polynomial((1, (2, 0)), (2, (0, 2)), (-2, (0, 0))),
            RationalBox(
                variables=("x", "y"),
                intervals=(
                    ClosedRationalInterval(
                        lower=_rational(-1), upper=_rational(Fraction(-1, 2))
                    ),
                    ClosedRationalInterval(lower=_rational(-2), upper=_rational(2)),
                ),
            ),
        )
    )
    assert result.outcome.status == "UNKNOWN"
    assert result.outcome.reason == "TOPOLOGY_UNRESOLVED"


def test_contained_irrational_ellipse_is_enclosed() -> None:
    result = enclose_arclength(
        _request(
            _polynomial((1, (2, 0)), (2, (0, 2)), (-2, (0, 0))),
            _box(-2, 2, -2, 2),
            Fraction(1, 10),
        )
    )
    assert result.outcome.status == "ENCLOSED"
    assert result.outcome.lower.as_fraction() > 0


@pytest.mark.parametrize(
    ("polynomial", "box"),
    (
        (_polynomial((1, (2, 0)), (1, (0, 2)), (-1, (0, 0))), _box(-1, 1, -2, 2)),
        (_polynomial((1, (2, 0)), (1, (0, 2)), (-1, (0, 0))), _box(-1, 0, -2, 2)),
        (_polynomial((1, (2, 0)), (2, (0, 2)), (-2, (0, 0))), _box(-2, 2, -1, 1)),
        (
            _polynomial((1, (2, 0)), (2, (0, 2)), (-2, (0, 0))),
            _box(Fraction(-3, 2), Fraction(3, 2), -1, 2),
        ),
        (
            _polynomial((1, (2, 0)), (1, (0, 2)), (-1, (0, 0))),
            _box(Fraction(3, 5), 2, Fraction(4, 5), 2),
        ),
    ),
)
def test_tangent_and_corner_hits_are_unsupported(
    polynomial: RationalPolynomial, box: RationalBox
) -> None:
    outcome = enclose_arclength(_request(polynomial, box)).outcome
    assert outcome.status == "SINGULAR_CASE_UNSUPPORTED"
    assert outcome.reason == "BOUNDARY_NONTRANSVERSE"


@pytest.mark.parametrize(
    ("radius_squared", "box"),
    (
        (1, _box(0, 0, -2, 2)),
        (2, _box(0, 0, -2, 2)),
        (1, _box(Fraction(-4, 5), Fraction(-3, 5), 1, 2)),
        (1, _box(-1, Fraction(-4, 5), Fraction(4, 5), 1)),
        (1, _box(Fraction(4, 5), Fraction(9, 10), Fraction(4, 5), Fraction(9, 10))),
        (1, _box(Fraction(-1, 2), Fraction(1, 2), Fraction(-1, 2), Fraction(1, 2))),
    ),
)
def test_box_without_positive_length_has_exact_zero(
    radius_squared: int, box: RationalBox
) -> None:
    circle = _polynomial((1, (2, 0)), (1, (0, 2)), (-radius_squared, (0, 0)))
    outcome = enclose_arclength(_request(circle, box)).outcome
    assert outcome.status == "EMPTY"
    assert outcome.lower == outcome.upper == 0
    assert not outcome.segments


def test_overlapping_enclosed_segments_are_rejected() -> None:
    segment = ArclengthSegment(
        lower=_rational(0),
        upper=_rational(1),
        contribution_lower=_rational(1),
        contribution_upper=_rational(1),
    )
    with pytest.raises(ValidationError) as exc_info:
        ArclengthEnclosed(
            lower=_rational(2),
            upper=_rational(2),
            segments=(segment, segment),
        )
    assert exc_info.value.errors()[0]["type"] == "plane_curve.arclength.segment_overlap"


def test_rational_axis_clip_of_contained_irrational_ellipse_is_enclosed() -> None:
    """x^2+2y^2-2=0 in [-2,2]x[0,2]: the y=0 clip has rational endpoints."""

    import mpmath  # type: ignore[import-untyped]

    result = enclose_arclength(
        _request(
            _polynomial((1, (2, 0)), (2, (0, 2)), (-2, (0, 0))),
            _box(-2, 2, 0, 2),
        )
    )
    assert result.outcome.status == "ENCLOSED"
    # The retained locus is exactly the upper half of the ellipse, because
    # y = 2t/(1+t^2) keeps the sign of the half-angle parameter t.
    assert [
        (
            segment.lower.as_fraction() if segment.lower is not None else None,
            segment.upper.as_fraction() if segment.upper is not None else None,
        )
        for segment in result.outcome.segments
    ] == [(Fraction(0), Fraction(1)), (Fraction(1), None)]
    # Independent oracle: semiaxes sqrt(2) and 1 give a full circumference of
    # 4a*E(e) with e^2 = 1 - b^2/a^2 = 1/2, so the claim is half of that.
    lower = result.outcome.lower.as_fraction()
    upper = result.outcome.upper.as_fraction()
    with mpmath.workdps(40):
        reference = 2 * mpmath.sqrt(2) * mpmath.ellipe(mpmath.mpf(1) / 2)
        assert mpmath.mpf(lower.numerator) / lower.denominator < reference
        assert reference < mpmath.mpf(upper.numerator) / upper.denominator


def test_permuted_enclosed_segments_are_rejected() -> None:
    """Enclosed segments must be stored in canonical order."""
    first = ArclengthSegment(
        lower=_rational(0),
        upper=_rational(1),
        contribution_lower=_rational(1),
        contribution_upper=_rational(1),
    )
    second = ArclengthSegment(
        lower=_rational(1),
        upper=_rational(2),
        contribution_lower=_rational(1),
        contribution_upper=_rational(1),
    )
    with pytest.raises(ValidationError) as exc_info:
        ArclengthEnclosed(
            lower=_rational(2),
            upper=_rational(2),
            segments=(second, first),
        )
    assert exc_info.value.errors()[0]["type"] == "plane_curve.arclength.segment_order"


def test_wire_partitions_bind_the_status_and_requested_segment_budget() -> None:
    circle = _polynomial((1, (2, 0)), (1, (0, 2)), (-1, (0, 0)))
    completed = enclose_arclength(_request(circle, _box(-2, 2, -2, 2)))
    assert isinstance(completed.outcome, ArclengthEnclosed)
    wire = json.loads(completed.model_dump_json())
    segments = wire["outcome"]["segments"]
    for limit in range(1, len(segments) + 1):
        wire["resource_budget"]["max_segments"] = limit
        if limit < len(segments):
            with pytest.raises(ValidationError) as exc:
                PlaneCurveArclengthResult.model_validate_json(json.dumps(wire))
            assert (
                exc.value.errors()[0]["type"] == "plane_curve.arclength.segment_count"
            )
        else:
            decoded = PlaneCurveArclengthResult.model_validate_json(json.dumps(wire))
            assert decoded.outcome == completed.outcome
    wire["outcome"] = {
        "status": "EMPTY",
        "lower": 0,
        "upper": 0,
        "segments": segments[:1],
    }
    with pytest.raises(ValidationError) as exc:
        PlaneCurveArclengthResult.model_validate_json(json.dumps(wire))
    assert exc.value.errors()[0]["loc"] == ("outcome", "EMPTY", "segments")


@pytest.mark.parametrize("radius", (1, 2, 3))
def test_clipped_circle_requires_all_and_only_its_arcs(radius: int) -> None:
    circle = _polynomial((1, (2, 0)), (1, (0, 2)), (-(radius**2), (0, 0)))
    result = enclose_arclength(
        _request(circle, _box(-radius - 1, radius + 1, 0, radius + 1))
    )
    wire = json.loads(result.model_dump_json())
    assert PlaneCurveArclengthResult.model_validate_json(json.dumps(wire)) == result
    for strip in ("EMPTY", "omit", "zero"):
        changed = json.loads(result.model_dump_json())
        outcome = changed["outcome"]
        if strip == "EMPTY":
            changed["outcome"] = {"status": "EMPTY"}
        elif strip == "omit":
            outcome["segments"].pop()
            outcome["lower"] = outcome["segments"][0]["contribution_lower"]
            outcome["upper"] = outcome["segments"][0]["contribution_upper"]
        else:
            zero = {"num": "0", "den": "1"}
            outcome["lower"] = outcome["upper"] = zero
            for row in outcome["segments"]:
                row["contribution_lower"] = row["contribution_upper"] = zero
        with pytest.raises(ValidationError):
            PlaneCurveArclengthResult.model_validate_json(json.dumps(changed))


def test_contiguous_chart_cells_may_be_split_or_joined_but_gaps_remain() -> None:
    circle = _polynomial((1, (2, 0)), (1, (0, 2)), (-1, (0, 0)))
    for box, expected in (
        (_box(-2, 2, 0, 2), True),
        (_box(Fraction(-3, 5), Fraction(3, 5), -2, 2), False),
    ):
        request = _request(circle, box, Fraction(32))
        result = enclose_arclength(request)
        assert isinstance(result.outcome, ArclengthEnclosed)
        wire = json.loads(result.model_dump_json())
        rows = wire["outcome"]["segments"]
        joined = {
            **rows[0],
            "upper": rows[-1]["upper"],
            "contribution_lower": wire["outcome"]["lower"],
            "contribution_upper": wire["outcome"]["upper"],
        }
        wire["outcome"]["segments"] = [joined]
        if expected:
            assert joined["upper"] is None
            PlaneCurveArclengthResult.model_validate_json(json.dumps(wire))
            # 0 <= arc <= 7 bounds every subarc of the unit circle.
            cut = _rational(Fraction(1, 3)).model_dump(mode="json")
            zero = _rational(0).model_dump(mode="json")
            seven = _rational(7).model_dump(mode="json")
            row = {**joined, "contribution_lower": zero, "contribution_upper": seven}
            wire["outcome"].update(
                segments=[{**row, "upper": cut}, {**row, "lower": cut}],
                lower=zero,
                upper=_rational(14).model_dump(mode="json"),
            )
            PlaneCurveArclengthResult.model_validate_json(json.dumps(wire))
        else:
            with pytest.raises(ValidationError, match="gap"):
                PlaneCurveArclengthResult.model_validate_json(json.dumps(wire))
