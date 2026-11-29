"""Max-affine evaluation and active-gradient laws."""

import json
from collections.abc import Callable
from fractions import Fraction
from itertools import product

import pytest

from jacobian._exact import MAX_CANONICAL_RATIONAL_DIGITS, CanonicalRational
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.analysis.convex._models import (
    AffinePiece,
    MaxAffineFunction,
    MaxAffineSubdifferentialRequest,
    RationalPoint,
)
from jacobian.math.analysis.convex.operations import (
    max_affine_evaluation,
    max_affine_subdifferential,
    verify_max_affine_evaluation,
    verify_max_affine_subdifferential,
)


def _rational(num: int, den: int = 1) -> CanonicalRational:
    return CanonicalRational(num=num, den=den)


def test_translated_absolute_value_and_active_gradients_bind_their_sources() -> None:
    # f(x,y) = 1/2 + tx + |x-y|. The redundant positive piece makes multiplicity
    # and source order visible, including at the four-way tie.
    labels = ("positive", "negative", "flat", "positive-again")
    signs = (1, -1, 0, 1)
    for tilt in (-2, 0, 3):
        pieces = tuple(
            AffinePiece(
                piece_id=label,
                coefficients=(_rational(tilt + s), _rational(-s)),
                intercept=_rational(1, 2),
            )
            for label, s in zip(labels, signs, strict=True)
        )
        function = MaxAffineFunction(pieces=pieces)
        for i, j in product(range(-2, 3), repeat=2):
            x, y = Fraction(i, 2), Fraction(j, 2)
            point = RationalPoint(
                coordinates=(
                    CanonicalRational.from_fraction(x),
                    CanonicalRational.from_fraction(y),
                )
            )
            affine = Fraction(1, 2) + tilt * x
            winners = [k for k, s in enumerate(signs) if s * (x - y) == abs(x - y)]
            evaluation = max_affine_evaluation(function, point)
            gradients = max_affine_subdifferential(function, point)
            assert evaluation.value.as_fraction() == affine + abs(x - y)
            assert evaluation.active_pieces == tuple(labels[k] for k in winners)
            assert [(label, v.as_fraction()) for label, v in evaluation.all_values] == [
                (label, affine + s * (x - y))
                for label, s in zip(labels, signs, strict=True)
            ]
            assert [
                tuple(v.as_fraction() for v in row)
                for row in gradients.active_gradients
            ] == [(Fraction(tilt + signs[k]), Fraction(-signs[k])) for k in winners]
            other = RationalPoint(
                coordinates=(
                    CanonicalRational.from_fraction(y + (1 if x <= y else -1)),
                    CanonicalRational.from_fraction(y),
                )
            )
            decoded = type(evaluation).model_validate_json(evaluation.model_dump_json())
            assert decoded.function == function and decoded.point == point
            assert verify_max_affine_evaluation(decoded)
            assert not verify_max_affine_evaluation(
                decoded.model_copy(update={"point": other})
            )
            decoded_gradients = type(gradients).model_validate_json(
                gradients.model_dump_json()
            )
            assert (
                decoded_gradients.function == function
                and decoded_gradients.point == point
            )
            assert verify_max_affine_subdifferential(decoded_gradients)
            assert not verify_max_affine_subdifferential(
                decoded_gradients.model_copy(update={"point": other})
            )


def test_native_claim_rationals_require_integer_components() -> None:
    one = _rational(1)
    function = MaxAffineFunction(
        pieces=(AffinePiece(piece_id="p", coefficients=(one,), intercept=_rational(0)),)
    )
    point = RationalPoint(coordinates=(one,))
    evaluation = max_affine_evaluation(function, point)
    gradients = max_affine_subdifferential(function, point)
    for key, alias in product(("num", "den"), (True, 1.0)):
        forged = one.model_copy(update={key: alias})
        assert not verify_max_affine_evaluation(
            evaluation.model_copy(update={"value": forged})
        )
        assert not verify_max_affine_evaluation(
            evaluation.model_copy(update={"all_values": (("p", forged),)})
        )
        assert not verify_max_affine_subdifferential(
            gradients.model_copy(update={"active_gradients": ((forged,),)})
        )
        assert not verify_max_affine_evaluation(
            evaluation.model_copy(
                update={"point": point.model_copy(update={"coordinates": (forged,)})}
            )
        )


def test_native_operations_reject_incomplete_sources_at_admission() -> None:
    one = _rational(1)
    piece = AffinePiece(piece_id="p", coefficients=(one,), intercept=one)
    function = MaxAffineFunction(pieces=(piece,))
    point = RationalPoint(coordinates=(one,))
    for source, argument in (
        (function.model_copy(update={"pieces": ()}), point),
        (function, point.model_copy(update={"coordinates": ()})),
        (
            function.model_copy(update={"pieces": (AffinePiece.model_construct(),)}),
            point,
        ),
        (
            function,
            point.model_copy(
                update={"coordinates": (one.model_copy(update={"num": True}),)}
            ),
        ),
    ):
        for operation in (max_affine_evaluation, max_affine_subdifferential):
            with pytest.raises(OperationDomainValidationError) as exc:
                operation(source, argument)
            assert exc.value.errors()[0]["type"] == "convex_analysis.invalid_source"


def test_unit_coefficients_preserve_the_scalar_height_boundary() -> None:
    height = 10 ** (MAX_CANONICAL_RATIONAL_DIGITS - 1)
    for coefficient in (-1, 1):
        function = MaxAffineFunction(
            pieces=(
                AffinePiece(
                    piece_id="p",
                    coefficients=(_rational(coefficient),),
                    intercept=_rational(0),
                ),
            )
        )
        for value in (_rational(height), _rational(1, height)):
            point = RationalPoint(coordinates=(value,))
            assert (
                max_affine_evaluation(function, point).value.as_fraction()
                == coefficient * value.as_fraction()
            )
            assert max_affine_subdifferential(function, point).active_gradients == (
                (_rational(coefficient),),
            )


@pytest.mark.scale
def test_retained_digit_budget_counts_the_ids_of_exactly_the_active_pieces() -> None:
    # 10,000 64-character labels. Evaluation repeats every label in its
    # table, then repeats the maximizing labels once more in the active face.
    unit = _rational(1)
    base = _rational(10**702)
    point = RationalPoint(coordinates=(_rational(0),))
    rows = tuple(
        AffinePiece(piece_id=str(i).zfill(64), coefficients=(unit,), intercept=base)
        for i in range(10_000)
    )
    function = MaxAffineFunction(pieces=rows)
    with pytest.raises(OperationResourceAdmissionError) as caught:
        max_affine_evaluation(function, point)
    assert caught.value.errors()[0]["type"] == "convex_analysis.output_height_exceeded"
    leader = rows[0].model_copy(update={"intercept": _rational(base.num + 1)})
    distinct = MaxAffineFunction(pieces=(leader, *rows[1:]))
    assert max_affine_evaluation(distinct, point).active_pieces == (leader.piece_id,)


def test_large_source_scalars_are_admitted_when_product_height_is_small() -> None:
    height = 20_000
    coefficient = 10**height
    function = MaxAffineFunction(
        pieces=(
            AffinePiece(
                piece_id="p1",
                coefficients=(_rational(coefficient),),
                intercept=_rational(0),
            ),
        )
    )
    point = RationalPoint(coordinates=(_rational(1, coefficient),))

    result = max_affine_evaluation(function, point)

    assert result.value.as_fraction() == 1


def test_product_at_canonical_height_boundary_is_admitted() -> None:
    value = 10**16_383
    function = MaxAffineFunction(
        pieces=(
            AffinePiece(
                piece_id="p1",
                coefficients=(_rational(value),),
                intercept=_rational(0),
            ),
        )
    )
    point = RationalPoint(coordinates=(_rational(value),))

    result = max_affine_evaluation(function, point)

    assert result.value.num == 10**32_766


@pytest.mark.parametrize(
    "operation", [max_affine_evaluation, max_affine_subdifferential]
)
def test_derived_product_height_is_rejected_before_exact_evaluation(
    operation: Callable[..., object],
) -> None:
    height = 16_384
    value = 10**height
    function = MaxAffineFunction(
        pieces=(
            AffinePiece(
                piece_id="p1",
                coefficients=(_rational(value),),
                intercept=_rational(0),
            ),
        )
    )
    point = RationalPoint(coordinates=(_rational(value),))

    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        operation(function, point)
    assert exc_info.value.errors()[0]["type"] == (
        "convex_analysis.derived_height_exceeded"
    )


def test_rejects_mismatched_point_dimension() -> None:
    request = MaxAffineSubdifferentialRequest.model_validate_json(
        json.dumps(
            {
                "function": {
                    "pieces": [
                        {
                            "piece_id": "p1",
                            "coefficients": [
                                {"num": "1", "den": "1"},
                                {"num": "0", "den": "1"},
                            ],
                            "intercept": {"num": "0", "den": "1"},
                        },
                    ],
                },
                "point": {"coordinates": [{"num": "1", "den": "1"}]},
            }
        )
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        max_affine_subdifferential(request.function, request.point)
    assert (
        exc_info.value.errors()[0]["type"] == "convex_analysis.point_dimension_mismatch"
    )
