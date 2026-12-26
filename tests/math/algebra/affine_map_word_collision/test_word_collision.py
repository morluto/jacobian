from __future__ import annotations

from fractions import Fraction
from itertools import product

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.algebra.affine_map_word_collision._models import (
    AffineMapFamily,
    AffineMapSpec,
    WordCollisionProfileRequest,
)
from jacobian.math.algebra.affine_map_word_collision.operations import (
    compute_word_collision_profile,
)


@pytest.mark.parametrize(
    ("coefficients", "depth"),
    [
        ([(1, 1), (1, 1)], 1),
        ([(2, 0), (3, 1)], 1),
        ([(2, 1)], 2),
        ([(2, 1), (3, 5)], 3),
        ([(2, 1), (1, 3)], 2),
        ([(2, 0), (3, 1)], 2),
        ([(2, 1), (-1, 3), (0, 5)], 4),
    ],
    ids=[
        "duplicate",
        "distinct",
        "singleton",
        "depth-three",
        "translation",
        "noncommuting",
        "reset",
    ],
)
def test_partition_by_images_of_zero_and_one(
    coefficients: list[tuple[int, int]], depth: int
) -> None:
    generators = [(Fraction(a), Fraction(b)) for a, b in coefficients]
    result = compute_word_collision_profile(generators, depth)

    # Two point images determine an affine map, including a constant map.
    expected: dict[tuple[int, int], set[tuple[int, ...]]] = {}
    for word in product(range(len(coefficients)), repeat=depth):
        zero, one = 0, 1
        for index in word:
            a, b = coefficients[index]
            zero, one = a * zero + b, a * one + b
        expected.setdefault((zero, one), set()).add(word)

    assert len(result.rows) == len(expected)
    for row in result.rows:
        offset = row.map.intercept.as_fraction()
        image = offset + row.map.slope.as_fraction()
        assert offset.denominator == image.denominator == 1
        words = expected.pop((offset.numerator, image.numerator))
        assert set(row.words) == words
        assert row.multiplicity == len(row.words) == len(words)


def test_rational_coefficients() -> None:
    """Test with non-integer rational coefficients."""
    result = compute_word_collision_profile([(Fraction(1, 2), Fraction(1, 3))], 1)
    assert len(result.rows) == 1
    assert result.rows[0].map.slope.as_fraction() == Fraction(1, 2)
    assert result.rows[0].map.intercept.as_fraction() == Fraction(1, 3)


def test_rejects_depth_zero() -> None:
    with pytest.raises(ValidationError):
        WordCollisionProfileRequest(
            family=AffineMapFamily(
                generators=(
                    AffineMapSpec(
                        slope=CanonicalRational(num=1, den=1),
                        intercept=CanonicalRational(num=1, den=1),
                    ),
                )
            ),
            depth=0,
        )


def test_word_order_matches_documented_composition() -> None:
    """The first generator is applied first: word (0, 1) is f_1 o f_0."""
    f = (Fraction(2), Fraction(1))
    g = (Fraction(3), Fraction(5))
    result = compute_word_collision_profile((f, g), 2)
    maps = {word: row.map for row in result.rows for word in row.words}
    for word, intercept in [((0, 1), 8), ((1, 0), 11)]:
        assert maps[word].slope.as_fraction() == 6
        assert maps[word].intercept.as_fraction() == intercept


def test_native_admission_rejects_excessive_word_enumeration() -> None:
    generators = tuple((Fraction(1), Fraction(index)) for index in range(20))
    with pytest.raises(OperationDomainValidationError) as exc_info:
        compute_word_collision_profile(generators, 5)
    assert (
        exc_info.value.errors()[0]["type"]
        == "affine_map.composition_work_exceeds_bound"
    )


def test_duplicate_maps_can_exceed_legacy_word_count() -> None:
    result = compute_word_collision_profile(((Fraction(1), Fraction(0)),) * 2, 14)
    assert result.rows[0].multiplicity == 2**14


@pytest.mark.parametrize("depth", [1, 2])
def test_mixed_constant_family_preserves_reset_bound(depth: int) -> None:
    huge = Fraction(10**32767)
    result = compute_word_collision_profile(
        ((Fraction(0), huge), (Fraction(1), Fraction(0))), depth
    )
    assert len(result.rows) == 2
    reset, identity = sorted(result.rows, key=lambda row: row.map.slope.as_fraction())
    assert reset.map.intercept.as_fraction() == huge
    assert reset.multiplicity == 2**depth - 1
    assert identity.words == ((1,) * depth,)


def test_canonical_map_rows_compose_as_native_input() -> None:
    result = compute_word_collision_profile(((Fraction(1), Fraction(2)),), 1)
    replayed = compute_word_collision_profile(
        (
            (
                result.rows[0].map.slope.as_fraction(),
                result.rows[0].map.intercept.as_fraction(),
            ),
        ),
        1,
    )
    assert replayed.rows[0].map == result.rows[0].map


def test_kernel_projection_uses_native_rationals_and_json_round_trips() -> None:
    intercept = 10**32_767 + 1
    result = compute_word_collision_profile(((Fraction(0), Fraction(intercept)),), 1)
    affine_map = result.rows[0].map

    assert type(affine_map.slope.num) is int
    assert type(affine_map.intercept.num) is int
    assert affine_map.intercept.num == intercept
    assert AffineMapSpec.model_validate_json(affine_map.model_dump_json()) == affine_map


def test_native_admission_rejects_rational_growth_before_enumeration() -> None:
    huge = 10**32_767
    with pytest.raises(OperationDomainValidationError) as exc_info:
        compute_word_collision_profile(((Fraction(huge), Fraction(0)),), 2)
    assert exc_info.value.errors()[0]["type"] == "affine_map.rational_growth_exceeded"


def test_zero_slope_at_canonical_intercept_boundary_is_admitted() -> None:
    intercept = Fraction(10**32767)
    result = compute_word_collision_profile(((Fraction(0), intercept),), 1)
    assert result.rows[0].map.intercept.as_fraction() == intercept


def test_single_generator_depth_above_legacy_cap_is_admitted() -> None:
    result = compute_word_collision_profile(((Fraction(1), Fraction(0)),), 11)
    assert result.depth == 11
