"""Tests for additive combinatorics operations."""

import json

import pytest
from pydantic import ValidationError

from jacobian.canonical import parse_canonical_integer
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.combinatorics.additive._models import (
    AdditiveEnergyRequest,
    DirectSumPredicateRequest,
    DirectSumPredicateResult,
    FiniteIntegerSet,
    RepresentationProfileRequest,
    SumsetCardinalityRequest,
    SumsetCardinalityResult,
)
from jacobian.math.combinatorics.additive._tools import (
    _run_direct_sum,
    _run_energy,
    _run_representation_profile,
    _run_sumset_cardinality,
)
from jacobian.math.combinatorics.additive.operations import (
    representation_profile,
    sumset_cardinality,
    verify_sumset_cardinality,
)
from jacobian.math.combinatorics.finite_structures.sets._models import (
    FiniteIntegerSet as CanonicalFiniteIntegerSet,
)
from jacobian.math.combinatorics.finite_structures.sets.operations import (
    set_intersection,
)


class TestRepresentationProfile:
    def test_finite_set_value_is_shared_with_the_finite_sets_owner(self) -> None:
        value = CanonicalFiniteIntegerSet(elements=(1, 2))

        assert FiniteIntegerSet is CanonicalFiniteIntegerSet
        request = RepresentationProfileRequest(left=value, right=value)
        assert request.left is value
        assert request.right is value

        serialized_request = RepresentationProfileRequest.model_validate_json(
            json.dumps(
                {
                    "left": value.model_dump(mode="json"),
                    "right": value.model_dump(mode="json"),
                }
            )
        )
        assert serialized_request.left == value
        assert serialized_request.right == value

    def test_two_by_two(self) -> None:
        req = RepresentationProfileRequest(
            left=FiniteIntegerSet(elements=(1, 2)),
            right=FiniteIntegerSet(elements=(3, 4)),
        )
        result = _run_representation_profile(req)
        entries = {e.sum: e.multiplicity for e in result.entries}
        assert entries == {4: 1, 5: 2, 6: 1}

    def test_empty_set(self) -> None:
        req = RepresentationProfileRequest(
            left=FiniteIntegerSet(elements=()),
            right=FiniteIntegerSet(elements=(1, 2)),
        )
        result = _run_representation_profile(req)
        assert result.entries == ()

    def test_self_sum(self) -> None:
        req = RepresentationProfileRequest(
            left=FiniteIntegerSet(elements=(0, 1, 2)),
            right=FiniteIntegerSet(elements=(0, 1, 2)),
        )
        result = _run_representation_profile(req)
        entries = {e.sum: e.multiplicity for e in result.entries}
        assert entries == {0: 1, 1: 2, 2: 3, 3: 2, 4: 1}

    def test_negative_integers(self) -> None:
        req = RepresentationProfileRequest(
            left=FiniteIntegerSet(elements=(-2, -1)),
            right=FiniteIntegerSet(elements=(3, 4)),
        )
        result = _run_representation_profile(req)
        entries = tuple((entry.sum, entry.multiplicity) for entry in result.entries)
        assert entries == ((1, 1), (2, 2), (3, 1))

    def test_sums_sorted_and_unique(self) -> None:
        req = RepresentationProfileRequest(
            left=FiniteIntegerSet(elements=(7, -2, 0)),
            right=FiniteIntegerSet(elements=(5, 0, -5)),
        )
        result = _run_representation_profile(req)
        assert tuple(entry.sum for entry in result.entries) == (
            -7,
            -5,
            -2,
            0,
            2,
            3,
            5,
            7,
            12,
        )


class TestAdditiveEnergy:
    @pytest.mark.parametrize(
        ("right", "energy", "rows"),
        [
            ((1, 2), 6, ((2, 1), (3, 2), (4, 1))),
            ((3, 4), 6, ((4, 1), (5, 2), (6, 1))),
            ((3, 5), 4, ((4, 1), (5, 1), (6, 1), (7, 1))),
        ],
    )
    def test_energy_and_multiplicities(
        self, right: tuple[int, ...], energy: int, rows: tuple[tuple[int, int], ...]
    ) -> None:
        req = AdditiveEnergyRequest(
            left=FiniteIntegerSet(elements=(1, 2)),
            right=FiniteIntegerSet(elements=right),
        )
        result = _run_energy(req)
        assert result.energy == energy
        assert tuple((e.sum, e.multiplicity) for e in result.decomposition) == rows


class TestSumsetCardinality:
    def test_three_plus_two(self) -> None:
        req = SumsetCardinalityRequest(
            left=FiniteIntegerSet(elements=(0, 1, 2)),
            right=FiniteIntegerSet(elements=(0, 2)),
        )
        result = _run_sumset_cardinality(req)
        assert result.cardinality == 5
        assert result.support == FiniteIntegerSet(elements=(0, 1, 2, 3, 4))

    def test_disjoint(self) -> None:
        req = SumsetCardinalityRequest(
            left=FiniteIntegerSet(elements=(10,)),
            right=FiniteIntegerSet(elements=(20,)),
        )
        result = _run_sumset_cardinality(req)
        assert result.cardinality == 1

    def test_sumset_support_matches_profile(self) -> None:
        req = SumsetCardinalityRequest(
            left=FiniteIntegerSet(elements=(7, -2, 0)),
            right=FiniteIntegerSet(elements=(5, 0, -5)),
        )
        result = _run_sumset_cardinality(req)
        assert result.support == FiniteIntegerSet(
            elements=(-7, -5, -2, 0, 2, 3, 5, 7, 12)
        )

    def test_support_composes_as_a_canonical_finite_set(self) -> None:
        result = sumset_cardinality(
            FiniteIntegerSet(elements=(0, 1, 2)),
            FiniteIntegerSet(elements=(0, 2)),
        )

        serialized_support = result.support.model_dump(mode="json")
        support = CanonicalFiniteIntegerSet.model_validate_json(
            __import__("json").dumps(serialized_support)
        )
        intersection = set_intersection(support, FiniteIntegerSet(elements=(1, 3, 8)))
        profile = representation_profile(support, FiniteIntegerSet(elements=(0,)))

        assert intersection == FiniteIntegerSet(elements=(1, 3))
        assert tuple(entry.sum for entry in profile.entries) == support.elements

    @pytest.mark.parametrize(
        ("left", "right", "expected"),
        [
            ((), (1, 2), ()),
            ((-3, -1), (-2, 1), (-5, -3, -2, 0)),
            ((0, 1, 2), (0, 1, 2), (0, 1, 2, 3, 4)),
        ],
    )
    def test_support_preserves_degenerate_and_duplicate_producing_sumsets(
        self,
        left: tuple[int, ...],
        right: tuple[int, ...],
        expected: tuple[int, ...],
    ) -> None:
        result = sumset_cardinality(
            FiniteIntegerSet(elements=left), FiniteIntegerSet(elements=right)
        )

        assert result.support == FiniteIntegerSet(elements=expected)
        assert result.cardinality == len(expected)

    def test_maximum_admitted_cartesian_product_can_return_distinct_support(
        self,
    ) -> None:
        left = FiniteIntegerSet(elements=tuple(value for value in range(256)))
        right = FiniteIntegerSet(elements=tuple(256 * value for value in range(256)))

        result = sumset_cardinality(left, right)

        assert result.cardinality == 65_536
        assert result.support.elements == tuple(value for value in range(65_536))

    def test_result_support_can_repeat_a_large_operand_component(self) -> None:
        """Result growth is governed by its carrier, not the source digit total."""
        large = parse_canonical_integer("1" + "0" * 999)
        left = FiniteIntegerSet(elements=(large,))
        right = FiniteIntegerSet(elements=tuple(value for value in range(64)))

        result = sumset_cardinality(left, right)
        assert result.cardinality == 64
        assert result.support.elements[0] == large

    def test_result_rejects_cardinality_that_disagrees_with_canonical_support(
        self,
    ) -> None:
        result = SumsetCardinalityResult(
            left=FiniteIntegerSet(elements=(0,)),
            right=FiniteIntegerSet(elements=(0, 1)),
            cardinality=1,
            support=FiniteIntegerSet(elements=(0, 1)),
        )
        assert not verify_sumset_cardinality(result)

    def test_result_rejects_noncanonical_support_order(self) -> None:
        with pytest.raises(ValidationError) as exc_info:
            SumsetCardinalityResult(
                left=FiniteIntegerSet(elements=(0,)),
                right=FiniteIntegerSet(elements=(0, 1)),
                cardinality=2,
                support=FiniteIntegerSet(elements=(1, 0)),
            )
        assert (
            exc_info.value.errors()[0]["type"]
            == "additive_combinatorics.require_canonical_support"
        )


class TestDirectSumPredicate:
    def test_tiling_z4(self) -> None:
        req = DirectSumPredicateRequest(
            modulus=4,
            left=FiniteIntegerSet(elements=(0, 1)),
            right=FiniteIntegerSet(elements=(0, 2)),
        )
        result = _run_direct_sum(req)
        assert result.holds is True
        assert result.collisions == ()
        assert result.missing == ()

    def test_non_tiling_z4(self) -> None:
        req = DirectSumPredicateRequest(
            modulus=4,
            left=FiniteIntegerSet(elements=(0, 1)),
            right=FiniteIntegerSet(elements=(0, 1)),
        )
        result = _run_direct_sum(req)
        assert result.holds is False
        assert result.collisions == (1,)
        assert result.missing == (3,)

    @pytest.mark.parametrize("collisions", [["2", "1"], ["1", "1"]])
    def test_result_rejects_noncanonical_collision_diagnostics(
        self, collisions: list[str]
    ) -> None:
        result = _run_direct_sum(
            DirectSumPredicateRequest(
                modulus=4,
                left=FiniteIntegerSet(elements=(0, 1)),
                right=FiniteIntegerSet(elements=(0, 1)),
            )
        )
        payload = result.model_dump(mode="json")
        payload["collisions"] = collisions
        with pytest.raises(ValidationError) as error:
            DirectSumPredicateResult.model_validate_json(json.dumps(payload))
        assert error.value.errors()[0]["type"] == (
            "additive_combinatorics.require_canonical_diagnostics"
        )

    def test_z6_tiling(self) -> None:
        req = DirectSumPredicateRequest(
            modulus=6,
            left=FiniteIntegerSet(elements=(0, 1, 2)),
            right=FiniteIntegerSet(elements=(0, 3)),
        )
        result = _run_direct_sum(req)
        assert result.holds is True

    def test_empty_sets_in_z12_return_numeric_missing(self) -> None:
        req = DirectSumPredicateRequest(
            modulus=12,
            left=FiniteIntegerSet(elements=()),
            right=FiniteIntegerSet(elements=()),
        )
        result = _run_direct_sum(req)
        assert result.holds is False
        assert result.missing == tuple(value for value in range(12))

    def test_rejects_oversized_missing_diagnostic_by_cardinality(self) -> None:
        request = DirectSumPredicateRequest(
            modulus=1_200_000,
            left=FiniteIntegerSet(elements=()),
            right=FiniteIntegerSet(elements=()),
        )

        with pytest.raises(OperationDomainValidationError) as exc_info:
            _run_direct_sum(request)

        assert exc_info.value.errors()[0]["type"] == (
            "additive_combinatorics.direct_sum.result_cardinality_exceeded"
        )
