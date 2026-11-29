"""Tests for greedoid operations."""

from __future__ import annotations

from itertools import combinations

import pytest
from pydantic import ValidationError
from tests.error_assertions import error_code

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.combinatorics import greedoids
from jacobian.math.combinatorics.greedoids import (
    FiniteFeasibleSetSystem,
    verify_bases_profile,
    verify_basic_word_profile,
    verify_convex_geometry_profile,
    verify_rank_profile,
    verify_recognize,
)
from jacobian.math.combinatorics.greedoids._models import (
    MAX_GROUND_LABEL_UTF8_BYTES,
    BasesRequest,
    BasesResult,
    BasicWordProfileRequest,
    ConvexGeometryRequest,
    ConvexGeometryResult,
    RankRequest,
    RankResult,
    RecognizeRequest,
)
from jacobian.math.combinatorics.greedoids._tools import (
    TOOLS,
    _bases,
    _basic_word_profile,
    _convex_geometry,
    _rank,
    _recognize,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _two_element_antimatroid() -> FiniteFeasibleSetSystem:
    """A full-support antimatroid on E={a,b}: F = {empty, {a}, {b}, {a,b}}."""
    return FiniteFeasibleSetSystem(
        ground=("a", "b"),
        feasible=((), (0,), (1,), (0, 1)),
    )


def _non_greedoid_missing_empty() -> FiniteFeasibleSetSystem:
    return FiniteFeasibleSetSystem(
        ground=("a", "b"),
        feasible=((0,), (1,), (0, 1)),
    )


def _non_greedoid_inaccessible() -> FiniteFeasibleSetSystem:
    """{a,b} is feasible but neither {a} nor {b} is, violating accessibility."""
    return FiniteFeasibleSetSystem(
        ground=("a", "b"),
        feasible=((), (0, 1)),
    )


def _non_greedoid_exchange() -> FiniteFeasibleSetSystem:
    """Accessibility holds but exchange fails: {a,b} > {c} with no augmenting element."""
    return FiniteFeasibleSetSystem(
        ground=("a", "b", "c"),
        feasible=((), (0,), (1,), (0, 1), (2,)),
    )


def _reference_greedoid_obstruction(
    feasible_rows: tuple[tuple[int, ...], ...],
) -> str | None:
    """Check the three defining axioms directly on a tiny finite family."""
    feasible = {frozenset(row) for row in feasible_rows}
    if frozenset() not in feasible:
        return "missing_empty_set"
    for candidate in feasible:
        if candidate and not any(
            candidate - {element} in feasible for element in candidate
        ):
            return "inaccessible_feasible_set"
    for larger in feasible:
        for smaller in feasible:
            if len(larger) > len(smaller) and not any(
                smaller | {element} in feasible for element in larger - smaller
            ):
                return "exchange_violation"
    return None


@pytest.mark.parametrize(
    "result",
    (
        RankResult.model_construct(status="GREEDOID", rank=None),
        BasesResult.model_construct(status="NOT_A_GREEDOID", rank=2, bases=()),
        ConvexGeometryResult.model_construct(
            status="NOT_AN_ANTIMATROID", closed_family=((),), obstruction="x"
        ),
    ),
)
def test_result_models_reject_mixed_outcome_branches(
    result: RankResult | BasesResult | ConvexGeometryResult,
) -> None:
    with pytest.raises(ValidationError):
        result.model_validate(result.model_dump())


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


def test_catalog_contains_only_audited_agent_outcomes() -> None:
    assert {tool.operation_id for tool in TOOLS} == {
        "greedoid.recognize.compute",
        "greedoid.rank.compute",
        "greedoid.bases.compute",
        "greedoid.basic_word.profile.compute",
        "greedoid.convex_geometry.compute",
    }


def test_recognition_rejects_a_ground_label_outside_utf8_budget() -> None:
    with pytest.raises(OperationDomainValidationError) as exc_info:
        _recognize(
            RecognizeRequest(
                system=FiniteFeasibleSetSystem(
                    ground=("x" * (MAX_GROUND_LABEL_UTF8_BYTES + 1),),
                    feasible=((),),
                )
            )
        )
    assert exc_info.value.errors()[0]["type"] == "greedoid.ground_label_exceeds_budget"


# ---------------------------------------------------------------------------
# Recognition
# ---------------------------------------------------------------------------


class TestRecognize:
    def test_all_three_element_families_match_the_axiom_oracle(self) -> None:
        subsets = tuple(
            tuple(index for index in range(3) if mask & (1 << index))
            for mask in range(1 << 3)
        )
        for family_mask in range(1 << len(subsets)):
            feasible_rows = tuple(
                row for index, row in enumerate(subsets) if family_mask & (1 << index)
            )
            system = FiniteFeasibleSetSystem(
                ground=("a", "b", "c"), feasible=feasible_rows
            )

            result = greedoids.recognize(system)
            expected_obstruction = _reference_greedoid_obstruction(feasible_rows)

            if expected_obstruction is None:
                expected_rank = max(map(len, feasible_rows))
                assert result.status == "GREEDOID"
                assert result.obstruction is None
                assert result.rank == expected_rank
                assert {frozenset(row) for row in result.bases} == {
                    frozenset(row) for row in feasible_rows if len(row) == expected_rank
                }
            else:
                assert result.status == "NOT_A_GREEDOID"
                assert result.obstruction == expected_obstruction

    def test_restrictions_of_recognized_three_element_families(self) -> None:
        subsets = tuple(row for k in range(4) for row in combinations(range(3), k))
        for mask in range(1 << len(subsets)):
            rows = tuple(row for i, row in enumerate(subsets) if mask & (1 << i))
            if _reference_greedoid_obstruction(rows) is not None:
                continue
            system = FiniteFeasibleSetSystem(ground=("a", "b", "c"), feasible=rows)
            for subset in (None, *subsets):
                contained = [
                    row for row in rows if subset is None or set(row) <= set(subset)
                ]
                maximal = tuple(
                    row
                    for row in contained
                    if not any(set(row) < set(other) for other in contained)
                )
                result = greedoids.bases_profile(system, subset)
                expected_rank = max(map(len, contained))
                assert result.bases == maximal
                assert (
                    result.rank
                    == greedoids.rank_profile(system, subset).rank
                    == expected_rank
                )

    def test_empty_ground_with_its_empty_feasible_set_is_a_greedoid(self) -> None:
        result = _recognize(
            RecognizeRequest(system=FiniteFeasibleSetSystem(ground=(), feasible=((),)))
        )

        assert result.status == "GREEDOID"
        assert result.rank == 0
        assert result.bases == ((),)
        assert result.ground_size == 0

    def test_two_element_antimatroid_is_greedoid(self) -> None:
        result = _recognize(RecognizeRequest(system=_two_element_antimatroid()))
        assert result.status == "GREEDOID"
        assert result.rank == 2
        assert result.bases == ((0, 1),)
        decoded = type(result).model_validate_json(result.model_dump_json())
        assert decoded.system == _two_element_antimatroid()
        assert verify_recognize(decoded)
        assert not verify_recognize(decoded.model_copy(update={"rank": 1}))

    def test_missing_empty_set(self) -> None:
        result = _recognize(RecognizeRequest(system=_non_greedoid_missing_empty()))
        assert result.status == "NOT_A_GREEDOID"
        assert result.obstruction == "missing_empty_set"

    def test_inaccessible_feasible_set(self) -> None:
        result = _recognize(RecognizeRequest(system=_non_greedoid_inaccessible()))
        assert result.status == "NOT_A_GREEDOID"
        assert result.obstruction == "inaccessible_feasible_set"
        assert result.feasible_set == (0, 1)

    def test_exchange_violation(self) -> None:
        result = _recognize(RecognizeRequest(system=_non_greedoid_exchange()))
        assert result.status == "NOT_A_GREEDOID"
        assert result.obstruction == "exchange_violation"


# ---------------------------------------------------------------------------
# Rank and bases
# ---------------------------------------------------------------------------


class TestRankAndBases:
    def test_rank_of_subset(self) -> None:
        # r({a}) = 1 because {a} is feasible and {a} is the largest feasible
        # subset of {a}.
        result = _rank(RankRequest(system=_two_element_antimatroid(), subset=(0,)))
        assert result.rank == 1
        decoded = type(result).model_validate_json(result.model_dump_json())
        assert decoded.system == _two_element_antimatroid()
        assert decoded.subset == (0,)
        assert verify_rank_profile(decoded)
        assert not verify_rank_profile(decoded.model_copy(update={"rank": 2}))

    def test_bases_of_subset(self) -> None:
        # Bases of {a} = {{a}} (rank 1).
        result = _bases(BasesRequest(system=_two_element_antimatroid(), subset=(0,)))
        assert result.rank == 1
        assert result.bases == ((0,),)
        decoded = type(result).model_validate_json(result.model_dump_json())
        assert decoded.subset == (0,)
        assert verify_bases_profile(decoded)
        assert not verify_bases_profile(decoded.model_copy(update={"bases": ((0, 1),)}))

    def test_non_greedoid_cannot_claim_bases_or_rank(self) -> None:
        system = _non_greedoid_exchange()
        bases_result = _bases(BasesRequest(system=system))
        rank_result = _rank(RankRequest(system=system))
        assert bases_result.status == "NOT_A_GREEDOID"
        assert bases_result.bases == ()
        assert rank_result.status == "NOT_A_GREEDOID"
        assert rank_result.rank is None


# ---------------------------------------------------------------------------
# Basic word profile
# ---------------------------------------------------------------------------


class TestBasicWordProfile:
    def test_full_basic_word(self) -> None:
        result = _basic_word_profile(
            BasicWordProfileRequest(system=_two_element_antimatroid(), word=(0, 1))
        )
        assert result.status == "BASIC_WORD"
        assert result.is_full is True
        assert result.rank == 2

    def test_prefix_basic_word(self) -> None:
        # Word (0,) is a basic word of length 1; not full.
        result = _basic_word_profile(
            BasicWordProfileRequest(system=_two_element_antimatroid(), word=(0,))
        )
        assert result.status == "BASIC_WORD"
        assert result.is_full is False
        decoded = type(result).model_validate_json(result.model_dump_json())
        assert decoded.system == _two_element_antimatroid()
        assert decoded.word == (0,)
        assert verify_basic_word_profile(decoded)
        assert not verify_basic_word_profile(
            decoded.model_copy(update={"prefix_length": 2})
        )

    def test_repeated_element(self) -> None:
        result = _basic_word_profile(
            BasicWordProfileRequest(system=_two_element_antimatroid(), word=(0, 0))
        )
        assert result.status == "NOT_A_BASIC_WORD"
        assert result.obstruction == "repeated_element"

    def test_serialized_result_preserves_word_length_envelope(self) -> None:
        result = _basic_word_profile(
            BasicWordProfileRequest(system=_two_element_antimatroid(), word=(0,))
        )
        payload = result.model_dump(mode="json")
        payload["word"] = [0] * 65
        with pytest.raises(ValidationError):
            type(result).model_validate(payload)

    def test_foreign_element(self) -> None:
        result = _basic_word_profile(
            BasicWordProfileRequest(system=_two_element_antimatroid(), word=(5,))
        )
        assert result.status == "NOT_A_BASIC_WORD"
        assert result.obstruction == "foreign_element"


# ---------------------------------------------------------------------------
# Convex geometry
# ---------------------------------------------------------------------------


class TestConvexGeometry:
    def test_closed_family_has_top_and_bottom(self) -> None:
        result = _convex_geometry(
            ConvexGeometryRequest(system=_two_element_antimatroid())
        )
        empty = ()
        full = (0, 1)
        assert empty in result.closed_family
        assert full in result.closed_family
        decoded = type(result).model_validate_json(result.model_dump_json())
        assert decoded.system == _two_element_antimatroid()
        assert verify_convex_geometry_profile(decoded)
        assert not verify_convex_geometry_profile(
            decoded.model_copy(update={"closed_family": ()})
        )

    def test_complement_map_inverse(self) -> None:
        result = _convex_geometry(
            ConvexGeometryRequest(system=_two_element_antimatroid())
        )
        # The complement map reverses inclusion: empty feasible -> full closed.
        lookup = dict(result.complement_map)
        assert lookup[()] == (0, 1)
        assert lookup[(0, 1)] == ()

    def test_non_antimatroid_cannot_claim_a_convex_geometry(self) -> None:
        result = _convex_geometry(
            ConvexGeometryRequest(
                system=FiniteFeasibleSetSystem(
                    ground=("a", "b"), feasible=((), (0,), (1,))
                )
            )
        )
        assert result.status == "NOT_AN_ANTIMATROID"
        assert result.closed_family == ()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_non_unique_ground_rejected(self) -> None:
        with pytest.raises(ValidationError) as error:
            FiniteFeasibleSetSystem(ground=("a", "a"), feasible=((),))
        assert error.value.errors()[0]["type"] == "greedoid.ground_duplicate"

    def test_unsorted_feasible_set_rejected(self) -> None:
        with pytest.raises(ValidationError) as error:
            FiniteFeasibleSetSystem(ground=("a", "b"), feasible=((1, 0),))
        assert error.value.errors()[0]["type"] == "greedoid.feasible_row_unsorted"

    def test_duplicate_feasible_set_rejected(self) -> None:
        with pytest.raises(ValidationError) as error:
            FiniteFeasibleSetSystem(ground=("a", "b"), feasible=((), (0,), (0,)))
        assert error.value.errors()[0]["type"] == "greedoid.feasible_family_duplicate"

    def test_index_out_of_range_rejected(self) -> None:
        with pytest.raises(ValidationError) as error:
            FiniteFeasibleSetSystem(ground=("a", "b"), feasible=((0, 5),))
        assert error.value.errors()[0]["type"] == "greedoid.feasible_index_out_of_range"

    def test_every_request_bounds_ground_size(self) -> None:
        # The carrier is structural only; each greedoid request owns the
        # execution-envelope ceiling on ground cardinality.
        system = FiniteFeasibleSetSystem(
            ground=tuple(f"e{index}" for index in range(65)),
            feasible=((),),
        )
        assert isinstance(system, FiniteFeasibleSetSystem)

        operations = (
            lambda s: _recognize(RecognizeRequest(system=s)),
            lambda s: _rank(RankRequest(system=s)),
            lambda s: _bases(BasesRequest(system=s)),
            lambda s: _basic_word_profile(BasicWordProfileRequest(system=s, word=(0,))),
            lambda s: _convex_geometry(ConvexGeometryRequest(system=s)),
        )
        for operation in operations:
            with pytest.raises(OperationDomainValidationError) as error:
                operation(system)
            assert (
                error.value.errors()[0]["type"] == "greedoid.ground_size_exceeds_budget"
            )

    def test_recognize_request_bounds_feasible_set_count(self) -> None:
        feasible = []
        for mask in range(1, 4098):
            feasible.append(tuple(i for i in range(13) if (mask >> i) & 1))
        system = FiniteFeasibleSetSystem(
            ground=tuple(f"e{index}" for index in range(13)),
            feasible=tuple(feasible),
        )

        with pytest.raises(OperationDomainValidationError) as error:
            _recognize(RecognizeRequest(system=system))
        assert (
            error.value.errors()[0]["type"] == "greedoid.feasible_count_exceeds_budget"
        )


# ---------------------------------------------------------------------------
# Native helpers
# ---------------------------------------------------------------------------


def test_union_closed_true_for_antimatroid() -> None:
    assert greedoids.union_closed(_two_element_antimatroid())


def test_native_convex_geometry_returns_the_canonical_result() -> None:
    result = greedoids.antimatroid_to_convex_geometry(_two_element_antimatroid())

    assert result.status == "ANTIMATROID"
    assert result.closed_family == ((0, 1), (1,), (0,), ())


def test_feasible_continuations() -> None:
    cont = greedoids.feasible_continuations(_two_element_antimatroid(), frozenset({0}))
    assert set(cont) == {1}


def test_native_greedoid_consumers_reject_an_unrecognized_family() -> None:
    """Structural feasible-set data cannot claim greedoid-derived facts."""
    system = _non_greedoid_exchange()
    calls = (
        lambda: greedoids.rank(system),
        lambda: greedoids.bases(system),
        lambda: greedoids.feasible_continuations(system, frozenset()),
        lambda: greedoids.basic_word_profile(system, ()),
    )
    for call in calls:
        with pytest.raises(ValueError, match="recognized greedoid"):
            call()


def test_native_convex_geometry_consumer_rejects_a_non_antimatroid() -> None:
    system = FiniteFeasibleSetSystem(ground=("a", "b"), feasible=((), (0,), (1,)))
    with pytest.raises(ValueError, match="full support and union closure"):
        greedoids.antimatroid_to_convex_geometry(system)


# ---------------------------------------------------------------------------
# Native carrier admission
# ---------------------------------------------------------------------------


class TestNativeCarrierAdmission:
    """Native entry points enforce the same envelope as their requests."""

    def _over_row_budget_system(self) -> FiniteFeasibleSetSystem:
        feasible = []
        for mask in range(1, 4098):
            feasible.append(tuple(i for i in range(13) if (mask >> i) & 1))
        return FiniteFeasibleSetSystem(
            ground=tuple(f"e{index}" for index in range(13)),
            feasible=tuple(feasible),
        )

    def test_recognize_rejects_family_over_row_budget(self) -> None:
        system = self._over_row_budget_system()
        assert isinstance(system, FiniteFeasibleSetSystem)
        with pytest.raises(ValueError) as exc_info:
            greedoids.recognize(system)
        assert error_code(exc_info.value) == "greedoid.feasible_count_exceeds_budget"

    def test_union_closed_rejects_family_over_row_budget(self) -> None:
        with pytest.raises(ValueError, match="feasible-set count"):
            greedoids.union_closed(self._over_row_budget_system())

    def test_native_entries_reject_ground_over_budget(self) -> None:
        system = FiniteFeasibleSetSystem(
            ground=tuple(f"e{index}" for index in range(65)),
            feasible=((),),
        )
        calls = (
            lambda s: greedoids.recognize(s),
            lambda s: greedoids.union_closed(s),
            lambda s: greedoids.rank(s),
            lambda s: greedoids.bases(s),
            lambda s: greedoids.feasible_continuations(s, frozenset()),
            lambda s: greedoids.basic_word_profile(s, ()),
            lambda s: greedoids.antimatroid_to_convex_geometry(s),
        )
        for call in calls:
            with pytest.raises(ValueError, match="ground size"):
                call(system)

    @pytest.mark.parametrize("rank,ground_size", [(9, 9), (9, 64), (11, 64)])
    def test_unused_labels_preserve_the_supported_boolean_greedoid(
        self, rank: int, ground_size: int
    ) -> None:
        support = tuple(range(ground_size - rank, ground_size))
        system = FiniteFeasibleSetSystem(
            ground=tuple(map(str, range(ground_size))),
            feasible=tuple(
                row for k in range(rank + 1) for row in combinations(support, k)
            ),
        )
        result = greedoids.recognize(system)
        assert (result.status, result.rank, result.bases) == (
            "GREEDOID",
            rank,
            (support,),
        )

        assert greedoids.union_closed(system)

    @pytest.mark.parametrize("row", [(-1,), (1,), (False,), (0, 0)])
    def test_native_coordinate_must_be_a_canonical_ground_index(
        self, row: tuple[int, ...]
    ) -> None:
        system = FiniteFeasibleSetSystem.model_construct(
            ground=("a",), feasible=((), row)
        )
        for operation in (greedoids.recognize, greedoids.union_closed):
            with pytest.raises(OperationDomainValidationError) as exc:
                operation(system)
            assert exc.value.errors()[0]["type"] == "greedoid.indexed_subset_invalid"

    def test_large_exchange_pair_family_still_exceeds_admission(self) -> None:
        support = tuple(range(12))
        system = FiniteFeasibleSetSystem(
            ground=tuple(map(str, support)),
            feasible=tuple(row for k in range(13) for row in combinations(support, k)),
        )
        with pytest.raises(OperationDomainValidationError) as error:
            greedoids.recognize(system)
        assert error_code(error.value) == "greedoid.exchange_work_exceeds_budget"

    def test_boundary_carrier_still_recognized(self) -> None:
        system = FiniteFeasibleSetSystem(
            ground=tuple(f"e{index}" for index in range(64)),
            feasible=((),),
        )
        result = greedoids.recognize(system)
        assert result.status == "GREEDOID"
        assert result.rank == 0
