"""Tests for ordered-difference profile operations."""

import json
from itertools import permutations

import pytest
from pydantic import ValidationError
from tests.error_assertions import error_code

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.combinatorics.additive._models import (
    _MAX_DIMENSION,
    _MAX_VECTOR_SET_SIZE,
    IntegerVector,
    IntegerVectorSet,
    OrderedDifferenceEntry,
    OrderedDifferenceProfileRequest,
    OrderedDifferenceProfileResult,
)
from jacobian.math.combinatorics.additive._tools import TOOLS
from jacobian.math.combinatorics.additive.operations import (
    ordered_difference_profile,
    verify_ordered_difference_profile,
)


def _request(*vectors: tuple[int, ...]) -> OrderedDifferenceProfileRequest:
    return OrderedDifferenceProfileRequest.model_validate_json(
        json.dumps(
            {
                "vectors": {
                    "vectors": [
                        {"coordinates": [str(c) for c in vec]} for vec in vectors
                    ]
                }
            }
        )
    )


def _run_ordered(
    request: OrderedDifferenceProfileRequest,
) -> OrderedDifferenceProfileResult:
    return ordered_difference_profile(request.vectors)


class TestOrderedDifferenceProfile:
    def test_small_set_is_admitted_in_nine_dimensions(self) -> None:
        zero = (0,) * 9
        first = (1,) + (0,) * 8
        second = (0, 1) + (0,) * 7

        result = _run_ordered(_request(zero, first, second))

        assert result.dimension == 9
        assert result.total_ordered_pairs == 6
        assert result.support_size == 6

    def test_low_cardinality_profile_admits_parser_scale_dimension(self) -> None:
        dimension = 1_024
        result = _run_ordered(_request((0,) * dimension, (1,) + (0,) * (dimension - 1)))

        assert result.dimension == dimension
        assert result.total_ordered_pairs == 2

    def test_pair_coordinate_work_rejects_before_expansion(self) -> None:
        dimension = 1_024
        request = _request(*((index,) + (0,) * (dimension - 1) for index in range(33)))

        with pytest.raises(ValueError) as exc_info:
            _run_ordered(request)
        assert (
            error_code(exc_info.value)
            == "additive_combinatorics.ordered_difference_work_exceeded"
        )

    def test_mismatched_dimensions_rejected(self) -> None:
        with pytest.raises(ValidationError) as exc_info:
            _request((0, 0), (1,))
        assert (
            error_code(exc_info.value)
            == "additive_combinatorics.require_uniform_distinct_bounded"
        )

    def test_retained_source_feeds_requests_unchanged(self) -> None:
        """The canonical IntegerVectorSet result value composes: it can be
        supplied unchanged as the source of another vector-set request."""
        result = _run_ordered(_request((0, 0), (1, 0), (0, 1)))
        recomputed = _run_ordered(
            OrderedDifferenceProfileRequest(vectors=result.vectors)
        )
        assert recomputed == result

    def test_result_rejects_empty_source(self) -> None:
        """The kernel never emits a profile without a valid nonempty source,
        so an empty serialized result cannot pass the trust boundary."""
        with pytest.raises(ValidationError):
            OrderedDifferenceProfileResult.model_validate(
                {
                    "vectors": {"vectors": []},
                    "dimension": 1,
                    "set_size": 0,
                    "total_ordered_pairs": 0,
                    "support_size": 0,
                    "max_multiplicity": 0,
                }
            )

    def test_producer_and_verifier_require_canonical_source_vectors(self) -> None:
        class ShiftedVector(IntegerVector):
            def as_int_tuple(self) -> tuple[int, ...]:
                return (self.coordinates[0] + 10,)

        source = _request((0,), (1,)).vectors
        result = ordered_difference_profile(source)
        for index in range(len(source.vectors)):
            vectors = list(source.vectors)
            vectors[index] = ShiftedVector(coordinates=vectors[index].coordinates)
            altered = IntegerVectorSet(vectors=tuple(vectors))
            with pytest.raises(OperationDomainValidationError) as exc_info:
                ordered_difference_profile(altered)
            assert error_code(exc_info.value) == (
                "additive_combinatorics.ordered_difference_source_shape"
            )
            assert not verify_ordered_difference_profile(
                result.model_copy(update={"vectors": altered})
            )

    @pytest.mark.parametrize("values", [(), ((1,), (1,)), ((0,), (1, 2))])
    def test_producer_rejects_invalid_native_vector_sets(
        self, values: tuple[tuple[int, ...], ...]
    ) -> None:
        vectors = IntegerVectorSet.model_construct(
            vectors=tuple(IntegerVector(coordinates=value) for value in values)
        )
        with pytest.raises(OperationDomainValidationError):
            ordered_difference_profile(vectors)

    def test_profile_rejects_subclassed_rows_at_every_position(self) -> None:
        class DerivedRow(OrderedDifferenceEntry):
            pass

        for source in permutations(((0,), (1,), (2,))):
            result = _run_ordered(_request(*source))
            for index, row in enumerate(result.entries):
                replacement = DerivedRow(
                    difference=row.difference,
                    multiplicity=row.multiplicity,
                    pairs=row.pairs,
                )
                entries = (
                    *result.entries[:index],
                    replacement,
                    *result.entries[index + 1 :],
                )
                assert not verify_ordered_difference_profile(
                    result.model_copy(update={"entries": entries})
                )

    def test_internally_consistent_partial_partitions_fail_verification(self) -> None:
        # Each pair has a distinct difference. Removing any row preserves
        # all local row relations and leaves exactly one source pair uncovered.
        result = _run_ordered(_request((0,), (1,), (3,)))
        for index in range(len(result.entries)):
            entries = (*result.entries[:index], *result.entries[index + 1 :])
            partial = result.model_copy(
                update={
                    "entries": entries,
                    "total_ordered_pairs": len(entries),
                    "support_size": len(entries),
                }
            )
            assert not verify_ordered_difference_profile(partial)

    def test_result_rejects_nondesignated_pair_from_first_entry(self) -> None:
        """Swapping in a different valid pair of the same first repeated
        entry breaks the canonical lexicographic pair order, so the swap
        cannot move a forged pair into the witness position."""
        req = _request((0, 0), (1, 0), (0, 1), (1, 1))
        result = _run_ordered(req)
        payload = result.model_dump(mode="json")
        first_repeated = next(
            e for e in payload["entries"] if int(e["multiplicity"]) > 1
        )
        assert len(first_repeated["pairs"]) >= 2
        first_repeated["pairs"][0], first_repeated["pairs"][1] = (
            first_repeated["pairs"][1],
            first_repeated["pairs"][0],
        )
        with pytest.raises(ValidationError):
            OrderedDifferenceProfileResult.model_validate_json(json.dumps(payload))

    def test_request_coordinate_bound_enforced_before_integer_conversion(self) -> None:
        """A seven-digit coordinate must fail the domain digit bound on the
        string itself; a coordinate longer than any legal vector string is
        rejected by the schema-level character ceiling without parsing."""
        seven_digits = "1234567"
        with pytest.raises(ValidationError):
            OrderedDifferenceProfileRequest.model_validate(
                {
                    "vectors": {
                        "vectors": [
                            {"coordinates": [seven_digits]},
                            {"coordinates": ["0"]},
                        ]
                    }
                }
            )
        with pytest.raises(ValidationError) as schema_error:
            IntegerVector.model_validate({"coordinates": ["9" * 100_000]})
        assert schema_error.value.errors()[0]["type"] == "int_type"

    def test_difference_coordinates_may_carry_one_extra_digit(self) -> None:
        """Exact differences of maximally bounded sources stay representable."""
        req = _request((-999999,), (999999,))
        result = _run_ordered(req)
        diffs = {e.difference.as_int_tuple()[0] for e in result.entries}
        assert diffs == {-1999998, 1999998}

    def test_request_schema_exposes_vector_constraints(self) -> None:
        """math.find consumers must see the set-size and coordinate ceilings."""
        request_schema = OrderedDifferenceProfileRequest.model_json_schema()
        vector_set_schema = request_schema["$defs"]["IntegerVectorSet"]
        assert vector_set_schema["properties"]["vectors"]["maxItems"] == (
            _MAX_VECTOR_SET_SIZE
        )
        vector_schema = request_schema["$defs"]["IntegerVector"]
        assert vector_schema["properties"]["coordinates"]["items"]["maxLength"] == 8

    def test_published_dimension_limit_matches_parser_ceiling(self) -> None:
        """Discovery metadata must advertise the widened 1..1024 dimension range."""
        request_schema = OrderedDifferenceProfileRequest.model_json_schema()
        vectors_description = request_schema["properties"]["vectors"]["description"]
        assert f"1<=d<={_MAX_DIMENSION}" in vectors_description
        assert "1<=d<=8" not in vectors_description

        operation = next(
            tool
            for tool in TOOLS
            if tool.operation_id == "additive.ordered_difference_profile.compute"
        )
        assert f"1<=d<={_MAX_DIMENSION}" in operation.description
        assert "1<=d<=8" not in operation.description
        example_description = operation.examples[0].description
        assert f"1..{_MAX_DIMENSION}" in example_description
        assert "1..8" not in example_description

    def test_set_size_above_derived_bound_rejected(self) -> None:
        vectors = [
            {"coordinates": [str(i), str(i * i)]}
            for i in range(_MAX_VECTOR_SET_SIZE + 1)
        ]
        with pytest.raises(ValidationError):
            OrderedDifferenceProfileRequest.model_validate(
                {"vectors": {"vectors": vectors}}
            )

    @pytest.mark.scale
    def test_worst_case_profile_matches_the_cardinality_bound(self) -> None:
        """A maximal Sidon family has n*(n-1) distinct difference entries,
        which is the worst-case serialized shape for the bound."""
        side = _MAX_VECTOR_SET_SIZE
        vectors = [
            (i, i * i, i * i, i * i, i * i, i * i, i * i, i * i) for i in range(side)
        ]
        req = _request(*vectors)
        result = _run_ordered(req)
        assert result.support_size == side * (side - 1)

    def test_result_roundtrip(self) -> None:
        req = _request((0, 0), (1, 0), (0, 1), (1, 1))
        result = _run_ordered(req)
        assert (
            OrderedDifferenceProfileResult.model_validate(result.model_dump()) == result
        )
        decoded = OrderedDifferenceProfileResult.model_validate_json(
            result.model_dump_json()
        )
        assert verify_ordered_difference_profile(decoded)

    def test_verifier_rejects_duplicate_rows_from_model_copy(self) -> None:
        result = _run_ordered(_request((0, 0), (1, 0), (0, 1)))
        forged = result.model_copy(
            update={"entries": (*result.entries[:-1], result.entries[0])}
        )

        assert not verify_ordered_difference_profile(forged)

    def test_verifier_rejects_reversed_rows_from_model_copy(self) -> None:
        result = _run_ordered(_request((0, 0), (1, 0), (0, 1)))
        forged = result.model_copy(update={"entries": tuple(reversed(result.entries))})

        assert not verify_ordered_difference_profile(forged)

    def test_verifier_returns_false_for_malformed_entry_container(self) -> None:
        result = _run_ordered(_request((0, 0), (1, 0), (0, 1)))
        forged = result.model_copy(update={"entries": list(result.entries)})

        assert not verify_ordered_difference_profile(forged)

    def test_derived_summaries_are_claims_until_consumed(self) -> None:
        """Schema decoding keeps producer summaries without replaying entries."""
        result = _run_ordered(_request((0, 0), (1, 0), (0, 1), (1, 1)))
        payload = result.model_dump(mode="json")
        payload["total_ordered_pairs"] = 0
        payload["support_size"] = 0
        payload["max_multiplicity"] = 0
        payload["has_repeated_difference"] = False
        payload["first_collision"] = None

        decoded = OrderedDifferenceProfileResult.model_validate_json(
            json.dumps(payload)
        )

        assert decoded.total_ordered_pairs == 0
        assert decoded.support_size == 0
        assert decoded.max_multiplicity == 0
        assert not verify_ordered_difference_profile(decoded)

    def test_forged_difference_is_structural_until_consumer_verification(self) -> None:
        result = _run_ordered(_request((0, 0), (1, 0)))
        payload = result.model_dump(mode="json")
        payload["entries"][0]["difference"]["coordinates"] = ["-2", "0"]

        decoded = OrderedDifferenceProfileResult.model_validate_json(
            json.dumps(payload)
        )

        assert decoded.entries[0].difference.as_int_tuple() == (-2, 0)
        assert not verify_ordered_difference_profile(decoded)

    def test_summary_counts_use_native_integers_in_json(self) -> None:
        result = _run_ordered(_request((0, 0), (1, 0)))
        payload = result.model_dump(mode="json")

        assert type(payload["total_ordered_pairs"]) is int
        assert type(payload["support_size"]) is int
        assert type(payload["max_multiplicity"]) is int
        assert type(payload["entries"][0]["multiplicity"]) is int

    def test_native_integer_payload_roundtrip(self) -> None:
        result = _run_ordered(_request((0, 0), (1, 0), (0, 1)))
        payload = result.model_dump(mode="python")

        assert type(payload["total_ordered_pairs"]) is int
        assert type(payload["support_size"]) is int
        assert type(payload["max_multiplicity"]) is int
        assert type(payload["entries"][0]["multiplicity"]) is int
        assert OrderedDifferenceProfileResult.model_validate(payload) == result

    @pytest.mark.parametrize(
        "field",
        ("total_ordered_pairs", "support_size", "max_multiplicity"),
    )
    def test_json_summary_counts_accept_numeric_values(self, field: str) -> None:
        result = _run_ordered(_request((0, 0), (1, 0)))
        payload = result.model_dump(mode="json")
        expected = payload[field]

        decoded = OrderedDifferenceProfileResult.model_validate_json(
            json.dumps(payload)
        )
        assert getattr(decoded, field) == expected

    def test_json_multiplicity_accepts_numeric_value(self) -> None:
        result = _run_ordered(_request((0, 0), (1, 0)))
        payload = result.model_dump(mode="json")
        expected = payload["entries"][0]["multiplicity"]

        decoded = OrderedDifferenceProfileResult.model_validate_json(
            json.dumps(payload)
        )
        assert decoded.entries[0].multiplicity == expected
