"""Exact contracts for canonical explicit nonlinear binary codes."""

from __future__ import annotations

import json
from copy import deepcopy
from math import comb
from pathlib import Path

import pytest
from pydantic import ValidationError
from tests.error_assertions import error_code

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.combinatorics.codes.nonlinear import (
    ExplicitBinaryCode,
    to_set_system,
)
from jacobian.math.combinatorics.codes.nonlinear._budget import (
    MAX_GENERATED_CODE_ENTRIES,
    MAX_PROFILE_BITSET_CHUNK_WORK,
    MAX_PROFILE_PAIRS,
    PROFILE_PAIR_PASSES,
    require_constant_weight_admission,
    require_profile_admission,
)
from jacobian.math.combinatorics.codes.nonlinear._models import (
    BinaryCodeDistanceWitness,
    ConstantWeightProfileRequest,
    ConstantWeightProfileResult,
    ConstantWeightRequest,
    ConstantWeightResult,
    ExplicitProfileRequest,
    ExplicitProfileResult,
    ToSetSystemRequest,
    WordDistanceRequest,
    WordDistanceResult,
)
from jacobian.math.combinatorics.codes.nonlinear._tools import TOOLS
from jacobian.math.combinatorics.codes.nonlinear.operations import (
    constant_weight_code,
    constant_weight_profile,
    explicit_profile,
    verify_constant_weight_profile,
    verify_distance_witness,
    verify_explicit_profile,
    verify_word_distance,
    word_distance,
)
from jacobian.math.combinatorics.codes.nonlinear.values import (
    MAX_EXPLICIT_CODE_BITS,
    MAX_EXPLICIT_CODE_LENGTH,
)

ROOT = next(
    parent for parent in Path(__file__).parents if (parent / "pyproject.toml").is_file()
)
SOURCE_CODEWORDS = (
    ROOT / "benchmarks/datasets/conjecture-probes-v1/"
    "constant-weight-code-a23-6-10-2992/solution/codewords.txt"
)


def _code(*words: tuple[int, ...], length: int | None = None) -> ExplicitBinaryCode:
    if length is None:
        if not words:
            raise ValueError("empty test codes must declare a length")
        length = len(words[0])
    return ExplicitBinaryCode(length=length, codewords=words)


def _binary_words(length: int, count: int) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple((value >> coordinate) & 1 for coordinate in reversed(range(length)))
        for value in range(count)
    )


def _witness(
    source: ExplicitBinaryCode, left_index: int, right_index: int
) -> BinaryCodeDistanceWitness:
    left = source.codewords[left_index]
    right = source.codewords[right_index]
    differing = tuple(
        i for i, pair in enumerate(zip(left, right, strict=True)) if pair[0] != pair[1]
    )
    return BinaryCodeDistanceWitness(
        left_index=left_index,
        right_index=right_index,
        left_word=left,
        right_word=right,
        left_support=tuple(i for i, bit in enumerate(left) if bit),
        right_support=tuple(i for i, bit in enumerate(right) if bit),
        differing_coordinates=differing,
        left_weight=sum(left),
        right_weight=sum(right),
        support_intersection=sum(
            left_bit == right_bit == 1
            for left_bit, right_bit in zip(left, right, strict=True)
        ),
        distance=len(differing),
    )


def _source_scale_code() -> ExplicitBinaryCode:
    words = tuple(
        tuple(int(bit) for bit in f"{int(line, 16):023b}")
        for raw_line in SOURCE_CODEWORDS.read_text().splitlines()
        if (line := raw_line.strip()) and not line.startswith("$")
    )
    return ExplicitBinaryCode(length=23, codewords=words)


class TestCanonicalExplicitBinaryCode:
    def test_normalizes_order_and_retains_empty_axis(self) -> None:
        code = _code((1, 1, 0), (0, 0, 0), (0, 1, 1))
        assert code.codewords == ((0, 0, 0), (0, 1, 1), (1, 1, 0))
        assert ExplicitBinaryCode(length=7, codewords=()).model_dump() == {
            "length": 7,
            "codewords": (),
        }

    def test_distinguishes_zero_axis_empty_code_from_sole_empty_word(self) -> None:
        empty_code = ExplicitBinaryCode(length=0, codewords=())
        empty_word_code = ExplicitBinaryCode(length=0, codewords=((),))
        assert empty_code != empty_word_code
        assert empty_code.codewords == ()
        assert empty_word_code.codewords == ((),)

        with pytest.raises(ValidationError) as exc_info:
            ExplicitBinaryCode(length=0, codewords=((), ()))
        assert (
            exc_info.value.errors()[0]["type"]
            == "nonlinear_code.empty_codeword_constraint"
        )
        with pytest.raises(ValidationError) as exc_info:
            ExplicitBinaryCode(length=0, codewords=((0,),))
        assert exc_info.value.errors()[0]["type"] == "nonlinear_code.length_mismatch"

    @pytest.mark.parametrize(
        "payload",
        [
            {"length": 3, "codewords": [[0, 0, 0], [0, 0, 0]]},
            {"length": 3, "codewords": [[0, 0]]},
            {"length": 3, "codewords": [[0, 2, 0]]},
            {"length": 3, "codewords": [[False, 0, 0]]},
        ],
    )
    def test_rejects_duplicate_malformed_and_non_strict_words(
        self, payload: dict[str, object]
    ) -> None:
        with pytest.raises(ValidationError):
            ExplicitBinaryCode.model_validate_json(json.dumps(payload))

    def test_materialized_bit_boundary_is_immediate(self) -> None:
        accepted = ExplicitBinaryCode(
            length=512,
            codewords=_binary_words(512, MAX_EXPLICIT_CODE_BITS // 512),
        )
        assert accepted.length * len(accepted.codewords) == MAX_EXPLICIT_CODE_BITS
        with pytest.raises(ValidationError) as exc_info:
            ExplicitBinaryCode(
                length=512,
                codewords=_binary_words(512, MAX_EXPLICIT_CODE_BITS // 512 + 1),
            )
        assert exc_info.value.errors()[0]["type"] == "nonlinear_code.source_bound"

    def test_exact_aggregate_boundary_passes_prevalidation(self) -> None:
        source = ExplicitBinaryCode.model_validate(
            {
                "length": 32,
                "codewords": [list(word) for word in _binary_words(32, 16_384)],
            }
        )
        assert source.length * len(source.codewords) == MAX_EXPLICIT_CODE_BITS

    def test_millions_of_empty_words_rejected_before_nested_conversion(self) -> None:
        codewords: list[list[int]] = [[]] * MAX_EXPLICIT_CODE_BITS
        codewords.append([2])
        with pytest.raises(ValidationError) as exc_info:
            ExplicitBinaryCode.model_validate({"length": 0, "codewords": codewords})
        assert exc_info.value.errors()[0]["type"] == "nonlinear_code.container_bound"

    def test_aggregate_bit_overflow_rejected_before_nested_conversion(self) -> None:
        codewords: list[list[int]] = [[0] * 1_000] * 2_000
        codewords[-1][-1] = 2
        with pytest.raises(ValidationError) as exc_info:
            ExplicitBinaryCode.model_validate({"length": 1_000, "codewords": codewords})
        assert exc_info.value.errors()[0]["type"] == "nonlinear_code.source_bound"

    def test_enormous_single_word_rejected_before_nested_conversion(self) -> None:
        codewords: list[list[str]] = [["x"] * (MAX_EXPLICIT_CODE_LENGTH + 1)]
        with pytest.raises(ValidationError) as exc_info:
            ExplicitBinaryCode.model_validate({"length": 3, "codewords": codewords})
        assert exc_info.value.errors()[0]["type"] == "nonlinear_code.source_bound"


class TestWordDistance:
    def test_exact_relation(self) -> None:
        result = word_distance((1, 1, 0, 0), (1, 0, 1, 0))
        assert result.distance == 2
        assert result.differing_coordinates == (1, 2)
        assert result.weight1 == result.weight2 == 2
        assert result.support_intersection == 1

    def test_identical_maximal_words_admit_result_sensitive_bound(self) -> None:
        word = [0] * MAX_EXPLICIT_CODE_LENGTH
        request = WordDistanceRequest.model_validate({"word1": word, "word2": word})
        result = word_distance(request.word1, request.word2)
        assert result.distance == 0
        assert result.differing_coordinates == ()
        assert result.weight1 == result.weight2 == 0
        assert result.support_intersection == 0

    def test_all_different_maximal_words_return_the_exact_distance(self) -> None:
        left = [0] * MAX_EXPLICIT_CODE_LENGTH
        right = [1] * MAX_EXPLICIT_CODE_LENGTH
        request = WordDistanceRequest.model_validate({"word1": left, "word2": right})
        result = word_distance(request.word1, request.word2)
        assert result.distance == MAX_EXPLICIT_CODE_LENGTH

    def test_differing_coordinates_track_actual_positions(
        self,
    ) -> None:
        left = [0] * MAX_EXPLICIT_CODE_LENGTH
        low = [0] * MAX_EXPLICIT_CODE_LENGTH
        for index in range(200_000):
            low[index] = 1
        admitted = WordDistanceRequest.model_validate({"word1": left, "word2": low})
        assert (
            sum(a != b for a, b in zip(admitted.word1, admitted.word2, strict=True))
            == 200_000
        )
        high = [0] * MAX_EXPLICIT_CODE_LENGTH
        for index in range(
            MAX_EXPLICIT_CODE_LENGTH - 300_000, MAX_EXPLICIT_CODE_LENGTH
        ):
            high[index] = 1
        request = WordDistanceRequest.model_validate({"word1": left, "word2": high})
        result = word_distance(request.word1, request.word2)
        assert result.distance == 300_000
        assert result.differing_coordinates[0] == MAX_EXPLICIT_CODE_LENGTH - 300_000


class TestExplicitProfile:
    def test_known_answer_and_defining_accounting(self) -> None:
        source = _code((0, 0, 0, 0), (0, 0, 1, 1), (1, 1, 1, 1))
        result = explicit_profile(source)
        assert result.source is source
        assert result.length == 4
        assert result.cardinality == 3
        assert result.pair_count == 3
        assert result.weight_distribution == (1, 0, 1, 0, 1)
        assert result.distance_histogram == (0, 0, 2, 0, 1)
        assert result.minimum_distance == 2
        assert result.maximum_distance == 4
        assert sum(result.weight_distribution) == result.cardinality
        assert sum(result.distance_histogram) == result.pair_count
        assert result.minimum_distance_witness == _witness(source, 0, 1)
        assert result.maximum_distance_witness == _witness(source, 0, 2)

    def test_empty_and_singleton_codes_retain_context_without_fake_extrema(
        self,
    ) -> None:
        empty = explicit_profile(ExplicitBinaryCode(length=5, codewords=()))
        assert empty.length == 5
        assert empty.cardinality == empty.pair_count == 0
        assert empty.minimum_distance is empty.maximum_distance is None
        assert empty.minimum_distance_witness is None
        assert empty.maximum_distance_witness is None
        assert empty.weight_distribution == (0, 0, 0, 0, 0, 0)

        singleton = explicit_profile(_code((1, 0, 1)))
        assert singleton.pair_count == 0
        assert singleton.minimum_distance is singleton.maximum_distance is None
        assert singleton.weight_distribution == (0, 0, 1, 0)

        zero_empty = explicit_profile(ExplicitBinaryCode(length=0, codewords=()))
        zero_singleton = explicit_profile(ExplicitBinaryCode(length=0, codewords=((),)))
        assert zero_empty.weight_distribution == (0,)
        assert zero_singleton.weight_distribution == (1,)
        for result in (zero_empty, zero_singleton):
            assert result.length == 0
            assert result.pair_count == 0
            assert result.distance_histogram == (0,)
            assert result.minimum_distance is result.maximum_distance is None
            assert result.minimum_distance_witness is None
            assert result.maximum_distance_witness is None

    def test_standard_a_23_6_10_2992_profile_fits_the_kernel_envelope(self) -> None:
        """The source has length 23, minimum distance 6, and constant weight 10."""
        source = _source_scale_code()
        plan = require_profile_admission(source)
        assert source.length == 23
        assert len(source.codewords) == 2_992
        assert all(sum(word) == 10 for word in source.codewords)
        assert plan.pair_count == 4_474_536
        assert plan.pair_passes == PROFILE_PAIR_PASSES == 1
        assert plan.bitset_chunks == 1
        assert plan.bitset_chunk_work == 4_474_536
        assert plan.bitset_chunk_work <= MAX_PROFILE_BITSET_CHUNK_WORK

        result = explicit_profile(source)
        assert result.minimum_distance == 6
        assert result.maximum_distance == 20
        assert result.weight_distribution[10] == 2_992
        assert result.distance_histogram == (
            0,
            0,
            0,
            0,
            0,
            0,
            184_837,
            0,
            551_360,
            0,
            1_299_434,
            0,
            1_426_181,
            0,
            749_495,
            0,
            241_176,
            0,
            20_512,
            0,
            1_541,
            0,
            0,
            0,
        )
        assert sum(result.distance_histogram) == 4_474_536


class TestConstantWeightProfile:
    def test_distance_and_intersection_defining_identity(self) -> None:
        source = _code((0, 0, 1, 1), (0, 1, 0, 1), (1, 0, 1, 0))
        result = constant_weight_profile(source)
        assert result.source is source
        assert result.length == 4
        assert result.weight == 2
        assert result.cardinality == 3
        assert result.pair_count == 3
        assert result.distance_histogram == (0, 0, 2, 0, 1)
        assert result.intersection_histogram == (1, 2, 0, 0, 0)
        assert result.minimum_distance == 2
        assert result.maximum_distance == 4
        for left_index, left in enumerate(source.codewords):
            for right in source.codewords[left_index + 1 :]:
                distance = sum(a != b for a, b in zip(left, right, strict=True))
                intersection = sum(
                    a == b == 1 for a, b in zip(left, right, strict=True)
                )
                assert distance == 2 * (result.weight - intersection)

    def test_singleton_has_no_pairwise_extremum(self) -> None:
        result = constant_weight_profile(_code((1, 0, 1)))
        assert result.pair_count == 0
        assert result.minimum_distance is result.maximum_distance is None
        assert result.minimum_distance_witness is None
        assert result.maximum_distance_witness is None

    def test_zero_coordinate_singleton_has_weight_zero_profile(self) -> None:
        result = constant_weight_profile(ExplicitBinaryCode(length=0, codewords=((),)))
        assert result.length == result.weight == result.pair_count == 0
        assert result.cardinality == 1
        assert result.distance_histogram == (0,)
        assert result.intersection_histogram == (0,)
        assert result.minimum_distance is result.maximum_distance is None
        assert result.minimum_distance_witness is None
        assert result.maximum_distance_witness is None

    def test_rejects_mixed_weight_source(self) -> None:
        request = ConstantWeightProfileRequest(code=_code((0, 0, 1, 1), (1, 1, 1, 0)))
        with pytest.raises(ValueError) as exc_info:
            constant_weight_profile(request.code)
        assert error_code(exc_info.value) == "nonlinear_code.not_constant_weight"


class TestSetSystemConversion:
    def test_exact_source_bound_bijection(self) -> None:
        source = _code((1, 0, 1, 0), (0, 1, 0, 1))
        result = to_set_system(source)
        assert result.ground_set_size == 4
        assert len(result.members) == 2
        # The canonical code order, not caller list order, owns the block axis.
        assert result.members == ((1, 3), (0, 2))
        assert to_set_system(source) == result

    def test_empty_code_retains_coordinate_axis(self) -> None:
        result = to_set_system(ExplicitBinaryCode(length=4, codewords=()))
        assert result.ground_set_size == 4
        assert result.members == ()

    def test_native_conversion_does_not_apply_mcp_output_bound(self) -> None:
        length = 300_000
        source = ExplicitBinaryCode(length=length, codewords=((1,) * length,))
        result = to_set_system(source)
        assert result.ground_set_size == length
        assert result.members == (tuple(range(length)),)

    @pytest.mark.parametrize(
        ("source", "expected_supports"),
        [
            (ExplicitBinaryCode(length=0, codewords=()), ()),
            (ExplicitBinaryCode(length=0, codewords=((),)), ((),)),
        ],
    )
    def test_zero_coordinate_support_conversion(
        self,
        source: ExplicitBinaryCode,
        expected_supports: tuple[tuple[int, ...], ...],
    ) -> None:
        result = to_set_system(source)
        assert result.ground_set_size == 0
        assert result.members == expected_supports
        assert len(result.members) == len(source.codewords)


class TestProducerConsumerClosure:
    def test_generated_code_serializes_unchanged_into_all_consumers(self) -> None:
        generated = constant_weight_code(4, 2)
        serialized_code = generated.model_dump(mode="json")["code"]

        explicit_request = ExplicitProfileRequest.model_validate(
            {"code": deepcopy(serialized_code)}
        )
        constant_request = ConstantWeightProfileRequest.model_validate(
            {"code": deepcopy(serialized_code)}
        )
        support_request = ToSetSystemRequest.model_validate(
            {"code": deepcopy(serialized_code)}
        )
        assert explicit_request.code == generated.code
        assert constant_request.code == generated.code
        assert support_request.code == generated.code
        assert explicit_profile(explicit_request.code).pair_count == 15
        assert constant_weight_profile(constant_request.code).weight == 2
        assert len(to_set_system(support_request.code).members) == 6

    def test_each_source_bound_result_serializes_into_every_consumer(self) -> None:
        source = _code((0, 0, 1, 1), (0, 1, 0, 1), (1, 0, 1, 0))
        results = (
            explicit_profile(source),
            constant_weight_profile(source),
        )
        for result in results:
            serialized_source = result.model_dump(mode="json")["source"]
            assert (
                ExplicitProfileRequest.model_validate(
                    {"code": deepcopy(serialized_source)}
                ).code
                == source
            )
            assert (
                ConstantWeightProfileRequest.model_validate(
                    {"code": deepcopy(serialized_source)}
                ).code
                == source
            )
            assert (
                ToSetSystemRequest.model_validate(
                    {"code": deepcopy(serialized_source)}
                ).code
                == source
            )


class TestDerivedAdmissionBoundaries:
    def test_pair_count_exact_and_immediate_over_bound(self) -> None:
        accepted = ExplicitProfileRequest(
            code=ExplicitBinaryCode(length=12, codewords=_binary_words(12, 3_162))
        )
        assert require_profile_admission(accepted.code).pair_count == 4_997_541
        assert require_profile_admission(accepted.code).pair_count <= MAX_PROFILE_PAIRS
        request = ExplicitProfileRequest(
            code=ExplicitBinaryCode(length=12, codewords=_binary_words(12, 3_163))
        )
        with pytest.raises(OperationDomainValidationError, match="unordered pairs"):
            explicit_profile(request.code)

    def test_bitset_chunk_work_immediate_boundary(self) -> None:
        accepted = ExplicitProfileRequest(
            code=ExplicitBinaryCode(length=90, codewords=_binary_words(90, 2_582))
        )
        plan = require_profile_admission(accepted.code)
        assert plan.pair_count == 3_332_071
        assert plan.bitset_chunks == 3
        assert plan.bitset_chunk_work == 9_996_213
        request = ExplicitProfileRequest(
            code=ExplicitBinaryCode(length=90, codewords=_binary_words(90, 2_583))
        )
        with pytest.raises(
            OperationDomainValidationError, match="pair-by-bitset-chunk"
        ):
            explicit_profile(request.code)

    def test_profile_admission_is_not_derived_from_serialized_size(self) -> None:
        accepted_length = 100_770
        accepted = ExplicitProfileRequest(
            code=_code(
                (0,) * accepted_length,
                (1,) * accepted_length,
                length=accepted_length,
            )
        )
        assert require_profile_admission(accepted.code).pair_count == 1
        request = ExplicitProfileRequest(
            code=_code(
                (0,) * (accepted_length + 1),
                (1,) * (accepted_length + 1),
                length=accepted_length + 1,
            )
        )
        assert require_profile_admission(request.code).pair_count == 1

    @pytest.mark.parametrize("length", [200_000, MAX_EXPLICIT_CODE_LENGTH])
    def test_empty_profile_charges_no_pair_work(self, length: int) -> None:
        source = ExplicitBinaryCode(length=length, codewords=())
        plan = require_profile_admission(source)
        assert plan.pair_count == 0

        result = explicit_profile(source)
        assert result.minimum_distance_witness is None
        assert result.maximum_distance_witness is None

    def test_singleton_profile_charges_no_witnesses(self) -> None:
        length = 200_000
        source = ExplicitBinaryCode(length=length, codewords=((0,) * length,))
        plan = require_profile_admission(source)
        assert plan.pair_count == 0

        result = explicit_profile(source)
        assert result.minimum_distance_witness is None
        assert result.maximum_distance_witness is None

    def test_set_system_is_not_capped_by_serialized_size(self) -> None:
        operation = next(
            tool
            for tool in TOOLS
            if tool.operation_id == "code.binary.explicit.to_set_system.compute"
        )
        accepted_length = 275_963
        accepted = ToSetSystemRequest(
            code=_code((1,) * accepted_length, length=accepted_length)
        )
        assert operation.run(accepted).ground_set_size == accepted_length
        request = ToSetSystemRequest(
            code=_code((1,) * (accepted_length + 1), length=accepted_length + 1)
        )
        assert operation.run(request).ground_set_size == accepted_length + 1

    @pytest.mark.parametrize(
        ("length", "weight", "expected"),
        [
            (0, 0, 1),
            (17, 8, 24_310),
            (101, 2, 5_050),
            (101, 99, 5_050),
        ],
    )
    def test_constant_weight_admission_is_exact_within_entry_bound(
        self, length: int, weight: int, expected: int
    ) -> None:
        assert expected == comb(length, weight)
        cardinality = require_constant_weight_admission(length, weight)
        assert cardinality == comb(length, weight)
        assert length * cardinality <= MAX_GENERATED_CODE_ENTRIES

    def test_central_weight_rejection_stops_before_the_full_binomial(self) -> None:
        weight = MAX_EXPLICIT_CODE_LENGTH // 2
        with pytest.raises(ValueError, match="entry bound") as excinfo:
            require_constant_weight_admission(MAX_EXPLICIT_CODE_LENGTH, weight)
        message = str(excinfo.value)
        # The thresholded crossing reports small counts instead of computing
        # the ~524k-bit central coefficient and hitting the integer-to-decimal
        # digit limit.
        assert "Exceeds the limit" not in message
        assert f"{MAX_EXPLICIT_CODE_LENGTH} coordinates * {weight + 1} words" in message

    def test_constant_weight_owner_rejects_at_the_immediate_entry_boundary(
        self,
    ) -> None:
        ConstantWeightRequest.model_validate({"length": 101, "weight": 2})
        request = ConstantWeightRequest.model_validate({"length": 102, "weight": 2})
        with pytest.raises(ValueError) as exc_info:
            constant_weight_code(request.length, request.weight)
        assert (
            error_code(exc_info.value) == "nonlinear_code.constant_weight_not_admitted"
        )
        request = ConstantWeightRequest.model_validate(
            {
                "length": MAX_EXPLICIT_CODE_LENGTH,
                "weight": MAX_EXPLICIT_CODE_LENGTH // 2,
            }
        )
        with pytest.raises(ValueError) as exc_info:
            constant_weight_code(request.length, request.weight)
        assert (
            error_code(exc_info.value) == "nonlinear_code.constant_weight_not_admitted"
        )


class TestCanonicalConsumers:
    def test_constant_weight_generator_is_source_bound(self) -> None:
        result = constant_weight_code(4, 2)
        assert result.length == 4
        assert result.weight == 2
        assert result.count == 6
        assert all(sum(word) == 2 for word in result.code.codewords)

    def test_constant_weight_admission_derives_the_work_from_length_and_weight(
        self,
    ) -> None:
        zero = constant_weight_code(64, 0)
        assert zero.count == 1
        assert zero.code.codewords == ((0,) * 64,)
        unit = constant_weight_code(64, 1)
        assert unit.count == 64
        assert all(sum(word) == 1 for word in unit.code.codewords)
        wide = constant_weight_code(17, 8)
        assert wide.count == 24310
        assert all(sum(word) == 8 for word in wide.code.codewords)
        serialized = wide.model_dump(mode="json")
        replayed = ConstantWeightResult.model_validate_json(json.dumps(serialized))
        assert replayed.code == wide.code
        axis = constant_weight_code(MAX_EXPLICIT_CODE_LENGTH, 0)
        assert axis.count == 1
        assert axis.code.codewords == ((0,) * MAX_EXPLICIT_CODE_LENGTH,)

    def test_constant_weight_admission_rejects_central_binomial_work(self) -> None:
        request = ConstantWeightRequest.model_validate({"length": 64, "weight": 32})
        with pytest.raises(ValueError) as exc_info:
            constant_weight_code(request.length, request.weight)
        assert (
            error_code(exc_info.value) == "nonlinear_code.constant_weight_not_admitted"
        )
        properties = ConstantWeightRequest.model_json_schema()["properties"]
        assert properties["length"]["maximum"] == MAX_EXPLICIT_CODE_LENGTH

    def test_zero_coordinate_generator_returns_the_sole_empty_word(self) -> None:
        result = constant_weight_code(0, 0)
        assert result.length == result.weight == 0
        assert result.count == 1
        assert result.code == ExplicitBinaryCode(length=0, codewords=((),))

        serialized_code = result.model_dump(mode="json")["code"]
        code = ExplicitBinaryCode.model_validate(deepcopy(serialized_code))
        explicit = explicit_profile(code)
        constant = constant_weight_profile(code)
        supports = to_set_system(code)
        assert explicit.source == constant.source == result.code
        assert explicit.weight_distribution == (1,)
        assert constant.intersection_histogram == (0,)
        assert supports.members == ((),)


class TestSerializedClaimVerifiers:
    def test_word_distance_round_trip_and_forged_distance(self) -> None:
        result = word_distance((1, 1, 0, 0), (1, 0, 1, 0))
        assert verify_word_distance(
            WordDistanceResult.model_validate_json(result.model_dump_json())
        )
        forged = result.model_dump(mode="json")
        forged["distance"] = 1
        assert not verify_word_distance(WordDistanceResult.model_validate(forged))
        forged = result.model_dump(mode="json")
        forged["support_intersection"] = 0
        assert not verify_word_distance(WordDistanceResult.model_validate(forged))

    def test_witness_bound_to_code_and_forged_binding(self) -> None:
        code = _code((0, 0), (0, 1), (1, 1))
        profile = explicit_profile(code)
        assert profile.minimum_distance_witness is not None
        assert verify_distance_witness(code, profile.minimum_distance_witness)
        assert verify_explicit_profile(
            ExplicitProfileResult.model_validate_json(profile.model_dump_json())
        )
        other = _code((0, 0), (1, 1))
        assert not verify_distance_witness(other, profile.minimum_distance_witness)
        forged = profile.minimum_distance_witness.model_dump(mode="json")
        forged["distance"] = (profile.minimum_distance or 0) + 1
        assert not verify_distance_witness(
            code, BinaryCodeDistanceWitness.model_validate(forged)
        )

    def test_profile_extrema_without_pairs_have_no_witnesses(self) -> None:
        code = _code(length=3)
        profile = explicit_profile(code)
        assert profile.pair_count == 0
        assert verify_explicit_profile(profile)

    def test_constant_weight_profile_checks_weight_and_extrema(self) -> None:
        code = constant_weight_code(4, 2).code
        profile = constant_weight_profile(code)
        assert verify_constant_weight_profile(profile)
        forged = profile.model_dump(mode="json")
        forged["weight"] = 3
        assert not verify_constant_weight_profile(
            ConstantWeightProfileResult.model_validate(forged)
        )

    def test_profile_verifiers_reject_redistributed_histogram_bins(self) -> None:
        explicit = explicit_profile(_code((0, 0, 0), (0, 0, 1), (1, 1, 1)))
        forged = explicit.model_dump(mode="json")
        forged["weight_distribution"][0] -= 1
        forged["weight_distribution"][1] += 1
        assert not verify_explicit_profile(ExplicitProfileResult.model_validate(forged))

        forged = explicit.model_dump(mode="json")
        forged["distance_histogram"][1] -= 1
        forged["distance_histogram"][2] += 1
        assert not verify_explicit_profile(ExplicitProfileResult.model_validate(forged))

        constant = constant_weight_profile(constant_weight_code(4, 2).code)
        forged = constant.model_dump(mode="json")
        forged["distance_histogram"][2] -= 1
        forged["distance_histogram"][4] += 1
        assert not verify_constant_weight_profile(
            ConstantWeightProfileResult.model_validate(forged)
        )

        forged = constant.model_dump(mode="json")
        forged["intersection_histogram"][0] -= 1
        forged["intersection_histogram"][1] += 1
        assert not verify_constant_weight_profile(
            ConstantWeightProfileResult.model_validate(forged)
        )


@pytest.mark.parametrize("length", range(1, 7))
def test_weight_layers_bind_all_profile_axes(length: int) -> None:
    for weight in range(length + 1):
        generated = constant_weight_code(length, weight)
        assert len(generated.code.codewords) == comb(length, weight)
        explicit = explicit_profile(generated.code)
        constant = constant_weight_profile(generated.code)
        for field in ("length", "cardinality", "pair_count"):
            assert not verify_explicit_profile(
                explicit.model_copy(update={field: True})
            )
            assert not verify_constant_weight_profile(
                constant.model_copy(update={field: True})
            )
        forged = generated.model_dump(mode="json")
        forged["weight"] = (weight + 1) % (length + 1)
        with pytest.raises(ValidationError):
            ConstantWeightResult.model_validate(forged)


@pytest.mark.parametrize("nonbit", (2, 3, -1, True))
def test_native_distance_refuses_nonbinary_coordinates(nonbit: int) -> None:
    with pytest.raises(OperationDomainValidationError):
        word_distance((nonbit,), (1,))
