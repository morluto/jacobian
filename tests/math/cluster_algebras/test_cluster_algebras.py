"""Tests for cluster algebra operations."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from pydantic import ValidationError
from tests.error_assertions import error_code

from jacobian.canonical import encode_strict_json
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.cluster_algebras import g_vectors, mutate_seed, verify_g_vectors
from jacobian.math.cluster_algebras._models import (
    ExchangeMatrix,
    GVectorRequest,
    GVectorResult,
    SeedMutationRequest,
    SeedMutationResult,
)
from jacobian.math.cluster_algebras._tools import _run_g_vectors, _run_seed_mutation


def em(
    n: int,
    entries: Sequence[Sequence[int]],
    symmetrizer: Sequence[int],
) -> ExchangeMatrix:
    """Build an ExchangeMatrix from native integers."""
    return ExchangeMatrix(
        n=n,
        entries=tuple(tuple(row) for row in entries),
        symmetrizer=tuple(symmetrizer),
    )


class TestSeedMutation:
    """Test cluster seed mutation."""

    @pytest.mark.parametrize("index", [0, 1])
    def test_a2_mutation_reverses_the_arrow_and_is_involutive(self, index: int) -> None:
        b = em(2, ((0, 1), (-1, 0)), (1, 1))
        result = _run_seed_mutation(
            SeedMutationRequest(exchange_matrix=b, mutation_index=index)
        )
        assert result.source_exchange_matrix == b
        assert result.mutation_index == index
        assert result.exchange_matrix.entries == ((0, -1), (1, 0))
        assert mutate_seed(result.exchange_matrix, index).exchange_matrix == b

    def test_mutation_matches_hand_fomin_zelevinsky_update(self) -> None:
        """An off-axis entry gains exactly the positive product term."""
        b = em(3, ((0, 2, -1), (-2, 0, 3), (1, -3, 0)), (1, 1, 1))
        result = _run_seed_mutation(
            SeedMutationRequest(exchange_matrix=b, mutation_index=1)
        )
        assert result.exchange_matrix.entries == (
            (0, -2, 5),
            (2, 0, -3),
            (-5, 3, 0),
        )

    def test_3x3_mutation(self) -> None:
        """Mutate a 3x3 skew-symmetric matrix."""
        b = em(
            3,
            (
                (0, 1, 0),
                (-1, 0, 0),
                (0, 0, 0),
            ),
            (1, 1, 1),
        )
        result = _run_seed_mutation(
            SeedMutationRequest(exchange_matrix=b, mutation_index=1)
        )
        assert result.exchange_matrix.entries == ((0, -1, 0), (1, 0, 0), (0, 0, 0))

    def test_invalid_mutation_index(self) -> None:
        """Mutation index out of range should fail."""
        b = em(2, ((0, 1), (-1, 0)), (1, 1))
        request = SeedMutationRequest(exchange_matrix=b, mutation_index=2)
        with pytest.raises(OperationDomainValidationError) as caught:
            _run_seed_mutation(request)
        assert caught.value.errors()[0]["loc"] == ("mutation_index",)
        assert caught.value.errors()[0]["type"] == "cluster_algebra.mutation_index"

    def test_skew_symmetrizable(self) -> None:
        """A non-skew-symmetrizable matrix should fail."""
        matrix = em(2, ((0, 1), (1, 0)), (1, 1))
        with pytest.raises(OperationDomainValidationError) as exc_info:
            _run_seed_mutation(
                SeedMutationRequest(exchange_matrix=matrix, mutation_index=0)
            )
        assert (
            exc_info.value.errors()[0]["type"] == "cluster_algebra.skew_symmetrizable"
        )

    @pytest.mark.parametrize("weights", [(0, 2), (1, -1)])
    def test_nonpositive_symmetrizer_rejected(self, weights: tuple[int, int]) -> None:
        with pytest.raises(ValidationError) as exc_info:
            em(2, ((0, 1), (-1, 0)), weights)
        assert error_code(exc_info.value) == "cluster_algebra.symmetrizer_positive"


def test_native_surface_accepts_exchange_matrix_value() -> None:
    matrix = em(2, ((0, 1), (-1, 0)), (1, 1))

    assert mutate_seed(matrix, 0).exchange_matrix.entries == (
        (0, -1),
        (1, 0),
    )
    assert g_vectors(matrix).g_matrix == ((1, 0), (0, 1))


class TestCoefficientBounds:
    """Admitted seeds derive their mutation budget from their own entries."""

    def test_mutation_result_is_admissible_as_next_input(self) -> None:
        # A valid mutation output composes back into the same operation.
        edge = 10**63
        b = em(
            3,
            (
                (0, edge, 0),
                (-edge, 0, edge),
                (0, -edge, 0),
            ),
            (1, 1, 1),
        )
        result = _run_seed_mutation(
            SeedMutationRequest(exchange_matrix=b, mutation_index=1)
        )
        assert abs(result.exchange_matrix.entries[0][2]) == edge * edge
        composed = SeedMutationRequest(
            exchange_matrix=result.exchange_matrix, mutation_index=1
        )
        assert _run_seed_mutation(composed).exchange_matrix.entries == b.entries

    def test_involutive_mutation_near_ceiling_admitted(self) -> None:
        # b01=10**64, b12=6*10**64, b02=10**128 mutates to b'02=7*10**128;
        # resubmitting that result must be admitted because the signed update
        # returns b''02=7*10**128 - 6*10**128 = 10**128, not 13*10**128.
        e = 10**64
        b = em(
            3,
            (
                (0, e, 10**128),
                (-e, 0, 6 * e),
                (-(10**128), -6 * e, 0),
            ),
            (1, 1, 1),
        )
        once = _run_seed_mutation(
            SeedMutationRequest(exchange_matrix=b, mutation_index=1)
        )
        assert once.exchange_matrix.entries[0][2] == 7 * 10**128
        involuted = _run_seed_mutation(
            SeedMutationRequest(exchange_matrix=once.exchange_matrix, mutation_index=1)
        )
        assert involuted.exchange_matrix.entries == b.entries

    def test_request_rejects_mutation_exceeding_representation_ceiling(self) -> None:
        edge = 10**100
        b = em(
            3,
            (
                (0, edge, 0),
                (-edge, 0, edge),
                (0, -edge, 0),
            ),
            (1, 1, 1),
        )
        request = SeedMutationRequest(exchange_matrix=b, mutation_index=1)
        with pytest.raises(OperationDomainValidationError) as caught:
            _run_seed_mutation(request)
        assert caught.value.errors()[0]["loc"] == ("exchange_matrix",)
        assert caught.value.errors()[0]["type"] == "cluster_algebra.mutation_bounded"

    def test_request_accepts_large_entries_under_negation_only_mutation(self) -> None:
        edge = 10**129 - 1
        b = em(2, ((0, edge), (-edge, 0)), (1, 1))
        result = _run_seed_mutation(
            SeedMutationRequest(exchange_matrix=b, mutation_index=0)
        )
        assert result.exchange_matrix.entries == ((0, -edge), (edge, 0))

    def test_mutation_near_bound_stays_within_result_ceiling(self) -> None:
        # Mutating a path matrix at the middle index forms an entry of
        # magnitude ~N^2; it must remain an admissible exchange matrix.
        edge = 10**63
        b = em(
            3,
            (
                (0, edge, 0),
                (-edge, 0, edge),
                (0, -edge, 0),
            ),
            (1, 1, 1),
        )
        result = _run_seed_mutation(
            SeedMutationRequest(exchange_matrix=b, mutation_index=1)
        )
        mutated = result.exchange_matrix.entries[0][2]
        assert abs(mutated) == edge * edge
        assert abs(mutated) < 10**129

    def test_rejects_symmetrizer_beyond_bound(self) -> None:
        # A zero row-pair keeps the matrix skew-symmetrizable so the
        # symmetrizer bound is what rejects the seed.
        with pytest.raises(ValidationError) as exc_info:
            em(2, ((0, 0), (0, 0)), (1, 10**64))
        assert exc_info.value.errors()[0]["type"] == "exact_integer.digit_bound"

    def test_result_ceiling_rejects_oversized_entries(self) -> None:
        # Even skew-symmetrizable matrices cannot carry unbounded integers.
        # The native integer boundary enforces the same digit ceiling as JSON.
        beyond_schema = 10**500 - 1
        with pytest.raises(ValidationError):
            em(2, ((0, beyond_schema), (-1, 0)), (1, 1))
        at_schema_cap = 10**129
        with pytest.raises(ValidationError) as exc_info:
            em(2, ((0, at_schema_cap), (-1, 0)), (1, 1))
        assert exc_info.value.errors()[0]["type"] == "exact_integer.digit_bound"

    def test_seventeen_by_seventeen_zero_matrix_is_admitted(self) -> None:
        # Work and output derive from cells times coefficient heights, not a
        # rank cap: 289 trivial updates returning a small exact matrix.
        n = 17
        b = em(n, tuple((0,) * n for _ in range(n)), (1,) * n)
        result = _run_seed_mutation(
            SeedMutationRequest(exchange_matrix=b, mutation_index=0)
        )
        assert result.exchange_matrix.entries == tuple((0,) * n for _ in range(n))

    def test_zero_matrix_beyond_cell_budget_rejected(self) -> None:
        n = 65  # 65**2 > MAX_EXCHANGE_CELLS even for an all-zero matrix
        with pytest.raises(ValidationError):
            em(n, tuple((0,) * n for _ in range(n)), (1,) * n)

    def test_gvector_request_accepts_representable_coefficients(self) -> None:
        # The g-vector result is the identity, so any representable seed works.
        b = em(
            2,
            ((0, 10**64 + 1), (-(10**64 + 1), 0)),
            (1, 1),
        )
        result = _run_g_vectors(GVectorRequest(exchange_matrix=b))
        assert result.g_matrix == ((1, 0), (0, 1))


class TestGVectorBinding:
    """Exact g-vector results must replay against their retained source."""

    def test_result_binds_to_source_and_convention(self) -> None:
        b = em(
            3,
            (
                (0, 1, 0),
                (-1, 0, 1),
                (0, -1, 0),
            ),
            (1, 1, 1),
        )
        result = _run_g_vectors(GVectorRequest(exchange_matrix=b))
        assert result.exchange_matrix == b
        assert result.g_matrix == ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        assert result.convention == "FOMIN_ZELEVINSKY"
        GVectorResult.model_validate(result.model_dump())

    def test_result_rejects_dimension_mismatch(self) -> None:
        b = em(2, ((0, 1), (-1, 0)), (1, 1))
        wrong_size = g_vectors(em(3, ((0, 0, 0),) * 3, (1, 1, 1))).g_matrix
        with pytest.raises(ValidationError) as exc_info:
            GVectorResult(exchange_matrix=b, g_matrix=wrong_size)
        assert exc_info.value.errors()[0]["type"] == "cluster_algebra.g_matrix_shape"

    def test_result_rejects_arbitrary_convention(self) -> None:
        b = em(2, ((0, 1), (-1, 0)), (1, 1))
        claim = g_vectors(b).model_dump()
        with pytest.raises(ValidationError) as exc:
            GVectorResult.model_validate({**claim, "convention": "anything"})
        assert exc.value.errors()[0]["loc"] == ("convention",)

    def test_forged_empty_payload_rejected(self) -> None:
        b = em(3, ((0, 1, 0), (-1, 0, 1), (0, -1, 0)), (1, 1, 1))
        with pytest.raises(ValidationError) as exc:
            GVectorResult.model_validate({"exchange_matrix": b, "g_matrix": ()})
        assert exc.value.errors()[0]["loc"][0] == "g_matrix"


class TestGVector:
    """Test g-vector computation."""

    def test_initial_g_vectors(self) -> None:
        """Initial g-vectors should be the identity."""
        b = em(2, ((0, 1), (-1, 0)), (1, 1))
        result = _run_g_vectors(GVectorRequest(exchange_matrix=b))
        assert result.g_matrix == ((1, 0), (0, 1))

    def test_3x3_g_vectors(self) -> None:
        """g-vectors for a 3x3 seed should be identity."""
        b = em(
            3,
            (
                (0, 1, 0),
                (-1, 0, 0),
                (0, 0, 0),
            ),
            (1, 1, 1),
        )
        result = _run_g_vectors(GVectorRequest(exchange_matrix=b))
        assert result.g_matrix == ((1, 0, 0), (0, 1, 0), (0, 0, 1))


class TestCanonicalIntegers:
    def test_mutated_coefficients_round_trip_as_canonical_integers(self) -> None:
        """N=10**8 path mutation squares an entry to 10**16 > 2**53-1.

        Coefficients remain canonical integer strings across typed round trips.
        """
        n = 10**8
        b = em(
            3,
            ((0, n, 0), (-n, 0, n), (0, -n, 0)),
            (1, 1, 1),
        )
        result = _run_seed_mutation(
            SeedMutationRequest(exchange_matrix=b, mutation_index=1)
        )
        payload = result.model_dump(mode="json")
        assert payload["exchange_matrix"]["entries"][0][2] == str(n * n)
        assert (
            SeedMutationResult.model_validate_json(encode_strict_json(payload))
            == result
        )

    def test_entries_are_canonical_integer_strings(self) -> None:
        b = ExchangeMatrix(
            n=2,
            entries=((0, 1), (-1, 0)),
            symmetrizer=(1, 1),
        )
        assert b.entries == ((0, 1), (-1, 0))
        assert b.model_dump()["entries"] == ((0, 1), (-1, 0))


def test_g_vector_claim_rechecks_serialized_exchange_matrix_law() -> None:
    import json

    valid = ExchangeMatrix(n=2, entries=((0, 1), (-1, 0)), symmetrizer=(1, 1))
    claim = g_vectors(valid)
    wire = claim.model_dump(mode="json")
    wire["exchange_matrix"]["entries"][1][0] = "1"
    decoded = type(claim).model_validate_json(json.dumps(wire))
    assert not verify_g_vectors(decoded)
