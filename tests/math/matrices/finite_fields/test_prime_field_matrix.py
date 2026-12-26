"""Tests for prime-field matrix operations."""

from collections.abc import Callable
from itertools import product
from typing import cast

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.matrices.finite_fields import verify_rank, verify_rref
from jacobian.math.matrices.finite_fields._models import (
    PrimeFieldMatrixRankResult,
    PrimeFieldMatrixRequest,
    PrimeFieldNullspaceResult,
    PrimeFieldRrefResult,
)
from jacobian.math.matrices.finite_fields._tools import (
    compute_nullspace,
    compute_rank,
    compute_rref,
)
from jacobian.math.matrices.finite_fields.linear_algebra import PrimeFieldMatrix


@pytest.mark.parametrize(
    ("entries", "columns"),
    [((), 3), (((), ()), 0), ((), 0), (((0,),), 1), (((1, 2), (2, 4)), 2)],
)
def test_serialized_rank_and_rref_claims(
    entries: tuple[tuple[int, ...], ...], columns: int
) -> None:
    request = PrimeFieldMatrixRequest(
        matrix=PrimeFieldMatrix(prime=5, entries=entries, columns=columns)
    )
    rank_claim = PrimeFieldMatrixRankResult.model_validate_json(
        compute_rank(request).model_dump_json()
    )
    reduced_claim = PrimeFieldRrefResult.model_validate_json(
        compute_rref(request).model_dump_json()
    )
    assert verify_rank(rank_claim)
    assert verify_rref(reduced_claim)


def test_forged_rank_and_rref_claims_are_checked_explicitly() -> None:
    request = pfm(prime=2, entries=((0, 0),))
    rank_payload = compute_rank(request).model_dump(mode="json")
    rank_payload["rank"] = 1
    assert not verify_rank(PrimeFieldMatrixRankResult.model_validate(rank_payload))

    payload = compute_rref(request).model_dump(mode="json")
    payload.update(rank=1, pivot_columns=[0])
    payload["rref_matrix"]["entries"] = [[1, 0]]
    assert not verify_rref(PrimeFieldRrefResult.model_validate(payload))

    source = pfm(prime=2, entries=((1, 0),))
    payload = compute_rref(source).model_dump(mode="json")
    payload["pivot_columns"] = [1]
    assert not verify_rref(PrimeFieldRrefResult.model_validate(payload))


def test_rank_and_rref_decoding_does_not_admit_composite_field() -> None:
    request = pfm(prime=4, entries=((0,),))
    claim = PrimeFieldMatrixRankResult.model_validate_json(
        PrimeFieldMatrixRankResult(prime=4, source=request, rank=0).model_dump_json()
    )
    with pytest.raises(OperationDomainValidationError):
        verify_rank(claim)


def pfm(prime: int, entries: tuple[tuple[int, ...], ...]) -> PrimeFieldMatrixRequest:
    """Build a request from raw rows using the canonical matrix value."""
    return PrimeFieldMatrixRequest(
        matrix=PrimeFieldMatrix(
            prime=prime,
            entries=entries,
            columns=len(entries[0]) if entries else 0,
        )
    )


def assert_error_type(
    exc_info: pytest.ExceptionInfo[ValidationError], expected: str
) -> None:
    """Assert a stable Pydantic error code without matching prose."""
    assert any(error["type"] == expected for error in exc_info.value.errors())


class TestRank:
    def test_flint_operations_execute_above_previous_axis_limit(self) -> None:
        """All three FLINT kernels execute beyond the former 256-axis cap."""
        prime = 65_537
        rows = 256
        columns = 257
        entries = tuple(
            tuple(
                int(column == row or column == columns - 1) for column in range(columns)
            )
            for row in range(rows)
        )
        request = pfm(prime=prime, entries=entries)

        assert compute_rank(request).rank == rows
        rref_result = compute_rref(request)
        assert rref_result.rref_matrix.entries == entries
        assert rref_result.pivot_columns == tuple(range(rows))
        nullspace_result = compute_nullspace(request)
        expected_vector = (prime - 1,) * rows + (1,)
        assert nullspace_result.nullspace_matrix.entries == (expected_vector,)

    def test_maximum_dense_rref_and_nullspace_output_are_exact(self) -> None:
        dimension = 1_024
        zero_row = (0,) * dimension
        dense_zero = (zero_row,) * dimension
        request = pfm(prime=2, entries=dense_zero)
        rref_result = compute_rref(request)
        assert rref_result.rref_matrix.entries == dense_zero
        assert rref_result.pivot_columns == ()

        empty_request = PrimeFieldMatrixRequest(
            matrix=PrimeFieldMatrix(prime=2, entries=(), columns=dimension)
        )
        nullspace_result = compute_nullspace(empty_request)
        assert nullspace_result.nullity == dimension
        assert all(
            sum(vector) == 1 and vector[index] == 1
            for index, vector in enumerate(nullspace_result.nullspace_matrix.entries)
        )

    @pytest.mark.parametrize(
        ("prime", "entries", "expected"),
        [
            (2, ((1, 0, 0), (0, 1, 0), (0, 0, 1)), 3),
            (2_147_483_647, ((1, 0, 0), (0, 1, 0), (0, 0, 1)), 3),
            (5, ((1, 2, 3), (4, 0, 1), (0, 0, 0)), 2),
            (7, ((1, 2, 3), (2, 4, 6), (1, 0, 1)), 2),
            (2, ((1, 0), (0, 1), (1, 1)), 2),
            (2, ((1, 0, 1), (0, 1, 1)), 2),
            # The same determinant -2 vanishes only in characteristic two.
            (2, ((1, 1, 0), (1, 0, 1), (0, 1, 1)), 2),
            (3, ((1, 1, 0), (1, 0, 1), (0, 1, 1)), 3),
            (3, ((2, 0), (0, 2)), 2),
        ],
    )
    def test_rank_and_source(
        self, prime: int, entries: tuple[tuple[int, ...], ...], expected: int
    ) -> None:
        result = compute_rank(pfm(prime, entries))
        assert result.rank == expected
        assert result.prime == prime
        assert result.source.matrix.entries == entries

    def test_empty_entries_with_explicit_columns_accepted(self) -> None:
        """The canonical empty matrix composes as a bounded request.

        Full-rank nullspace producers return `PrimeFieldMatrix(entries=(),
        columns=n)`; that value must enter rank, RREF, and nullspace
        unchanged instead of being rejected as non-composable.
        """
        empty = PrimeFieldMatrix(prime=5, entries=(), columns=3)
        req = PrimeFieldMatrixRequest(matrix=empty)
        assert compute_rank(req).rank == 0
        rref_result = compute_rref(req)
        assert rref_result.rref_matrix.entries == ()
        assert rref_result.pivot_columns == ()
        assert rref_result.rank == 0
        ns_result = compute_nullspace(req)
        # The nullspace of a 0x3 system is all of GF(5)^3.
        assert ns_result.nullity == 3
        assert ns_result.nullspace_matrix.entries == ((1, 0, 0), (0, 1, 0), (0, 0, 1))

    def test_full_rank_nullspace_value_feeds_all_consumers(self) -> None:
        """Relay scenario from review: the empty nullspace basis is a request."""
        source = PrimeFieldMatrix(prime=5, entries=((1, 2), (3, 4)), columns=2)
        ns_result = compute_nullspace(PrimeFieldMatrixRequest(matrix=source))
        assert ns_result.nullspace_matrix.entries == ()
        basis_request = PrimeFieldMatrixRequest(matrix=ns_result.nullspace_matrix)
        assert compute_rank(basis_request).rank == 0
        relayed_ns = compute_nullspace(basis_request)
        assert relayed_ns.nullspace_matrix.columns == 2
        assert relayed_ns.nullity == 2


@pytest.mark.parametrize(
    ("prime", "entries", "reduced", "pivots"),
    [
        (2, ((1, 0), (0, 1)), ((1, 0), (0, 1)), (0, 1)),
        (
            2,
            ((1, 0, 1), (0, 1, 1), (1, 1, 0)),
            ((1, 0, 1), (0, 1, 1), (0, 0, 0)),
            (0, 1),
        ),
        (3, ((1, 1), (1, 1)), ((1, 1), (0, 0)), (0,)),
        (5, ((3, 1), (2, 4)), ((1, 2), (0, 0)), (0,)),
        (
            11,
            ((1, 2, 3), (4, 5, 6), (7, 8, 9)),
            ((1, 0, 10), (0, 1, 2), (0, 0, 0)),
            (0, 1),
        ),
    ],
)
def test_reduced_rows_and_pivots(
    prime: int,
    entries: tuple[tuple[int, ...], ...],
    reduced: tuple[tuple[int, ...], ...],
    pivots: tuple[int, ...],
) -> None:
    result = compute_rref(pfm(prime, entries))
    assert result.rref_matrix.entries == reduced
    assert result.pivot_columns == pivots
    assert result.rank == len(pivots)


@pytest.mark.parametrize(
    ("prime", "entries"),
    [
        (2, ((1, 0), (0, 1))),
        (2, ((1, 0, 1), (0, 1, 1))),
        (2, ((0, 0), (0, 0))),
        (5, ((1, 2, 3, 1), (4, 1, 0, 2))),
        (3, ((1, 0, 1), (0, 1, 1), (1, 1, 2))),
    ],
)
def test_basis_spans_the_entire_right_kernel(
    prime: int, entries: tuple[tuple[int, ...], ...]
) -> None:
    request = pfm(prime, entries)
    width = len(entries[0])
    result = compute_nullspace(request)
    basis = result.nullspace_matrix.entries
    assert result.nullity == len(basis) == width - compute_rank(request).rank
    assert all(0 <= x < prime for row in basis for x in row)
    kernel = {
        v
        for v in product(range(prime), repeat=width)
        if all(
            sum(a * b for a, b in zip(row, v, strict=True)) % prime == 0
            for row in entries
        )
    }
    assert len(kernel) == prime ** len(basis)
    assert {
        tuple(
            sum(c * row[j] for c, row in zip(weights, basis, strict=True)) % prime
            for j in range(width)
        )
        for weights in product(range(prime), repeat=len(basis))
    } == kernel


class TestRequestValidation:
    def test_non_prime_rejected(self) -> None:
        """4 is not prime."""
        with pytest.raises(OperationDomainValidationError):
            compute_rank(pfm(prime=4, entries=((1, 0), (0, 1))))

    def test_jagged_rows_rejected(self) -> None:
        """Rows of different lengths should raise."""
        with pytest.raises(ValidationError):
            pfm(prime=2, entries=((1, 0, 1), (0, 1)))

    def test_negative_entry_rejected(self) -> None:
        """Negative entries are not canonical residues."""
        with pytest.raises(ValidationError):
            pfm(prime=2, entries=((-1, 0), (0, 1)))

    def test_entry_ge_prime_rejected(self) -> None:
        """Entries >= prime are not canonical."""
        with pytest.raises(ValidationError):
            pfm(prime=2, entries=((2, 0), (0, 1)))

    def test_canonical_object_composition_cannot_bypass_prime_bound(self) -> None:
        """Python-mode composition must not smuggle an out-of-domain field
        past the request bound: the request model owns the MAX_PRIME bound."""
        canonical = PrimeFieldMatrix(prime=2**127 - 1, entries=((1,),), columns=1)
        with pytest.raises(ValidationError):
            PrimeFieldMatrixRequest(matrix=canonical)


class TestResultStructure:
    @pytest.mark.parametrize("compute", [compute_rank, compute_rref, compute_nullspace])
    def test_result_round_trip_and_field_binding(
        self,
        compute: Callable[
            [PrimeFieldMatrixRequest],
            PrimeFieldMatrixRankResult
            | PrimeFieldRrefResult
            | PrimeFieldNullspaceResult,
        ],
    ) -> None:
        request = pfm(prime=5, entries=((1, 2, 3), (2, 4, 1)))
        result = compute(request)
        payload = result.model_dump()
        assert type(result).model_validate(payload) == result
        with pytest.raises(ValidationError) as exc_info:
            type(result).model_validate({**payload, "prime": 3})
        assert_error_type(exc_info, "prime_field_matrix.result.source_prime")

    def test_producer_executes_rank_kernel_once(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import jacobian.math.matrices.finite_fields.operations as operations

        calls = 0
        original_rank = cast(Callable[[PrimeFieldMatrix], int], operations.matrix_rank)

        def observed_rank(matrix: PrimeFieldMatrix) -> int:
            nonlocal calls
            calls += 1
            return original_rank(matrix)

        monkeypatch.setattr(operations, "matrix_rank", observed_rank)
        assert compute_rank(pfm(prime=2, entries=((1, 0), (0, 1)))).rank == 2
        assert calls == 1


class TestCanonicalValueComposition:
    def test_oversized_prime_rejected_before_construction(self) -> None:
        """A huge characteristic is bounded before primality work."""
        with pytest.raises(ValidationError) as exc_info:
            PrimeFieldMatrixRequest.model_validate(
                {
                    "matrix": {
                        # A ~3,000-digit Mersenne-style prime fits an int but
                        # must be rejected before any isprime/modular work.
                        "prime": 2**9941 - 1,
                        "entries": [[1]],
                        "columns": 1,
                    }
                }
            )
        assert_error_type(exc_info, "prime_field_matrix.request.prime_bound")

    def test_rref_and_nullspace_results_feed_rank_unchanged(self) -> None:
        """The canonical result matrices compose into consumers unchanged."""
        request = pfm(prime=5, entries=((1, 2), (2, 4)))
        rref_result = compute_rref(request)
        assert (
            compute_rank(PrimeFieldMatrixRequest(matrix=rref_result.rref_matrix)).rank
            == 1
        )
        ns_result = compute_nullspace(request)
        assert ns_result.nullity == 1
        relayed = PrimeFieldNullspaceResult.model_validate(ns_result.model_dump())
        assert relayed.nullspace_matrix == ns_result.nullspace_matrix
        assert (
            compute_rank(
                PrimeFieldMatrixRequest(matrix=ns_result.nullspace_matrix)
            ).rank
            == 1
        )
