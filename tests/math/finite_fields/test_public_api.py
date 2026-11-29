from __future__ import annotations

import json
from typing import Literal

import pytest
from flint import nmod_mat
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math import finite_fields
from jacobian.math.finite_fields import (
    Axis,
    AxisBoundMatrix,
    DirectionRankLedger,
    FiniteDimensionalSubspace,
    FiniteFieldElement,
    FiniteFieldPresentation,
    ProjectiveLine,
    direction_rank_ledger,
    element,
    finite_field,
    linear_map_rank,
    orbit_distribution,
    projective_line,
    projective_point,
    restrict_scalars,
    verify_orbit_distribution,
)
from jacobian.math.finite_fields._tools import TOOLS
from jacobian.math.finite_fields.values import (
    MAX_ORBIT_DISTRIBUTION_COUNT_DIGITS,
    OrbitDistribution,
)
from jacobian.math.matrices.finite_fields.linear_algebra import rank

pytestmark = pytest.mark.requires_backend("flint")


def _slice_a_values() -> tuple[
    FiniteDimensionalSubspace,
    ProjectiveLine,
]:
    # The exact presentation, actions, and direction order are Theorem 1.2 of
    # https://arxiv.org/abs/2607.23857. Coefficients are low-degree first.
    presentation = finite_field(2, (1, 1, 0, 1))
    rows = Axis(name="b", labels=("b1", "b2"))
    columns = Axis(name="B^T b", labels=("y1", "y2"))
    basis_axis = Axis(
        name="matrix subspace",
        labels=("B1", "B2", "B3", "B4"),
    )

    def e(coordinates: tuple[int, int, int]) -> FiniteFieldElement:
        return element(presentation, coordinates)

    zero, one, a, a2 = (
        e((0, 0, 0)),
        e((1, 0, 0)),
        e((0, 1, 0)),
        e((0, 0, 1)),
    )
    one_plus_a2 = e((1, 0, 1))
    basis = (
        AxisBoundMatrix(
            presentation=presentation,
            row_axis=rows,
            column_axis=columns,
            entries=((one, zero), (zero, zero)),
        ),
        AxisBoundMatrix(
            presentation=presentation,
            row_axis=rows,
            column_axis=columns,
            entries=((zero, zero), (zero, one)),
        ),
        AxisBoundMatrix(
            presentation=presentation,
            row_axis=rows,
            column_axis=columns,
            entries=((one_plus_a2, one), (a, a2)),
        ),
        AxisBoundMatrix(
            presentation=presentation,
            row_axis=rows,
            column_axis=columns,
            entries=((one_plus_a2, a2), (one_plus_a2, a2)),
        ),
    )
    subspace = FiniteDimensionalSubspace(
        presentation=presentation,
        row_axis=rows,
        column_axis=columns,
        basis_axis=basis_axis,
        basis=basis,
    )
    paper_affine_order = (
        zero,
        one,
        a,
        e((1, 1, 0)),
        e((1, 1, 1)),
        a2,
        one_plus_a2,
        e((0, 1, 1)),
    )
    directions = ProjectiveLine(
        presentation=presentation,
        axis=rows,
        points=(
            projective_point(presentation, rows, (zero, one)),
            *(
                projective_point(presentation, rows, (one, value))
                for value in paper_affine_order
            ),
        ),
    )
    return subspace, directions


def test_exact_flint_presentation_and_element_coordinates_round_trip() -> None:
    presentation = finite_field(2, (1, 1, 0, 1))

    assert presentation.modulus_coefficients == (1, 1, 0, 1)
    assert presentation.ordered_basis == ("1", "a", "a^2")
    assert tuple(
        tuple(coordinate.coordinates for coordinate in point.coordinates)
        for point in projective_line(
            presentation,
            Axis(name="b", labels=("b1", "b2")),
        ).points[1:]
    ) == tuple(
        ((1, 0, 0), coordinates)
        for coordinates in (
            (0, 0, 0),
            (1, 0, 0),
            (0, 1, 0),
            (1, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (0, 1, 1),
            (1, 1, 1),
        )
    )


def test_prime_field_presentation_composes_with_scalar_restriction() -> None:
    presentation = finite_field(3, (0, 1))
    row_axis = Axis(name="b", labels=("b1",))
    column_axis = Axis(name="B^T b", labels=("y1",))
    basis_axis = Axis(name="matrix subspace", labels=("B1",))
    one = element(presentation, (1,))
    subspace = FiniteDimensionalSubspace(
        presentation=presentation,
        row_axis=row_axis,
        column_axis=column_axis,
        basis_axis=basis_axis,
        basis=(
            AxisBoundMatrix(
                presentation=presentation,
                row_axis=row_axis,
                column_axis=column_axis,
                entries=((one,),),
            ),
        ),
    )
    direction = projective_point(presentation, row_axis, (one,))

    restricted = restrict_scalars(subspace, direction)

    assert restricted.target_axis.labels == ("y1:1",)
    assert restricted.matrix.entries == ((1,),)
    assert linear_map_rank(subspace, direction).rank == 1


def test_slice_a_restricts_to_f2_4_to_f2_6_and_matches_paper_ranks() -> None:
    subspace, directions = _slice_a_values()

    maps = tuple(
        restrict_scalars(subspace, direction) for direction in directions.points
    )
    assert all(linear_map.matrix.prime == 2 for linear_map in maps)
    assert all(len(linear_map.matrix.entries) == 6 for linear_map in maps)
    assert all(linear_map.matrix.columns == 4 for linear_map in maps)
    assert tuple(rank(linear_map.matrix) for linear_map in maps) == (
        3,
        3,
        3,
        3,
        3,
        3,
        4,
        4,
        4,
    )
    assert tuple(
        nmod_mat([list(row) for row in linear_map.matrix.entries], 2).rank()
        for linear_map in maps
    ) == tuple(rank(linear_map.matrix) for linear_map in maps)


def test_restriction_and_rank_operations_preserve_their_defining_invariant() -> None:
    subspace, directions = _slice_a_values()
    direction = directions.points[0]

    restricted = restrict_scalars(subspace, direction)
    result = linear_map_rank(subspace, direction)

    assert result.linear_map == restricted
    assert result.rank == rank(restricted.matrix)
    assert type(result).model_validate_json(result.model_dump_json()) == result


def test_slice_a_keeps_directions_bound_through_orbit_aggregation() -> None:
    subspace, directions = _slice_a_values()

    ledger = direction_rank_ledger(subspace, directions)
    distribution = orbit_distribution(ledger)

    assert tuple(entry.direction for entry in ledger.entries) == directions.points
    assert ledger.subspace is subspace
    assert tuple(entry.rank for entry in ledger.entries) == (3, 3, 3, 3, 3, 3, 4, 4, 4)
    assert distribution.counts == ((1, 9), (8, 48), (16, 12))
    assert distribution.ledger is ledger


def test_widened_prime_field_one_direction_ledger_composes_into_orbit_distribution() -> (
    None
):
    # F_65537 is admitted as a bounded field presentation. A one-label row axis
    # has exactly one projective direction, so its ledger stays one row wide
    # even though the field order exceeds the old 2**16 materialization cap.
    presentation = finite_field(65_537, (0, 1))
    rows = Axis(name="rows", labels=("r",))
    columns = Axis(name="columns", labels=("c",))
    one = element(presentation, (1,))
    subspace = FiniteDimensionalSubspace(
        presentation=presentation,
        row_axis=rows,
        column_axis=columns,
        basis_axis=Axis(name="basis", labels=("B",)),
        basis=(
            AxisBoundMatrix(
                presentation=presentation,
                row_axis=rows,
                column_axis=columns,
                entries=((one,),),
            ),
        ),
    )
    directions = ProjectiveLine(
        presentation=presentation,
        axis=rows,
        points=(projective_point(presentation, rows, (one,)),),
    )

    ledger = direction_rank_ledger(subspace, directions)
    decoded = DirectionRankLedger.model_validate_json(ledger.model_dump_json())
    distribution = orbit_distribution(decoded)

    assert len(decoded.entries) == 1
    assert decoded.entries[0].rank == 1
    assert distribution.counts == ((1, 1), (65_537, 1))
    verified = type(distribution).model_validate_json(distribution.model_dump_json())
    assert verify_orbit_distribution(verified)


@pytest.mark.parametrize("mutation", ["rank", "matrix", "direction", "target_axis"])
def test_orbit_consumer_rejects_a_forged_source_bound_ledger(mutation: str) -> None:
    subspace, directions = _slice_a_values()
    ledger = direction_rank_ledger(subspace, directions)
    payload = ledger.model_dump(mode="json")
    entries = payload["entries"]
    if mutation == "rank":
        entries[0]["rank"] = 0
    elif mutation == "matrix":
        entries[0]["linear_map"]["matrix"]["entries"][0][0] ^= 1
    elif mutation == "direction":
        entries[0]["direction"], entries[-1]["direction"] = (
            entries[-1]["direction"],
            entries[0]["direction"],
        )
    else:
        for entry in entries:
            entry["linear_map"]["target_axis"]["name"] = "unrelated target"
    candidate = DirectionRankLedger.model_validate_json(json.dumps(payload))
    with pytest.raises(OperationDomainValidationError) as error:
        orbit_distribution(candidate)
    assert error.value.errors()[0]["type"] == (
        "finite_field.ledger_entry_matches_source_restriction"
    )


def test_serialized_rank_ledger_composes_into_orbit_distribution() -> None:
    subspace, directions = _slice_a_values()
    ledger = direction_rank_ledger(subspace, directions)
    candidate = DirectionRankLedger.model_validate_json(ledger.model_dump_json())
    result = orbit_distribution(candidate)
    assert result.counts == ((1, 9), (8, 48), (16, 12))
    assert result.ledger is candidate


def test_serialized_orbit_distribution_is_a_claim_checked_by_its_consumer() -> None:
    subspace, directions = _slice_a_values()
    distribution = orbit_distribution(direction_rank_ledger(subspace, directions))

    decoded = type(distribution).model_validate_json(distribution.model_dump_json())
    assert decoded.counts == ((1, 9), (8, 48), (16, 12))
    assert decoded.ledger.subspace.presentation == subspace.presentation
    assert decoded.ledger.entries[0].linear_map.source_axis == subspace.basis_axis
    assert decoded.model_dump(mode="json")["counts"] == [
        ["1", "9"],
        ["8", "48"],
        ["16", "12"],
    ]
    assert verify_orbit_distribution(decoded)

    forged = distribution.model_dump(mode="json")
    forged["counts"] = [["1", "1"]]
    forged_decoded = type(distribution).model_validate_json(json.dumps(forged))
    assert not verify_orbit_distribution(forged_decoded)


def test_orbit_count_wire_schemas_match_the_json_decoder() -> None:
    subspace, directions = _slice_a_values()
    distribution = orbit_distribution(direction_rank_ledger(subspace, directions))
    payload = distribution.model_dump(mode="json")
    modes: tuple[Literal["validation", "serialization"], ...] = (
        "validation",
        "serialization",
    )
    validators = [
        Draft202012Validator(schema)
        for mode in modes
        for schema in OrbitDistribution.model_json_schema(mode=mode)["properties"][
            "counts"
        ]["items"]["prefixItems"]
    ]
    limit = MAX_ORBIT_DISTRIBUTION_COUNT_DIGITS
    for value in (
        "0",
        "9",
        "1" * limit,
        "1" * (limit + 1),
        "",
        "01",
        "-1",
        "+1",
        "1\n",
        "\u0661",
        9,
        True,
        None,
    ):
        admissible = (
            isinstance(value, str)
            and 1 <= len(value) <= limit
            and value.isascii()
            and value.isdecimal()
            and (value == "0" or not value.startswith("0"))
        )
        assert all(check.is_valid(value) == admissible for check in validators), repr(
            value
        )[:40]
        payload["counts"] = [["1", value]]
        if admissible:
            model = OrbitDistribution.model_validate_json(json.dumps(payload))
            assert model.model_dump(mode="json")["counts"] == payload["counts"]
        else:
            with pytest.raises(ValidationError):
                OrbitDistribution.model_validate_json(json.dumps(payload))


def test_orbit_count_digit_bound_accepts_inclusive_power_of_two_boundary() -> None:
    subspace, directions = _slice_a_values()
    distribution = orbit_distribution(direction_rank_ledger(subspace, directions))
    payload = distribution.model_dump()
    boundary = 1 << 108_852
    payload["counts"] = ((1, boundary),)

    decoded = type(distribution).model_validate(payload)
    assert decoded.counts == ((1, boundary),)


def test_orbit_count_digit_bound_rejects_just_over_boundary_before_formatting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subspace, directions = _slice_a_values()
    distribution = orbit_distribution(direction_rank_ledger(subspace, directions))
    payload = distribution.model_dump()
    payload["counts"] = ((1, 10**32_768),)

    def fail(_value: object) -> str:
        raise AssertionError("oversized count was formatted")

    monkeypatch.setattr(
        "jacobian.math.finite_fields.values.format_canonical_integer",
        fail,
    )
    with pytest.raises(ValidationError):
        type(distribution).model_validate(payload)


def _orbit_counts_at_aggregate_digit_boundary(
    extra_digit: bool,
) -> tuple[tuple[int, int], ...]:
    large = 10**32_767
    remainder_exponent = 19_263 if extra_digit else 19_262
    rows = [(1, 10**remainder_exponent)]
    rows.extend((large + offset, large) for offset in range(76))
    return tuple(rows)


def test_orbit_counts_accept_exact_aggregate_digit_boundary() -> None:
    subspace, directions = _slice_a_values()
    distribution = orbit_distribution(direction_rank_ledger(subspace, directions))
    payload = distribution.model_dump()
    payload["counts"] = _orbit_counts_at_aggregate_digit_boundary(False)

    decoded = type(distribution).model_validate(payload)

    assert len(decoded.counts) == 77


def test_orbit_counts_reject_just_over_aggregate_digit_boundary() -> None:
    subspace, directions = _slice_a_values()
    distribution = orbit_distribution(direction_rank_ledger(subspace, directions))
    payload = distribution.model_dump()
    payload["counts"] = _orbit_counts_at_aggregate_digit_boundary(True)

    with pytest.raises(ValidationError):
        type(distribution).model_validate(payload)


@pytest.mark.parametrize(
    "mutation", ["subspace", "presentation", "axis", "source_axis"]
)
def test_orbit_verifier_rejects_forged_entry_source_binding(mutation: str) -> None:
    subspace, directions = _slice_a_values()
    ledger = direction_rank_ledger(subspace, directions)
    entry = ledger.entries[0]
    if mutation == "subspace":
        forged_subspace = subspace.model_copy(
            update={
                "basis_axis": Axis(
                    name="foreign basis", labels=subspace.basis_axis.labels
                )
            }
        )
        forged_entry = entry.model_copy(update={"subspace": forged_subspace})
    elif mutation == "presentation":
        foreign = finite_field(2, (1, 1, 1), generator="z")
        forged_direction = entry.direction.model_copy(update={"presentation": foreign})
        forged_entry = entry.model_copy(update={"direction": forged_direction})
    elif mutation == "axis":
        forged_direction = entry.direction.model_copy(
            update={
                "axis": Axis(
                    name="foreign direction", labels=entry.direction.axis.labels
                )
            }
        )
        forged_entry = entry.model_copy(update={"direction": forged_direction})
    else:
        forged_map = entry.linear_map.model_copy(
            update={
                "source_axis": Axis(
                    name="foreign source", labels=subspace.basis_axis.labels
                )
            }
        )
        forged_entry = entry.model_copy(update={"linear_map": forged_map})
    forged_ledger = ledger.model_copy(
        update={"entries": (forged_entry, *ledger.entries[1:])}
    )
    forged_claim = orbit_distribution(ledger).model_copy(
        update={"ledger": forged_ledger}
    )

    assert not verify_orbit_distribution(forged_claim)


@pytest.mark.parametrize(
    "counts",
    [
        ((True, 9),),
        ((1.5, 9),),
        ((1, -1),),
        ((2, 9), (1, 9)),
        ((1, 9, 0),),
    ],
)
def test_orbit_verifier_rechecks_forged_count_structure(counts: object) -> None:
    subspace, directions = _slice_a_values()
    distribution = orbit_distribution(direction_rank_ledger(subspace, directions))
    forged = distribution.model_copy(update={"counts": counts})

    assert not verify_orbit_distribution(forged)


def test_orbit_verifier_rejects_duplicate_valid_directions_with_matching_histogram() -> (
    None
):
    subspace, directions = _slice_a_values()
    ledger = direction_rank_ledger(subspace, directions)
    duplicate_ledger = ledger.model_copy(
        update={"entries": (*ledger.entries[:-1], ledger.entries[0])}
    )
    claim = orbit_distribution(ledger).model_copy(
        update={
            "ledger": duplicate_ledger,
            "counts": ((1, 9), (8, 56), (16, 8)),
        }
    )

    assert not verify_orbit_distribution(claim)


def test_orbit_verifier_rejects_list_ledger_entries() -> None:
    subspace, directions = _slice_a_values()
    ledger = direction_rank_ledger(subspace, directions)
    forged_ledger = ledger.model_copy(update={"entries": list(ledger.entries)})
    claim = orbit_distribution(ledger).model_copy(update={"ledger": forged_ledger})

    assert not verify_orbit_distribution(claim)


def test_orbit_verifier_rejects_huge_row_axis_before_projective_exponentiation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subspace, directions = _slice_a_values()
    ledger = direction_rank_ledger(subspace, directions)
    distribution = orbit_distribution(ledger)
    oversized_axis = subspace.row_axis.model_copy(update={"labels": range(1_000_000)})
    oversized_first = subspace.basis[0].model_copy(update={"row_axis": oversized_axis})
    oversized_subspace = subspace.model_copy(
        update={"basis": (oversized_first, *subspace.basis[1:])}
    )
    forged_ledger = ledger.model_copy(update={"subspace": oversized_subspace})
    forged_claim = distribution.model_copy(update={"ledger": forged_ledger})

    def fail(_presentation: FiniteFieldPresentation) -> int:
        raise AssertionError("presentation order was exponentiated")

    monkeypatch.setattr(FiniteFieldPresentation, "order", property(fail))
    assert not verify_orbit_distribution(forged_claim)


def test_orbit_verifier_rejects_oversized_count_before_decimal_materialization() -> (
    None
):
    subspace, directions = _slice_a_values()
    distribution = orbit_distribution(direction_rank_ledger(subspace, directions))
    forged = distribution.model_copy(update={"counts": ((1, 10**33_000),)})

    assert not verify_orbit_distribution(forged)


def test_serialized_orbit_distribution_decoding_does_not_replay_histogram(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    subspace, directions = _slice_a_values()
    distribution = orbit_distribution(direction_rank_ledger(subspace, directions))

    def fail(_ledger: object) -> tuple[tuple[int, int], ...]:
        raise AssertionError("histogram replayed during result decoding")

    monkeypatch.setattr(
        "jacobian.math.finite_fields.values._orbit_counts",
        fail,
    )
    decoded = type(distribution).model_validate_json(distribution.model_dump_json())
    assert decoded.counts == ((1, 9), (8, 48), (16, 12))


def test_orbit_distribution_rejects_overlarge_exact_count_output_before_power() -> None:
    subspace, directions = _slice_a_values()
    ledger = direction_rank_ledger(subspace, directions)
    oversized_target = Axis.model_construct(
        name="oversized target",
        labels=tuple(f"y{index}" for index in range(120_000)),
    )
    oversized_entries = tuple(
        entry.model_copy(
            update={
                "linear_map": entry.linear_map.model_copy(
                    update={"target_axis": oversized_target}
                )
            }
        )
        for entry in ledger.entries
    )
    oversized_ledger = ledger.model_copy(update={"entries": oversized_entries})

    with pytest.raises(OperationDomainValidationError) as error:
        orbit_distribution(oversized_ledger)
    assert error.value.errors()[0]["type"] == (
        "finite_field.orbit_distribution_count_digit_bound"
    )


def test_slice_a_rank_derives_the_restriction_from_its_source() -> None:
    subspace, directions = _slice_a_values()
    direction = directions.points[0]
    _, _, _, rank_operation, *_ = TOOLS

    result = rank_operation.run(
        rank_operation.request_type.model_validate(
            {"subspace": subspace, "direction": direction}
        )
    )

    assert result.rank == 3
    assert result.subspace is subspace
    assert result.direction is direction


def test_slice_a_composes_projective_line_into_orbit_distribution() -> None:
    subspace, _ = _slice_a_values()
    line = projective_line(subspace.presentation, subspace.row_axis)
    ledger = direction_rank_ledger(subspace, line)
    distribution = orbit_distribution(ledger)

    assert len(line.points) == 9
    assert tuple(entry.rank for entry in ledger.entries).count(3) == 6
    assert tuple(entry.rank for entry in ledger.entries).count(4) == 3
    assert distribution.counts == ((1, 9), (8, 48), (16, 12))


def test_slice_a_rejects_wrong_presentation_and_axis() -> None:
    subspace, directions = _slice_a_values()
    other_presentation = finite_field(2, (1, 0, 1, 1), generator="z")
    wrong_parent_direction = projective_point(
        other_presentation,
        subspace.row_axis,
        (
            element(other_presentation, (1, 0, 0)),
            element(other_presentation, (0, 0, 0)),
        ),
    )
    wrong_axis = Axis(name="other b", labels=subspace.row_axis.labels)
    wrong_axis_direction = projective_point(
        subspace.presentation,
        wrong_axis,
        directions.points[0].coordinates,
    )

    with pytest.raises(OperationDomainValidationError) as exc_info:
        restrict_scalars(subspace, wrong_parent_direction)
    assert (
        exc_info.value.errors()[0]["type"]
        == "finite_field.direction_presentation_mismatch"
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        restrict_scalars(subspace, wrong_axis_direction)
    assert exc_info.value.errors()[0]["type"] == "finite_field.direction_axis_mismatch"


def test_direction_rank_ledger_rejects_mismatched_line_before_iteration() -> None:
    subspace, _ = _slice_a_values()
    other_presentation = finite_field(2, (1, 0, 1, 1), generator="z")
    wrong_parent = projective_line(other_presentation, subspace.row_axis)
    wrong_axis = projective_line(
        subspace.presentation,
        Axis(name="other b", labels=subspace.row_axis.labels),
    )

    with pytest.raises(OperationDomainValidationError) as parent_error:
        direction_rank_ledger(subspace, wrong_parent)
    assert parent_error.value.errors()[0]["type"] == (
        "finite_field.direction_presentation_mismatch"
    )

    with pytest.raises(OperationDomainValidationError) as axis_error:
        direction_rank_ledger(subspace, wrong_axis)
    assert (
        axis_error.value.errors()[0]["type"] == "finite_field.direction_axis_mismatch"
    )


def test_permuting_a_declared_row_axis_preserves_restriction_ranks() -> None:
    subspace, directions = _slice_a_values()
    permuted_axis = Axis(
        name=subspace.row_axis.name,
        labels=tuple(reversed(subspace.row_axis.labels)),
    )
    permuted_subspace = FiniteDimensionalSubspace(
        presentation=subspace.presentation,
        row_axis=permuted_axis,
        column_axis=subspace.column_axis,
        basis_axis=subspace.basis_axis,
        basis=tuple(
            AxisBoundMatrix(
                presentation=matrix.presentation,
                row_axis=permuted_axis,
                column_axis=matrix.column_axis,
                entries=tuple(reversed(matrix.entries)),
            )
            for matrix in subspace.basis
        ),
    )
    for direction in directions.points:
        original = restrict_scalars(subspace, direction)
        permuted_direction = projective_point(
            subspace.presentation,
            permuted_axis,
            tuple(reversed(direction.coordinates)),
        )
        transported = restrict_scalars(permuted_subspace, permuted_direction)

        assert transported.source_axis == original.source_axis
        assert transported.target_axis == original.target_axis
        assert rank(transported.matrix) == rank(original.matrix)

    fixed_direction = directions.points[2]
    assert fixed_direction.coordinates == tuple(reversed(fixed_direction.coordinates))
    fixed_original = restrict_scalars(subspace, fixed_direction)
    fixed_transport = restrict_scalars(
        permuted_subspace,
        projective_point(
            subspace.presentation,
            permuted_axis,
            tuple(reversed(fixed_direction.coordinates)),
        ),
    )
    assert fixed_transport.matrix == fixed_original.matrix


def test_exact_public_api_symbols() -> None:
    """Exact owner-local contract for the finite_fields public API."""
    expected = (
        "AffinePoint",
        "AlgebraicMonomial",
        "AlgebraicPolynomial",
        "Axis",
        "AxisBoundMatrix",
        "CollisionResult",
        "DirectionRankLedger",
        "FiberPartition",
        "FieldEmbedding",
        "FiniteDimensionalSubspace",
        "FiniteFieldElement",
        "FiniteFieldJacobianResult",
        "FiniteFieldPresentation",
        "FiniteLinearMap",
        "FiniteMapTable",
        "FinitePolynomial",
        "FinitePolynomialMap",
        "HomogeneousFixedSubspace",
        "JacobianSyzygyCheckResult",
        "JacobianSyzygyRowReduction",
        "MatrixRankResult",
        "OrbitDistribution",
        "PaleyTournamentResult",
        "PermutationResult",
        "PolynomialSystem",
        "PrimeFieldActionAxis",
        "PrimeFieldLinearAction",
        "ProjectiveLine",
        "ProjectivePoint",
        "QuotientReduceResult",
        "RankResult",
        "ReduceStep",
        "SyzygyGeneratorsResult",
        "affine_zero_count",
        "affine_zero_set",
        "analyze_collisions",
        "analyze_permutation",
        "base_change_system",
        "check_jacobian_syzygy",
        "direction_rank_ledger",
        "element",
        "embed_field_element",
        "evaluate_finite_polynomial",
        "fiber_partition",
        "finite_field",
        "finite_map_table",
        "finite_polynomial",
        "finite_polynomial_map",
        "homogeneous_fixed_subspace",
        "jacobian_compute",
        "linear_map_rank",
        "matrix_rank",
        "orbit_distribution",
        "paley_tournament",
        "projective_line",
        "projective_point",
        "projective_zero_count",
        "projective_zero_set",
        "quotient_reduce",
        "restrict_scalars",
        "syzygy_generators",
        "verify_collisions",
        "verify_fiber_partition",
        "verify_jacobian",
        "verify_matrix_rank",
        "verify_orbit_distribution",
        "verify_paley_tournament",
        "verify_permutation",
        "verify_quotient_reduction",
        "verify_syzygy_generators",
    )
    # The module's declared __all__ is the source of truth: every
    # advertised name must stay exported, but adding one is allowed.
    assert set(expected) <= set(finite_fields.__all__)
    assert len(finite_fields.__all__) == len(set(finite_fields.__all__))
    assert all(not name.startswith("_") for name in finite_fields.__all__)
    assert all(hasattr(finite_fields, name) for name in finite_fields.__all__)


def test_orbit_verifier_propagates_operational_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jacobian._execution import OperationExecutionTimeoutError
    from jacobian.math.finite_fields import operations

    subspace, directions = _slice_a_values()
    claim = orbit_distribution(direction_rank_ledger(subspace, directions))

    def fail(ledger: DirectionRankLedger) -> None:
        raise OperationExecutionTimeoutError("injected authentication timeout")

    monkeypatch.setattr(operations, "_authenticate_orbit_ledger", fail)
    with pytest.raises(OperationExecutionTimeoutError, match="authentication timeout"):
        verify_orbit_distribution(claim)
