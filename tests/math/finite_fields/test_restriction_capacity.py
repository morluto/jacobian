"""Restriction output axes use the prime-field matrix capacity."""

import json

import pytest
from pydantic import ValidationError
from tests.error_assertions import error_code

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.finite_fields import (
    Axis,
    AxisBoundMatrix,
    FiniteDimensionalSubspace,
    ProjectiveLine,
    ProjectivePoint,
    RankResult,
    direction_rank_ledger,
    element,
    finite_field,
    linear_map_rank,
    orbit_distribution,
    projective_line,
    restrict_scalars,
)


def _source(
    columns: int, modulus: tuple[int, ...]
) -> tuple[FiniteDimensionalSubspace, ProjectivePoint]:
    field = finite_field(2, modulus)
    one = element(field, (1,) + (0,) * (field.degree - 1))
    rows = Axis(name="rows", labels=("r",))
    matrix = AxisBoundMatrix(
        presentation=field,
        row_axis=rows,
        column_axis=Axis(name="columns", labels=tuple(f"c{i}" for i in range(columns))),
        entries=((one,) * columns,),
    )
    subspace = FiniteDimensionalSubspace(
        presentation=field,
        row_axis=matrix.row_axis,
        column_axis=matrix.column_axis,
        basis_axis=Axis(name="basis", labels=("B",)),
        basis=(matrix,),
    )
    direction = ProjectivePoint(presentation=field, axis=rows, coordinates=(one,))
    return subspace, direction


@pytest.mark.parametrize(
    ("columns", "modulus"),
    [(129, (1, 1, 1)), (128, (1, 1, 0, 1, 1, 0, 0, 0, 1))],
)
def test_restricted_axes_reach_the_matrix_capacity(
    columns: int, modulus: tuple[int, ...]
) -> None:
    source, direction = _source(columns, modulus)
    result = restrict_scalars(source, direction)
    degree = source.presentation.degree
    assert len(result.target_axis.labels) == columns * degree
    assert result.matrix.entries == tuple(
        (int(i % degree == 0),) for i in range(columns * degree)
    )
    assert type(result).model_validate_json(result.model_dump_json()) == result
    ranked = linear_map_rank(source, direction)
    assert ranked.rank == 1
    assert ranked.linear_map == result
    assert type(ranked).model_validate_json(ranked.model_dump_json()) == ranked


def test_source_admission_rejects_expansion_beyond_matrix_capacity() -> None:
    with pytest.raises(OperationDomainValidationError) as exc_info:
        restrict_scalars(*_source(129, (1, 1, 0, 1, 1, 0, 0, 0, 1)))
    assert exc_info.value.errors()[0]["type"] == "finite_field.restriction_output_shape"


def test_larger_axis_does_not_expand_extension_matrix_source_capacity() -> None:
    with pytest.raises(ValueError) as exc_info:
        _source(257, (1, 1, 1))
    assert (
        error_code(exc_info.value) == "finite_field.axis_exceeds_supported_label_bound"
    )


def _diagonal_basis(prime: int, rows: int, dimension: int) -> FiniteDimensionalSubspace:
    """Basis i has one unit at (i mod rows, i)."""
    field = finite_field(prime, (0, 1))
    row_axis = Axis(name="row", labels=tuple(f"r{i}" for i in range(rows)))
    axis = Axis(name="column", labels=tuple(f"c{i}" for i in range(dimension)))
    zero, one = element(field, (0,)), element(field, (1,))
    basis = tuple(
        AxisBoundMatrix(
            presentation=field,
            row_axis=row_axis,
            column_axis=axis,
            entries=tuple(
                tuple(
                    one if r == i % rows and c == i else zero for c in range(dimension)
                )
                for r in range(rows)
            ),
        )
        for i in range(dimension)
    )
    return FiniteDimensionalSubspace(
        presentation=field,
        row_axis=row_axis,
        column_axis=axis,
        basis_axis=axis,
        basis=basis,
    )


@pytest.mark.parametrize("prime", [2, 3, 5])
def test_direction_rank_binds_the_field_and_counts_nonzero_diagonal_images(
    prime: int,
) -> None:
    from jacobian.math.finite_fields._tools import TOOLS

    tool = next(
        op for op in TOOLS if op.operation_id == "finite_field.linear_map.rank.compute"
    )
    source = _diagonal_basis(prime, 2, 3)
    for direction_prime in (2, 3, 5):
        other = finite_field(direction_prime, (0, 1))
        for direction in projective_line(other, source.row_axis).points:
            request = tool.request_type.model_validate_json(
                json.dumps(
                    {
                        "subspace": source.model_dump(mode="json"),
                        "direction": direction.model_dump(mode="json"),
                    }
                ),
                strict=True,
            )
            if direction_prime != prime:
                with pytest.raises(OperationDomainValidationError) as exc:
                    tool.run(request)
                assert (
                    exc.value.errors()[0]["type"]
                    == "finite_field.direction_presentation_mismatch"
                )
                continue
            result = tool.run(request)
            diag = [direction.coordinates[i % 2].coordinates[0] for i in range(3)]
            expected = tuple(
                tuple(diag[i] if i == j else 0 for j in range(3)) for i in range(3)
            )
            assert (
                result.subspace is request.subspace
                and result.direction is request.direction
            )
            assert result.linear_map == restrict_scalars(source, direction)
            assert result.linear_map.matrix.entries == expected
            assert result.rank == sum(value != 0 for value in diag)
            assert (
                RankResult.model_validate_json(result.model_dump_json(), strict=True)
                == result
            )
            for foreign_prime in {2, 3, 5} - {prime}:
                # Use the direction (0,1) so all matrix entries are canonical in
                # either field and the field binding is the only failed condition.
                if diag[0] != 0:
                    continue
                forged = result.model_dump(mode="json")
                forged["linear_map"]["matrix"]["prime"] = foreign_prime
                with pytest.raises(ValidationError) as mismatch:
                    RankResult.model_validate_json(json.dumps(forged), strict=True)
                assert (
                    mismatch.value.errors()[0]["type"]
                    == "finite_field.rank_map_direction_s_prime_field"
                )


def test_only_ranked_directions_pay_for_a_second_elimination() -> None:
    n = 100
    one_row = _diagonal_basis(2, 1, n)
    unit = element(one_row.presentation, (1,))
    point = ProjectivePoint(
        presentation=one_row.presentation, axis=one_row.row_axis, coordinates=(unit,)
    )
    line = ProjectiveLine(
        presentation=one_row.presentation, axis=one_row.row_axis, points=(point,)
    )
    identity = tuple(tuple(int(i == j) for j in range(n)) for i in range(n))
    assert restrict_scalars(one_row, point).matrix.entries == identity
    assert linear_map_rank(one_row, point).rank == n
    ledger = direction_rank_ledger(one_row, line)
    assert ledger.entries[0].rank == n
    assert orbit_distribution(ledger).counts == ((1, 1), (2**n, 1))

    two_rows = _diagonal_basis(2, 2, n)
    point = ProjectivePoint(
        presentation=two_rows.presentation,
        axis=two_rows.row_axis,
        coordinates=(unit, unit),
    )
    assert restrict_scalars(two_rows, point).matrix.entries == identity
    foreign = finite_field(3, (0, 1))
    foreign_unit = element(foreign, (1,))
    with pytest.raises(OperationDomainValidationError) as mismatch:
        linear_map_rank(
            two_rows,
            ProjectivePoint(
                presentation=foreign,
                axis=two_rows.row_axis,
                coordinates=(foreign_unit, foreign_unit),
            ),
        )
    assert (
        mismatch.value.errors()[0]["type"]
        == "finite_field.direction_presentation_mismatch"
    )
    with pytest.raises(OperationResourceAdmissionError) as budget:
        linear_map_rank(two_rows, point)
    assert (
        budget.value.errors()[0]["type"]
        == "finite_field.rank_derivation_exceeds_operation_work_budget"
    )


def test_rank_claims_require_integer_ranks_in_decoded_and_retained_entries() -> None:
    source, point = _source(1, (1, 1, 1))
    line = ProjectiveLine(
        presentation=source.presentation, axis=source.row_axis, points=(point,)
    )
    ledger = direction_rank_ledger(source, line)
    (entry,) = ledger.entries
    assert entry.rank == 1
    zero = element(source.presentation, (0,) * source.presentation.degree)
    for coordinates in ((), (zero,)):
        with pytest.raises(OperationDomainValidationError) as invalid:
            linear_map_rank(
                source, point.model_copy(update={"coordinates": coordinates})
            )
        assert (
            invalid.value.errors()[0]["type"]
            == "finite_field.projective_coordinates_normalized"
        )
    for alias in (True, 1.0, "1"):
        with pytest.raises(ValidationError) as bad_type:
            RankResult.model_validate_json(
                json.dumps({**entry.model_dump(mode="json"), "rank": alias})
            )
        assert bad_type.value.errors()[0]["type"] == "int_type"
        supplied = ledger.model_copy(
            update={"entries": (entry.model_copy(update={"rank": alias}),)}
        )
        with pytest.raises(OperationDomainValidationError) as wrong_entry:
            orbit_distribution(supplied)
        assert (
            wrong_entry.value.errors()[0]["type"]
            == "finite_field.ledger_entry_matches_source_restriction"
        )


@pytest.mark.parametrize(
    "generator,columns",
    [
        ("a", ("c", "c:z")),
        ("z:1", ("c", "c:z")),
        ("1", ("c",)),
    ],
)
def test_restricted_coordinate_labels_distinguish_column_and_power(
    generator: str, columns: tuple[str, ...]
) -> None:
    field = finite_field(2, (1, 1, 1), generator=generator)
    rows = Axis(name="rows", labels=("r",))
    col = Axis(name="columns", labels=columns)
    one, alpha = element(field, (1, 0)), element(field, (0, 1))
    entries = (one, alpha)[: len(columns)]
    basis = AxisBoundMatrix(
        presentation=field, row_axis=rows, column_axis=col, entries=(entries,)
    )
    source = FiniteDimensionalSubspace(
        presentation=field,
        row_axis=rows,
        column_axis=col,
        basis_axis=Axis(name="basis", labels=("B",)),
        basis=(basis,),
    )
    point = ProjectivePoint(presentation=field, axis=rows, coordinates=(one,))
    line = ProjectiveLine(presentation=field, axis=rows, points=(point,))
    ledger = direction_rank_ledger(source, line)
    decoded = type(ledger).model_validate_json(ledger.model_dump_json(), strict=True)
    (entry,) = decoded.entries
    assert entry.rank == 1
    assert entry.linear_map.matrix.entries == tuple(
        (v,) for x in entries for v in x.coordinates
    )
    labels = entry.linear_map.target_axis.labels
    assert len(set(labels)) == len(columns) * field.degree
    if generator == "a":
        assert labels == ("c:1", "c:a", "c:z:1", "c:z:a")
    assert orbit_distribution(decoded).counts == ((1, 1), (2, 2 ** (len(labels) - 1)))
