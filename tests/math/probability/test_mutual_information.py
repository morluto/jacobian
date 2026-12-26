from __future__ import annotations

import json
from fractions import Fraction

import pytest
from pydantic import ValidationError

from jacobian._exact import CanonicalRational
from jacobian.math.probability import mutual_information
from jacobian.math.probability.mutual_information import (
    MAX_MUTUAL_INFORMATION_PRODUCT_DIGITS,
)
from jacobian.math.probability.values import (
    MAX_FINITE_JOINT_TABLE_CELLS,
    MAX_FINITE_JOINT_TABLE_COLUMNS,
    MAX_FINITE_JOINT_TABLE_ROWS,
    MAX_MUTUAL_INFORMATION_MARGINAL_DIGITS,
    FiniteJointTable,
    MutualInformationResult,
)


def _unit_table() -> FiniteJointTable:
    return FiniteJointTable(
        row_labels=("row",),
        column_labels=("column",),
        probabilities=((CanonicalRational(num=1, den=1),),),
    )


def test_request_accepts_json_array_wire_shapes_with_raw_bound_validator() -> None:
    table = _unit_table()
    payload = table.model_dump_json()
    assert FiniteJointTable.model_validate_json(payload) == table
    assert FiniteJointTable.model_validate_json(payload, strict=True) == table


@pytest.mark.parametrize(
    ("rows", "cols", "axis"),
    [
        (MAX_FINITE_JOINT_TABLE_ROWS + 1, 1, "row"),
        (MAX_FINITE_JOINT_TABLE_ROWS, MAX_FINITE_JOINT_TABLE_COLUMNS + 1, "column"),
    ],
)
def test_table_bounds_precede_invalid_cell_parsing(
    rows: int, cols: int, axis: str
) -> None:
    payload = _unit_table().model_dump(mode="json")
    payload["probabilities"] = [[{}] * cols for _ in range(rows)]
    with pytest.raises(ValidationError, match=f"bounded {axis} count") as exc:
        FiniteJointTable.model_validate_json(json.dumps(payload))
    (error,) = exc.value.errors()
    assert error["type"] == "probability.mutual_information_invariant"


@pytest.mark.parametrize(
    ("field", "limit"),
    [
        ("row_marginals", MAX_FINITE_JOINT_TABLE_ROWS),
        ("column_marginals", MAX_FINITE_JOINT_TABLE_COLUMNS),
        ("positive_support", MAX_FINITE_JOINT_TABLE_CELLS),
    ],
)
def test_result_size_precedes_invalid_item_parsing(field: str, limit: int) -> None:
    result = mutual_information(_unit_table())
    candidate = result.model_dump(mode="json")
    assert MutualInformationResult.model_validate_json(json.dumps(candidate)) == result
    candidate[field] = [{}] * (limit + 1)
    with pytest.raises(
        ValidationError, match=f"{field} exceeds the bounded result cardinality"
    ) as exc:
        MutualInformationResult.model_validate(candidate)
    (error,) = exc.value.errors()
    assert error["type"] == "probability.mutual_information_invariant"


@pytest.mark.parametrize(
    ("field", "limit"),
    [
        ("row_marginals", MAX_MUTUAL_INFORMATION_MARGINAL_DIGITS),
        ("exact_logarithmic_value", MAX_MUTUAL_INFORMATION_PRODUCT_DIGITS),
    ],
)
def test_result_rational_limits_are_field_specific(field: str, limit: int) -> None:
    candidate = mutual_information(_unit_table()).model_dump(mode="json")
    rational = (
        candidate[field][0] if field == "row_marginals" else candidate[field]["product"]
    )
    rational["num"] = "1" + "0" * limit
    with pytest.raises(ValidationError, match=f"{limit}-digit bound") as exc:
        MutualInformationResult.model_validate(candidate)
    assert exc.value.errors()[0]["type"] == "probability.mutual_information_invariant"


def test_unequal_marginals_bind_each_ratio_and_weighted_product() -> None:
    half = CanonicalRational(num=1, den=2)
    quarter = CanonicalRational(num=1, den=4)
    zero = CanonicalRational(num=0, den=1)
    result = mutual_information(
        FiniteJointTable(
            row_labels=("a", "b"),
            column_labels=("x", "y"),
            probabilities=((half, quarter), (zero, quarter)),
        )
    )
    assert [
        (
            t.row_index,
            t.column_index,
            t.probability,
            t.row_marginal.as_fraction(),
            t.column_marginal,
            t.likelihood_ratio.as_fraction(),
        )
        for t in result.positive_support
    ] == [
        (0, 0, half, Fraction(3, 4), half, Fraction(4, 3)),
        (0, 1, quarter, Fraction(3, 4), half, Fraction(2, 3)),
        (1, 1, quarter, Fraction(1, 4), half, Fraction(2)),
    ]
    assert result.exact_logarithmic_value.scale == 4
    assert result.exact_logarithmic_value.product.as_fraction() == Fraction(64, 27)
    assert result.exact_value is None


def test_generated_schemas_publish_all_collection_bounds() -> None:
    request_schema = FiniteJointTable.model_json_schema()
    result_schema = MutualInformationResult.model_json_schema()

    assert (
        request_schema["properties"]["probabilities"]["maxItems"]
        == MAX_FINITE_JOINT_TABLE_ROWS
    )
    assert (
        result_schema["properties"]["row_marginals"]["maxItems"]
        == MAX_FINITE_JOINT_TABLE_ROWS
    )
    assert (
        result_schema["properties"]["column_marginals"]["maxItems"]
        == MAX_FINITE_JOINT_TABLE_COLUMNS
    )
    assert (
        result_schema["properties"]["positive_support"]["maxItems"]
        == MAX_FINITE_JOINT_TABLE_CELLS
    )


def test_canonical_joint_table_retains_zero_mass_axes_in_native_and_wire_result() -> (
    None
):
    from jacobian.math.probability._mutual_information import (
        MUTUAL_INFORMATION_OPERATION,
    )

    zero = CanonicalRational(num=0, den=1)
    half = CanonicalRational(num=1, den=2)
    table = FiniteJointTable(
        row_labels=("heads", "tails", "unused row"),
        column_labels=("observed heads", "observed tails", "unused column"),
        probabilities=((half, zero, zero), (zero, half, zero), (zero, zero, zero)),
    )
    decoded = FiniteJointTable.model_validate_json(table.model_dump_json())
    result = mutual_information(decoded)
    assert MUTUAL_INFORMATION_OPERATION.request_type is FiniteJointTable
    assert MUTUAL_INFORMATION_OPERATION.result_type is MutualInformationResult
    assert MUTUAL_INFORMATION_OPERATION.run(decoded) == result
    restored = MutualInformationResult.model_validate_json(result.model_dump_json())
    assert restored == result
    assert restored.row_labels == table.row_labels
    assert restored.column_labels == table.column_labels
    assert restored.row_marginals == (half, half, zero)
    assert restored.column_marginals == (half, half, zero)
    assert restored.exact_value == CanonicalRational(num=1, den=1)
    assert tuple(
        (term.row_index, term.column_index) for term in restored.positive_support
    ) == ((0, 0), (1, 1))


def test_joint_table_parsing_does_not_establish_normalization() -> None:
    from jacobian.catalog.models import OperationDomainValidationError

    table = FiniteJointTable(
        row_labels=("a",),
        column_labels=("x",),
        probabilities=((CanonicalRational(num=1, den=2),),),
    )
    decoded = FiniteJointTable.model_validate_json(table.model_dump_json())
    with pytest.raises(OperationDomainValidationError) as exc_info:
        mutual_information(decoded)
    assert (
        exc_info.value.errors()[0]["type"] == "probability.joint_table_not_normalized"
    )


def test_likelihood_ratio_is_a_claim_after_serialization() -> None:
    from jacobian.math.probability import MutualInformationTerm

    one = CanonicalRational(num=1, den=1)
    claimed = MutualInformationTerm(
        row_index=0,
        column_index=0,
        probability=one,
        row_marginal=one,
        column_marginal=one,
        likelihood_ratio=CanonicalRational(num=2, den=1),
    )
    decoded = MutualInformationTerm.model_validate_json(claimed.model_dump_json())
    assert decoded == claimed
    assert decoded.likelihood_ratio != one


@pytest.mark.parametrize("base, expected", [(2, "1/1"), (4, "1/2"), (3, None)])
def test_mutual_information_exact_log_identity(base: int, expected: str | None) -> None:

    half = CanonicalRational(num=1, den=2)
    zero = CanonicalRational(num=0, den=1)
    result = mutual_information(
        FiniteJointTable(
            row_labels=("a", "b"),
            column_labels=("x", "y"),
            probabilities=((half, zero), (zero, half)),
            log_base=base,
        )
    )
    assert result.exact_logarithmic_value.scale == 2
    assert result.exact_logarithmic_value.product.as_fraction() == 4
    assert (
        None if result.exact_value is None else result.exact_value.as_fraction()
    ) == (None if expected is None else Fraction(expected))


def test_sparse_sixteen_by_sixteen_diagonal_law_is_admitted() -> None:

    zero = CanonicalRational(num=0, den=1)
    mass = CanonicalRational(num=1, den=16)
    table = FiniteJointTable(
        row_labels=tuple(f"r{index}" for index in range(16)),
        column_labels=tuple(f"c{index}" for index in range(16)),
        probabilities=tuple(
            tuple(mass if row == column else zero for column in range(16))
            for row in range(16)
        ),
        log_base=2,
    )

    result = mutual_information(table)

    assert len(result.positive_support) == 16
    assert result.exact_value == CanonicalRational(num=4, den=1)


def test_dense_table_over_operation_support_envelope_is_resource_rejected() -> None:
    from jacobian.catalog.models import OperationResourceAdmissionError

    mass = CanonicalRational(num=1, den=256)
    table = FiniteJointTable(
        row_labels=tuple(f"r{index}" for index in range(16)),
        column_labels=tuple(f"c{index}" for index in range(16)),
        probabilities=tuple(tuple(mass for _ in range(16)) for _ in range(16)),
    )

    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        mutual_information(table)
    assert (
        exc_info.value.errors()[0]["type"]
        == "probability.mutual_information.support_bound"
    )


def test_joint_table_rejects_ambiguous_axes_and_shape() -> None:

    one = CanonicalRational(num=1, den=1)
    with pytest.raises(ValidationError, match="unique"):
        FiniteJointTable(
            row_labels=("a", "a"), column_labels=("x",), probabilities=((one,), (one,))
        )
    with pytest.raises(ValidationError, match="column labels"):
        FiniteJointTable(
            row_labels=("a",), column_labels=("x", "y"), probabilities=((one,),)
        )
