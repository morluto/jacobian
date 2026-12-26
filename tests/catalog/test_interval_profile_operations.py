"""Catalog projection checks for interval arithmetic-function profiles."""

import pytest

from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.dispatch import invoke_operation
from jacobian.math.number_theory._interval_profile_models import (
    MAX_INTERVAL_WIDTH,
)


def test_squarefree_example_values() -> None:
    catalog = Catalog.open()
    result = invoke_operation(
        "number_theory.integer_interval.squarefree_profile.compute",
        {"lower_bound": 1, "upper_bound": 12},
        catalog,
    )
    output = result.output
    assert output["squarefree_values"] == [1, 2, 3, 5, 6, 7, 10, 11]
    assert output["nonsquarefree_values"] == [4, 8, 9, 12]
    assert output["squarefree_count"] == 8
    assert output["nonsquarefree_count"] == 4


@pytest.mark.parametrize(
    ("field", "values"),
    [
        ("divisor_count", [1, 2, 2, 3, 2, 4]),
        ("greatest_prime_factor", [1, 2, 3, 2, 5, 3, 7, 2, 3, 5]),
    ],
)
def test_interval_rows_keep_each_value_with_its_argument(
    field: str, values: list[int]
) -> None:
    result = invoke_operation(
        f"number_theory.integer_interval.{field}_profile.compute",
        {"lower_bound": 1, "upper_bound": len(values)},
        Catalog.open(),
    )
    assert [(row["n"], row[field]) for row in result.output["rows"]] == list(
        enumerate(values, 1)
    )


def test_prime_gap_example_values() -> None:
    catalog = Catalog.open()
    result = invoke_operation(
        "number_theory.prime_gap_profile.compute",
        {"lower_bound": 3, "upper_bound": 5},
        catalog,
    )
    output = result.output
    assert len(output["rows"]) == 2
    assert output["rows"][0] == {"lower_prime": 3, "upper_prime": 5, "gap": 2}
    assert output["rows"][1] == {"lower_prime": 5, "upper_prime": 7, "gap": 2}


def test_interval_profile_schemas_publish_coupled_admission_limits() -> None:
    catalog = Catalog.open()
    for operation_id in (
        "number_theory.integer_interval.divisor_count_profile.compute",
        "number_theory.integer_interval.greatest_prime_factor_profile.compute",
    ):
        operation = catalog.operation(operation_id)
        assert operation is not None
        assert (
            f"{MAX_INTERVAL_WIDTH:,}"
            in operation.request_type.model_json_schema()["description"]
        )


def test_work_rejection_is_domain_validation_at_execution() -> None:
    with pytest.raises(OperationDomainValidationError) as exc_info:
        invoke_operation(
            "number_theory.integer_interval.divisor_count_profile.compute",
            {"lower_bound": 1, "upper_bound": MAX_INTERVAL_WIDTH},
            Catalog.open(),
        )
    assert exc_info.value.errors()[0]["type"] == "number_theory.interval.work_bound"
    assert exc_info.value.errors()[0]["loc"] == ("upper_bound",)
