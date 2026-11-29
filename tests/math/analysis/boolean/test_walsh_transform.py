"""Domain tests for the exact Boolean Walsh-Hadamard transform."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from itertools import product

import pytest
from tests.error_assertions import error_code

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.analysis.boolean._models import (
    BooleanTruthTableRequest,
    BooleanWalshTransformResult,
)
from jacobian.math.analysis.boolean._tools import _walsh_hadamard_transform


def _request(truth_table: Sequence[int]) -> BooleanTruthTableRequest:
    return BooleanTruthTableRequest.model_validate({"truth_table": truth_table})


def _character_sum_spectrum(truth_table: Sequence[int]) -> tuple[int, ...]:
    """Compute the Walsh spectrum directly from its defining character sum."""

    return tuple(
        sum(
            (-1) ** (truth_table[x] + ((u & x).bit_count() & 1))
            for x in range(len(truth_table))
        )
        for u in range(len(truth_table))
    )


@pytest.mark.parametrize("variable_count", range(6))
def test_walsh_transform_agrees_with_direct_character_sum(variable_count: int) -> None:
    size = 1 << variable_count
    tables: Iterable[tuple[int, ...]]
    if variable_count <= 3:
        tables = product((0, 1), repeat=size)
    else:
        tables = ((0,) * size, (1,) * size, (1, 1) + (0,) * (size - 2))

    for truth_table in tables:
        result = _walsh_hadamard_transform(_request(truth_table))
        assert isinstance(result, BooleanWalshTransformResult)
        assert result.variable_count == variable_count
        assert result.spectrum == _character_sum_spectrum(truth_table), truth_table


def test_walsh_transform_rejects_non_power_of_two_length() -> None:
    request = BooleanTruthTableRequest(truth_table=(0, 1, 1))
    with pytest.raises(OperationDomainValidationError) as exc_info:
        _walsh_hadamard_transform(request)
    assert (
        exc_info.value.errors()[0]["type"]
        == "boolean.fourier.walsh_transform.power_of_two"
    )


def test_walsh_transform_rejects_empty_truth_table() -> None:
    with pytest.raises(ValueError) as exc_info:
        BooleanTruthTableRequest.model_validate({"truth_table": []})
    assert error_code(exc_info.value) == "too_short"


def test_walsh_transform_rejects_non_boolean_entries() -> None:
    with pytest.raises(ValueError) as exc_info:
        BooleanTruthTableRequest.model_validate({"truth_table": [0, 1, 1, 2]})
    assert error_code(exc_info.value) == "literal_error"


def test_walsh_transform_kernel_rejects_non_binary_values() -> None:
    from jacobian.math.analysis.boolean import walsh_hadamard_transform

    with pytest.raises(OperationDomainValidationError) as exc_info:
        walsh_hadamard_transform([0, 1, 1, 2])
    assert (
        exc_info.value.errors()[0]["type"]
        == "boolean.fourier.walsh_transform.boolean_entries"
    )


def test_walsh_result_round_trip_composes_with_its_native_verifier() -> None:
    from jacobian.math.analysis.boolean import verify_walsh_transform

    result = _walsh_hadamard_transform(_request([0, 1]))
    claim = BooleanWalshTransformResult.model_validate_json(result.model_dump_json())
    assert verify_walsh_transform(claim)
    assert tuple(v.as_integer_ratio() for v in claim.source.values) == ((0, 1), (1, 1))
    forged = claim.model_copy(update={"spectrum": (2, 0)})
    assert not verify_walsh_transform(forged)
