"""Native place and divisor values retain their canonical identities."""

from jacobian.math import function_fields
from jacobian.math.function_fields import _models, operations


def test_divisor_and_place_values_are_public_canonical_types() -> None:
    assert function_fields.FunctionFieldDivisor is _models.FunctionFieldDivisor
    assert function_fields.FunctionFieldDivisorTerm is _models.FunctionFieldDivisorTerm
    assert function_fields.FunctionFieldPlace is _models.FunctionFieldPlace


def test_residue_operation_and_result_are_public() -> None:
    assert (
        function_fields.FunctionFieldResidueResult is _models.FunctionFieldResidueResult
    )
    assert (
        function_fields.function_field_place_residue
        is operations.function_field_place_residue
    )
