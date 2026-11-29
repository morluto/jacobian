"""Catalog adapters for decimal digit count and integer roots."""

from jacobian.catalog.models import MathTool, OperationExample
from jacobian.math.number_theory.arithmetic import operations as native
from jacobian.math.number_theory.arithmetic._models import (
    IntegerNthRootRequest,
    IntegerNthRootResult,
)
from jacobian.math.number_theory.arithmetic.values import IntegerValue


def nth_root(request: IntegerNthRootRequest) -> IntegerNthRootResult:
    root, exact = native.nth_root(IntegerValue(value=request.value), request.degree)
    return IntegerNthRootResult(root=root.value, exact=exact)


INTEGER_OPERATIONS = (
    MathTool(
        operation_id="integer.compute.decimal_digit_count",
        title="Count decimal digits",
        description="Count decimal digits in one integer's absolute value.",
        request_type=IntegerValue,
        result_type=IntegerValue,
        run=native.decimal_digit_count,
        tags=("integer", "representation"),
        examples=(
            OperationExample(
                name="decimal_digit_count_12345",
                description="Count the decimal digits of 12345.",
                input={"value": "12345"},
            ),
        ),
    ),
    MathTool(
        operation_id="integer.compute.nth_root",
        title="Compute integer nth root",
        description="Compute floor nth root and whether it is exact.",
        request_type=IntegerNthRootRequest,
        result_type=IntegerNthRootResult,
        run=nth_root,
        tags=("number-theory", "root"),
        examples=(
            OperationExample(
                name="non_exact_cube_root",
                description="Floor cube root of 65.",
                input={"value": "65", "degree": 3},
            ),
        ),
    ),
)
