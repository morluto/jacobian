"""An injective ground-label renaming preserves each authored mathematical claim."""

from collections.abc import Callable

import pytest
from pydantic import BaseModel

from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.combinatorics.matroids import (
    LinearMatroid,
    MatroidWeightFunction,
    matroid_common_basis,
    maximum_weight_basis_result,
    maximum_weight_independent_set_result,
    verify_common_basis_result,
    verify_maximum_weight_basis,
    verify_maximum_weight_independent_set,
    verify_weighted_intersection_rank_certificate,
    verify_weighted_intersection_result,
    weighted_intersection_certificate,
    weighted_intersection_rank_certificate,
)
from jacobian.math.combinatorics.matroids._models import MAX_GROUND_AXIS_CODEPOINTS
from jacobian.math.matrices.finite_fields.linear_algebra import PrimeFieldMatrix


def _check_relabeling[T: BaseModel](
    claim: T, verify: Callable[[T], bool], width: int
) -> None:
    renamed = type(claim).model_validate_json(
        claim.model_dump_json().replace('"axis_a"', '"' + "x" * width + '"')
    )
    if width > MAX_GROUND_AXIS_CODEPOINTS:
        with pytest.raises(OperationResourceAdmissionError):
            verify(renamed)
    else:
        assert verify(renamed)


@pytest.mark.parametrize(
    "width", [1, 2047, MAX_GROUND_AXIS_CODEPOINTS, MAX_GROUND_AXIS_CODEPOINTS + 1]
)
def test_relabeling_preserves_zero_weight_certificates_until_axis_admission(
    width: int,
) -> None:
    source = LinearMatroid(
        matrix=PrimeFieldMatrix(prime=2, columns=1, entries=((1,),)),
        ground_labels=("axis_a",),
    )
    zero = MatroidWeightFunction(ground_axis=source.ground_axis, values=(0,))
    _check_relabeling(
        maximum_weight_basis_result(source, zero), verify_maximum_weight_basis, width
    )
    _check_relabeling(
        maximum_weight_independent_set_result(source, zero),
        verify_maximum_weight_independent_set,
        width,
    )
    _check_relabeling(
        matroid_common_basis(source, source), verify_common_basis_result, width
    )
    _check_relabeling(
        weighted_intersection_certificate(source, source, zero, (), zero, zero),
        verify_weighted_intersection_result,
        width,
    )
    _check_relabeling(
        weighted_intersection_rank_certificate(source, source, zero, (), (), ()),
        verify_weighted_intersection_rank_certificate,
        width,
    )
