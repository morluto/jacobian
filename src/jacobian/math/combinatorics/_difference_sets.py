"""Exact additive-combinatorics decisions for finite difference sets."""

from __future__ import annotations

from jacobian.catalog.models import (
    MathTool,
    OperationDomainValidationError,
    OperationExample,
)
from jacobian.math.combinatorics._difference_set_extension import (
    MAX_CYCLIC_DIFFERENCE_SET_MODULUS,
    MAX_DIFFERENCE_SET_ADDITIONAL_ELEMENTS,
    MAX_DIFFERENCE_SET_EXTENSION_CANDIDATES,
    _ExtensionSearch,
)
from jacobian.math.combinatorics._difference_set_models import (
    CyclicDifferenceMultiplicity,
    CyclicDifferenceSetExtensionRequest,
    CyclicDifferenceSetExtensionResult,
    CyclicPerfectDifferenceSetRequest,
    CyclicPerfectDifferenceSetResult,
    IntegerSidonRequest,
    IntegerSidonResult,
    OrderedIntegerDifference,
    _difference_counts,
    _integer_sidon_profile,
    _IntegerSidonAdmissionPlan,
)


def decide_integer_sidon(request: IntegerSidonRequest) -> IntegerSidonResult:
    elements = tuple(sorted(int(value) for value in request.elements))
    plan = _require_integer_sidon_result_admission(elements)
    return IntegerSidonResult._from_kernel(
        normalized_elements=plan.normalized_elements,
        ordered_differences=tuple(
            OrderedIntegerDifference._from_kernel(
                minuend=minuend,
                subtrahend=subtrahend,
                difference=difference,
            )
            for minuend, subtrahend, difference in plan.differences
        ),
        is_sidon=plan.is_sidon,
    )


def _require_integer_sidon_result_admission(
    elements: tuple[int, ...],
) -> _IntegerSidonAdmissionPlan:
    """Build the bounded ordered-difference plan once."""

    return _integer_sidon_profile(elements)


def decide_cyclic_perfect_difference_set(
    request: CyclicPerfectDifferenceSetRequest,
) -> CyclicPerfectDifferenceSetResult:
    residues = tuple(sorted(request.residues))
    counts = _difference_counts(residues, request.modulus)
    profile = tuple(
        CyclicDifferenceMultiplicity(
            residue=residue,
            multiplicity=counts.get(residue, 0),
        )
        for residue in range(1, request.modulus)
    )
    missing = tuple(item.residue for item in profile if item.multiplicity == 0)
    repeated = tuple(item.residue for item in profile if item.multiplicity > 1)
    order = len(residues)
    expected_modulus = order * (order - 1) + 1
    return CyclicPerfectDifferenceSetResult._from_kernel(
        modulus=request.modulus,
        normalized_residues=residues,
        order=order,
        expected_modulus=expected_modulus,
        difference_multiplicities=profile,
        missing_residues=missing,
        repeated_residues=repeated,
        is_perfect=(
            request.modulus == expected_modulus and not missing and not repeated
        ),
    )


def decide_cyclic_difference_set_extension(
    request: CyclicDifferenceSetExtensionRequest,
) -> CyclicDifferenceSetExtensionResult:
    order = request.target_order
    modulus = order * (order - 1) + 1
    if modulus > MAX_CYCLIC_DIFFERENCE_SET_MODULUS:
        raise OperationDomainValidationError(
            location=("target_order",),
            code="combinatorics.extension_modulus_bound",
            message="derived extension modulus exceeds the supported bound",
        )
    base = tuple(sorted({int(value) % modulus for value in request.base_elements}))
    search = _ExtensionSearch(base, order)
    additional = search.additional
    if additional < 0:
        raise OperationDomainValidationError(
            location=("target_order",),
            code="combinatorics.extension_target_order_bound",
            message="target_order is smaller than the reduced base set",
        )
    if additional > MAX_DIFFERENCE_SET_ADDITIONAL_ELEMENTS:
        raise OperationDomainValidationError(
            location=("target_order",),
            code="combinatorics.extension_additional_elements_bound",
            message="extension request requires too many added elements",
        )
    candidate_count = search.candidate_count
    if candidate_count > MAX_DIFFERENCE_SET_EXTENSION_CANDIDATES:
        raise OperationDomainValidationError(
            location=("base_elements", "target_order"),
            code="combinatorics.extension_candidate_space_bound",
            message="extension candidate space exceeds the complete-search bound",
        )
    extension = search.find()
    return CyclicDifferenceSetExtensionResult._from_kernel(
        target_order=order,
        modulus=modulus,
        base_residues=base,
        candidate_space_size=candidate_count,
        extension=extension,
    )


DIFFERENCE_SET_OPERATIONS = (
    MathTool(
        operation_id="combinatorics.integer_set.sidon.decide",
        title="Decide the integer Sidon property",
        description=(
            "Materialize every ordered nonzero integer difference of one bounded "
            "finite set and decide whether all such differences are distinct."
        ),
        request_type=IntegerSidonRequest,
        result_type=IntegerSidonResult,
        run=decide_integer_sidon,
        tags=(
            "combinatorics",
            "additive-combinatorics",
            "sidon-set",
            "ordered-differences",
        ),
        examples=(
            OperationExample(
                name="mian_chowla_prefix",
                description="Decide whether 1, 2, 4, 8, 13 is Sidon; the integer-set elements must be unique.",
                input={"elements": ["1", "2", "4", "8", "13"]},
            ),
        ),
    ),
    MathTool(
        operation_id="combinatorics.cyclic_difference_set.perfect.decide",
        title="Decide the cyclic perfect-difference-set property",
        description=(
            "Compute the complete nonzero residue-difference multiplicity profile "
            "and decide whether one finite residue set is perfect."
        ),
        request_type=CyclicPerfectDifferenceSetRequest,
        result_type=CyclicPerfectDifferenceSetResult,
        run=decide_cyclic_perfect_difference_set,
        tags=(
            "combinatorics",
            "additive-combinatorics",
            "difference-set",
            "finite-design",
        ),
        examples=(
            OperationExample(
                name="fano_difference_set",
                description="Decide whether 0, 1, 3 is a perfect difference set modulo 7.",
                input={"modulus": 7, "residues": [0, 1, 3]},
            ),
        ),
    ),
    MathTool(
        operation_id="combinatorics.cyclic_difference_set.extension.decide",
        title="Decide fixed-order perfect-difference-set extension",
        description=(
            "Completely decide whether the reduced residues of one bounded integer "
            "set extend to a cyclic perfect difference set of one fixed order."
        ),
        request_type=CyclicDifferenceSetExtensionRequest,
        result_type=CyclicDifferenceSetExtensionResult,
        run=decide_cyclic_difference_set_extension,
        tags=(
            "combinatorics",
            "additive-combinatorics",
            "difference-set",
            "bounded-completion",
        ),
        examples=(
            OperationExample(
                name="mian_chowla_order_six",
                description="Decide fixed-order extension of 1, 2, 4, 8, 13 at order 6.",
                input={
                    "base_elements": ["1", "2", "4", "8", "13"],
                    "target_order": 6,
                },
            ),
        ),
    ),
)


__all__ = [
    "DIFFERENCE_SET_OPERATIONS",
    "decide_cyclic_difference_set_extension",
    "decide_cyclic_perfect_difference_set",
    "decide_integer_sidon",
]
