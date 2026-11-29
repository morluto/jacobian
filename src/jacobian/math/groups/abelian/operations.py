"""Exact native operations for finitely generated abelian groups."""

from __future__ import annotations

from math import gcd, lcm, prod

from jacobian.math.groups.abelian._models import (
    AbelianElement,
    AbelianPresentation,
    AbelianQuotient,
    AbelianSubgroup,
    CyclicFactorPresentation,
    ElementEqualRequest,
    ElementEqualResult,
    ElementOrderRequest,
    ElementOrderResult,
    ElementReduceRequest,
    ElementReduceResult,
    PresentationNormalizeResult,
    QuotientResult,
    SubgroupGeneratedRequest,
    SubgroupGeneratedResult,
)


def normalize_presentation(
    source: CyclicFactorPresentation,
) -> PresentationNormalizeResult:
    from flint import fmpz_mat

    size = len(source.invariant_factors)
    matrix = fmpz_mat(size, size)
    for index, factor in enumerate(source.invariant_factors):
        matrix[index, index] = factor
    smith = matrix.snf()
    factors = tuple(int(smith[index, index]) for index in range(size))
    cleaned = tuple(factor for factor in factors if factor > 1)
    return PresentationNormalizeResult(
        source=source,
        presentation=AbelianPresentation(invariant_factors=cleaned),
    )


def _canonical_element(
    group: AbelianPresentation, coordinates: tuple[int, ...]
) -> AbelianElement:
    return AbelianElement(
        group=group,
        coordinates=tuple(
            x % d for x, d in zip(coordinates, group.invariant_factors, strict=True)
        ),
    )


def reduce_element(
    group: AbelianPresentation, coordinates: tuple[int, ...]
) -> ElementReduceResult:
    request = ElementReduceRequest(group=group, coordinates=coordinates)
    return ElementReduceResult(
        group=request.group,
        coordinates=request.coordinates,
        reduced=_canonical_element(request.group, request.coordinates),
    )


def elements_equal(
    group: AbelianPresentation,
    coordinates_a: tuple[int, ...],
    coordinates_b: tuple[int, ...],
) -> ElementEqualResult:
    request = ElementEqualRequest(
        group=group, coordinates_a=coordinates_a, coordinates_b=coordinates_b
    )
    left = _canonical_element(request.group, request.coordinates_a)
    right = _canonical_element(request.group, request.coordinates_b)
    return ElementEqualResult(
        group=request.group, elements_a=left, elements_b=right, equal=left == right
    )


def verify_elements_equal(claim: ElementEqualResult) -> bool:
    """Check the equality relation asserted by a serialized element claim."""

    try:
        return (
            claim.elements_a.group == claim.group
            and claim.elements_b.group == claim.group
            and (claim.elements_a.coordinates == claim.elements_b.coordinates)
            is claim.equal
        )
    except (TypeError, ValueError):
        return False


def verify_element_reduction(claim: ElementReduceResult) -> bool:
    """Check a reduced coordinate claim against its retained group source."""

    try:
        return reduce_element(claim.group, claim.coordinates).reduced == claim.reduced
    except (TypeError, ValueError):
        return False


def element_order(
    group: AbelianPresentation, coordinates: tuple[int, ...]
) -> ElementOrderResult:
    request = ElementOrderRequest(group=group, coordinates=coordinates)
    element = _canonical_element(request.group, request.coordinates)
    order = lcm(
        *(
            d // gcd(x, d)
            for x, d in zip(
                element.coordinates, request.group.invariant_factors, strict=True
            )
        )
    )
    return ElementOrderResult(group=request.group, element=element, order=order)


def verify_element_order(claim: ElementOrderResult) -> bool:
    """Check the order relation asserted by a serialized element claim."""

    try:
        return (
            claim.element.group == claim.group
            and element_order(claim.group, claim.element.coordinates).order
            == claim.order
        )
    except (TypeError, ValueError):
        return False


def _subgroup_and_quotient_factors(
    group: AbelianPresentation, generators: tuple[tuple[int, ...], ...]
) -> tuple[AbelianSubgroup, tuple[int, ...]]:
    request = SubgroupGeneratedRequest(group=group, generators=generators)
    subgroup = AbelianSubgroup(
        group=request.group,
        generators=tuple(
            _canonical_element(request.group, row) for row in request.generators
        ),
    )
    factors = subgroup.group.invariant_factors
    if not factors:
        return subgroup, ()

    from flint import fmpz_mat

    # Replacing a generator by its residues adds a combination of relation
    # columns and preserves their integer span. Every entry is now bounded by
    # a parent invariant factor, regardless of the raw representative.
    rows = [
        [d if j == i else 0 for j in range(len(factors))]
        + [element.coordinates[i] for element in subgroup.generators]
        for i, d in enumerate(factors)
    ]
    smith = fmpz_mat(rows).snf()
    diagonal = (abs(int(smith[i, i])) for i in range(len(factors)))
    return subgroup, tuple(d for d in diagonal if d > 1)


def generated_subgroup(
    group: AbelianPresentation, generators: tuple[tuple[int, ...], ...]
) -> SubgroupGeneratedResult:
    """Compute the index of a subgroup generated by the given elements."""
    subgroup, factors = _subgroup_and_quotient_factors(group, generators)
    return SubgroupGeneratedResult(subgroup=subgroup, index=prod(factors))


def quotient_group(
    group: AbelianPresentation,
    subgroup_generators: tuple[tuple[int, ...], ...],
) -> QuotientResult:
    """Compute the quotient group via Smith normal form."""
    subgroup, factors = _subgroup_and_quotient_factors(group, subgroup_generators)
    return QuotientResult(
        quotient=AbelianQuotient(
            group=subgroup.group, subgroup=subgroup, invariant_factors=factors
        ),
        quotient_order=prod(factors),
    )


def verify_generated_subgroup(claim: SubgroupGeneratedResult) -> bool:
    """Check the index relation asserted by a serialized subgroup claim."""

    try:
        return (
            generated_subgroup(
                claim.subgroup.group,
                tuple(element.coordinates for element in claim.subgroup.generators),
            ).index
            == claim.index
        )
    except (TypeError, ValueError):
        return False


def verify_quotient_group(claim: QuotientResult) -> bool:
    """Check the quotient presentation asserted by a serialized claim."""

    try:
        expected = quotient_group(
            claim.quotient.group,
            tuple(
                element.coordinates for element in claim.quotient.subgroup.generators
            ),
        )
        return (
            expected.quotient.invariant_factors == claim.quotient.invariant_factors
            and expected.quotient_order == claim.quotient_order
        )
    except (TypeError, ValueError):
        return False


def verify_presentation_normalization(claim: PresentationNormalizeResult) -> bool:
    """Check the canonical presentation against its retained raw factors."""

    try:
        return normalize_presentation(claim.source) == claim
    except (TypeError, ValueError):
        return False


__all__ = [
    "element_order",
    "elements_equal",
    "generated_subgroup",
    "normalize_presentation",
    "quotient_group",
    "reduce_element",
    "verify_element_order",
    "verify_element_reduction",
    "verify_elements_equal",
    "verify_generated_subgroup",
    "verify_presentation_normalization",
    "verify_quotient_group",
]
