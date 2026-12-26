"""Defining and boundary evidence for exact i.i.d. convolution powers (#2556)."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from fractions import Fraction
from itertools import product
from math import gcd, prod

import pytest

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.probability._distribution import (
    MAX_FINITE_CONVOLUTION_OUTPUT_ATOMS,
    MAX_FINITE_DISTRIBUTION_ATOMS,
    FiniteConvolutionPowerRequest,
    FiniteConvolutionPowerResult,
    FiniteDistributionAtom,
    FiniteRationalDistribution,
)
from jacobian.math.probability._models import MAX_RESULT_RATIONAL_DIGITS
from jacobian.math.probability.operations import (
    _lcm_within_result_digits,
    condition,
    convolution,
    convolution_peak,
    convolution_power,
    event_probability,
)


def _distribution(
    atoms: tuple[tuple[Fraction, Fraction], ...],
) -> FiniteRationalDistribution:
    return FiniteRationalDistribution(
        atoms=tuple(
            FiniteDistributionAtom(
                value=CanonicalRational.from_fraction(value),
                probability=CanonicalRational.from_fraction(probability),
            )
            for value, probability in atoms
        )
    )


def _fair_bit() -> FiniteRationalDistribution:
    return _distribution(
        (
            (Fraction(0), Fraction(1, 2)),
            (Fraction(1), Fraction(1, 2)),
        )
    )


def _three_point_lattice(
    degree: int, denominator: int = 3
) -> FiniteRationalDistribution:
    return _distribution(
        (
            (Fraction(0), Fraction(1, denominator)),
            (Fraction(1), Fraction(1, denominator)),
            (Fraction(degree), Fraction(denominator - 2, denominator)),
        )
    )


def _mass_map(distribution: FiniteRationalDistribution) -> dict[Fraction, Fraction]:
    return {
        atom.value.as_fraction(): atom.probability.as_fraction()
        for atom in distribution.atoms
    }


def test_fair_bit_power_and_even_odd_peak_conventions() -> None:
    source = _fair_bit()
    powered = convolution_power(source, 4)
    assert _mass_map(powered.distribution) == {
        Fraction(index): Fraction(coefficient, 16)
        for index, coefficient in enumerate((1, 4, 6, 4, 1))
    }

    even = convolution_peak(source, 4)
    assert even.source == source and even.exponent == 4
    assert even.maximum_probability.as_fraction() == Fraction(3, 8)
    assert tuple(value.as_fraction() for value in even.maximizing_values) == (
        Fraction(2),
    )

    odd = convolution_peak(source, 3)
    assert odd.maximum_probability.as_fraction() == Fraction(3, 8)
    assert tuple(value.as_fraction() for value in odd.maximizing_values) == (
        Fraction(1),
        Fraction(2),
    )


def test_power_matches_exhaustive_ordered_product_measure() -> None:
    source = _distribution(
        (
            (Fraction(-1, 2), Fraction(1, 3)),
            (Fraction(1), Fraction(2, 3)),
        )
    )
    expected: dict[Fraction, Fraction] = defaultdict(Fraction)
    source_atoms = tuple(
        (atom.value.as_fraction(), atom.probability.as_fraction())
        for atom in source.atoms
    )
    for choices in product(source_atoms, repeat=3):
        expected[sum((value for value, _ in choices), Fraction())] += prod(
            probability for _, probability in choices
        )

    result = convolution_power(source, 3)
    assert _mass_map(result.distribution) == dict(expected)
    assert sum(_mass_map(result.distribution).values(), Fraction()) == 1


def test_translation_and_positive_scaling_preserve_peak_masses() -> None:
    source = _distribution(
        (
            (Fraction(0), Fraction(1, 4)),
            (Fraction(2), Fraction(3, 4)),
        )
    )
    transformed = _distribution(
        tuple(
            (3 * atom.value.as_fraction() + 5, atom.probability.as_fraction())
            for atom in source.atoms
        )
    )
    original = convolution_peak(source, 5)
    changed = convolution_peak(transformed, 5)

    assert changed.maximum_probability == original.maximum_probability
    assert tuple(value.as_fraction() for value in changed.maximizing_values) == tuple(
        3 * value.as_fraction() + 25 for value in original.maximizing_values
    )


def test_degenerate_power_retains_source_binding_at_large_exponent() -> None:
    source = _distribution(((Fraction(2, 3), Fraction(1)),))
    result = convolution_power(source, 10**12)
    assert result.source == source
    assert result.exponent == 10**12
    assert _mass_map(result.distribution) == {Fraction(2 * 10**12, 3): Fraction(1)}


def test_odd_square_source_case_exceeds_the_binary_output_ceiling() -> None:
    source = _distribution(
        tuple((Fraction(odd * odd), Fraction(1, 17)) for odd in range(1, 34, 2))
    )
    result = convolution_power(source, 13)
    peak = convolution_peak(source, 13)
    masses = _mass_map(result.distribution)

    assert len(masses) > 256
    assert all((value - 13) % 8 == 0 for value in masses)
    assert sum(masses.values(), Fraction()) == 1
    maximum = max(masses.values())
    assert peak.maximum_probability.as_fraction() == maximum
    assert tuple(value.as_fraction() for value in peak.maximizing_values) == tuple(
        value for value, probability in masses.items() if probability == maximum
    )
    assert (
        FiniteConvolutionPowerResult.model_validate_json(result.model_dump_json())
        == result
    )


def test_widened_power_result_composes_into_finite_distribution_consumers() -> None:
    powered = convolution_power(_fair_bit(), 430)
    assert len(powered.distribution.atoms) > MAX_FINITE_CONVOLUTION_OUTPUT_ATOMS

    identity = convolution_power(powered.distribution, 1)
    assert identity.source == powered.distribution
    assert identity.distribution == powered.distribution

    masses = _mass_map(powered.distribution)
    peak = convolution_peak(powered.distribution, 1)
    maximum = max(masses.values())
    assert peak.maximum_probability.as_fraction() == maximum
    assert tuple(value.as_fraction() for value in peak.maximizing_values) == tuple(
        value for value, probability in masses.items() if probability == maximum
    )

    atom = powered.distribution.atoms[0]
    event = event_probability(powered.distribution, (atom.value,))
    assert event.event_probability == atom.probability
    assert event.selected_atoms == (atom,)

    conditioned = condition(powered.distribution, (atom.value,))
    assert _mass_map(conditioned.distribution) == {
        atom.value.as_fraction(): Fraction(1)
    }

    replayed = FiniteConvolutionPowerRequest.model_validate_json(
        json.dumps(
            {
                "distribution": powered.distribution.model_dump(mode="json"),
                "exponent": 1,
            }
        )
    )
    assert (
        convolution_power(replayed.distribution, replayed.exponent).distribution
        == powered.distribution
    )

    degenerate = _distribution(((Fraction(0), Fraction(1)),))
    with pytest.raises(
        OperationDomainValidationError,
    ) as exc_info:
        convolution(powered.distribution, degenerate)

    assert exc_info.value.errors()[0]["type"] == "probability.convolution.output_bound"


def test_identity_power_preserves_mixed_large_denominator_source() -> None:
    first = 10**300 + 1
    second = 10**300 + 3
    source = _distribution(
        (
            (Fraction(0), Fraction(1, 2 * first)),
            (Fraction(1), Fraction(first - 1, 2 * first)),
            (Fraction(2), Fraction(1, 2 * second)),
            (Fraction(3), Fraction(second - 1, 2 * second)),
        )
    )

    identity = convolution_power(source, 1)
    assert identity.source == source
    assert identity.distribution == source

    peak = convolution_peak(source, 1)
    assert peak.source == source and peak.exponent == 1
    maximum = max(atom.probability.as_fraction() for atom in source.atoms)
    assert peak.maximum_probability.as_fraction() == maximum
    assert tuple(value.as_fraction() for value in peak.maximizing_values) == tuple(
        atom.value.as_fraction()
        for atom in source.atoms
        if atom.probability.as_fraction() == maximum
    )


@pytest.mark.parametrize("operation", [convolution_power, convolution_peak])
def test_identity_operations_reject_an_unnormalized_distribution(
    operation: Callable[..., object],
) -> None:
    source = _distribution(
        (
            (Fraction(0), Fraction(1, 2)),
            (Fraction(1), Fraction(1, 4)),
        )
    )

    with pytest.raises(OperationDomainValidationError, match="sum exactly to 1"):
        operation(source, 1)


def test_identity_peak_rejects_a_zero_mass_distribution() -> None:
    source = _distribution(((Fraction(0), Fraction(0)),))

    with pytest.raises(OperationDomainValidationError, match="sum exactly to 1"):
        convolution_peak(source, 1)


def test_wider_canonical_carrier_does_not_widen_binary_convolution() -> None:
    source = _distribution(
        tuple((Fraction(2**index), Fraction(1, 23)) for index in range(23))
    )
    with pytest.raises(
        OperationDomainValidationError,
    ) as exc_info:
        convolution(source, source)

    assert exc_info.value.errors()[0]["type"] == "probability.convolution.output_bound"


def test_power_rejects_dense_lattice_span_before_backend_execution() -> None:
    boundary = _three_point_lattice(MAX_FINITE_DISTRIBUTION_ATOMS - 1)
    assert convolution_power(boundary, 1).distribution == boundary
    source = _three_point_lattice(MAX_FINITE_DISTRIBUTION_ATOMS)
    result = convolution_power(source, 1)
    assert result.distribution == source
    assert (
        FiniteConvolutionPowerResult.model_validate_json(result.model_dump_json())
        == result
    )
    with pytest.raises(
        OperationDomainValidationError,
    ) as exc_info:
        convolution_power(source, 2)

    assert (
        exc_info.value.errors()[0]["type"]
        == "probability.convolution_power.support_bound"
    )


def test_power_rejects_work_and_height_envelopes_separately() -> None:
    admitted = _three_point_lattice(971)
    assert convolution_peak(admitted, 12).maximum_probability.as_fraction() > 0

    with pytest.raises(OperationDomainValidationError) as exc_info:
        convolution_peak(_three_point_lattice(972), 12)
    assert (
        exc_info.value.errors()[0]["type"] == "probability.convolution_power.work_bound"
    )

    assert convolution_peak(_fair_bit(), 1_700).maximum_probability.as_fraction() > 0
    with pytest.raises(OperationDomainValidationError, match="digit result bound"):
        convolution_power(_fair_bit(), 1_701)


def test_complete_power_uses_the_structural_output_envelope() -> None:
    accepted = convolution_power(_three_point_lattice(100, 10_000), 100)
    assert len(accepted.distribution.atoms) > 256

    wider = convolution_power(_three_point_lattice(100, 100_000), 100)

    assert len(wider.distribution.atoms) == len(accepted.distribution.atoms)
    assert wider.source != accepted.source


def test_power_rejects_coprime_support_denominator_lcm_growth() -> None:
    dens: list[int] = []
    candidate = 10**90
    while len(dens) < 8:
        candidate += 1
        if all(gcd(candidate, den) == 1 for den in dens):
            dens.append(candidate)
    atoms = tuple(
        (Fraction(index, den), Fraction(1, 8)) for index, den in enumerate(dens)
    )
    with pytest.raises(
        OperationDomainValidationError,
        match="lattice denominators exceed",
    ):
        convolution_power(_distribution(atoms), 2)


def test_lcm_height_guard_rejects_before_over_budget_product() -> None:
    class Unmultipliable(int):
        def __rmul__(self, other: int) -> int:
            pytest.fail("materialized the over-budget product")

    with pytest.raises(
        OperationDomainValidationError,
        match="lattice denominators exceed",
    ):
        _lcm_within_result_digits(
            10**256,
            Unmultipliable(10**256 + 1),
            location=("distribution",),
            code="probability.convolution_power.height_bound",
            message="lattice denominators exceed the result bound",
        )


def test_power_rejects_a_lattice_value_over_the_exact_decimal_bound() -> None:
    denominator = 10**MAX_RESULT_RATIONAL_DIGITS
    source = _distribution(
        (
            (Fraction(0), Fraction(1, 3)),
            (Fraction(2, denominator), Fraction(1, 3)),
            (Fraction(5, denominator), Fraction(1, 3)),
        )
    )

    with pytest.raises(OperationDomainValidationError) as exc_info:
        convolution_power(source, 2)

    assert (
        exc_info.value.errors()[0]["type"]
        == "probability.convolution_power.height_bound"
    )


def test_power_rejects_an_interior_value_with_a_larger_reduced_numerator() -> None:
    numerator = 2 * 10 ** (MAX_RESULT_RATIONAL_DIGITS - 1) + 3
    denominator = 18 * (10 ** (MAX_RESULT_RATIONAL_DIGITS - 2) + 1)
    source = _distribution(
        (
            (Fraction(0), Fraction(1, 3)),
            (Fraction(numerator, denominator), Fraction(1, 3)),
            (Fraction(9 * numerator, denominator), Fraction(1, 3)),
        )
    )

    with pytest.raises(OperationDomainValidationError) as exc_info:
        convolution_power(source, 2)

    assert (
        exc_info.value.errors()[0]["type"]
        == "probability.convolution_power.height_bound"
    )


def test_peak_admits_when_a_nonmaximal_lattice_value_exceeds_height_bound() -> None:
    numerator = 2 * 10**511 + 3
    denominator = 18 * (10**510 + 1)
    source = _distribution(
        (
            (Fraction(0), Fraction(499, 500)),
            (Fraction(numerator, denominator), Fraction(1, 1000)),
            (Fraction(9 * numerator, denominator), Fraction(1, 1000)),
        )
    )

    peak = convolution_peak(source, 2)

    assert peak.maximum_probability.as_fraction() == Fraction(249001, 250000)
    assert tuple(value.as_fraction() for value in peak.maximizing_values) == (
        Fraction(0),
    )


def test_distribution_normalization_bounds_intermediate_denominators() -> None:
    denominators = tuple(10**100 + offset for offset in (1, 3, 7, 9, 13, 19))
    assert all(
        gcd(left, right) == 1
        for index, left in enumerate(denominators)
        for right in denominators[index + 1 :]
    )
    distribution = _distribution(
        tuple((Fraction(i), Fraction(1, d)) for i, d in enumerate(denominators))
    )
    with pytest.raises(OperationDomainValidationError, match="intermediate bound"):
        event_probability(distribution, (distribution.atoms[0].value,))


def test_complementary_two_three_free_masses_cancel_before_lcd_growth() -> None:
    prime = 10**12 + 39
    density = 6 * prime
    distribution = _distribution(
        (
            (Fraction(0), Fraction(1, density)),
            (Fraction(1), Fraction(density - 1, density)),
        )
    )
    result = event_probability(distribution, (distribution.atoms[0].value,))
    assert result.event_probability.as_fraction() == Fraction(1, density)


# First 65 primes above 10**99 congruent to 1 mod 1009, stored as offsets.
# The complementary mass loses the factor 1009, so each pair spans two kernels.
_OFFSETS = (
    89941,
    122229,
    985933,
    1324957,
    1379443,
    1561063,
    1954573,
    2095833,
    2469163,
    3161337,
    4039167,
    4630441,
    4892781,
    4927087,
    5169247,
    5661639,
    5980483,
    6283183,
    6319507,
    6367939,
    6884547,
    7102491,
    7211463,
    7288147,
    7362813,
    7506091,
    7526271,
    7604973,
    7639279,
    7816863,
    8002519,
    8337507,
    8482803,
    8620027,
    8628099,
    8706801,
    9334399,
    9421173,
    9427227,
    9972087,
    10018501,
    10430173,
    10577487,
    10607757,
    10787359,
    10860007,
    11059789,
    11213157,
    11519893,
    11552181,
    11580433,
    11610703,
    11828647,
    11903313,
    11957799,
    12169689,
    12218121,
    12369471,
    12532929,
    12641901,
    12845719,
    13366363,
    13368381,
    13792161,
    14044411,
)


@pytest.mark.parametrize(
    ("factor", "primes"),
    [
        (5, tuple(10**103 + x for x in (2901, 4521, 6351, 9261, 9381))),
        (1009, tuple(10**99 + x for x in _OFFSETS[:6])),
        (1009, tuple(10**99 + x for x in _OFFSETS)),
    ],
    ids=["small-factor", "above-sieve", "above-64-buckets"],
)
def test_complementary_masses_normalize_before_denominator_growth(
    factor: int, primes: tuple[int, ...]
) -> None:
    assert all(p % factor == 1 for p in primes)
    masses = [Fraction(1, factor * p) for p in primes]
    masses.extend(Fraction(p - 1, factor * p) for p in primes)
    if len(primes) < factor:
        masses.append(Fraction(factor - len(primes), factor))
    distribution = _distribution(tuple((Fraction(i), m) for i, m in enumerate(masses)))
    selected = tuple(a.value for a in distribution.atoms[: 2 * len(primes)])
    assert event_probability(
        distribution, selected
    ).event_probability.as_fraction() == Fraction(len(primes), factor)


def _convolution_dict(
    left: FiniteRationalDistribution, right: FiniteRationalDistribution
) -> dict[Fraction, Fraction]:
    return _mass_map(convolution(left, right).distribution)


def test_convolution_commutativity_associativity_and_support_law() -> None:
    left = _distribution(((Fraction(0), Fraction(1, 2)), (Fraction(1), Fraction(1, 2))))
    right = _distribution(
        ((Fraction(0), Fraction(1, 4)), (Fraction(2), Fraction(3, 4)))
    )
    third = _distribution(
        ((Fraction(-1), Fraction(1, 3)), (Fraction(1), Fraction(2, 3)))
    )

    pair = convolution(left, right).distribution
    combined = _mass_map(pair)
    assert combined == _convolution_dict(right, left)
    once = convolution(pair, third).distribution
    twice = convolution(left, convolution(right, third).distribution).distribution
    assert _mass_map(once) == _mass_map(twice)

    assert combined == {Fraction(i): Fraction(n, 8) for i, n in enumerate((1, 1, 3, 3))}
    assert sum(_mass_map(twice).values(), Fraction()) == 1


def test_point_mass_is_the_convolution_identity() -> None:
    source = _distribution(
        ((Fraction(0), Fraction(1, 4)), (Fraction(2), Fraction(3, 4)))
    )
    delta = _distribution(((Fraction(0), Fraction(1)),))
    assert _convolution_dict(delta, source) == _mass_map(source)
    assert _convolution_dict(source, delta) == _mass_map(source)


def test_unnormalized_forged_distribution_is_rejected() -> None:
    forged = _distribution(
        ((Fraction(0), Fraction(1, 2)), (Fraction(1), Fraction(1, 4)))
    )
    # The carrier value itself does not enforce normalization, but every
    # consuming operation must refuse the forged law (masses sum to 3/4).
    assert sum(a.probability.as_fraction() for a in forged.atoms) == Fraction(3, 4)
    with pytest.raises(OperationDomainValidationError):
        convolution(forged, _fair_bit())
    with pytest.raises(OperationDomainValidationError):
        convolution_power(forged, 2)
