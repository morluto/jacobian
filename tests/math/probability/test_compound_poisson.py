"""Exact compound-Poisson cumulant tests."""

from fractions import Fraction
from math import gcd

import pytest
from pydantic_core import PydanticCustomError

from jacobian._exact import CanonicalRational
from jacobian._execution import request_checkpoint
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.probability._compound_poisson import (
    MAX_COMPOUND_POISSON_ATOMS,
    CompoundPoissonCumulantRequest,
    CompoundPoissonCumulantSource,
    compound_poisson_cumulant_prefix,
)
from jacobian.math.probability._distribution import (
    FiniteDistributionAtom,
    FiniteRationalDistribution,
    require_input_distribution,
)


def _q(value: Fraction) -> CanonicalRational:
    return CanonicalRational.from_fraction(value)


def test_compound_poisson_cumulants_are_intensity_times_jump_moments() -> None:
    jumps = FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(
                value=_q(Fraction(0)), probability=_q(Fraction(1, 2))
            ),
            FiniteDistributionAtom(
                value=_q(Fraction(2)), probability=_q(Fraction(1, 2))
            ),
        )
    )
    result = compound_poisson_cumulant_prefix(_q(Fraction(3, 2)), jumps, 4)
    assert [row.jump_raw_moment.as_fraction() for row in result.cumulants] == [
        1,
        2,
        4,
        8,
    ]
    assert [row.cumulant.as_fraction() for row in result.cumulants] == [
        Fraction(3, 2),
        3,
        6,
        12,
    ]


def _unit_jump() -> FiniteRationalDistribution:
    return FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(value=_q(Fraction(1)), probability=_q(Fraction(1))),
        )
    )


def test_order_zero_returns_empty_prefix_without_a_pmf() -> None:
    jumps = _unit_jump()
    result = compound_poisson_cumulant_prefix(_q(Fraction()), jumps, 0)
    assert result.cumulants == ()


def test_intensity_growth_is_admitted_before_cumulant_construction() -> None:
    large = 10**255 - 1
    jumps = FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(
                value=_q(Fraction(large)), probability=_q(Fraction(1))
            ),
        )
    )
    with pytest.raises(OperationResourceAdmissionError):
        compound_poisson_cumulant_prefix(_q(Fraction(large)), jumps, 128)


def test_zero_intensity_and_signed_deterministic_jumps() -> None:
    jumps = FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(
                value=_q(Fraction(-3, 2)), probability=_q(Fraction(1))
            ),
        )
    )
    result = compound_poisson_cumulant_prefix(_q(Fraction(2)), jumps, 4)
    assert [row.jump_raw_moment.as_fraction() for row in result.cumulants] == [
        Fraction(-3, 2),
        Fraction(9, 4),
        Fraction(-27, 8),
        Fraction(81, 16),
    ]
    assert [row.cumulant.as_fraction() for row in result.cumulants] == [
        Fraction(-3),
        Fraction(9, 2),
        Fraction(-27, 4),
        Fraction(81, 8),
    ]

    zero = compound_poisson_cumulant_prefix(_q(Fraction()), jumps, 4)
    assert all(row.cumulant.as_fraction() == 0 for row in zero.cumulants)


def test_native_boundary_rejects_non_value_arguments_with_owner_error() -> None:
    jumps = _unit_jump()
    with pytest.raises(OperationDomainValidationError) as intensity_error:
        compound_poisson_cumulant_prefix({}, jumps, 1)  # type: ignore[arg-type]
    assert (
        intensity_error.value.errors()[0]["type"]
        == "probability.compound_poisson.canonical_rational_type"
    )

    with pytest.raises(OperationDomainValidationError) as request_error:
        compound_poisson_cumulant_prefix(
            CompoundPoissonCumulantRequest(
                intensity=_q(Fraction(1)), jump_distribution=jumps, max_order=1
            ),  # type: ignore[arg-type]
            jumps,
            1,
        )
    assert (
        request_error.value.errors()[0]["type"]
        == "probability.compound_poisson.canonical_rational_type"
    )


def test_semantic_admission_rejects_negative_rate_and_unnormalized_jumps() -> None:
    jumps = FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(
                value=_q(Fraction(0)), probability=_q(Fraction(1, 2))
            ),
        )
    )
    with pytest.raises(OperationDomainValidationError) as rate_error:
        compound_poisson_cumulant_prefix(_q(Fraction(-1)), jumps, 1)
    assert rate_error.value.errors()[0]["type"] == (
        "probability.compound_poisson.nonnegative_intensity"
    )

    with pytest.raises(OperationDomainValidationError) as mass_error:
        compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 1)
    assert mass_error.value.errors()[0]["type"] == (
        "probability.compound_poisson.distribution_admission"
    )


def test_forged_negative_jump_mass_is_rejected_at_admission() -> None:
    negative = CanonicalRational.model_construct(num=-1, den=1)
    unit = CanonicalRational.model_construct(num=2, den=1)
    atom_negative = FiniteDistributionAtom.model_construct(
        value=_q(Fraction(0)), probability=negative
    )
    atom_overflow = FiniteDistributionAtom.model_construct(
        value=_q(Fraction(1)), probability=unit
    )
    forged = FiniteRationalDistribution.model_construct(
        atoms=(atom_negative, atom_overflow)
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        compound_poisson_cumulant_prefix(_q(Fraction(1)), forged, 1)
    assert exc_info.value.errors()[0]["type"] == (
        "probability.compound_poisson.nonnegative_probability"
    )


@pytest.mark.parametrize(
    ("intensity", "reason"),
    [
        (CanonicalRational.model_construct(num=1, den=0), "canonical_rational"),
        (CanonicalRational.model_construct(num=2, den=2), "canonical_rational"),
        (CanonicalRational.model_construct(num=1), "canonical_rational_components"),
    ],
)
def test_forged_intensity(intensity: CanonicalRational, reason: str) -> None:
    with pytest.raises(OperationDomainValidationError) as exc:
        compound_poisson_cumulant_prefix(intensity, _unit_jump(), 1)
    error = exc.value.errors()[0]
    assert error["type"] == f"probability.compound_poisson.{reason}"
    assert error["loc"] == ("intensity",)


@pytest.mark.parametrize(
    ("atom", "field", "reason"),
    [
        (
            FiniteDistributionAtom.model_construct(probability=_q(Fraction(1))),
            "value",
            "canonical_rational_type",
        ),
        (
            FiniteDistributionAtom.model_construct(
                value=CanonicalRational.model_construct(num=2, den=2),
                probability=_q(Fraction(1)),
            ),
            "value",
            "canonical_rational",
        ),
        (
            FiniteDistributionAtom.model_construct(
                value=_q(Fraction(0)),
                probability=CanonicalRational.model_construct(num=1, den=0),
            ),
            "probability",
            "canonical_rational",
        ),
    ],
)
def test_forged_jump_atom(
    atom: FiniteDistributionAtom, field: str, reason: str
) -> None:
    with pytest.raises(OperationDomainValidationError) as exc:
        compound_poisson_cumulant_prefix(
            _q(Fraction(1)),
            FiniteRationalDistribution.model_construct(atoms=(atom,)),
            1,
        )
    error = exc.value.errors()[0]
    assert error["type"] == f"probability.compound_poisson.{reason}"
    assert error["loc"] == ("jump_distribution", "atoms", "0", field)


def test_jump_height_outside_execution_envelope_is_a_resource_error() -> None:
    tall = 10**128
    jumps = FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(
                value=_q(Fraction(tall)), probability=_q(Fraction(1))
            ),
        )
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 1)
    assert exc_info.value.errors()[0]["type"] == (
        "probability.compound_poisson.input_height_bound"
    )


def test_zero_mass_atoms_are_excluded_from_the_power_plan() -> None:
    jumps = FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(value=_q(Fraction(0)), probability=_q(Fraction(1))),
            FiniteDistributionAtom(
                value=_q(Fraction(10**127)), probability=_q(Fraction(0))
            ),
        )
    )
    result = compound_poisson_cumulant_prefix(_q(Fraction(3)), jumps, 5)
    assert [row.jump_raw_moment.as_fraction() for row in result.cumulants] == [0] * 5
    assert [row.cumulant.as_fraction() for row in result.cumulants] == [0] * 5


def test_missing_atoms_member_is_a_typed_domain_error() -> None:
    forged = FiniteRationalDistribution.model_construct()
    with pytest.raises(OperationDomainValidationError) as exc_info:
        compound_poisson_cumulant_prefix(_q(Fraction(1)), forged, 1)
    assert exc_info.value.errors()[0]["type"] == (
        "probability.compound_poisson.atom_type"
    )


def test_empty_support_is_a_domain_error() -> None:
    empty = FiniteRationalDistribution.model_construct(atoms=())
    with pytest.raises(OperationDomainValidationError) as exc_info:
        compound_poisson_cumulant_prefix(_q(Fraction(1)), empty, 1)
    assert exc_info.value.errors()[0]["type"] == (
        "probability.compound_poisson.empty_support"
    )


def test_probability_weighted_powers_admit_cancelled_tall_jumps() -> None:
    tall = 10**127
    jumps = FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(
                value=_q(Fraction(0)),
                probability=_q(Fraction(tall - 1, tall)),
            ),
            FiniteDistributionAtom(
                value=_q(Fraction(tall)),
                probability=_q(Fraction(1, tall)),
            ),
        )
    )
    result = compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 5)
    assert [row.jump_raw_moment.as_fraction() for row in result.cumulants] == [
        1,
        tall,
        tall**2,
        tall**3,
        tall**4,
    ]


def test_height_errors_keep_source_atom_indices_after_zero_mass_filter() -> None:
    tall = 10**127
    jumps = FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(value=_q(Fraction(0)), probability=_q(Fraction(0))),
            FiniteDistributionAtom(
                value=_q(Fraction(tall)), probability=_q(Fraction(1))
            ),
        )
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 5)
    error = exc_info.value.errors()[0]
    assert error["type"] == "probability.compound_poisson.intermediate_height_bound"
    assert error["loc"] == ("jump_distribution", "atoms", "1")


def test_unrelated_moment_denominators_are_bounded_before_summing() -> None:
    """Unrelated tall denominators are refused before the common LCM forms.

    Each atom value ``i + 1/p_i`` contributes the probability-scaled term
    ``1/(16 p_i)``; summing them directly would materialize the product
    denominator before the height check could reject it.
    """

    primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
    denominators: list[int] = []
    for prime in primes:
        denominator = prime
        while len(str(denominator)) < 120:
            denominator *= prime
        denominators.append(denominator)
    atoms = tuple(
        FiniteDistributionAtom(
            value=_q(Fraction(index) + Fraction(1, denominators[index])),
            probability=_q(Fraction(1, 16)),
        )
        for index in range(16)
    )
    jumps = FiniteRationalDistribution(atoms=atoms)
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 1)
    error = exc_info.value.errors()[0]
    assert error["type"] == "probability.compound_poisson.intermediate_height_bound"
    assert error["loc"] == ("jump_distribution", "atoms")


def test_signed_jump_moments_cancel_before_the_height_bound() -> None:
    tall = 10**127
    jumps = FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(
                value=_q(Fraction(-tall)), probability=_q(Fraction(1, 2))
            ),
            FiniteDistributionAtom(
                value=_q(Fraction(tall)), probability=_q(Fraction(1, 2))
            ),
        )
    )
    result = compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 5)
    assert [row.jump_raw_moment.as_fraction() for row in result.cumulants] == [
        0,
        tall**2,
        0,
        tall**4,
        0,
    ]


def test_opposite_jump_charges_cancel_before_the_denominator_bound() -> None:
    """Independent cancelling charges are not summed into one common LCM.

    Six pairwise-coprime 100-digit denominators carry ``+1/p_i`` and ``-1/p_i``
    with mass ``1/12``; the first moment is exactly zero, so the unrelated
    denominator product must not be materialized to prove that.
    """

    primes = (5, 7, 11, 13, 17, 19)
    denominators = []
    for prime in primes:
        denominator = prime
        while len(str(denominator)) < 100:
            denominator *= prime
        denominators.append(denominator)
    atoms = [
        FiniteDistributionAtom(
            value=_q(Fraction(1, denominator)), probability=_q(Fraction(1, 12))
        )
        for denominator in denominators
    ] + [
        FiniteDistributionAtom(
            value=_q(Fraction(-1, denominator)), probability=_q(Fraction(1, 12))
        )
        for denominator in denominators
    ]
    atoms.sort(key=lambda atom: atom.value.as_fraction())
    jumps = FiniteRationalDistribution(atoms=tuple(atoms))
    result = compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 1)
    assert result.cumulants[0].jump_raw_moment.as_fraction() == 0
    assert result.cumulants[0].cumulant.as_fraction() == 0


# Offsets of the first 22 primes above 10**99, to keep primality searches out of the suite.
_TALL_PRIMES = tuple(
    10**99 + x
    for x in (
        289,
        303,
        711,
        1287,
        2191,
        2917,
        2943,
        3517,
        3841,
        4381,
        4459,
        4483,
        4507,
        4981,
        5007,
        5203,
        5257,
        5469,
        6001,
        6003,
        6069,
        6151,
    )
)


@pytest.mark.parametrize("factor", [1, 1009])
def test_three_signed_charges_cancel_within_and_across_buckets(factor: int) -> None:
    # For factor 1009, the first and third charges share a factor outside the sieve.
    atoms = []
    for i, p in enumerate(_TALL_PRIMES[:6], 1):
        first = Fraction(-3 * i) if factor == 1 else Fraction(-6 * i, factor)
        for value, mass in (
            (first, 1),
            (Fraction(i), 1),
            (-(first + i) / (p - 2), p - 2),
        ):
            atoms.append(
                FiniteDistributionAtom(
                    value=_q(value), probability=_q(Fraction(mass, 6 * p))
                )
            )
    jumps = FiniteRationalDistribution(
        atoms=tuple(sorted(atoms, key=lambda a: a.value.as_fraction()))
    )
    result = compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 1)
    assert result.cumulants[0].jump_raw_moment.as_fraction() == 0


def test_oversized_support_is_rejected_before_atom_type_scan() -> None:
    atom = FiniteDistributionAtom(value=_q(Fraction(0)), probability=_q(Fraction(1)))
    forged = FiniteRationalDistribution.model_construct(
        atoms=(atom,) * (MAX_COMPOUND_POISSON_ATOMS + 1)
    )
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compound_poisson_cumulant_prefix(_q(Fraction(1)), forged, 1)
    assert exc_info.value.errors()[0]["type"] == (
        "probability.compound_poisson.support_bound"
    )


def test_forged_tall_rationals_are_rejected_before_gcd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jacobian.math.probability import _compound_poisson

    def guard(a: int, b: int) -> int:
        assert max(a.bit_length(), b.bit_length()) < 1000
        return gcd(a, b)

    monkeypatch.setattr(_compound_poisson, "gcd", guard)
    huge = CanonicalRational.model_construct(num=10**10_000, den=10**10_000 + 1)
    jumps = _unit_jump()
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        compound_poisson_cumulant_prefix(huge, jumps, 1)
    assert exc_info.value.errors()[0]["type"] == (
        "probability.compound_poisson.input_height_bound"
    )


def test_jump_law_schema_publishes_the_execution_envelope() -> None:
    schema = CompoundPoissonCumulantSource.model_json_schema()["properties"][
        "jump_distribution"
    ]
    assert str(MAX_COMPOUND_POISSON_ATOMS) in schema["description"]
    assert "128" in schema["description"]
    assert schema["x-jacobian-max-atoms"] == MAX_COMPOUND_POISSON_ATOMS
    assert schema["x-jacobian-max-component-digits"] == 128


def test_prefix_round_trips_with_its_source_parent() -> None:
    jumps = FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(
                value=_q(Fraction(0)), probability=_q(Fraction(1, 3))
            ),
            FiniteDistributionAtom(
                value=_q(Fraction(2)), probability=_q(Fraction(2, 3))
            ),
        )
    )
    result = compound_poisson_cumulant_prefix(_q(Fraction(5, 7)), jumps, 3)
    assert result.model_validate_json(result.model_dump_json()) == result
    assert result.source.jump_distribution == jumps


def test_normalized_masses_with_large_partial_denominators_are_admitted() -> None:
    primes: list[int] = []
    candidate = 10**99
    while len(primes) < 6:
        candidate += 1
        if all(gcd(candidate, prime) == 1 for prime in primes):
            primes.append(candidate)
    atoms = tuple(
        FiniteDistributionAtom(
            value=_q(Fraction(index)),
            probability=_q(Fraction(1, 6 * prime)),
        )
        for index, prime in enumerate(primes)
    ) + tuple(
        FiniteDistributionAtom(
            value=_q(Fraction(index + 6)),
            probability=_q(Fraction(prime - 1, 6 * prime)),
        )
        for index, prime in enumerate(primes)
    )
    jumps = FiniteRationalDistribution(atoms=atoms)
    result = compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 0)
    assert result.cumulants == ()


@pytest.mark.parametrize("pair_count", [1, 256])
def test_complementary_power_of_two_pairs_normalize(pair_count: int) -> None:
    power = 2**1680
    density = pair_count * power
    atoms = tuple(
        FiniteDistributionAtom(
            value=_q(Fraction(2 * index + offset)),
            probability=_q(Fraction(mass, density)),
        )
        for index in range(pair_count)
        for offset, mass in ((0, 1), (1, power - 1))
    )
    jumps = FiniteRationalDistribution(atoms=atoms)
    values = require_input_distribution(
        jumps.atoms, require_canonical=True, max_digits=None
    )
    assert len(values) == 2 * pair_count


def test_nested_power_denominators_are_admitted_by_lcm_budget() -> None:
    atoms = (
        *(
            FiniteDistributionAtom(
                value=_q(Fraction(index)),
                probability=_q(Fraction(4, 5 ** (index + 1))),
            )
            for index in range(60)
        ),
        FiniteDistributionAtom(
            value=_q(Fraction(60)),
            probability=_q(Fraction(1, 5**60)),
        ),
    )
    jumps = FiniteRationalDistribution(atoms=atoms)
    result = compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 0)
    assert result.cumulants == ()


def test_unrelated_tall_denominators_still_hit_the_normalization_bound() -> None:
    primes: list[int] = []
    candidate = 10**79
    while len(primes) < 8:
        candidate += 1
        if all(gcd(candidate, prime) == 1 for prime in primes):
            primes.append(candidate)
    jumps = FiniteRationalDistribution(
        atoms=tuple(
            FiniteDistributionAtom(
                value=_q(Fraction(index)),
                probability=_q(Fraction(1, prime)),
            )
            for index, prime in enumerate(primes)
        )
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 0)
    assert (
        exc_info.value.errors()[0]["type"]
        == "probability.compound_poisson.input_height_bound"
    )


def test_power_of_two_mass_ladder_reaches_exact_last_cumulant() -> None:
    """A 256-atom 2**425 law admits the full cumulant ladder."""
    power = 2**425
    atom_count = 256
    atoms = tuple(
        FiniteDistributionAtom(
            value=_q(Fraction(index)),
            probability=_q(
                Fraction(
                    1 if index < atom_count - 1 else power - (atom_count - 1), power
                )
            ),
        )
        for index in range(atom_count)
    )
    jumps = FiniteRationalDistribution(atoms=atoms)
    result = compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 128)
    assert [row.order for row in result.cumulants] == list(range(1, 129))
    expected = Fraction(
        sum(i**128 for i in range(255)) + (power - 255) * 255**128, power
    )
    assert result.cumulants[-1].jump_raw_moment.as_fraction() == expected
    assert result.cumulants[-1].cumulant.as_fraction() == expected


def test_cumulant_ladder_checkpoints_while_it_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mandatory cumulant ladder observes the request envelope."""
    from jacobian.math.probability import _compound_poisson as compound_module

    calls = 0
    original = request_checkpoint

    def counted(label: str) -> None:
        nonlocal calls
        calls += 1
        original(label)

    monkeypatch.setattr(compound_module, "request_checkpoint", counted)
    jumps = FiniteRationalDistribution(
        atoms=(
            FiniteDistributionAtom(
                value=_q(Fraction(0)), probability=_q(Fraction(1, 2))
            ),
            FiniteDistributionAtom(
                value=_q(Fraction(1)), probability=_q(Fraction(1, 2))
            ),
        )
    )
    compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 128)
    assert calls >= 16


def test_many_unrelated_normalization_buckets_are_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One pair scan plus at most one addition per unrelated denominator."""
    from jacobian.math.probability import _distribution

    composites = {m for d in range(2, 101) for m in range(d * d, 10000, d)}
    primes = sorted(set(range(1010, 10000)) - composites)[:1000]
    calls = 0

    def counted(a: int, b: int) -> int:
        nonlocal calls
        calls += 1
        return gcd(a, b)

    monkeypatch.setattr(_distribution, "gcd", counted)
    atoms = tuple(
        FiniteDistributionAtom(
            value=_q(Fraction(index)),
            probability=_q(Fraction(1, prime)),
        )
        for index, prime in enumerate(primes)
    )
    with pytest.raises(PydanticCustomError, match="normalization exceeds"):
        require_input_distribution(atoms, require_canonical=True)
    assert calls <= len(primes) * (len(primes) + 1) // 2


@pytest.mark.parametrize(
    "primes",
    [
        tuple(
            10**99 + x
            for x in (89_941, 122_229, 985_933, 1_324_957, 1_379_443, 1_561_063)
        ),
        _TALL_PRIMES,
    ],
    ids=["three-bucket", "above-64-buckets"],
)
def test_moment_cancellation_survives_many_kernel_buckets(
    primes: tuple[int, ...],
) -> None:
    """Each triple cancels across three kernels, including beyond 64 terms."""
    size = 3 * len(primes)
    values = sorted(
        {
            value
            for prime in primes
            for value in (
                Fraction(size, 1009 * prime),
                Fraction(size, 1013 * prime),
                Fraction(-size * 2022, 1009 * 1013 * prime),
            )
        }
    )
    assert len(values) == size
    atoms = tuple(
        FiniteDistributionAtom(
            value=_q(value),
            probability=_q(Fraction(1, len(values))),
        )
        for value in values
    )
    jumps = FiniteRationalDistribution(atoms=atoms)
    result = compound_poisson_cumulant_prefix(_q(Fraction(1)), jumps, 1)
    assert result.cumulants[0].jump_raw_moment.as_fraction() == 0
