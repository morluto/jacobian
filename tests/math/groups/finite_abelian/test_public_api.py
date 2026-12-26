"""Required public API for jacobian.math.groups.finite_abelian."""

from __future__ import annotations

from tests.math.public_api._exports import assert_public_exports

from jacobian.math.groups import finite_abelian as finite_abelian_groups


def test_required_public_api_symbols() -> None:
    expected = (
        "FiniteAbelianCharacterSumCell",
        "FiniteAbelianCharacterSumIntervalProfileRequest",
        "FiniteAbelianCharacterSumIntervalProfileResult",
        "FiniteAbelianCharacterSumIntervalProfileSource",
        "FiniteAbelianGroupElement",
        "FiniteAbelianGroupFactorizationResult",
        "FiniteAbelianNonorthogonalityWitness",
        "FiniteAbelianProductGroup",
        "FiniteAbelianRepresentationCount",
        "FiniteAbelianRepresentationWitness",
        "FiniteAbelianSpectralPairResult",
        "FiniteAbelianSpectralPairSource",
        "FiniteAbelianSubset",
        "compute_finite_abelian_character_sum_interval_profile",
        "decide_finite_abelian_spectral_pair",
        "finite_abelian_group_factorization",
        "verify_finite_abelian_group_factorization",
    )
    assert_public_exports(finite_abelian_groups, expected)
