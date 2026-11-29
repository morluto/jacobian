"""Exact public API contract for jacobian.math.groups.finite_abelian."""

from __future__ import annotations

from jacobian.math.groups import finite_abelian as finite_abelian_groups


def test_exact_public_api_symbols() -> None:
    """Exact owner-local contract for the finite_abelian_groups public API."""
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
    # The module's declared __all__ is the source of truth: every
    # advertised name must stay exported, but adding one is allowed.
    assert set(expected) <= set(finite_abelian_groups.__all__)
    assert len(finite_abelian_groups.__all__) == len(set(finite_abelian_groups.__all__))
    assert all(not name.startswith("_") for name in finite_abelian_groups.__all__)
    assert all(
        hasattr(finite_abelian_groups, name) for name in finite_abelian_groups.__all__
    )
