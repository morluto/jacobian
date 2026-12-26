"""Public native API tests for exact Dirichlet characters."""

from __future__ import annotations

from jacobian.math.number_theory import characters


def test_public_api_exports_only_canonical_value_and_native_operations() -> None:
    assert characters.__all__ == [
        "DirichletCharacter",
        "DirichletCharacterFamily",
        "DirichletCharacterFourierMatrix",
        "DirichletCharacterGroup",
        "DirichletCharacterInflation",
        "DirichletCharacterKernel",
        "DirichletCharacterPrimitiveGaussNormResult",
        "DirichletCharacterRestrictionObstruction",
        "DirichletCharacterRestrictionResult",
        "PrimitiveDirichletCharacter",
        "PrincipalDirichletCharacter",
        "character_group",
        "dirichlet_character_arithmetic_function_twist",
        "dirichlet_character_conductor",
        "dirichlet_character_conjugate",
        "dirichlet_character_fourier_matrix",
        "dirichlet_character_gauss_sum",
        "dirichlet_character_generalized_bernoulli",
        "dirichlet_character_generalized_bernoulli_prefix",
        "dirichlet_character_generalized_gauss_sum",
        "dirichlet_character_group_enumerate",
        "dirichlet_character_inflate",
        "dirichlet_character_inverse",
        "dirichlet_character_jacobi_sum",
        "dirichlet_character_kernel",
        "dirichlet_character_l_value_nonpositive_integer",
        "dirichlet_character_mixed_jacobi_sum",
        "dirichlet_character_order",
        "dirichlet_character_orthogonality",
        "dirichlet_character_orthogonality_over_characters",
        "dirichlet_character_parity",
        "dirichlet_character_power",
        "dirichlet_character_primitive_gauss_norm",
        "dirichlet_character_residue_indicator_expansion",
        "dirichlet_character_restrict_modulus",
        "dirichlet_character_sequence_twist",
        "principal_dirichlet_character",
        "principal_dirichlet_character_value",
        "require_complete_character_group",
    ]
    assert all(hasattr(characters, name) for name in characters.__all__)
