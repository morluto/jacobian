"""Positive-degree exactness profiles for finite-module Koszul complexes."""

from tests.math.koszul._examples import q, scalar_complex

from jacobian.math.koszul.module_models import (
    ModuleKoszulHomologyRequest,
)
from jacobian.math.koszul.module_operations import (
    module_koszul_exactness_profile,
)


def test_unit_sequence_is_acyclic_above_degree_zero() -> None:
    result = module_koszul_exactness_profile(
        ModuleKoszulHomologyRequest(complex=scalar_complex(((q(1),),)))
    )
    assert result.homology_dimensions == (0, 0)
    assert result.acyclic_above_zero
    assert result.first_nonzero_degree is None
    assert result.first_nonzero_class is None


def test_zero_sequence_returns_first_higher_homology_class() -> None:
    result = module_koszul_exactness_profile(
        ModuleKoszulHomologyRequest(complex=scalar_complex(((q(0),), (q(0),))))
    )
    assert result.homology_dimensions == (1, 2, 1)
    assert not result.acyclic_above_zero
    assert result.first_nonzero_degree == 1
    assert result.first_nonzero_class == (q(1), q(0))


def test_empty_sequence_has_no_positive_degree_and_does_not_require_h0_vanish() -> None:
    result = module_koszul_exactness_profile(
        ModuleKoszulHomologyRequest(complex=scalar_complex(()))
    )
    assert result.homology_dimensions == (1,)
    assert result.acyclic_above_zero
