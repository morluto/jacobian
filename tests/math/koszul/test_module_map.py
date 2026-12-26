"""Functorial transport of finite-module Koszul complexes."""

from fractions import Fraction

import pytest
from tests.math.koszul._examples import (
    apply_sparse,
    q,
    regular_module,
)

from jacobian.canonical import encode_strict_json
from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.koszul.module_models import (
    BasedFiniteModule,
    ModuleKoszulChainMap,
)
from jacobian.math.koszul.module_operations import module_koszul_map


def test_multiplication_by_nilpotent_induces_exact_chain_map() -> None:
    algebra, module = regular_module()
    result = module_koszul_map(
        algebra,
        module,
        module,
        ((q(0), q(1)),),
        ((q(0), q(0)), (q(1), q(0))),
    )
    assert result.source_complex.differentials[0].entries == ((1, 0, q(1)),)
    assert result.degree_maps[0].entries == ((1, 0, q(1)),)
    assert result.degree_maps[1].entries == ((1, 0, q(1)),)

    # Both composites vanish because e squared is zero.
    for column in range(2):
        vector = {column: Fraction(1)}
        assert not apply_sparse(
            result.target_complex.differentials[0],
            apply_sparse(result.degree_maps[1], vector),
        )
        assert not apply_sparse(
            result.degree_maps[0],
            apply_sparse(result.source_complex.differentials[0], vector),
        )
    assert (
        ModuleKoszulChainMap.model_validate_json(
            encode_strict_json(result.model_dump(mode="json")), strict=True
        )
        == result
    )


def test_non_module_linear_map_is_rejected() -> None:
    algebra, module = regular_module()
    with pytest.raises(OperationDomainValidationError) as error:
        module_koszul_map(
            algebra, module, module, ((q(0), q(1)),), ((q(1), q(0)), (q(0), q(0)))
        )
    assert error.value.errors()[0]["type"] == "koszul.module.map_not_linear"


def test_map_to_zero_module_retains_zero_chain_axes() -> None:
    algebra, source = regular_module()
    target = BasedFiniteModule(
        algebra=algebra,
        basis=(),
        action=((), ()),
    )
    result = module_koszul_map(algebra, source, target, ((q(0), q(1)),), ())
    assert result.target_complex.basis_sizes == (0, 0)
    assert tuple(
        (matrix.row_count, matrix.column_count) for matrix in result.degree_maps
    ) == (
        (0, 2),
        (0, 2),
    )
    assert all(not matrix.entries for matrix in result.degree_maps)
