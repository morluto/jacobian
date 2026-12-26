"""Small exact Koszul inputs and independent sparse matrix action."""

from collections.abc import Mapping
from fractions import Fraction

from jacobian._exact import CanonicalRational
from jacobian.math.koszul.module_models import (
    BasedFiniteModule,
    FiniteCommutativeAlgebra,
    ModuleChainMapMatrix,
    ModuleDifferential,
    ModuleKoszulComplex,
    ModuleKoszulRequest,
)
from jacobian.math.koszul.module_operations import module_koszul_complex


def q(value: int | Fraction) -> CanonicalRational:
    return CanonicalRational.from_fraction(Fraction(value))


def dual_numbers(label: str = "1") -> FiniteCommutativeAlgebra:
    return FiniteCommutativeAlgebra(
        basis=(label, "e"),
        multiplication=(
            ((q(1), q(0)), (q(0), q(1))),
            ((q(0), q(1)), (q(0), q(0))),
        ),
        unit=(q(1), q(0)),
    )


def regular_module(
    label: str = "1",
) -> tuple[FiniteCommutativeAlgebra, BasedFiniteModule]:
    algebra = dual_numbers(label)
    module = BasedFiniteModule(
        algebra=algebra,
        basis=(label, "e"),
        action=(
            ((q(1), q(0)), (q(0), q(1))),
            ((q(0), q(0)), (q(1), q(0))),
        ),
    )
    return algebra, module


def scalar_module() -> tuple[FiniteCommutativeAlgebra, BasedFiniteModule]:
    algebra = FiniteCommutativeAlgebra(
        basis=("1",), multiplication=(((q(1),),),), unit=(q(1),)
    )
    module = BasedFiniteModule(algebra=algebra, basis=("m",), action=(((q(1),),),))
    return algebra, module


def scalar_complex(
    sequence: tuple[tuple[CanonicalRational, ...], ...],
) -> ModuleKoszulComplex:
    algebra, module = scalar_module()
    return module_koszul_complex(
        ModuleKoszulRequest(algebra=algebra, module=module, sequence=sequence)
    )


def apply_sparse(
    matrix: ModuleChainMapMatrix | ModuleDifferential, vector: Mapping[int, Fraction]
) -> dict[int, Fraction]:
    result: dict[int, Fraction] = {}
    for row, column, coefficient in matrix.entries:
        value = vector.get(column, Fraction(0))
        if value:
            result[row] = result.get(row, Fraction(0)) + value * Fraction(
                coefficient.num, coefficient.den
            )
    return {index: value for index, value in result.items() if value}
