from tests.math.koszul._examples import q, regular_module

from jacobian.math.koszul.module_models import (
    ModuleKoszulDifferentialRequest,
    ModuleKoszulRequest,
)
from jacobian.math.koszul.module_operations import module_koszul_differential


def test_degree_two_differential_matches_independent_wedge_formula() -> None:
    algebra, module = regular_module()
    # d_2(1 tensor e_12) = e tensor e_2 - 1 tensor e_1.
    request = ModuleKoszulRequest(
        algebra=algebra,
        module=module,
        sequence=((q(0), q(1)), (q(1), q(0))),
    )
    result = module_koszul_differential(
        ModuleKoszulDifferentialRequest(request=request, degree=2)
    )

    assert result.source_wedges == ((0, 1),)
    assert result.target_wedges == ((0,), (1,))
    assert result.differential.row_count == 4
    assert result.differential.column_count == 2
    assert result.differential.entries == (
        (0, 0, q(-1)),
        (1, 1, q(-1)),
        (3, 0, q(1)),
    )
