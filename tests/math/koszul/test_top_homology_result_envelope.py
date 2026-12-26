"""The top-homology result envelope must bound what the result retains."""

from __future__ import annotations

import pytest
from tests.math.koszul._examples import q, regular_module

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import OperationResourceAdmissionError
from jacobian.math.koszul import module_operations
from jacobian.math.koszul.module_models import (
    BasedFiniteModule,
    FiniteCommutativeAlgebra,
    ModuleDifferential,
    ModuleKoszulRequest,
    ModuleKoszulTopHomology,
)
from jacobian.math.koszul.module_operations import (
    module_koszul_complex,
    module_koszul_top_homology,
)


def _compute(
    module: BasedFiniteModule,
    sequence: tuple[tuple[CanonicalRational, ...], ...],
) -> ModuleKoszulTopHomology:
    complex_value = module_koszul_complex(
        ModuleKoszulRequest(algebra=module.algebra, module=module, sequence=sequence)
    )
    return module_koszul_top_homology(complex_value)


def test_a_very_long_basis_label_is_refused_before_any_kernel_work() -> None:
    """The carriers impose no string-length limit, so input size must be charged.

    The label appears in the algebra, module, and retained complexes, so an
    unbounded native call would copy megabytes of caller data before the
    result envelope could count it. The bounded input snapshot refuses it
    first; ``test_equal_length_labels_have_the_same_intrinsic_admission``
    covers the result envelope itself with a lowered retained-cell cap.
    """
    _, module = regular_module("L" * 3_000_000)
    with pytest.raises(OperationResourceAdmissionError) as refusal:
        _compute(module, ((q(0), q(1)),))
    assert refusal.value.errors()[0]["type"] == "koszul.module.native_shape_budget"


@pytest.mark.parametrize(
    "character",
    ("L", "é", "😀", '"', "\\", "\n"),
    ids=("ascii", "accent", "astral", "quote", "slash", "newline"),
)
def test_equal_length_labels_have_the_same_intrinsic_admission(
    monkeypatch: pytest.MonkeyPatch, character: str
) -> None:
    label = character * 1000
    _, module = regular_module(label)
    value = module_koszul_complex(
        ModuleKoszulRequest(
            algebra=module.algebra, module=module, sequence=((q(0), q(1)),)
        )
    )
    monkeypatch.setattr(module_operations, "MAX_KOSZUL_TOP_HOMOLOGY_RESULT_CELLS", 6000)
    result = module_koszul_top_homology(value)
    assert result.module.basis[0] == label
    assert result.annihilator_basis == result.top_homology_basis == ((q(0), q(1)),)
    assert (
        ModuleKoszulTopHomology.model_validate_json(result.model_dump_json()) == result
    )


def test_native_admission_never_uses_json_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, module = regular_module("1")
    value = module_koszul_complex(
        ModuleKoszulRequest(
            algebra=module.algebra, module=module, sequence=((q(0), q(1)),)
        )
    )
    serializations: list[object] = []

    def forbidden_json(self: object) -> str:
        serializations.append(self)
        raise AssertionError("native admission attempted JSON serialization")

    for model in (FiniteCommutativeAlgebra, BasedFiniteModule, ModuleDifferential):
        monkeypatch.setattr(model, "model_dump_json", forbidden_json)
    result = module_koszul_top_homology(value)
    assert result.top_homology_basis == ((q(0), q(1)),)
    assert serializations == []


def test_large_unicode_labels_remain_admitted_and_compose() -> None:
    label = "😀" * 100_000
    _, module = regular_module(label)
    result = _compute(module, ((q(0), q(1)),))
    decoded = ModuleKoszulTopHomology.model_validate_json(result.model_dump_json())
    assert decoded == result
    assert decoded.annihilator_basis == ((q(0), q(1)),)
