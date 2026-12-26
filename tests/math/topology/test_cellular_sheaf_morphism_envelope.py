"""Ordering regressions for the cellular-sheaf morphism envelope."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from tests.math.topology._triangle import q as _q
from tests.math.topology._triangle import triangle_sheaf

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.topology.cellular_sheaves import (
    FiniteCellularSheaf,
    SheafField,
    SheafMorphismResult,
    morphism,
    morphism_cokernel,
)
from jacobian.math.topology.cellular_sheaves.morphism_cokernel import (
    SheafMorphismCokernelResult,
    cokernel_of_morphism,
)


def _identity_morphism() -> SheafMorphismResult:
    sheaf = triangle_sheaf(rank=2)
    identity = ((_q(1), _q(0)), (_q(0), _q(1)))
    return morphism(
        sheaf, sheaf, tuple((cell, identity) for cell in sheaf.canonical_face_order)
    )


def _forbid_reconstruction(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(sheaf: FiniteCellularSheaf, *, role: str) -> None:
        pytest.fail(f"reconstructed {role} before admission")

    monkeypatch.setattr(morphism_cokernel, "_readmit_parent_sheaf", unexpected)


@pytest.mark.parametrize(
    ("limit", "budget", "reason"),
    (
        # Rank two on the triangle costs 640 work and 8128 digit units
        # before rebuilding the two parents adds 192 and 168 respectively.
        ("MAX_SHEAF_MORPHISM_WORK", 800, "work_bound"),
        ("MAX_SHEAF_MORPHISM_OUTPUT_DIGIT_WORK", 8250, "output_bound"),
    ),
)
def test_cokernel_prices_both_parents_before_reconstruction(
    monkeypatch: pytest.MonkeyPatch, limit: str, budget: int, reason: str
) -> None:
    _forbid_reconstruction(monkeypatch)
    monkeypatch.setattr(morphism_cokernel, limit, budget)
    with pytest.raises(OperationResourceAdmissionError) as error:
        cokernel_of_morphism(_identity_morphism())

    assert (
        error.value.errors()[0]["type"]
        == f"topology.cellular_sheaf.morphism_cokernel.{reason}"
    )


def test_cokernel_still_computes_its_quotient_within_the_envelope() -> None:
    """Moving the admission earlier must not change an admitted result."""
    value = _identity_morphism()
    result = cokernel_of_morphism(value)

    assert result.cokernel.coefficient_field is SheafField.RATIONAL
    assert result.cokernel.complex == value.source.complex
    assert result.projection.components
    assert all(not stalk.basis for stalk in result.cokernel.stalks)
    restored = SheafMorphismCokernelResult.model_validate_json(result.model_dump_json())
    assert restored == result
    assert cokernel_of_morphism(restored.projection).cokernel == result.cokernel


@pytest.mark.parametrize("role", ("source", "target"))
@pytest.mark.parametrize("container", ("cover_restrictions", "derived_restrictions"))
def test_cokernel_validates_restriction_axes_before_pricing_the_diagram(
    monkeypatch: pytest.MonkeyPatch, role: str, container: str
) -> None:
    morphism_value = _identity_morphism()
    parent = getattr(morphism_value, role)
    restrictions = getattr(parent, container)
    forged_restriction = restrictions[0].model_copy(update={"target": ("unknown",)})
    forged_parent = parent.model_copy(
        update={container: (forged_restriction, *restrictions[1:])}
    )
    _forbid_reconstruction(monkeypatch)

    with pytest.raises(OperationDomainValidationError) as error:
        cokernel_of_morphism(morphism_value.model_copy(update={role: forged_parent}))

    assert error.value.errors()[0]["type"].endswith("parent_structure")


@pytest.mark.parametrize("role", ("source", "target"))
def test_cokernel_bounds_parent_shape_before_structural_revalidation(
    monkeypatch: pytest.MonkeyPatch, role: str
) -> None:
    morphism_value = _identity_morphism()
    parent = getattr(morphism_value, role)
    forged_parent = parent.model_copy(
        update={"derived_restrictions": parent.derived_restrictions * 1000}
    )
    _forbid_reconstruction(monkeypatch)

    with pytest.raises(OperationResourceAdmissionError) as error:
        cokernel_of_morphism(morphism_value.model_copy(update={role: forged_parent}))

    assert error.value.errors()[0]["type"] == (
        "topology.cellular_sheaf.morphism_cokernel.parent_shape"
    )


@pytest.mark.parametrize("axis", ("components", "component", "matrix", "row"))
def test_cokernel_rejects_component_container_subclasses_before_traversal(
    axis: str,
) -> None:
    class UnvisitedTuple(tuple[object, ...]):
        def __len__(self) -> int:
            raise AssertionError("admission must not inspect subclass length")

        def __iter__(self) -> Iterator[object]:
            raise AssertionError("admission must not invoke subclass iterator")

    value = _identity_morphism()
    cell, matrix = value.components[0]
    components: tuple[object, ...]
    if axis == "components":
        components = UnvisitedTuple(value.components)
    elif axis == "component":
        components = (UnvisitedTuple((cell, matrix)), *value.components[1:])
    elif axis == "matrix":
        components = ((cell, UnvisitedTuple(matrix)), *value.components[1:])
    else:
        components = (
            (cell, (UnvisitedTuple(matrix[0]), *matrix[1:])),
            *value.components[1:],
        )
    with pytest.raises(OperationDomainValidationError) as error:
        cokernel_of_morphism(value.model_copy(update={"components": components}))
    assert error.value.errors()[0]["type"].endswith("component_structure")


@pytest.mark.parametrize("role", ("source", "target"))
@pytest.mark.parametrize(
    "container", ("stalks", "cover_restrictions", "derived_restrictions")
)
def test_cokernel_parent_shape_errors_keep_the_cokernel_owner(
    role: str, container: str
) -> None:
    value = _identity_morphism()
    parent = getattr(value, role).model_copy(update={container: None})
    with pytest.raises(OperationDomainValidationError) as error:
        cokernel_of_morphism(value.model_copy(update={role: parent}))
    assert type(error.value) is OperationDomainValidationError
    assert error.value.errors()[0]["type"] == (
        "topology.cellular_sheaf.morphism_cokernel.parent_structure"
    )
