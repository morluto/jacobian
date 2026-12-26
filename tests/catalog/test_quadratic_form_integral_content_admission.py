"""Public integral-content admission bounds retained forms before copying."""

import pytest

from jacobian._exact import CanonicalRational
from jacobian.catalog.catalog import Catalog
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.number_theory.quadratic_forms.general.operations import (
    integral_coefficient_content,
)
from jacobian.math.number_theory.quadratic_forms.general.values import (
    RationalQuadraticForm,
)


def _diagonal(size: int, denominator: int) -> RationalQuadraticForm:
    return RationalQuadraticForm(
        axis=tuple(f"x{i}" for i in range(size)),
        diagonal_coefficients=(CanonicalRational(num=1, den=denominator),) * size,
    )


@pytest.mark.parametrize("forged", [False, True])
def test_unadmitted_forms_are_never_copied(
    monkeypatch: pytest.MonkeyPatch, forged: bool
) -> None:
    operation = Catalog.open().operation("quadratic_form.integral_content.compute")
    assert operation is not None
    expected: (
        type[OperationDomainValidationError] | type[OperationResourceAdmissionError]
    )
    if forged:
        form = RationalQuadraticForm.model_construct(
            axis=(["nested"],), diagonal_coefficients=(CanonicalRational(num=1, den=1),)
        )
        request = operation.request_type.model_construct(form=form)
        expected = OperationDomainValidationError
        code = "quadratic_form.form_structure"
    else:
        request = operation.request_type(form=_diagonal(4097, 1))
        expected = OperationResourceAdmissionError
        code = "quadratic_form.invariant_support_bound"

    def refuse_dump(*_args: object, **_kwargs: object) -> None:
        pytest.fail("unadmitted form copied before refusal")

    monkeypatch.setattr(RationalQuadraticForm, "model_dump", refuse_dump)
    with pytest.raises(expected) as refusal:
        operation.run(request)
    assert refusal.value.errors()[0]["type"] == code


@pytest.mark.parametrize("support", [1, 4097])
def test_catalog_and_native_content_admit_support_before_integrality(
    support: int,
) -> None:
    operation = Catalog.open().operation("quadratic_form.integral_content.compute")
    assert operation is not None
    form = _diagonal(support, 2)
    request = operation.request_type(form=form)
    expected = (
        OperationResourceAdmissionError
        if support > 4096
        else OperationDomainValidationError
    )
    code = (
        "quadratic_form.invariant_support_bound"
        if support > 4096
        else "quadratic_form.nonintegral_form"
    )

    with pytest.raises(expected) as catalog_refusal:
        operation.run(request)
    with pytest.raises(expected) as native_refusal:
        integral_coefficient_content(form)

    assert catalog_refusal.value.errors()[0]["type"] == code
    assert native_refusal.value.errors()[0]["type"] == code


def test_catalog_content_refuses_a_forged_request_missing_its_form() -> None:
    operation = Catalog.open().operation("quadratic_form.integral_content.compute")
    assert operation is not None
    request = operation.request_type.model_construct()
    with pytest.raises(OperationDomainValidationError) as refusal:
        operation.run(request)
    assert refusal.value.errors()[0]["type"] == "quadratic_form.form_type"


def test_catalog_content_refuses_invalid_native_request_type() -> None:
    operation = Catalog.open().operation("quadratic_form.integral_content.compute")
    assert operation is not None
    with pytest.raises(OperationDomainValidationError) as refusal:
        operation.run(None)
    assert refusal.value.errors()[0]["type"] == "quadratic_form.content_request_type"
