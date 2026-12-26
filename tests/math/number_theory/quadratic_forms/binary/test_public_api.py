"""Public native API tests for integral binary quadratic forms."""

from jacobian.math.number_theory.quadratic_forms import binary as forms


def test_public_form_value_and_native_functions_compose_after_serialization() -> None:
    checked = forms.check(5, 3, 1)
    assert checked.form is not None

    form = forms.PrimitivePositiveDefiniteBinaryQuadraticForm.model_validate(
        checked.model_dump(mode="json")["form"]
    )
    assert forms.evaluate(form, 1, 0) == 5
    assert forms.reduced_form(form).model_dump() == {
        "a": 1,
        "b": 1,
        "c": 3,
    }
    rows = forms.representations(form, 5)
    assert [(row.x, row.y) for row in rows] == [(-1, 0), (-1, 3), (1, -3), (1, 0)]
    assert all(isinstance(row, forms.BinaryQuadraticFormRepresentation) for row in rows)


def test_public_proper_class_values_compose_without_representation_translation() -> (
    None
):
    first = forms.ProperBinaryQuadraticFormClass(
        representative=forms.PrimitivePositiveDefiniteBinaryQuadraticForm(
            a=2, b=-1, c=3
        )
    )
    second = forms.ProperBinaryQuadraticFormClass.model_validate_json(
        first.model_dump_json()
    )

    result = forms.compose_classes(first, second)

    assert isinstance(
        result,
        forms.BinaryQuadraticFormClassCompositionResult,
    )
    assert result.product == forms.ProperBinaryQuadraticFormClass(
        representative=forms.PrimitivePositiveDefiniteBinaryQuadraticForm(a=2, b=1, c=3)
    )
