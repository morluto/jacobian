from fractions import Fraction

import pytest

from jacobian._exact import CanonicalRational
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.number_theory.modular_forms import (
    ModularFormCoordinates,
    ModularFormSpace,
    modular_form_basis_frame,
    modular_form_basis_q_expansions,
    modular_form_coordinates_hecke,
    modular_form_coordinates_to_frame,
    modular_form_hecke_matrix_in_frame,
    sturm_bound,
)
from jacobian.math.number_theory.modular_forms import basis as basis_module
from jacobian.math.number_theory.modular_forms._models import (
    ModularFormBasisFrameRequest,
)
from jacobian.math.number_theory.modular_forms.pari_backend import (
    pari_gamma0_rational_basis,
)
from jacobian.math.number_theory.modular_forms.values import (
    ModularFormChangeOfBasisFrame,
    ModularFormFramedHeckeMatrix,
)


def _rat(value: int) -> CanonicalRational:
    return CanonicalRational(num=value, den=1)


def _frame() -> ModularFormChangeOfBasisFrame:
    space = ModularFormSpace(level=1, weight=12, kind="M")
    return modular_form_basis_frame(
        ModularFormBasisFrameRequest(
            space=space,
            source_basis_id="level-one-e4-e6-monomials-v1",
            source_labels=("E4^3", "E6^2"),
            labels=("c1", "c2"),
            # c1=E4^3+E6^2 and c2=E6^2.
            entries=((_rat(1), _rat(0)), (_rat(1), _rat(1))),
        )
    )


def test_framed_hecke_matrix_is_exact_conjugate_and_matches_coordinate_action() -> None:
    frame = _frame()

    result = modular_form_hecke_matrix_in_frame(frame, 2)

    assert result.row_labels == result.column_labels == ("c1", "c2")
    entries = tuple(
        tuple(value.as_fraction() for value in row) for row in result.entries
    )
    assert entries == (
        (Fraction(2622), Fraction(1323)),
        (Fraction(-1146), Fraction(-597)),
    )
    assert (
        ModularFormFramedHeckeMatrix.model_validate_json(result.model_dump_json())
        == result
    )

    for column, canonical_coordinates in enumerate(((1, 1), (0, 1))):
        canonical_form = ModularFormCoordinates(
            space=frame.space,
            basis_id=frame.source_basis_id,
            coordinates=tuple(_rat(value) for value in canonical_coordinates),
        )
        canonical_image = modular_form_coordinates_hecke(canonical_form, 2)
        framed_image = modular_form_coordinates_to_frame(frame, canonical_image)
        assert tuple(
            value.as_fraction() for value in framed_image.coordinates
        ) == tuple(entries[row][column] for row in range(2))


def test_pari_frame_reuses_the_hecke_basis_and_charges_it_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    space = ModularFormSpace(level=11, weight=4, kind="M")
    bound = sturm_bound(space).bound
    canonical = modular_form_basis_q_expansions(space, 3 * bound + 1)
    labels = tuple(element.label for element in canonical.elements)
    frame = modular_form_basis_frame(
        ModularFormBasisFrameRequest(
            space=space,
            source_basis_id=canonical.basis_id,
            source_labels=labels,
            labels=tuple(f"c{index}" for index in range(len(labels))),
            entries=tuple(
                tuple(_rat(int(row == column)) for column in range(len(labels)))
                for row in range(len(labels))
            ),
        )
    )

    source_orders: list[int] = []

    def record(
        source: ModularFormSpace,
        precision: int,
        sturm_precision: int,
        dimension: int,
        *,
        admitted_work: int,
        admitted_rref_digits: int,
    ) -> tuple[tuple[Fraction, ...], ...]:
        source_orders.append(precision)
        return pari_gamma0_rational_basis(
            source,
            precision,
            sturm_precision,
            dimension,
            admitted_work=admitted_work,
            admitted_rref_digits=admitted_rref_digits,
        )

    monkeypatch.setattr(basis_module, "pari_gamma0_rational_basis", record)
    result = modular_form_hecke_matrix_in_frame(frame, 3)
    # In the identity frame each column combines the source q-expansions
    # into T_3(f), whose coefficients through the Sturm bound determine f.
    expansions = [
        [value.as_fraction() for value in element.expansion.q_expansion.coefficients]
        for element in canonical.elements
    ]
    for column, vector in enumerate(expansions):
        for n in range(bound + 1):
            expected = vector[3 * n] + (
                3 ** (space.weight - 1) * vector[n // 3] if n % 3 == 0 else 0
            )
            actual = sum(
                result.entries[row][column].as_fraction() * source[n]
                for row, source in enumerate(expansions)
            )
            assert actual == expected
    assert result.row_labels == result.column_labels == frame.labels
    assert source_orders == [3 * bound + 1]

    source_orders.clear()
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        modular_form_hecke_matrix_in_frame(frame, 5)
    assert exc_info.value.errors()[0]["type"] == "modular_form.hecke_matrix_work_bound"
    assert source_orders == []

    wrong_labels = frame.model_copy(update={"source_labels": labels[::-1]})
    with pytest.raises(OperationDomainValidationError) as mismatch:
        modular_form_hecke_matrix_in_frame(wrong_labels, 3)
    assert mismatch.value.errors()[0]["type"] == "modular_form.frame_source_basis"


def test_zero_dimensional_cusp_space_has_empty_framed_hecke_matrix() -> None:
    space = ModularFormSpace(level=1, weight=4, kind="S")
    frame = modular_form_basis_frame(
        ModularFormBasisFrameRequest(
            space=space,
            source_basis_id="level-one-e4-e6-monomials-v1",
            source_labels=(),
            labels=(),
            entries=(),
        )
    )

    result = modular_form_hecke_matrix_in_frame(frame, 1)

    assert result.entries == ()
    assert result.row_labels == result.column_labels == ()
