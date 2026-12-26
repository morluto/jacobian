"""Known-answer and adversarial tests for finite semigroup operations."""

from __future__ import annotations

from typing import TypedDict

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.finite_semigroups._models import (
    ElementPowerRequest,
    FiniteSemigroup,
    GeneratedSubsemigroupRequest,
    GreenRelationsRequest,
    GreenRelationsResult,
    IdempotentsRequest,
    NilpotentElementsRequest,
    PowerProfileRequest,
    PrincipalIdealsRequest,
)
from jacobian.math.finite_semigroups._tools import (
    _run_element_power,
    _run_generated_subsemigroup,
    _run_green_relations,
    _run_idempotents,
    _run_nilpotent_elements,
    _run_power_profile,
    _run_principal_ideals,
)
from jacobian.math.finite_semigroups.operations import (
    element_power,
    generated_subsemigroup,
    idempotents,
    nilpotent_elements,
    power_profile,
    principal_ideals,
    regular_elements,
    verify_generated_subsemigroup,
)


class SemigroupWire(TypedDict):
    """Raw fixture shape passed through Pydantic at validation boundaries."""

    elements: list[str]
    multiplication: list[list[str]]


def _finite_semigroup(data: SemigroupWire) -> FiniteSemigroup:
    """Validate a raw semigroup fixture into the public domain model."""

    return FiniteSemigroup.model_validate(data)


def test_native_surface_accepts_semigroup_value() -> None:
    semigroup = _finite_semigroup(Z3)

    assert power_profile(semigroup, "1").period == 3
    assert generated_subsemigroup(semigroup, ("1",)).elements == semigroup.elements
    assert element_power(semigroup, "1", 2).power == "2"
    assert idempotents(semigroup).idempotents == ("0",)
    assert principal_ideals(semigroup, ("1",)).ideals == (("0", "1", "2"),)
    assert (
        tuple(
            element
            for element, _witness in regular_elements(semigroup).regular_elements
        )
        == semigroup.elements
    )


def test_regular_elements_use_the_ax_a_definition() -> None:
    semigroup = _finite_semigroup(MATRIX_UNITS)
    result = regular_elements(semigroup)
    assert result.regular_elements == (
        ("0", "0"),
        ("e11", "e11"),
        ("e12", "e21"),
        ("e21", "e12"),
        ("e22", "e22"),
    )
    restored = type(result).model_validate_json(result.model_dump_json())
    assert restored == result

    forged = result.model_dump(mode="json")
    forged["regular_elements"][0][1] = "not-in-source"
    with pytest.raises(ValidationError) as exc_info:
        type(result).model_validate(forged)
    assert exc_info.value.errors()[0]["type"] == "finite_semigroup.regular_row_axis"


def test_nilpotent_elements_return_least_exponents_and_require_absorbing_zero() -> None:
    semigroup = _finite_semigroup(NILPOTENT_CHAIN)
    result = _run_nilpotent_elements(
        NilpotentElementsRequest(semigroup=semigroup, zero="0")
    )
    assert result.nilpotent_elements == (
        ("0", 1),
        ("a", 3),
        ("b", 2),
        ("c", 2),
    )
    restored = type(result).model_validate_json(result.model_dump_json())
    assert restored == result

    forged = result.model_dump(mode="json")
    forged["nilpotent_elements"][1][0] = "not-in-source"
    with pytest.raises(ValidationError) as exc_info:
        type(result).model_validate(forged)
    assert exc_info.value.errors()[0]["type"] == "finite_semigroup.nilpotent_row_axis"
    with pytest.raises(OperationDomainValidationError) as error:
        nilpotent_elements(_finite_semigroup(Z3), "0")
    assert error.value.errors()[0]["type"] == "finite_semigroup.not_absorbing_zero"


# Z/3Z as a semigroup under addition mod 3
Z3: SemigroupWire = {
    "elements": ["0", "1", "2"],
    "multiplication": [
        ["0", "1", "2"],
        ["1", "2", "0"],
        ["2", "0", "1"],
    ],
}

# A band semigroup (idempotent): {a, b} with a*a=a, b*b=b, a*b=a, b*a=b
BAND: SemigroupWire = {
    "elements": ["a", "b"],
    "multiplication": [
        ["a", "a"],
        ["b", "b"],
    ],
}

# Null semigroup: x*y = 0 for all x, y
NULL_SG: SemigroupWire = {
    "elements": ["0", "x", "y"],
    "multiplication": [
        ["0", "0", "0"],
        ["0", "0", "0"],
        ["0", "0", "0"],
    ],
}

# A nilpotent chain with distinct least exponents: a^2=b, a^3=0, b^2=0,
# and c^2=0.
NILPOTENT_CHAIN: SemigroupWire = {
    "elements": ["0", "a", "b", "c"],
    "multiplication": [
        ["0", "0", "0", "0"],
        ["0", "b", "0", "0"],
        ["0", "0", "0", "0"],
        ["0", "0", "0", "0"],
    ],
}

# Monogenic semigroup <a> with a^1=x, a^2=y, a^3=z, a^4=y (index 2, period 2).
CYCLIC_TAIL: SemigroupWire = {
    "elements": ["x", "y", "z"],
    "multiplication": [
        ["y", "z", "y"],
        ["z", "y", "z"],
        ["y", "z", "y"],
    ],
}

# The five matrix units of the 2x2 Brandt semigroup, with zero.
MATRIX_UNITS: SemigroupWire = {
    "elements": ["0", "e11", "e12", "e21", "e22"],
    "multiplication": [
        ["0", "0", "0", "0", "0"],
        ["0", "e11", "e12", "0", "0"],
        ["0", "0", "0", "e11", "e12"],
        ["0", "e21", "e22", "0", "0"],
        ["0", "0", "0", "e21", "e22"],
    ],
}


class TestFiniteSemigroup:
    def test_associativity_check_matches_exhaustive_two_element_tables(self) -> None:
        # Independently check all 2^(2*2) labeled binary operations against
        # the defining triple identity, including both successful and failing
        # operation-level checks.
        for encoded in range(16):
            table = tuple(
                tuple(str((encoded >> (2 * i + j)) & 1) for j in range(2))
                for i in range(2)
            )
            semigroup = FiniteSemigroup(elements=("0", "1"), multiplication=table)
            expected = all(
                table[int(table[i][j])][k] == table[i][int(table[j][k])]
                for i in range(2)
                for j in range(2)
                for k in range(2)
            )
            if expected:
                idempotents(semigroup)
            else:
                with pytest.raises(OperationDomainValidationError) as error:
                    idempotents(semigroup)
                assert (
                    error.value.errors()[0]["type"]
                    == "finite_semigroup.not_associative"
                )

    def test_non_associative_rejected(self) -> None:
        # (a*b)*a = b*a = c, but a*(b*a) = a*c = a, so non-associative
        semigroup = FiniteSemigroup.model_validate(
            {
                "elements": ["a", "b", "c"],
                "multiplication": [
                    ["a", "b", "a"],
                    ["c", "a", "b"],
                    ["c", "b", "c"],
                ],
            }
        )
        with pytest.raises(OperationDomainValidationError) as error:
            power_profile(semigroup, "a")
        assert error.value.errors()[0]["type"] == "finite_semigroup.not_associative"

    def test_undeclared_product_rejected(self) -> None:
        with pytest.raises(ValidationError) as error:
            FiniteSemigroup.model_validate(
                {
                    "elements": ["a", "b"],
                    "multiplication": [
                        ["a", "z"],
                        ["a", "b"],
                    ],
                }
            )
        assert (
            error.value.errors()[0]["type"] == "finite_semigroup.product_not_declared"
        )

    def test_overlong_label_rejected(self) -> None:
        with pytest.raises(ValidationError) as error:
            FiniteSemigroup.model_validate(
                {
                    "elements": ["a", "x" * 65],
                    "multiplication": [
                        ["a", "a"],
                        ["a", "a"],
                    ],
                }
            )
        assert error.value.errors()[0]["type"] == "string_too_long"


@pytest.mark.parametrize(
    ("source", "element", "powers", "index", "period", "idempotent"),
    [
        (Z3, "1", ("1", "2", "0"), 1, 3, "0"),
        (Z3, "0", ("0",), 1, 1, "0"),
        (BAND, "a", ("a",), 1, 1, "a"),
        (NULL_SG, "x", ("x", "0"), 2, 1, "0"),
        (CYCLIC_TAIL, "x", ("x", "y", "z"), 2, 2, "y"),
    ],
)
def test_power_profile(
    source: SemigroupWire,
    element: str,
    powers: tuple[str, ...],
    index: int,
    period: int,
    idempotent: str,
) -> None:
    sg = _finite_semigroup(source)
    result = _run_power_profile(PowerProfileRequest(semigroup=sg, element=element))
    assert result.element == element
    assert result.powers == result.cyclic_subsemigroup == powers
    assert (result.index, result.period, result.idempotent) == (
        index,
        period,
        idempotent,
    )
    e = sg.elements.index(idempotent)
    assert sg.multiplication[e][e] == idempotent
    # Include the first repeated power, where the tail joins the cycle.
    for base, expected in zip(powers, (*powers[1:], powers[index - 1]), strict=True):
        assert (
            sg.multiplication[sg.elements.index(base)][sg.elements.index(element)]
            == expected
        )


class TestGeneratedSubsemigroup:
    def test_empty_generators_are_rejected_natively_and_after_serialization(
        self,
    ) -> None:
        semigroup = _finite_semigroup(Z3)
        with pytest.raises(OperationDomainValidationError):
            generated_subsemigroup(semigroup, ())

        result = generated_subsemigroup(semigroup, ("1",))
        payload = result.model_dump(mode="json")
        payload["generators"] = []
        with pytest.raises(ValidationError):
            type(result).model_validate(payload)

    @pytest.mark.parametrize(
        ("source", "generators", "closure"),
        [
            (Z3, ("1", "2"), ("0", "1", "2")),
            (BAND, ("a",), ("a",)),
            (BAND, ("a", "b"), ("a", "b")),
            (NULL_SG, ("x",), ("0", "x")),
        ],
    )
    def test_generated_elements(
        self,
        source: SemigroupWire,
        generators: tuple[str, ...],
        closure: tuple[str, ...],
    ) -> None:
        result = _run_generated_subsemigroup(
            GeneratedSubsemigroupRequest(
                semigroup=_finite_semigroup(source), generators=generators
            )
        )
        assert result.generators == generators
        assert result.elements == closure

    def test_serialized_result_verifier_rejects_forged_subset(self) -> None:
        result = _run_generated_subsemigroup(
            GeneratedSubsemigroupRequest(
                semigroup=_finite_semigroup(Z3), generators=("1",)
            )
        )
        restored = type(result).model_validate_json(result.model_dump_json())

        assert restored == result
        assert restored.elements == ("0", "1", "2")
        assert verify_generated_subsemigroup(restored)

        forged = restored.model_dump(mode="json")
        forged["elements"] = ["1"]
        decoded = type(result).model_validate(forged)

        assert not verify_generated_subsemigroup(decoded)


class TestElementPower:
    @pytest.mark.parametrize(
        ("source", "element", "exponent", "expected"),
        [
            (Z3, "1", 2, "2"),
            (Z3, "1", 1, "1"),
            (Z3, "2", 4, "2"),
            (NULL_SG, "x", 2, "0"),
        ],
    )
    def test_power(
        self, source: SemigroupWire, element: str, exponent: int, expected: str
    ) -> None:
        result = _run_element_power(
            ElementPowerRequest(
                semigroup=_finite_semigroup(source), element=element, exponent=exponent
            )
        )
        assert result.power == expected

    def test_exponent_zero_rejected(self) -> None:
        with pytest.raises(ValidationError) as error:
            ElementPowerRequest(
                semigroup=_finite_semigroup(Z3), element="1", exponent=0
            )
        assert error.value.errors()[0]["type"] == "greater_than_equal"

    def test_missing_element_rejected(self) -> None:
        request = ElementPowerRequest(
            semigroup=_finite_semigroup(Z3), element="9", exponent=2
        )
        with pytest.raises(OperationDomainValidationError) as error:
            _run_element_power(request)
        assert error.value.errors()[0]["type"] == (
            "finite_semigroup.element_not_in_semigroup"
        )

    def test_power_replays_from_table(self) -> None:
        result = _run_element_power(
            ElementPowerRequest(
                semigroup=_finite_semigroup(Z3), element="1", exponent=5
            )
        )
        mult = Z3["multiplication"]
        elements = Z3["elements"]
        idx = {label: i for i, label in enumerate(elements)}
        running = "1"
        for _ in range(4):
            running = mult[idx[running]][idx["1"]]
        assert result.power == running

    def test_huge_exponent_uses_the_finite_power_profile(self) -> None:
        result = _run_element_power(
            ElementPowerRequest(
                semigroup=_finite_semigroup(Z3), element="1", exponent=10**100
            )
        )
        assert result.power == "1"


class TestIdempotents:
    @pytest.mark.parametrize(
        ("source", "expected"), [(Z3, ("0",)), (BAND, ("a", "b")), (NULL_SG, ("0",))]
    )
    def test_idempotents(
        self, source: SemigroupWire, expected: tuple[str, ...]
    ) -> None:
        result = _run_idempotents(
            IdempotentsRequest(semigroup=_finite_semigroup(source))
        )
        assert result.idempotents == expected
        mult = source["multiplication"]
        idx = {label: i for i, label in enumerate(source["elements"])}
        for e in result.idempotents:
            assert mult[idx[e]][idx[e]] == e


class TestPrincipalIdeals:
    @pytest.mark.parametrize(
        ("source", "elements", "ideals"),
        [
            (Z3, ("1",), (("0", "1", "2"),)),
            (BAND, ("a",), (("a", "b"),)),
            (BAND, ("a", "b"), (("a", "b"), ("a", "b"))),
            (NULL_SG, ("x",), (("0", "x"),)),
            (MATRIX_UNITS, ("e11",), (tuple(MATRIX_UNITS["elements"]),)),
        ],
    )
    def test_principal_ideals(
        self,
        source: SemigroupWire,
        elements: tuple[str, ...],
        ideals: tuple[tuple[str, ...], ...],
    ) -> None:
        result = _run_principal_ideals(
            PrincipalIdealsRequest(
                semigroup=_finite_semigroup(source), elements=elements
            )
        )
        assert result.ideals == ideals

    def test_matrix_units_generate_the_whole_ideal_except_zero(self) -> None:
        sg = _finite_semigroup(MATRIX_UNITS)
        result = _run_principal_ideals(
            PrincipalIdealsRequest(semigroup=sg, elements=sg.elements)
        )
        assert result.ideals == (("0",),) + (sg.elements,) * 4
        for members in result.ideals:
            for member in members:
                i = sg.elements.index(member)
                assert set(sg.multiplication[i]).issubset(members)
                assert all(row[i] in members for row in sg.multiplication)

    @pytest.mark.parametrize(
        ("elements", "reason"),
        [
            (["1", "1"], "requested_elements_not_distinct"),
            (["2", "1"], "requested_elements_wrong_order"),
            (["nope"], "element_not_in_semigroup"),
        ],
    )
    def test_invalid_ideal_selection(self, elements: list[str], reason: str) -> None:
        request = PrincipalIdealsRequest.model_validate(
            {"semigroup": _finite_semigroup(Z3), "elements": elements}
        )
        with pytest.raises(OperationDomainValidationError) as error:
            _run_principal_ideals(request)
        assert error.value.errors()[0]["type"] == f"finite_semigroup.{reason}"


@pytest.mark.parametrize(
    "source",
    [Z3, NULL_SG, BAND, MATRIX_UNITS],
    ids=["group", "null", "left-zero", "matrix-units"],
)
def test_green_relations(source: SemigroupWire) -> None:
    sg = _finite_semigroup(source)
    result = _run_green_relations(GreenRelationsRequest(semigroup=sg))
    assert result.semigroup == sg
    assert GreenRelationsResult.model_validate_json(result.model_dump_json()) == result
    discrete = tuple((x,) for x in sg.elements)
    universal = (sg.elements,)
    if source == MATRIX_UNITS:
        # Nonzero left classes share a column and right classes share a row.
        assert result.L == (("0",), ("e11", "e21"), ("e12", "e22"))
        assert result.R == (("0",), ("e11", "e12"), ("e21", "e22"))
        assert discrete == result.H
        assert result.D == result.J == (("0",), sg.elements[1:])
    elif source == BAND:
        # In a left-zero band, S a = S and a S = {a}.
        assert result.L == result.D == result.J == universal
        assert result.R == result.H == discrete
    else:
        expected = universal if source == Z3 else discrete
        assert result.L == result.R == result.H == result.D == result.J == expected


def test_generated_verifier_propagates_operational_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jacobian.math.finite_semigroups import operations

    semigroup = _finite_semigroup(Z3)
    claim = generated_subsemigroup(semigroup, ("1",))

    def fail(semigroup: FiniteSemigroup) -> None:
        raise RuntimeError("injected operational failure")

    monkeypatch.setattr(operations, "_require_associative", fail)
    with pytest.raises(RuntimeError, match="injected operational failure"):
        verify_generated_subsemigroup(claim)
