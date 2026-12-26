"""Exact homogeneous monomial systems on complex algebraic tori."""

from __future__ import annotations

import json
from math import prod

import pytest
from pydantic import ValidationError

from jacobian.math.algebraic_tori import (
    AlgebraicTorusSolutionSubgroup,
    HomogeneousMonomialSystem,
    TorsionCharacterGroup,
    homogeneous_monomial_solution_subgroup,
    verify_solution_subgroup,
    verify_torsion_character_group,
)
from jacobian.math.algebraic_tori._models import (
    HomogeneousMonomialSolutionRequest,
)
from jacobian.math.algebraic_tori._tools import TOOLS
from jacobian.math.matrices.certified_snf import (
    verify_smith_normal_form_certificate,
)
from jacobian.math.matrices.values import IntegerMatrix


def _matrix(
    entries: list[list[int]],
    *,
    columns: int | None = None,
) -> IntegerMatrix:
    column_count = (len(entries[0]) if entries else 0) if columns is None else columns
    return IntegerMatrix(
        row_count=len(entries),
        column_count=column_count,
        entries=tuple(map(tuple, entries)),
    )


def _system(
    entries: list[list[int]],
    *,
    columns: int | None = None,
) -> HomogeneousMonomialSystem:
    matrix = _matrix(entries, columns=columns)
    return HomogeneousMonomialSystem(
        exponent_matrix=matrix,
        equation_axis=tuple(f"equation_{index}" for index in range(matrix.row_count)),
        coordinate_axis=tuple(f"x_{index}" for index in range(matrix.column_count)),
    )


def _integers(matrix: IntegerMatrix) -> list[list[int]]:
    return [list(row) for row in matrix.entries]


def _multiply(
    left: list[list[int]], right: list[list[int]], columns: int
) -> list[list[int]]:
    return [
        [
            sum(left[row][index] * right[index][column] for index in range(len(right)))
            for column in range(columns)
        ]
        for row in range(len(left))
    ]


def _assert_defining_invariants(result: AlgebraicTorusSolutionSubgroup) -> None:
    certificate = result.smith_certificate
    assert verify_smith_normal_form_certificate(certificate)
    source = _integers(result.source.exponent_matrix)
    free = _integers(result.reduced_free_exponent_map)
    assert _multiply(source, free, result.free_rank) == [
        [0] * result.free_rank for _ in source
    ]
    factors = result.torsion_character_group.invariant_factors
    torsion = _integers(result.torsion_exponent_map)
    torsion_relations = _multiply(source, torsion, len(factors))
    assert all(
        value % factors[column] == 0
        for row in torsion_relations
        for column, value in enumerate(row)
    )
    assert result.connected_component_count == prod(factors, start=1)


def test_nonsymmetric_smith_basis_uses_the_right_transformation_back_map() -> None:
    result = homogeneous_monomial_solution_subgroup(_system([[1, 1]]))

    assert result.smith_certificate.right_transformation.entries == (
        (1, -1),
        (0, 1),
    )
    assert result.smith_free_exponent_map.entries == ((-1,), (1,))
    _assert_defining_invariants(result)


def test_one_power_equation_has_d_zero_dimensional_components() -> None:
    result = homogeneous_monomial_solution_subgroup(_system([[7]]))

    assert result.smith_certificate.rank == 1
    assert result.free_rank == 0
    assert result.torsion_character_group.invariant_factors == (7,)
    assert result.connected_component_count == 7
    assert result.torsion_exponent_map.entries == ((1,),)
    _assert_defining_invariants(result)


def test_mixed_invariant_factors_and_free_coordinate_have_a_torus_factor() -> None:
    result = homogeneous_monomial_solution_subgroup(_system([[2, 0, 0], [0, 6, 0]]))

    assert result.torsion_character_group.invariant_factors == (2, 6)
    assert result.connected_component_count == 12
    assert result.free_rank == 1
    assert result.reduced_free_exponent_map.entries == ((0,), (0,), (1,))
    assert {"components", "exactness", "completeness"}.isdisjoint(result.model_dump())
    _assert_defining_invariants(result)


def test_lll_reduced_basis_retains_the_exact_parameter_transport() -> None:
    result = homogeneous_monomial_solution_subgroup(
        _system([[-5, 4, 4, 0], [-1, 4, 5, 6]])
    )

    # LLL in rank two allows sign changes and equivalent reduced bases.
    u, v = zip(*result.reduced_free_exponent_map.entries, strict=True)
    norm = sum(x * x for x in u)
    dot = sum(x * y for x, y in zip(u, v, strict=True))
    assert 2 * abs(dot) <= norm
    assert 4 * sum(y * y for y in v) >= 3 * norm
    assert verify_solution_subgroup(result)
    smith_free = _integers(result.smith_free_exponent_map)
    parameter_transport = _integers(result.smith_free_parameters_from_reduced)
    (a, b), (c, d) = parameter_transport
    assert abs(a * d - b * c) == 1
    assert _multiply(smith_free, parameter_transport, result.free_rank) == _integers(
        result.reduced_free_exponent_map
    )
    _assert_defining_invariants(result)


def test_redundant_and_sign_reversed_equations_preserve_the_group_profile() -> None:
    original = homogeneous_monomial_solution_subgroup(_system([[2, -2, 0]]))
    redundant = homogeneous_monomial_solution_subgroup(
        _system([[-2, 2, 0], [4, -4, 0]])
    )

    assert (
        original.smith_certificate.rank,
        original.free_rank,
        original.torsion_character_group,
    ) == (
        redundant.smith_certificate.rank,
        redundant.free_rank,
        redundant.torsion_character_group,
    )
    _assert_defining_invariants(redundant)


def test_empty_equation_and_coordinate_degeneracies_retain_ambient_axes() -> None:
    full_torus = homogeneous_monomial_solution_subgroup(_system([], columns=3))
    singleton = homogeneous_monomial_solution_subgroup(_system([[], []]))

    assert (full_torus.smith_certificate.rank, full_torus.free_rank) == (0, 3)
    assert full_torus.reduced_free_exponent_map.entries == (
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
    )
    assert (singleton.smith_certificate.rank, singleton.free_rank) == (0, 0)
    assert singleton.connected_component_count == 1
    _assert_defining_invariants(full_torus)
    _assert_defining_invariants(singleton)


def test_large_component_family_is_compact_not_materialized() -> None:
    factor = 10**32 - 1
    result = homogeneous_monomial_solution_subgroup(_system([[factor]]))

    assert result.connected_component_count == factor
    _assert_defining_invariants(result)


def test_full_dimension_and_digit_boundary_returns_a_compact_exact_result() -> None:
    factor = 10**32 - 1
    system = _system(
        [[factor if row == column else 0 for column in range(16)] for row in range(16)]
    )

    result = homogeneous_monomial_solution_subgroup(system)

    assert result.smith_certificate.rank == 16
    assert result.free_rank == 0
    assert len(result.torsion_character_group.invariant_factors) == 16
    assert result.connected_component_count == factor**16
    _assert_defining_invariants(result)


def test_result_round_trips_and_source_composes_unchanged() -> None:
    produced = homogeneous_monomial_solution_subgroup(_system([[2, 6, 0]]))
    decoded = AlgebraicTorusSolutionSubgroup.model_validate_json(
        produced.model_dump_json()
    )
    consumed = homogeneous_monomial_solution_subgroup(decoded.source)

    assert decoded == produced
    assert consumed == produced


@pytest.mark.parametrize("factors", [(1,), (2, 3)])
def test_torsion_character_group_keeps_factor_claim_out_of_decoding(
    factors: tuple[int, ...],
) -> None:
    group = TorsionCharacterGroup(invariant_factors=factors)
    assert not verify_torsion_character_group(group)


@pytest.mark.parametrize("scale,valid", [(-1, True), (2, False)])
def test_free_parameter_change_must_be_unimodular(scale: int, valid: bool) -> None:
    result = homogeneous_monomial_solution_subgroup(_system([[2, 0]]))
    # Both satisfy F C = R. Only the sign change is a lattice automorphism.
    changed = result.model_copy(
        update={
            "smith_free_parameters_from_reduced": _matrix([[scale]]),
            "reduced_free_exponent_map": _matrix([[0], [scale]]),
        }
    )
    assert verify_solution_subgroup(changed) is valid
    if valid:
        assert not verify_solution_subgroup(
            changed.model_copy(
                update={
                    "reduced_free_exponent_map": _matrix([[0], [1]]),
                }
            )
        )


def test_result_rejects_a_certificate_bound_to_another_source() -> None:
    produced = homogeneous_monomial_solution_subgroup(_system([[2, 6]]))
    forged = produced.model_dump(mode="json")
    forged["source"]["exponent_matrix"]["entries"][0][0] = "3"

    with pytest.raises(ValidationError) as error:
        AlgebraicTorusSolutionSubgroup.model_validate_json(json.dumps(forged))

    assert error.value.errors()[0]["type"] == (
        "algebraic_torus.solution_source_binding"
    )


def test_raw_result_rejects_map_shape_before_nested_matrix_decoding() -> None:
    forged = homogeneous_monomial_solution_subgroup(_system([[2, 6, 0]])).model_dump(
        mode="json"
    )
    forged["reduced_free_exponent_map"]["row_count"] = 16

    with pytest.raises(ValidationError) as error:
        AlgebraicTorusSolutionSubgroup.model_validate_json(json.dumps(forged))

    assert error.value.errors()[0]["type"] == "algebraic_torus.solution_map_shape"


@pytest.mark.parametrize(
    "row,error", [([0] * 17, "dimension_bound"), ([10**33 - 1], "exponent_bound")]
)
def test_system_bounds_nested_dimensions_and_digits_before_smith_work(
    row: list[int], error: str
) -> None:
    with pytest.raises(ValidationError) as exc_info:
        HomogeneousMonomialSystem.model_validate(
            {
                "exponent_matrix": {
                    "row_count": 1,
                    "column_count": len(row),
                    "entries": [row],
                },
                "equation_axis": ["e"],
                "coordinate_axis": [f"x{i}" for i in range(len(row))],
            }
        )
    assert (
        exc_info.value.errors()[0]["type"] == f"algebraic_torus.monomial_system_{error}"
    )


def test_public_operation_example_crosses_the_json_request_boundary() -> None:
    operation = TOOLS[0]
    request = HomogeneousMonomialSolutionRequest.model_validate_json(
        json.dumps(operation.examples[0].input)
    )

    result = operation.run(request)

    assert isinstance(result, AlgebraicTorusSolutionSubgroup)
    assert result.connected_component_count == 2
    assert result.free_rank == 1


def test_exact_public_api_symbols() -> None:
    from jacobian.math import algebraic_tori

    assert tuple(algebraic_tori.__all__) == (
        "AlgebraicTorusSolutionSubgroup",
        "HomogeneousMonomialSystem",
        "TorsionCharacterGroup",
        "homogeneous_monomial_solution_subgroup",
        "verify_solution_subgroup",
        "verify_torsion_character_group",
    )


@pytest.mark.parametrize("entries", [[[2, 0], [0, 6]], [[2, 6, 0]], [[0, 0]]])
def test_explicit_solution_verifier(entries: list[list[int]]) -> None:
    result = homogeneous_monomial_solution_subgroup(_system(entries))
    assert verify_solution_subgroup(
        AlgebraicTorusSolutionSubgroup.model_validate_json(result.model_dump_json())
    )
    payload = result.model_dump(mode="json")
    payload["connected_component_count"] = (
        "11" if result.connected_component_count == 12 else "97"
    )
    assert not verify_solution_subgroup(
        AlgebraicTorusSolutionSubgroup.model_validate_json(json.dumps(payload))
    )


def test_torsion_divisibility_remains_a_claim() -> None:
    result = homogeneous_monomial_solution_subgroup(_system([[2, 0], [0, 6]]))
    payload = result.model_dump(mode="json")
    payload["torsion_character_group"]["invariant_factors"] = ["2", "3"]
    payload["connected_component_count"] = "6"
    assert not verify_solution_subgroup(
        AlgebraicTorusSolutionSubgroup.model_validate_json(json.dumps(payload))
    )


def test_producer_does_not_recheck_computed_parameter_relations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jacobian.math.algebraic_tori import operations

    def unexpected_product(*_args: object, **_kwargs: object) -> None:
        pytest.fail("producer or decoder replayed the free parameter product")

    with monkeypatch.context() as patch:
        patch.setattr(operations, "matrix_multiply", unexpected_product)
        result = homogeneous_monomial_solution_subgroup(_system([[2, 4, 6]]))
        decoded = AlgebraicTorusSolutionSubgroup.model_validate_json(
            result.model_dump_json()
        )
    assert verify_solution_subgroup(decoded)
