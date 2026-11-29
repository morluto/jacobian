"""Tests for universal-algebra operations."""

from __future__ import annotations

from itertools import product
from typing import Any, cast

import pytest
from pydantic import ValidationError

from jacobian.canonical import encode_strict_json
from jacobian.catalog.models import MathTool, OperationDomainValidationError
from jacobian.math.universal_algebra import (
    ApplicationTerm,
    FiniteAlgebra,
    FiniteAlgebraCarrierMap,
    FiniteAlgebraHomomorphism,
    FlatTerm,
    MagmaEquation,
    OperationSymbol,
    VariableTerm,
    congruence_check,
    equation_profile,
    implication_countermodel_check,
    quotient,
)
from jacobian.math.universal_algebra._models import (
    CongruenceRequest,
    EquationProfileRequest,
    EquationProfileResult,
    EvaluateRequest,
    HomomorphismProfileRequest,
    ImplicationCountermodelCheckRequest,
    ImplicationCountermodelCheckResult,
    QuotientRequest,
    SubalgebraRequest,
)
from jacobian.math.universal_algebra._tools import (
    TOOLS,
    compute_congruence,
    compute_equation_profile,
    compute_evaluate,
    compute_generated_subalgebra,
    compute_homomorphism_profile,
    compute_implication_countermodel_check,
    compute_quotient,
)
from jacobian.math.universal_algebra.operations import (
    verify_congruence,
    verify_equation_profile,
    verify_evaluate,
    verify_generated_subalgebra,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _boolean_algebra() -> FiniteAlgebra:
    return FiniteAlgebra(
        carrier=("0", "1"),
        operations=(
            OperationSymbol(operation_id="and", arity=2),
            OperationSymbol(operation_id="or", arity=2),
        ),
        tables=((0, 0, 0, 1), (0, 1, 1, 1)),
    )


def _variable_term(variable_id: int) -> FlatTerm:
    return FlatTerm(
        nodes=(VariableTerm(kind="variable", variable_id=variable_id),), root=0
    )


def _and_term() -> FlatTerm:
    return FlatTerm(
        nodes=(
            VariableTerm(kind="variable", variable_id=0),
            VariableTerm(kind="variable", variable_id=1),
            ApplicationTerm(kind="application", operation=0, children=(0, 1)),
        ),
        root=2,
    )


def _shared_dag_term(depth: int) -> FlatTerm:
    nodes: list[VariableTerm | ApplicationTerm] = [
        VariableTerm(kind="variable", variable_id=0)
    ]
    for _ in range(depth):
        previous = len(nodes) - 1
        nodes.append(
            ApplicationTerm(
                kind="application", operation=0, children=(previous, previous)
            )
        )
    return FlatTerm(nodes=tuple(nodes), root=len(nodes) - 1)


def _large_dense_axis_term() -> FlatTerm:
    nodes: list[VariableTerm | ApplicationTerm] = [
        VariableTerm(kind="variable", variable_id=index) for index in range(8)
    ]
    roots: list[int] = []
    for left, right in zip(range(4), range(4, 8), strict=True):
        nodes.append(
            ApplicationTerm(kind="application", operation=0, children=(left, right))
        )
        previous = len(nodes) - 1
        for _ in range(28):
            nodes.append(
                ApplicationTerm(
                    kind="application", operation=0, children=(previous, previous)
                )
            )
            previous = len(nodes) - 1
        roots.append(previous)
    nodes.extend(
        (
            ApplicationTerm(
                kind="application", operation=0, children=(roots[0], roots[1])
            ),
            ApplicationTerm(
                kind="application", operation=0, children=(roots[2], roots[3])
            ),
            ApplicationTerm(
                kind="application", operation=0, children=(len(nodes), len(nodes) + 1)
            ),
        )
    )
    return FlatTerm(nodes=tuple(nodes), root=len(nodes) - 1)


def _cyclic_addition_algebra(order: int) -> FiniteAlgebra:
    return FiniteAlgebra(
        carrier=tuple(str(index) for index in range(order)),
        operations=(OperationSymbol(operation_id="add", arity=2),),
        tables=(
            tuple(
                (left + right) % order
                for left in range(order)
                for right in range(order)
            ),
        ),
    )


def _empty_signature_algebra(size: int, prefix: str) -> FiniteAlgebra:
    return FiniteAlgebra(
        carrier=tuple(f"{prefix}{index}" for index in range(size)),
        operations=(),
        tables=(),
    )


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------


def test_catalog_contains_only_audited_agent_outcomes() -> None:
    assert {tool.operation_id for tool in TOOLS} == {
        "universal_algebra.term.evaluate.compute",
        "universal_algebra.equation.profile.compute",
        "universal_algebra.implication.countermodel.check",
        "universal_algebra.magma_implication.countermodel.find",
        "universal_algebra.subalgebra.generated.compute",
        "universal_algebra.map.homomorphism_profile.compute",
        "universal_algebra.congruence.check.compute",
        "universal_algebra.quotient.compute",
    }


# ---------------------------------------------------------------------------
# Term evaluation
# ---------------------------------------------------------------------------


class TestEvaluate:
    def test_and_00(self) -> None:
        result = compute_evaluate(
            EvaluateRequest(
                algebra=_boolean_algebra(), term=_and_term(), assignment=(0, 0)
            )
        )
        assert result.value == 0
        assert result.algebra == _boolean_algebra()
        assert verify_evaluate(result)

    def test_and_11(self) -> None:
        result = compute_evaluate(
            EvaluateRequest(
                algebra=_boolean_algebra(), term=_and_term(), assignment=(1, 1)
            )
        )
        assert result.value == 1
        assert verify_evaluate(result)


# ---------------------------------------------------------------------------
# Equation profile
# ---------------------------------------------------------------------------


class TestEquationProfile:
    def test_holds(self) -> None:
        # AND(x, x) = x: this should hold in the Boolean algebra.
        # Term: AND(x0, x0) — application of operation 0 (and) with children (0, 0).
        left = FlatTerm(
            nodes=(
                VariableTerm(kind="variable", variable_id=0),
                ApplicationTerm(kind="application", operation=0, children=(0, 0)),
            ),
            root=1,
        )
        right = _variable_term(0)
        result = compute_equation_profile(
            EquationProfileRequest(
                algebra=_boolean_algebra(), left=left, right=right, variable_count=1
            )
        )
        assert result.status == "HOLDS"
        assert result.satisfying_count == 2
        assert result.algebra == _boolean_algebra()
        assert verify_equation_profile(result)

    def test_sparse_projections_preserve_exact_counts_and_the_first_assignment(
        self,
    ) -> None:
        algebra = _empty_signature_algebra(3, "x")
        for axis in range(1, 5):
            assignments = list(product(range(3), repeat=axis))
            for i, j in product(range(axis), repeat=2):
                out = equation_profile(
                    algebra, _variable_term(i), _variable_term(j), axis
                )
                failed = next((a for a in assignments if a[i] != a[j]), None)
                assert out.satisfying_count == sum(a[i] == a[j] for a in assignments)
                assert out.status == ("HOLDS" if failed is None else "FAILS")
                witness = out.first_counterassignment
                if failed is None:
                    assert witness is None
                else:
                    assert witness is not None
                    assert (
                        witness.assignment,
                        witness.left_value,
                        witness.right_value,
                    ) == (failed, failed[i], failed[j])
                assert verify_equation_profile(out)
                assert (
                    EquationProfileResult.model_validate_json(out.model_dump_json())
                    == out
                )

    def test_eight_slot_identity_only_needs_one_active_variable(self) -> None:
        algebra = FiniteAlgebra(
            carrier=tuple(str(i) for i in range(32)),
            operations=(OperationSymbol(operation_id="id", arity=1),),
            tables=(tuple(range(32)),),
        )
        x = _variable_term(7)
        identity = FlatTerm(
            nodes=(
                *x.nodes,
                ApplicationTerm(kind="application", operation=0, children=(0,)),
            ),
            root=1,
        )
        assert equation_profile(algebra, x, identity, 8).satisfying_count == 32**8
        for invalid in (True, 0, 9):
            with pytest.raises(
                OperationDomainValidationError, match="between one and eight"
            ):
                equation_profile(algebra, x, identity, invalid)

    def test_decoded_profile_rejects_impossible_count_and_witness(self) -> None:
        algebra = _empty_signature_algebra(2, "x")
        x, y = _variable_term(0), _variable_term(1)
        positive = equation_profile(algebra, x, x, 1).model_dump(mode="json")
        with pytest.raises(ValidationError, match="complete assignment"):
            EquationProfileResult.model_validate(positive | {"satisfying_count": 1})
        result = equation_profile(algebra, x, y, 2)
        assert result.first_counterassignment is not None
        witness = result.first_counterassignment
        for updates in (
            {"left_value": witness.right_value},
            {"left_value": witness.right_value, "right_value": witness.left_value},
            {"assignment": (1, 1)},
            {"left_value": 2},
            {"assignment": (False, True)},
        ):
            with pytest.raises(ValidationError):
                EquationProfileResult.model_validate(
                    result.model_copy(
                        update={
                            "first_counterassignment": witness.model_copy(
                                update=updates
                            )
                        }
                    )
                )

    def test_sparse_witness_uses_least_completion_and_counts_every_completion(
        self,
    ) -> None:
        result = equation_profile(
            _empty_signature_algebra(2, "x"), _variable_term(0), _variable_term(2), 3
        )
        assert result.first_counterassignment is not None
        with pytest.raises(ValidationError, match="multiplicity"):
            EquationProfileResult.model_validate(
                result.model_copy(update={"satisfying_count": 3})
            )
        witness = result.first_counterassignment.model_copy(
            update={"assignment": (0, 1, 1)}
        )
        with pytest.raises(ValidationError, match="unused positions"):
            EquationProfileResult.model_validate(
                result.model_copy(update={"first_counterassignment": witness})
            )


class TestMagmaImplicationCountermodel:
    def test_associative_noncommutative_magma_is_countermodel(self) -> None:
        # Left projection x*y=x is associative but not commutative.
        magma = FiniteAlgebra(
            carrier=("0", "1"),
            operations=(OperationSymbol(operation_id="mul", arity=2),),
            tables=((0, 0, 1, 1),),
        )
        x, y, z = (_variable_term(index) for index in range(3))
        associative_left = FlatTerm(
            nodes=(
                *x.nodes,
                *y.nodes,
                *z.nodes,
                ApplicationTerm(kind="application", operation=0, children=(0, 1)),
                ApplicationTerm(kind="application", operation=0, children=(3, 2)),
            ),
            root=4,
        )
        associative_right = FlatTerm(
            nodes=(
                *x.nodes,
                *y.nodes,
                *z.nodes,
                ApplicationTerm(kind="application", operation=0, children=(1, 2)),
                ApplicationTerm(kind="application", operation=0, children=(0, 3)),
            ),
            root=4,
        )
        xy = _and_term()
        # Build y*x using the same flat representation with swapped children.
        yx = FlatTerm(
            nodes=(
                VariableTerm(kind="variable", variable_id=0),
                VariableTerm(kind="variable", variable_id=1),
                ApplicationTerm(kind="application", operation=0, children=(1, 0)),
            ),
            root=2,
        )
        result = compute_implication_countermodel_check(
            ImplicationCountermodelCheckRequest(
                algebra=magma,
                premises=(
                    MagmaEquation(left=associative_left, right=associative_right),
                ),
                target=MagmaEquation(left=xy, right=yx),
            )
        )
        assert result.premises[0].status == "HOLDS"
        assert result.target.status == "FAILS"
        assert result.target.first_counterassignment is not None
        assert result.target.first_counterassignment.assignment == (0, 1)
        assert result.is_countermodel is True

    def test_premise_failure_prevents_countermodel_claim(self) -> None:
        magma = _cyclic_addition_algebra(2)
        x, y = _variable_term(0), _variable_term(1)
        xy = FlatTerm(
            nodes=(
                *x.nodes,
                *y.nodes,
                ApplicationTerm(kind="application", operation=0, children=(0, 1)),
            ),
            root=2,
        )
        result = compute_implication_countermodel_check(
            ImplicationCountermodelCheckRequest(
                algebra=magma,
                premises=(MagmaEquation(left=xy, right=x),),
                target=MagmaEquation(left=xy, right=y),
            )
        )
        assert result.premises[0].status == "FAILS"
        assert result.target.status == "FAILS"
        assert result.is_countermodel is False

    def test_shared_dag_evaluation_is_memoized_at_the_depth_boundary(self) -> None:
        term = _shared_dag_term(60)
        result = compute_implication_countermodel_check(
            ImplicationCountermodelCheckRequest(
                algebra=_cyclic_addition_algebra(2),
                premises=(),
                target=MagmaEquation(left=term, right=term),
            )
        )

        assert result.target.status == "HOLDS"
        assert result.target.satisfying_count == 2
        assert result.is_countermodel is False

    def test_term_nodes_are_charged_before_assignment_expansion(self) -> None:
        term = _large_dense_axis_term()
        with pytest.raises(OperationDomainValidationError) as exc_info:
            compute_implication_countermodel_check(
                ImplicationCountermodelCheckRequest(
                    algebra=_cyclic_addition_algebra(4),
                    premises=(),
                    target=MagmaEquation(left=term, right=term),
                )
            )
        # Term-evaluation work is charged before assignment expansion.
        assert (
            exc_info.value.errors()[0]["type"]
            == "universal_algebra.countermodel_work_bound"
        )

    def test_sparse_variable_axis_is_preserved(self) -> None:
        term = _variable_term(7)
        result = compute_implication_countermodel_check(
            ImplicationCountermodelCheckRequest(
                algebra=_cyclic_addition_algebra(2),
                premises=(),
                target=MagmaEquation(left=term, right=term),
            )
        )
        assert result.target.variable_count == 8
        assert result.target.satisfying_count == 2**8

    def test_repeated_premises_match_unique_premises(self) -> None:
        magma = _cyclic_addition_algebra(2)
        equation = MagmaEquation(left=_variable_term(0), right=_variable_term(0))
        unique = compute_implication_countermodel_check(
            ImplicationCountermodelCheckRequest(
                algebra=magma,
                premises=(equation,),
                target=equation,
            )
        )
        repeated = compute_implication_countermodel_check(
            ImplicationCountermodelCheckRequest(
                algebra=magma,
                premises=(equation, equation),
                target=equation,
            )
        )
        assert repeated == unique

    def test_native_implication_check_rejects_malformed_arguments_typed(self) -> None:
        magma = _cyclic_addition_algebra(2)
        equation = MagmaEquation(left=_variable_term(0), right=_variable_term(0))
        with pytest.raises(OperationDomainValidationError) as exc_info:
            implication_countermodel_check(cast(FiniteAlgebra, None), (), equation)
        assert exc_info.value.errors()[0]["type"] == "universal_algebra.algebra_type"
        with pytest.raises(OperationDomainValidationError) as exc_info:
            implication_countermodel_check(
                magma, cast(tuple[MagmaEquation, ...], [equation]), equation
            )
        assert exc_info.value.errors()[0]["type"] == "universal_algebra.premises_type"
        with pytest.raises(OperationDomainValidationError) as exc_info:
            implication_countermodel_check(magma, (), cast(MagmaEquation, None))
        assert exc_info.value.errors()[0]["type"] == "universal_algebra.target_type"

    def test_result_rejects_terms_outside_retained_signature(self) -> None:
        magma = _cyclic_addition_algebra(2)
        result = compute_implication_countermodel_check(
            ImplicationCountermodelCheckRequest(
                algebra=magma,
                premises=(),
                target=MagmaEquation(left=_variable_term(0), right=_variable_term(1)),
            )
        )
        payload = result.model_dump(mode="json")
        payload["target"]["left"] = {
            "nodes": [
                {"kind": "variable", "variable_id": 0},
                {"kind": "variable", "variable_id": 1},
                {
                    "kind": "application",
                    "operation": 1,
                    "children": [0, 1],
                },
            ],
            "root": 2,
        }
        with pytest.raises(ValidationError) as exc_info:
            ImplicationCountermodelCheckResult.model_validate(payload)
        assert (
            exc_info.value.errors()[0]["type"]
            == "universal_algebra.countermodel_result_term_signature"
        )

    def test_result_rejects_counterassignment_off_declared_axis(self) -> None:
        magma = _cyclic_addition_algebra(2)
        result = compute_implication_countermodel_check(
            ImplicationCountermodelCheckRequest(
                algebra=magma,
                premises=(),
                target=MagmaEquation(left=_variable_term(0), right=_variable_term(1)),
            )
        )
        payload = result.model_dump(mode="json")
        payload["target"]["first_counterassignment"]["assignment"] = [0]
        with pytest.raises(ValidationError) as exc_info:
            ImplicationCountermodelCheckResult.model_validate(payload)
        assert (
            exc_info.value.errors()[0]["type"]
            == "universal_algebra.countermodel_result_assignment_axis"
        )

    def test_result_rejects_impossible_profile_counts_without_replay(self) -> None:
        magma = _cyclic_addition_algebra(2)
        target = MagmaEquation(left=_variable_term(0), right=_variable_term(0))
        result = compute_implication_countermodel_check(
            ImplicationCountermodelCheckRequest(
                algebra=magma,
                premises=(),
                target=target,
            )
        )
        payload = result.model_dump(mode="json")
        payload["target"]["satisfying_count"] = 1
        with pytest.raises(ValidationError) as exc_info:
            ImplicationCountermodelCheckResult.model_validate(payload)
        assert (
            exc_info.value.errors()[0]["type"]
            == "universal_algebra.countermodel_result_holds_count"
        )

        failing = compute_implication_countermodel_check(
            ImplicationCountermodelCheckRequest(
                algebra=magma,
                premises=(),
                target=MagmaEquation(left=_variable_term(0), right=_variable_term(1)),
            )
        )
        failing_payload = failing.model_dump(mode="json")
        failing_payload["target"]["satisfying_count"] = 4
        with pytest.raises(ValidationError) as exc_info:
            ImplicationCountermodelCheckResult.model_validate(failing_payload)
        assert (
            exc_info.value.errors()[0]["type"]
            == "universal_algebra.countermodel_result_fails_count"
        )

        failing_payload = failing.model_dump(mode="json")
        failing_payload["target"]["first_counterassignment"]["right_value"] = 0
        with pytest.raises(ValidationError) as exc_info:
            ImplicationCountermodelCheckResult.model_validate(failing_payload)
        assert (
            exc_info.value.errors()[0]["type"]
            == "universal_algebra.countermodel_result_equal_values"
        )

    def test_result_rejects_non_magma_retained_algebra(self) -> None:
        magma = _cyclic_addition_algebra(2)
        result = compute_implication_countermodel_check(
            ImplicationCountermodelCheckRequest(
                algebra=magma,
                premises=(),
                target=MagmaEquation(left=_variable_term(0), right=_variable_term(1)),
            )
        )
        payload = result.model_dump(mode="json")
        empty = {"carrier": ["0", "1"], "operations": [], "tables": []}
        payload["algebra"] = empty
        payload["target"]["algebra"] = empty
        with pytest.raises(ValidationError) as exc_info:
            ImplicationCountermodelCheckResult.model_validate(payload)
        # Retained algebra must be a single-binary-operation magma.
        assert (
            exc_info.value.errors()[0]["type"]
            == "universal_algebra.countermodel_magma_signature"
        )


# ---------------------------------------------------------------------------
# Generated subalgebra
# ---------------------------------------------------------------------------


class TestGeneratedSubalgebra:
    def test_generated_by_0(self) -> None:
        result = compute_generated_subalgebra(
            SubalgebraRequest(algebra=_boolean_algebra(), generators=(0,))
        )
        assert result.generated_carrier == (0,)
        assert result.algebra == _boolean_algebra()
        assert result.generators == (0,)
        assert result.is_closed is True
        assert verify_generated_subalgebra(result)

    def test_generated_by_both(self) -> None:
        result = compute_generated_subalgebra(
            SubalgebraRequest(algebra=_boolean_algebra(), generators=(0, 1))
        )
        assert result.generated_carrier == (0, 1)
        assert verify_generated_subalgebra(result)

    def test_nontrivial_generated_closure_is_reported_closed(self) -> None:
        algebra = _cyclic_addition_algebra(3)

        result = compute_generated_subalgebra(
            SubalgebraRequest(algebra=algebra, generators=(1,))
        )

        assert result.generated_carrier == (0, 1, 2)
        assert result.rounds > 1
        assert result.is_closed is True
        assert all(
            algebra.tables[0][3 * left + right] in result.generated_carrier
            for left in result.generated_carrier
            for right in result.generated_carrier
        )
        assert verify_generated_subalgebra(result)


# ---------------------------------------------------------------------------
# Supplied-map homomorphism profile
# ---------------------------------------------------------------------------


class TestHomomorphismProfile:
    def test_identity_is_a_reusable_checked_isomorphism(self) -> None:
        algebra = _boolean_algebra()
        result = compute_homomorphism_profile(
            HomomorphismProfileRequest(
                carrier_map=FiniteAlgebraCarrierMap(
                    source=algebra,
                    target=algebra,
                    mapping=(0, 1),
                )
            )
        )

        assert result.status == "HOMOMORPHISM"
        assert isinstance(result.homomorphism, FiniteAlgebraHomomorphism)
        assert result.kernel_partition == ((0,), (1,))
        assert result.image == (0, 1)
        assert result.injective is True
        assert result.surjective is True
        assert result.isomorphism is True

    def test_decoded_map_binds_fibers_image_and_flags(self) -> None:
        algebra = _empty_signature_algebra(2, "x")
        profile = compute_homomorphism_profile(
            HomomorphismProfileRequest(
                carrier_map=FiniteAlgebraCarrierMap(
                    source=algebra, target=algebra, mapping=(0, 1)
                )
            )
        )
        mutations: tuple[dict[str, object], ...] = (
            {"image": []},
            {"kernel_partition": [[0, 1]]},
            {"injective": False, "isomorphism": False},
        )
        for edits in mutations:
            with pytest.raises(ValidationError):
                type(profile).model_validate(profile.model_dump(mode="json") | edits)

    def test_quotient_map_has_canonical_kernel_and_image(self) -> None:
        result = compute_homomorphism_profile(
            HomomorphismProfileRequest(
                carrier_map=FiniteAlgebraCarrierMap(
                    source=_cyclic_addition_algebra(4),
                    target=_cyclic_addition_algebra(2),
                    mapping=(0, 1, 0, 1),
                )
            )
        )

        assert result.status == "HOMOMORPHISM"
        assert result.kernel_partition == ((0, 2), (1, 3))
        assert result.image == (0, 1)
        assert result.injective is False
        assert result.surjective is True
        assert result.isomorphism is False

    def test_injective_nonsurjective_map(self) -> None:
        result = compute_homomorphism_profile(
            HomomorphismProfileRequest(
                carrier_map=FiniteAlgebraCarrierMap(
                    source=_empty_signature_algebra(2, "s"),
                    target=_empty_signature_algebra(3, "t"),
                    mapping=(0, 2),
                )
            )
        )

        assert result.status == "HOMOMORPHISM"
        assert result.image == (0, 2)
        assert result.injective is True
        assert result.surjective is False
        assert result.isomorphism is False

    def test_first_unary_obstruction_is_complete_and_deterministic(self) -> None:
        symbol = (OperationSymbol(operation_id="flip", arity=1),)
        carrier_map = FiniteAlgebraCarrierMap(
            source=FiniteAlgebra(
                carrier=("0", "1"), operations=symbol, tables=((1, 0),)
            ),
            target=FiniteAlgebra(
                carrier=("a", "b"), operations=symbol, tables=((0, 1),)
            ),
            mapping=(0, 1),
        )
        result = compute_homomorphism_profile(
            HomomorphismProfileRequest(carrier_map=carrier_map)
        )

        assert result.status == "NOT_A_HOMOMORPHISM"
        assert result.carrier_map == carrier_map
        assert result.obstruction is not None
        assert result.obstruction.operation == 0
        assert result.obstruction.operation_id == "flip"
        assert result.obstruction.source_arguments == (0,)
        assert result.obstruction.target_arguments == (0,)
        assert result.obstruction.source_output == 1
        assert result.obstruction.mapped_source_output == 1
        assert result.obstruction.target_output == 0

    def test_failed_map_witness_must_name_a_violated_table_cell(self) -> None:
        source = FiniteAlgebra(
            carrier=("a", "b"),
            operations=(OperationSymbol(operation_id="f", arity=1),),
            tables=((1, 0),),
        )
        target = FiniteAlgebra(
            carrier=source.carrier, operations=source.operations, tables=((0, 1),)
        )
        profile = compute_homomorphism_profile(
            HomomorphismProfileRequest(
                carrier_map=FiniteAlgebraCarrierMap(
                    source=source, target=target, mapping=(0, 1)
                )
            )
        )
        payload = profile.model_dump(mode="json")
        for key, value in (
            ("operation", 1),
            ("source_arguments", [2]),
            ("operation_id", "other"),
            ("target_output", 1),
        ):
            with pytest.raises(ValidationError, match="obstruction"):
                type(profile).model_validate(
                    payload | {"obstruction": payload["obstruction"] | {key: value}}
                )

    def test_higher_arity_obstruction_uses_lexicographic_tuple_order(self) -> None:
        result = compute_homomorphism_profile(
            HomomorphismProfileRequest(
                carrier_map=FiniteAlgebraCarrierMap(
                    source=_boolean_algebra(),
                    target=_boolean_algebra(),
                    mapping=(1, 0),
                )
            )
        )

        assert result.status == "NOT_A_HOMOMORPHISM"
        assert result.obstruction is not None
        assert result.obstruction.operation_id == "and"
        assert result.obstruction.source_arguments == (0, 1)
        assert result.obstruction.target_arguments == (1, 0)

    def test_nullary_constants_are_checked(self) -> None:
        symbol = (OperationSymbol(operation_id="zero", arity=0),)
        result = compute_homomorphism_profile(
            HomomorphismProfileRequest(
                carrier_map=FiniteAlgebraCarrierMap(
                    source=FiniteAlgebra(
                        carrier=("0", "1"), operations=symbol, tables=((0,),)
                    ),
                    target=FiniteAlgebra(
                        carrier=("a", "b"), operations=symbol, tables=((1,),)
                    ),
                    mapping=(0, 1),
                )
            )
        )

        assert result.status == "NOT_A_HOMOMORPHISM"
        assert result.obstruction is not None
        assert result.obstruction.source_arguments == ()
        assert result.obstruction.target_arguments == ()
        assert result.obstruction.source_output == 0
        assert result.obstruction.mapped_source_output == 0
        assert result.obstruction.target_output == 1

    def test_maximum_source_table_budget_is_scanned_completely(self) -> None:
        size = 16
        source = FiniteAlgebra(
            carrier=tuple(str(index) for index in range(size)),
            operations=(OperationSymbol(operation_id="f", arity=4),),
            tables=((0,) * (size**4),),
        )
        target = FiniteAlgebra(
            carrier=tuple(str(index) for index in range(size)),
            operations=(OperationSymbol(operation_id="f", arity=4),),
            tables=((0,) * (size**4 - 1) + (1,),),
        )
        result = compute_homomorphism_profile(
            HomomorphismProfileRequest(
                carrier_map=FiniteAlgebraCarrierMap(
                    source=source,
                    target=target,
                    mapping=tuple(range(size)),
                )
            )
        )
        assert result.status == "NOT_A_HOMOMORPHISM"
        assert result.obstruction is not None
        assert result.obstruction.source_arguments == (15, 15, 15, 15)

    def test_retained_source_size_does_not_change_homomorphism_admission(self) -> None:
        oversized_label = "x" * (5 * 1024 * 1024)
        source = FiniteAlgebra(carrier=(oversized_label,), operations=(), tables=())
        target = FiniteAlgebra(
            carrier=(oversized_label + "y",), operations=(), tables=()
        )
        request = HomomorphismProfileRequest(
            carrier_map=FiniteAlgebraCarrierMap(
                source=source,
                target=target,
                mapping=(0,),
            )
        )
        result = compute_homomorphism_profile(request)

        assert result.status == "HOMOMORPHISM"


# ---------------------------------------------------------------------------
# Congruence
# ---------------------------------------------------------------------------


class TestCongruence:
    def test_universal_partition_is_congruence(self) -> None:
        result = compute_congruence(
            CongruenceRequest(algebra=_boolean_algebra(), partition=((0, 1),))
        )
        assert result.is_congruence is True
        assert verify_congruence(result)

    def test_equality_partition_is_congruence(self) -> None:
        result = compute_congruence(
            CongruenceRequest(algebra=_boolean_algebra(), partition=((0,), (1,)))
        )
        assert result.is_congruence is True

    def test_incompatibility_retains_the_exact_witness(self) -> None:
        result = compute_congruence(
            CongruenceRequest(
                algebra=_cyclic_addition_algebra(3),
                partition=((0, 1), (2,)),
            )
        )

        assert result.is_congruence is False
        assert result.obstruction is not None
        assert result.obstruction.kind == "compatibility_violation"
        assert result.obstruction.operation == 0
        assert result.obstruction.left_arguments == (0, 1)
        assert result.obstruction.right_arguments == (1, 1)
        assert verify_congruence(result)

    def test_serialized_claims_retain_sources_and_reject_forgery(self) -> None:
        evaluation = compute_evaluate(
            EvaluateRequest(
                algebra=_boolean_algebra(), term=_and_term(), assignment=(1, 1)
            )
        )
        decoded_evaluation = type(evaluation).model_validate_json(
            evaluation.model_dump_json()
        )
        assert verify_evaluate(decoded_evaluation)
        forged_evaluation = type(evaluation).model_validate(
            {**evaluation.model_dump(mode="json"), "value": 0}
        )
        assert not verify_evaluate(forged_evaluation)

        congruence = compute_congruence(
            CongruenceRequest(
                algebra=_cyclic_addition_algebra(3), partition=((0, 1), (2,))
            )
        )
        decoded_congruence = type(congruence).model_validate_json(
            congruence.model_dump_json()
        )
        assert verify_congruence(decoded_congruence)
        congruence_payload = congruence.model_dump(mode="json")
        congruence_payload["obstruction"]["left_output"] = 2
        forged_congruence = type(congruence).model_validate(congruence_payload)
        assert not verify_congruence(forged_congruence)

        incomplete = congruence.model_dump(mode="json")
        incomplete["partition"] = [[0]]
        with pytest.raises(ValidationError):
            type(congruence).model_validate(incomplete)
        assert not verify_congruence(
            congruence.model_copy(update={"partition": ((0,),)})
        )


# ---------------------------------------------------------------------------
# Quotient
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "partition",
    [((0,),), ((0,), ()), ((False,), (True,)), ((0,), (0, 1)), ((0,), (2,))],
)
def test_native_partition_operations_reject_invalid_carrier_partitions(
    partition: tuple[tuple[int, ...], ...],
) -> None:
    algebra = _empty_signature_algebra(2, "x")
    for operation in (congruence_check, quotient):
        with pytest.raises(OperationDomainValidationError):
            operation(algebra, partition)


class TestQuotient:
    def test_trivial_quotient(self) -> None:
        source = _boolean_algebra()
        result = compute_quotient(QuotientRequest(algebra=source, partition=((0, 1),)))
        assert isinstance(result, FiniteAlgebraHomomorphism)
        assert result.source == source
        assert result.target.carrier == ("B0",)
        assert len(result.target.operations) == 2
        assert result.mapping == (0, 0)
        SubalgebraRequest(algebra=result.target, generators=(0,))

    def test_quotient_homomorphism_composes_with_profile_unchanged(self) -> None:
        quotient_map = compute_quotient(
            QuotientRequest(algebra=_boolean_algebra(), partition=((0, 1),))
        )

        native_profile = compute_homomorphism_profile(
            HomomorphismProfileRequest(carrier_map=quotient_map)
        )
        wire_profile = compute_homomorphism_profile(
            HomomorphismProfileRequest.model_validate(
                {"carrier_map": quotient_map.model_dump(mode="json")}
            )
        )

        assert native_profile.status == "HOMOMORPHISM"
        assert native_profile.homomorphism == quotient_map
        assert wire_profile == native_profile

    def test_quotient_preserves_a_large_structurally_bounded_source(
        self,
    ) -> None:
        source = FiniteAlgebra(
            carrier=("x" * (5 * 1024 * 1024),),
            operations=(),
            tables=(),
        )

        request = QuotientRequest(algebra=source, partition=((0,),))
        result = compute_quotient(request)

        assert result.target.carrier == ("B0",)

    def test_quotient_charges_construction_work(self) -> None:
        def constant_ternary_algebra(size: int) -> FiniteAlgebra:
            return FiniteAlgebra(
                carrier=tuple(f"a{index}" for index in range(size)),
                operations=(OperationSymbol(operation_id="f", arity=3),),
                tables=((0,) * size**3,),
            )

        accepted_size = 23
        accepted = QuotientRequest(
            algebra=constant_ternary_algebra(accepted_size),
            partition=tuple((index,) for index in range(accepted_size)),
        )
        assert len(accepted.partition) == accepted_size

        rejected_size = 24
        request = QuotientRequest(
            algebra=constant_ternary_algebra(rejected_size),
            partition=tuple((index,) for index in range(rejected_size)),
        )
        with pytest.raises(OperationDomainValidationError) as exc_info:
            compute_quotient(request)
        # Quotient construction work budget.
        assert (
            exc_info.value.errors()[0]["type"]
            == "universal_algebra.quotient_work_bound"
        )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_duplicate_carrier_rejected(self) -> None:
        with pytest.raises(ValidationError) as error:
            FiniteAlgebra(
                carrier=("a", "a"),
                operations=(OperationSymbol(operation_id="f", arity=1),),
                tables=((0, 0),),
            )
        assert (
            error.value.errors()[0]["type"]
            == "universal_algebra.carrier_labels_not_unique"
        )

    def test_wrong_table_size_rejected(self) -> None:
        with pytest.raises(ValidationError) as error:
            FiniteAlgebra(
                carrier=("a", "b"),
                operations=(OperationSymbol(operation_id="f", arity=2),),
                tables=((0, 0, 0),),  # Should be 4 cells, not 3
            )
        assert (
            error.value.errors()[0]["type"]
            == "universal_algebra.operation_table_cell_count"
        )

    def test_out_of_range_output_rejected(self) -> None:
        with pytest.raises(ValidationError) as error:
            FiniteAlgebra(
                carrier=("a", "b"),
                operations=(OperationSymbol(operation_id="f", arity=1),),
                tables=((0, 2),),  # 2 is out of range
            )
        assert (
            error.value.errors()[0]["type"]
            == "universal_algebra.table_output_out_of_range"
        )

    @pytest.mark.parametrize("kind", ["", "VARIABLE", "arbitrary"])
    def test_term_node_kind_is_closed(self, kind: str) -> None:
        with pytest.raises(ValidationError):
            FlatTerm.model_validate(
                {"nodes": [{"kind": kind, "variable_id": 0}], "root": 0}
            )

    def test_term_rejects_cycles_forward_edges_and_unreachable_nodes(self) -> None:
        with pytest.raises(ValidationError) as error:
            FlatTerm.model_validate(
                {
                    "nodes": [{"kind": "application", "operation": 0, "children": [0]}],
                    "root": 0,
                }
            )
        assert (
            error.value.errors()[0]["type"] == "universal_algebra.children_not_acyclic"
        )
        with pytest.raises(ValidationError) as error:
            FlatTerm(
                nodes=(
                    VariableTerm(kind="variable", variable_id=0),
                    VariableTerm(kind="variable", variable_id=1),
                ),
                root=1,
            )
        assert (
            error.value.errors()[0]["type"] == "universal_algebra.term_node_unreachable"
        )

    def test_term_signature_and_assignment_are_checked_in_request(self) -> None:
        wrong_arity = FlatTerm(
            nodes=(
                VariableTerm(kind="variable", variable_id=0),
                ApplicationTerm(kind="application", operation=0, children=(0,)),
            ),
            root=1,
        )
        wrong_request = EvaluateRequest(
            algebra=_boolean_algebra(), term=wrong_arity, assignment=(0,)
        )
        with pytest.raises(OperationDomainValidationError) as exc_info:
            compute_evaluate(wrong_request)
        assert exc_info.value.errors()[0]["type"] == "universal_algebra.term_signature"
        short_request = EvaluateRequest(
            algebra=_boolean_algebra(), term=_and_term(), assignment=(0,)
        )
        with pytest.raises(OperationDomainValidationError) as exc_info:
            compute_evaluate(short_request)
        assert (
            exc_info.value.errors()[0]["type"]
            == "universal_algebra.assignment_variable_axis"
        )

    @pytest.mark.parametrize("partition", [((0,),), ((), (0, 1)), ((0, 1), (1,))])
    def test_partition_must_be_nonempty_disjoint_exact_cover(
        self, partition: tuple[tuple[int, ...], ...]
    ) -> None:
        with pytest.raises(ValidationError):
            CongruenceRequest(algebra=_boolean_algebra(), partition=partition)

    def test_equation_profile_rejects_work_before_enumeration(self) -> None:
        term = _large_dense_axis_term()
        request = EquationProfileRequest(
            algebra=_cyclic_addition_algebra(4),
            left=term,
            right=term,
            variable_count=term.variable_count,
        )
        with pytest.raises(OperationDomainValidationError) as exc_info:
            compute_equation_profile(request)
        # Assignment work is charged after term-evaluation nodes.
        assert (
            exc_info.value.errors()[0]["type"]
            == "universal_algebra.equation_evaluation_work_bound"
        )

    def test_carrier_map_rejects_incomplete_or_wrong_signature_input(self) -> None:
        source = _boolean_algebra()
        with pytest.raises(ValidationError) as error:
            FiniteAlgebraCarrierMap(
                source=source,
                target=source,
                mapping=(0,),
            )
        assert (
            error.value.errors()[0]["type"]
            == "universal_algebra.mapping_length_mismatch"
        )
        wrong_signature = FiniteAlgebra(
            carrier=("0", "1"),
            operations=(OperationSymbol(operation_id="and", arity=1),),
            tables=((0, 1),),
        )
        with pytest.raises(ValidationError) as error:
            FiniteAlgebraCarrierMap(
                source=source,
                target=wrong_signature,
                mapping=(0, 1),
            )
        assert error.value.errors()[0]["type"] == "universal_algebra.signature_mismatch"

    def test_table_budget_rejects_immediately_above_boundary(self) -> None:
        size = 16
        with pytest.raises(ValidationError) as error:
            FiniteAlgebra(
                carrier=tuple(str(index) for index in range(size)),
                operations=(
                    OperationSymbol(operation_id="f", arity=4),
                    OperationSymbol(operation_id="c", arity=0),
                ),
                tables=((0,) * (size**4), (0,)),
            )
        assert (
            error.value.errors()[0]["type"] == "universal_algebra.table_cells_exceeded"
        )


def test_native_evaluation_binds_assignment_keys_to_the_term_variable_axis() -> None:
    from jacobian.math.universal_algebra import evaluate_term

    algebra = _boolean_algebra()
    term = _variable_term(2)
    assert evaluate_term(algebra, term, {2: 1, 1: 0, 0: 0}) == 1
    with pytest.raises(OperationDomainValidationError) as exc_info:
        evaluate_term(algebra, term, {2: 1, 3: 0, 4: 0})
    assert (
        exc_info.value.errors()[0]["type"]
        == "universal_algebra.assignment_variable_axis"
    )


def test_native_implication_check_uses_mathematical_arguments() -> None:
    from jacobian.math.universal_algebra import implication_countermodel_check

    magma = _cyclic_addition_algebra(2)
    target = MagmaEquation(left=_variable_term(0), right=_variable_term(1))
    result = implication_countermodel_check(magma, (), target)
    assert result == compute_implication_countermodel_check(
        ImplicationCountermodelCheckRequest(algebra=magma, premises=(), target=target)
    )
    assert result.is_countermodel


class TestImplicationCountermodelPublication:
    @staticmethod
    def _operation() -> MathTool[Any, Any]:
        return next(
            tool
            for tool in TOOLS
            if tool.operation_id == "universal_algebra.implication.countermodel.check"
        )

    def test_declared_example_executes_through_the_owner_adapter(self) -> None:
        operation = self._operation()
        assert operation.examples
        request = operation.request_type.model_validate_json(
            encode_strict_json(operation.examples[0].input), strict=True
        )
        result = operation.run(request)
        assert result.premises[0].status == "HOLDS"
        assert result.target.status == "FAILS"
        assert result.is_countermodel is True

    def test_native_and_owner_adapter_results_agree(self) -> None:
        operation = self._operation()
        request = operation.request_type.model_validate_json(
            encode_strict_json(operation.examples[0].input), strict=True
        )
        assert operation.run(request) == compute_implication_countermodel_check(request)

    def test_empty_premises_with_holding_target_is_not_a_countermodel(self) -> None:
        equation = MagmaEquation(left=_variable_term(0), right=_variable_term(0))
        result = compute_implication_countermodel_check(
            ImplicationCountermodelCheckRequest(
                algebra=_cyclic_addition_algebra(2),
                premises=(),
                target=equation,
            )
        )
        assert result.target.status == "HOLDS"
        assert result.is_countermodel is False

    def test_target_holds_while_premises_hold_is_not_a_countermodel(self) -> None:
        # Z2 addition is commutative and associative: premises hold, target
        # holds, so the verdict must be False (adversarial against a checker
        # that reports True whenever the target merely fails somewhere).
        magma = _cyclic_addition_algebra(2)
        x, y = _variable_term(0), _variable_term(1)
        xy = FlatTerm(
            nodes=(
                *x.nodes,
                *y.nodes,
                ApplicationTerm(kind="application", operation=0, children=(0, 1)),
            ),
            root=2,
        )
        yx = FlatTerm(
            nodes=(
                *x.nodes,
                *y.nodes,
                ApplicationTerm(kind="application", operation=0, children=(1, 0)),
            ),
            root=2,
        )
        commutative = MagmaEquation(left=xy, right=yx)
        result = compute_implication_countermodel_check(
            ImplicationCountermodelCheckRequest(
                algebra=magma,
                premises=(commutative,),
                target=commutative,
            )
        )
        assert result.premises[0].status == "HOLDS"
        assert result.target.status == "HOLDS"
        assert result.is_countermodel is False


def test_native_implication_check_bounds_raw_premise_tuple_before_deduplication() -> (
    None
):
    from jacobian.math.universal_algebra import implication_countermodel_check

    magma = _cyclic_addition_algebra(2)
    premise = MagmaEquation(left=_variable_term(0), right=_variable_term(0))
    oversized = (premise,) * 16 + (cast(MagmaEquation, None),)
    with pytest.raises(OperationDomainValidationError) as exc_info:
        implication_countermodel_check(magma, oversized, premise)
    assert exc_info.value.errors()[0]["type"] == "universal_algebra.premise_count"


def test_native_implication_check_preserves_sparse_variable_axis() -> None:
    from jacobian.math.universal_algebra import implication_countermodel_check

    magma = _cyclic_addition_algebra(2)
    target = MagmaEquation(left=_variable_term(2), right=_variable_term(2))
    result = implication_countermodel_check(magma, (), target)

    assert result.target.variable_count == 3
    assert result.target.satisfying_count == 2**3


# ---------------------------------------------------------------------------
# Structural laws: homomorphism, congruence, and quotient (Workstream C)
# ---------------------------------------------------------------------------


def _nested_add_term() -> FlatTerm:
    """add(add(x0, x1), x2) over operation 0."""
    return FlatTerm(
        nodes=(
            VariableTerm(kind="variable", variable_id=0),
            VariableTerm(kind="variable", variable_id=1),
            ApplicationTerm(kind="application", operation=0, children=(0, 1)),
            VariableTerm(kind="variable", variable_id=2),
            ApplicationTerm(kind="application", operation=0, children=(2, 3)),
        ),
        root=4,
    )


class TestTermHomomorphismLaw:
    def test_quotient_carrier_map_commutes_with_term_evaluation(self) -> None:
        from jacobian.math.universal_algebra import evaluate_term

        source = _cyclic_addition_algebra(4)
        target = _cyclic_addition_algebra(2)
        mapping = (0, 1, 0, 1)
        term = _and_term()
        for left in range(4):
            for right in range(4):
                source_value = evaluate_term(source, term, {0: left, 1: right})
                target_value = evaluate_term(
                    target, term, {0: mapping[left], 1: mapping[right]}
                )
                assert mapping[source_value] == target_value

    def test_nested_term_reconstructs_from_sequential_evaluation(self) -> None:
        from jacobian.math.universal_algebra import evaluate_term

        algebra = _cyclic_addition_algebra(4)
        nested = _nested_add_term()
        inner = _and_term()
        for x in range(4):
            for y in range(4):
                for z in range(4):
                    composed = evaluate_term(algebra, nested, {0: x, 1: y, 2: z})
                    first = evaluate_term(algebra, inner, {0: x, 1: y})
                    sequential = evaluate_term(algebra, inner, {0: first, 1: z})
                    assert composed == sequential

    def test_native_and_request_evaluation_agree_on_the_quotient_axis(self) -> None:
        from jacobian.math.universal_algebra import evaluate_term

        algebra = _cyclic_addition_algebra(4)
        term = _and_term()
        result = compute_evaluate(
            EvaluateRequest(algebra=algebra, term=term, assignment=(3, 2))
        )
        assert result.value == evaluate_term(algebra, term, {0: 3, 1: 2}) == 1
        assert verify_evaluate(result)


class TestCongruenceQuotientPreservation:
    def test_homomorphism_kernel_is_a_congruence(self) -> None:
        result = compute_congruence(
            CongruenceRequest(
                algebra=_cyclic_addition_algebra(4), partition=((0, 2), (1, 3))
            )
        )
        assert result.is_congruence is True
        assert result.obstruction is None
        assert verify_congruence(result)

    def test_quotient_target_preserves_the_mod_two_addition_table(self) -> None:
        quotient_map = compute_quotient(
            QuotientRequest(
                algebra=_cyclic_addition_algebra(4), partition=((0, 2), (1, 3))
            )
        )
        assert quotient_map.mapping == (0, 1, 0, 1)
        assert quotient_map.target.carrier == ("B0", "B1")
        assert quotient_map.target.tables == _cyclic_addition_algebra(2).tables

    def test_quotient_map_reconstructs_through_profile_and_serialization(
        self,
    ) -> None:
        quotient_map = compute_quotient(
            QuotientRequest(
                algebra=_cyclic_addition_algebra(4), partition=((0, 2), (1, 3))
            )
        )
        native_profile = compute_homomorphism_profile(
            HomomorphismProfileRequest(carrier_map=quotient_map)
        )
        assert native_profile.status == "HOMOMORPHISM"
        assert native_profile.homomorphism == quotient_map
        assert native_profile.kernel_partition == ((0, 2), (1, 3))
        assert native_profile.image == (0, 1)
        wire_profile = compute_homomorphism_profile(
            HomomorphismProfileRequest.model_validate(
                {"carrier_map": quotient_map.model_dump(mode="json")}
            )
        )
        assert wire_profile == native_profile

    def test_forged_evaluation_value_fails_verification(self) -> None:
        result = compute_evaluate(
            EvaluateRequest(
                algebra=_boolean_algebra(), term=_and_term(), assignment=(1, 1)
            )
        )
        assert verify_evaluate(result)
        forged = type(result).model_validate(
            {**result.model_dump(mode="json"), "value": 0}
        )
        assert not verify_evaluate(forged)

    def test_weakened_congruence_partition_fails_verification(self) -> None:
        genuine = compute_congruence(
            CongruenceRequest(
                algebra=_cyclic_addition_algebra(4), partition=((0, 2), (1, 3))
            )
        )
        assert verify_congruence(genuine)
        # ((0, 1), (2, 3)) covers the carrier, so the shape is valid, but
        # 0 ~ 1 together with 1 ~ 1 forces f(0, 1) ~ f(1, 1), i.e. 1 ~ 2,
        # which the weakened partition splits.
        forged = genuine.model_copy(update={"partition": ((0, 1), (2, 3))})
        assert not verify_congruence(forged)

    def test_tampered_quotient_target_breaks_the_homomorphism(self) -> None:
        quotient_map = compute_quotient(
            QuotientRequest(
                algebra=_cyclic_addition_algebra(4), partition=((0, 2), (1, 3))
            )
        )
        tampered_tables = (
            (1, *quotient_map.target.tables[0][1:]),
            *quotient_map.target.tables[1:],
        )
        tampered_target = quotient_map.target.model_copy(
            update={"tables": tampered_tables}
        )
        profile = compute_homomorphism_profile(
            HomomorphismProfileRequest(
                carrier_map=FiniteAlgebraCarrierMap(
                    source=quotient_map.source,
                    target=tampered_target,
                    mapping=quotient_map.mapping,
                )
            )
        )
        assert profile.status == "NOT_A_HOMOMORPHISM"
        assert profile.obstruction is not None
        assert profile.obstruction.source_arguments == (0, 0)
