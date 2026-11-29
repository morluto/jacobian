"""Correctness and contract tests for exact symbolic dynamics operations."""

from __future__ import annotations

import itertools
import json
import random
from collections.abc import Iterator
from fractions import Fraction
from typing import Any

import pytest
from pydantic import ValidationError

from jacobian.catalog.models import OperationDomainValidationError
from jacobian.math.dynamics.symbolic import (
    AdjacencyShift,
    BlockPresentation,
    ForbiddenBlockShift,
    LabeledTransition,
    adjacency_shift,
    adjacency_shift_from_presentation,
    block_language,
    finite_type_presentation,
    higher_block_presentation,
    normalize_forbidden_blocks,
    periodic_point_profile,
    verify_block_presentation,
)
from jacobian.math.dynamics.symbolic._models import (
    ArtinMazurZetaRequest,
    ArtinMazurZetaResult,
    BlockLanguageRequest,
    BlockLanguageResult,
    FiniteTypeShiftRequest,
    FiniteTypeShiftResult,
    HigherBlockRequest,
    HigherBlockResult,
    PeriodicPointProfileRequest,
)
from jacobian.math.dynamics.symbolic._tools import (
    TOOLS,
    compute_artin_mazur_zeta,
    compute_block_language,
    compute_higher_block,
    compute_periodic_point_profile,
    construct_finite_type_shift,
)
from jacobian.math.polynomials.values import require_canonical_rational_function


def _golden_mean() -> ForbiddenBlockShift:
    return ForbiddenBlockShift(alphabet=("0", "1"), forbidden_blocks=(("1", "1"),))


def test_golden_mean_artin_mazur_zeta_is_bound_to_periodic_traces() -> None:
    request = ArtinMazurZetaRequest(
        shift=AdjacencyShift(matrix=((1, 1), (1, 0))),
    )

    result = compute_artin_mazur_zeta(request)

    expected_determinant_terms: tuple[tuple[Fraction, tuple[int, ...]], ...] = (
        (Fraction(-1), (2,)),
        (Fraction(-1), (1,)),
        (Fraction(1), (0,)),
    )
    expected_denominator_terms: tuple[tuple[Fraction, tuple[int, ...]], ...] = (
        (Fraction(1), (2,)),
        (Fraction(1), (1,)),
        (Fraction(-1), (0,)),
    )
    assert (
        tuple(
            (term.coefficient.as_fraction(), term.exponents)
            for term in result.determinant_polynomial.polynomial.terms
        )
        == expected_determinant_terms
    )
    assert (
        tuple(
            (term.coefficient.as_fraction(), term.exponents)
            for term in result.zeta_function.denominator.terms
        )
        == expected_denominator_terms
    )
    assert result.zeta_function.numerator.terms[0].coefficient.as_fraction() == -1
    parsed = ArtinMazurZetaResult.model_validate_json(result.model_dump_json())
    assert parsed == result
    assert (
        require_canonical_rational_function(parsed.zeta_function)
        is parsed.zeta_function
    )


def test_zeta_distinguishes_full_shift_cycle_and_disjoint_components() -> None:
    empty = compute_artin_mazur_zeta(
        ArtinMazurZetaRequest(shift=AdjacencyShift(matrix=((0,),)))
    )
    full_shift = compute_artin_mazur_zeta(
        ArtinMazurZetaRequest(shift=AdjacencyShift(matrix=((2,),)))
    )
    cycle = compute_artin_mazur_zeta(
        ArtinMazurZetaRequest(shift=AdjacencyShift(matrix=((0, 1), (1, 0))))
    )
    disjoint = compute_artin_mazur_zeta(
        ArtinMazurZetaRequest(shift=AdjacencyShift(matrix=((2, 0), (0, 3))))
    )

    assert (
        empty.determinant_polynomial.polynomial.terms[0].coefficient.as_fraction() == 1
    )
    assert empty.zeta_function.numerator == empty.zeta_function.denominator
    assert tuple(
        (term.coefficient.as_fraction(), term.exponents)
        for term in full_shift.determinant_polynomial.polynomial.terms
    ) == ((Fraction(-2), (1,)), (Fraction(1), (0,)))
    assert tuple(
        (term.coefficient.as_fraction(), term.exponents)
        for term in cycle.determinant_polynomial.polynomial.terms
    ) == ((Fraction(-1), (2,)), (Fraction(1), (0,)))
    assert tuple(
        (term.coefficient.as_fraction(), term.exponents)
        for term in disjoint.determinant_polynomial.polynomial.terms
    ) == (
        (Fraction(6), (2,)),
        (Fraction(-5), (1,)),
        (Fraction(1), (0,)),
    )
    assert disjoint.zeta_function.numerator.terms[0].coefficient.as_fraction() == (
        Fraction(1, 6)
    )


def test_zeta_is_invariant_under_state_relabeling() -> None:
    original = compute_artin_mazur_zeta(
        ArtinMazurZetaRequest(
            shift=AdjacencyShift(matrix=((1, 2, 0), (0, 1, 1), (1, 0, 0))),
        )
    )
    relabeled = compute_artin_mazur_zeta(
        ArtinMazurZetaRequest(
            shift=AdjacencyShift(matrix=((0, 1, 0), (0, 1, 2), (1, 0, 1))),
        )
    )

    assert relabeled.determinant_polynomial == original.determinant_polynomial
    assert relabeled.zeta_function == original.zeta_function


def test_zeta_admission_bounds_coefficient_growth_before_backend() -> None:
    identity = tuple(
        tuple(1 if row == column else 0 for column in range(50)) for row in range(50)
    )
    boundary = compute_artin_mazur_zeta(
        ArtinMazurZetaRequest(shift=AdjacencyShift(matrix=identity))
    )
    assert len(boundary.determinant_polynomial.polynomial.terms) == 51

    dense_large = (tuple((1_000_000,) * 50),) * 50
    with pytest.raises(OperationDomainValidationError) as exc_info:
        compute_artin_mazur_zeta(
            ArtinMazurZetaRequest(shift=AdjacencyShift(matrix=dense_large))
        )
    assert exc_info.value.errors()[0]["type"] == "symbolic_dynamics.zeta_not_admitted"


def test_public_surface_excludes_adjacency_carrier_invariants() -> None:
    assert tuple(tool.operation_id for tool in TOOLS) == (
        "symbolic_dynamics.finite_type_shift.construct",
        "symbolic_dynamics.block_language.compute",
        "symbolic_dynamics.periodic_point_profile.compute",
        "symbolic_dynamics.artin_mazur_zeta.compute",
        "symbolic_dynamics.higher_block.compute",
    )
    carrier = adjacency_shift(((1, 1), (1, 0)))
    assert carrier == AdjacencyShift(matrix=((1, 1), (1, 0)))
    assert not hasattr(carrier, "is_mixing")


def test_empty_adjacency_shift_round_trips_and_projects_from_presentation() -> None:
    presentation = finite_type_presentation(
        ForbiddenBlockShift(alphabet=("a",), forbidden_blocks=(("a",),))
    )
    carrier = adjacency_shift_from_presentation(presentation)

    assert presentation.state_blocks == ()
    assert carrier.matrix == ()
    assert carrier.two_sided is True
    assert AdjacencyShift.model_validate_json(carrier.model_dump_json()) == carrier

    profile = compute_periodic_point_profile(
        PeriodicPointProfileRequest(shift=carrier, max_period=3)
    )
    assert profile.fixed_point_counts == (0, 0, 0)
    assert profile.least_period_point_counts == (0, 0, 0)
    assert profile.primitive_orbit_counts == (0, 0, 0)

    zeta = compute_artin_mazur_zeta(ArtinMazurZetaRequest(shift=carrier))
    assert zeta.determinant_polynomial.variables == ("t",)
    assert zeta.zeta_function.numerator == zeta.zeta_function.denominator


def test_golden_mean_finite_type_presentation_is_exact() -> None:
    result = construct_finite_type_shift(FiniteTypeShiftRequest(shift=_golden_mean()))
    assert result.presentation.memory == 1
    assert result.presentation.state_blocks == (("0",), ("1",))
    assert result.presentation.adjacency_matrix == ((1, 1), (1, 0))
    assert tuple(
        (edge.source, edge.target, edge.appended_symbol)
        for edge in result.presentation.transitions
    ) == ((0, 0, "0"), (0, 1, "1"), (1, 0, "0"))
    assert verify_block_presentation(result.presentation)

    payload = result.model_dump()
    payload["presentation"]["adjacency_matrix"] = ((1, 0), (1, 1))
    forged = FiniteTypeShiftResult.model_validate(payload)
    assert not verify_block_presentation(forged.presentation)
    with pytest.raises(OperationDomainValidationError) as exc_info:
        adjacency_shift_from_presentation(forged.presentation)
    assert (
        exc_info.value.errors()[0]["type"]
        == "symbolic_dynamics.presentation_adjacency_invalid"
    )

    round_tripped = BlockPresentation.model_validate_json(
        result.presentation.model_dump_json()
    )
    assert round_tripped == result.presentation
    assert isinstance(
        result.presentation.model_dump(mode="json")["adjacency_matrix"][0][0], int
    )


def test_block_presentation_verifier_accepts_empty_and_rejects_duplicate_edges() -> (
    None
):
    empty = finite_type_presentation(
        ForbiddenBlockShift(alphabet=("a",), forbidden_blocks=(("a",),))
    )
    assert verify_block_presentation(empty)

    presentation = finite_type_presentation(_golden_mean())
    forged = presentation.model_copy(
        update={"transitions": (*presentation.transitions, presentation.transitions[0])}
    )
    assert not verify_block_presentation(forged)


def test_block_presentation_verifier_rejects_oversized_claim_before_scanning() -> None:
    oversized = BlockPresentation.model_construct(
        alphabet=("0",),
        memory=1,
        state_blocks=tuple((str(index),) for index in range(51)),
        transitions=(),
        adjacency_matrix=(),
        two_sided=True,
    )
    assert not verify_block_presentation(oversized)


def test_block_presentation_verifier_requires_complete_allowed_overlap_relation() -> (
    None
):
    unary_memory_one = BlockPresentation(
        alphabet=("a",),
        memory=1,
        state_blocks=(("a",),),
        forbidden_blocks=(),
        transitions=(LabeledTransition(source=0, target=0, appended_symbol="a"),),
        adjacency_matrix=((1,),),
        two_sided=True,
    )
    assert verify_block_presentation(unary_memory_one)
    assert not verify_block_presentation(
        unary_memory_one.model_copy(update={"transitions": ()})
    )

    memory_zero = BlockPresentation(
        alphabet=("a", "b"),
        memory=0,
        state_blocks=((),),
        forbidden_blocks=(),
        transitions=(
            LabeledTransition(source=0, target=0, appended_symbol="a"),
            LabeledTransition(source=0, target=0, appended_symbol="b"),
        ),
        adjacency_matrix=((2,),),
        two_sided=True,
    )
    assert verify_block_presentation(memory_zero)
    assert not verify_block_presentation(
        memory_zero.model_copy(
            update={
                "transitions": (
                    LabeledTransition(source=0, target=0, appended_symbol="a"),
                )
            }
        )
    )


def test_block_presentation_verifier_authenticates_source_occurring_axis() -> None:
    full_alphabet = higher_block_presentation(
        ForbiddenBlockShift(alphabet=("a", "b"), forbidden_blocks=()), 1
    )
    assert full_alphabet.state_blocks == (("a",), ("b",))
    only_a = full_alphabet.model_copy(
        update={
            "state_blocks": (("a",),),
            "transitions": (
                LabeledTransition(source=0, target=0, appended_symbol="a"),
            ),
            "adjacency_matrix": ((1,),),
        }
    )
    assert not verify_block_presentation(only_a)

    two_sided = finite_type_presentation(
        ForbiddenBlockShift(
            alphabet=("0", "1"),
            forbidden_blocks=(("0", "0"), ("1", "0")),
            two_sided=True,
        )
    )
    one_sided = finite_type_presentation(
        ForbiddenBlockShift(
            alphabet=("0", "1"),
            forbidden_blocks=(("0", "0"), ("1", "0")),
            two_sided=False,
        )
    )
    assert two_sided.state_blocks == (("1",),)
    assert one_sided.state_blocks == (("0",), ("1",))
    transient = two_sided.model_copy(
        update={
            "state_blocks": (("0",), ("1",)),
            "transitions": (
                LabeledTransition(source=1, target=1, appended_symbol="1"),
            ),
            "adjacency_matrix": ((0, 0), (0, 1)),
        }
    )
    assert not verify_block_presentation(transient)


def test_block_presentation_verifier_rejects_unencoded_rules_and_duplicate_alphabet() -> (
    None
):
    with pytest.raises(ValidationError) as exc_info:
        BlockPresentation(
            alphabet=("0", "1"),
            memory=1,
            state_blocks=(("0",),),
            forbidden_blocks=(("0", "1", "0"),),
            transitions=(),
            adjacency_matrix=((0,),),
            two_sided=True,
        )
    assert (
        exc_info.value.errors()[0]["type"]
        == "symbolic_dynamics.presentation_memory_below_forbidden_rule"
    )
    forged = BlockPresentation.model_construct(
        alphabet=("0", "0"),
        memory=0,
        state_blocks=((),),
        forbidden_blocks=(),
        transitions=(),
        adjacency_matrix=((0,),),
        two_sided=True,
    )
    assert not verify_block_presentation(forged)


def test_block_presentation_verifier_rejects_hostile_subclasses_before_operations() -> (
    None
):
    class HostileTuple(tuple[Any, ...]):
        def __iter__(self) -> Iterator[Any]:
            raise AssertionError("hostile iterator was called")

        def __len__(self) -> int:
            raise AssertionError("hostile length was called")

        def __eq__(self, other: object) -> bool:
            raise AssertionError("hostile equality was called")

        def __hash__(self) -> int:
            raise AssertionError("hostile hash was called")

    presentation = finite_type_presentation(_golden_mean())
    for field in (
        "alphabet",
        "state_blocks",
        "forbidden_blocks",
        "transitions",
        "adjacency_matrix",
    ):
        forged = presentation.model_copy(
            update={field: HostileTuple(getattr(presentation, field))}
        )
        assert not verify_block_presentation(forged)

    forged_block = presentation.model_copy(
        update={"state_blocks": (HostileTuple(presentation.state_blocks[0]),)}
    )
    assert not verify_block_presentation(forged_block)

    forged_row = presentation.model_copy(
        update={
            "adjacency_matrix": (
                HostileTuple(presentation.adjacency_matrix[0]),
                HostileTuple(presentation.adjacency_matrix[1]),
            )
        }
    )
    assert not verify_block_presentation(forged_row)

    class HostileString(str):
        def __len__(self) -> int:
            raise AssertionError("hostile string length was called")

        def __eq__(self, other: object) -> bool:
            raise AssertionError("hostile string equality was called")

        def __hash__(self) -> int:
            raise AssertionError("hostile string hash was called")

    forged_symbol = presentation.model_copy(
        update={"alphabet": (HostileString("0"), "1")}
    )
    assert not verify_block_presentation(forged_symbol)

    class HostileInt(int):
        def __lt__(self, other: object) -> bool:
            raise AssertionError("hostile integer comparison was called")

        def __ge__(self, other: object) -> bool:
            raise AssertionError("hostile integer comparison was called")

    forged_entry = presentation.model_copy(
        update={"adjacency_matrix": ((HostileInt(1), 1), (1, 0))}
    )
    assert not verify_block_presentation(forged_entry)
    forged_source = presentation.model_copy(
        update={
            "transitions": (
                presentation.transitions[0].model_copy(
                    update={"source": HostileInt(0)}
                ),
                *presentation.transitions[1:],
            )
        }
    )
    assert not verify_block_presentation(forged_source)


def test_shorter_forbidden_factors_are_enforced_in_long_memory_presentation() -> None:
    shift = ForbiddenBlockShift(
        alphabet=("0", "1"),
        forbidden_blocks=(("0",), ("1", "1")),
    )
    presentation = finite_type_presentation(shift)
    assert presentation.state_blocks == ()
    assert presentation.transitions == ()
    assert presentation.adjacency_matrix == ()


def test_two_sided_language_removes_states_without_left_extension() -> None:
    two_sided = ForbiddenBlockShift(
        alphabet=("0", "1"),
        forbidden_blocks=(("0", "0"), ("1", "0")),
        two_sided=True,
    )
    one_sided = two_sided.model_copy(update={"two_sided": False})
    assert block_language(two_sided, 1) == (("1",),)
    assert block_language(one_sided, 1) == (("0",), ("1",))
    result = compute_block_language(
        BlockLanguageRequest(shift=two_sided, block_length=1)
    )
    assert result.scope == "ALL_OCCURRING_BLOCKS_OF_REQUESTED_LENGTH"
    assert "occurs in an infinite shift point" in next(
        tool.description
        for tool in TOOLS
        if tool.operation_id == "symbolic_dynamics.block_language.compute"
    )


def test_forbidden_family_normalization_and_empty_block() -> None:
    redundant = ForbiddenBlockShift(
        alphabet=("0", "1"),
        forbidden_blocks=(("1", "1"), ("1",), ("1",), ("0", "1", "0")),
    )
    assert normalize_forbidden_blocks(redundant) == (("1",),)
    empty = ForbiddenBlockShift(alphabet=("0",), forbidden_blocks=((),))
    assert finite_type_presentation(empty).state_blocks == ()
    assert block_language(empty, 0) == ()


def test_complete_block_language_includes_empty_word_convention() -> None:
    result = compute_block_language(
        BlockLanguageRequest(shift=_golden_mean(), block_length=3)
    )
    assert result.allowed_blocks == (
        ("0", "0", "0"),
        ("0", "0", "1"),
        ("0", "1", "0"),
        ("1", "0", "0"),
        ("1", "0", "1"),
    )
    assert result.count == 5
    empty_word = compute_block_language(
        BlockLanguageRequest(shift=_golden_mean(), block_length=0)
    )
    assert empty_word.allowed_blocks == ((),)

    payload = result.model_dump()
    payload["count"] = 4
    with pytest.raises(ValidationError) as exc_info:
        BlockLanguageResult.model_validate_json(json.dumps(payload))
    assert (
        exc_info.value.errors()[0]["type"] == "symbolic_dynamics.block_language_count"
    )


def test_oversized_enumerations_fail_before_computation() -> None:
    alphabet = tuple(chr(ord("a") + index) for index in range(16))
    shift = ForbiddenBlockShift(alphabet=alphabet, forbidden_blocks=())
    language_request = BlockLanguageRequest(shift=shift, block_length=5)
    with pytest.raises(OperationDomainValidationError) as exc_info:
        compute_block_language(language_request)
    assert (
        exc_info.value.errors()[0]["type"]
        == "symbolic_dynamics.block_enumeration_not_admitted"
    )
    with pytest.raises(
        OperationDomainValidationError, match="requested block enumeration"
    ):
        construct_finite_type_shift(
            FiniteTypeShiftRequest(
                shift=ForbiddenBlockShift(
                    alphabet=alphabet,
                    forbidden_blocks=(("a", "a", "a", "a", "a"),),
                )
            )
        )
    ten_symbols = alphabet[:10]
    with pytest.raises(OperationDomainValidationError, match="presentation adjacency"):
        construct_finite_type_shift(
            FiniteTypeShiftRequest(
                shift=ForbiddenBlockShift(
                    alphabet=ten_symbols,
                    forbidden_blocks=(("a", "a", "a", "a", "a"),),
                )
            )
        )
    higher_block_request = HigherBlockRequest(
        shift=ForbiddenBlockShift(
            alphabet=ten_symbols,
            forbidden_blocks=(),
        ),
        block_length=4,
    )
    with pytest.raises(OperationDomainValidationError, match="presentation adjacency"):
        compute_higher_block(higher_block_request)
    oversized_support = ForbiddenBlockShift(
        alphabet=alphabet,
        forbidden_blocks=(("a",) * 20,),
    )
    support_request = BlockLanguageRequest(shift=oversized_support, block_length=1)
    with pytest.raises(OperationDomainValidationError) as exc_info:
        compute_block_language(support_request)
    assert (
        exc_info.value.errors()[0]["type"]
        == "symbolic_dynamics.shift_support_not_admitted"
    )
    with pytest.raises(OperationDomainValidationError) as value_error:
        block_language(oversized_support, 1)
    assert (
        value_error.value.errors()[0]["type"]
        == "symbolic_dynamics.shift_support_not_admitted"
    )


def test_higher_block_presentation_uses_allowed_overlap_edges() -> None:
    result = compute_higher_block(
        HigherBlockRequest(shift=_golden_mean(), block_length=2)
    )
    assert result.presentation.state_blocks == (
        ("0", "0"),
        ("0", "1"),
        ("1", "0"),
    )
    assert result.presentation.adjacency_matrix == (
        (1, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
    )
    assert len(result.presentation.transitions) == 5

    payload = result.model_dump()
    payload["presentation"]["transitions"] = ()
    forged = HigherBlockResult.model_validate(payload)
    assert not verify_block_presentation(forged.presentation)


def test_higher_block_requires_enough_memory_for_exact_sft_presentation() -> None:
    shift = ForbiddenBlockShift(
        alphabet=("0", "1"), forbidden_blocks=(("1", "0", "1", "0"),)
    )
    request = HigherBlockRequest(shift=shift, block_length=2)
    with pytest.raises(OperationDomainValidationError) as exc_info:
        compute_higher_block(request)
    assert (
        exc_info.value.errors()[0]["type"]
        == "symbolic_dynamics.higher_block_below_memory"
    )


def test_periodic_profile_handles_square_mobius_factor() -> None:
    request = PeriodicPointProfileRequest(
        shift=AdjacencyShift(matrix=((2,),)), max_period=4
    )
    result = compute_periodic_point_profile(request)
    assert result.fixed_point_counts == (2, 4, 8, 16)
    assert result.least_period_point_counts == (2, 2, 6, 12)
    assert result.primitive_orbit_counts == (2, 1, 2, 3)
    assert result.complete_through_period == 4


def test_periodic_profile_executes_above_the_previous_period_ceiling() -> None:
    max_period = 128
    fixed, exact, orbits = periodic_point_profile(
        AdjacencyShift(matrix=((2,),)), max_period
    )

    assert fixed[-1] == 2**max_period
    for period in range(1, max_period + 1):
        assert fixed[period - 1] == sum(
            exact[divisor - 1]
            for divisor in range(1, period + 1)
            if period % divisor == 0
        )
        assert exact[period - 1] == period * orbits[period - 1]


def test_periodic_profile_rejects_matrix_work_before_powering() -> None:
    size = 50
    shift = AdjacencyShift(matrix=tuple((0,) * size for _ in range(size)))

    with pytest.raises(OperationDomainValidationError) as exc_info:
        periodic_point_profile(shift, 81)
    assert (
        exc_info.value.errors()[0]["type"]
        == "symbolic_dynamics.periodic_profile_work_bound"
    )


def test_periodic_profile_rejects_projected_output_digits() -> None:
    with pytest.raises(OperationDomainValidationError) as exc_info:
        periodic_point_profile(AdjacencyShift(matrix=((1_000_000,),)), 100)
    assert (
        exc_info.value.errors()[0]["type"]
        == "symbolic_dynamics.periodic_profile_output_bound"
    )


def test_value_models_reject_ambiguous_and_invalid_carriers() -> None:
    with pytest.raises(ValidationError) as exc_info:
        ForbiddenBlockShift(alphabet=("0", "0"), forbidden_blocks=())
    assert (
        exc_info.value.errors()[0]["type"]
        == "symbolic_dynamics.alphabet_symbols_not_distinct"
    )
    with pytest.raises(ValidationError) as exc_info:
        ForbiddenBlockShift(alphabet=("0",), forbidden_blocks=(("1",),))
    assert (
        exc_info.value.errors()[0]["type"]
        == "symbolic_dynamics.forbidden_block_symbol_outside_alphabet"
    )
    with pytest.raises(ValidationError) as exc_info:
        AdjacencyShift(matrix=((1, 0), (1,)))
    assert (
        exc_info.value.errors()[0]["type"]
        == "symbolic_dynamics.adjacency_matrix_not_square"
    )
    with pytest.raises(ValidationError) as exc_info:
        AdjacencyShift(matrix=((-1,),))
    assert (
        exc_info.value.errors()[0]["type"] == "symbolic_dynamics.adjacency_entry_bound"
    )


@pytest.mark.property
def test_random_block_languages_match_bounded_extension_oracle() -> None:
    random_source = random.Random(1968)
    alphabet = ("0", "1")
    candidate_forbidden = tuple(
        itertools.chain(
            itertools.product(alphabet, repeat=1),
            itertools.product(alphabet, repeat=2),
            itertools.product(alphabet, repeat=3),
        )
    )

    def admissible_words(
        length: int, forbidden_blocks: tuple[tuple[str, ...], ...]
    ) -> Iterator[tuple[str, ...]]:
        # Complete depth-first enumeration remains independent of the
        # production finite-state construction. A prefix already known to be
        # admissible only needs its newly completed suffix checked.
        stack: list[tuple[str, ...]] = [()]
        while stack:
            word = stack.pop()
            if len(word) == length:
                yield word
                continue
            for symbol in reversed(alphabet):
                extended = (*word, symbol)
                if all(
                    len(block) > len(extended) or extended[-len(block) :] != block
                    for block in forbidden_blocks
                ):
                    stack.append(extended)

    for _ in range(120):
        forbidden = tuple(
            block for block in candidate_forbidden if random_source.random() < 0.18
        )
        shift = ForbiddenBlockShift(alphabet=alphabet, forbidden_blocks=forbidden)
        memory = max((len(block) - 1 for block in forbidden), default=0)
        state_count = len(alphabet) ** memory
        padding = state_count + memory

        maximum_length = 4
        expected_by_length: list[set[tuple[str, ...]]] = [
            set() for _ in range(maximum_length + 1)
        ]
        # The state-count padding reaches a repeated finite-type state on each
        # side. Any admitted central block can therefore be extended through
        # that cycle to the maximum tested length. Enumerating the longest
        # extension once gives the same occurrence oracle for every prefix
        # length without repeating the exponential product search.
        for word in admissible_words(maximum_length + 2 * padding, forbidden):
            for length, expected in enumerate(expected_by_length):
                expected.add(word[padding : padding + length])

        for length, expected in enumerate(expected_by_length):
            assert block_language(shift, length) == tuple(sorted(expected))


def test_periodic_profiles_match_closed_walk_and_divisor_oracles() -> None:
    matrices = (
        ((0,),),
        ((3,),),
        ((0, 1), (1, 0)),
        ((1, 1), (1, 0)),
        ((1, 2), (0, 1)),
    )
    for matrix in matrices:
        fixed, exact, orbits = periodic_point_profile(AdjacencyShift(matrix=matrix), 6)
        size = len(matrix)
        expected_fixed = []
        for period in range(1, 7):
            count = 0
            for walk in itertools.product(range(size), repeat=period):
                weight = 1
                for index in range(period):
                    weight *= matrix[walk[index]][walk[(index + 1) % period]]
                count += weight
            expected_fixed.append(count)
        expected_exact: list[int] = []
        for period, count in enumerate(expected_fixed, 1):
            expected_exact.append(
                count
                - sum(
                    expected_exact[divisor - 1]
                    for divisor in range(1, period)
                    if period % divisor == 0
                )
            )
        assert fixed == tuple(expected_fixed)
        assert exact == tuple(expected_exact)
        assert orbits == tuple(
            count // period for period, count in enumerate(expected_exact, 1)
        )


def test_periodic_profile_returns_large_counts_as_canonical_integers() -> None:
    result = compute_periodic_point_profile(
        PeriodicPointProfileRequest(
            shift=AdjacencyShift(matrix=((1_000_000,),)), max_period=3
        )
    )
    assert result.fixed_point_counts[-1] == 1000000000000000000


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("backend failed"),
        TimeoutError("deadline"),
        MemoryError("allocation"),
        ValueError("backend value failure"),
    ],
)
def test_presentation_verification_propagates_execution_failure(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    from jacobian.math.dynamics.symbolic import operations

    claim = finite_type_presentation(
        ForbiddenBlockShift(alphabet=("a", "b"), forbidden_blocks=())
    )

    def fail(claim: BlockPresentation) -> tuple[tuple[str, ...], ...]:
        raise error

    monkeypatch.setattr(operations, "_expected_occurring_state_blocks", fail)
    with pytest.raises(type(error), match=str(error)):
        verify_block_presentation(claim)
    with pytest.raises(type(error), match=str(error)):
        adjacency_shift_from_presentation(claim)


def test_presentation_verification_resource_limit_is_not_a_false_relation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jacobian.catalog.models import OperationResourceAdmissionError
    from jacobian.math.dynamics.symbolic import _bounds

    claim = finite_type_presentation(
        ForbiddenBlockShift(alphabet=("a", "b"), forbidden_blocks=())
    )
    monkeypatch.setattr(_bounds, "MAX_PRESENTATION_VERIFICATION_WORK", 1)
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        verify_block_presentation(claim)
    assert (
        exc_info.value.errors()[0]["type"]
        == "symbolic_dynamics.presentation_verification_not_admitted"
    )


def _trace_powers(matrix: tuple[tuple[int, ...], ...], count: int) -> tuple[int, ...]:
    """Independent fixed-point oracle: |Fix(T^n)| = tr(A^n) by hand powering."""
    size = len(matrix)
    power = [[1 if i == j else 0 for j in range(size)] for i in range(size)]
    traces = []
    for _ in range(count):
        power = [
            [sum(power[i][k] * matrix[k][j] for k in range(size)) for j in range(size)]
            for i in range(size)
        ]
        traces.append(sum(power[i][i] for i in range(size)))
    return tuple(traces)


def test_periodic_profile_matches_trace_powers_oracle() -> None:
    cases = (
        ((1, 1), (1, 0)),
        ((2,),),
        ((0, 1), (1, 0)),
        ((2, 0), (0, 3)),
    )
    for matrix in cases:
        fixed, exact, orbits = periodic_point_profile(AdjacencyShift(matrix=matrix), 6)
        assert fixed == _trace_powers(matrix, 6)
        # Mobius inversion is integral: every exact count splits into orbits.
        for period in range(1, 7):
            divisors = [d for d in range(1, period + 1) if period % d == 0]
            assert fixed[period - 1] == sum(exact[d - 1] for d in divisors)
            assert exact[period - 1] == orbits[period - 1] * period


def test_golden_mean_fixed_counts_are_lucas_numbers() -> None:
    fixed, _, _ = periodic_point_profile(AdjacencyShift(matrix=((1, 1), (1, 0))), 6)
    assert fixed == (1, 3, 4, 7, 11, 18)


def test_zeta_series_prefix_matches_periodic_profile() -> None:
    """log zeta = sum Fix_n t^n / n: the determinant determines the counts."""
    from fractions import Fraction

    fixed, _, _ = periodic_point_profile(AdjacencyShift(matrix=((1, 1), (1, 0))), 5)
    # exp(sum Fix_k t^k / k) expands with Fibonacci coefficients F_{n+1}:
    # S_0 = 1 and S_n = (1/n) sum_{k<=n} Fix_k S_{n-k}.
    series = [Fraction(1)]
    for n in range(1, 6):
        series.append(
            Fraction(
                sum(Fraction(fixed[k - 1]) * series[n - k] for k in range(1, n + 1)),
                n,
            )
        )
    assert series == [Fraction(f) for f in (1, 1, 2, 3, 5, 8)]


def test_higher_block_states_match_block_language_oracle() -> None:
    shift = _golden_mean()
    two_block = higher_block_presentation(shift, 2)
    assert tuple(two_block.state_blocks) == tuple(block_language(shift, 2))
    assert verify_block_presentation(two_block)
    # Every length-3 word projects onto consecutive length-2 states.
    words = set(block_language(shift, 3))
    states = set(block_language(shift, 2))
    assert words, "golden mean has length-3 words"
    for word in words:
        assert word[:2] in states
        assert word[1:] in states


def test_two_state_determinants_and_orbit_claims() -> None:
    for a, b, c, d in itertools.product(range(2), repeat=4):
        shift = AdjacencyShift(matrix=((a, b), (c, d)))
        zeta = compute_artin_mazur_zeta(ArtinMazurZetaRequest(shift=shift))
        coefficients = {
            term.exponents[0]: term.coefficient.as_fraction()
            for term in zeta.determinant_polynomial.polynomial.terms
        }
        assert [coefficients.get(k, 0) for k in range(3)] == [1, -a - d, a * d - b * c]
        assert type(zeta).model_validate_json(zeta.model_dump_json()) == zeta
        other = compute_artin_mazur_zeta(
            ArtinMazurZetaRequest(shift=AdjacencyShift(matrix=((3,),)))
        )
        forged = zeta.model_dump(mode="json")
        forged["zeta_function"] = other.zeta_function.model_dump(mode="json")
        with pytest.raises(ValidationError, match="reciprocal"):
            type(zeta).model_validate_json(json.dumps(forged))
        profile = compute_periodic_point_profile(
            PeriodicPointProfileRequest(shift=shift, max_period=4)
        )
        assert type(profile).model_validate_json(profile.model_dump_json()) == profile
        for field in (
            "fixed_point_counts",
            "least_period_point_counts",
            "primitive_orbit_counts",
        ):
            forged = profile.model_dump(mode="json")
            forged[field][3] = str(int(forged[field][3]) + 1)
            with pytest.raises(ValidationError, match=r"orbit|divisor"):
                type(profile).model_validate_json(json.dumps(forged))
