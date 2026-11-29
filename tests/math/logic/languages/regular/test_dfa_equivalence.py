"""Exact DFA equivalence and least distinguishing words."""

import itertools
import json
from typing import cast

import pytest
from tests.error_assertions import error_code

from jacobian._execution import (
    OperationExecutionCancelledError,
    request_execution,
)
from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.logic.languages.regular import operations
from jacobian.math.logic.languages.regular._models import (
    EquivalenceRequest,
    EquivalenceResult,
    RunRequest,
    RunResult,
)
from jacobian.math.logic.languages.regular._tools import (
    compute_equivalence,
    compute_run,
)
from jacobian.math.logic.languages.regular.operations import dfa_run
from jacobian.math.logic.languages.regular.values import DFA, DFATransition


def dfa(
    transitions: tuple[tuple[int, int, int], ...],
    accepting: tuple[int, ...],
    *,
    alphabet_size: int = 2,
) -> DFA:
    return DFA(
        state_count=max(source for source, _, _ in transitions) + 1,
        alphabet_size=alphabet_size,
        transitions=tuple(
            DFATransition(source=source, symbol=symbol, target=target)
            for source, symbol, target in transitions
        ),
        initial_state=0,
        accepting_states=accepting,
    )


def test_equivalent_nonisomorphic_presentations() -> None:
    left = dfa(((0, 0, 0), (0, 1, 1), (1, 0, 0), (1, 1, 1)), (1,))
    right = dfa(
        (
            (0, 0, 2),
            (0, 1, 1),
            (1, 0, 2),
            (1, 1, 1),
            (2, 0, 2),
            (2, 1, 1),
        ),
        (1,),
    )
    result = compute_equivalence(EquivalenceRequest(left=left, right=right))
    assert result.equivalent
    assert result.distinguishing_word is None


def test_shortest_lexicographically_least_word_and_replayable_traces() -> None:
    left = dfa(((0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 1)), (1,))
    right = dfa(((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1)), (1,))
    result = compute_equivalence(EquivalenceRequest(left=left, right=right))
    assert not result.equivalent
    assert result.distinguishing_word == (0,)
    assert result.left_state_trace == (0, 1)
    assert result.right_state_trace == (0, 0)
    assert (
        dfa_run(left, result.distinguishing_word)[0]
        != dfa_run(right, result.distinguishing_word)[0]
    )
    for length in range(len(result.distinguishing_word) + 1):
        for word in itertools.product(range(2), repeat=length):
            if word >= result.distinguishing_word and length == len(
                result.distinguishing_word
            ):
                break
            assert dfa_run(left, word)[0] == dfa_run(right, word)[0]


def test_alphabet_mismatch_is_a_domain_error() -> None:
    binary = dfa(((0, 0, 0), (0, 1, 0)), (), alphabet_size=2)
    unary = dfa(((0, 0, 0),), (), alphabet_size=1)
    with pytest.raises(ValueError) as exc_info:
        compute_equivalence(EquivalenceRequest(left=binary, right=unary))
    assert error_code(exc_info.value) == "regular_language.alphabet_mismatch"
    other_parent = binary.model_copy(update={"alphabet_id": "other", "alphabet": None})
    with pytest.raises(OperationDomainValidationError) as exc_info:
        operations.dfa_equivalence(binary, other_parent)
    assert (
        exc_info.value.errors()[0]["type"]
        == "regular_language.equivalence.alphabet_mismatch"
    )


def test_empty_alphabet_has_only_the_empty_word() -> None:
    accepting = DFA(
        state_count=2,
        alphabet_size=0,
        transitions=(),
        initial_state=0,
        accepting_states=(0,),
    )
    rejecting = accepting.model_copy(update={"accepting_states": ()})
    equivalent = compute_equivalence(
        EquivalenceRequest(left=accepting, right=accepting)
    )
    assert equivalent.equivalent
    result = compute_equivalence(EquivalenceRequest(left=accepting, right=rejecting))
    assert not result.equivalent
    assert result.distinguishing_word == ()
    assert result.left_state_trace == result.right_state_trace == (0,)


def test_reachable_product_ignores_different_unreachable_states() -> None:
    left = DFA(
        state_count=3,
        alphabet_size=1,
        transitions=(
            DFATransition(source=0, symbol=0, target=0),
            DFATransition(source=1, symbol=0, target=1),
            DFATransition(source=2, symbol=0, target=2),
        ),
        initial_state=0,
        accepting_states=(),
    )
    right = left.model_copy(
        update={
            "accepting_states": (1, 2),
            "transitions": (
                DFATransition(source=0, symbol=0, target=0),
                DFATransition(source=1, symbol=0, target=2),
                DFATransition(source=2, symbol=0, target=1),
            ),
        }
    )
    assert compute_equivalence(EquivalenceRequest(left=left, right=right)).equivalent


def test_native_guard_rejects_partial_and_untyped_dfas() -> None:
    partial = DFA.model_construct(
        state_count=2,
        alphabet_size=1,
        transitions=(DFATransition(source=0, symbol=0, target=0),),
        initial_state=0,
        accepting_states=(),
    )
    valid = DFA(
        state_count=2,
        alphabet_size=1,
        transitions=(
            DFATransition(source=0, symbol=0, target=0),
            DFATransition(source=1, symbol=0, target=1),
        ),
        initial_state=0,
        accepting_states=(),
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        operations.dfa_equivalence(partial, valid)
    assert (
        exc_info.value.errors()[0]["type"] == "regular_language.equivalence.partial_dfa"
    )
    with pytest.raises(OperationDomainValidationError) as exc_info:
        operations.dfa_equivalence(cast(DFA, {"not": "a DFA"}), valid)
    assert (
        exc_info.value.errors()[0]["type"]
        == "regular_language.equivalence.left_not_dfa"
    )


def test_native_guard_rejects_incompletely_constructed_values() -> None:
    valid = dfa(((0, 0, 0), (0, 1, 0)), ())
    incomplete = DFA.model_construct()
    incomplete_transition = DFA.model_construct(
        state_count=1,
        alphabet_size=1,
        transitions=(DFATransition.model_construct(),),
        initial_state=0,
        accepting_states=(),
    )
    with pytest.raises(OperationDomainValidationError) as incomplete_error:
        operations.dfa_equivalence(incomplete, valid)
    assert "structurally valid" in str(incomplete_error.value)
    with pytest.raises(OperationDomainValidationError) as transition_error:
        operations.dfa_equivalence(incomplete_transition, valid)
    assert "invalid transition" in str(transition_error.value)


def test_equivalence_honors_request_cancellation_before_execution() -> None:
    class Cancelled:
        def is_set(self) -> bool:
            return True

    left = dfa(((0, 0, 0), (0, 1, 0)), ())
    with (
        request_execution(0.0, cancellation_signal=Cancelled()),
        pytest.raises(OperationExecutionCancelledError),
    ):
        operations.dfa_equivalence(left, left)


def test_equivalence_admits_before_product_bfs(monkeypatch: pytest.MonkeyPatch) -> None:
    left = dfa(
        ((0, 0, 0), (0, 1, 0), (1, 0, 1), (1, 1, 1)),
        (),
    )
    right = left
    monkeypatch.setattr(operations, "MAX_DFA_EQUIVALENCE_PRODUCT_STATES", 1)
    with pytest.raises(OperationResourceAdmissionError) as exc_info:
        operations.dfa_equivalence(left, right)
    assert (
        exc_info.value.errors()[0]["type"]
        == "regular_language.equivalence.product_states_bound"
    )


def test_result_shape_rejects_out_of_axis_symbols_and_states() -> None:
    left = dfa(((0, 0, 0), (0, 1, 0)), ())
    right = left
    with pytest.raises(ValueError) as exc_info:
        EquivalenceResult(
            left=left,
            right=right,
            equivalent=False,
            distinguishing_word=(2,),
            left_state_trace=(0, 0),
            right_state_trace=(0, 0),
        )
    assert (
        error_code(exc_info.value)
        == "regular_language.counterexample_symbol_out_of_range"
    )
    with pytest.raises(ValueError) as exc_info:
        EquivalenceResult(
            left=left,
            right=right,
            equivalent=False,
            distinguishing_word=(0,),
            left_state_trace=(1, 0),
            right_state_trace=(0, 0),
        )
    assert error_code(exc_info.value) == "regular_language.counterexample_trace_state"


@pytest.mark.parametrize("length", [1, 2, 5])
def test_decoding_rejects_mutated_dfa_witnesses(length: int) -> None:
    transitions = tuple((i, 0, min(i + 1, length)) for i in range(length + 1))
    left = dfa(transitions, (length,), alphabet_size=1)
    right = dfa(transitions, (), alphabet_size=1)
    expected_trace = tuple(range(length + 1))
    equivalence = compute_equivalence(EquivalenceRequest(left=left, right=right))
    assert equivalence.distinguishing_word == (0,) * length
    assert (
        equivalence.left_state_trace == equivalence.right_state_trace == expected_trace
    )
    assert (
        EquivalenceResult.model_validate_json(equivalence.model_dump_json())
        == equivalence
    )
    run = compute_run(RunRequest(dfa=left, word=(0,) * length))
    assert run.state_trace == expected_trace and run.accepted
    assert RunResult.model_validate_json(run.model_dump_json()) == run

    for position in range(1, len(expected_trace)):
        forged_trace = list(expected_trace)
        forged_trace[position] = 0
        payload = equivalence.model_dump(mode="json")
        for trace_field in ("left_state_trace", "right_state_trace"):
            with pytest.raises(ValueError, match="replay"):
                EquivalenceResult.model_validate_json(
                    json.dumps({**payload, trace_field: forged_trace})
                )
        with pytest.raises(ValueError, match="replay"):
            RunResult.model_validate_json(
                json.dumps(
                    {
                        **run.model_dump(mode="json"),
                        "state_trace": forged_trace,
                        "final_state": forged_trace[-1],
                        "accepted": forged_trace[-1] == length,
                    }
                )
            )

    payload = equivalence.model_dump(mode="json")
    payload["right"] = payload["left"]
    with pytest.raises(ValueError, match="different acceptance"):
        EquivalenceResult.model_validate_json(json.dumps(payload))
    with pytest.raises(ValueError, match="acceptance"):
        RunResult.model_validate_json(
            json.dumps({**run.model_dump(mode="json"), "accepted": False})
        )
