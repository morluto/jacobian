"""Tree-count admission and serialized resource boundaries."""

from fractions import Fraction
from typing import Any

import pytest

from jacobian.catalog.models import (
    OperationDomainValidationError,
    OperationResourceAdmissionError,
)
from jacobian.math.logic.automata.tree._models import (
    AcceptedTreeCountRequest,
    AcceptedTreeCountResult,
)
from jacobian.math.logic.automata.tree._tools import compute_accepted_tree_count
from jacobian.math.logic.automata.tree.operations import (
    accepted_tree_count,
    accepted_tree_height_profile,
    run_tree_automaton,
    verify_accepted_tree_count,
)
from jacobian.math.logic.automata.tree.values import (
    BottomUpTreeAutomaton,
    CompleteDeterministicBottomUpTreeAutomaton,
    RankedTree,
    TreeAutomatonTransition,
)


def test_native_tree_count_handles_nullary_sizes_without_allocation() -> None:
    automaton = BottomUpTreeAutomaton(
        state_count=1,
        arity=(0,),
        transitions=(
            TreeAutomatonTransition(symbol=0, child_states=(), target_state=0),
        ),
        final_states=(0,),
    )
    assert accepted_tree_count(automaton, 0) == 0
    assert accepted_tree_count(automaton, 1) == 1
    assert accepted_tree_count(automaton, 101) == 0
    assert accepted_tree_count(automaton, 10**100) == 0


def test_tree_count_claim_cannot_refute_unadmitted_work() -> None:
    automaton = BottomUpTreeAutomaton(
        state_count=32,
        arity=(0, 2),
        transitions=(
            *(
                TreeAutomatonTransition(symbol=0, child_states=(), target_state=q)
                for q in range(32)
            ),
            TreeAutomatonTransition(symbol=1, child_states=(0, 0), target_state=0),
        ),
        final_states=(0,),
    )
    with pytest.raises(OperationResourceAdmissionError, match="size"):
        accepted_tree_count(automaton, 101)
    claim = AcceptedTreeCountResult(
        automaton=automaton, tree_size=100, count=0, estimated_work_bound=0
    )
    with pytest.raises(OperationResourceAdmissionError, match="work"):
        verify_accepted_tree_count(claim)


@pytest.mark.parametrize("size", [False, True, 1.5, Fraction(1, 1)])
def test_nullary_tree_count_requires_integer_size(size: Any) -> None:
    from jacobian.math.logic.automata.tree.values import accepted_tree_count_work_bound

    automaton = BottomUpTreeAutomaton(
        state_count=1, arity=(0,), transitions=(), final_states=()
    )
    with pytest.raises(OperationDomainValidationError, match="integer"):
        accepted_tree_count(automaton, size)
    with pytest.raises(OperationDomainValidationError, match="integer"):
        accepted_tree_count_work_bound(automaton, size)


@pytest.mark.parametrize("state_count", [1, 6, 32, 64])
def test_tree_counts_depend_only_on_ground_reachable_states(state_count: int) -> None:
    unary = TreeAutomatonTransition(symbol=1, child_states=(0,), target_state=0)
    leaf = TreeAutomatonTransition(symbol=0, child_states=(), target_state=0)
    for transitions in [(), (unary,), (leaf, unary)]:
        for finals in [(), (0,), (state_count - 1,)]:
            machine = BottomUpTreeAutomaton(
                state_count=state_count,
                arity=(0, 1),
                transitions=transitions,
                final_states=finals,
            )
            for size in (1, 2, 10, 100):
                # There is exactly one unary chain of every positive size.
                expected = int(leaf in transitions and 0 in finals)
                assert accepted_tree_count(machine, size) == expected
                result = compute_accepted_tree_count(
                    AcceptedTreeCountRequest(automaton=machine, tree_size=size)
                )
                assert result.count == expected


def test_native_tree_operations_reject_contradictory_carriers() -> None:
    row = TreeAutomatonTransition(symbol=0, child_states=(), target_state=0)
    machine = CompleteDeterministicBottomUpTreeAutomaton(
        state_count=1,
        arity=(0,),
        final_states=(0,),
        transitions=(row,),
    )
    leaf = RankedTree(symbol=0)
    assert accepted_tree_height_profile(machine, 1) == (1, 1)
    assert run_tree_automaton(machine, leaf) == {0}
    for rows in [(row, row), (row.model_copy(update={"target_state": 1}),)]:
        forged = machine.model_copy(update={"transitions": rows})
        with pytest.raises(OperationDomainValidationError):
            accepted_tree_height_profile(forged, 1)
        with pytest.raises(OperationDomainValidationError):
            run_tree_automaton(forged, leaf)
        with pytest.raises(OperationDomainValidationError):
            accepted_tree_count(forged, 1)
    with pytest.raises(OperationDomainValidationError):
        run_tree_automaton(machine, leaf.model_copy(update={"symbol": -1}))
